#include "operators/source/exec_dummy_scan.hpp"

extern "C" {
#include "postgres.h"
#include "utils/elog.h"
#include "utils/memutils.h"
}

#include <algorithm>

#include "common/dsa_allocation.hpp"
#include "runtime/execution_slots.hpp"
#include "runtime/pipeline_expr_eval.hpp"
#include "types/decimal.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"

namespace pg_yaap {
namespace pipeline {

namespace {

class DummyScanGlobalSourceState final : public GlobalSourceState {
public:
	DummyScanSharedPayload *payload = nullptr;
};

class DummyScanLocalSourceState final : public LocalSourceState {
};

class ValuesScanGlobalSourceState final : public GlobalSourceState {
public:
	const SchemaDescriptor  *schema = nullptr;
	ValuesScanSharedPayload *payload = nullptr;
};

class ValuesScanLocalSourceState final : public LocalSourceState {
public:
	MemoryContext                                     eval_mcxt = nullptr;
	std::unique_ptr<DataChunk<PIPELINE_DEFAULT_CHUNK_SIZE>> cell_chunk;
	ExprEvalScratchState                              scratch{};

	~ValuesScanLocalSourceState() override
	{
		scratch.Destroy();
		cell_chunk.reset();
		if (eval_mcxt != nullptr)
		{
			MemoryContext mcxt = eval_mcxt;
			eval_mcxt = nullptr;
			yaap::postgres::InvokePgCleanupNoThrow([mcxt]() { MemoryContextDelete(mcxt); });
		}
	}
};

static DummyScanSharedPayload *
ResolveDummyPayload(dsa_area *dsa, dsa_pointer dp)
{
	return DsaPointerIsValid(dp)
		? static_cast<DummyScanSharedPayload *>(dsa_get_address(dsa, dp))
		: nullptr;
}

static ValuesScanSharedPayload *
ResolveValuesPayload(dsa_area *dsa, dsa_pointer dp)
{
	return DsaPointerIsValid(dp)
		? static_cast<ValuesScanSharedPayload *>(dsa_get_address(dsa, dp))
		: nullptr;
}

static void
CopyEvaluatedValuesCell(const PipelineChunk &cell_chunk,
                        uint16_t src_slot,
                        yaap::core::PhysicalType src_bank,
                        const ColumnSchema &dst_col,
                        PipelineChunk &out,
                        uint16_t dst_row)
{
	const uint16_t dst_slot = dst_col.chunk_slot;
	const yaap::core::PhysicalType eff_phys =
		ColumnSchemaIsWideNumeric(dst_col)
			? yaap::core::PhysicalType::INT128
			: dst_col.storage_phys;
	const bool is_dec = ColumnSchemaIsDecimal(dst_col);

	if (cell_chunk.is_null(src_slot, 0))
	{
		switch (eff_phys)
		{
			case yaap::core::PhysicalType::INT8:
				out.uint8_col(dst_slot)[dst_row] = 0;
				break;
			case yaap::core::PhysicalType::INT16:
				out.int16_col(dst_slot)[dst_row] = 0;
				break;
			case yaap::core::PhysicalType::INT32:
				out.int32_col(dst_slot)[dst_row] = 0;
				break;
			case yaap::core::PhysicalType::UINT32:
				out.uint32_col(dst_slot)[dst_row] = 0;
				break;
			case yaap::core::PhysicalType::INT64:
				out.int64_col(dst_slot)[dst_row] = 0;
				break;
			case yaap::core::PhysicalType::INT128:
				out.int128_col(dst_slot)[dst_row] = NumericWideInt{};
				break;
			case yaap::core::PhysicalType::FLOAT32:
				out.float32_col(dst_slot)[dst_row] = 0.0f;
				break;
			case yaap::core::PhysicalType::FLOAT64:
				out.double_col(dst_slot)[dst_row] = 0.0;
				break;
			case yaap::core::PhysicalType::STRING:
				out.string_col(dst_slot)[dst_row] = yaap::core::VecStringRef::MakeEmpty();
				break;
			default:
				break;
		}
		out.set_null(dst_slot, dst_row);
		return;
	}

	out.set_valid(dst_slot, dst_row);
	switch (eff_phys)
	{
		case yaap::core::PhysicalType::INT8:
			out.uint8_col(dst_slot)[dst_row] = cell_chunk.get_uint8(src_slot, 0);
			return;
		case yaap::core::PhysicalType::INT16:
			out.int16_col(dst_slot)[dst_row] = cell_chunk.get_int16(src_slot, 0);
			return;
		case yaap::core::PhysicalType::INT32:
			out.int32_col(dst_slot)[dst_row] = cell_chunk.get_int32(src_slot, 0);
			return;
		case yaap::core::PhysicalType::UINT32:
			out.uint32_col(dst_slot)[dst_row] = cell_chunk.get_uint32(src_slot, 0);
			return;
		case yaap::core::PhysicalType::INT64:
		{
			const int64_t v = cell_chunk.get_int64(src_slot, 0);
			out.int64_col(dst_slot)[dst_row] = v;
			if (is_dec && yaap::core::IsDecimalSpecial(v))
			{
				yaap::core::decimal_special::Note();
				out.set_dec_may_have_special(dst_slot);
			}
			return;
		}
		case yaap::core::PhysicalType::INT128:
		{
			NumericWideInt w{};
			if (src_bank == yaap::core::PhysicalType::INT64)
			{
				const int64_t v64 = cell_chunk.get_int64(src_slot, 0);
				w = is_dec ? yaap::core::DecimalWiden(v64) : WideIntFromInt64(v64);
			}
			else
			{
				w = cell_chunk.get_int128(src_slot, 0);
			}
			out.int128_col(dst_slot)[dst_row] = w;
			if (is_dec && yaap::core::IsDecimalSpecial(w))
			{
				yaap::core::decimal_special::Note();
				out.set_dec_may_have_special(dst_slot);
			}
			return;
		}
		case yaap::core::PhysicalType::FLOAT32:
			out.float32_col(dst_slot)[dst_row] = cell_chunk.get_float32(src_slot, 0);
			return;
		case yaap::core::PhysicalType::FLOAT64:
			out.double_col(dst_slot)[dst_row] = cell_chunk.get_double(src_slot, 0);
			return;
		case yaap::core::PhysicalType::STRING:
		{
			const yaap::core::VecStringRef &ref = cell_chunk.get_string_ref(src_slot, 0);
			const char *ptr = cell_chunk.get_string_ptr(src_slot, 0);
			if (ptr == nullptr && ref.len != 0)
				YAAP_ERROR("pg_yaap: values scan string cell missing backing bytes");
			out.string_col(dst_slot)[dst_row] =
				out.store_column_string_bytes(dst_slot, ptr, ref.len);
			return;
		}
		default:
			YAAP_ERROR("pg_yaap: unsupported values scan output physical type %u",
			     static_cast<unsigned>(eff_phys));
	}
}

}  /* namespace */

int
ExecDummyScan::MaxThreads(ExecCtx &ctx) const
{
	(void) ctx;
	return 1;
}

void
ExecDummyScan::InitializeSharedSourceState(ExecCtx &ctx)
{
	const dsa_pointer existing = DsaPointerIsValid(shared_payload_dp_)
		? shared_payload_dp_
		: LoadSharedPayloadFromDescriptor(this);
	if (DsaPointerIsValid(existing))
		return;
	const dsa_pointer fresh_dp = YaapDsaAllocateZero(ctx.dsa, sizeof(DummyScanSharedPayload));
	auto *payload = ResolveDummyPayload(ctx.dsa, fresh_dp);
	pg_atomic_init_u32(&payload->emitted, 0);
	shared_payload_dp_ = fresh_dp;
	StoreSharedPayloadOnDescriptor(this, fresh_dp);
}


std::unique_ptr<GlobalSourceState>
ExecDummyScan::GetGlobalSourceState(ExecCtx &ctx)
{
	auto state = std::make_unique<DummyScanGlobalSourceState>();
	const dsa_pointer payload_dp = DsaPointerIsValid(shared_payload_dp_)
		? shared_payload_dp_
		: LoadSharedPayloadFromDescriptor(this);
	state->payload = ResolveDummyPayload(ctx.dsa, payload_dp);
	if (state->payload == nullptr)
	{
		const dsa_pointer fresh_dp = YaapDsaAllocateZero(ctx.dsa, sizeof(DummyScanSharedPayload));
		state->payload = ResolveDummyPayload(ctx.dsa, fresh_dp);
		pg_atomic_init_u32(&state->payload->emitted, 0);
		shared_payload_dp_ = fresh_dp;
		StoreSharedPayloadOnDescriptor(this, fresh_dp);
	}
	return state;
}

std::unique_ptr<LocalSourceState>
ExecDummyScan::GetLocalSourceState(ExecCtx &ctx, GlobalSourceState &gstate)
{
	(void) ctx;
	(void) gstate;
	return std::make_unique<DummyScanLocalSourceState>();
}

SourceResultType
ExecDummyScan::GetData(ExecCtx &ctx, PipelineChunk &out, OperatorSourceInput &input)
{
	(void) ctx;
	auto &global = static_cast<DummyScanGlobalSourceState &>(input.global_state);
	if (global.payload == nullptr)
		YAAP_ERROR("pg_yaap: dummy scan shared payload not initialized");
	if (pg_atomic_exchange_u32(&global.payload->emitted, 1) != 0)
		return SourceResultType::FINISHED;

	out.reset();
	out.uint8_col(0)[0] = 1;
	out.set_valid(0, 0);
	out.count = 1;
	return SourceResultType::HAVE_MORE_OUTPUT;
}

int
ExecValuesScan::MaxThreads(ExecCtx &ctx) const
{
	const dsa_pointer payload_dp = DsaPointerIsValid(shared_payload_dp_)
		? shared_payload_dp_
		: LoadSharedPayloadFromDescriptor(this);
	ValuesScanSharedPayload *payload = ResolveValuesPayload(ctx.dsa, payload_dp);
	const uint32_t total_rows = payload != nullptr
		? payload->total_rows
		: static_cast<uint32_t>(row_programs_.size());
	if (total_rows <= PIPELINE_DEFAULT_CHUNK_SIZE)
		return 1;
	const uint32_t max_chunks = (total_rows + PIPELINE_DEFAULT_CHUNK_SIZE - 1u) /
		PIPELINE_DEFAULT_CHUNK_SIZE;
	return std::max(1, std::min(static_cast<int>(ExecutionWorkerCount(ctx)),
		static_cast<int>(max_chunks)));
}

void
ExecValuesScan::InitializeSharedSourceState(ExecCtx &ctx)
{
	const dsa_pointer existing = DsaPointerIsValid(shared_payload_dp_)
		? shared_payload_dp_
		: LoadSharedPayloadFromDescriptor(this);
	if (DsaPointerIsValid(existing))
		return;
	const dsa_pointer fresh_dp = YaapDsaAllocateZero(ctx.dsa, sizeof(ValuesScanSharedPayload));
	auto *payload = ResolveValuesPayload(ctx.dsa, fresh_dp);
	pg_atomic_init_u32(&payload->next_row, 0);
	payload->total_rows = static_cast<uint32_t>(row_programs_.size());
	shared_payload_dp_ = fresh_dp;
	StoreSharedPayloadOnDescriptor(this, fresh_dp);
}


std::unique_ptr<GlobalSourceState>
ExecValuesScan::GetGlobalSourceState(ExecCtx &ctx)
{
	auto state = std::make_unique<ValuesScanGlobalSourceState>();
	const dsa_pointer payload_dp = DsaPointerIsValid(shared_payload_dp_)
		? shared_payload_dp_
		: LoadSharedPayloadFromDescriptor(this);
	state->payload = ResolveValuesPayload(ctx.dsa, payload_dp);
	if (state->payload == nullptr)
		YAAP_ERROR("pg_yaap: values scan shared payload not initialized");

	state->schema = output_schema_;
	if (state->schema == nullptr)
		YAAP_ERROR("pg_yaap: values scan descriptor missing output schema");
	return state;
}

std::unique_ptr<LocalSourceState>
ExecValuesScan::GetLocalSourceState(ExecCtx &ctx, GlobalSourceState &gstate)
{
	(void) ctx;
	(void) gstate;
	return std::make_unique<ValuesScanLocalSourceState>();
}

SourceResultType
ExecValuesScan::GetData(ExecCtx &ctx, PipelineChunk &out, OperatorSourceInput &input)
{
	auto &global = static_cast<ValuesScanGlobalSourceState &>(input.global_state);
	auto &local = static_cast<ValuesScanLocalSourceState &>(input.local_state);
	if (global.payload == nullptr || global.schema == nullptr)
		YAAP_ERROR("pg_yaap: values scan state not initialized");

	const uint32_t total = std::min<uint32_t>(
		global.payload->total_rows, static_cast<uint32_t>(row_programs_.size()));
	const uint32_t start = pg_atomic_fetch_add_u32(&global.payload->next_row,
		PIPELINE_DEFAULT_CHUNK_SIZE);
	if (start >= total)
		return SourceResultType::FINISHED;

	if (local.eval_mcxt == nullptr)
	{
		MemoryContext parent = ctx.mcxt != nullptr ? ctx.mcxt : CurrentMemoryContext;
		local.eval_mcxt = yaap::postgres::InvokePgKernelCall([&]() {
			return AllocSetContextCreate(
				parent, "yaap_values_row_eval", ALLOCSET_DEFAULT_SIZES);
		});
	}
	if (local.cell_chunk == nullptr)
		local.cell_chunk = std::make_unique<DataChunk<PIPELINE_DEFAULT_CHUNK_SIZE>>();

	out.reset();
	const uint32_t end = std::min<uint32_t>(total, start + PIPELINE_DEFAULT_CHUNK_SIZE);
	const uint16_t n_cols = global.schema->n_columns;

	for (uint32_t r = start; r < end; ++r)
	{
		const yaap::core::ExprProgram &row_prog = row_programs_[r];
		const auto exprs = row_prog.ExprsView();
		const auto steps = row_prog.StepsView();
		if (exprs.size() != n_cols)
			YAAP_ERROR("pg_yaap: values scan row %u expression count mismatch (%zu vs %u)",
			     r, exprs.size(), static_cast<unsigned>(n_cols));

		local.cell_chunk->reset_lightweight();
		local.cell_chunk->count = 1;
		MemoryContextReset(local.eval_mcxt);
		local.scratch.Init(local.eval_mcxt, row_prog);
		EvalExprProgramExecute(ctx, *local.cell_chunk, local.scratch);
		local.scratch.Destroy();

		const uint16_t dst_row = out.count;
		for (uint16_t c = 0; c < n_cols; ++c)
		{
			const yaap::core::BoundExprDesc &ed = exprs[c];
			yaap::core::PhysicalType src_bank = global.schema->columns[c].storage_phys;
			if (ed.n_steps > 0)
			{
				const size_t last_idx = static_cast<size_t>(ed.first_step_idx) + ed.n_steps - 1u;
				if (last_idx < steps.size())
					src_bank = steps[last_idx].out.BankType();
			}
			CopyEvaluatedValuesCell(*local.cell_chunk, ed.output_slot, src_bank,
			                        global.schema->columns[c], out, dst_row);
		}
		++out.count;
	}
	return SourceResultType::HAVE_MORE_OUTPUT;
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
