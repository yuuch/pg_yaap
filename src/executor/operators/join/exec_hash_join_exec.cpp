#include "operators/join/exec_hash_join_internal.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"

#include <bit>

namespace pg_yaap {
namespace pipeline {

using namespace hash_join_detail;

namespace {

static uint64_t
EstimateTdcAllocBytes(dsa_area *dsa, dsa_pointer tdc_dp)
{
	TupleDataCollection *tdc = ResolveTdc(dsa, tdc_dp);
	if (tdc == nullptr)
		return 0;
	return static_cast<uint64_t>(TupleDataCollectionAllocSize(tdc->row_capacity,
		tdc->row_width,
		tdc->heap_capacity));
}

static const uint8_t *
AcquireSegmentedHashJoinPartitionRow(ExecCtx &ctx,
									const HashJoinSharedPayload *payload,
									const HashJoinPartition *partition,
									uint32_t partition_id,
									bool key_row,
									uint32_t row_idx,
									HashJoinReadWindow *window,
									TupleDataCollection **store,
									bool direct_reload_lease = false)
{
	if (payload == nullptr || partition == nullptr || row_idx >= partition->row_count ||
		!DsaPointerIsValid(partition->build_row_slots_dp) ||
		!DsaPointerIsValid(partition->build_row_local_idxs_dp))
		return nullptr;
	auto *registry = ResolveLocalBuildRegistry(ctx.dsa,
		const_cast<HashJoinSharedPayload *>(payload));
	if (registry == nullptr)
		return nullptr;
	auto *slots = static_cast<const uint32_t *>(dsa_get_address(ctx.dsa,
		partition->build_row_slots_dp));
	auto *local_idxs = static_cast<const uint32_t *>(dsa_get_address(ctx.dsa,
		partition->build_row_local_idxs_dp));
	const uint32_t slot = slots[row_idx];
	if (slot >= payload->local_state_slot_count ||
		!DsaPointerIsValid(registry[slot].partition_state_dp) ||
		partition_id >= payload->build_partition_count)
		return nullptr;
	auto *local_parts = static_cast<const HashJoinLocalPartitionState *>(
		dsa_get_address(ctx.dsa, registry[slot].partition_state_dp));
	const auto &local_part = local_parts[partition_id];
	const dsa_pointer refs_dp = key_row ? local_part.build_key_refs_dp :
		local_part.build_row_refs_dp;
	const uint32_t local_idx = local_idxs[row_idx];
	if (!DsaPointerIsValid(refs_dp))
		return nullptr;
	return AcquireSegmentedHashJoinRowFromRefs(ctx, payload, refs_dp,
		local_idx, window, key_row, store, direct_reload_lease);
}

static void
ReleaseSegmentedHashJoinChain(ExecCtx &ctx, dsa_pointer desc_dp,
							 dsa_pointer arena_dp, bool discard_resident = false)
{
	const auto *desc = buffer::YaapSegmentedTdcResolveDesc(ctx.dsa, desc_dp);
	if (desc == nullptr)
		return;
	auto *state = ResolveBufferState(ctx);
	if (state == nullptr)
		return;
	for (dsa_pointer dp = desc->first_desc_dp; DsaPointerIsValid(dp);)
	{
		auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(
			dsa_get_address(ctx.dsa, dp));
		if (segment == nullptr)
			YAAP_ERROR("pg_yaap: hash join segmented descriptor missing during release");
		const dsa_pointer next = segment->chain_next_dp;
		const buffer::YaapSegmentHandle handle{segment->arena_id, segment->segment_id,
			segment->generation};
		uint32_t attempts = 0;
		while (!buffer::YaapSharedSegmentRetire(ctx.dsa, state, arena_dp, handle, discard_resident))
		{
			yaap::postgres::InvokePgKernelCall([]() { CHECK_FOR_INTERRUPTS(); });
			if (PipelineCancelRequested(ctx))
			{
				const uint32_t arena_id = segment->arena_id;
				const uint32_t segment_id = segment->segment_id;
				yaap::postgres::InvokePgCleanupNoThrow([arena_id, segment_id]() {
					elog(WARNING,
					     "pg_yaap: hash join chain retire canceled with segment %u.%u still pinned",
					     arena_id,
					     segment_id);
				});
				break;
			}
			if (!discard_resident || ++attempts >= 100000)
				YAAP_ERROR("pg_yaap: hash join segmented chain retire failed");
			ctx.PollLeaderWork();
			pg_usleep(kHashJoinSegmentWaitPollUs);
		}
		dp = next;
	}
	dsa_free(ctx.dsa, desc_dp);
}

static bool
TryHashSingleJoinKeyChunkRow(const TupleDataLayout *layout,
	                         const PipelineChunk &chunk,
	                         uint16_t row_idx,
	                         uint64_t &out_hash)
{
	if (layout == nullptr || layout->column_count != 1)
		return false;
	const TdcColumnDesc &col = layout->columns[0];
	if (col.src_col_idx >= kDataChunkMaxSlots)
		return false;
	if (layout->validity_width > 0 && chunk.is_null(col.src_col_idx, row_idx))
		return false;
	switch (col.kind)
	{
		case TdcColumnKind::INT32:
			out_hash = HashSingleGroupInt32Value(chunk.get_int32(col.src_col_idx, row_idx));
			return true;
		case TdcColumnKind::INT64:
			out_hash = HashSingleGroupInt64Value(chunk.get_int64(col.src_col_idx, row_idx));
			return true;
		case TdcColumnKind::INT128:
		case TdcColumnKind::FLOAT64:
		case TdcColumnKind::STRING_REF:
		default:
			return false;
	}
	return false;
}

static const TdcColumnDesc *
FindRightColumnBySlotAndKind(const TupleDataLayout *right_layout,
					 uint16_t input_chunk_slot,
					 yaap::core::PhysicalType phys,
					 uint16_t *out_col_idx = nullptr)
{
	const TdcColumnKind expected_kind = PhysicalTypeToTdcKind(phys);
	for (uint16_t col_idx = 0; col_idx < right_layout->column_count; ++col_idx)
	{
		const TdcColumnDesc &col = right_layout->columns[col_idx];
		if (col.src_col_idx == input_chunk_slot && col.kind == expected_kind)
		{
			if (out_col_idx != nullptr)
				*out_col_idx = col_idx;
			return &col;
		}
	}
	return nullptr;
}

static bool
ReadPromotedFilterInt64FromProbe(const HashJoinFilterInputDesc &input,
								 const PipelineChunk &probe_chunk,
								 uint16_t probe_row_idx,
								 int64_t &out_value)
{
	using yaap::core::PhysicalType;
	switch (yaap::core::CanonicalBankType(input.source_phys))
	{
		case PhysicalType::INT8:
			out_value = static_cast<int64_t>(probe_chunk.get_uint8(input.input_chunk_slot, probe_row_idx));
			return true;
		case PhysicalType::INT16:
			out_value = static_cast<int64_t>(probe_chunk.get_int16(input.input_chunk_slot, probe_row_idx));
			return true;
		case PhysicalType::INT32:
			out_value = static_cast<int64_t>(probe_chunk.get_int32(input.input_chunk_slot, probe_row_idx));
			return true;
		case PhysicalType::UINT32:
			out_value = static_cast<int64_t>(probe_chunk.get_uint32(input.input_chunk_slot, probe_row_idx));
			return true;
		case PhysicalType::INT64:
			out_value = probe_chunk.get_int64(input.input_chunk_slot, probe_row_idx);
			return true;
		default:
			return false;
	}
}

static bool
ReadPromotedFilterInt64FromBuild(const HashJoinFilterInputDesc &input,
								 const TdcColumnDesc *right_col,
								 const uint8_t *build_row,
								 int64_t &out_value)
{
	using yaap::core::PhysicalType;
	switch (yaap::core::CanonicalBankType(input.source_phys))
	{
		case PhysicalType::INT8:
		{
			uint8_t value = 0;
			std::memcpy(&value, build_row + right_col->offset, sizeof(value));
			out_value = static_cast<int64_t>(value);
			return true;
		}
		case PhysicalType::INT16:
		{
			int16_t value = 0;
			std::memcpy(&value, build_row + right_col->offset, sizeof(value));
			out_value = static_cast<int64_t>(value);
			return true;
		}
		case PhysicalType::INT32:
		{
			int32_t value = 0;
			std::memcpy(&value, build_row + right_col->offset, sizeof(value));
			out_value = static_cast<int64_t>(value);
			return true;
		}
		case PhysicalType::UINT32:
		{
			uint32_t value = 0;
			std::memcpy(&value, build_row + right_col->offset, sizeof(value));
			out_value = static_cast<int64_t>(value);
			return true;
		}
		case PhysicalType::INT64:
			std::memcpy(&out_value, build_row + right_col->offset, sizeof(out_value));
			return true;
		default:
			return false;
	}
}



struct SimpleJoinFilterInputRef {
	HashJoinFilterInputDesc input{};
	const TdcColumnDesc *right_col = nullptr;
	uint16_t right_col_idx = UINT16_MAX;
};

struct SimpleJoinFilterSpec {
	bool valid = false;
	bool is_int64 = false;
	yaap::core::CmpKind cmp_op = yaap::core::CmpKind::EQ;
	const TupleDataLayout *build_layout = nullptr;
	SimpleJoinFilterInputRef left;
	SimpleJoinFilterInputRef right;
};

static inline bool
IsSimpleJoinFilterInput(const HashJoinFilterInputDesc &input, bool want_int64)
{
	if (input.source_phys != input.storage_phys || input.is_decimal() || input.source_is_decimal())
		return false;
	const yaap::core::PhysicalType bank = yaap::core::CanonicalBankType(input.storage_phys);
	return want_int64 ? (bank == yaap::core::PhysicalType::INT64)
	                  : (bank == yaap::core::PhysicalType::INT32);
}

static bool
TryBuildSimpleJoinFilterSpec(const yaap::core::ExprProgram &prog,
							   const HashJoinFilterInputDesc *inputs,
							   uint16_t n_inputs,
							   const TupleDataLayout *build_layout,
							   SimpleJoinFilterSpec &out)
{
	out = {};
	const auto exprs = prog.ExprsView();
	const auto steps = prog.StepsView();
	const auto func_bindings = prog.FuncBindingsView();
	if (inputs == nullptr || build_layout == nullptr ||
		exprs.size() != 1 || steps.size() != 1)
		return false;

	const yaap::core::BoundExprDesc &expr = exprs[0];
	const yaap::core::SerializedExprStep &step = steps[0];
	if (expr.first_step_idx != 0 || expr.n_steps != 1 ||
		step.kind != yaap::core::StepKind::CALL_SCALAR ||
		step.n_args != 2 ||
		step.out.slot != expr.output_slot ||
		step.func_binding_idx >= func_bindings.size())
		return false;

	const yaap::core::SerializedFunctionBinding &fb = func_bindings[step.func_binding_idx];
	if (fb.provider != yaap::core::FunctionProviderKind::NATIVE)
		return false;
	bool is_int64 = false;
	if (fb.native_kernel_id == yaap::core::NativeKernelId::kCmpI64)
		is_int64 = true;
	else if (fb.native_kernel_id != yaap::core::NativeKernelId::kCmpI32)
		return false;

	const yaap::core::KernelBindData &bd =
		(step.bind_data.kind == yaap::core::BindDataKind::CMP) ? step.bind_data : fb.bind_data;
	if (bd.kind != yaap::core::BindDataKind::CMP)
		return false;
	const yaap::core::CmpKind cmp = static_cast<yaap::core::CmpKind>(bd.sub_op);
	if (cmp != yaap::core::CmpKind::EQ && cmp != yaap::core::CmpKind::NE &&
		cmp != yaap::core::CmpKind::LT && cmp != yaap::core::CmpKind::LE &&
		cmp != yaap::core::CmpKind::GT && cmp != yaap::core::CmpKind::GE)
		return false;

	const uint16_t lslot = step.inline_args[0].slot;
	const uint16_t rslot = step.inline_args[1].slot;
	if (lslot >= n_inputs || rslot >= n_inputs ||
		inputs[lslot].side == inputs[rslot].side)
		return false;

	const HashJoinFilterInputDesc &left_input = inputs[lslot];
	const HashJoinFilterInputDesc &right_input = inputs[rslot];
	if (!IsSimpleJoinFilterInput(left_input, is_int64) ||
		!IsSimpleJoinFilterInput(right_input, is_int64))
		return false;
	if ((left_input.is_decimal() || right_input.is_decimal()) &&
		(!left_input.is_decimal() || !right_input.is_decimal() ||
		 left_input.numeric_scale != right_input.numeric_scale))
		return false;

	out.is_int64 = is_int64;
	out.cmp_op = cmp;
	out.left.input = left_input;
	out.right.input = right_input;
	if (left_input.side == HashJoinOutputSide::RIGHT)
	{
		out.left.right_col = FindRightColumnBySlotAndKind(build_layout,
			left_input.input_chunk_slot,
			left_input.source_phys,
			&out.left.right_col_idx);
		if (out.left.right_col == nullptr)
			return false;
	}
	if (right_input.side == HashJoinOutputSide::RIGHT)
	{
		out.right.right_col = FindRightColumnBySlotAndKind(build_layout,
			right_input.input_chunk_slot,
			right_input.source_phys,
			&out.right.right_col_idx);
		if (out.right.right_col == nullptr)
			return false;
	}
	out.build_layout = build_layout;
	out.valid = true;
	return true;
}

static inline int64_t
ReadSimpleJoinFilterScalar(const SimpleJoinFilterInputRef &ref,
						   bool is_int64,
						   const PipelineChunk &probe_chunk,
						   uint16_t probe_row_idx,
						   const uint8_t *build_row)
{
	if (ref.input.side == HashJoinOutputSide::LEFT)
		return is_int64
			? probe_chunk.get_int64(ref.input.input_chunk_slot, probe_row_idx)
			: static_cast<int64_t>(probe_chunk.get_int32(ref.input.input_chunk_slot, probe_row_idx));
	if (build_row == nullptr || ref.right_col == nullptr)
		YAAP_ERROR("pg_yaap: simple hash join filter build input missing");
	if (is_int64)
	{
		int64_t v = 0;
		std::memcpy(&v, build_row + ref.right_col->offset, sizeof(v));
		return v;
	}
	int32_t v = 0;
	std::memcpy(&v, build_row + ref.right_col->offset, sizeof(v));
	return static_cast<int64_t>(v);
}

static inline bool
EvaluateSimpleJoinFilter(const SimpleJoinFilterSpec &spec,
						 const PipelineChunk &probe_chunk,
						 uint16_t probe_row_idx,
						 const uint8_t *build_row)
{
	if (!spec.valid)
		return false;
	if (spec.left.input.side == HashJoinOutputSide::LEFT &&
		probe_chunk.is_null(spec.left.input.input_chunk_slot, probe_row_idx))
		return false;
	if (spec.right.input.side == HashJoinOutputSide::LEFT &&
		probe_chunk.is_null(spec.right.input.input_chunk_slot, probe_row_idx))
		return false;
	if (spec.left.input.side == HashJoinOutputSide::RIGHT &&
		spec.build_layout != nullptr && spec.build_layout->validity_width > 0 &&
		spec.left.right_col_idx != UINT16_MAX &&
		(build_row == nullptr ||
		 TupleDataLayoutColumnIsNull(spec.build_layout, build_row, spec.left.right_col_idx)))
		return false;
	if (spec.right.input.side == HashJoinOutputSide::RIGHT &&
		spec.build_layout != nullptr && spec.build_layout->validity_width > 0 &&
		spec.right.right_col_idx != UINT16_MAX &&
		(build_row == nullptr ||
		 TupleDataLayoutColumnIsNull(spec.build_layout, build_row, spec.right.right_col_idx)))
		return false;
	const int64_t l = ReadSimpleJoinFilterScalar(spec.left, spec.is_int64, probe_chunk, probe_row_idx, build_row);
	const int64_t r = ReadSimpleJoinFilterScalar(spec.right, spec.is_int64, probe_chunk, probe_row_idx, build_row);
	switch (spec.cmp_op)
	{
		case yaap::core::CmpKind::LE: return l <= r;
		case yaap::core::CmpKind::LT: return l <  r;
		case yaap::core::CmpKind::EQ: return l == r;
		case yaap::core::CmpKind::GE: return l >= r;
		case yaap::core::CmpKind::GT: return l >  r;
		case yaap::core::CmpKind::NE: return l != r;
		default:                      return false;
	}
}
static inline void
PopulateJoinFilterChunk(const HashJoinFilterInputDesc *inputs,
			       uint16_t n_inputs,
			       const PipelineChunk &probe_chunk,
			       uint16_t probe_row_idx,
			       const TupleDataLayout *build_layout,
			       const TupleDataCollection *build_rows,
			       const uint8_t *build_row,
			       DataChunk<PIPELINE_DEFAULT_CHUNK_SIZE> &filter_chunk)
{
	filter_chunk.reset_lightweight();
	filter_chunk.count = 1;
	for (uint16_t i = 0; i < n_inputs; ++i)
	{
		const HashJoinFilterInputDesc &input = inputs[i];
		if (input.side == HashJoinOutputSide::LEFT)
		{
			if (probe_chunk.is_null(input.input_chunk_slot, probe_row_idx))
			{
				filter_chunk.set_null(i, 0);
				continue;
			}
			filter_chunk.set_valid(i, 0);
			using yaap::core::PhysicalType;
			switch (yaap::core::CanonicalBankType(input.storage_phys))
			{
				case PhysicalType::INT8:
					filter_chunk.uint8_col(i)[0] = probe_chunk.get_uint8(input.input_chunk_slot, probe_row_idx);
					break;
				case PhysicalType::INT16:
					filter_chunk.int16_col(i)[0] = probe_chunk.get_int16(input.input_chunk_slot, probe_row_idx);
					break;
				case PhysicalType::INT32:
					filter_chunk.int32_col(i)[0] = probe_chunk.get_int32(input.input_chunk_slot, probe_row_idx);
					break;
				case PhysicalType::UINT32:
					filter_chunk.uint32_col(i)[0] = probe_chunk.get_uint32(input.input_chunk_slot, probe_row_idx);
					break;
				case PhysicalType::INT64:
					if (!ReadPromotedFilterInt64FromProbe(input, probe_chunk, probe_row_idx, filter_chunk.int64_col(i)[0]))
						YAAP_ERROR("pg_yaap: unsupported LEFT promoted hash join filter storage phys %u->%u",
							 static_cast<unsigned>(input.source_phys),
							 static_cast<unsigned>(input.storage_phys));
					break;
				case PhysicalType::INT128:
					if (yaap::core::CanonicalBankType(input.source_phys) == PhysicalType::INT128)
						filter_chunk.int128_col(i)[0] = probe_chunk.get_int128(input.input_chunk_slot, probe_row_idx);
					else
					{
						int64_t tmp = 0;
						if (!ReadPromotedFilterInt64FromProbe(input, probe_chunk, probe_row_idx, tmp))
							YAAP_ERROR("pg_yaap: unsupported LEFT promoted hash join filter storage phys %u->%u",
								 static_cast<unsigned>(input.source_phys),
								 static_cast<unsigned>(input.storage_phys));
						/* A DECIMAL keeps -Infinity / Infinity / NaN (64-bit-bank codes). */
						filter_chunk.int128_col(i)[0] = input.source_is_decimal()
							? yaap::core::DecimalWiden(tmp)
							: WideIntFromInt64(tmp);
					}
					break;
				case PhysicalType::FLOAT32:
					filter_chunk.float32_col(i)[0] = probe_chunk.get_float32(input.input_chunk_slot, probe_row_idx);
					break;
				case PhysicalType::FLOAT64:
					filter_chunk.double_col(i)[0] =
						(yaap::core::CanonicalBankType(input.source_phys) == PhysicalType::FLOAT32)
							? static_cast<double>(probe_chunk.get_float32(input.input_chunk_slot, probe_row_idx))
							: probe_chunk.get_double(input.input_chunk_slot, probe_row_idx);
					break;
				case PhysicalType::STRING:
				{
					const VecStringRef src = probe_chunk.get_string_ref(input.input_chunk_slot, probe_row_idx);
					const char *ptr = probe_chunk.get_string_ptr(input.input_chunk_slot, probe_row_idx);
					filter_chunk.string_col(i)[0] = filter_chunk.store_column_string_bytes(i, ptr, src.len);
					break;
				}
				default:
					YAAP_ERROR("pg_yaap: unsupported LEFT hash join filter storage_phys %u",
						 static_cast<unsigned>(input.storage_phys));
			}
			continue;
		}

		uint16_t right_col_idx = UINT16_MAX;
		const TdcColumnDesc *right_col = FindRightColumnBySlotAndKind(build_layout,
			input.input_chunk_slot,
			input.source_phys,
			&right_col_idx);
		if (right_col == nullptr)
			YAAP_ERROR("pg_yaap: hash join filter mapping missing right payload column");
		if (build_row == nullptr ||
			(right_col_idx != UINT16_MAX && TupleDataLayoutColumnIsNull(build_layout, build_row, right_col_idx)))
		{
			filter_chunk.set_null(i, 0);
			continue;
		}
		filter_chunk.set_valid(i, 0);
		using yaap::core::PhysicalType;
		switch (yaap::core::CanonicalBankType(input.storage_phys))
		{
			case PhysicalType::INT8:
				std::memcpy(&filter_chunk.uint8_col(i)[0], build_row + right_col->offset, sizeof(uint8_t));
				break;
			case PhysicalType::INT16:
				std::memcpy(&filter_chunk.int16_col(i)[0], build_row + right_col->offset, sizeof(int16_t));
				break;
			case PhysicalType::INT32:
				std::memcpy(&filter_chunk.int32_col(i)[0], build_row + right_col->offset, sizeof(int32_t));
				break;
			case PhysicalType::UINT32:
				std::memcpy(&filter_chunk.uint32_col(i)[0], build_row + right_col->offset, sizeof(uint32_t));
				break;
			case PhysicalType::INT64:
				if (!ReadPromotedFilterInt64FromBuild(input, right_col, build_row, filter_chunk.int64_col(i)[0]))
					YAAP_ERROR("pg_yaap: unsupported RIGHT promoted hash join filter storage phys %u->%u",
						 static_cast<unsigned>(input.source_phys),
						 static_cast<unsigned>(input.storage_phys));
				break;
			case PhysicalType::INT128:
				if (right_col->kind == TdcColumnKind::INT128)
					std::memcpy(&filter_chunk.int128_col(i)[0], build_row + right_col->offset, sizeof(NumericWideInt));
				else
				{
					int64_t tmp = 0;
					if (!ReadPromotedFilterInt64FromBuild(input, right_col, build_row, tmp))
						YAAP_ERROR("pg_yaap: unsupported RIGHT promoted hash join filter storage phys %u->%u",
							 static_cast<unsigned>(input.source_phys),
							 static_cast<unsigned>(input.storage_phys));
					/* A DECIMAL keeps -Infinity / Infinity / NaN (64-bit-bank codes). */
					filter_chunk.int128_col(i)[0] = input.source_is_decimal()
						? yaap::core::DecimalWiden(tmp)
						: WideIntFromInt64(tmp);
				}
				break;
			case PhysicalType::FLOAT32:
				std::memcpy(&filter_chunk.float32_col(i)[0], build_row + right_col->offset, sizeof(float));
				break;
			case PhysicalType::FLOAT64:
				if (yaap::core::CanonicalBankType(input.source_phys) == PhysicalType::FLOAT32)
				{
					float f32 = 0.0f;
					std::memcpy(&f32, build_row + right_col->offset, sizeof(float));
					filter_chunk.double_col(i)[0] = static_cast<double>(f32);
				}
				else
					std::memcpy(&filter_chunk.double_col(i)[0], build_row + right_col->offset, sizeof(double));
				break;
			case PhysicalType::STRING:
			{
				TdcStringRef ref;
				std::memcpy(&ref, build_row + right_col->offset, sizeof(ref));
				const char *ptr = TdcStringRefDataPtr(ref,
					build_rows != nullptr ? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(build_rows)) : nullptr);
				filter_chunk.string_col(i)[0] = filter_chunk.store_column_string_bytes(i, ptr, ref.len);
				break;
			}
			default:
				YAAP_ERROR("pg_yaap: unsupported RIGHT hash join filter storage_phys %u",
					 static_cast<unsigned>(input.storage_phys));
		}
	}
}

static inline bool
EvaluateJoinFilter(ExecCtx &ctx,
			   const HashJoinFilterInputDesc *inputs,
			   uint16_t n_inputs,
			   ExprEvalScratchState &filter_eval,
			   const PipelineChunk &probe_chunk,
			   uint16_t probe_row_idx,
			   const TupleDataLayout *build_layout,
			   const TupleDataCollection *build_rows,
			   const uint8_t *build_row,
			   DataChunk<PIPELINE_DEFAULT_CHUNK_SIZE> &filter_chunk)
{
	if (filter_eval.local_program.Empty())
		return true;
	if (n_inputs > 0)
	{
		PopulateJoinFilterChunk(inputs,
			n_inputs,
			probe_chunk,
			probe_row_idx,
			build_layout,
			build_rows,
			build_row,
			filter_chunk);
	}
	else
	{
		filter_chunk.reset_lightweight();
		filter_chunk.count = 1;
	}
	uint16_t selected[1];
	return EvalExprProgramSelect(ctx, filter_chunk, filter_eval, selected) > 0;
}

class HashJoinOperatorState final : public OperatorState {
public:
	explicit HashJoinOperatorState(MemoryContext mcxt)
		: cached_segment_tdcs(PgMemoryContextAllocator<TupleDataCollection *>(mcxt)),
		  cached_segment_caps(PgMemoryContextAllocator<uint32_t>(mcxt)),
		  fast_probe(mcxt)
	{
	}

	bool initialized = false;
	uint64_t skew_chunk_base_ord = 0;
	dsa_pointer batch_dp = InvalidDsaPointer;
	dsa_pointer cached_batch_dp = InvalidDsaPointer;
	const HashJoinBatch *cached_batch = nullptr;
	const pg_atomic_uint32 *cached_batch_heads = nullptr;
	const uint32_t *cached_links = nullptr;
	const uint16_t *cached_salts = nullptr;
	const HashJoinBatchRowRef *cached_key_refs = nullptr;
	const HashJoinBatchRowRef *cached_row_refs = nullptr;
	pg_atomic_uint32 *cached_matched_bitmap = nullptr;
	uint32_t cached_row_count = 0;
	PgVector<TupleDataCollection *> cached_segment_tdcs;
	PgVector<uint32_t> cached_segment_caps;
	HashJoinProbeCursorState cursor;
	HashJoinFastProbeState fast_probe;
	ExprEvalScratchState filter_eval{};
	SimpleJoinFilterSpec simple_spec{};
	std::unique_ptr<DataChunk<PIPELINE_DEFAULT_CHUNK_SIZE>> filter_chunk;
	std::array<uint16_t, PIPELINE_DEFAULT_CHUNK_SIZE> probe_order{};
	std::array<uint64_t, PIPELINE_DEFAULT_CHUNK_SIZE> probe_hashes{};
};

static void
RefreshCachedBatchView(dsa_area *dsa, HashJoinOperatorState &state, HashJoinMatchMode join_mode)
{
	if (!DsaPointerIsValid(state.batch_dp))
	{
		if (DsaPointerIsValid(state.cached_batch_dp))
		{
			state.cached_batch_dp = InvalidDsaPointer;
			state.cached_batch = nullptr;
			state.cached_batch_heads = nullptr;
			state.cached_links = nullptr;
			state.cached_salts = nullptr;
			state.cached_key_refs = nullptr;
			state.cached_row_refs = nullptr;
			state.cached_matched_bitmap = nullptr;
			state.cached_row_count = 0;
			state.cached_segment_tdcs.clear();
			state.cached_segment_caps.clear();
		}
		return;
	}
	if (state.cached_batch_dp == state.batch_dp && state.cached_batch != nullptr)
		return;

	const auto *batch = static_cast<const HashJoinBatch *>(dsa_get_address(dsa, state.batch_dp));
	state.cached_batch_dp = state.batch_dp;
	state.cached_batch = batch;
	state.cached_row_count = batch->row_count;
	state.cached_batch_heads = static_cast<const pg_atomic_uint32 *>(
		dsa_get_address(dsa, batch->hash_table_dp));
	state.cached_links = static_cast<const uint32_t *>(
		dsa_get_address(dsa, batch->hash_links_dp));
	state.cached_salts = DsaPointerIsValid(batch->hash_salts_dp)
		? static_cast<const uint16_t *>(dsa_get_address(dsa, batch->hash_salts_dp))
		: nullptr;
	state.cached_key_refs = DsaPointerIsValid(batch->key_refs_dp)
		? static_cast<const HashJoinBatchRowRef *>(dsa_get_address(dsa, batch->key_refs_dp))
		: nullptr;
	state.cached_row_refs = (batch->row_refs_dp == batch->key_refs_dp)
		? state.cached_key_refs
		: (DsaPointerIsValid(batch->row_refs_dp)
			? static_cast<const HashJoinBatchRowRef *>(dsa_get_address(dsa, batch->row_refs_dp))
			: nullptr);
	state.cached_matched_bitmap =
		(HashJoinTracksBuildMatches(join_mode) && DsaPointerIsValid(batch->matched_bitmap_dp))
			? static_cast<pg_atomic_uint32 *>(dsa_get_address(dsa, batch->matched_bitmap_dp))
			: nullptr;
	state.cached_segment_tdcs.resize(batch->segment_count);
	state.cached_segment_caps.resize(batch->segment_count);
	const auto *segments = batch->segment_count == 0 ? nullptr :
		static_cast<const HashJoinBatchSegment *>(dsa_get_address(dsa, batch->segments_dp));
	for (uint32_t i = 0; i < batch->segment_count; ++i)
	{
		state.cached_segment_tdcs[i] = static_cast<TupleDataCollection *>(
			dsa_get_address(dsa, segments[i].payload_dp));
		state.cached_segment_caps[i] = segments[i].capacity;
	}
}

static inline const uint8_t *
ResolveCachedBatchRow(const HashJoinOperatorState &state,
                      const HashJoinBatchRowRef *refs,
                      uint32_t row,
                      TupleDataCollection **store)
{
	if (unlikely(row >= state.cached_row_count ||
	             refs[row].segment_index >= state.cached_segment_tdcs.size()))
		YAAP_ERROR("pg_yaap: batch hash join row reference out of bounds");
	const HashJoinBatchRowRef ref = refs[row];
	TupleDataCollection *const tdc = state.cached_segment_tdcs[ref.segment_index];
	const uint32_t cap = state.cached_segment_caps[ref.segment_index];
	if (unlikely(tdc == nullptr || ref.row_offset < offsetof(TupleDataCollection, rows) ||
	             ref.row_offset > cap || tdc->row_width > cap - ref.row_offset))
		YAAP_ERROR("pg_yaap: batch hash join row offset out of bounds");
	*store = tdc;
	return reinterpret_cast<const uint8_t *>(tdc) + ref.row_offset;
}

static const uint8_t *
ResolveBatchRow(dsa_area *dsa, const HashJoinBatch *batch,
				const HashJoinBatchRowRef *refs, uint32_t row,
				TupleDataCollection **store)
{
	if (row >= batch->row_count || refs[row].segment_index >= batch->segment_count)
		YAAP_ERROR("pg_yaap: batch hash join row reference out of bounds");
	const auto *segments = static_cast<const HashJoinBatchSegment *>(
		dsa_get_address(dsa, batch->segments_dp));
	const auto &segment = segments[refs[row].segment_index];
	*store = static_cast<TupleDataCollection *>(dsa_get_address(dsa, segment.payload_dp));
	if (refs[row].row_offset < offsetof(TupleDataCollection, rows) ||
		refs[row].row_offset > segment.capacity ||
		(*store)->row_width > segment.capacity - refs[row].row_offset)
		YAAP_ERROR("pg_yaap: batch hash join row offset out of bounds");
	return reinterpret_cast<const uint8_t *>(*store) + refs[row].row_offset;
}

static void
InitializeHashJoinOutputState(ExecCtx &ctx, ExecHashJoin &join,
			      HashJoinOperatorState &state, HashJoinMatchMode join_mode)
{
	const HashJoinOutputColumnDesc *output_columns = join.output_columns();
	const TupleDataLayout *build_row_layout = join.right_payload_layout();
	const TupleDataLayout *probe_layout = join.left_key_layout();
	const TupleDataLayout *build_key_layout = join.right_key_layout();
	const uint16_t output_count = join.output_column_count();
	const bool has_join_filter = !join.filter_program().Empty();
	if (output_columns == nullptr || build_row_layout == nullptr || probe_layout == nullptr ||
		build_key_layout == nullptr || output_count == 0)
		YAAP_ERROR("pg_yaap: hash join output state metadata is incomplete");
	const uint16_t resolved_n_filter_inputs = join.n_filter_inputs();
	bool allow_simple_filter = false;
	if (has_join_filter && !state.filter_eval.initialized)
	{
		const yaap::core::ExprProgram &prog = join.filter_program();
		MemoryContext parent = ctx.mcxt != nullptr ? ctx.mcxt : CurrentMemoryContext;
		state.filter_eval.Init(parent, prog);
		state.filter_chunk = MakePgDataChunk<PIPELINE_DEFAULT_CHUNK_SIZE>(parent);
		if (resolved_n_filter_inputs > 0)
		{
			const HashJoinFilterInputDesc *f_inputs = join.filter_inputs();
			allow_simple_filter = TryBuildSimpleJoinFilterSpec(
				prog, f_inputs, resolved_n_filter_inputs, build_row_layout, state.simple_spec);
		}
	}
	else if (state.filter_eval.initialized)
	{
		allow_simple_filter = state.simple_spec.valid;
	}
	InitializeHashJoinFastProbeState(state.fast_probe, output_columns, output_count,
		build_row_layout, probe_layout, build_key_layout, join_mode,
		has_join_filter, allow_simple_filter);
}

} // namespace

std::unique_ptr<OperatorState>
ExecHashJoin::GetOperatorState(ExecCtx &ctx)
{
	return MakePgUnique<HashJoinOperatorState>(ctx.mcxt, ctx.mcxt);
}

void
ExecHashJoin::SetProbeBatch(OperatorState &state, dsa_pointer batch_dp)
{
	auto &probe = static_cast<HashJoinOperatorState &>(state);
	if (probe.cursor.active_probe)
		YAAP_ERROR("pg_yaap: cannot replace a hash join batch with active probe output");
	probe.batch_dp = batch_dp;
}

void
ExecHashJoin::SetProbeBatchChunkOrdinalBase(OperatorState &state, uint64_t base_ord)
{
	auto &probe = static_cast<HashJoinOperatorState &>(state);
	probe.skew_chunk_base_ord = base_ord;
}

void
ExecHashJoin::BuildBatchPartition(ExecCtx &ctx, dsa_pointer batch_dp, uint32_t partition_id)
{
	auto *batch = static_cast<HashJoinBatch *>(dsa_get_address(ctx.dsa, batch_dp));
	ValidateHashJoinBatch(batch);
	auto *payload = ResolvePayload(ctx.dsa, shared_payload_dp());
	if (payload == nullptr || !IsHashJoinPairedProbeBuild(payload) || partition_id >= payload->build_partition_count || partition_id >= 64 ||
		((batch->partition_mask >> partition_id) & 1u) == 0 || batch->hash_capacity == 0 ||
		(batch->perfect_hash_enabled == 0 && batch->bucket_offsets[partition_id] >= batch->hash_capacity))
		YAAP_ERROR("pg_yaap: invalid batch hash join build partition");
	const TupleDataLayout *layout = right_key_layout_;
	const auto *registry = ResolveLocalBuildRegistry(ctx.dsa, payload);
	const auto *segments = batch->segment_count == 0 ? nullptr :
		static_cast<const HashJoinBatchSegment *>(dsa_get_address(ctx.dsa, batch->segments_dp));
	const auto *segment_map = batch->segment_map_count == 0 ? nullptr :
		static_cast<const uint32_t *>(dsa_get_address(ctx.dsa, batch->segment_map_dp));
	auto *key_refs = DsaPointerIsValid(batch->key_refs_dp)
		? static_cast<HashJoinBatchRowRef *>(dsa_get_address(ctx.dsa, batch->key_refs_dp))
		: nullptr;
	auto *row_refs = DsaPointerIsValid(batch->row_refs_dp)
		? static_cast<HashJoinBatchRowRef *>(dsa_get_address(ctx.dsa, batch->row_refs_dp))
		: nullptr;
	const bool separate_rows = !payload->build_rows_use_keys;
	auto *heads = static_cast<pg_atomic_uint32 *>(dsa_get_address(ctx.dsa, batch->hash_table_dp));
	auto *links = static_cast<uint32_t *>(dsa_get_address(ctx.dsa, batch->hash_links_dp));
	auto *salts = DsaPointerIsValid(batch->hash_salts_dp)
		? static_cast<uint16_t *>(dsa_get_address(ctx.dsa, batch->hash_salts_dp))
		: nullptr;
	if (layout == nullptr || registry == nullptr)
		YAAP_ERROR("pg_yaap: batch hash join build metadata missing");
	struct SegmentCache {
		uint32_t ordinal = UINT32_MAX;
		TupleDataCollection *tdc = nullptr;
	} key_cache, row_cache;
	auto compact = [&](const buffer::YaapSegmentRowRef *ref, SegmentCache &cache) {
		if (ref == nullptr || ref->segment.segment_id >= batch->segment_map_count)
			YAAP_ERROR("pg_yaap: batch hash join segment mapping missing");
		const uint32_t ordinal = segment_map[ref->segment.segment_id];
		if (ordinal >= batch->segment_count)
			YAAP_ERROR("pg_yaap: batch hash join segment ordinal out of bounds");
		const auto &segment = segments[ordinal];
		if (segment.arena_id != ref->segment.arena_id || segment.segment_id != ref->segment.segment_id ||
			segment.generation != ref->segment.generation)
			YAAP_ERROR("pg_yaap: stale batch hash join row handle");
		if (cache.ordinal != ordinal) {
			const auto *descriptor = static_cast<const buffer::YaapSharedSegmentDesc *>(
				dsa_get_address(ctx.dsa, segment.descriptor_dp));
			if (descriptor->arena_id != segment.arena_id ||
				descriptor->segment_id != segment.segment_id || descriptor->generation != segment.generation ||
				descriptor->payload_dp != segment.payload_dp || !DsaPointerIsValid(segment.payload_dp))
				YAAP_ERROR("pg_yaap: stale batch hash join segment reference");
			cache.tdc = static_cast<TupleDataCollection *>(dsa_get_address(ctx.dsa, segment.payload_dp));
			cache.ordinal = ordinal;
		}
		auto *tdc = cache.tdc;
		if (ref->row_index >= pg_atomic_read_u32(&tdc->row_count))
			YAAP_ERROR("pg_yaap: batch hash join segment row out of bounds");
		const uint64_t offset = offsetof(TupleDataCollection, rows) + static_cast<uint64_t>(ref->row_index) * tdc->row_width;
		if (offset > UINT32_MAX || offset > segment.capacity || tdc->row_width > segment.capacity - offset)
			YAAP_ERROR("pg_yaap: batch hash join compact row offset out of bounds");
		return HashJoinBatchRowRef{ordinal, static_cast<uint32_t>(offset)};
	};
	/* COMBINE publishes append-ordered chains. The batch pins their payloads
	 * before dispatching builders, so chain cursors need neither a second
	 * lease nor a permanent per-row directory. Key and payload chains have
	 * independent boundaries (in particular when string heaps fill). */
	struct ChainCursor {
		dsa_pointer next_dp = InvalidDsaPointer;
		buffer::YaapSharedSegmentDesc *segment = nullptr;
		uint32_t row = 0;
		uint32_t count = 0;
		uint32_t visited = 0;
	};
	auto initialize_cursor = [&](dsa_pointer desc_dp, uint32_t expected_rows) {
		const auto *desc = buffer::YaapSegmentedTdcResolveDesc(ctx.dsa, desc_dp);
		if (desc == nullptr || desc->arena_dp != payload->segment_arena_dp ||
			desc->row_count != expected_rows)
			YAAP_ERROR("pg_yaap: batch hash join chain row count mismatch");
		ChainCursor cursor;
		cursor.next_dp = desc->first_desc_dp;
		return cursor;
	};
	auto next_ref = [&](ChainCursor &cursor, buffer::YaapSegmentRowRef *ref) {
		while (cursor.row == cursor.count) {
			if (!DsaPointerIsValid(cursor.next_dp)) return false;
			if (++cursor.visited > batch->segment_count)
				YAAP_ERROR("pg_yaap: batch hash join chain contains a cycle");
			cursor.segment = static_cast<buffer::YaapSharedSegmentDesc *>(
				dsa_get_address(ctx.dsa, cursor.next_dp));
			const auto *segment = cursor.segment;
			if (segment->segment_id >= batch->segment_map_count)
				YAAP_ERROR("pg_yaap: batch hash join chain segment missing");
			const uint32_t ordinal = segment_map[segment->segment_id];
			if (ordinal >= batch->segment_count || segments[ordinal].descriptor_dp != cursor.next_dp ||
				!DsaPointerIsValid(segments[ordinal].payload_dp) ||
				segment->payload_dp != segments[ordinal].payload_dp ||
				segment->capacity < offsetof(TupleDataCollection, rows))
				YAAP_ERROR("pg_yaap: batch hash join chain is not pinned");
			const auto *tdc = static_cast<const TupleDataCollection *>(
				dsa_get_address(ctx.dsa, segments[ordinal].payload_dp));
			cursor.count = pg_atomic_read_u32(const_cast<pg_atomic_uint32 *>(&tdc->row_count));
			if (cursor.count > tdc->row_capacity)
				YAAP_ERROR("pg_yaap: batch hash join chain row count out of bounds");
			cursor.row = 0;
			cursor.next_dp = segment->chain_next_dp;
		}
		*ref = buffer::YaapSegmentRowRef{{cursor.segment->arena_id,
			cursor.segment->segment_id, cursor.segment->generation}, cursor.row++};
		return true;
	};
	uint32_t row_idx = batch->partition_offsets[partition_id];
	uint32_t row_end = batch->row_count;
	for (uint32_t next = partition_id + 1; next < payload->build_partition_count && next < 64; ++next)
		if ((batch->partition_mask >> next) & 1u) { row_end = batch->partition_offsets[next]; break; }
	auto ingest_chain = [&](ChainCursor keys, ChainCursor rows, uint32_t chain_rows) {
		for (uint32_t local_idx = 0; local_idx < chain_rows; ++local_idx, ++row_idx) {
			if ((local_idx & 1023u) == 0)
				yaap::postgres::InvokePgKernelCall([]() { CHECK_FOR_INTERRUPTS(); });
			if (row_idx >= row_end || row_idx >= batch->row_count)
				YAAP_ERROR("pg_yaap: batch hash join global row out of bounds");
			buffer::YaapSegmentRowRef key_ref, row_ref;
			if (!next_ref(keys, &key_ref))
				YAAP_ERROR("pg_yaap: batch hash join key chain ended early");
			const HashJoinBatchRowRef kref = compact(&key_ref, key_cache);
			if (key_refs != nullptr)
				key_refs[row_idx] = kref;
			if (separate_rows) {
				if (!next_ref(rows, &row_ref))
					YAAP_ERROR("pg_yaap: batch hash join payload chain ended early");
				row_refs[row_idx] = compact(&row_ref, row_cache);
			}
			TupleDataCollection *key_store = key_cache.tdc;
			const uint8_t *key = reinterpret_cast<const uint8_t *>(key_store) + kref.row_offset;
			if (batch->perfect_hash_enabled != 0) {
				if (layout->validity_width > 0 && TupleDataLayoutColumnIsNull(layout, key, 0)) {
					links[row_idx] = UINT32_MAX;
					continue;
				}
				int64_t kv = 0;
				if (layout->columns[0].kind == TdcColumnKind::INT32) {
					int32_t v = 0;
					std::memcpy(&v, key + layout->columns[0].offset, sizeof(v));
					kv = v;
				} else {
					std::memcpy(&kv, key + layout->columns[0].offset, sizeof(kv));
				}
				const uint64_t off = static_cast<uint64_t>(kv) - static_cast<uint64_t>(batch->perfect_min_key);
				if (off >= batch->perfect_range)
					YAAP_ERROR("pg_yaap: perfect hash join build key out of range");
				/* Distinct radix partitions hold disjoint keys, so no CAS is needed. */
				const uint32_t previous = pg_atomic_read_u32(&heads[off]);
				pg_atomic_write_u32(&heads[off], row_idx);
				links[row_idx] = previous;
				if (previous != UINT32_MAX)
					pg_atomic_write_u32(&batch->perfect_has_duplicates, 1u);
				continue;
			}
			uint64_t hash = 0;
			if (!TryHashSingleJoinKeyRow(layout, key_store, key, hash)) hash = HashGroupRow(layout, key_store, key);
			if (HashJoinPartitionIndex(hash, payload) != partition_id)
				YAAP_ERROR("pg_yaap: batch hash join row assigned to wrong radix partition");
			salts[row_idx] = HashJoinSalt(hash);
			const uint32_t bucket = batch->bucket_offsets[partition_id] +
				(static_cast<uint32_t>(hash) & batch->bucket_masks[partition_id]);
			/* One builder owns this entire range. Probe starts after built_workers
			 * publication, so no read-modify-write operation is needed. */
			const uint32_t previous = pg_atomic_read_u32(&heads[bucket]);
			pg_atomic_write_u32(&heads[bucket], row_idx);
			links[row_idx] = previous;
		}
		buffer::YaapSegmentRowRef extra;
		if (next_ref(keys, &extra) || (separate_rows && next_ref(rows, &extra)))
			YAAP_ERROR("pg_yaap: batch hash join chain has excess rows");
	};
	uint64_t expected_rows = 0;
	if (IsSubPartitionBatch(batch)) {
		expected_rows = batch->row_count;
		if (batch->row_count > 0) {
			ChainCursor keys;
			keys.next_dp = batch->sub_build_key_first_dp;
			ChainCursor rows;
			if (separate_rows)
				rows.next_dp = batch->sub_build_row_first_dp;
			ingest_chain(keys, rows, batch->row_count);
		}
	} else {
		for (uint32_t slot = 0; slot < payload->local_state_slot_count; ++slot) {
			if (!DsaPointerIsValid(registry[slot].partition_state_dp)) continue;
			auto *parts = static_cast<HashJoinLocalPartitionState *>(dsa_get_address(ctx.dsa, registry[slot].partition_state_dp));
			auto &part = parts[partition_id];
			expected_rows += part.row_count;
			if (part.row_count == 0) continue;
			ChainCursor keys = initialize_cursor(part.build_key_segment_desc_dp, part.row_count);
			ChainCursor rows;
			if (separate_rows)
				rows = initialize_cursor(part.build_row_segment_desc_dp, part.row_count);
			ingest_chain(keys, rows, part.row_count);
		}
	}
	if (static_cast<uint64_t>(batch->partition_offsets[partition_id]) + expected_rows != row_idx || row_idx != row_end)
		YAAP_ERROR("pg_yaap: batch hash join partition row count mismatch");
}

bool
ExecHashJoin::IsBatchBuildRowMatched(ExecCtx &ctx, dsa_pointer batch_dp, uint32_t row_idx) const
{
	auto *batch = static_cast<HashJoinBatch *>(dsa_get_address(ctx.dsa, batch_dp));
	if (batch == nullptr || row_idx >= batch->row_count || !DsaPointerIsValid(batch->matched_bitmap_dp))
		YAAP_ERROR("pg_yaap: invalid build-output hash join matched-bit lookup");
	auto *words = static_cast<pg_atomic_uint32 *>(dsa_get_address(ctx.dsa, batch->matched_bitmap_dp));
	const uint32_t word = pg_atomic_read_u32(&words[row_idx >> 5]);
	return (word & (UINT32_C(1) << (row_idx & 31u))) != 0;
}

void
ExecHashJoin::EmitBuildResultRow(ExecCtx &ctx, dsa_pointer batch_dp, uint32_t row_idx,
					     OperatorState &state, PipelineChunk &out)
{
	auto *batch = static_cast<HashJoinBatch *>(dsa_get_address(ctx.dsa, batch_dp));
	if (batch == nullptr || row_idx >= batch->row_count || !DsaPointerIsValid(batch->row_refs_dp))
		YAAP_ERROR("pg_yaap: invalid build-output hash join row reference");
	auto *refs = static_cast<HashJoinBatchRowRef *>(dsa_get_address(ctx.dsa, batch->row_refs_dp));
	TupleDataCollection *store = nullptr;
	const uint8_t *row = ResolveBatchRow(ctx.dsa, batch, refs, row_idx, &store);
	auto &join_state = static_cast<HashJoinOperatorState &>(state);
	const HashJoinMatchMode mode = join_mode_;
	InitializeHashJoinOutputState(ctx, *this, join_state, mode);
	CopyUnmatchedBuildRow(store, row, join_state.fast_probe.resolved_output_columns.data(),
			      join_state.fast_probe.output_column_count, out, out.count);
	++out.count;
}

void
ExecHashJoin::DrainBuildResultRows(ExecCtx &ctx, dsa_pointer batch_dp,
				       uint32_t &cursor, uint32_t end,
				       OperatorState &state, PipelineChunk &out)
{
	if (cursor >= end || out.count >= PIPELINE_DEFAULT_CHUNK_SIZE)
		return;
	auto &join_state = static_cast<HashJoinOperatorState &>(state);
	const HashJoinMatchMode mode = join_mode_;
	if (join_state.batch_dp != batch_dp || join_state.cached_batch_dp != batch_dp ||
		join_state.cached_batch == nullptr)
	{
		join_state.batch_dp = batch_dp;
		RefreshCachedBatchView(ctx.dsa, join_state, mode);
	}
	if (!join_state.fast_probe.IsInitialized())
		InitializeHashJoinOutputState(ctx, *this, join_state, mode);

	const HashJoinBatch *const batch = join_state.cached_batch;
	const pg_atomic_uint32 *const words = join_state.cached_matched_bitmap;
	const HashJoinBatchRowRef *const refs = join_state.cached_row_refs;
	if (batch == nullptr || words == nullptr || refs == nullptr || end > batch->row_count)
		YAAP_ERROR("pg_yaap: invalid build-output hash join drain state");

	const uint16_t room = static_cast<uint16_t>(PIPELINE_DEFAULT_CHUNK_SIZE - out.count);
	const TupleDataCollection *staged_tdcs[PIPELINE_DEFAULT_CHUNK_SIZE];
	const uint8_t *staged_rows[PIPELINE_DEFAULT_CHUNK_SIZE];
	uint16_t staged = 0;

	const bool want_matched = (mode == HashJoinMatchMode::BUILD_SEMI);
	while (cursor < end && staged < room)
	{
		if ((cursor & 31u) == 0 && cursor + 32u <= end)
		{
			const uint32_t raw_word = pg_atomic_read_u32(
				const_cast<pg_atomic_uint32 *>(&words[cursor >> 5]));
			uint32_t emit_mask = want_matched ? raw_word : ~raw_word;
			if (emit_mask == 0)
			{
				cursor += 32u;
				continue;
			}
			const uint32_t word_base = cursor;
			if (emit_mask == UINT32_MAX && static_cast<uint32_t>(room - staged) >= 32u)
			{
				for (uint32_t b = 0; b < 32u; ++b)
				{
					TupleDataCollection *store = nullptr;
					staged_rows[staged] = ResolveCachedBatchRow(join_state, refs, word_base + b, &store);
					staged_tdcs[staged] = store;
					++staged;
				}
				cursor += 32u;
				continue;
			}
			while (emit_mask != 0 && staged < room)
			{
				const uint32_t bit = static_cast<uint32_t>(std::countr_zero(static_cast<uint32_t>(emit_mask)));
				const uint32_t ridx = word_base + bit;
				emit_mask &= (emit_mask - 1u);
				TupleDataCollection *store = nullptr;
				staged_rows[staged] = ResolveCachedBatchRow(join_state, refs, ridx, &store);
				staged_tdcs[staged] = store;
				++staged;
				cursor = ridx + 1u;
			}
			if (emit_mask == 0)
				cursor = word_base + 32u;
			continue;
		}
		const uint32_t ridx = cursor++;
		const uint32_t word = pg_atomic_read_u32(
			const_cast<pg_atomic_uint32 *>(&words[ridx >> 5]));
		const bool matched = (word & (UINT32_C(1) << (ridx & 31u))) != 0;
		if (HashJoinEmitsBuildMatch(mode, matched))
		{
			TupleDataCollection *store = nullptr;
			staged_rows[staged] = ResolveCachedBatchRow(join_state, refs, ridx, &store);
			staged_tdcs[staged] = store;
			++staged;
		}
	}

	if (staged > 0)
	{
		CopyUnmatchedBuildRowsBatch(staged_tdcs, staged_rows,
			join_state.fast_probe.resolved_output_columns.data(),
			join_state.fast_probe.output_column_count,
			out, out.count, staged);
		out.count = static_cast<uint16_t>(out.count + staged);
	}
}

void
ExecHashJoin::ReleaseBuildPayloadImpl(ExecCtx &ctx, bool force_at_query_end)
{
	dsa_pointer payload_dp = shared_payload_dp();
	HashJoinSharedPayload *payload = ResolvePayload(ctx.dsa, payload_dp);
	if (payload == nullptr)
		return;
	if (!force_at_query_end && shared_channel() != nullptr)
	{
		uint32 cur = pg_atomic_read_u32(&shared_channel()->remaining_consumers);
		while (cur > 0)
		{
			if (pg_atomic_compare_exchange_u32(&shared_channel()->remaining_consumers, &cur, cur - 1))
			{
				if (cur > 1)
					return;
				break;
			}
		}
	}
	const bool direct_segmented_build = IsHashJoinSegmentedBuild(payload);
	/* Called after the consumer RUN barrier: all probe windows are closed.
	 * CopyResolvedJoinRow materializes string bytes into its output chunk, so
	 * downstream operators retain no references to the build segments. */

	uint32 expected = 0;
	if (!pg_atomic_compare_exchange_u32(&payload->release_state, &expected, 1))
		return;

	const uint8_t n_rf = n_runtime_filters();
	for (uint8_t rfi = 0; rfi < n_rf && rfi < MAX_HASH_JOIN_RUNTIME_FILTERS; ++rfi)
	{
		if (auto *rf = ResolveRuntimeFilter(ctx.dsa, runtime_filter_dp(rfi)); rf != nullptr)
		{
			if (DsaPointerIsValid(rf->words_dp))
			{
				dsa_free(ctx.dsa, rf->words_dp);
				rf->words_dp = InvalidDsaPointer;
			}
			rf->bloom_usable = 0;
		}
	}

	const uint64_t global_keys_bytes = EstimateTdcAllocBytes(ctx.dsa, payload->build_keys_dp);
	const uint64_t global_rows_bytes = EstimateTdcAllocBytes(ctx.dsa, payload->build_rows_dp);
	uint64_t local_keys_bytes = 0;
	uint64_t local_rows_bytes = 0;
	auto *registry = ResolveLocalBuildRegistry(ctx.dsa, payload);
	/* Direct registry TDC pointers are writer snapshots and may point to a
	 * spilled/freed payload. Only stable segment handles own that storage. */
	if (registry != nullptr && !direct_segmented_build)
	{
		for (uint32_t i = 0; i < payload->local_state_slot_count; ++i)
		{
			local_keys_bytes += EstimateTdcAllocBytes(ctx.dsa, registry[i].build_keys_dp);
			local_rows_bytes += EstimateTdcAllocBytes(ctx.dsa, registry[i].build_rows_dp);
		}
	}
	const uint64_t hash_bytes = DsaPointerIsValid(payload->hash_table_dp)
		? static_cast<uint64_t>(payload->hash_table_capacity) * sizeof(uint32_t)
		: 0;
	TupleDataCollection *build_keys = ResolveTdc(ctx.dsa, payload->build_keys_dp);
	const uint64_t bucket_bytes = DsaPointerIsValid(payload->hash_buckets_dp) && build_keys != nullptr
		? static_cast<uint64_t>(pg_atomic_read_u32(&build_keys->row_count)) * sizeof(uint32_t)
		: 0;
	const uint64_t link_bytes = DsaPointerIsValid(payload->hash_links_dp) && build_keys != nullptr
		? static_cast<uint64_t>(pg_atomic_read_u32(&build_keys->row_count)) * sizeof(uint32_t)
		: 0;
	const uint64_t salt_bytes = DsaPointerIsValid(payload->hash_salts_dp) && build_keys != nullptr
		? static_cast<uint64_t>(pg_atomic_read_u32(&build_keys->row_count)) * sizeof(uint16_t)
		: 0;
	(void) salt_bytes;
	(void) bucket_bytes;
	if (payload->build_partition_count > 1)
	{
		auto *partitions = ResolveHashJoinPartitions(ctx.dsa, payload);
		if (partitions != nullptr)
		{
			for (uint32_t partition_id = 0; partition_id < payload->build_partition_count; ++partition_id)
			{
				auto &part = partitions[partition_id];
				FreeDsaPointerIfValid(ctx.dsa, &part.hash_table_dp);
				FreeDsaPointerIfValid(ctx.dsa, &part.hash_links_dp);
				FreeDsaPointerIfValid(ctx.dsa, &part.hash_salts_dp);
				FreeDsaPointerIfValid(ctx.dsa, &part.hash_key_values_dp);
				FreeDsaPointerIfValid(ctx.dsa, &part.build_row_slots_dp);
				FreeDsaPointerIfValid(ctx.dsa, &part.build_row_local_idxs_dp);
				if (direct_segmented_build)
				{
					if (part.directory_charged_bytes > 0)
						buffer::YaapBufferReleaseExternalBytes(ResolveBufferState(ctx),
							part.directory_charged_bytes);
					part.directory_charged_bytes = 0;
					if (DsaPointerIsValid(part.build_key_refs_dp))
						buffer::YaapSegmentRowRefTableDestroy(ctx.dsa, part.build_key_refs_dp);
					if (DsaPointerIsValid(part.build_row_refs_dp) &&
						part.build_row_refs_dp != part.build_key_refs_dp)
						buffer::YaapSegmentRowRefTableDestroy(ctx.dsa, part.build_row_refs_dp);
					part.build_key_refs_dp = InvalidDsaPointer;
					part.build_row_refs_dp = InvalidDsaPointer;
					part.directory_charged_bytes = 0;
				}
				else
				{
					FreeDsaPointerIfValid(ctx.dsa, &part.build_keys_dp);
					if (!payload->build_rows_use_keys)
						FreeDsaPointerIfValid(ctx.dsa, &part.build_rows_dp);
				}
			}
		}
		FreeDsaPointerIfValid(ctx.dsa, &payload->partitions_dp);
	}

	FreeDsaPointerIfValid(ctx.dsa, &payload->hash_table_dp);
	FreeDsaPointerIfValid(ctx.dsa, &payload->hash_buckets_dp);
	FreeDsaPointerIfValid(ctx.dsa, &payload->hash_links_dp);
	FreeDsaPointerIfValid(ctx.dsa, &payload->hash_salts_dp);
	buffer::YaapBufferReleaseExternalBytes(ResolveBufferState(ctx), payload->directory_charged_bytes);
	payload->directory_charged_bytes = 0;
	if (direct_segmented_build)
	{
		if (registry != nullptr)
		{
			for (uint32_t i = 0; i < payload->local_state_slot_count; ++i)
			{
				if (payload->build_partition_count > 1)
				{
					auto *local_parts = DsaPointerIsValid(registry[i].partition_state_dp)
						? static_cast<HashJoinLocalPartitionState *>(dsa_get_address(ctx.dsa,
							registry[i].partition_state_dp)) : nullptr;
					if (local_parts != nullptr)
					{
						for (uint32_t partition_id = 0;
							partition_id < payload->build_partition_count; ++partition_id)
						{
							auto &local_part = local_parts[partition_id];
							ReleaseSegmentedHashJoinChain(ctx,
								local_part.build_key_segment_desc_dp,
								payload->segment_arena_dp);
							if (local_part.build_row_segment_desc_dp !=
								local_part.build_key_segment_desc_dp)
								ReleaseSegmentedHashJoinChain(ctx,
									local_part.build_row_segment_desc_dp,
									payload->segment_arena_dp);
							if (DsaPointerIsValid(local_part.build_key_refs_dp))
								buffer::YaapSegmentRowRefTableDestroy(ctx.dsa,
									local_part.build_key_refs_dp);
							if (DsaPointerIsValid(local_part.build_row_refs_dp) &&
								local_part.build_row_refs_dp != local_part.build_key_refs_dp)
								buffer::YaapSegmentRowRefTableDestroy(ctx.dsa,
									local_part.build_row_refs_dp);
						}
						FreeDsaPointerIfValid(ctx.dsa, &registry[i].partition_state_dp);
					}
				}
				else
				{
					ReleaseSegmentedHashJoinChain(ctx,
						registry[i].build_key_segment_desc_dp, payload->segment_arena_dp);
					if (registry[i].build_row_segment_desc_dp !=
						registry[i].build_key_segment_desc_dp)
						ReleaseSegmentedHashJoinChain(ctx,
							registry[i].build_row_segment_desc_dp, payload->segment_arena_dp);
					if (DsaPointerIsValid(registry[i].build_key_refs_dp))
						buffer::YaapSegmentRowRefTableDestroy(ctx.dsa, registry[i].build_key_refs_dp);
					if (DsaPointerIsValid(registry[i].build_row_refs_dp) &&
						registry[i].build_row_refs_dp != registry[i].build_key_refs_dp)
						buffer::YaapSegmentRowRefTableDestroy(ctx.dsa, registry[i].build_row_refs_dp);
				}
			}
		}
		if (DsaPointerIsValid(payload->build_key_refs_dp))
			buffer::YaapSegmentRowRefTableDestroy(ctx.dsa, payload->build_key_refs_dp);
		if (DsaPointerIsValid(payload->build_row_refs_dp) &&
			payload->build_row_refs_dp != payload->build_key_refs_dp)
			buffer::YaapSegmentRowRefTableDestroy(ctx.dsa, payload->build_row_refs_dp);
		payload->build_key_refs_dp = InvalidDsaPointer;
		payload->build_row_refs_dp = InvalidDsaPointer;
		payload->build_mode = (payload->build_partition_count > 1)
			? HashJoinBuildMode::FLAT_PARTITIONED
			: HashJoinBuildMode::FLAT_SINGLE;
	}
	if (!direct_segmented_build)
	{
		FreeDsaPointerIfValid(ctx.dsa, &payload->build_keys_dp);
		if (!payload->build_rows_use_keys)
			FreeDsaPointerIfValid(ctx.dsa, &payload->build_rows_dp);
	}
	if (registry != nullptr)
	{
		for (uint32_t i = 0; i < payload->local_state_slot_count; ++i)
		{
			if (!direct_segmented_build)
			{
				FreeDsaPointerIfValid(ctx.dsa, &registry[i].build_keys_dp);
				if (!payload->build_rows_use_keys)
					FreeDsaPointerIfValid(ctx.dsa, &registry[i].build_rows_dp);
			}
		}
	}
	FreeDsaPointerIfValid(ctx.dsa, &payload->local_build_registry_dp);

	if (pg_yaap::GetExecRuntimeConfig().trace_execution_path)
		ereport(DEBUG1,
			(errmsg("pg_yaap hashjoin release op=%p global_keys=" UINT64_FORMAT " global_rows=" UINT64_FORMAT " local_keys=" UINT64_FORMAT " local_rows=" UINT64_FORMAT " hash=" UINT64_FORMAT " links=" UINT64_FORMAT,
				static_cast<void *>(this),
				(uint64) global_keys_bytes,
				(uint64) global_rows_bytes,
				(uint64) local_keys_bytes,
				(uint64) local_rows_bytes,
				(uint64) hash_bytes,
				(uint64) link_bytes)));

	ClearSharedPayloadOnDescriptor(this);
	shared_payload_dp_ = InvalidDsaPointer;
	pg_atomic_write_u32(&payload->release_state, 2);
	dsa_free(ctx.dsa, payload_dp);
}

void
ExecHashJoin::ReleaseBuildPayloadAfterConsumerRun(ExecCtx &ctx)
{
	ReleaseBuildPayloadImpl(ctx, false);
}

void
ExecHashJoin::ReleaseBuildPayloadAtQueryEnd(ExecCtx &ctx)
{
	ReleaseBuildPayloadImpl(ctx, true);
}

void
ExecHashJoin::ReleaseAtQueryEnd(ExecCtx &ctx)
{
	ReleaseHashJoinProbePayloadAtQueryEnd(ctx, *this);
	ReleaseBuildPayloadAtQueryEnd(ctx);
}

OperatorWorkBatchPlan
ExecHashJoin::PlanNextOperatorWork(ExecCtx &ctx, uint32_t max_workers)
{
	return PlanHashJoinBuildPrepWork(ctx, *this, max_workers);
}

void
ExecHashJoin::ExecuteOperatorWorkTask(ExecCtx &ctx,
                                      uint8_t op_work_kind,
                                      uint16_t generation,
                                      uint32_t task_index,
                                      uint32_t partition_id)
{
	ExecuteHashJoinBuildPrepWorkTask(ctx, *this, op_work_kind, generation, task_index, partition_id);
}

bool
ExecHashJoin::EvictUnusedBuildSegment(ExecCtx &ctx,
                                        const buffer::YaapSegmentHandle &exclude)
{
	return EvictOneHashJoinSegment(ctx, exclude, 0);
}

void
ExecHashJoin::ReleaseBuildPartitionAfterProbe(ExecCtx &ctx, uint32_t partition_id)
{
	auto *payload = ResolvePayload(ctx.dsa, shared_payload_dp());
	if (payload == nullptr || !IsHashJoinPairedProbeBuild(payload))
		return;
	auto *parts = ResolveHashJoinPartitions(ctx.dsa, payload);
	auto *registry = ResolveLocalBuildRegistry(ctx.dsa, payload);
	if (parts == nullptr || registry == nullptr || partition_id >= payload->build_partition_count)
		YAAP_ERROR("pg_yaap: paired join partition cleanup state missing");
	const bool discard_resident = buffer::YaapBufferOverSoftLimit(ResolveBufferState(ctx));
	for (uint32_t slot = 0; slot < payload->local_state_slot_count; ++slot)
	{
		if (!DsaPointerIsValid(registry[slot].partition_state_dp))
			continue;
		auto *local_parts = static_cast<HashJoinLocalPartitionState *>(
			dsa_get_address(ctx.dsa, registry[slot].partition_state_dp));
		auto &part = local_parts[partition_id];
		ReleaseSegmentedHashJoinChain(ctx, part.build_key_segment_desc_dp, payload->segment_arena_dp, discard_resident);
		if (part.build_row_segment_desc_dp != part.build_key_segment_desc_dp)
			ReleaseSegmentedHashJoinChain(ctx, part.build_row_segment_desc_dp, payload->segment_arena_dp, discard_resident);
		if (DsaPointerIsValid(part.build_key_refs_dp))
			buffer::YaapSegmentRowRefTableDestroy(ctx.dsa, part.build_key_refs_dp);
		if (DsaPointerIsValid(part.build_row_refs_dp) && part.build_row_refs_dp != part.build_key_refs_dp)
			buffer::YaapSegmentRowRefTableDestroy(ctx.dsa, part.build_row_refs_dp);
		part = HashJoinLocalPartitionState{};
	}
	auto &part = parts[partition_id];
	FreeDsaPointerIfValid(ctx.dsa, &part.hash_table_dp);
	FreeDsaPointerIfValid(ctx.dsa, &part.hash_links_dp);
	FreeDsaPointerIfValid(ctx.dsa, &part.hash_salts_dp);
	FreeDsaPointerIfValid(ctx.dsa, &part.hash_key_values_dp);
	FreeDsaPointerIfValid(ctx.dsa, &part.build_row_slots_dp);
	FreeDsaPointerIfValid(ctx.dsa, &part.build_row_local_idxs_dp);
	buffer::YaapBufferReleaseExternalBytes(ResolveBufferState(ctx), part.directory_charged_bytes);
	part = HashJoinPartition{};
}

static void
MaterializeHashJoinProbeInputs(PipelineChunk &in,
                               const TupleDataLayout *probe_layout,
                               bool has_join_filter,
                               const HashJoinFilterInputDesc *filter_inputs,
                               uint16_t n_filter_inputs)
{
	if (!in.has_any_dictionary() && !in.has_any_constant())
		return;
	for (uint16_t k = 0; k < probe_layout->column_count; ++k)
	{
		const uint16_t ks = probe_layout->columns[k].src_col_idx;
		if (ks < kDataChunkMaxSlots)
		{
			if (in.has_any_dictionary_on_slot(ks))
				in.materialize_dictionary_slot(ks, in.count);
			if (in.is_constant(ks))
				in.materialize_constant_slot(ks, in.count);
		}
	}
	if (!has_join_filter || filter_inputs == nullptr)
		return;
	for (uint16_t fi = 0; fi < n_filter_inputs; ++fi)
	{
		if (filter_inputs[fi].side != HashJoinOutputSide::LEFT)
			continue;
		const uint16_t fs = filter_inputs[fi].input_chunk_slot;
		if (fs < kDataChunkMaxSlots)
		{
			if (in.has_any_dictionary_on_slot(fs))
				in.materialize_dictionary_slot(fs, in.count);
			if (in.is_constant(fs))
				in.materialize_constant_slot(fs, in.count);
		}
	}
}

static bool
TryExecuteEmptyBuildShortCircuit(ExecCtx &ctx,
                                 ExecHashJoin &join,
                                 HashJoinOperatorState &op_state,
                                 const HashJoinSharedPayload *payload,
                                 HashJoinProbeMode probe_mode,
                                 HashJoinMatchMode join_mode,
                                 const HashJoinOutputColumnDesc *output_columns,
                                 uint16_t output_column_count,
                                 const PipelineChunk &in,
                                 uint16_t in_logical,
                                 PipelineChunk &out,
                                 OperatorResultType &result)
{
	if ((probe_mode != HashJoinProbeMode::FLAT_SINGLE &&
		 probe_mode != HashJoinProbeMode::SEGMENTED_GLOBAL) ||
		(DsaPointerIsValid(payload->hash_table_dp) &&
		 DsaPointerIsValid(payload->hash_links_dp) &&
		 DsaPointerIsValid(payload->hash_salts_dp)))
		return false;

	if (join_mode == HashJoinMatchMode::LEFT ||
		join_mode == HashJoinMatchMode::SINGLE ||
		join_mode == HashJoinMatchMode::FULL ||
		join_mode == HashJoinMatchMode::ANTI ||
		join_mode == HashJoinMatchMode::MARK ||
		join_mode == HashJoinMatchMode::MARK_FILTER_NOT)
	{
		InitializeHashJoinOutputState(ctx, join, op_state, join_mode);
		out.reset();
		if (in_logical > 0)
		{
			uint16_t unmatched_probe_rows[PIPELINE_DEFAULT_CHUNK_SIZE];
			const uint8_t *null_build_rows[PIPELINE_DEFAULT_CHUNK_SIZE];
			const TupleDataCollection *null_build_tdcs[PIPELINE_DEFAULT_CHUNK_SIZE];
			for (uint16_t i = 0; i < in_logical; ++i)
			{
				unmatched_probe_rows[i] = in.physical_row(i);
				null_build_rows[i] = nullptr;
				null_build_tdcs[i] = nullptr;
			}
			CopyRowsByResolvedMappingBatch(in,
				unmatched_probe_rows,
				null_build_tdcs,
				null_build_rows,
				op_state.fast_probe.resolved_output_columns.data(),
				op_state.fast_probe.output_column_count,
				out,
				0,
				in_logical);
			out.count = in_logical;
			if (join_mode == HashJoinMatchMode::MARK)
			{
				for (uint16_t col_idx = 0; col_idx < output_column_count; ++col_idx)
				{
					if (output_columns[col_idx].side != HashJoinOutputSide::MARK)
						continue;
					const uint16_t slot = output_columns[col_idx].output_chunk_slot;
					for (uint16_t row = 0; row < out.count; ++row)
					{
						out.uint8_col(slot)[row] = 0;
						out.set_valid(slot, row);
					}
				}
			}
			op_state.cursor.current_input_drained = true;
			op_state.initialized = true;
			result = OperatorResultType::HAVE_MORE_OUTPUT;
			return true;
		}
	}
	result = OperatorResultType::NEED_MORE_INPUT;
	return true;
}

static bool
TryExecuteZeroKeySingleBroadcast(ExecCtx &ctx,
                                 ExecHashJoin &join,
                                 HashJoinOperatorState &op_state,
                                 const HashJoinSharedPayload *payload,
                                 HashJoinProbeMode probe_mode,
                                 HashJoinMatchMode join_mode,
                                 const TupleDataLayout *probe_layout,
                                 const TupleDataLayout *build_key_layout,
                                 const TupleDataLayout *build_row_layout,
                                 const TupleDataCollection *build_keys,
                                 const TupleDataCollection *build_rows,
                                 dsa_pointer selected_row_refs_dp,
                                 bool has_join_filter,
                                 const PipelineChunk &in,
                                 uint16_t in_logical,
                                 PipelineChunk &out,
                                 OperatorResultType &result)
{
	if ((probe_mode != HashJoinProbeMode::FLAT_SINGLE &&
		 probe_mode != HashJoinProbeMode::SEGMENTED_GLOBAL) ||
		join_mode != HashJoinMatchMode::SINGLE ||
		probe_layout->column_count != 0 ||
		build_key_layout->column_count != 0 ||
		has_join_filter ||
		in_logical == 0)
		return false;

	const bool is_segmented = IsSegmentedProbeMode(probe_mode);
	const uint32_t total_build_rows = is_segmented
		? payload->segmented_row_count
		: (build_keys != nullptr ? pg_atomic_read_u32(const_cast<pg_atomic_uint32 *>(&build_keys->row_count)) : 0u);
	if (total_build_rows > 1)
		YAAP_ERROR_CODE(ERRCODE_CARDINALITY_VIOLATION,
		                "more than one row returned by a subquery used as an expression");
	if (total_build_rows != 1)
		return false;

	InitializeHashJoinOutputState(ctx, join, op_state, join_mode);
	out.reset();
	const bool needs_build_row = (build_row_layout->column_count > 0);
	auto emit_single_row_batch = [&](const TupleDataCollection *b_tdc, const uint8_t *b_row) {
		uint16_t probe_rows_buf[PIPELINE_DEFAULT_CHUNK_SIZE];
		const uint8_t *build_rows_buf[PIPELINE_DEFAULT_CHUNK_SIZE];
		const TupleDataCollection *build_tdcs_buf[PIPELINE_DEFAULT_CHUNK_SIZE];
		for (uint16_t i = 0; i < in_logical; ++i)
		{
			probe_rows_buf[i] = in.physical_row(i);
			build_rows_buf[i] = b_row;
			build_tdcs_buf[i] = b_tdc;
		}
		CopyRowsByResolvedMappingBatch(in,
			probe_rows_buf,
			build_tdcs_buf,
			build_rows_buf,
			op_state.fast_probe.resolved_output_columns.data(),
			op_state.fast_probe.output_column_count,
			out,
			0,
			in_logical);
		out.count = in_logical;
	};
	if (is_segmented)
	{
		HashJoinReadWindow window(ctx, payload->segment_arena_dp);
		TupleDataCollection *resolved_store = nullptr;
		const uint8_t *b_row = needs_build_row
			? AcquireSegmentedHashJoinRowFromRefs(ctx, payload,
				selected_row_refs_dp, 0, &window, false, &resolved_store, true)
			: nullptr;
		if (needs_build_row && b_row == nullptr)
			YAAP_ERROR("pg_yaap: hash join segmented payload row unavailable");
		emit_single_row_batch(resolved_store, b_row);
		window.Release();
	}
	else
	{
		const uint8_t *b_row = needs_build_row
			? TupleDataCollectionGetRowConst(build_rows, 0)
			: nullptr;
		emit_single_row_batch(build_rows, b_row);
	}
	op_state.cursor.current_input_drained = true;
	op_state.initialized = true;
	result = OperatorResultType::HAVE_MORE_OUTPUT;
	return true;
}

OperatorResultType
ExecHashJoin::Execute(ExecCtx &ctx, PipelineChunk &in, PipelineChunk &out, OperatorState &state)
{
	auto &op_state = static_cast<HashJoinOperatorState &>(state);
	if (pg_yaap::GetExecRuntimeConfig().trace_execution_path)
		elog(DEBUG1,
			 "pg_yaap hashjoin enter op=%p in_count=%u current_drained=%d join_mode=%u",
			 static_cast<void *>(this),
			 in.count,
			 op_state.cursor.current_input_drained ? 1 : 0,
			 static_cast<unsigned>(join_mode_));
	if (op_state.cursor.current_input_drained)
	{
		op_state.cursor.current_input_drained = false;
		out.reset();
		return OperatorResultType::NEED_MORE_INPUT;
	}
	const uint16_t in_logical = in.logical_count();
	if (in_logical == 0)
	{
		out.reset();
		return OperatorResultType::NEED_MORE_INPUT;
	}
	dsa_pointer payload_dp = shared_payload_dp();
	HashJoinSharedPayload *payload = ResolvePayload(ctx.dsa, payload_dp);
	if (payload == nullptr || !payload->finalized)
		YAAP_ERROR("pg_yaap: hash join probe ran before build/finalize completed");
	if (pg_atomic_read_u32(&payload->release_state) != 0)
		YAAP_ERROR("pg_yaap: hash join payload used after release");
	auto *batch = DsaPointerIsValid(op_state.batch_dp)
		? static_cast<HashJoinBatch *>(dsa_get_address(ctx.dsa, op_state.batch_dp)) : nullptr;
	if (batch != nullptr)
		ValidateHashJoinBatch(batch);
	const HashJoinProbeMode probe_mode = ResolveHashJoinProbeMode(payload, batch);
	const bool partitioned_build = IsPartitionedProbeMode(probe_mode);
	if (pg_yaap::GetExecRuntimeConfig().trace_execution_path)
		elog(DEBUG1,
			 "pg_yaap hashjoin payload ready op=%p mode=%u build_keys_dp=%llu build_rows_dp=%llu finalized=%d",
			 static_cast<void *>(this),
			 static_cast<unsigned>(probe_mode),
			 static_cast<unsigned long long>(payload->build_keys_dp),
			 static_cast<unsigned long long>(payload->build_rows_dp),
			 payload->finalized ? 1 : 0);
	const bool is_segmented_build = IsHashJoinSegmentedBuild(payload);
	TupleDataCollection *build_keys = is_segmented_build ? nullptr :
		ResolveTdc(ctx.dsa, payload->build_keys_dp);
	TupleDataCollection *build_rows = is_segmented_build ? nullptr :
		ResolveTdc(ctx.dsa, payload->build_rows_dp);
	dsa_pointer selected_key_refs_dp = payload->build_key_refs_dp;
	dsa_pointer selected_row_refs_dp = payload->build_row_refs_dp;
	HashJoinPartition *selected_partition = nullptr;
	uint32_t selected_partition_id = UINT32_MAX;
	if (probe_mode == HashJoinProbeMode::FLAT_SINGLE &&
		(build_keys == nullptr || build_rows == nullptr))
		YAAP_ERROR("pg_yaap: hash join probe missing finalized build-side rows");
	const TupleDataLayout *probe_layout = left_key_layout_;
	const TupleDataLayout *build_key_layout = right_key_layout_;
	const TupleDataLayout *build_row_layout = right_payload_layout_;
	if (probe_layout == nullptr || build_key_layout == nullptr || build_row_layout == nullptr)
		YAAP_ERROR("pg_yaap: hash join probe missing payload layouts");
	const HashJoinOutputColumnDesc *output_columns = output_columns_;
	const HashJoinFilterInputDesc *filter_inputs = filter_inputs_;
	uint16_t output_column_count = output_column_count_;
	const uint16_t n_filter_inputs = n_filter_inputs_;
	const bool has_join_filter = !filter_program_.Empty();
	const HashJoinMatchMode join_mode = join_mode_;
	if (HashJoinScansBuildResults(join_mode) && batch == nullptr)
		YAAP_ERROR("pg_yaap: build-output hash join requires the partitioned probe path");
	if (output_columns == nullptr || output_column_count == 0)
		YAAP_ERROR("pg_yaap: hash join probe missing output column mapping");
	if (n_filter_inputs > 0 && filter_inputs == nullptr)
		YAAP_ERROR("pg_yaap: hash join probe missing residual join filter metadata");
	MaterializeHashJoinProbeInputs(in, probe_layout, has_join_filter, filter_inputs, n_filter_inputs);
	OperatorResultType early_result = OperatorResultType::NEED_MORE_INPUT;
	if (TryExecuteEmptyBuildShortCircuit(ctx, *this, op_state, payload, probe_mode, join_mode,
			output_columns, output_column_count, in, in_logical, out, early_result))
		return early_result;
	if (TryExecuteZeroKeySingleBroadcast(ctx, *this, op_state, payload, probe_mode, join_mode,
			probe_layout, build_key_layout, build_row_layout, build_keys, build_rows,
			selected_row_refs_dp, has_join_filter, in, in_logical, out, early_result))
		return early_result;

	const uint32_t *bucket_heads = partitioned_build || batch != nullptr ? nullptr :
		static_cast<const uint32_t *>(dsa_get_address(ctx.dsa, payload->hash_table_dp));
	const uint32_t *links = partitioned_build || batch != nullptr ? nullptr :
		static_cast<const uint32_t *>(dsa_get_address(ctx.dsa, payload->hash_links_dp));
	const uint16_t *salts = partitioned_build || batch != nullptr ? nullptr :
		static_cast<const uint16_t *>(dsa_get_address(ctx.dsa, payload->hash_salts_dp));
	uint32_t hash_table_capacity = payload->hash_table_capacity;
	const pg_atomic_uint32 *batch_heads = nullptr;
	if (batch != nullptr)
	{
		RefreshCachedBatchView(ctx.dsa, op_state, join_mode);
		batch_heads = op_state.cached_batch_heads;
		links = op_state.cached_links;
		salts = op_state.cached_salts;
		hash_table_capacity = batch->hash_capacity;
	}
	const uint8_t *scalar_key_values = nullptr;
	auto select_partition = [&](uint32_t partition_id) {
		auto *parts = ResolveHashJoinPartitions(ctx.dsa, payload);
		if (parts == nullptr || partition_id >= payload->build_partition_count)
			YAAP_ERROR("pg_yaap: hash join probe partition missing");
		auto &part = parts[partition_id];
		if (is_segmented_build)
		{
			selected_partition = &part;
			selected_partition_id = partition_id;
			build_keys = nullptr;
			build_rows = nullptr;
			selected_key_refs_dp = part.build_key_refs_dp;
			selected_row_refs_dp = part.build_row_refs_dp;
		}
		else
		{
			build_keys = ResolveTdc(ctx.dsa, part.build_keys_dp);
			build_rows = payload->build_rows_use_keys ? build_keys :
				ResolveTdc(ctx.dsa, part.build_rows_dp);
		}
		bucket_heads = DsaPointerIsValid(part.hash_table_dp) ?
			static_cast<const uint32_t *>(dsa_get_address(ctx.dsa, part.hash_table_dp)) : nullptr;
		links = DsaPointerIsValid(part.hash_links_dp) ?
			static_cast<const uint32_t *>(dsa_get_address(ctx.dsa, part.hash_links_dp)) : nullptr;
		salts = DsaPointerIsValid(part.hash_salts_dp) ?
			static_cast<const uint16_t *>(dsa_get_address(ctx.dsa, part.hash_salts_dp)) : nullptr;
		scalar_key_values = DsaPointerIsValid(part.hash_key_values_dp)
			? static_cast<const uint8_t *>(dsa_get_address(ctx.dsa, part.hash_key_values_dp)) : nullptr;
		hash_table_capacity = part.hash_table_capacity;
	};
	auto candidate_matches = [&](uint32_t row, uint16_t probe_row) {
		if (batch != nullptr && batch->perfect_hash_enabled != 0)
			return true;
		if (scalar_key_values == nullptr)
			return salts[row] == op_state.cursor.probe_salt;
		const auto &build_col = build_key_layout->columns[0];
		if (probe_layout->column_count != 1 || probe_layout->columns[0].kind != build_col.kind ||
			probe_layout->columns[0].width != build_col.width)
			return false;
		const auto &probe_col = probe_layout->columns[0];
		const uint8_t *value = scalar_key_values + static_cast<size_t>(row) * build_col.width;
		if (build_col.kind == TdcColumnKind::INT32)
		{
			int32_t key;
			std::memcpy(&key, value, sizeof(key));
			return key == in.get_int32(probe_col.src_col_idx, probe_row);
		}
		int64_t key;
		std::memcpy(&key, value, sizeof(key));
		return key == in.get_int64(probe_col.src_col_idx, probe_row);
	};
	InitializeHashJoinOutputState(ctx, *this, op_state, join_mode);
	uint16_t matched_probe_rows[PIPELINE_DEFAULT_CHUNK_SIZE];
	const uint8_t *matched_build_rows[PIPELINE_DEFAULT_CHUNK_SIZE];
	const TupleDataCollection *matched_build_row_tdcs[PIPELINE_DEFAULT_CHUNK_SIZE];
	uint8_t marker_states[PIPELINE_DEFAULT_CHUNK_SIZE]; /* 0=false, 1=true, 2=NULL */
	const bool mark_mode = join_mode == HashJoinMatchMode::MARK ||
		join_mode == HashJoinMatchMode::MARK_FILTER_NOT;
	const bool mark_filter_not = join_mode == HashJoinMatchMode::MARK_FILTER_NOT;
	const bool null_keys_match = null_keys_match_;
	const bool null_aware_mark = null_aware_mark_;

	const bool needs_build_row =
		(has_join_filter && n_filter_inputs > 0) ||
		OutputColumnsReferenceRight(output_columns, output_column_count);
	out.reset();
	uint32_t matched_rows = 0;

	if (probe_mode == HashJoinProbeMode::FLAT_SINGLE &&
		!null_keys_match && !HashJoinScansBuildResults(join_mode) &&
		TryFastInnerJoinProbe(ctx,
			op_state.fast_probe,
			payload->hash_table_capacity,
			bucket_heads,
			links,
			salts,
			build_keys,
			build_rows,
			in,
			out,
			op_state.cursor,
			matched_rows))
	{
		op_state.initialized = true;
		return out.count > 0 ? OperatorResultType::HAVE_MORE_OUTPUT : OperatorResultType::NEED_MORE_INPUT;
	}

	const bool build_semi_or_anti =
		(join_mode == HashJoinMatchMode::BUILD_SEMI || join_mode == HashJoinMatchMode::BUILD_ANTI);
	pg_atomic_uint32 *const build_matched_bitmap =
		(batch != nullptr && HashJoinTracksBuildMatches(join_mode))
			? op_state.cached_matched_bitmap
			: nullptr;
	auto is_build_row_matched = [&](uint32_t r) -> bool {
		return build_matched_bitmap != nullptr &&
			(pg_atomic_read_u32(&build_matched_bitmap[r >> 5]) & (UINT32_C(1) << (r & 31u))) != 0;
	};
	HashJoinSimpleBatchFilter simple_batch_filter{};
	if (op_state.simple_spec.valid)
	{
		simple_batch_filter.active = true;
		simple_batch_filter.is_int64 = op_state.simple_spec.is_int64;
		simple_batch_filter.build_layout = build_row_layout;
		if (op_state.simple_spec.left.input.side == HashJoinOutputSide::LEFT)
		{
			simple_batch_filter.probe_slot = op_state.simple_spec.left.input.input_chunk_slot;
			simple_batch_filter.build_col_offset = op_state.simple_spec.right.right_col->offset;
			simple_batch_filter.build_col_idx = op_state.simple_spec.right.right_col_idx;
			simple_batch_filter.cmp_op = op_state.simple_spec.cmp_op;
		}
		else
		{
			simple_batch_filter.probe_slot = op_state.simple_spec.right.input.input_chunk_slot;
			simple_batch_filter.build_col_offset = op_state.simple_spec.left.right_col->offset;
			simple_batch_filter.build_col_idx = op_state.simple_spec.left.right_col_idx;
			switch (op_state.simple_spec.cmp_op)
			{
				case yaap::core::CmpKind::LT: simple_batch_filter.cmp_op = yaap::core::CmpKind::GT; break;
				case yaap::core::CmpKind::LE: simple_batch_filter.cmp_op = yaap::core::CmpKind::GE; break;
				case yaap::core::CmpKind::GT: simple_batch_filter.cmp_op = yaap::core::CmpKind::LT; break;
				case yaap::core::CmpKind::GE: simple_batch_filter.cmp_op = yaap::core::CmpKind::LE; break;
				default:                      simple_batch_filter.cmp_op = op_state.simple_spec.cmp_op; break;
			}
		}
	}
	if (probe_mode == HashJoinProbeMode::PAIRED_BATCH &&
		!null_keys_match && (!has_join_filter || simple_batch_filter.active) &&
		op_state.fast_probe.FastBatchEnabled() &&
	    TryFastBatchHashJoinProbe(ctx,
			op_state.fast_probe,
			batch->row_count,
			batch->partition_mask,
			batch->bucket_offsets,
			batch->bucket_masks,
			payload->partition_shift,
			payload->build_partition_count == 1 ? 0u : payload->partition_mask,
			op_state.cached_batch_heads,
			op_state.cached_links,
			op_state.cached_salts,
			op_state.cached_key_refs,
			op_state.cached_row_refs,
			op_state.cached_matched_bitmap,
			&batch->matched_build_rows,
			op_state.cached_segment_tdcs.data(),
			op_state.cached_segment_caps.data(),
			static_cast<uint32_t>(op_state.cached_segment_tdcs.size()),
			in,
			out,
			op_state.cursor,
			matched_rows,
			simple_batch_filter.active ? &simple_batch_filter : nullptr,
			batch->perfect_hash_enabled != 0,
			batch->perfect_min_key,
			batch->perfect_range,
			pg_atomic_read_u32(&batch->perfect_has_duplicates) != 0))
	{
		op_state.initialized = true;
		return out.count > 0 ? OperatorResultType::HAVE_MORE_OUTPUT : OperatorResultType::NEED_MORE_INPUT;
	}
	if (build_semi_or_anti && batch != nullptr && batch->row_count > 0 &&
		pg_atomic_read_u32(&batch->matched_build_rows) >= batch->row_count)
	{
		op_state.cursor.active_probe = false;
		op_state.cursor.probe_row_idx = 0;
		op_state.cursor.build_row_idx = HASH_JOIN_INVALID_ROW;
		op_state.cursor.have_build_cursor = false;
		return OperatorResultType::NEED_MORE_INPUT;
	}

	if (!op_state.cursor.active_probe)
	{
		op_state.cursor.active_probe = true;
		op_state.cursor.probe_row_idx = 0;
		op_state.cursor.build_row_idx = HASH_JOIN_INVALID_ROW;
		op_state.cursor.have_build_cursor = false;
		op_state.cursor.probe_salt = 0;
		op_state.cursor.probe_matched = false;
			op_state.cursor.probe_key_null = false;
		op_state.cursor.partition_id = UINT32_MAX;
		/* Count-sort this input chunk by radix partition without moving its
		 * columns. The cursor remains an ordinal in this stable permutation,
		 * so output-full resumptions retain the same input row and hash. */
		if (probe_mode == HashJoinProbeMode::SEGMENTED_PARTITIONED)
		{
			PgVector<uint16_t> offsets(payload->build_partition_count, 0,
				PgMemoryContextAllocator<uint16_t>(ctx.mcxt));
			HashGroupBatchPhysical(probe_layout, in, op_state.probe_hashes.data());
			for (uint16_t s = 0; s < in_logical; ++s)
			{
				const uint16_t row = in.physical_row(s);
				++offsets[HashJoinPartitionIndex(op_state.probe_hashes[row], payload)];
			}
			uint16_t offset = 0;
			for (auto &count : offsets)
			{
				const uint16_t rows = count;
				count = offset;
				offset += rows;
			}
			for (uint16_t s = 0; s < in_logical; ++s)
			{
				const uint16_t row = in.physical_row(s);
				op_state.probe_order[offsets[HashJoinPartitionIndex(
					op_state.probe_hashes[row], payload)]++] = row;
			}
		}
		else
		{
			for (uint16_t s = 0; s < in_logical; ++s)
				op_state.probe_order[s] = in.physical_row(s);
		}
	}
	else if (partitioned_build && op_state.cursor.have_build_cursor)
		select_partition(op_state.cursor.partition_id);

	const bool is_skew_chunk = (probe_mode == HashJoinProbeMode::PAIRED_SKEW_BATCH);
	const bool is_final_skew_chunk = IsFinalSkewBatch(batch);
	pg_atomic_uint32 *const skew_state_words =
		(is_skew_chunk && DsaPointerIsValid(batch->skew_probe_state_dp))
			? static_cast<pg_atomic_uint32 *>(dsa_get_address(ctx.dsa, batch->skew_probe_state_dp))
			: nullptr;
	auto get_skew_probe_state = [&](uint16_t prow) -> uint32_t {
		if (skew_state_words == nullptr)
			return 0;
		const uint64_t ord = op_state.skew_chunk_base_ord + static_cast<uint64_t>(prow);
		if ((ord >> 4) >= batch->skew_probe_state_words)
			YAAP_ERROR("pg_yaap: skew probe state ordinal out of bounds");
		const uint32_t w = pg_atomic_read_u32(&skew_state_words[ord >> 4]);
		return (w >> ((ord & 15u) * 2u)) & 3u;
	};
	auto merge_skew_probe_state = [&](uint16_t prow, uint32_t state_val) -> uint32_t {
		if (skew_state_words == nullptr)
			return state_val;
		const uint64_t ord = op_state.skew_chunk_base_ord + static_cast<uint64_t>(prow);
		if ((ord >> 4) >= batch->skew_probe_state_words)
			YAAP_ERROR("pg_yaap: skew probe state ordinal out of bounds");
		auto *cell = &skew_state_words[ord >> 4];
		const uint32_t shift = static_cast<uint32_t>((ord & 15u) * 2u);
		uint32_t old_w = pg_atomic_read_u32(cell);
		for (;;)
		{
			const uint32_t cur = (old_w >> shift) & 3u;
			if (cur >= state_val)
				return cur;
			const uint32_t next_w =
				(old_w & ~(UINT32_C(3) << shift)) | ((state_val & 3u) << shift);
			if (pg_atomic_compare_exchange_u32(cell, &old_w, next_w))
				return state_val;
		}
	};

	bool output_has_string = false;
	for (uint16_t c = 0; c < op_state.fast_probe.output_column_count; ++c)
	{
		const auto &rc = op_state.fast_probe.resolved_output_columns[c];
		if (rc.is_valid() && rc.storage_phys == yaap::core::PhysicalType::STRING)
		{
			output_has_string = true;
			break;
		}
	}

	auto run_probe_loop = [&](HashJoinReadWindow *window_ptr) {
		while (op_state.cursor.probe_row_idx < in_logical)
		{
			const uint16_t probe_row_idx = op_state.probe_order[op_state.cursor.probe_row_idx];
			uint16_t batch_count = 0;
			if (PipelineCancelRequestedEvery(ctx, op_state.cursor.probe_row_idx))
				break;
			if (out.count >= PIPELINE_DEFAULT_CHUNK_SIZE ||
			    (out.count > 0 && out.string_budget_reached()))
				break;
			if (!op_state.cursor.have_build_cursor)
			{
				if (skew_state_words != nullptr)
				{
					const uint32_t prior_skew = get_skew_probe_state(probe_row_idx);
					if ((join_mode == HashJoinMatchMode::SEMI ||
						 join_mode == HashJoinMatchMode::ANTI) &&
						prior_skew == 2u)
					{
						++op_state.cursor.probe_row_idx;
						continue;
					}
					if (mark_mode && prior_skew == 2u && !is_final_skew_chunk)
					{
						++op_state.cursor.probe_row_idx;
						continue;
					}
				}
				if (mark_mode && null_aware_mark)
				{
					if (probe_layout->column_count != 1)
						YAAP_ERROR("pg_yaap: null-aware MARK hash join currently requires one equality key");
					const uint16_t key_slot = probe_layout->columns[0].src_col_idx;
					if (key_slot >= kDataChunkMaxSlots)
						YAAP_ERROR("pg_yaap: MARK probe key slot out of range");
					op_state.cursor.probe_key_null = in.is_null(key_slot, probe_row_idx);
					if (op_state.cursor.probe_key_null)
					{
						op_state.cursor.build_row_idx = HASH_JOIN_INVALID_ROW;
						op_state.cursor.have_build_cursor = true;
						op_state.cursor.probe_matched = false;
						continue;
					}
				}
				else if (!null_keys_match && probe_layout != nullptr && probe_layout->column_count > 0)
				{
					bool any_probe_key_null = false;
					for (uint16_t k = 0; k < probe_layout->column_count; ++k)
					{
						const uint16_t key_slot = probe_layout->columns[k].src_col_idx;
						if (key_slot < kDataChunkMaxSlots && in.is_null(key_slot, probe_row_idx))
						{
							any_probe_key_null = true;
							break;
						}
					}
					if (any_probe_key_null)
					{
						op_state.cursor.probe_key_null = true;
						op_state.cursor.build_row_idx = HASH_JOIN_INVALID_ROW;
						op_state.cursor.have_build_cursor = true;
						op_state.cursor.probe_matched = false;
						continue;
					}
				}
				uint32_t bucket = 0;
				if (batch != nullptr && batch->perfect_hash_enabled != 0)
				{
					const auto &pcol = probe_layout->columns[0];
					const int64_t pk = (pcol.kind == TdcColumnKind::INT32)
						? static_cast<int64_t>(in.get_int32(pcol.src_col_idx, probe_row_idx))
						: in.get_int64(pcol.src_col_idx, probe_row_idx);
					const uint64_t off = static_cast<uint64_t>(pk) - static_cast<uint64_t>(batch->perfect_min_key);
					if (off >= batch->perfect_range)
					{
						op_state.cursor.build_row_idx = HASH_JOIN_INVALID_ROW;
						op_state.cursor.have_build_cursor = true;
						op_state.cursor.probe_matched = false;
						op_state.cursor.probe_key_null = false;
						continue;
					}
					bucket = static_cast<uint32_t>(off);
					op_state.cursor.probe_salt = 0;
				}
				else
				{
					uint64_t hash = 0;
					if (probe_mode == HashJoinProbeMode::SEGMENTED_PARTITIONED)
						hash = op_state.probe_hashes[probe_row_idx];
					else if (!TryHashSingleJoinKeyChunkRow(probe_layout, in, probe_row_idx, hash))
						hash = HashGroup(probe_layout, in, probe_row_idx);
					if (batch != nullptr && ((batch->partition_mask >> HashJoinPartitionIndex(hash, payload)) & 1u) == 0)
						YAAP_ERROR("pg_yaap: probe row belongs to a partition outside the resident hash batch");
					if (partitioned_build)
					{
						op_state.cursor.partition_id = HashJoinPartitionIndex(hash, payload);
						select_partition(op_state.cursor.partition_id);
						if (hash_table_capacity == 0 || bucket_heads == nullptr || links == nullptr ||
							(salts == nullptr && scalar_key_values == nullptr))
						{
							op_state.cursor.build_row_idx = HASH_JOIN_INVALID_ROW;
							op_state.cursor.have_build_cursor = true;
							op_state.cursor.probe_matched = false;
							continue;
						}
					}
					op_state.cursor.probe_salt = HashJoinSalt(hash);
					bucket = batch != nullptr
						? batch->bucket_offsets[HashJoinPartitionIndex(hash, payload)] +
							(static_cast<uint32_t>(hash) & batch->bucket_masks[HashJoinPartitionIndex(hash, payload)])
						: static_cast<uint32_t>(hash) & (hash_table_capacity - 1u);
				}
				if (build_semi_or_anti && build_matched_bitmap != nullptr && batch_heads != nullptr)
				{
					uint32_t old_head = pg_atomic_read_u32(const_cast<pg_atomic_uint32 *>(&batch_heads[bucket]));
					uint32_t cur = old_head;
					while (cur != HASH_JOIN_INVALID_ROW && is_build_row_matched(cur))
						cur = links[cur];
					if (cur != old_head)
						pg_atomic_compare_exchange_u32(
							const_cast<pg_atomic_uint32 *>(&batch_heads[bucket]), &old_head, cur);
					op_state.cursor.build_row_idx = cur;
				}
				else
				{
					op_state.cursor.build_row_idx = batch_heads != nullptr
						? pg_atomic_read_u32(const_cast<pg_atomic_uint32 *>(&batch_heads[bucket])) : bucket_heads[bucket];
				}
				op_state.cursor.have_build_cursor = true;
				op_state.cursor.probe_matched = false;
				op_state.cursor.probe_key_null = false;
				if (!partitioned_build)
					op_state.cursor.partition_id = UINT32_MAX;
				while (op_state.cursor.build_row_idx != HASH_JOIN_INVALID_ROW &&
					((build_semi_or_anti && is_build_row_matched(op_state.cursor.build_row_idx)) ||
					 !candidate_matches(op_state.cursor.build_row_idx, probe_row_idx)))
					op_state.cursor.build_row_idx = links[op_state.cursor.build_row_idx];
			}
			while (op_state.cursor.build_row_idx != HASH_JOIN_INVALID_ROW)
			{
				const uint32_t build_row_idx = op_state.cursor.build_row_idx;
				op_state.cursor.build_row_idx = links[build_row_idx];
				while (op_state.cursor.build_row_idx != HASH_JOIN_INVALID_ROW &&
					((build_semi_or_anti && is_build_row_matched(op_state.cursor.build_row_idx)) ||
					 !candidate_matches(op_state.cursor.build_row_idx, probe_row_idx)))
					op_state.cursor.build_row_idx = links[op_state.cursor.build_row_idx];
				bool key_match = (batch != nullptr && batch->perfect_hash_enabled != 0) ||
					(scalar_key_values != nullptr && !mark_mode &&
					 pg_atomic_read_u32(&payload->build_has_null_key) == 0);
				if (!key_match)
				{
					TupleDataCollection *key_store = build_keys;
					const uint8_t *build_key_row = nullptr;
					if (batch != nullptr)
					{
						build_key_row = ResolveCachedBatchRow(op_state, op_state.cached_key_refs,
							build_row_idx, &key_store);
					}
					else if (is_segmented_build)
					{
						build_key_row = (probe_mode == HashJoinProbeMode::SEGMENTED_PARTITIONED)
							? AcquireSegmentedHashJoinPartitionRow(ctx, payload,
								selected_partition, selected_partition_id, true,
								build_row_idx, window_ptr, &key_store, true)
							: AcquireSegmentedHashJoinRowFromRefs(ctx, payload,
								selected_key_refs_dp, build_row_idx, window_ptr, true, &key_store, true);
					}
					else
						build_key_row = TupleDataCollectionGetRowConst(build_keys, build_row_idx);
					if (build_key_row == nullptr)
						YAAP_ERROR("pg_yaap: hash join segmented key row unavailable");
					bool build_key_has_null = false;
					if (!null_keys_match && build_key_layout != nullptr && build_key_layout->validity_width > 0)
					{
						for (uint16_t k = 0; k < build_key_layout->column_count; ++k)
						{
							if (TupleDataLayoutColumnIsNull(build_key_layout, build_key_row, k))
							{
								build_key_has_null = true;
								break;
							}
						}
					}
					key_match = !build_key_has_null && MatchGroupLayouts(build_key_layout, key_store,
						build_key_row, probe_layout, in, probe_row_idx);
				}
				if (key_match)
				{
					const TupleDataCollection *build_row_tdc = nullptr;
					TupleDataCollection *resolved_row_store = nullptr;
					const uint8_t *build_row = nullptr;
					if (needs_build_row)
					{
						build_row_tdc = build_rows;
						if (batch != nullptr)
						{
							build_row = ResolveCachedBatchRow(op_state, op_state.cached_row_refs,
								build_row_idx, &resolved_row_store);
						}
						else if (is_segmented_build)
						{
							build_row = (probe_mode == HashJoinProbeMode::SEGMENTED_PARTITIONED)
								? AcquireSegmentedHashJoinPartitionRow(ctx, payload,
									selected_partition, selected_partition_id, false,
									build_row_idx, window_ptr, &resolved_row_store, true)
								: AcquireSegmentedHashJoinRowFromRefs(ctx, payload,
									selected_row_refs_dp, build_row_idx,
									window_ptr, false, &resolved_row_store, true);
						}
						else
							build_row = TupleDataCollectionGetRowConst(build_rows, build_row_idx);
					}
					if (is_segmented_build && resolved_row_store != nullptr)
						build_row_tdc = resolved_row_store;
					if (needs_build_row && build_row == nullptr)
						YAAP_ERROR("pg_yaap: hash join segmented payload row unavailable");
					if (has_join_filter)
					{
						const bool passes = op_state.simple_spec.valid
							? EvaluateSimpleJoinFilter(op_state.simple_spec,
									in,
									probe_row_idx,
									build_row)
							: EvaluateJoinFilter(ctx,
									filter_inputs,
									n_filter_inputs,
									op_state.filter_eval,
									in,
									probe_row_idx,
									build_row_layout,
									build_row_tdc,
									build_row,
									*op_state.filter_chunk);
						if (!passes)
						{
							continue;
						}
					}
					if (join_mode == HashJoinMatchMode::SINGLE &&
						(op_state.cursor.probe_matched ||
						 (skew_state_words != nullptr && get_skew_probe_state(probe_row_idx) == 2u)))
						YAAP_ERROR_CODE(ERRCODE_CARDINALITY_VIOLATION, "more than one row returned by a subquery used as an expression");
					if (skew_state_words != nullptr)
						(void) merge_skew_probe_state(probe_row_idx, 2u);
					if (join_mode == HashJoinMatchMode::ANTI)
					{
						op_state.cursor.probe_matched = true;
						batch_count = 0;
						op_state.cursor.build_row_idx = HASH_JOIN_INVALID_ROW;
						break;
					}
					if (mark_mode)
					{
						op_state.cursor.probe_matched = true;
						op_state.cursor.build_row_idx = HASH_JOIN_INVALID_ROW;
						break;
					}
					if (HashJoinTracksBuildMatches(join_mode))
					{
						auto *matched = build_matched_bitmap != nullptr
							? build_matched_bitmap
							: static_cast<pg_atomic_uint32 *>(dsa_get_address(ctx.dsa, batch->matched_bitmap_dp));
						const uint32_t bit = UINT32_C(1) << (build_row_idx & 31u);
						if ((pg_atomic_read_u32(&matched[build_row_idx >> 5]) & bit) == 0)
						{
							const uint32_t old = pg_atomic_fetch_or_u32(&matched[build_row_idx >> 5], bit);
							if ((old & bit) == 0)
								pg_atomic_fetch_add_u32(&batch->matched_build_rows, 1);
						}
					}
					op_state.cursor.probe_matched = true;
					++matched_rows;
					if (join_mode == HashJoinMatchMode::BUILD_SEMI ||
						join_mode == HashJoinMatchMode::BUILD_ANTI)
						continue;
					if (is_segmented_build)
					{
						uint16_t probe_row = probe_row_idx;
						if (join_mode != HashJoinMatchMode::ANTI)
							CopyRowsByResolvedMappingBatch(in, &probe_row, &build_row_tdc,
								&build_row, op_state.fast_probe.resolved_output_columns.data(),
								op_state.fast_probe.output_column_count, out, out.count, 1);
						out.count++;
						if (join_mode == HashJoinMatchMode::SEMI)
							op_state.cursor.build_row_idx = HASH_JOIN_INVALID_ROW;
						if (out.count >= PIPELINE_DEFAULT_CHUNK_SIZE ||
						    (out.count > 0 && out.string_budget_reached()))
							break;
						continue;
					}
					matched_probe_rows[batch_count] = probe_row_idx;
					matched_build_rows[batch_count] = build_row;
					matched_build_row_tdcs[batch_count] = build_row_tdc;
					++batch_count;
					if (join_mode == HashJoinMatchMode::SEMI)
					{
						op_state.cursor.build_row_idx = HASH_JOIN_INVALID_ROW;
						break;
					}
					if (out.count + batch_count >= PIPELINE_DEFAULT_CHUNK_SIZE)
						break;
					if (output_has_string && batch_count >= 64u)
					{
						CopyRowsByResolvedMappingBatch(in,
							matched_probe_rows,
							matched_build_row_tdcs,
							matched_build_rows,
							op_state.fast_probe.resolved_output_columns.data(),
							op_state.fast_probe.output_column_count,
							out,
							out.count,
							batch_count);
						out.count += batch_count;
						batch_count = 0;
						if (out.count > 0 && out.string_budget_reached())
							break;
					}
				}
			}
			const bool probe_complete = (op_state.cursor.build_row_idx == HASH_JOIN_INVALID_ROW);
			if (mark_mode && probe_complete)
			{
				matched_probe_rows[0] = probe_row_idx;
				matched_build_rows[0] = nullptr;
				matched_build_row_tdcs[0] = nullptr;
				const uint32_t build_rows_total = is_segmented_build
					? payload->segmented_row_count : payload->combined_row_count;
				uint32_t local_mark_state = 0u; /* 0=false, 1=null, 2=true */
				if (op_state.cursor.probe_matched)
					local_mark_state = 2u;
				else if (build_rows_total == 0)
					local_mark_state = 0u;
				else if (null_aware_mark &&
					(op_state.cursor.probe_key_null ||
					 pg_atomic_read_u32(&payload->build_has_null_key) != 0))
					local_mark_state = 1u;
				else
					local_mark_state = 0u;
				if (skew_state_words != nullptr)
					local_mark_state = merge_skew_probe_state(probe_row_idx, local_mark_state);
				if (!is_final_skew_chunk)
				{
					batch_count = 0;
				}
				else
				{
					marker_states[0] = (local_mark_state == 2u) ? 1 : (local_mark_state == 1u ? 2 : 0);
					batch_count = 1;
					if (mark_filter_not && marker_states[0] != 0)
						batch_count = 0;
				}
			}
			if ((join_mode == HashJoinMatchMode::ANTI ||
				 join_mode == HashJoinMatchMode::LEFT ||
				 join_mode == HashJoinMatchMode::SINGLE ||
				 join_mode == HashJoinMatchMode::FULL) &&
				probe_complete && batch_count == 0 && !op_state.cursor.probe_matched &&
				(!is_skew_chunk || (is_final_skew_chunk && get_skew_probe_state(probe_row_idx) == 0u)))
			{
				matched_probe_rows[0] = probe_row_idx;
				matched_build_rows[0] = nullptr;
				matched_build_row_tdcs[0] = nullptr;
				batch_count = 1;
			}
			if (batch_count > 0)
			{
				CopyRowsByResolvedMappingBatch(in,
					matched_probe_rows,
					matched_build_row_tdcs,
					matched_build_rows,
					op_state.fast_probe.resolved_output_columns.data(),
					op_state.fast_probe.output_column_count,
					out,
					out.count,
					batch_count);
				out.count += batch_count;
				if (join_mode == HashJoinMatchMode::MARK)
				{
					for (uint16_t col_idx = 0; col_idx < output_column_count; ++col_idx)
					{
						if (output_columns[col_idx].side != HashJoinOutputSide::MARK)
							continue;
						const uint16_t slot = output_columns[col_idx].output_chunk_slot;
						for (uint16_t row = 0; row < batch_count; ++row)
						{
							const uint16_t out_row = static_cast<uint16_t>(out.count - batch_count + row);
							out.uint8_col(slot)[out_row] = marker_states[row] == 1 ? 1 : 0;
							out.set_row_null(slot, out_row, marker_states[row] == 2);
						}
					}
				}
			}
			if (probe_complete)
			{
				matched_rows = 0;
				op_state.cursor.probe_matched = false;
				op_state.cursor.have_build_cursor = false;
				++op_state.cursor.probe_row_idx;
				if (out.count >= PIPELINE_DEFAULT_CHUNK_SIZE ||
				    (out.count > 0 && out.string_budget_reached()))
					break;
				continue;
			}
			if (out.count >= PIPELINE_DEFAULT_CHUNK_SIZE ||
			    (out.count > 0 && out.string_budget_reached()))
				break;
		}
	};

	if (IsSegmentedProbeMode(probe_mode))
	{
		HashJoinReadWindow window(ctx, payload->segment_arena_dp);
		run_probe_loop(&window);
		window.Release();
	}
	else
	{
		run_probe_loop(nullptr);
	}
	if (op_state.cursor.probe_row_idx >= in_logical)
	{
		op_state.cursor.active_probe = false;
		op_state.cursor.current_input_drained = out.count > 0;
		op_state.cursor.build_row_idx = HASH_JOIN_INVALID_ROW;
		op_state.cursor.have_build_cursor = false;
		op_state.cursor.probe_salt = 0;
		op_state.cursor.probe_matched = false;
		op_state.cursor.probe_key_null = false;
	}
	if (out.count > 0 && pg_yaap::GetExecRuntimeConfig().trace_execution_path)
		ereport(DEBUG1,
			(errmsg("pg_yaap hashjoin execute worker=%d probe_rows=%u out_rows=%u matched_rows=%u build_rows=%u key_width=%u payload_width=%u",
				ctx.worker_index,
				in.count,
				out.count,
				matched_rows,
				is_segmented_build ? payload->segmented_row_count :
					pg_atomic_read_u32(&build_keys->row_count),
				build_key_layout->row_width,
				build_row_layout->row_width)));
	op_state.initialized = true;

	return out.count > 0 ? OperatorResultType::HAVE_MORE_OUTPUT : OperatorResultType::NEED_MORE_INPUT;
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
