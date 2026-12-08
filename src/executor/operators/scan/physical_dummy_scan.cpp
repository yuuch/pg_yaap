#include "operators/scan/physical_dummy_scan.hpp"

extern "C" {
#include "postgres.h"
#include "utils/elog.h"
}

#include <algorithm>

#include "row_store/tuple_data_ops.hpp"
#include "runtime/execution_slots.hpp"
#include "runtime/meta_pipeline.hpp"
#include "types/decimal.hpp"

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
	const SchemaDescriptor    *schema = nullptr;
	const TupleDataLayout     *layout = nullptr;
	const TupleDataCollection *tdc = nullptr;
	ValuesScanSharedPayload   *payload = nullptr;
};

class ValuesScanLocalSourceState final : public LocalSourceState {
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

}  /* namespace */

int
PhysicalDummyScan::MaxThreads(ExecCtx &ctx) const
{
	(void) ctx;
	return 1;
}

void
PhysicalDummyScan::BuildPipelines(Pipeline &current, MetaPipeline &meta)
{
	meta.SetSource(current, *this);
}

std::unique_ptr<GlobalSourceState>
PhysicalDummyScan::GetGlobalSourceState(ExecCtx &ctx)
{
	auto state = std::make_unique<DummyScanGlobalSourceState>();
	const dsa_pointer payload_dp = DsaPointerIsValid(shared_payload_dp_)
		? shared_payload_dp_
		: LoadSharedPayloadFromDescriptor(this);
	state->payload = ResolveDummyPayload(ctx.dsa, payload_dp);
	if (state->payload == nullptr)
	{
		const dsa_pointer fresh_dp = dsa_allocate0(ctx.dsa, sizeof(DummyScanSharedPayload));
		state->payload = ResolveDummyPayload(ctx.dsa, fresh_dp);
		pg_atomic_init_u32(&state->payload->emitted, 0);
		shared_payload_dp_ = fresh_dp;
		StoreSharedPayloadOnDescriptor(this, fresh_dp);
	}
	return state;
}

std::unique_ptr<LocalSourceState>
PhysicalDummyScan::GetLocalSourceState(ExecCtx &ctx, GlobalSourceState &gstate)
{
	(void) ctx;
	(void) gstate;
	return std::make_unique<DummyScanLocalSourceState>();
}

SourceResultType
PhysicalDummyScan::GetData(ExecCtx &ctx, PipelineChunk &out, OperatorSourceInput &input)
{
	(void) ctx;
	auto &global = static_cast<DummyScanGlobalSourceState &>(input.global_state);
	if (global.payload == nullptr)
		elog(ERROR, "pg_yaap: dummy scan shared payload not initialized");
	if (pg_atomic_exchange_u32(&global.payload->emitted, 1) != 0)
		return SourceResultType::FINISHED;

	out.reset();
	out.uint8_columns[0][0] = 1;
	out.set_valid(0, 0);
	out.count = 1;
	return SourceResultType::HAVE_MORE_OUTPUT;
}

int
PhysicalValuesScan::MaxThreads(ExecCtx &ctx) const
{
	const dsa_pointer payload_dp = DsaPointerIsValid(shared_payload_dp_)
		? shared_payload_dp_
		: LoadSharedPayloadFromDescriptor(this);
	ValuesScanSharedPayload *payload = ResolveValuesPayload(ctx.dsa, payload_dp);
	if (payload == nullptr || payload->total_rows <= PIPELINE_DEFAULT_CHUNK_SIZE)
		return 1;
	const uint32_t max_chunks = (payload->total_rows + PIPELINE_DEFAULT_CHUNK_SIZE - 1u) /
		PIPELINE_DEFAULT_CHUNK_SIZE;
	return std::max(1, std::min(static_cast<int>(ExecutionWorkerCount(ctx)),
		static_cast<int>(max_chunks)));
}

void
PhysicalValuesScan::BuildPipelines(Pipeline &current, MetaPipeline &meta)
{
	meta.SetSource(current, *this);
}

std::unique_ptr<GlobalSourceState>
PhysicalValuesScan::GetGlobalSourceState(ExecCtx &ctx)
{
	auto state = std::make_unique<ValuesScanGlobalSourceState>();
	const dsa_pointer payload_dp = DsaPointerIsValid(shared_payload_dp_)
		? shared_payload_dp_
		: LoadSharedPayloadFromDescriptor(this);
	state->payload = ResolveValuesPayload(ctx.dsa, payload_dp);
	if (state->payload == nullptr)
		elog(ERROR, "pg_yaap: values scan shared payload not initialized");

	const dsa_pointer schema_dp = DsaPointerIsValid(output_schema_dp_)
		? output_schema_dp_
		: (desc_ != nullptr ? desc_->body.values_scan.output_schema : InvalidDsaPointer);
	const dsa_pointer layout_dp = DsaPointerIsValid(layout_dp_)
		? layout_dp_
		: (desc_ != nullptr ? desc_->body.values_scan.layout : InvalidDsaPointer);
	const dsa_pointer tdc_dp = DsaPointerIsValid(tdc_dp_)
		? tdc_dp_
		: (desc_ != nullptr ? desc_->body.values_scan.tdc : InvalidDsaPointer);

	state->schema = DsaPointerIsValid(schema_dp)
		? static_cast<const SchemaDescriptor *>(dsa_get_address(ctx.dsa, schema_dp))
		: nullptr;
	state->layout = DsaPointerIsValid(layout_dp)
		? static_cast<const TupleDataLayout *>(dsa_get_address(ctx.dsa, layout_dp))
		: nullptr;
	state->tdc = DsaPointerIsValid(tdc_dp)
		? static_cast<const TupleDataCollection *>(dsa_get_address(ctx.dsa, tdc_dp))
		: nullptr;
	if (state->schema == nullptr || state->layout == nullptr || state->tdc == nullptr)
		elog(ERROR, "pg_yaap: values scan descriptor missing schema/layout/tdc");
	return state;
}

std::unique_ptr<LocalSourceState>
PhysicalValuesScan::GetLocalSourceState(ExecCtx &ctx, GlobalSourceState &gstate)
{
	(void) ctx;
	(void) gstate;
	return std::make_unique<ValuesScanLocalSourceState>();
}

SourceResultType
PhysicalValuesScan::GetData(ExecCtx &ctx, PipelineChunk &out, OperatorSourceInput &input)
{
	(void) ctx;
	auto &global = static_cast<ValuesScanGlobalSourceState &>(input.global_state);
	if (global.payload == nullptr || global.tdc == nullptr || global.layout == nullptr ||
		global.schema == nullptr)
		elog(ERROR, "pg_yaap: values scan state not initialized");

	const uint32_t total = global.payload->total_rows;
	const uint32_t start = pg_atomic_fetch_add_u32(&global.payload->next_row,
		PIPELINE_DEFAULT_CHUNK_SIZE);
	if (start >= total)
		return SourceResultType::FINISHED;

	if (global.payload->has_decimal_special != 0)
		yaap::core::decimal_special::Note();

	out.reset();
	const uint32_t end = std::min<uint32_t>(total, start + PIPELINE_DEFAULT_CHUNK_SIZE);
	for (uint32_t r = start; r < end; ++r)
	{
		const uint8_t *row_ptr = TupleDataCollectionGetRowConst(global.tdc, r);
		Gather(global.layout, global.tdc, row_ptr, out, out.count);
		++out.count;
	}
	if (global.payload->has_decimal_special != 0)
	{
		for (uint16_t c = 0; c < global.schema->n_columns; ++c)
		{
			if (ColumnSchemaIsDecimal(global.schema->columns[c]))
				out.set_dec_may_have_special(global.schema->columns[c].chunk_slot);
		}
	}
	return SourceResultType::HAVE_MORE_OUTPUT;
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
