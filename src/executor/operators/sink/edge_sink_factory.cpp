#include "operators/sink/edge_sink_factory.hpp"

#include "operators/sink/output_sink.hpp"
#include "postgres/compat/pg_compat.h"
#include "postgres/compat/pg_cpp_guard.hpp"
#include "runtime/plan/compiled_plan_header.hpp"

namespace pg_yaap::pipeline {

namespace {

std::unique_ptr<ExecOperator>
ReconstructPgSinkOperator(const OpDescriptor &op,
                          const EdgeOperatorReconstructContext &rctx,
                          ExecCtx &ctx)
{
	if (op.kind != OpKind::OUTPUT)
		return nullptr;

	return MakePgUnique<OutputSink>(
		ctx.mcxt,
		ResolveArenaSchema(rctx.plan_image_base, rctx.plan_image_bytes, op.body.output.input_schema),
		ResolveArenaLayout(rctx.plan_image_base, rctx.plan_image_bytes, op.body.output.layout),
		ResolveArenaDsaPointer(rctx.aligned_base_dp, op.body.output.layout),
		rctx.primary_payload_dp);
}

std::unique_ptr<AbstractLeaderOutputSession>
CreatePgLeaderOutputSession(YaapMemoryContext mcxt)
{
	return MakePgUnique<LeaderOutputSession>(mcxt);
}

YaapShmemPtr
AllocatePgOutputChannelPayload(YaapShmemArea *dsa)
{
	const dsa_pointer payload_dp = yaap::postgres::InvokePgKernelCall([&]() {
		return dsa_allocate0(dsa, sizeof(OutputSharedPayload));
	});
	auto *op = static_cast<OutputSharedPayload *>(dsa_get_address(dsa, payload_dp));
	const int tranche_id = yaap::postgres::InvokePgKernelCall([]() {
		return pg_yaap_compat_executor_lwlock_tranche_id();
	});
	LWLockInitialize(&op->mutex, tranche_id);
	YaapAtomicInit(&op->ready_slots_approx, 0);
	YaapAtomicInit(&op->receiver_done, 0);
	return static_cast<YaapShmemPtr>(payload_dp);
}

}  // namespace

void
PopulatePgEdgeSinkFactoryOps(EdgeOperatorFactoryOps &ops) noexcept
{
	ops.reconstruct_sink_op = ReconstructPgSinkOperator;
	ops.create_leader_output_session = CreatePgLeaderOutputSession;
	ops.allocate_output_channel_payload = AllocatePgOutputChannelPayload;
}

}  // namespace pg_yaap::pipeline
