#pragma once

/*
 * runtime/operator_factory.hpp
 *
 * Symmetric Leader & Background Worker operator reconstruction and factory
 * boundary. `operator_factory.cpp` reconstructs all standalone non-leaf
 * operators directly and delegates leaf host scan/sink operators through
 * `EdgeOperatorFactoryOps` registered by the host glue layer.
 */

#include <cstdint>
#include <memory>

#include "common/exec_host_runtime.hpp"
#include "common/memory.hpp"
#include "runtime/leader_output_session.hpp"
#include "runtime/plan/operator_descriptor.hpp"
#include "runtime/plan/pipeline_spec.hpp"
#include "runtime/plan_publication.hpp"
#include "runtime/runtime_filter_state.hpp"
#include "runtime/shared_channel_state.hpp"

namespace pg_yaap::pipeline {

class ExecOperator;
struct ExecCtx;
struct Pipeline;
struct PipelineSharedControl;

namespace recursive {
struct RecursiveSpoolOps;
}  // namespace recursive

struct EdgeOperatorReconstructContext {
	const uint8_t *plan_image_base = nullptr;
	uint32_t plan_image_bytes = 0;
	YaapShmemPtr aligned_base_dp = kInvalidShmemPtr;
	YaapShmemPtr primary_payload_dp = kInvalidShmemPtr;
	const SharedChannelState *channels = nullptr;
	uint32_t num_channels = 0;
	const YaapShmemPtr *runtime_filters = nullptr;
	uint32_t num_runtime_filters = 0;
};

struct EdgeOperatorFactoryOps {
	std::unique_ptr<ExecOperator> (*reconstruct_scan_op)(
		const OpDescriptor &op,
		const EdgeOperatorReconstructContext &rctx,
		ExecCtx &ctx) = nullptr;
	std::unique_ptr<ExecOperator> (*reconstruct_sink_op)(
		const OpDescriptor &op,
		const EdgeOperatorReconstructContext &rctx,
		ExecCtx &ctx) = nullptr;
	std::unique_ptr<AbstractLeaderOutputSession> (*create_leader_output_session)(
		YaapMemoryContext mcxt) = nullptr;
	YaapShmemPtr (*allocate_output_channel_payload)(YaapShmemArea *dsa) = nullptr;
	void (*append_scan_custom_stats)(OpKind kind,
	                                 YaapShmemArea *dsa,
	                                 YaapShmemPtr payload_dp,
	                                 PgString &out) = nullptr;
};

void RegisterEdgeOperatorFactoryOps(const EdgeOperatorFactoryOps &ops) noexcept;
const EdgeOperatorFactoryOps &GetEdgeOperatorFactoryOps() noexcept;

std::unique_ptr<AbstractLeaderOutputSession> CreateLeaderOutputSession(YaapMemoryContext mcxt);

recursive::RecursiveSpoolOps CreateRecursiveMaterializeSpoolOps();

YaapShmemPtr AllocateStageAuxState(OpKind kind,
                                   bool is_source_stage,
                                   YaapShmemArea *dsa);

YaapShmemPtr AllocateChannelSharedPayload(
	const SharedChannelSpec &spec,
	YaapShmemArea *dsa,
	const ExternalSpoolMap *external_spools,
	uint32_t &out_borrowed);

void AppendOperatorCustomStats(OpKind kind,
                               YaapShmemArea *dsa,
                               YaapShmemPtr payload_dp,
                               PgString &out);

/* Symmetric Leader & Background Worker kernel attachment entry point. */
void AttachOperatorKernels(const void                          *plan_image_base,
                           uint32_t                             plan_image_bytes,
                           PipelineSharedControl               *ctl,
                           ExecCtx                             &exec_ctx,
                           PgVector<std::unique_ptr<Pipeline>> &out);

}  // namespace pg_yaap::pipeline
