#pragma once

/*
 * runtime/operator_factory.hpp
 *
 * Symmetric Leader & Background Worker operator reconstruction and factory
 * boundary. `operator_factory.cpp` is the single file in `runtime/` permitted
 * to include concrete `operators/...` headers.
 */

extern "C" {
#include "postgres.h"
#include "utils/dsa.h"
}

#include <cstdint>
#include <memory>

#include "common/memory.hpp"
#include "runtime/leader_output_session.hpp"
#include "runtime/plan/operator_descriptor.hpp"
#include "runtime/plan/pipeline_spec.hpp"
#include "runtime/plan_publication.hpp"
#include "runtime/runtime_filter_state.hpp"
#include "runtime/shared_channel_state.hpp"

namespace pg_yaap::pipeline {

struct ExecCtx;
struct Pipeline;
struct PipelineSharedControl;

namespace recursive {
struct RecursiveSpoolOps;
}  // namespace recursive

std::unique_ptr<AbstractLeaderOutputSession> CreateLeaderOutputSession(MemoryContext mcxt);

recursive::RecursiveSpoolOps CreateRecursiveMaterializeSpoolOps();

dsa_pointer AllocateStageAuxState(OpKind kind,
                                  bool is_source_stage,
                                  dsa_area *dsa);

dsa_pointer AllocateChannelSharedPayload(
	const SharedChannelSpec &spec,
	dsa_area *dsa,
	const ExternalSpoolMap *external_spools,
	uint32_t &out_borrowed);

void AppendOperatorCustomStats(OpKind kind,
                               dsa_area *dsa,
                               dsa_pointer payload_dp,
                               PgString &out);

/* Symmetric Leader & Background Worker kernel attachment entry point. */
void AttachOperatorKernels(const void                          *plan_image_base,
                           uint32_t                             plan_image_bytes,
                           PipelineSharedControl               *ctl,
                           ExecCtx                             &exec_ctx,
                           PgVector<std::unique_ptr<Pipeline>> &out);

}  // namespace pg_yaap::pipeline
