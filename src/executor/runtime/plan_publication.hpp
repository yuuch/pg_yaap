#pragma once

/*
 * runtime/plan_publication.hpp
 *
 * CompiledPlanImage shared-memory publication, evaluated runtime parameter
 * serialization, and shared-channel payload descriptor helpers.
 */

#include <cstddef>
#include <cstdint>

#include "common/exec_host_runtime.hpp"
#include "common/memory.hpp"
#include "common/query_state.hpp"
#include "expression/expr_compiler.hpp"
#include "plan/compiled_plan_arena.hpp"
#include "row_store/tuple_data_layout.hpp"
#include "runtime/plan/compiled_plan_header.hpp"
#include "runtime/runtime_filter_state.hpp"
#include "runtime/shared_channel_state.hpp"
#include "types/value.hpp"

namespace pg_yaap::pipeline {

class ExecOperator;
struct PipelineSharedControl;

using ExternalSpoolMap = PgUnorderedMap<uint64_t, YaapShmemPtr>;

void         StoreSharedPayloadOnDescriptor(const ExecOperator *op, YaapShmemPtr dp);
YaapShmemPtr LoadSharedPayloadFromDescriptor(const ExecOperator *op);
void         ClearSharedPayloadOnDescriptor(const ExecOperator *op);

YaapShmemPtr SerializeTupleDataLayout(const TupleDataLayoutSpec &spec, YaapShmemArea *dsa);
YaapShmemPtr CloneTupleDataLayoutInDsa(const TupleDataLayout *src, YaapShmemArea *dsa);

bool PublishEvaluatedRuntimeParamsInShmem(YaapShmemArea *dsa,
                                          PipelineSharedControl *control,
                                          const yaap::core::RuntimeParamSpec *specs,
                                          const yaap::core::Value *values,
                                          size_t count);

bool PublishEvaluatedRuntimeParams(PgYaapQueryState *state,
                                   const yaap::core::RuntimeParamSpec *specs,
                                   const yaap::core::Value *values,
                                   size_t count);

const void *PublishPlanImage(const yaap::core::FrozenCompiledPlan &plan,
                             YaapShmemArea *dsa,
                             PipelineSharedControl *ctl,
                             const ExternalSpoolMap *external_spools = nullptr);

bool FindPublishedOutputSink(YaapShmemArea *dsa,
                             const PipelineSharedControl *ctl,
                             uint32_t &out_meta_pipeline_id,
                             const SchemaDescriptor *&out_schema,
                             const TupleDataLayout *&out_layout,
                             YaapShmemPtr &out_layout_dp,
                             YaapShmemPtr &out_payload_dp);

const void *ResolvePlanImageBase(YaapShmemArea *dsa,
                                 const PipelineSharedControl *ctl);

void FreePublishedPlanImage(YaapShmemArea *dsa,
                            PipelineSharedControl *ctl);

}  // namespace pg_yaap::pipeline
