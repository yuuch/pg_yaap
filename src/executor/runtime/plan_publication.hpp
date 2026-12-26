#pragma once

/*
 * runtime/plan_publication.hpp
 *
 * CompiledPlanImage DSA publication, evaluated runtime parameter DSA
 * serialization, and shared-channel payload descriptor helpers. Free of
 * concrete operator headers and PostgreSQL lock-manager / EState internals.
 */

extern "C" {
#include "postgres.h"
#include "utils/dsa.h"
}

#include <cstddef>
#include <cstdint>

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

using ExternalSpoolMap = PgUnorderedMap<uint64_t, dsa_pointer>;

void        StoreSharedPayloadOnDescriptor(const ExecOperator *op, dsa_pointer dp);
dsa_pointer LoadSharedPayloadFromDescriptor(const ExecOperator *op);
void        ClearSharedPayloadOnDescriptor(const ExecOperator *op);

dsa_pointer SerializeTupleDataLayout(const TupleDataLayoutSpec &spec, dsa_area *dsa);
dsa_pointer CloneTupleDataLayoutInDsa(const TupleDataLayout *src, dsa_area *dsa);

bool PublishEvaluatedRuntimeParams(PgYaapQueryState *state,
                                   const yaap::core::RuntimeParamSpec *specs,
                                   const yaap::core::Value *values,
                                   size_t count);

const void *PublishPlanImage(const yaap::core::FrozenCompiledPlan &plan,
                             dsa_area *dsa,
                             PipelineSharedControl *ctl,
                             const ExternalSpoolMap *external_spools = nullptr);

bool FindPublishedOutputSink(dsa_area *dsa,
                             const PipelineSharedControl *ctl,
                             uint32_t &out_meta_pipeline_id,
                             const SchemaDescriptor *&out_schema,
                             const TupleDataLayout *&out_layout,
                             dsa_pointer &out_layout_dp,
                             dsa_pointer &out_payload_dp);

const void *ResolvePlanImageBase(dsa_area *dsa,
                                 const PipelineSharedControl *ctl);

void FreePublishedPlanImage(dsa_area *dsa,
                            PipelineSharedControl *ctl);

}  // namespace pg_yaap::pipeline
