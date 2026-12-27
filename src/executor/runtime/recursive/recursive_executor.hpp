#pragma once

/*
 * runtime/recursive/recursive_executor.hpp
 *
 * Top-level runtime session driver for multi-epoch recursive CTE queries.
 * Manages PipelineEpochRunner lifetime and RAII RecursiveSpoolTracker cleanup
 * while delegating plan-tree traversal and branch lowering to caller callbacks.
 */

extern "C" {
#include "postgres.h"
#include "executor/executor.h"
}

#include <cstddef>
#include <cstdint>
#include <utility>

#include "common/callable_ref.hpp"
#include "common/query_state.hpp"
#include "runtime/recursive/recursive_iteration.hpp"

namespace pg_yaap::pipeline::recursive {

using RecursiveSessionCallback = CallableRef<bool(PipelineEpochRunner &runner,
                                                  RecursiveSpoolTracker &tracker)>;

bool RunRecursiveExecutionSession(QueryDesc *queryDesc,
                                  PgYaapQueryState *state,
                                  const RecursiveSpoolOps &spool_ops,
                                  RecursiveSessionCallback session_cb,
                                  const char **failure_reason);

bool PrepareAndRunEpochPlan(PipelineEpochRunner &runner,
                            yaap::core::FrozenCompiledPlan &&epoch_plan,
                            bool is_final_output_epoch,
                            const std::pair<uint64_t, uint64_t> *external_spools,
                            size_t n_external_spools);

bool SerializeLayoutAndRunFixpoint(
    PipelineEpochRunner &runner,
    RecursiveSpoolTracker &tracker,
    const TupleDataLayoutSpec &scan_layout,
    bool union_all,
    bool has_outer_row_cap,
    uint64_t outer_row_cap,
    CallableRef<bool(uint64_t round0_handle)> run_anchor,
    CallableRef<void(uint64_t working_handle)> bind_working,
    CallableRef<void()> unbind_working,
    CallableRef<yaap::core::FrozenCompiledPlan()> compile_step,
    CallableRef<bool(const yaap::core::FrozenCompiledPlan &, uint64_t out_handle)> run_step,
    uint64_t &out_accum_handle);

}  // namespace pg_yaap::pipeline::recursive
