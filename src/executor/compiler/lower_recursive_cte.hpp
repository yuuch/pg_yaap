#pragma once

/*
 * compiler/lower_recursive_cte.hpp
 *
 * Host-free physical plan inspection, dry-run validation, and per-branch
 * FrozenCompiledPlan compilation helpers for WITH RECURSIVE queries.
 * Multi-epoch runtime fixpoint orchestration lives in the host extension
 * recursive driver + src/executor/runtime/recursive/.
 */

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "compiler/optimizer_plan_bundle.hpp"
#include "compiler/pipeline_compiler.hpp"

namespace pg_yaap {

bool PlanContainsRecursiveCte(const OptimizerPlanBundle &bundle);

bool NodeContainsRecursiveCte(const yaap::PhysicalOperator *op) noexcept;

bool TryExtractDirectOuterCteRowCap(const yaap::PhysicalOperator *consumer,
                                    yaap::TableIndex cte_table_idx,
                                    uint64_t &out_row_cap) noexcept;

bool BuildRecursiveCteScanSchemaAndLayout(
    const yaap::PhysicalRecursiveCTE &rec,
    const yaap::core::TypeRegistry &reg,
    std::vector<pipeline::ColumnSchema> &out_schema,
    pipeline::TupleDataLayoutSpec &out_layout);

yaap::core::FrozenCompiledPlan CompileRecursiveBranchEpochPlan(
    const yaap::PhysicalOperator &branch_op,
    const std::vector<yaap::ColumnBinding> &expected_bindings,
    const std::vector<pipeline::ColumnSchema> &target_schema,
    const pipeline::TupleDataLayoutSpec &scan_layout,
    const OptimizerPlanBundle &bundle,
    const std::map<size_t, ExternalCteSpool> &external_ctes,
    const yaap::core::RuntimeValueResolver *runtime_resolver,
    std::vector<yaap::core::RuntimeParamSpec> &inout_param_specs,
    std::string *out_failure_reason = nullptr);

yaap::core::FrozenCompiledPlan CompileExternalMaterializedCteEpochPlan(
    const yaap::PhysicalMaterializedCTE &cte,
    const OptimizerPlanBundle &bundle,
    const std::map<size_t, ExternalCteSpool> &external_ctes,
    const yaap::core::RuntimeValueResolver *runtime_resolver,
    std::vector<yaap::core::RuntimeParamSpec> &inout_param_specs,
    pipeline::TupleDataLayoutSpec &out_layout,
    std::vector<pipeline::ColumnSchema> &out_schema,
    uint32_t &out_estimated_groups,
    std::string *out_failure_reason = nullptr);

using ExternalSpoolHandleList = std::vector<std::pair<uint64_t, uint64_t>>;

struct RecursivePlanExecutionHost {
	std::function<bool(const std::vector<yaap::core::RuntimeParamSpec> &)> publish_runtime_params;
	std::function<bool(bool owns_segments, uint64_t &out_spool_handle)> alloc_retained_spool;
	std::function<bool(yaap::core::FrozenCompiledPlan &&epoch_plan,
	                   bool is_final_output_epoch,
	                   const ExternalSpoolHandleList &external_spools)> run_epoch;
	std::function<bool(const pipeline::TupleDataLayoutSpec &scan_layout,
	                   bool union_all,
	                   bool has_outer_row_cap,
	                   uint64_t outer_row_cap,
	                   const std::function<bool(uint64_t round0_handle)> &run_anchor,
	                   const std::function<void(uint64_t working_handle)> &bind_working,
	                   const std::function<void()> &unbind_working,
	                   const std::function<yaap::core::FrozenCompiledPlan()> &compile_step,
	                   const std::function<bool(const yaap::core::FrozenCompiledPlan &, uint64_t out_handle)> &run_step,
	                   uint64_t &out_accum_handle)> run_fixpoint;
};

bool DriveRecursiveOptimizerPlan(const OptimizerPlanBundle &bundle,
                                 bool requires_leader_only,
                                 const yaap::core::RuntimeValueResolver *runtime_resolver,
                                 const RecursivePlanExecutionHost &host,
                                 std::string *out_failure_reason = nullptr);

}  // namespace pg_yaap
