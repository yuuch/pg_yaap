#pragma once

/*
 * compiler/lower_recursive_cte.hpp
 *
 * Host-free physical plan inspection, dry-run validation, and per-branch
 * FrozenCompiledPlan compilation helpers for WITH RECURSIVE queries.
 * Multi-epoch runtime fixpoint orchestration lives strictly outside
 * src/executor/compiler/.
 */

#include <cstdint>
#include <map>
#include <string>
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
    bool force_leader_only,
    const std::map<size_t, ExternalCteSpool> &external_ctes,
    const yaap::core::RuntimeValueResolver *runtime_resolver,
    std::vector<yaap::core::RuntimeParamSpec> &inout_param_specs,
    std::string *out_failure_reason = nullptr,
    const PrunedScanPartitionMap *pruned_scan_partitions = nullptr);

yaap::core::FrozenCompiledPlan CompileExternalMaterializedCteEpochPlan(
    const yaap::PhysicalMaterializedCTE &cte,
    const OptimizerPlanBundle &bundle,
    bool force_leader_only,
    const std::map<size_t, ExternalCteSpool> &external_ctes,
    const yaap::core::RuntimeValueResolver *runtime_resolver,
    std::vector<yaap::core::RuntimeParamSpec> &inout_param_specs,
    pipeline::TupleDataLayoutSpec &out_layout,
    std::vector<pipeline::ColumnSchema> &out_schema,
    uint32_t &out_estimated_groups,
    std::string *out_failure_reason = nullptr,
    const PrunedScanPartitionMap *pruned_scan_partitions = nullptr);

}  // namespace pg_yaap
