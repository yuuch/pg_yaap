#pragma once

/*
 * compiler/pipeline_compiler.hpp
 *
 * Direct PhysicalOperator -> FrozenCompiledPlan compiler interface.
 * Strictly free of host executor descriptors, host callbacks, and runtime
 * DSM/DSA handles.
 */

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

#include "compiler/optimizer_plan_bundle.hpp"
#include "expression/expr_compiler.hpp"
#include "plan/compiled_plan_arena.hpp"
#include "row_store/tuple_data_layout.hpp"
#include "runtime/plan/operator_descriptor.hpp"

namespace pg_yaap {

using PrunedScanPartitionMap =
	std::unordered_map<const yaap::PhysicalTableScan *, std::vector<yaap::PartitionLeafSpec>>;

struct ExternalCteSpool {
	pipeline::TupleDataLayoutSpec       layout{};
	uint64_t                            payload_dp = 0;
	uint64_t                            external_key = 0;
	std::vector<pipeline::ColumnSchema> output_schema;
	uint32_t                            estimated_groups = 0;
};

bool
CanReusePrecompiledPlan(const OptimizerPlanBundle &bundle) noexcept;

std::vector<yaap::core::RuntimeParamSpec>
GetPrecompiledParamSpecs(const OptimizerPlanBundle &bundle);

yaap::core::FrozenCompiledPlan
CompileOptimizerPlan(const OptimizerPlanBundle &bundle,
                     const yaap::core::RuntimeValueResolver *runtime_resolver,
                     std::vector<yaap::core::RuntimeParamSpec> &out_param_specs,
                     std::string *out_failure_reason = nullptr,
                     const PrunedScanPartitionMap *pruned_scan_partitions = nullptr);

yaap::core::FrozenCompiledPlan
CompileOptimizerPlanWithExternalCtes(
    const OptimizerPlanBundle &bundle,
    const yaap::core::RuntimeValueResolver *runtime_resolver,
    const std::map<size_t, ExternalCteSpool> *external_ctes,
    std::vector<yaap::core::RuntimeParamSpec> &out_param_specs,
    std::string *out_failure_reason = nullptr,
    const PrunedScanPartitionMap *pruned_scan_partitions = nullptr);

bool
PreCompileOptimizerPlan(
    OptimizerPlanBundle &bundle,
    std::string *out_failure_reason = nullptr,
    yaap::core::ChunkMemoryResource plan_cache_res =
        yaap::core::ChunkMemoryResource::FromOps(
            &yaap::core::DefaultChunkAllocatorOps(), nullptr),
    const PrunedScanPartitionMap *pruned_scan_partitions = nullptr);

std::string
DescribeOptimizerPlan(const OptimizerPlanBundle &bundle);

void
VerifyCompiledPlanInvariants(const yaap::core::FrozenCompiledPlan &plan,
                             size_t expected_output_cols = 0,
                             bool require_output_sink = true);

}  // namespace pg_yaap
