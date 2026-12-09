#pragma once

/*
 * Plan-time cache held inside OptimizerPlanBundle:
 *   1. Heap-backed compiled filter expression programs (`filter_cache`) for
 *      repeated lowering across multi-epoch / cache-miss executions.
 *   2. Parameter-shape-independent FrozenCompiledPlan image built once during
 *      PreCompileOptimizerPlan on the C++ aligned heap so repeated EXECUTE /
 *      PreparedStatement runs clone the frozen plan image without re-lowering.
 *   3. Collected RuntimeParamSpecs referenced by the plan.
 */

#include <cstdint>
#include <map>
#include <tuple>
#include <vector>

#include "expression/expr_executor.hpp"
#include "plan/compiled_plan_arena.hpp"
#include "types/logical_type.hpp"

namespace pg_yaap {

struct FilterCacheInputKey {
	uint16_t                 chunk_slot = 0;
	yaap::core::PhysicalType storage_phys = yaap::core::PhysicalType::INVALID;
	yaap::core::LogicalTypeId type_id = yaap::core::LogicalTypeId::INVALID;
	uint8_t                  type_flags = 0;
	int8_t                   type_scale = 0;
	bool                     has_primary = false;
	size_t                   primary_table_idx = 0;
	size_t                   primary_col_idx = 0;

	bool operator<(const FilterCacheInputKey &o) const noexcept
	{
		return std::tie(chunk_slot, storage_phys, type_id, type_flags,
		                type_scale, has_primary, primary_table_idx, primary_col_idx) <
		       std::tie(o.chunk_slot, o.storage_phys, o.type_id, o.type_flags,
		                o.type_scale, o.has_primary, o.primary_table_idx, o.primary_col_idx);
	}
};

struct FilterCacheKey {
	std::vector<const void *>        expr_ptrs;
	std::vector<FilterCacheInputKey> inputs;

	bool operator<(const FilterCacheKey &o) const noexcept
	{
		if (expr_ptrs != o.expr_ptrs)
			return expr_ptrs < o.expr_ptrs;
		return inputs < o.inputs;
	}
};

struct PreCompiledExprProgramEntry {
	std::vector<yaap::core::BoundExprDesc>             exprs;
	std::vector<yaap::core::SerializedExprStep>        steps;
	std::vector<yaap::core::StepOperand>               extra_args;
	std::vector<char>                                  const_bytes;
	std::vector<yaap::core::SerializedFunctionBinding> func_bindings;
	std::vector<uint8_t>                               host_func_blob;

	void StoreFrom(const yaap::core::ExprProgram &src)
	{
		exprs.assign(src.exprs.begin(), src.exprs.end());
		steps.assign(src.steps.begin(), src.steps.end());
		extra_args.assign(src.extra_args.begin(), src.extra_args.end());
		const_bytes.assign(src.const_bytes.begin(), src.const_bytes.end());
		func_bindings.assign(src.func_bindings.begin(), src.func_bindings.end());
		host_func_blob.assign(src.host_func_blob.begin(), src.host_func_blob.end());
	}

	void RestoreTo(yaap::core::ExprProgram &dst) const
	{
		dst.ClearResolvedBindings();
		dst.exprs.assign(exprs.begin(), exprs.end());
		dst.steps.assign(steps.begin(), steps.end());
		dst.extra_args.assign(extra_args.begin(), extra_args.end());
		dst.const_bytes.assign(const_bytes.begin(), const_bytes.end());
		dst.func_bindings.assign(func_bindings.begin(), func_bindings.end());
		dst.host_func_blob.assign(host_func_blob.begin(), host_func_blob.end());
	}
};

struct PreCompiledPlanCache {
	mutable std::map<FilterCacheKey, PreCompiledExprProgramEntry> filter_cache;
	mutable uint64_t cache_hits = 0;
	mutable uint64_t cache_misses = 0;
	std::vector<yaap::core::RuntimeParamSpec> param_specs;

	yaap::core::FrozenCompiledPlan cached_plan;
	bool cached_multi_worker = false;
	bool cached_partition_probe = false;
};

} /* namespace pg_yaap */
