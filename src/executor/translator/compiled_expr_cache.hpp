#pragma once

#include <cstdint>
#include <unordered_map>
#include <vector>

#include "expression/eval_batch.hpp"
#include "expression/expr_compiler.hpp"

namespace pg_yaap {

/*
 * Standard-allocator POD copy of yaap::core::ExprProgram.
 * Never holds CoreHostAllocator (palloc) buffers, so it safely outlives
 * per-query PostgreSQL MemoryContexts inside CachedPlan / OptimizerPlanBundle.
 */
struct PreCompiledExprProgramEntry {
	std::vector<yaap::core::BoundExprDesc>             exprs;
	std::vector<yaap::core::SerializedExprStep>        steps;
	std::vector<yaap::core::StepOperand>               extra_args;
	std::vector<char>                                  const_bytes;
	std::vector<yaap::core::SerializedFunctionBinding> func_bindings;
	std::vector<uint8_t>                               host_func_blob;
	yaap::core::ExprCompileResult                      result{};
	uint8_t                                            next_slot_after = 0;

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
		dst = yaap::core::ExprProgram{};
		dst.exprs.assign(exprs.begin(), exprs.end());
		dst.steps.assign(steps.begin(), steps.end());
		dst.extra_args.assign(extra_args.begin(), extra_args.end());
		dst.const_bytes.assign(const_bytes.begin(), const_bytes.end());
		dst.func_bindings.assign(func_bindings.begin(), func_bindings.end());
		dst.host_func_blob.assign(host_func_blob.begin(), host_func_blob.end());
	}
};

/*
 * Plan-time compiled expression & runtime-parameter cache attached to
 * OptimizerPlanBundle. Populated in planner_hook (PreCompileOptimizerPlan)
 * so repeated EXECUTE calls on a CachedPlan and repeated WITH RECURSIVE
 * fixpoint rounds reuse compiled ExprProgram bytecode without re-lowering
 * expressions from AST.
 */
struct PreCompiledPlanCache {
	std::vector<yaap::core::RuntimeParamSpec>                         param_specs;
	mutable std::unordered_map<uint64_t, PreCompiledExprProgramEntry> filter_cache;
	mutable std::unordered_map<uint64_t, PreCompiledExprProgramEntry> expr_cache;
	mutable uint64_t                                                  cache_hits = 0;
	mutable uint64_t                                                  cache_misses = 0;
	bool                                                              params_sealed = false;

	static inline uint64_t
	HashMix(uint64_t h, uint64_t v) noexcept
	{
		h ^= v;
		h *= 1099511628211ULL;
		return h;
	}
};

}  // namespace pg_yaap
