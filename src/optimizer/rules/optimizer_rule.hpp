#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

namespace yaap {

class LogicalOperator;

enum class OptimizerPass : uint8_t {
	CONSTANT_SIMPLIFICATION = 0,
	MARK_JOIN_SIMPLIFICATION,
	OUTER_JOIN_SIMPLIFICATION,
	JOIN_PREDICATE_EXTRACTION,
	FILTER_PUSHDOWN,
	ONETIME_GATE_EXTRACTION,
	SINGLE_JOIN_PLACEMENT,
	EMPTY_RESULT_PULLUP,
	PREDICATE_PROPAGATION,
	WINDOW_RANK_PUSHDOWN,
	SCAN_FILTER_FOLDING,
	REMOVE_UNUSED_COLUMNS,
	EMPTY_PROJECTION_ELIMINATION,
	SEMI_JOIN_SIMPLIFICATION,
	JOIN_ORDER,
	EAGER_AGGREGATION,
	SCALAR_AGGREGATE_FUSION,
	CORRELATED_AGGREGATE_REUSE,
	SELF_JOIN_AGGREGATE_REWRITE,
	COMMON_SUBPLAN_ELIMINATION,
	LIMIT_PUSHDOWN,
	RESIDUAL_JOIN_FILTER_FOLDING,
	PREDICATE_ORDERING,
	PARTITION_PRUNING,
	JOIN_RUNTIME_FILTER,
	COUNT
};

constexpr uint64_t
OptimizerPassBit(OptimizerPass pass) noexcept
{
	return uint64_t{1} << static_cast<uint8_t>(pass);
}

constexpr uint64_t kAllOptimizerPassesMask =
	(uint64_t{1} << static_cast<uint8_t>(OptimizerPass::COUNT)) - 1;

const char *OptimizerPassName(OptimizerPass pass) noexcept;

/*
 * Parses a comma-separated list of optimizer pass names (case-insensitive,
 * supporting "all" to disable every LogicalOptimizer pass and "cse" as an alias
 * for "common_subplan_elimination"). Returns false and populates `err_token`
 * on an unrecognized token.
 */
bool ParseDisabledOptimizers(std::string_view csv,
							 uint64_t &out_mask,
							 std::string &err_token);

class OptimizerRule {
public:
	virtual ~OptimizerRule() = default;
	virtual OptimizerPass Pass() const = 0;
	virtual std::unique_ptr<LogicalOperator> Optimize(std::unique_ptr<LogicalOperator> plan) = 0;
	virtual std::unique_ptr<LogicalOperator> Optimize(std::unique_ptr<LogicalOperator> plan,
													  bool &changed)
	{
		changed = true;
		return Optimize(std::move(plan));
	}
};

}  // namespace yaap
