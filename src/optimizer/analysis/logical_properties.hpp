#pragma once

#include "optimizer/analysis/binding_analysis.hpp"
#include "optimizer/analysis/output_schema.hpp"

#include <cstddef>
#include <map>
#include <set>
#include <vector>

namespace yaap {

/*
 * Semantic cardinality bounds proven statically from logical plan structure.
 * Strictly separated from `LogicalOperator::estimated_cardinality` (which is a
 * heuristic cost-model estimate and must never justify semantic rewrites).
 */
struct CardinalityBounds {
	size_t min_rows = 0;
	bool has_upper_bound = false;
	size_t max_rows = 0;

	bool IsStaticallyEmpty() const noexcept
	{
		return has_upper_bound && max_rows == 0;
	}

	bool IsAtMostOneRow() const noexcept
	{
		return has_upper_bound && max_rows <= 1;
	}
};

struct LogicalProperties {
	std::vector<LogicalOutputColumn> output_columns;
	std::set<size_t> exposed_tables;
	std::set<BindingKey> referenced_bindings;
	CardinalityBounds cardinality_bounds;
	bool may_throw = true;
	bool contains_delim_get = false;
	bool contains_recursive_cte = false;
};

bool WindowHasRangeOffset(const WindowExprNode &we) noexcept;
bool WindowClausesMayThrow(const LogicalWindow &window) noexcept;
bool WindowExprMayThrow(const WindowExprNode &we) noexcept;
bool LogicalWindowTargetlistMayThrow(const LogicalProjection &proj,
									 const LogicalWindow &win) noexcept;
bool ProjectionExprRefsThrowingWindow(const Expression *expr, const LogicalOperator *child);
bool OperatorLocalConditionMayThrow(const LogicalOperator *op) noexcept;
bool ChildAncestorMayThrow(const LogicalOperator *op,
						   size_t child_idx,
						   bool base_anc_throwing) noexcept;
bool ShouldHoldRuntimeFoldedThrowingFilter(const Expression *expr,
										   bool sibling_may_gate,
										   bool strict_non_throwing = false) noexcept;

bool IsSubplanProvablyAtMostOneRow(const LogicalOperator *op);

bool IsSubtreeStaticallyEmpty(const LogicalOperator *op,
							  bool check_contradictory_conjuncts = true);

bool IsSubtreePullUpEmpty(const LogicalOperator *op, bool plan_time_only = false);

bool SubtreeBlocksSubqueryPullup(const LogicalOperator *op) noexcept;
bool IsUncorrelatedSingleJoinLink(const LogicalOperator *op) noexcept;

bool IsOnetimeGateOperator(const LogicalOperator *op) noexcept;
bool IsDummyRootedGateSubtree(const LogicalOperator *op,
							  bool include_row_gates_and_joins = false) noexcept;

bool IsSubplanGuaranteedNonThrowing(const LogicalOperator *op,
									bool allow_single_join_if_at_most_one = false,
									bool allow_setop_and_cte = true);

bool SubtreeContainsDelimGet(const LogicalOperator *op) noexcept;
bool SubtreeContainsRecursiveCte(const LogicalOperator *op) noexcept;
bool SubtreeUsesHostAdapterFunction(const LogicalOperator *op) noexcept;

void CollectKnownOutputConstants(
	const LogicalOperator *op,
	std::map<BindingKey, const BoundConstantExpression *> &out);

CardinalityBounds DeriveCardinalityBounds(const LogicalOperator *op);
LogicalProperties AnalyzeLogicalProperties(const LogicalOperator *op);

}  // namespace yaap
