#pragma once

#include "optimizer/analysis/output_schema.hpp"
#include "optimizer/logical_operator.hpp"
#include "optimizer/statistics/relation_statistics.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <utility>
#include <vector>

namespace yaap {
namespace decorrelate_detail {

using OuterColDesc = LogicalOutputColumn;

void VisitColumnRefsInExpression(Expression *expr,
								 const std::function<void(BoundColumnRefExpression *)> &fn);

bool IsPureOuterOnlyExpr(const Expression *expr, const std::set<size_t> &outer_tables);

bool IsCountAggregateExpr(const BoundAggregateExpression *agg_expr);

bool IsSafeEmptyGroupEvalExpr(const Expression *expr, const std::set<size_t> &valid_tables);

void RestoreLiftedFiltersToChild(std::unique_ptr<LogicalOperator> &child,
								 size_t fallback_cardinality,
								 std::vector<std::unique_ptr<Expression>> &child_lifted_filters);

size_t FindBindingDistinctUpperBound(LogicalOperator &op,
									 ColumnBinding binding,
									 const RelationStatisticsHelper &statistics_helper);

size_t EstimateDelimCardinality(LogicalOperator &left_child,
								const std::vector<OuterColDesc> &outer_descs,
								const StatsProvider *stats_provider);

void WrapWithPureOuterDelimGate(
	std::unique_ptr<LogicalOperator> &inner_rhs,
	const std::vector<OuterColDesc> &outer_descs,
	std::vector<std::unique_ptr<Expression>> outer_only_preds,
	size_t delim_cardinality,
	TableIndex delim_ti,
	std::vector<ColumnBinding> &out_delim_bindings);

void FinalizeDelimJoinEqualities(
	LogicalComparisonJoin *join,
	const std::vector<OuterColDesc> &outer_descs,
	const std::vector<ColumnBinding> &right_delim_bindings);

bool ValidateDecorrelatedLimitSpecs(const LogicalLimit *limit,
									Expression *&out_effective_count,
									Expression *&out_effective_offset);

bool HasNestedDependentJoinWithExternalCorrelation(const LogicalOperator *op,
												   const std::set<size_t> &outer_tables);

LogicalAggregate *FindTopUngroupedAggregate(LogicalOperator *op,
											std::vector<LogicalProjection *> *proj_chain);

bool CanExtractPureOuterPredicatesFromSubtree(const LogicalOperator *op,
											  const std::set<size_t> &outer_tables,
											  bool ancestor_has_throwing_inner = false);

void ExtractPureOuterPredicatesFromSubtree(std::unique_ptr<LogicalOperator> &op,
										   const std::set<size_t> &outer_tables,
										   std::vector<std::unique_ptr<Expression>> &extracted);

bool CanUnwrapGuardedOuterPredicates(const LogicalOperator *op,
									 const std::set<size_t> &outer_tables,
									 bool &saw_guarded_case,
									 bool &saw_outer_guard);

void UnwrapGuardedOuterPredicates(std::unique_ptr<LogicalOperator> &op,
								  const std::set<size_t> &outer_tables,
								  std::vector<std::unique_ptr<Expression>> &extracted);

void CapUncorrelatedCrossArmsUnderLimit(std::unique_ptr<LogicalOperator> &op, int64_t limit_val);

void CollectOuterColumnDescriptors(const LogicalOperator *op,
								   const std::set<size_t> &outer_tables,
								   std::vector<LogicalOutputColumn> &out);

void RewriteExprBindingsInPlace(
	Expression *expr,
	const std::map<std::pair<size_t, size_t>, ColumnBinding> &replacements);

void RewriteSubtreeBindingsInPlace(
	LogicalOperator *op,
	const std::map<std::pair<size_t, size_t>, ColumnBinding> &replacements);

}  // namespace decorrelate_detail
}  // namespace yaap
