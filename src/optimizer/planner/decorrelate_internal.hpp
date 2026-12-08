#pragma once

#include "optimizer/logical_operator.hpp"
#include "optimizer/rules/optimizer_stats.hpp"

#include <cstddef>
#include <map>
#include <memory>
#include <set>
#include <utility>
#include <vector>

namespace yaap {
namespace decorrelate_detail {

bool ExpressionsReferenceOnlyAllowedTables(const std::vector<std::unique_ptr<Expression>>& expressions,
                                           const std::set<size_t>& allowed_tables);

bool IsCountAggregateExpr(const BoundAggregateExpression* agg_expr);

bool IsSafeEmptyGroupEvalExpr(const Expression* expr, const std::set<size_t>& valid_tables);

void RestoreLiftedFiltersToChild(std::unique_ptr<LogicalOperator>& child,
                                 size_t fallback_cardinality,
                                 std::vector<std::unique_ptr<Expression>>& child_lifted_filters);

size_t FindBindingDistinctUpperBound(LogicalOperator& op,
                                     ColumnBinding binding,
                                     const RelationStatisticsHelper& statistics_helper);

std::unique_ptr<Expression> CloneExpressionWithBindingReplacements(
    Expression* expression,
    const std::map<std::pair<size_t, size_t>, ColumnBinding>& replacements);

void CollectExposedOutputTables(const LogicalOperator* op, std::set<size_t>& out);

bool ValidateDecorrelatedLimitSpecs(const LogicalLimit* limit,
                                    Expression*& out_effective_count,
                                    Expression*& out_effective_offset);

bool HasNestedDependentJoinWithExternalCorrelation(const LogicalOperator* op,
                                                   const std::set<size_t>& outer_tables);

LogicalAggregate* FindTopUngroupedAggregate(LogicalOperator* op,
                                            std::vector<LogicalProjection*>* proj_chain);

} // namespace decorrelate_detail
} // namespace yaap
