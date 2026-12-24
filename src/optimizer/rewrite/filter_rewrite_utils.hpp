#pragma once

#include "optimizer/analysis/binding_analysis.hpp"

#include <cstddef>
#include <map>
#include <memory>
#include <set>
#include <vector>

namespace yaap {

class BoundConstantExpression;
class BoundFunctionExpression;
class Expression;
class LogicalOperator;
class LogicalWindow;

void AppendUniqueFilter(std::vector<std::unique_ptr<Expression>> &filters,
						std::unique_ptr<Expression> expression);

void SplitConjunctionList(std::vector<std::unique_ptr<Expression>> &expressions);

std::unique_ptr<LogicalOperator> MakeFilterNode(
	std::unique_ptr<LogicalOperator> child,
	std::vector<std::unique_ptr<Expression>> expressions);

bool CanRewriteProjectionFilter(
	const Expression *expression,
	const std::map<BindingKey, Expression *> &replacements);

bool CanPushFilterThroughWindow(const Expression *expression, const LogicalWindow &window);

std::unique_ptr<Expression> TryDeriveRightFilterFromLeftConstant(
	const BoundFunctionExpression *fn,
	const std::map<BindingKey, const BoundConstantExpression *> &left_const_eqs,
	const std::set<size_t> &right_tables,
	const std::map<BindingKey, const BoundConstantExpression *> *right_const_eqs = nullptr);

void FoldResidualInnerJoinFiltersInPlan(std::unique_ptr<LogicalOperator> &plan);

void PushUnorderedLimitsThroughSingleJoins(std::unique_ptr<LogicalOperator> &plan);

}  // namespace yaap
