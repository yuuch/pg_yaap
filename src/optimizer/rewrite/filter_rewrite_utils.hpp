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

void SplitFiltersByChildTables(
	std::vector<std::unique_ptr<Expression>> &expressions,
	const std::set<size_t> &left_tables,
	const std::set<size_t> &right_tables,
	bool route_non_left_to_right,
	std::vector<std::unique_ptr<Expression>> &keep_filters,
	std::vector<std::unique_ptr<Expression>> &left_filters,
	std::vector<std::unique_ptr<Expression>> &right_filters);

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

}  // namespace yaap
