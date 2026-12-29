#pragma once

#include <cstddef>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace yaap {

struct TableIndex;
class Expression;
class LogicalOperator;
class LogicalAggregate;
class LogicalProjection;
class LogicalDistinct;
class OrderByNode;

std::unique_ptr<Expression> CloneDecorrelateExpr(const Expression *expr);
std::vector<std::unique_ptr<Expression>> CloneDecorrelateExprList(
	const std::vector<std::unique_ptr<Expression>> &src);
std::unique_ptr<LogicalOperator> CloneLogicalOperatorTree(const LogicalOperator *op);

std::string DerivedDecorrelatedOutputName(const Expression *expression, size_t index);

bool ExtractDecorrelatedEquality(Expression *expression,
								 const std::set<size_t> &allowed_tables,
								 std::unique_ptr<Expression> &inner_expr,
								 std::unique_ptr<Expression> &outer_expr);

std::vector<OrderByNode> CloneDecorrelatedOrders(const std::vector<OrderByNode> &orders);

std::unique_ptr<Expression> BuildDecorrelatedLimitRowNumberFilter(Expression *limit_count,
																  Expression *limit_offset,
																  TableIndex window_table_index);

bool RewriteLiftedFiltersThroughProjection(LogicalProjection &projection,
										   const std::set<size_t> &allowed_tables,
										   std::vector<std::unique_ptr<Expression>> &lifted_filters);

bool RewriteLiftedFiltersThroughAggregate(LogicalAggregate &aggregate,
										  const std::set<size_t> &allowed_tables,
										  std::vector<std::unique_ptr<Expression>> &lifted_filters);

bool AddCorrelatedKeysToDistinct(LogicalDistinct &distinct,
								 const std::set<size_t> &allowed_tables,
								 const std::vector<std::unique_ptr<Expression>> &lifted_filters);

}  // namespace yaap
