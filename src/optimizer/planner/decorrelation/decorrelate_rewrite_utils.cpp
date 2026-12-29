#include "optimizer/planner/decorrelation/decorrelate_rewrite_utils.hpp"

#include "optimizer/analysis/expression_identity.hpp"
#include "optimizer/analysis/expression_properties.hpp"
#include "optimizer/logical_operator.hpp"

#include <functional>
#include <utility>

namespace yaap {

namespace {

bool
IsEqualityFunction(const Expression *expression)
{
	if (!expression || expression->type != ExpressionType::BOUND_FUNCTION) {
		return false;
	}
	const auto *function = static_cast<const BoundFunctionExpression *>(expression);
	return function->function_name == "=" && function->children.size() == 2;
}

}  // namespace

std::string
DerivedDecorrelatedOutputName(const Expression *expression, size_t index)
{
	if (!expression) {
		return "group" + std::to_string(index + 1);
	}
	if (expression->type == ExpressionType::BOUND_COLUMN_REF) {
		return static_cast<const BoundColumnRefExpression *>(expression)->column_name;
	}
	if (expression->type == ExpressionType::BOUND_AGGREGATE) {
		return static_cast<const BoundAggregateExpression *>(expression)->function_name;
	}
	return "group" + std::to_string(index + 1);
}

bool
ExtractDecorrelatedEquality(Expression *expression,
							const std::set<size_t> &allowed_tables,
							std::unique_ptr<Expression> &inner_expr,
							std::unique_ptr<Expression> &outer_expr)
{
	if (!IsEqualityFunction(expression)) {
		return false;
	}

	auto *function = static_cast<BoundFunctionExpression *>(expression);
	if (!CanPropagateNativeEquality(function)) {
		return false;
	}
	auto *left = function->children[0].get();
	auto *right = function->children[1].get();
	if (!left || !right ||
		!left->return_type.SupportsHashEq() ||
		!right->return_type.SupportsHashEq()) {
		return false;
	}
	const bool left_only_inner =
		ExpressionReferencesAnyAllowedTable(left, allowed_tables) &&
		ExpressionReferencesOnlyAllowedTables(left, allowed_tables);
	const bool right_only_inner =
		ExpressionReferencesAnyAllowedTable(right, allowed_tables) &&
		ExpressionReferencesOnlyAllowedTables(right, allowed_tables);
	const bool left_pure_outer = !ExpressionReferencesAnyAllowedTable(left, allowed_tables);
	const bool right_pure_outer = !ExpressionReferencesAnyAllowedTable(right, allowed_tables);
	if (left_only_inner && right_pure_outer) {
		inner_expr = left->Copy();
		outer_expr = right->Copy();
	} else if (right_only_inner && left_pure_outer) {
		inner_expr = right->Copy();
		outer_expr = left->Copy();
	} else {
		return false;
	}
	return inner_expr != nullptr && outer_expr != nullptr;
}

std::vector<OrderByNode>
CloneDecorrelatedOrders(const std::vector<OrderByNode> &orders)
{
	std::vector<OrderByNode> result;
	result.reserve(orders.size());
	for (const auto &order : orders) {
		OrderByNode clone;
		clone.expression = order.expression ? order.expression->Copy() : nullptr;
		clone.ascending = order.ascending;
		clone.nulls_first = order.nulls_first;
		result.push_back(std::move(clone));
	}
	return result;
}

std::unique_ptr<Expression>
BuildDecorrelatedLimitRowNumberFilter(Expression *limit_count,
									  Expression *limit_offset,
									  TableIndex window_table_index)
{
	auto make_rownum_ref = [&]() {
		return std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{window_table_index, ProjectionIndex{0}},
			"window",
			"limit_rownum",
			core::LogicalType::Bigint());
	};

	std::unique_ptr<Expression> condition;
	if (limit_count) {
		std::unique_ptr<Expression> upper_bound;
		if (limit_offset) {
			upper_bound = MakeBoundBinaryArith(
				"+", limit_count->Copy(), limit_offset->Copy());
		} else {
			upper_bound = limit_count->Copy();
		}

		condition = MakeBoundComparison("<=", make_rownum_ref(), std::move(upper_bound));
	}

	if (limit_offset) {
		auto lower = MakeBoundComparison(">", make_rownum_ref(), limit_offset->Copy());
		if (condition) {
			auto conjunction = std::make_unique<BoundConjunctionExpression>(ConjunctionKind::AND);
			conjunction->children.push_back(std::move(lower));
			conjunction->children.push_back(std::move(condition));
			condition = std::move(conjunction);
		} else {
			condition = std::move(lower);
		}
	}

	return condition;
}

bool
RewriteLiftedFiltersThroughProjection(LogicalProjection &projection,
									  const std::set<size_t> &allowed_tables,
									  std::vector<std::unique_ptr<Expression>> &lifted_filters)
{
	std::set<size_t> child_allowed_tables = allowed_tables;
	child_allowed_tables.erase(projection.table_index.index);
	const size_t initial_expr_count = projection.expressions.size();
	const size_t initial_name_count = projection.output_names.size();
	ExprIdentityMap<size_t> materialized_indexes;
	for (size_t i = 0; i < projection.expressions.size(); ++i) {
		materialized_indexes.emplace(projection.expressions[i].get(), i);
	}

	auto materialize_expression = [&](std::unique_ptr<Expression> inner_expr) -> std::unique_ptr<Expression> {
		auto it = materialized_indexes.find(inner_expr.get());
		size_t projection_index;
		std::string output_name;
		if (it != materialized_indexes.end()) {
			projection_index = it->second;
			output_name = projection_index < projection.output_names.size()
				? projection.output_names[projection_index]
				: DerivedDecorrelatedOutputName(inner_expr.get(), projection_index);
		} else {
			projection_index = projection.expressions.size();
			output_name = DerivedDecorrelatedOutputName(inner_expr.get(), projection_index);
			const Expression *key = inner_expr.get();
			projection.expressions.push_back(std::move(inner_expr));
			projection.output_names.push_back(output_name);
			materialized_indexes.emplace(key, projection_index);
		}
		const auto expr_type = projection_index < projection.expressions.size() && projection.expressions[projection_index]
			? projection.expressions[projection_index]->return_type
			: core::LogicalType::Invalid();
		return std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{projection.table_index, ProjectionIndex{projection_index}},
			"proj",
			output_name,
			expr_type);
	};

	std::function<void(std::unique_ptr<Expression> &)> rewrite_allowed_refs =
		[&](std::unique_ptr<Expression> &expr) {
			if (!expr) {
				return;
			}
			switch (expr->type) {
				case ExpressionType::BOUND_COLUMN_REF: {
					auto *col_ref = static_cast<BoundColumnRefExpression *>(expr.get());
					if (child_allowed_tables.find(col_ref->binding.table_index.index) != child_allowed_tables.end()) {
						expr = materialize_expression(std::move(expr));
					}
					break;
				}
				case ExpressionType::BOUND_FUNCTION: {
					auto *fn = static_cast<BoundFunctionExpression *>(expr.get());
					for (auto &ch : fn->children) {
						rewrite_allowed_refs(ch);
					}
					if (fn->filter_expr) {
						rewrite_allowed_refs(fn->filter_expr);
					}
					break;
				}
				case ExpressionType::BOUND_CONJUNCTION:
					for (auto &ch : static_cast<BoundConjunctionExpression *>(expr.get())->children) {
						rewrite_allowed_refs(ch);
					}
					break;
				case ExpressionType::BOUND_CASE: {
					auto *c = static_cast<BoundCaseExpression *>(expr.get());
					for (auto &chk : c->case_checks) {
						rewrite_allowed_refs(chk.when_expr);
						rewrite_allowed_refs(chk.then_expr);
					}
					rewrite_allowed_refs(c->else_expr);
					break;
				}
				case ExpressionType::BOUND_CAST:
					rewrite_allowed_refs(static_cast<BoundCastExpression *>(expr.get())->child);
					break;
				case ExpressionType::BOUND_AGGREGATE: {
					auto *agg = static_cast<BoundAggregateExpression *>(expr.get());
					for (auto &ch : agg->children) {
						rewrite_allowed_refs(ch);
					}
					if (agg->filter_expr) {
						rewrite_allowed_refs(agg->filter_expr);
					}
					for (auto &ok : agg->order_by) {
						rewrite_allowed_refs(ok.expr);
					}
					for (auto &da : agg->direct_args) {
						rewrite_allowed_refs(da);
					}
					break;
				}
				default:
					break;
			}
		};

	std::vector<std::unique_ptr<Expression>> rewritten_filters;
	for (auto &expression : lifted_filters) {
		std::unique_ptr<Expression> inner_expr;
		std::unique_ptr<Expression> outer_expr;
		if (ExtractDecorrelatedEquality(expression.get(), allowed_tables, inner_expr, outer_expr)) {
			auto equality = MakeBoundComparison("=", materialize_expression(std::move(inner_expr)), std::move(outer_expr));
			rewritten_filters.push_back(std::move(equality));
			continue;
		}
		if (ExpressionReferencesOnlyAllowedTables(expression.get(), allowed_tables)) {
			projection.expressions.resize(initial_expr_count);
			projection.output_names.resize(initial_name_count);
			return false;
		}
		if (ExpressionReferencesAnyAllowedTable(expression.get(), child_allowed_tables)) {
			auto candidate = expression->Copy();
			rewrite_allowed_refs(candidate);
			if (ExpressionReferencesAnyAllowedTable(candidate.get(), child_allowed_tables)) {
				projection.expressions.resize(initial_expr_count);
				projection.output_names.resize(initial_name_count);
				return false;
			}
			rewritten_filters.push_back(std::move(candidate));
			continue;
		}
		rewritten_filters.push_back(std::move(expression));
	}
	lifted_filters = std::move(rewritten_filters);
	return true;
}

bool
RewriteLiftedFiltersThroughAggregate(LogicalAggregate &aggregate,
									 const std::set<size_t> &allowed_tables,
									 std::vector<std::unique_ptr<Expression>> &lifted_filters)
{
	const size_t initial_group_count = aggregate.groups.size();
	const size_t initial_name_count = aggregate.group_names.size();
	const bool originally_ungrouped = aggregate.groups.empty();
	if (originally_ungrouped) {
		return lifted_filters.empty();
	}

	ExprIdentityMap<size_t> group_indexes;
	for (size_t i = 0; i < aggregate.groups.size(); ++i) {
		group_indexes.emplace(aggregate.groups[i].get(), i);
	}

	auto materialize_group = [&](std::unique_ptr<Expression> inner_expr) -> std::unique_ptr<Expression> {
		auto it = group_indexes.find(inner_expr.get());
		size_t group_index;
		std::string output_name;
		if (it != group_indexes.end()) {
			group_index = it->second;
			output_name = group_index < aggregate.group_names.size()
				? aggregate.group_names[group_index]
				: DerivedDecorrelatedOutputName(inner_expr.get(), group_index);
		} else {
			group_index = aggregate.groups.size();
			output_name = DerivedDecorrelatedOutputName(inner_expr.get(), group_index);
			const Expression *key = inner_expr.get();
			aggregate.groups.push_back(std::move(inner_expr));
			aggregate.group_names.push_back(output_name);
			group_indexes.emplace(key, group_index);
		}
		const auto expr_type = group_index < aggregate.groups.size() && aggregate.groups[group_index]
			? aggregate.groups[group_index]->return_type
			: core::LogicalType::Invalid();
		return std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{aggregate.group_index, ProjectionIndex{group_index}},
			"agg",
			output_name,
			expr_type);
	};

	std::vector<std::unique_ptr<Expression>> rewritten_filters;
	for (auto &expression : lifted_filters) {
		std::unique_ptr<Expression> inner_expr;
		std::unique_ptr<Expression> outer_expr;
		if (ExtractDecorrelatedEquality(expression.get(), allowed_tables, inner_expr, outer_expr)) {
			auto equality = MakeBoundComparison("=", materialize_group(std::move(inner_expr)), std::move(outer_expr));
			rewritten_filters.push_back(std::move(equality));
			continue;
		}
		if (originally_ungrouped ||
			ExpressionReferencesAnyAllowedTable(expression.get(), allowed_tables)) {
			aggregate.groups.resize(initial_group_count);
			aggregate.group_names.resize(initial_name_count);
			return false;
		}
		rewritten_filters.push_back(std::move(expression));
	}
	lifted_filters = std::move(rewritten_filters);
	return true;
}

bool
AddCorrelatedKeysToDistinct(LogicalDistinct &distinct,
							const std::set<size_t> &allowed_tables,
							const std::vector<std::unique_ptr<Expression>> &lifted_filters)
{
	const size_t initial_expr_count = distinct.expressions.size();

	ExprIdentitySet distinct_exprs;
	for (const auto &expression : distinct.expressions) {
		distinct_exprs.insert(expression.get());
	}

	for (const auto &expression : lifted_filters) {
		std::unique_ptr<Expression> inner_expr;
		std::unique_ptr<Expression> outer_expr;
		if (ExtractDecorrelatedEquality(expression.get(), allowed_tables, inner_expr, outer_expr)) {
			if (distinct_exprs.find(inner_expr.get()) == distinct_exprs.end()) {
				const Expression *key = inner_expr.get();
				distinct.expressions.push_back(std::move(inner_expr));
				distinct_exprs.insert(key);
			}
			continue;
		}
		if (ExpressionReferencesAnyAllowedTable(expression.get(), allowed_tables)) {
			distinct.expressions.resize(initial_expr_count);
			return false;
		}
	}
	return true;
}

}  // namespace yaap
