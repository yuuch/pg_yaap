#include "optimizer/rules/predicate/filter_pushdown_join.hpp"

#include "optimizer/analysis/binding_analysis.hpp"
#include "optimizer/analysis/expression_properties.hpp"
#include "optimizer/analysis/output_schema.hpp"
#include "optimizer/rewrite/binding_remapper.hpp"
#include "optimizer/rewrite/filter_rewrite_utils.hpp"
#include "optimizer/statistics/relation_statistics.hpp"

#include <algorithm>
#include <map>
#include <set>
#include <utility>
#include <vector>

namespace yaap {

namespace {

bool
IsSafeSetopPushFilter(const Expression *expr)
{
	if (!expr || ExprMayThrow(expr))
		return false;
	if (expr->type == ExpressionType::BOUND_CONJUNCTION)
	{
		const auto *conj = static_cast<const BoundConjunctionExpression *>(expr);
		for (const auto &ch : conj->children)
		{
			if (!IsSafeSetopPushFilter(ch.get()))
				return false;
		}
		return !conj->children.empty();
	}
	if (expr->type != ExpressionType::BOUND_FUNCTION)
		return false;
	const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
	if (fn->winref != 0 || fn->filter_expr != nullptr)
		return false;
	auto is_leaf_col_or_const = [](const Expression *op) -> bool {
		if (!op)
			return false;
		if (op->type == ExpressionType::BOUND_CONSTANT)
			return true;
		if (op->type == ExpressionType::BOUND_COLUMN_REF)
		{
			const auto &lt = op->return_type;
			if (lt.IsStringLike() && !lt.SupportsByteHashEq())
				return false;
			return true;
		}
		return false;
	};
	if (fn->children.size() == 1 &&
		(fn->function_name == "is_null" || fn->function_name == "is_not_null"))
	{
		return is_leaf_col_or_const(fn->children[0].get());
	}
	if (fn->children.size() == 2 &&
		(fn->function_name == "=" || fn->function_name == "<>" || fn->function_name == "!=" ||
		 fn->function_name == "<" || fn->function_name == "<=" ||
		 fn->function_name == ">" || fn->function_name == ">="))
	{
		return is_leaf_col_or_const(fn->children[0].get()) &&
			   is_leaf_col_or_const(fn->children[1].get());
	}
	return false;
}

std::unique_ptr<LogicalOperator>
MakeCrossProductNode(std::unique_ptr<LogicalOperator> left,
					 std::unique_ptr<LogicalOperator> right)
{
	auto cross_product = std::make_unique<LogicalCrossProduct>();
	cross_product->children.push_back(std::move(left));
	cross_product->children.push_back(std::move(right));
	cross_product->estimated_cardinality = SaturatingCardinalityMul(
		cross_product->children[0]->estimated_cardinality,
		cross_product->children[1]->estimated_cardinality);
	return cross_product;
}

struct JoinConditionPushPolicy {
	bool push_left = false;
	bool push_right = false;
	bool convert_empty_inner_join = false;
};

JoinConditionPushPolicy
GetJoinConditionPushPolicy(const LogicalOperator &join_plan)
{
	if (join_plan.type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
		join_plan.type == LogicalOperatorType::LOGICAL_DELIM_JOIN)
	{
		const auto &dep = static_cast<const LogicalComparisonJoin &>(join_plan);
		if (dep.null_keys_match)
			return {false, false, false};
		if (dep.join_type == JOIN_MARK && dep.null_aware_mark)
			return {false, false, false};
		const bool push_left =
			(join_plan.type == LogicalOperatorType::LOGICAL_DELIM_JOIN &&
			 !dep.dependent &&
			 dep.join_type == JOIN_SEMI &&
			 !static_cast<const LogicalDependentJoin &>(dep).has_branch_guard);
		return {push_left, true, false};
	}
	if (join_plan.type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN)
		return {};

	const auto &join = static_cast<const LogicalComparisonJoin &>(join_plan);
	if (join.null_keys_match)
		return {false, false, false};
	switch (join.join_type)
	{
		case JOIN_INNER:
			return {true, true, true};
		case JOIN_LEFT:
			return {false, true, false};
		case JOIN_RIGHT:
			return {true, false, false};
		case JOIN_SEMI:
			return {true, true, false};
		case JOIN_ANTI:
			return {false, true, false};
		case JOIN_MARK:
			return {false, !join.null_aware_mark, false};
		case JOIN_SINGLE:
			return {false, true, false};
		default:
			return {};
	}
}

}  // namespace

std::unique_ptr<LogicalOperator>
PushJoinConditionFilters(FilterPushdownJoinContext &ctx,
						 std::unique_ptr<LogicalOperator> join_plan)
{
	if (!join_plan ||
		(join_plan->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
		 join_plan->type != LogicalOperatorType::LOGICAL_DEPENDENT_JOIN &&
		 join_plan->type != LogicalOperatorType::LOGICAL_DELIM_JOIN))
	{
		return join_plan;
	}

	auto *join = static_cast<LogicalComparisonJoin *>(join_plan.get());
	SplitConjunctionList(join->conditions);
	if (join->join_type == JOIN_INNER && !join->dependent && !join->null_keys_match)
	{
		join->conditions.erase(
			std::remove_if(join->conditions.begin(), join->conditions.end(),
						   [](const std::unique_ptr<Expression> &e) {
							   return IsExpressionStaticallyTrue(e.get());
						   }),
			join->conditions.end());
	}

	std::set<size_t> left_tables;
	std::set<size_t> right_tables;
	CollectOutputTables(join->children[0].get(), left_tables);
	CollectOutputTables(join->children[1].get(), right_tables);

	std::vector<std::unique_ptr<Expression>> keep_conditions;
	std::vector<std::unique_ptr<Expression>> left_filters;
	std::vector<std::unique_ptr<Expression>> right_filters;

	const auto push_policy = GetJoinConditionPushPolicy(*join_plan);
	const bool route_non_left_to_right =
		push_policy.push_right &&
		(join->join_type == JOIN_SEMI || join->join_type == JOIN_ANTI);
	SplitFiltersByChildTables(join->conditions, left_tables, right_tables, route_non_left_to_right,
							  keep_conditions, left_filters, right_filters);

	if (push_policy.push_left && !left_filters.empty())
	{
		join->children[0] = ctx.RewriteSubplan(
			MakeFilterNode(std::move(join->children[0]), std::move(left_filters)));
	}
	else
	{
		for (auto &expression : left_filters)
			keep_conditions.push_back(std::move(expression));
	}

	if (push_policy.push_right && !right_filters.empty())
	{
		join->children[1] = ctx.RewriteSubplan(
			MakeFilterNode(std::move(join->children[1]), std::move(right_filters)));
	}
	else
	{
		for (auto &expression : right_filters)
			keep_conditions.push_back(std::move(expression));
	}

	join->conditions = std::move(keep_conditions);
	if (push_policy.convert_empty_inner_join && join->conditions.empty())
		return MakeCrossProductNode(std::move(join->children[0]), std::move(join->children[1]));
	return join_plan;
}

std::unique_ptr<LogicalOperator>
PushFilterIntoComparisonJoin(FilterPushdownJoinContext &ctx,
							 std::unique_ptr<LogicalOperator> plan)
{
	auto *filter = static_cast<LogicalFilter *>(plan.get());
	auto join_plan = std::move(plan->children[0]);
	auto *join = static_cast<LogicalComparisonJoin *>(join_plan.get());

	std::set<size_t> left_tables;
	std::set<size_t> right_tables;
	CollectOutputTables(join->children[0].get(), left_tables);
	CollectOutputTables(join->children[1].get(), right_tables);

	const auto push_policy = GetJoinConditionPushPolicy(*join_plan);

	/*
	 * For a flattened INNER LOGICAL_DELIM_JOIN (null_keys_match = true), every
	 * equality condition `left_col = right_col` represents IS NOT DISTINCT FROM,
	 * so any outer WHERE predicate that only references left tables and those
	 * matched delim columns can rewrite `right_col -> left_col` and push down
	 * to the left side (evaluating expensive predicates once per outer row
	 * instead of once per expanded delim/cross-product row).
	 */
	if (join_plan->type == LogicalOperatorType::LOGICAL_DELIM_JOIN &&
		join->join_type == JOIN_INNER &&
		join->null_keys_match &&
		!join->dependent)
	{
		std::map<BindingKey, ColumnBinding> delim_to_left;
		auto try_record_eq = [&](const BoundColumnRefExpression *a,
								 const BoundColumnRefExpression *b) {
			if (!a || !b ||
				!a->return_type.IsValid() ||
				!a->return_type.ExactEquals(b->return_type) ||
				!a->return_type.SupportsByteHashEq() ||
				a->return_type.TrimsTrailingSpaces() ||
				a->return_type.IsFloatingPoint() ||
				a->return_type.id == core::LogicalTypeId::VARNUMERIC)
			{
				return;
			}
			const bool a_left = left_tables.count(a->binding.table_index.index) > 0;
			const bool b_right = right_tables.count(b->binding.table_index.index) > 0;
			const bool b_left = left_tables.count(b->binding.table_index.index) > 0;
			const bool a_right = right_tables.count(a->binding.table_index.index) > 0;
			if (a_left && b_right)
				delim_to_left.emplace(ToBindingKey(b->binding), a->binding);
			else if (b_left && a_right)
				delim_to_left.emplace(ToBindingKey(a->binding), b->binding);
		};
		for (const auto &cond : join->conditions)
		{
			if (!cond || cond->type != ExpressionType::BOUND_FUNCTION)
				continue;
			const auto *fn = static_cast<const BoundFunctionExpression *>(cond.get());
			if (!CanPropagateNativeEquality(fn) ||
				fn->children[0]->type != ExpressionType::BOUND_COLUMN_REF ||
				fn->children[1]->type != ExpressionType::BOUND_COLUMN_REF)
			{
				continue;
			}
			try_record_eq(
				static_cast<const BoundColumnRefExpression *>(fn->children[0].get()),
				static_cast<const BoundColumnRefExpression *>(fn->children[1].get()));
		}
		if (!delim_to_left.empty())
		{
			for (auto &expr : filter->expressions)
			{
				if (!expr || ExprMayThrow(expr.get()))
					continue;
				std::set<BindingKey> refs;
				CollectExpressionBindings(expr.get(), refs);
				bool uses_delim = false;
				bool all_left_or_delim = true;
				for (const auto &rk : refs)
				{
					if (left_tables.count(rk.first) > 0)
						continue;
					if (delim_to_left.count(rk) > 0)
					{
						uses_delim = true;
						continue;
					}
					all_left_or_delim = false;
					break;
				}
				if (uses_delim && all_left_or_delim)
					RemapExpressionBindings(expr.get(), delim_to_left);
			}
		}
	}

	std::vector<std::unique_ptr<Expression>> keep_filters;
	std::vector<std::unique_ptr<Expression>> left_filters;
	std::vector<std::unique_ptr<Expression>> right_filters;
	const bool route_non_left_to_right =
		push_policy.push_right &&
		(join->join_type == JOIN_SEMI || join->join_type == JOIN_ANTI);
	SplitFiltersByChildTables(filter->expressions, left_tables, right_tables,
							  route_non_left_to_right,
							  keep_filters, left_filters, right_filters);

	const bool is_setop_join =
		join->null_keys_match &&
		(join->join_type == JOIN_ANTI || join->join_type == JOIN_SEMI);
	auto reject_throwing_setop_filters =
		[&](std::vector<std::unique_ptr<Expression>> &side_filters) {
			if (!is_setop_join)
				return;
			std::vector<std::unique_ptr<Expression>> safe;
			safe.reserve(side_filters.size());
			for (auto &expr : side_filters)
			{
				if (!IsSafeSetopPushFilter(expr.get()))
					keep_filters.push_back(std::move(expr));
				else
					safe.push_back(std::move(expr));
			}
			side_filters = std::move(safe);
		};
	reject_throwing_setop_filters(left_filters);
	reject_throwing_setop_filters(right_filters);

	if (join->join_type == JOIN_SINGLE && !left_filters.empty())
	{
		const bool has_keep = !keep_filters.empty();
		std::vector<std::unique_ptr<Expression>> safe_left;
		safe_left.reserve(left_filters.size());
		for (auto &lf : left_filters)
		{
			if (has_keep && !IsGuaranteedNonThrowingOptimizerExpr(lf.get()))
				keep_filters.push_back(std::move(lf));
			else
				safe_left.push_back(std::move(lf));
		}
		left_filters = std::move(safe_left);
	}

	const bool can_push_where_left =
		join->join_type != JOIN_RIGHT && join->join_type != JOIN_FULL;
	const bool can_push_where_right =
		join->join_type == JOIN_INNER ||
		join->join_type == JOIN_RIGHT ||
		join->join_type == JOIN_SEMI ||
		join->join_type == JOIN_ANTI;

	if (!left_filters.empty())
	{
		if (can_push_where_left)
		{
			join->children[0] = ctx.RewriteSubplan(
				MakeFilterNode(std::move(join->children[0]), std::move(left_filters)));
		}
		else
		{
			for (auto &expression : left_filters)
				keep_filters.push_back(std::move(expression));
		}
	}
	if (!right_filters.empty())
	{
		if (can_push_where_right && !join->null_keys_match)
		{
			join->children[1] = ctx.RewriteSubplan(
				MakeFilterNode(std::move(join->children[1]), std::move(right_filters)));
		}
		else
		{
			for (auto &expression : right_filters)
				keep_filters.push_back(std::move(expression));
		}
	}

	if (keep_filters.empty())
		return join_plan;
	if (join->join_type == JOIN_INNER && !join->null_keys_match)
	{
		for (auto &expression : keep_filters)
			join->conditions.push_back(std::move(expression));
		return join_plan;
	}
	return MakeFilterNode(std::move(join_plan), std::move(keep_filters));
}

}  // namespace yaap
