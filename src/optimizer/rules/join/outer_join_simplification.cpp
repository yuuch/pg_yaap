#include "optimizer/rules/join/outer_join_simplification.hpp"

#include "optimizer/analysis/binding_analysis.hpp"
#include "optimizer/analysis/expression_properties.hpp"
#include "optimizer/analysis/output_schema.hpp"
#include "optimizer/logical_operator.hpp"
#include "optimizer/rewrite/expression_rewriter.hpp"
#include "optimizer/rewrite/filter_rewrite_utils.hpp"
#include "optimizer/statistics/relation_statistics.hpp"

#include <map>
#include <set>
#include <utility>
#include <vector>

namespace yaap {

namespace {

void
AppendClonedConjuncts(const std::vector<std::unique_ptr<Expression>> &src,
					  std::vector<std::unique_ptr<Expression>> &dst)
{
	for (const auto &e : src)
	{
		if (!e)
			continue;
		dst.push_back(e->Copy());
	}
	SplitConjunctionList(dst);
}

bool
FilterReferencesOnlyDistinctKeys(const Expression *expr, const LogicalDistinct &distinct)
{
	if (!expr)
		return false;
	if (distinct.expressions.empty())
		return true;
	std::set<BindingKey> distinct_bindings;
	for (const auto &de : distinct.expressions)
	{
		if (de && de->type == ExpressionType::BOUND_COLUMN_REF)
		{
			const auto *cr = static_cast<const BoundColumnRefExpression *>(de.get());
			distinct_bindings.insert(ToBindingKey(cr->binding));
		}
	}
	if (distinct_bindings.empty())
		return false;
	std::set<BindingKey> expr_bindings;
	CollectExpressionBindings(expr, expr_bindings);
	if (expr_bindings.empty())
		return false;
	for (const auto &bk : expr_bindings)
	{
		if (distinct_bindings.count(bk) == 0)
			return false;
	}
	return true;
}

std::unique_ptr<LogicalOperator>
SimplifyOuterJoinsTopDown(std::unique_ptr<LogicalOperator> plan,
						  const std::vector<std::unique_ptr<Expression>> &active_filters)
{
	if (!plan)
		return nullptr;

	switch (plan->type)
	{
		case LogicalOperatorType::LOGICAL_FILTER: {
			if (plan->children.size() == 1 && plan->children[0])
			{
				auto *flt = static_cast<LogicalFilter *>(plan.get());
				std::vector<std::unique_ptr<Expression>> child_filters;
				child_filters.reserve(active_filters.size() + flt->expressions.size());
				AppendClonedConjuncts(active_filters, child_filters);
				AppendClonedConjuncts(flt->expressions, child_filters);
				plan->children[0] = SimplifyOuterJoinsTopDown(
					std::move(plan->children[0]), child_filters);
			}
			return plan;
		}
		case LogicalOperatorType::LOGICAL_PROJECTION: {
			if (plan->children.size() == 1 && plan->children[0])
			{
				auto *proj = static_cast<LogicalProjection *>(plan.get());
				std::vector<std::unique_ptr<Expression>> child_filters;
				if (!proj->guards.BlocksFilterPushdown() && !active_filters.empty())
				{
					std::map<BindingKey, Expression *> replacements;
					for (size_t i = 0; i < proj->expressions.size(); ++i)
					{
						replacements.emplace(BindingKey{proj->table_index.index, i},
											 proj->expressions[i].get());
					}
					for (const auto &f : active_filters)
					{
						if (f && CanRewriteProjectionFilter(f.get(), replacements))
						{
							child_filters.push_back(
								CloneExpressionWithExpressionReplacements(f.get(), replacements));
						}
					}
					SplitConjunctionList(child_filters);
				}
				plan->children[0] = SimplifyOuterJoinsTopDown(
					std::move(plan->children[0]), child_filters);
			}
			return plan;
		}
		case LogicalOperatorType::LOGICAL_ORDER:
		case LogicalOperatorType::LOGICAL_EXPAND_ROWS: {
			if (plan->children.size() == 1 && plan->children[0])
			{
				plan->children[0] = SimplifyOuterJoinsTopDown(
					std::move(plan->children[0]), active_filters);
			}
			return plan;
		}
		case LogicalOperatorType::LOGICAL_DISTINCT: {
			if (plan->children.size() == 1 && plan->children[0])
			{
				const auto *dist = static_cast<const LogicalDistinct *>(plan.get());
				if (dist->expressions.empty())
				{
					plan->children[0] = SimplifyOuterJoinsTopDown(
						std::move(plan->children[0]), active_filters);
				}
				else
				{
					std::vector<std::unique_ptr<Expression>> child_filters;
					for (const auto &f : active_filters)
					{
						if (f && FilterReferencesOnlyDistinctKeys(f.get(), *dist))
							child_filters.push_back(f->Copy());
					}
					plan->children[0] = SimplifyOuterJoinsTopDown(
						std::move(plan->children[0]), child_filters);
				}
			}
			return plan;
		}
		case LogicalOperatorType::LOGICAL_LIMIT: {
			if (plan->children.size() == 1 && plan->children[0])
			{
				const auto *lim = static_cast<const LogicalLimit *>(plan.get());
				const bool no_op_limit =
					lim->limit_count == nullptr &&
					IsZeroOrNullOffsetExpr(lim->limit_offset.get());
				const std::vector<std::unique_ptr<Expression>> empty_filters;
				plan->children[0] = SimplifyOuterJoinsTopDown(
					std::move(plan->children[0]),
					no_op_limit ? active_filters : empty_filters);
			}
			return plan;
		}
		case LogicalOperatorType::LOGICAL_WINDOW: {
			if (plan->children.size() == 1 && plan->children[0])
			{
				const auto *win = static_cast<const LogicalWindow *>(plan.get());
				std::vector<std::unique_ptr<Expression>> child_filters;
				for (const auto &f : active_filters)
				{
					if (f && CanPushFilterThroughWindow(f.get(), *win))
						child_filters.push_back(f->Copy());
				}
				plan->children[0] = SimplifyOuterJoinsTopDown(
					std::move(plan->children[0]), child_filters);
			}
			return plan;
		}
		case LogicalOperatorType::LOGICAL_CROSS_PRODUCT: {
			for (auto &ch : plan->children)
			{
				if (ch)
					ch = SimplifyOuterJoinsTopDown(std::move(ch), active_filters);
			}
			return plan;
		}
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN: {
			if (plan->children.size() != 2 || !plan->children[0] || !plan->children[1])
				return plan;
			auto *join = static_cast<LogicalComparisonJoin *>(plan.get());

			if (plan->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
				!join->IsCorrelated() &&
				!active_filters.empty() &&
				(join->join_type == JOIN_LEFT ||
				 join->join_type == JOIN_RIGHT ||
				 join->join_type == JOIN_FULL))
			{
				std::set<size_t> left_tables;
				std::set<size_t> right_tables;
				CollectOutputTables(join->children[0].get(), left_tables);
				CollectOutputTables(join->children[1].get(), right_tables);

				if (join->join_type == JOIN_LEFT)
				{
					if (FiltersRejectNullTables(active_filters, right_tables))
						join->join_type = JOIN_INNER;
				}
				else if (join->join_type == JOIN_RIGHT)
				{
					if (FiltersRejectNullTables(active_filters, left_tables))
						join->join_type = JOIN_INNER;
				}
				else if (join->join_type == JOIN_FULL)
				{
					const bool rej_right = FiltersRejectNullTables(active_filters, right_tables);
					const bool rej_left = FiltersRejectNullTables(active_filters, left_tables);
					if (rej_right && rej_left)
						join->join_type = JOIN_INNER;
					else if (rej_left)
						join->join_type = JOIN_LEFT;
					else if (rej_right)
						join->join_type = JOIN_RIGHT;
				}
			}

			std::vector<std::unique_ptr<Expression>> left_active;
			std::vector<std::unique_ptr<Expression>> right_active;
			const bool forward_conds = !join->IsCorrelated() && !join->null_keys_match;

			switch (join->join_type)
			{
				case JOIN_INNER:
					AppendClonedConjuncts(active_filters, left_active);
					AppendClonedConjuncts(active_filters, right_active);
					if (forward_conds)
					{
						AppendClonedConjuncts(join->conditions, left_active);
						AppendClonedConjuncts(join->conditions, right_active);
					}
					break;
				case JOIN_LEFT:
					AppendClonedConjuncts(active_filters, left_active);
					if (forward_conds)
						AppendClonedConjuncts(join->conditions, right_active);
					break;
				case JOIN_RIGHT:
					AppendClonedConjuncts(active_filters, right_active);
					if (forward_conds)
						AppendClonedConjuncts(join->conditions, left_active);
					break;
				case JOIN_SEMI:
					AppendClonedConjuncts(active_filters, left_active);
					if (forward_conds)
					{
						AppendClonedConjuncts(join->conditions, left_active);
						AppendClonedConjuncts(join->conditions, right_active);
					}
					break;
				case JOIN_ANTI:
				case JOIN_SINGLE:
				case JOIN_MARK:
					AppendClonedConjuncts(active_filters, left_active);
					break;
				default:
					break;
			}

			join->children[0] = SimplifyOuterJoinsTopDown(std::move(join->children[0]), left_active);
			join->children[1] = SimplifyOuterJoinsTopDown(std::move(join->children[1]), right_active);

			if (plan->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
				join->join_type == JOIN_INNER &&
				!join->IsCorrelated() &&
				!join->null_keys_match &&
				join->conditions.empty())
			{
				auto cp = std::make_unique<LogicalCrossProduct>();
				cp->children.push_back(std::move(join->children[0]));
				cp->children.push_back(std::move(join->children[1]));
				cp->estimated_cardinality = SaturatingCardinalityMul(
					cp->children[0]->estimated_cardinality,
					cp->children[1]->estimated_cardinality);
				return cp;
			}
			return plan;
		}
		case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE: {
			if (plan->children.size() == 2)
			{
				const std::vector<std::unique_ptr<Expression>> empty_filters;
				plan->children[0] = SimplifyOuterJoinsTopDown(
					std::move(plan->children[0]), empty_filters);
				plan->children[1] = SimplifyOuterJoinsTopDown(
					std::move(plan->children[1]), active_filters);
			}
			return plan;
		}
		default: {
			const std::vector<std::unique_ptr<Expression>> empty_filters;
			for (auto &ch : plan->children)
			{
				if (ch)
					ch = SimplifyOuterJoinsTopDown(std::move(ch), empty_filters);
			}
			return plan;
		}
	}
}

}  // namespace

OptimizerPass
OuterJoinSimplification::Pass() const
{
	return OptimizerPass::OUTER_JOIN_SIMPLIFICATION;
}

std::unique_ptr<LogicalOperator>
OuterJoinSimplification::Optimize(std::unique_ptr<LogicalOperator> plan)
{
	if (!plan)
		return nullptr;
	const std::vector<std::unique_ptr<Expression>> empty_filters;
	return SimplifyOuterJoinsTopDown(std::move(plan), empty_filters);
}

}  // namespace yaap
