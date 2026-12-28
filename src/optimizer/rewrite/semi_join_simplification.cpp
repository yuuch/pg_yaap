#include "optimizer/rewrite/semi_join_simplification.hpp"

#include "optimizer/analysis/binding_analysis.hpp"
#include "optimizer/analysis/expression_properties.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/analysis/output_schema.hpp"
#include "optimizer/logical_operator.hpp"

#include <cstdint>
#include <utility>
#include <vector>

namespace yaap {

namespace {

void
CollectSubtreeReferencedTables(const LogicalOperator *op, std::set<size_t> &tables)
{
	if (!op)
		return;
	std::set<BindingKey> bindings;
	CollectSubtreeBindings(op, bindings);
	for (const auto &bk : bindings)
		tables.insert(bk.first);
}

void
StripSemiAntiMarkRedundantDistinct(
	std::unique_ptr<LogicalOperator> &right_child,
	const std::vector<std::unique_ptr<Expression>> &join_conditions,
	bool &changed)
{
	std::set<BindingKey> required_bindings;
	for (const auto &cond : join_conditions)
		CollectExpressionBindings(cond.get(), required_bindings);

	std::unique_ptr<LogicalOperator> *slot = &right_child;
	while (*slot && (*slot)->children.size() == 1 && (*slot)->children[0])
	{
		if ((*slot)->type == LogicalOperatorType::LOGICAL_PROJECTION)
		{
			const auto *proj = static_cast<const LogicalProjection *>(slot->get());
			for (const auto &e : proj->expressions)
			{
				if (!IsGuaranteedNonThrowingOptimizerExpr(e.get()))
					return;
			}
			std::set<BindingKey> next_required;
			for (const auto &bk : required_bindings)
			{
				if (bk.first == proj->table_index.index)
				{
					if (bk.second < proj->expressions.size())
						CollectExpressionBindings(proj->expressions[bk.second].get(), next_required);
				}
				else
				{
					next_required.insert(bk);
				}
			}
			required_bindings = std::move(next_required);
			slot = &(*slot)->children[0];
			continue;
		}
		if ((*slot)->type == LogicalOperatorType::LOGICAL_FILTER)
		{
			const auto *flt = static_cast<const LogicalFilter *>(slot->get());
			for (const auto &e : flt->expressions)
			{
				if (!IsGuaranteedNonThrowingOptimizerExpr(e.get()))
					return;
				CollectExpressionBindings(e.get(), required_bindings);
			}
			slot = &(*slot)->children[0];
			continue;
		}
		if ((*slot)->type == LogicalOperatorType::LOGICAL_ORDER)
		{
			const auto *ord = static_cast<const LogicalOrder *>(slot->get());
			for (const auto &o : ord->orders)
			{
				if (!IsGuaranteedNonThrowingOptimizerExpr(o.expression.get()))
					return;
			}
			slot = &(*slot)->children[0];
			continue;
		}
		if ((*slot)->type == LogicalOperatorType::LOGICAL_DISTINCT)
		{
			auto *dist = static_cast<LogicalDistinct *>(slot->get());
			std::set<BindingKey> distinct_col_keys;
			for (const auto &e : dist->expressions)
			{
				if (!IsGuaranteedNonThrowingOptimizerExpr(e.get()))
					return;
				if (e && e->type == ExpressionType::BOUND_COLUMN_REF)
				{
					const auto *cr = static_cast<const BoundColumnRefExpression *>(e.get());
					distinct_col_keys.insert(ToBindingKey(cr->binding));
				}
			}
			if (!dist->expressions.empty() && !required_bindings.empty())
			{
				std::set<size_t> child_tables;
				CollectExposedOutputTables(dist->children[0].get(), child_tables);
				for (const auto &req : required_bindings)
				{
					if (child_tables.count(req.first) > 0 && distinct_col_keys.count(req) == 0)
						return;
				}
			}
			*slot = std::move(dist->children[0]);
			changed = true;
			continue;
		}
		break;
	}
}

void
StripSemiAntiMarkRedundantLimit(std::unique_ptr<LogicalOperator> &right_child,
								bool can_strip_positive_limit,
								bool &changed)
{
	std::unique_ptr<LogicalOperator> *slot = &right_child;
	while (*slot && (*slot)->type == LogicalOperatorType::LOGICAL_PROJECTION &&
		   (*slot)->children.size() == 1)
	{
		const auto *proj = static_cast<const LogicalProjection *>(slot->get());
		for (const auto &e : proj->expressions)
		{
			if (!IsGuaranteedNonThrowingOptimizerExpr(e.get()))
				return;
		}
		slot = &(*slot)->children[0];
	}
	if (!*slot || (*slot)->type != LogicalOperatorType::LOGICAL_LIMIT ||
		(*slot)->children.size() != 1 || !(*slot)->children[0])
	{
		return;
	}
	auto *lim = static_cast<LogicalLimit *>(slot->get());
	if (lim->limit_with_ties || !IsZeroOrNullOffsetExpr(lim->limit_offset.get()))
		return;
	if (IsSubtreeStaticallyEmpty(lim->children[0].get(), false))
		return;
	if (!lim->limit_count ||
		(lim->limit_count->type == ExpressionType::BOUND_CONSTANT &&
		 static_cast<const BoundConstantExpression *>(lim->limit_count.get())->IsNull()))
	{
		*slot = std::move(lim->children[0]);
		changed = true;
		return;
	}
	int64_t cnt = -1;
	if (!TryExtractConstNonNegInt64(lim->limit_count.get(), cnt))
		return;
	if (cnt >= 1 && can_strip_positive_limit &&
		IsSubplanGuaranteedNonThrowing(lim->children[0].get(), true))
	{
		*slot = std::move(lim->children[0]);
		changed = true;
	}
	else if (cnt == 0)
	{
		auto flt = std::make_unique<LogicalFilter>();
		flt->estimated_cardinality = 0;
		flt->expressions.push_back(
			std::make_unique<BoundConstantExpression>(core::Value::Boolean(false)));
		flt->children.push_back(std::move(lim->children[0]));
		*slot = std::move(flt);
		changed = true;
	}
}

void
BoundUnusedDuplicateInsensitiveBranches(std::unique_ptr<LogicalOperator> &node,
										const std::set<size_t> &required_tables_above,
										const std::set<size_t> &correlated_outer_tables,
										bool &changed)
{
	if (!node)
		return;
	switch (node->type)
	{
		case LogicalOperatorType::LOGICAL_PROJECTION: {
			if (node->children.size() != 1 || !node->children[0])
				return;
			auto *proj = static_cast<LogicalProjection *>(node.get());
			std::set<size_t> child_req;
			for (size_t t : required_tables_above)
			{
				if (t != proj->table_index.index)
					child_req.insert(t);
			}
			if (required_tables_above.count(proj->table_index.index) > 0)
			{
				for (const auto &e : proj->expressions)
					CollectReferencedTables(e.get(), child_req);
			}
			else if (proj->guards.preserve_throwing_expressions)
			{
				for (size_t idx = 0; idx < proj->expressions.size(); ++idx)
				{
					const auto &e = proj->expressions[idx];
					if (proj->guards.IsPinned(idx) ||
						!IsGuaranteedNonThrowingOptimizerExpr(e.get()) ||
						ProjectionExprRefsThrowingWindow(e.get(), proj->children[0].get()))
					{
						CollectReferencedTables(e.get(), child_req);
					}
				}
			}
			BoundUnusedDuplicateInsensitiveBranches(
				node->children[0], child_req, correlated_outer_tables, changed);
			return;
		}
		case LogicalOperatorType::LOGICAL_FILTER: {
			if (node->children.size() != 1 || !node->children[0])
				return;
			std::set<size_t> child_req = required_tables_above;
			for (const auto &e : static_cast<LogicalFilter *>(node.get())->expressions)
				CollectReferencedTables(e.get(), child_req);
			BoundUnusedDuplicateInsensitiveBranches(
				node->children[0], child_req, correlated_outer_tables, changed);
			return;
		}
		case LogicalOperatorType::LOGICAL_DISTINCT: {
			if (node->children.size() != 1 || !node->children[0])
				return;
			std::set<size_t> child_req = required_tables_above;
			const auto *dist = static_cast<const LogicalDistinct *>(node.get());
			if (dist->expressions.empty())
			{
				CollectExposedOutputTables(node->children[0].get(), child_req);
			}
			else
			{
				for (const auto &e : dist->expressions)
					CollectReferencedTables(e.get(), child_req);
			}
			BoundUnusedDuplicateInsensitiveBranches(
				node->children[0], child_req, correlated_outer_tables, changed);
			return;
		}
		case LogicalOperatorType::LOGICAL_ORDER: {
			if (node->children.size() != 1 || !node->children[0])
				return;
			std::set<size_t> child_req = required_tables_above;
			for (const auto &o : static_cast<LogicalOrder *>(node.get())->orders)
				CollectReferencedTables(o.expression.get(), child_req);
			BoundUnusedDuplicateInsensitiveBranches(
				node->children[0], child_req, correlated_outer_tables, changed);
			return;
		}
		case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
		case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
		case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
			if (node->children.size() != 2 || !node->children[0] || !node->children[1])
				return;
			auto bound_or_recurse_side = [&](std::unique_ptr<LogicalOperator> &side,
											 const std::set<size_t> &side_needed,
											 const std::set<size_t> &side_corr_outer) {
				if (side_needed.empty() &&
					!IsSubplanProvablyAtMostOneRow(side.get()) &&
					!SubtreeContainsDelimGet(side.get()) &&
					!SubtreeReferencesAnyTable(side.get(), side_corr_outer) &&
					IsSubplanGuaranteedNonThrowing(side.get(), true))
				{
					auto lim = std::make_unique<LogicalLimit>();
					lim->limit_count = std::make_unique<BoundConstantExpression>(
						core::Value::Bigint(1));
					lim->estimated_cardinality = side->estimated_cardinality > 0 ? 1 : 0;
					lim->children.push_back(std::move(side));
					side = std::move(lim);
					changed = true;
				}
				else
				{
					BoundUnusedDuplicateInsensitiveBranches(
						side, side_needed, side_corr_outer, changed);
				}
			};
			std::set<size_t> needed = required_tables_above;
			std::set<size_t> left_tables;
			CollectExposedOutputTables(node->children[0].get(), left_tables);
			std::set<size_t> right_corr_outer = correlated_outer_tables;
			if (node->type != LogicalOperatorType::LOGICAL_CROSS_PRODUCT)
			{
				auto *j = static_cast<LogicalComparisonJoin *>(node.get());
				if (j->null_aware_mark)
					return;
				for (const auto &c : j->conditions)
					CollectReferencedTables(c.get(), needed);
				if (j->dependent ||
					node->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
					node->type == LogicalOperatorType::LOGICAL_DELIM_JOIN)
				{
					right_corr_outer.insert(left_tables.begin(), left_tables.end());
					std::set<size_t> rhs_refs;
					CollectSubtreeReferencedTables(node->children[1].get(), rhs_refs);
					for (size_t t : rhs_refs)
					{
						if (left_tables.count(t) > 0)
							needed.insert(t);
					}
					if (node->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
						node->type == LogicalOperatorType::LOGICAL_DELIM_JOIN)
					{
						for (const auto &cb :
							 static_cast<const LogicalDependentJoin *>(node.get())->correlated_columns)
						{
							if (left_tables.count(cb.table_index.index) > 0)
								needed.insert(cb.table_index.index);
						}
					}
				}
				if (j->join_type == JOIN_SINGLE && !j->mark_index.has_value())
				{
					std::set<size_t> left_needed;
					for (size_t t : left_tables)
					{
						if (needed.count(t) > 0)
							left_needed.insert(t);
					}
					bound_or_recurse_side(node->children[0], left_needed, correlated_outer_tables);
					return;
				}
				if (j->join_type == JOIN_SEMI || j->join_type == JOIN_ANTI)
				{
					std::set<size_t> left_needed;
					for (size_t t : left_tables)
					{
						if (needed.count(t) > 0)
							left_needed.insert(t);
					}
					std::set<size_t> right_tables;
					CollectExposedOutputTables(node->children[1].get(), right_tables);
					std::set<size_t> right_needed;
					for (size_t t : right_tables)
					{
						if (needed.count(t) > 0)
							right_needed.insert(t);
					}
					bound_or_recurse_side(node->children[0], left_needed, correlated_outer_tables);
					bound_or_recurse_side(node->children[1], right_needed, right_corr_outer);
					return;
				}
				auto all_conds_safe = [&]() {
					for (const auto &c : j->conditions)
					{
						if (!IsGuaranteedNonThrowingOptimizerExpr(c.get()))
							return false;
					}
					return true;
				};
				if ((j->join_type == JOIN_LEFT || j->join_type == JOIN_RIGHT) &&
					!j->dependent &&
					node->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN)
				{
					std::set<size_t> right_tables;
					CollectExposedOutputTables(node->children[1].get(), right_tables);
					const size_t nullable_side = (j->join_type == JOIN_LEFT) ? 1u : 0u;
					const size_t preserved_side = 1u - nullable_side;
					const std::set<size_t> &nullable_tables =
						(nullable_side == 0u) ? left_tables : right_tables;
					bool nullable_needed_above = false;
					for (size_t t : nullable_tables)
					{
						if (required_tables_above.count(t) > 0)
						{
							nullable_needed_above = true;
							break;
						}
					}
					const std::set<size_t> &nullable_corr_outer =
						(nullable_side == 1u) ? right_corr_outer : correlated_outer_tables;
					if (!nullable_needed_above &&
						all_conds_safe() &&
						!SubtreeContainsDelimGet(node->children[nullable_side].get()) &&
						!SubtreeReferencesAnyTable(node->children[nullable_side].get(), nullable_corr_outer) &&
						IsSubplanGuaranteedNonThrowing(node->children[nullable_side].get(), true))
					{
						node = std::move(node->children[preserved_side]);
						changed = true;
						BoundUnusedDuplicateInsensitiveBranches(
							node, required_tables_above, correlated_outer_tables, changed);
						return;
					}
					return;
				}
				if (j->join_type != JOIN_INNER)
					return;
				if (!j->dependent &&
					node->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
					all_conds_safe())
				{
					std::set<size_t> right_tables;
					CollectExposedOutputTables(node->children[1].get(), right_tables);
					bool left_needed_above = false;
					for (size_t t : left_tables)
					{
						if (required_tables_above.count(t) > 0)
						{
							left_needed_above = true;
							break;
						}
					}
					bool right_needed_above = false;
					for (size_t t : right_tables)
					{
						if (required_tables_above.count(t) > 0)
						{
							right_needed_above = true;
							break;
						}
					}
					if (!right_needed_above || !left_needed_above)
					{
						const bool left_has_outer_corr =
							SubtreeReferencesAnyTable(node->children[0].get(), correlated_outer_tables);
						const bool right_has_outer_corr =
							SubtreeReferencesAnyTable(node->children[1].get(), right_corr_outer);
						bool can_convert_to_semi = false;
						if (!right_needed_above && !right_has_outer_corr)
						{
							can_convert_to_semi = true;
						}
						else if (!left_needed_above && !left_has_outer_corr)
						{
							std::swap(node->children[0], node->children[1]);
							left_tables = std::move(right_tables);
							can_convert_to_semi = true;
						}
						if (can_convert_to_semi)
						{
							j->join_type = JOIN_SEMI;
							changed = true;
							std::set<size_t> left_needed;
							for (size_t t : left_tables)
							{
								if (needed.count(t) > 0)
									left_needed.insert(t);
							}
							std::set<size_t> post_right_tables;
							CollectExposedOutputTables(node->children[1].get(), post_right_tables);
							std::set<size_t> right_needed;
							for (size_t t : post_right_tables)
							{
								if (needed.count(t) > 0)
									right_needed.insert(t);
							}
							bound_or_recurse_side(node->children[0], left_needed, correlated_outer_tables);
							bound_or_recurse_side(node->children[1], right_needed, right_corr_outer);
							return;
						}
					}
				}
			}
			for (size_t s = 0; s < 2; ++s)
			{
				std::set<size_t> side_tables;
				if (s == 0)
					side_tables = left_tables;
				else
					CollectExposedOutputTables(node->children[1].get(), side_tables);
				std::set<size_t> side_needed;
				for (size_t t : side_tables)
				{
					if (needed.count(t) > 0)
						side_needed.insert(t);
				}
				bound_or_recurse_side(
					node->children[s],
					side_needed,
					s == 1 ? right_corr_outer : correlated_outer_tables);
			}
			return;
		}
		default:
			return;
	}
}

}  // namespace

bool
SimplifySemiAntiMarkJoinNode(std::unique_ptr<LogicalOperator> &plan)
{
	if (!plan ||
		(plan->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
		 plan->type != LogicalOperatorType::LOGICAL_DEPENDENT_JOIN &&
		 plan->type != LogicalOperatorType::LOGICAL_DELIM_JOIN) ||
		plan->children.size() != 2 || !plan->children[0] || !plan->children[1])
	{
		return false;
	}

	auto *join = static_cast<LogicalComparisonJoin *>(plan.get());
	if ((join->join_type != JOIN_SEMI &&
		 join->join_type != JOIN_ANTI &&
		 join->join_type != JOIN_MARK) ||
		join->null_aware_mark)
	{
		return false;
	}

	bool changed = false;
	StripSemiAntiMarkRedundantLimit(plan->children[1], join->conditions.empty(), changed);
	StripSemiAntiMarkRedundantDistinct(plan->children[1], join->conditions, changed);
	if ((join->join_type == JOIN_SEMI || join->join_type == JOIN_ANTI) &&
		IsSubtreeStaticallyEmpty(plan->children[1].get(), false) &&
		IsSubplanGuaranteedNonThrowing(plan->children[1].get(), true, false))
	{
		if (join->join_type == JOIN_SEMI)
		{
			auto flt = std::make_unique<LogicalFilter>();
			flt->estimated_cardinality = 0;
			flt->expressions.push_back(
				std::make_unique<BoundConstantExpression>(core::Value::Boolean(false)));
			flt->children.push_back(std::move(plan->children[0]));
			plan = std::move(flt);
		}
		else
		{
			plan = std::move(plan->children[0]);
		}
		return true;
	}
	return changed;
}

void
SimplifySemiAntiMarkJoinsInPlan(std::unique_ptr<LogicalOperator> &plan, bool &changed)
{
	if (!plan)
		return;
	for (auto &child : plan->children)
		SimplifySemiAntiMarkJoinsInPlan(child, changed);
	if (SimplifySemiAntiMarkJoinNode(plan))
		changed = true;
}

void
BoundSemiAntiMarkUnusedBranchesOnNode(std::unique_ptr<LogicalOperator> &plan,
									  const std::set<size_t> &extra_outer_tables,
									  bool &changed)
{
	if (!plan ||
		(plan->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
		 plan->type != LogicalOperatorType::LOGICAL_DEPENDENT_JOIN &&
		 plan->type != LogicalOperatorType::LOGICAL_DELIM_JOIN) ||
		plan->children.size() != 2 || !plan->children[0] || !plan->children[1])
	{
		return;
	}
	auto *j = static_cast<LogicalComparisonJoin *>(plan.get());
	if ((j->join_type != JOIN_SEMI &&
		 j->join_type != JOIN_ANTI &&
		 j->join_type != JOIN_MARK) ||
		j->null_aware_mark)
	{
		return;
	}
	std::set<size_t> cond_req;
	for (const auto &c : j->conditions)
		CollectReferencedTables(c.get(), cond_req);
	std::set<size_t> outer_tables = extra_outer_tables;
	if (j->dependent || plan->type == LogicalOperatorType::LOGICAL_DELIM_JOIN)
		CollectExposedOutputTables(plan->children[0].get(), outer_tables);
	BoundUnusedDuplicateInsensitiveBranches(plan->children[1], cond_req, outer_tables, changed);
}

namespace {

void
BoundAllSemiAntiMarkUnusedBranchesImpl(std::unique_ptr<LogicalOperator> &plan,
									   const std::set<size_t> &extra_outer_tables,
									   bool &changed)
{
	if (!plan)
		return;
	if ((plan->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
		 plan->type == LogicalOperatorType::LOGICAL_DELIM_JOIN ||
		 plan->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN) &&
		plan->children.size() == 2 && plan->children[0] && plan->children[1])
	{
		const auto *j = static_cast<const LogicalComparisonJoin *>(plan.get());
		BoundAllSemiAntiMarkUnusedBranchesImpl(plan->children[0], extra_outer_tables, changed);
		std::set<size_t> right_outer = extra_outer_tables;
		if (plan->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
			plan->type == LogicalOperatorType::LOGICAL_DELIM_JOIN ||
			j->dependent)
		{
			CollectExposedOutputTables(plan->children[0].get(), right_outer);
		}
		BoundAllSemiAntiMarkUnusedBranchesImpl(plan->children[1], right_outer, changed);
	}
	else
	{
		for (auto &ch : plan->children)
			BoundAllSemiAntiMarkUnusedBranchesImpl(ch, extra_outer_tables, changed);
	}
	BoundSemiAntiMarkUnusedBranchesOnNode(plan, extra_outer_tables, changed);
}

}  // namespace

void
BoundAllSemiAntiMarkUnusedBranches(std::unique_ptr<LogicalOperator> &plan, bool &changed)
{
	BoundAllSemiAntiMarkUnusedBranchesImpl(plan, {}, changed);
}

}  // namespace yaap
