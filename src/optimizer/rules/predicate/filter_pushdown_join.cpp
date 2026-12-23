#include "optimizer/rules/predicate/filter_pushdown_join.hpp"

#include "optimizer/analysis/binding_analysis.hpp"
#include "optimizer/analysis/expression_properties.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/analysis/output_schema.hpp"
#include "optimizer/rewrite/constant_null_folding.hpp"
#include "optimizer/rewrite/expression_rewriter.hpp"
#include "optimizer/rewrite/filter_rewrite_utils.hpp"
#include "optimizer/rewrite/mark_join_normalization.hpp"
#include "optimizer/rules/predicate/empty_result_propagation.hpp"
#include "optimizer/statistics/relation_statistics.hpp"

#include <algorithm>
#include <map>
#include <set>
#include <string>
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
		return {false, true, false};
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

void
SplitFiltersByChildTables(std::vector<std::unique_ptr<Expression>> &expressions,
						  const std::set<size_t> &left_tables,
						  const std::set<size_t> &right_tables,
						  bool route_non_left_to_right,
						  std::vector<std::unique_ptr<Expression>> &keep_filters,
						  std::vector<std::unique_ptr<Expression>> &left_filters,
						  std::vector<std::unique_ptr<Expression>> &right_filters)
{
	for (auto &expression : expressions)
	{
		std::set<size_t> referenced_tables;
		CollectReferencedTables(expression.get(), referenced_tables);

		if (!referenced_tables.empty() && IsSubset(referenced_tables, left_tables))
		{
			left_filters.push_back(std::move(expression));
		}
		else if (!referenced_tables.empty() && IsSubset(referenced_tables, right_tables))
		{
			right_filters.push_back(std::move(expression));
		}
		else if (route_non_left_to_right && !referenced_tables.empty())
		{
			bool references_left = false;
			for (auto table_index : referenced_tables)
			{
				if (left_tables.find(table_index) != left_tables.end())
				{
					references_left = true;
					break;
				}
			}
			if (!references_left)
				right_filters.push_back(std::move(expression));
			else
				keep_filters.push_back(std::move(expression));
		}
		else
		{
			keep_filters.push_back(std::move(expression));
		}
	}
}

std::unique_ptr<LogicalOperator>
PushJoinConditionFilters(FilterPushdownJoinContext &ctx,
						 std::unique_ptr<LogicalOperator> join_plan,
						 const std::set<size_t> &ancestor_tables)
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
		join->children[0] = ctx.OptimizeSubplan(
			MakeFilterNode(std::move(join->children[0]), std::move(left_filters)),
			ancestor_tables);
	}
	else
	{
		for (auto &expression : left_filters)
			keep_conditions.push_back(std::move(expression));
	}

	if (!join->null_keys_match &&
		(join->join_type == JOIN_INNER ||
		 join->join_type == JOIN_LEFT ||
		 join->join_type == JOIN_SEMI ||
		 join->join_type == JOIN_ANTI) &&
		join->children.size() == 2 && join->children[0] && join->children[1])
	{
		std::map<BindingKey, const BoundConstantExpression *> left_const_eqs;
		CollectKnownOutputConstants(join->children[0].get(), left_const_eqs);
		if (!left_const_eqs.empty())
		{
			std::map<BindingKey, const BoundConstantExpression *> right_const_eqs;
			CollectKnownOutputConstants(join->children[1].get(), right_const_eqs);
			for (const auto &cond : keep_conditions)
			{
				if (!cond || cond->type != ExpressionType::BOUND_FUNCTION)
					continue;
				const auto *fn = static_cast<const BoundFunctionExpression *>(cond.get());
				if (auto derived = TryDeriveRightFilterFromLeftConstant(
						fn, left_const_eqs, right_tables, &right_const_eqs))
				{
					right_filters.push_back(std::move(derived));
				}
			}
		}
	}

	if (push_policy.push_right && !right_filters.empty())
	{
		join->children[1] = ctx.OptimizeSubplan(
			MakeFilterNode(std::move(join->children[1]), std::move(right_filters)),
			ancestor_tables);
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
							 std::unique_ptr<LogicalOperator> plan,
							 const std::set<size_t> &ancestor_tables)
{
	auto *filter = static_cast<LogicalFilter *>(plan.get());
	auto join_plan = std::move(plan->children[0]);
	auto *join = static_cast<LogicalComparisonJoin *>(join_plan.get());

	std::set<size_t> left_tables;
	std::set<size_t> right_tables;
	CollectOutputTables(join->children[0].get(), left_tables);
	CollectOutputTables(join->children[1].get(), right_tables);

	/*
	 * Outer-join null-rejection reduction: if any top-level WHERE predicate
	 * cannot evaluate to TRUE when all columns of the nullable side are
	 * NULL, NULL-extended rows are guaranteed to be rejected and the outer
	 * join reduces to an inner (or one-sided outer) join.
	 */
	if (join_plan->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
		!join->dependent &&
		(join->join_type == JOIN_LEFT ||
		 join->join_type == JOIN_RIGHT ||
		 join->join_type == JOIN_FULL))
	{
		if (join->join_type == JOIN_LEFT)
		{
			if (FiltersRejectNullTables(filter->expressions, right_tables))
			{
				join->join_type = JOIN_INNER;
				join_plan = PushJoinConditionFilters(ctx, std::move(join_plan), ancestor_tables);
				if (join_plan->type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT)
				{
					plan->children[0] = std::move(join_plan);
					return ctx.PushIntoCrossProductSubplan(std::move(plan), ancestor_tables);
				}
				join = static_cast<LogicalComparisonJoin *>(join_plan.get());
			}
		}
		else if (join->join_type == JOIN_RIGHT)
		{
			if (FiltersRejectNullTables(filter->expressions, left_tables))
			{
				join->join_type = JOIN_INNER;
				join_plan = PushJoinConditionFilters(ctx, std::move(join_plan), ancestor_tables);
				if (join_plan->type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT)
				{
					plan->children[0] = std::move(join_plan);
					return ctx.PushIntoCrossProductSubplan(std::move(plan), ancestor_tables);
				}
				join = static_cast<LogicalComparisonJoin *>(join_plan.get());
			}
		}
		else if (join->join_type == JOIN_FULL)
		{
			const bool rej_right = FiltersRejectNullTables(filter->expressions, right_tables);
			const bool rej_left = FiltersRejectNullTables(filter->expressions, left_tables);
			if (rej_right && rej_left)
				join->join_type = JOIN_INNER;
			else if (rej_right)
				join->join_type = JOIN_LEFT;
			else if (rej_left)
				join->join_type = JOIN_RIGHT;
			if (rej_right || rej_left)
			{
				join_plan = PushJoinConditionFilters(ctx, std::move(join_plan), ancestor_tables);
				if (join_plan->type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT)
				{
					plan->children[0] = std::move(join_plan);
					return ctx.PushIntoCrossProductSubplan(std::move(plan), ancestor_tables);
				}
				join = static_cast<LogicalComparisonJoin *>(join_plan.get());
			}
		}
	}

	const auto push_policy = GetJoinConditionPushPolicy(*join_plan);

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
		const bool keep_or_anc = !keep_filters.empty();
		std::vector<std::unique_ptr<Expression>> safe_left;
		safe_left.reserve(left_filters.size());
		for (auto &lf : left_filters)
		{
			if (keep_or_anc && !IsGuaranteedNonThrowingOptimizerExpr(lf.get()))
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
			if (join->join_type == JOIN_LEFT ||
				join->join_type == JOIN_ANTI ||
				join->join_type == JOIN_SEMI)
			{
				std::map<BindingKey, const BoundConstantExpression *> left_const_eqs;
				for (const auto &lf : left_filters)
				{
					if (!lf || lf->type != ExpressionType::BOUND_FUNCTION)
						continue;
					const auto *fn = static_cast<const BoundFunctionExpression *>(lf.get());
					if (fn->function_name != "=" || fn->children.size() != 2)
						continue;
					const BoundColumnRefExpression *col = nullptr;
					const BoundConstantExpression *con = nullptr;
					if (fn->children[0]->type == ExpressionType::BOUND_COLUMN_REF)
					{
						col = static_cast<const BoundColumnRefExpression *>(fn->children[0].get());
						con = UnwrapConstantExpr(fn->children[1].get());
					}
					else if (fn->children[1]->type == ExpressionType::BOUND_COLUMN_REF)
					{
						col = static_cast<const BoundColumnRefExpression *>(fn->children[1].get());
						con = UnwrapConstantExpr(fn->children[0].get());
					}
					if (col && con && !con->IsNull())
						left_const_eqs[ToBindingKey(col->binding)] = con;
				}
				if (!left_const_eqs.empty())
				{
					SplitConjunctionList(join->conditions);
					std::vector<std::unique_ptr<Expression>> derived_right_filters;
					for (const auto &cond : join->conditions)
					{
						if (!cond || cond->type != ExpressionType::BOUND_FUNCTION)
							continue;
						const auto *fn =
							static_cast<const BoundFunctionExpression *>(cond.get());
						if (auto derived = TryDeriveRightFilterFromLeftConstant(
								fn, left_const_eqs, right_tables))
						{
							derived_right_filters.push_back(std::move(derived));
						}
					}
					if (!derived_right_filters.empty())
					{
						std::set<size_t> sub_anc = ancestor_tables;
						for (const auto &kf : keep_filters)
							if (kf) CollectReferencedTables(kf.get(), sub_anc);
						for (const auto &lf : left_filters)
							if (lf) CollectReferencedTables(lf.get(), sub_anc);
						for (const auto &rf : right_filters)
							if (rf) CollectReferencedTables(rf.get(), sub_anc);
						for (const auto &jc : join->conditions)
							if (jc) CollectReferencedTables(jc.get(), sub_anc);
						join->children[1] = ctx.RewriteSubplan(
							MakeFilterNode(std::move(join->children[1]),
										   std::move(derived_right_filters)),
							sub_anc);
					}
				}
			}
			std::set<size_t> sub_anc = ancestor_tables;
			for (const auto &kf : keep_filters)
				if (kf) CollectReferencedTables(kf.get(), sub_anc);
			for (const auto &rf : right_filters)
				if (rf) CollectReferencedTables(rf.get(), sub_anc);
			for (const auto &jc : join->conditions)
				if (jc) CollectReferencedTables(jc.get(), sub_anc);
			join->children[0] = ctx.RewriteSubplan(
				MakeFilterNode(std::move(join->children[0]), std::move(left_filters)),
				sub_anc);
		}
		else
		{
			for (auto &expression : left_filters)
				keep_filters.push_back(std::move(expression));
		}
	}
	if (!right_filters.empty())
	{
		if (can_push_where_right && push_policy.push_right)
		{
			std::set<size_t> sub_anc = ancestor_tables;
			for (const auto &kf : keep_filters)
				if (kf) CollectReferencedTables(kf.get(), sub_anc);
			for (const auto &jc : join->conditions)
				if (jc) CollectReferencedTables(jc.get(), sub_anc);
			join->children[1] = ctx.RewriteSubplan(
				MakeFilterNode(std::move(join->children[1]), std::move(right_filters)),
				sub_anc);
		}
		else
		{
			for (auto &expression : right_filters)
				keep_filters.push_back(std::move(expression));
		}
	}

	if (keep_filters.empty())
		return join_plan;
	SimplifyExistsStyleMarkJoinFilter(join_plan, keep_filters);
	if (keep_filters.empty())
		return join_plan;

	if (join_plan->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
		join->join_type == JOIN_SINGLE &&
		!join->dependent &&
		!join->has_mark_index &&
		join->conditions.empty() &&
		join->children.size() == 2 && join->children[0] && join->children[1])
	{
		std::vector<LogicalOperator *> single_chain;
		std::set<size_t> chain_single_tables;
		bool chain_all_safe = true;
		LogicalOperator *cursor = join_plan.get();
		while (IsUncorrelatedSingleJoinLink(cursor))
		{
			single_chain.push_back(cursor);
			CollectOutputTables(cursor->children[1].get(), chain_single_tables);
			if (!IsSubplanProvablyAtMostOneRow(cursor->children[1].get()) ||
				!IsSubplanGuaranteedNonThrowing(cursor->children[1].get(),
												/*allow_single_join_if_at_most_one=*/true))
			{
				chain_all_safe = false;
			}
			cursor = cursor->children[0].get();
		}
		LogicalOperator *bottom_single =
			single_chain.empty() ? nullptr : single_chain.back();
		LogicalOperator *inner_op =
			bottom_single ? bottom_single->children[0].get() : nullptr;

		/*
		 * Extract predicates referencing ONLY uncorrelated scalar subqueries
		 * (or 0-table pseudoconstants) into an explicit 1-row LogicalDummyScan
		 * gate so they evaluate once before scanning the base relation.
		 * When inner_op sits behind a subquery pull-up barrier (such as LIMIT),
		 * true bind-time One-Time Filters were already marked with
		 * guards.is_onetime_gate; predicates whose column refs were only folded
		 * away later remained per-row subquery filters, so never hoist throwing
		 * predicates ahead of inner_op.
		 */
		const bool inner_has_barrier = SubtreeHasCardinalityOrScopeBarrier(inner_op);
		if (inner_op && !IsDummyRootedGateSubtree(inner_op))
		{
			std::vector<std::unique_ptr<Expression>> single_only_filters;
			std::vector<std::unique_ptr<Expression>> non_single_filters;
			std::set<size_t> needed_single_tables;
			for (auto &f : keep_filters)
			{
				std::set<size_t> refs;
				CollectReferencedTables(f.get(), refs);
				const bool f_may_throw = ExprMayThrow(f.get());
				const bool allow_hoist =
					!inner_has_barrier || (chain_all_safe && !f_may_throw);
				if (allow_hoist && IsSubset(refs, chain_single_tables))
				{
					needed_single_tables.insert(refs.begin(), refs.end());
					single_only_filters.push_back(std::move(f));
				}
				else
				{
					non_single_filters.push_back(std::move(f));
				}
			}
			if (!single_only_filters.empty())
			{
				std::set<size_t> inner_tables;
				CollectOutputTables(inner_op, inner_tables);
				bool expanded = true;
				bool conflict_with_inner = false;
				while (expanded && !conflict_with_inner)
				{
					expanded = false;
					for (LogicalOperator *s_op : single_chain)
					{
						std::set<size_t> s_out;
						CollectOutputTables(s_op->children[1].get(), s_out);
						bool selected = false;
						for (size_t t : s_out)
						{
							if (needed_single_tables.count(t))
							{
								selected = true;
								break;
							}
						}
						if (selected)
						{
							for (size_t t : chain_single_tables)
							{
								if (!needed_single_tables.count(t) &&
									SubtreeReferencesAnyTable(
										s_op->children[1].get(), std::set<size_t>{t}))
								{
									needed_single_tables.insert(t);
									expanded = true;
								}
							}
						}
						else if (SubtreeReferencesAnyTable(
									 s_op->children[1].get(), needed_single_tables))
						{
							if (SubtreeReferencesAnyTable(s_op->children[1].get(), inner_tables))
							{
								conflict_with_inner = true;
								break;
							}
							needed_single_tables.insert(s_out.begin(), s_out.end());
							expanded = true;
						}
					}
				}

				if (!conflict_with_inner)
				{
					std::vector<std::unique_ptr<LogicalOperator>> extracted_singles;
					std::set<size_t> extracted_single_tables;
					std::unique_ptr<LogicalOperator> *slot = &join_plan;
					while (*slot && IsUncorrelatedSingleJoinLink(slot->get()))
					{
						std::set<size_t> s_out;
						CollectOutputTables((*slot)->children[1].get(), s_out);
						bool extract_this = false;
						for (size_t t : s_out)
						{
							if (needed_single_tables.count(t))
							{
								extract_this = true;
								break;
							}
						}
						if (extract_this)
						{
							extracted_single_tables.insert(s_out.begin(), s_out.end());
							auto shell = std::move(*slot);
							*slot = std::move(shell->children[0]);
							extracted_singles.push_back(std::move(shell));
						}
						else
						{
							slot = &(*slot)->children[0];
						}
					}

					std::vector<std::unique_ptr<Expression>> base_only_filters;
					std::vector<std::unique_ptr<Expression>> post_cp_filters;
					base_only_filters.reserve(non_single_filters.size());
					for (auto &nf : non_single_filters)
					{
						if (ExpressionReferencesAnyAllowedTable(
								nf.get(), extracted_single_tables))
						{
							post_cp_filters.push_back(std::move(nf));
						}
						else
						{
							base_only_filters.push_back(std::move(nf));
						}
					}

					std::set<size_t> sub_anc = ancestor_tables;
					for (const auto &pf : post_cp_filters)
					{
						if (pf)
							CollectReferencedTables(pf.get(), sub_anc);
					}

					std::unique_ptr<LogicalOperator> gate_plan =
						std::make_unique<LogicalDummyScan>(ctx.AllocTableIndex());
					gate_plan->estimated_cardinality = 1;
					for (auto it = extracted_singles.rbegin(); it != extracted_singles.rend(); ++it)
					{
						(*it)->children[0] = std::move(gate_plan);
						(*it)->estimated_cardinality = 1;
						gate_plan = std::move(*it);
					}
					gate_plan = ctx.RewriteSubplan(
						MakeFilterNode(std::move(gate_plan), std::move(single_only_filters)),
						sub_anc);

					std::unique_ptr<LogicalOperator> base_plan =
						base_only_filters.empty()
							? std::move(join_plan)
							: ctx.RewriteSubplan(
								  MakeFilterNode(std::move(join_plan), std::move(base_only_filters)),
								  sub_anc);

					if (IsSubtreeStaticallyEmpty(base_plan.get()) &&
						IsSubplanGuaranteedNonThrowing(
							base_plan.get(), /*allow_single_join_if_at_most_one=*/true))
					{
						ForceSubtreeScansEmpty(
							base_plan.get(),
							/*preserve_limit_barrier=*/false,
							/*clear_onetime_gates=*/true);
						if (IsSubplanGuaranteedNonThrowing(
								gate_plan.get(), /*allow_single_join_if_at_most_one=*/true))
						{
							ForceSubtreeScansEmpty(
								gate_plan.get(),
								/*preserve_limit_barrier=*/false,
								/*clear_onetime_gates=*/true);
							gate_plan->estimated_cardinality = 0;
						}
					}

					auto cp = std::make_unique<LogicalCrossProduct>();
					cp->estimated_cardinality = (gate_plan->estimated_cardinality == 0)
													? 0
													: base_plan->estimated_cardinality;
					cp->children.push_back(std::move(base_plan));
					cp->children.push_back(std::move(gate_plan));
					if (post_cp_filters.empty())
						return cp;
					return MakeFilterNode(std::move(cp), std::move(post_cp_filters));
				}
				for (auto &sf : single_only_filters)
					non_single_filters.push_back(std::move(sf));
			}
			keep_filters = std::move(non_single_filters);
		}

		if (!keep_filters.empty() &&
			inner_op &&
			inner_op->type == LogicalOperatorType::LOGICAL_PROJECTION &&
			inner_op->children.size() == 1 &&
			inner_op->children[0] &&
			!inner_has_barrier &&
			!IsDummyRootedGateSubtree(inner_op))
		{
			auto *proj = static_cast<LogicalProjection *>(inner_op);
			bool single_used_above = false;
			for (size_t st : chain_single_tables)
			{
				if (ancestor_tables.count(st) != 0)
				{
					single_used_above = true;
					break;
				}
			}
			const std::set<size_t> proj_table_set{proj->table_index.index};
			bool chain_refs_proj = false;
			for (const LogicalOperator *s_op : single_chain)
			{
				const auto *sj = static_cast<const LogicalComparisonJoin *>(s_op);
				for (const auto &cond : sj->conditions)
				{
					std::set<size_t> cr;
					CollectReferencedTables(cond.get(), cr);
					if (cr.count(proj->table_index.index) != 0)
					{
						chain_refs_proj = true;
						break;
					}
				}
				if (!chain_refs_proj &&
					(s_op->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
					 s_op->type == LogicalOperatorType::LOGICAL_DELIM_JOIN))
				{
					const auto *dj = static_cast<const LogicalDependentJoin *>(s_op);
					for (const auto &cc : dj->correlated_columns)
					{
						if (cc.table_index.index == proj->table_index.index)
						{
							chain_refs_proj = true;
							break;
						}
					}
				}
				if (!chain_refs_proj &&
					SubtreeReferencesAnyTable(s_op->children[1].get(), proj_table_set))
				{
					chain_refs_proj = true;
				}
				if (chain_refs_proj)
					break;
			}
			if (!single_used_above && !chain_refs_proj)
			{
				std::map<BindingKey, Expression *> replacements;
				for (size_t i = 0; i < proj->expressions.size(); ++i)
				{
					replacements.emplace(BindingKey{proj->table_index.index, i},
										 proj->expressions[i].get());
				}
				bool all_rewritable = true;
				for (const auto &f : keep_filters)
				{
					if (!CanRewriteProjectionFilter(f.get(), replacements))
					{
						all_rewritable = false;
						break;
					}
				}
				if (all_rewritable)
				{
					std::vector<std::unique_ptr<Expression>> rewritten_filters;
					rewritten_filters.reserve(keep_filters.size());
					for (const auto &f : keep_filters)
					{
						rewritten_filters.push_back(
							CloneExpressionWithExpressionReplacements(f.get(), replacements));
					}
					auto proj_plan = std::move(bottom_single->children[0]);
					bottom_single->children[0] = std::move(proj->children[0]);
					for (LogicalOperator *s_op : single_chain)
					{
						s_op->estimated_cardinality =
							bottom_single->children[0]->estimated_cardinality;
					}
					std::set<size_t> sub_anc = ancestor_tables;
					for (const auto &pe : proj->expressions)
					{
						if (pe)
							CollectReferencedTables(pe.get(), sub_anc);
					}
					proj->children[0] = ctx.RewriteSubplan(
						MakeFilterNode(std::move(join_plan), std::move(rewritten_filters)),
						sub_anc);
					proj_plan->estimated_cardinality = proj->children[0]->estimated_cardinality;
					return proj_plan;
				}
			}
		}

		const bool inner_is_cross =
			inner_op && (inner_op->type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT);
		const bool inner_is_join =
			inner_op &&
			(inner_op->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
			 inner_op->type == LogicalOperatorType::LOGICAL_DELIM_JOIN);
		const bool inner_is_delim_join =
			inner_op && (inner_op->type == LogicalOperatorType::LOGICAL_DELIM_JOIN);
		const bool inner_is_unguarded_delim_join =
			inner_is_delim_join &&
			!static_cast<const LogicalDependentJoin *>(inner_op)->has_branch_guard;
		auto has_top_spine_limit = [](const LogicalOperator *sub) noexcept -> bool {
			while (sub != nullptr)
			{
				if (sub->type == LogicalOperatorType::LOGICAL_LIMIT)
					return true;
				if ((sub->type == LogicalOperatorType::LOGICAL_PROJECTION ||
					 sub->type == LogicalOperatorType::LOGICAL_FILTER ||
					 sub->type == LogicalOperatorType::LOGICAL_ORDER ||
					 sub->type == LogicalOperatorType::LOGICAL_DISTINCT) &&
					sub->children.size() == 1)
				{
					sub = sub->children[0].get();
					continue;
				}
				break;
			}
			return false;
		};
		const bool inner_is_nongated_cross =
			inner_is_cross &&
			inner_op->children.size() == 2 &&
			inner_op->children[0] && inner_op->children[1] &&
			has_top_spine_limit(inner_op->children[1].get()) &&
			!IsDummyRootedGateSubtree(inner_op->children[1].get()) &&
			!IsSubtreeStaticallyEmpty(inner_op->children[1].get());
		bool can_push_inner_left = false;
		bool can_push_inner_right = false;
		bool other_side_can_filter_rows = false;
		if (inner_op && inner_op->children.size() == 2 &&
			inner_op->children[0] && inner_op->children[1])
		{
			if (inner_is_cross)
			{
				can_push_inner_left = true;
				can_push_inner_right = true;
				other_side_can_filter_rows = true;
			}
			else if (inner_is_join)
			{
				const auto *ij = static_cast<const LogicalComparisonJoin *>(inner_op);
				if (!ij->dependent)
				{
					if (ij->join_type == JOIN_INNER)
					{
						can_push_inner_left = true;
						can_push_inner_right = true;
						other_side_can_filter_rows = true;
					}
					else if (ij->join_type == JOIN_LEFT)
					{
						can_push_inner_left = true;
					}
					else if ((ij->join_type == JOIN_SEMI || ij->join_type == JOIN_ANTI) &&
							 (!ij->null_keys_match || inner_is_delim_join))
					{
						can_push_inner_left = true;
						other_side_can_filter_rows = true;
					}
				}
			}
		}
		if (other_side_can_filter_rows && !chain_all_safe)
		{
			can_push_inner_left = inner_is_nongated_cross;
			can_push_inner_right = false;
		}
		if (can_push_inner_left || can_push_inner_right)
		{
			std::set<size_t> inner_left_tables;
			std::set<size_t> inner_right_tables;
			CollectOutputTables(inner_op->children[0].get(), inner_left_tables);
			CollectOutputTables(inner_op->children[1].get(), inner_right_tables);
			const bool inner_is_plain_inner_join =
				inner_is_join &&
				!static_cast<const LogicalComparisonJoin *>(inner_op)->dependent &&
				!static_cast<const LogicalComparisonJoin *>(inner_op)->null_keys_match &&
				static_cast<const LogicalComparisonJoin *>(inner_op)->join_type == JOIN_INNER;
			auto subtree_has_reorderable_cross_product =
				[](auto &&self, const LogicalOperator *sub) noexcept -> bool {
					if (sub == nullptr)
						return false;
					if (sub->type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT)
					{
						if (sub->children.size() == 2)
						{
							if (IsDummyRootedGateSubtree(sub->children[0].get()))
								return self(self, sub->children[1].get());
							if (IsDummyRootedGateSubtree(sub->children[1].get()))
								return self(self, sub->children[0].get());
						}
						return true;
					}
					if (sub->type == LogicalOperatorType::LOGICAL_FILTER ||
						sub->type == LogicalOperatorType::LOGICAL_PROJECTION)
					{
						return sub->children.size() == 1 &&
							   self(self, sub->children[0].get());
					}
					if (sub->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN)
					{
						const auto *cj = static_cast<const LogicalComparisonJoin *>(sub);
						if (!cj->dependent && cj->join_type == JOIN_INNER &&
							sub->children.size() == 2)
						{
							return self(self, sub->children[0].get()) ||
								   self(self, sub->children[1].get());
						}
					}
					return false;
				};
			if (inner_is_plain_inner_join)
			{
				if (can_push_inner_left &&
					subtree_has_reorderable_cross_product(
						subtree_has_reorderable_cross_product, inner_op->children[0].get()))
				{
					can_push_inner_left = false;
				}
				if (can_push_inner_right &&
					subtree_has_reorderable_cross_product(
						subtree_has_reorderable_cross_product, inner_op->children[1].get()))
				{
					can_push_inner_right = false;
				}
			}
			const bool allow_throwing_on_left =
				!other_side_can_filter_rows ||
				inner_is_nongated_cross ||
				(inner_is_unguarded_delim_join && chain_all_safe) ||
				((inner_is_plain_inner_join || inner_is_cross) && chain_all_safe &&
				 inner_op->children[1]->estimated_cardinality > 0 &&
				 !IsSubtreeStaticallyEmpty(inner_op->children[1].get()) &&
				 !IsDummyRootedGateSubtree(inner_op->children[1].get()));
			const bool allow_throwing_on_right =
				!other_side_can_filter_rows ||
				((inner_is_plain_inner_join || inner_is_cross) && chain_all_safe &&
				 inner_op->children[0]->estimated_cardinality > 0 &&
				 !IsSubtreeStaticallyEmpty(inner_op->children[0].get()) &&
				 !IsDummyRootedGateSubtree(inner_op->children[0].get()));
			size_t left_matches = 0;
			size_t right_matches = 0;
			for (const auto &f : keep_filters)
			{
				const bool f_safe = IsGuaranteedNonThrowingOptimizerExpr(f.get());
				std::set<size_t> refs;
				CollectReferencedTables(f.get(), refs);
				bool touches_single = false;
				std::set<size_t> non_single;
				for (size_t t : refs)
				{
					if (chain_single_tables.count(t))
						touches_single = true;
					else
						non_single.insert(t);
				}
				if (!touches_single || non_single.empty())
					continue;
				if (can_push_inner_left && (allow_throwing_on_left || f_safe) &&
					IsSubset(non_single, inner_left_tables))
				{
					++left_matches;
				}
				else if (can_push_inner_right && (allow_throwing_on_right || f_safe) &&
						 IsSubset(non_single, inner_right_tables))
				{
					++right_matches;
				}
			}
			if (left_matches > 0 || right_matches > 0)
			{
				const size_t target_side =
					(left_matches >= right_matches && left_matches > 0) ? 0 : 1;
				const bool allow_throwing =
					(target_side == 0) ? allow_throwing_on_left : allow_throwing_on_right;
				std::set<size_t> target_tables =
					(target_side == 0) ? inner_left_tables : inner_right_tables;
				target_tables.insert(chain_single_tables.begin(), chain_single_tables.end());
				std::vector<std::unique_ptr<Expression>> pushed_filters;
				std::vector<std::unique_ptr<Expression>> remaining_filters;
				for (auto &f : keep_filters)
				{
					std::set<size_t> refs;
					CollectReferencedTables(f.get(), refs);
					if (!refs.empty() && IsSubset(refs, target_tables) &&
						(allow_throwing || IsGuaranteedNonThrowingOptimizerExpr(f.get())))
					{
						pushed_filters.push_back(std::move(f));
					}
					else
					{
						remaining_filters.push_back(std::move(f));
					}
				}
				auto inner_plan = std::move(bottom_single->children[0]);
				bottom_single->children[0] = std::move(inner_plan->children[target_side]);
				const size_t base_card = bottom_single->children[0]->estimated_cardinality;
				for (LogicalOperator *s_op : single_chain)
					s_op->estimated_cardinality = base_card;

				std::set<size_t> target_anc = ancestor_tables;
				for (const auto &rf : remaining_filters)
				{
					if (rf)
						CollectReferencedTables(rf.get(), target_anc);
				}
				if (inner_plan->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
					inner_plan->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
					inner_plan->type == LogicalOperatorType::LOGICAL_DELIM_JOIN)
				{
					for (const auto &jc :
						 static_cast<const LogicalComparisonJoin *>(inner_plan.get())->conditions)
					{
						if (jc)
							CollectReferencedTables(jc.get(), target_anc);
					}
					if (inner_plan->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
						inner_plan->type == LogicalOperatorType::LOGICAL_DELIM_JOIN)
					{
						for (const auto &cc :
							 static_cast<const LogicalDependentJoin *>(inner_plan.get())
								 ->correlated_columns)
						{
							target_anc.insert(cc.table_index.index);
						}
					}
				}
				inner_plan->children[target_side] = ctx.RewriteSubplan(
					MakeFilterNode(std::move(join_plan), std::move(pushed_filters)),
					target_anc);
				if (remaining_filters.empty())
					return inner_plan;
				return ctx.RewriteSubplan(
					MakeFilterNode(std::move(inner_plan), std::move(remaining_filters)),
					ancestor_tables);
			}
		}
	}
	if (join->join_type == JOIN_INNER && !join->null_keys_match)
	{
		for (auto &expression : keep_filters)
			join->conditions.push_back(std::move(expression));
		return join_plan;
	}
	return MakeFilterNode(std::move(join_plan), std::move(keep_filters));
}

}  // namespace yaap
