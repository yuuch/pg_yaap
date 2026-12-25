#include "optimizer/rules/subquery/single_join_placement.hpp"

#include "optimizer/analysis/binding_analysis.hpp"
#include "optimizer/analysis/expression_properties.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/analysis/output_schema.hpp"
#include "optimizer/rewrite/constant_null_folding.hpp"
#include "optimizer/rewrite/empty_result_rewriter.hpp"
#include "optimizer/rewrite/expression_rewriter.hpp"
#include "optimizer/rewrite/filter_rewrite_utils.hpp"

#include <algorithm>
#include <map>
#include <set>
#include <utility>
#include <vector>

namespace yaap {

namespace {

bool
IsBoundedPureScalarFilterExpr(const Expression *expr, size_t &budget) noexcept
{
	if (!expr || budget == 0)
		return false;
	--budget;
	switch (expr->type)
	{
		case ExpressionType::BOUND_COLUMN_REF:
		case ExpressionType::BOUND_CONSTANT:
		case ExpressionType::BOUND_SQL_VALUE:
		case ExpressionType::BOUND_PARAM:
			return true;
		case ExpressionType::BOUND_CAST:
			return IsBoundedPureScalarFilterExpr(
				static_cast<const BoundCastExpression *>(expr)->child.get(), budget);
		case ExpressionType::BOUND_CONJUNCTION:
			for (const auto &ch : static_cast<const BoundConjunctionExpression *>(expr)->children)
			{
				if (!IsBoundedPureScalarFilterExpr(ch.get(), budget))
					return false;
			}
			return true;
		case ExpressionType::BOUND_CASE: {
			const auto *c = static_cast<const BoundCaseExpression *>(expr);
			for (const auto &chk : c->case_checks)
			{
				if (!IsBoundedPureScalarFilterExpr(chk.when_expr.get(), budget) ||
					!IsBoundedPureScalarFilterExpr(chk.then_expr.get(), budget))
				{
					return false;
				}
			}
			return !c->else_expr || IsBoundedPureScalarFilterExpr(c->else_expr.get(), budget);
		}
		case ExpressionType::BOUND_FUNCTION: {
			const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
			if (fn->winref != 0 || fn->filter_expr != nullptr)
				return false;
			for (const auto &ch : fn->children)
			{
				if (!IsBoundedPureScalarFilterExpr(ch.get(), budget))
					return false;
			}
			return true;
		}
		default:
			return false;
	}
}

bool
CanRewritePulledUpSingleOrConstFilter(const Expression *expr,
									  const std::map<BindingKey, Expression *> &replacements,
									  size_t &budget) noexcept
{
	if (!expr || budget == 0)
		return false;
	--budget;
	switch (expr->type)
	{
		case ExpressionType::BOUND_COLUMN_REF: {
			const auto *col = static_cast<const BoundColumnRefExpression *>(expr);
			auto it = replacements.find(ToBindingKey(col->binding));
			if (it == replacements.end())
				return true;
			size_t rep_budget = 64;
			return IsBoundedPureScalarFilterExpr(it->second, rep_budget);
		}
		case ExpressionType::BOUND_CONSTANT:
		case ExpressionType::BOUND_SQL_VALUE:
		case ExpressionType::BOUND_PARAM:
			return true;
		case ExpressionType::BOUND_CAST:
			return CanRewritePulledUpSingleOrConstFilter(
				static_cast<const BoundCastExpression *>(expr)->child.get(), replacements, budget);
		case ExpressionType::BOUND_CONJUNCTION:
			for (const auto &ch : static_cast<const BoundConjunctionExpression *>(expr)->children)
			{
				if (!CanRewritePulledUpSingleOrConstFilter(ch.get(), replacements, budget))
					return false;
			}
			return true;
		case ExpressionType::BOUND_CASE: {
			const auto *c = static_cast<const BoundCaseExpression *>(expr);
			for (const auto &chk : c->case_checks)
			{
				if (!CanRewritePulledUpSingleOrConstFilter(
						chk.when_expr.get(), replacements, budget) ||
					!CanRewritePulledUpSingleOrConstFilter(
						chk.then_expr.get(), replacements, budget))
				{
					return false;
				}
			}
			return !c->else_expr ||
				   CanRewritePulledUpSingleOrConstFilter(c->else_expr.get(), replacements, budget);
		}
		case ExpressionType::BOUND_FUNCTION: {
			const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
			if (fn->winref != 0 || fn->filter_expr != nullptr)
				return false;
			for (const auto &ch : fn->children)
			{
				if (!CanRewritePulledUpSingleOrConstFilter(ch.get(), replacements, budget))
					return false;
			}
			return true;
		}
		default:
			return false;
	}
}

bool
HasTopSpineLimit(const LogicalOperator *sub) noexcept
{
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
}

bool
SubtreeHasReorderableCrossProduct(const LogicalOperator *sub) noexcept
{
	if (sub == nullptr)
		return false;
	if (sub->type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT)
	{
		if (sub->children.size() == 2)
		{
			if (IsDummyRootedGateSubtree(sub->children[0].get()))
				return SubtreeHasReorderableCrossProduct(sub->children[1].get());
			if (IsDummyRootedGateSubtree(sub->children[1].get()))
				return SubtreeHasReorderableCrossProduct(sub->children[0].get());
		}
		return true;
	}
	if (sub->type == LogicalOperatorType::LOGICAL_FILTER ||
		sub->type == LogicalOperatorType::LOGICAL_PROJECTION)
	{
		return sub->children.size() == 1 &&
			   SubtreeHasReorderableCrossProduct(sub->children[0].get());
	}
	if (sub->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN)
	{
		const auto *cj = static_cast<const LogicalComparisonJoin *>(sub);
		if (!cj->dependent && cj->join_type == JOIN_INNER && sub->children.size() == 2)
		{
			return SubtreeHasReorderableCrossProduct(sub->children[0].get()) ||
				   SubtreeHasReorderableCrossProduct(sub->children[1].get());
		}
	}
	return false;
}

}  // namespace

OptimizerPass
SingleJoinPlacement::Pass() const
{
	return OptimizerPass::SINGLE_JOIN_PLACEMENT;
}

std::unique_ptr<LogicalOperator>
SingleJoinPlacement::AttachDummyOnetimeGate(
	std::unique_ptr<LogicalOperator> base_plan,
	std::vector<std::unique_ptr<LogicalOperator>> extracted_singles,
	std::vector<std::unique_ptr<Expression>> gate_filters,
	const std::set<size_t> &gate_ancestors)
{
	if (extracted_singles.empty())
	{
		bool zero_gate_safe = true;
		for (const auto &zf : gate_filters)
		{
			if (ExprMayThrow(zf.get()))
			{
				zero_gate_safe = false;
				break;
			}
		}
		if (zero_gate_safe &&
			IsSubtreeStaticallyEmpty(base_plan.get()) &&
			IsSubplanGuaranteedNonThrowing(base_plan.get(),
										   /*allow_single_join_if_at_most_one=*/true))
		{
			ForceSubtreeScansEmpty(base_plan.get(),
								   /*preserve_limit_barrier=*/false,
								   /*clear_onetime_gates=*/true);
			return base_plan;
		}
	}

	std::unique_ptr<LogicalOperator> gate_plan =
		std::make_unique<LogicalDummyScan>(AllocTableIndex());
	gate_plan->estimated_cardinality = 1;
	for (auto it = extracted_singles.rbegin(); it != extracted_singles.rend(); ++it)
	{
		(*it)->children[0] = std::move(gate_plan);
		(*it)->estimated_cardinality = 1;
		gate_plan = std::move(*it);
	}
	gate_plan = Rewrite(
		MakeFilterNode(std::move(gate_plan), std::move(gate_filters)),
		gate_ancestors);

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
	cp->estimated_cardinality =
		(gate_plan->estimated_cardinality == 0) ? 0 : base_plan->estimated_cardinality;
	cp->children.push_back(std::move(base_plan));
	cp->children.push_back(std::move(gate_plan));
	return cp;
}

std::unique_ptr<LogicalOperator>
SingleJoinPlacement::PlaceFilterOverProjection(
	std::unique_ptr<LogicalOperator> filter_plan,
	const std::set<size_t> &ancestor_tables)
{
	auto *filter = static_cast<LogicalFilter *>(filter_plan.get());
	auto projection_plan = std::move(filter_plan->children[0]);
	auto *projection = static_cast<LogicalProjection *>(projection_plan.get());
	if (projection->children.size() != 1 || !projection->children[0] ||
		projection->guards.BlocksFilterPushdown() ||
		ExprListHasConstFalseOrNull(filter->expressions))
	{
		return MakeFilterNode(std::move(projection_plan), std::move(filter->expressions));
	}

	std::set<size_t> chain_single_tables;
	const LogicalOperator *cursor = projection->children[0].get();
	bool has_single_chain = false;
	while (IsUncorrelatedSingleJoinLink(cursor))
	{
		has_single_chain = true;
		CollectOutputTables(cursor->children[1].get(), chain_single_tables);
		cursor = cursor->children[0].get();
	}
	const bool can_extract_pulled_up_gate =
		cursor != nullptr &&
		!IsDummyRootedGateSubtree(cursor) &&
		!SubtreeHasCardinalityOrScopeBarrier(cursor);
	if (!can_extract_pulled_up_gate ||
		(cursor->type == LogicalOperatorType::LOGICAL_WINDOW &&
		 LogicalWindowTargetlistMayThrow(*projection, static_cast<const LogicalWindow &>(*cursor))))
	{
		return MakeFilterNode(std::move(projection_plan), std::move(filter->expressions));
	}

	std::map<BindingKey, Expression *> replacements;
	for (size_t i = 0; i < projection->expressions.size(); ++i)
	{
		replacements.emplace(BindingKey{projection->table_index.index, i},
							 projection->expressions[i].get());
	}

	std::vector<std::unique_ptr<Expression>> keep_filters;
	std::vector<std::unique_ptr<Expression>> single_chain_filters;
	std::vector<std::unique_ptr<Expression>> zero_table_gate_filters;

	for (auto &expression : filter->expressions)
	{
		size_t filter_budget = 64;
		if (CanRewritePulledUpSingleOrConstFilter(expression.get(), replacements, filter_budget))
		{
			auto rewritten =
				CloneExpressionWithExpressionReplacements(expression.get(), replacements);
			FoldConstantNullExpr(rewritten, /*in_filter_truth_context=*/true);
			std::set<size_t> refs;
			CollectReferencedTables(rewritten.get(), refs);
			if (IsSubset(refs, chain_single_tables))
			{
				if (!IsExpressionStaticallyTrue(rewritten.get()))
				{
					if (has_single_chain)
						single_chain_filters.push_back(std::move(rewritten));
					else
						zero_table_gate_filters.push_back(std::move(rewritten));
				}
				continue;
			}
		}
		keep_filters.push_back(std::move(expression));
	}

	std::set<size_t> sub_anc = ancestor_tables;
	for (const auto &pe : projection->expressions)
		if (pe) CollectReferencedTables(pe.get(), sub_anc);
	for (const auto &kf : keep_filters)
		if (kf) CollectReferencedTables(kf.get(), sub_anc);

	if (!single_chain_filters.empty())
	{
		projection->children[0] = Rewrite(
			MakeFilterNode(std::move(projection->children[0]), std::move(single_chain_filters)),
			sub_anc);
		projection_plan->estimated_cardinality = projection->children[0]->estimated_cardinality;
	}

	if (!zero_table_gate_filters.empty())
	{
		projection->children[0] = AttachDummyOnetimeGate(
			std::move(projection->children[0]),
			{},
			std::move(zero_table_gate_filters),
			sub_anc);
		projection_plan->estimated_cardinality = projection->children[0]->estimated_cardinality;
	}

	if (keep_filters.empty())
		return projection_plan;
	return MakeFilterNode(std::move(projection_plan), std::move(keep_filters));
}

std::unique_ptr<LogicalOperator>
SingleJoinPlacement::PlaceFilterOverSingleJoinChain(
	std::unique_ptr<LogicalOperator> filter_plan,
	const std::set<size_t> &ancestor_tables)
{
	auto *filter = static_cast<LogicalFilter *>(filter_plan.get());
	auto join_plan = std::move(filter_plan->children[0]);
	auto keep_filters = std::move(filter->expressions);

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
	LogicalOperator *bottom_single = single_chain.empty() ? nullptr : single_chain.back();
	LogicalOperator *inner_op = bottom_single ? bottom_single->children[0].get() : nullptr;
	if (!inner_op)
		return MakeFilterNode(std::move(join_plan), std::move(keep_filters));

	/*
	 * 1. Extract predicates referencing ONLY uncorrelated scalar subqueries
	 * (or 0-table pseudoconstants) into an explicit 1-row LogicalDummyScan gate.
	 */
	const bool inner_has_barrier = SubtreeHasCardinalityOrScopeBarrier(inner_op);
	if (!IsDummyRootedGateSubtree(inner_op))
	{
		std::vector<std::unique_ptr<Expression>> single_only_filters;
		std::vector<std::unique_ptr<Expression>> non_single_filters;
		std::set<size_t> needed_single_tables;
		for (auto &f : keep_filters)
		{
			std::set<size_t> refs;
			CollectReferencedTables(f.get(), refs);
			const bool f_may_throw = ExprMayThrow(f.get());
			const bool allow_hoist = !inner_has_barrier || (chain_all_safe && !f_may_throw);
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
					if (ExpressionReferencesAnyAllowedTable(nf.get(), extracted_single_tables))
						post_cp_filters.push_back(std::move(nf));
					else
						base_only_filters.push_back(std::move(nf));
				}

				std::set<size_t> sub_anc = ancestor_tables;
				for (const auto &pf : post_cp_filters)
					if (pf) CollectReferencedTables(pf.get(), sub_anc);

				std::unique_ptr<LogicalOperator> base_plan =
					base_only_filters.empty()
						? std::move(join_plan)
						: Rewrite(
							  MakeFilterNode(std::move(join_plan), std::move(base_only_filters)),
							  sub_anc);

				auto cp = AttachDummyOnetimeGate(
					std::move(base_plan),
					std::move(extracted_singles),
					std::move(single_only_filters),
					sub_anc);
				if (post_cp_filters.empty())
					return cp;
				return MakeFilterNode(std::move(cp), std::move(post_cp_filters));
			}
			for (auto &sf : single_only_filters)
				non_single_filters.push_back(std::move(sf));
		}
		keep_filters = std::move(non_single_filters);
	}

	/*
	 * 2. Hoist an inner LogicalProjection above the uncorrelated JOIN_SINGLE
	 * chain when no outer operator references the JOIN_SINGLE outputs and no
	 * JOIN_SINGLE link references the projection's own table_index.
	 */
	if (!keep_filters.empty() &&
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
					if (pe) CollectReferencedTables(pe.get(), sub_anc);
				proj->children[0] = Rewrite(
					MakeFilterNode(std::move(join_plan), std::move(rewritten_filters)),
					sub_anc);
				proj_plan->estimated_cardinality = proj->children[0]->estimated_cardinality;
				return proj_plan;
			}
		}
	}

	/*
	 * 3. Push the JOIN_SINGLE chain + referencing filters into the owning arm
	 * of an underlying CROSS_PRODUCT, COMPARISON_JOIN, or DELIM_JOIN.
	 */
	const bool inner_is_cross =
		(inner_op->type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT);
	const bool inner_is_join =
		(inner_op->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
		 inner_op->type == LogicalOperatorType::LOGICAL_DELIM_JOIN);
	const bool inner_is_delim_join =
		(inner_op->type == LogicalOperatorType::LOGICAL_DELIM_JOIN);
	const bool inner_is_unguarded_delim_join =
		inner_is_delim_join &&
		!static_cast<const LogicalDependentJoin *>(inner_op)->has_branch_guard;
	const bool inner_is_nongated_cross =
		inner_is_cross &&
		inner_op->children.size() == 2 &&
		inner_op->children[0] && inner_op->children[1] &&
		HasTopSpineLimit(inner_op->children[1].get()) &&
		!IsDummyRootedGateSubtree(inner_op->children[1].get()) &&
		!IsSubtreeStaticallyEmpty(inner_op->children[1].get());

	bool can_push_inner_left = false;
	bool can_push_inner_right = false;
	bool other_side_can_filter_rows = false;
	if (inner_op->children.size() == 2 && inner_op->children[0] && inner_op->children[1])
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
		if (inner_is_plain_inner_join)
		{
			if (can_push_inner_left &&
				SubtreeHasReorderableCrossProduct(inner_op->children[0].get()))
			{
				can_push_inner_left = false;
			}
			if (can_push_inner_right &&
				SubtreeHasReorderableCrossProduct(inner_op->children[1].get()))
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
				if (rf) CollectReferencedTables(rf.get(), target_anc);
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
			inner_plan->children[target_side] = Rewrite(
				MakeFilterNode(std::move(join_plan), std::move(pushed_filters)),
				target_anc);
			if (remaining_filters.empty())
				return inner_plan;
			return Rewrite(
				MakeFilterNode(std::move(inner_plan), std::move(remaining_filters)),
				ancestor_tables);
		}
	}

	return MakeFilterNode(std::move(join_plan), std::move(keep_filters));
}

std::unique_ptr<LogicalOperator>
SingleJoinPlacement::Rewrite(std::unique_ptr<LogicalOperator> plan,
							 const std::set<size_t> &ancestor_tables)
{
	if (!plan)
		return nullptr;

	std::set<size_t> node_ancestors = ancestor_tables;
	if (plan->type != LogicalOperatorType::LOGICAL_FILTER)
		CollectOperatorAncestorTables(*plan, node_ancestors);

	{
		std::set<size_t> child_ancestors = node_ancestors;
		if (plan->type == LogicalOperatorType::LOGICAL_FILTER)
		{
			for (const auto &e : static_cast<const LogicalFilter *>(plan.get())->expressions)
			{
				if (e)
					CollectReferencedTables(e.get(), child_ancestors);
			}
		}
		for (auto &child : plan->children)
			child = Rewrite(std::move(child), child_ancestors);
	}

	if (plan->type != LogicalOperatorType::LOGICAL_FILTER ||
		plan->children.size() != 1 ||
		!plan->children[0])
	{
		return plan;
	}

	auto *filter = static_cast<LogicalFilter *>(plan.get());
	SplitConjunctionList(filter->expressions);
	filter->expressions.erase(
		std::remove_if(filter->expressions.begin(), filter->expressions.end(),
					   [](const std::unique_ptr<Expression> &e) {
						   return IsExpressionStaticallyTrue(e.get());
					   }),
		filter->expressions.end());
	if (filter->expressions.empty())
		return std::move(plan->children[0]);

	if (plan->children[0]->type == LogicalOperatorType::LOGICAL_FILTER &&
		plan->children[0]->children.size() == 1 &&
		plan->children[0]->children[0])
	{
		auto child = std::move(plan->children[0]);
		auto *child_filter = static_cast<LogicalFilter *>(child.get());
		for (auto &expression : filter->expressions)
			child_filter->expressions.push_back(std::move(expression));
		return Rewrite(std::move(child), node_ancestors);
	}

	if (plan->children[0]->type == LogicalOperatorType::LOGICAL_PROJECTION)
		return PlaceFilterOverProjection(std::move(plan), node_ancestors);

	if (IsUncorrelatedSingleJoinLink(plan->children[0].get()))
		return PlaceFilterOverSingleJoinChain(std::move(plan), node_ancestors);

	return plan;
}

std::unique_ptr<LogicalOperator>
SingleJoinPlacement::Optimize(std::unique_ptr<LogicalOperator> plan)
{
	if (!plan)
		return nullptr;

	size_t &counter =
		shared_next_table_index_ ? *shared_next_table_index_ : local_next_table_index_;
	counter = std::max(counter, FindMaxTableIndex(plan.get()) + 1);

	const std::set<size_t> root_ancestors = CollectRootPositionalAncestorTables(plan.get());
	return Rewrite(std::move(plan), root_ancestors);
}

}  // namespace yaap
