#include "optimizer/rules/subquery/single_join_placement.hpp"

#include "optimizer/analysis/binding_analysis.hpp"
#include "optimizer/analysis/expression_properties.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/analysis/output_schema.hpp"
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

bool
IsNonVolatileSingleFilterExpr(const Expression *e)
{
	if (!e)
		return false;
	switch (e->type)
	{
		case ExpressionType::BOUND_COLUMN_REF:
		case ExpressionType::BOUND_CONSTANT:
		case ExpressionType::BOUND_SQL_VALUE:
		case ExpressionType::BOUND_PARAM:
			return true;
		case ExpressionType::BOUND_FUNCTION: {
			const auto *fn = static_cast<const BoundFunctionExpression *>(e);
			if (fn->winref != 0 || fn->filter_expr != nullptr)
				return false;
			if (fn->bound_fn.IsValid() &&
				!fn->bound_fn.properties.deterministic &&
				(fn->bound_fn.properties.env_deps & core::kFuncEnvDepSessionGuc) == 0)
			{
				return false;
			}
			for (const auto &ch : fn->children)
			{
				if (!IsNonVolatileSingleFilterExpr(ch.get()))
					return false;
			}
			return true;
		}
		case ExpressionType::BOUND_CAST: {
			const auto *cast = static_cast<const BoundCastExpression *>(e);
			if (cast->bound_fn.IsValid() &&
				!cast->bound_fn.properties.deterministic &&
				(cast->bound_fn.properties.env_deps & core::kFuncEnvDepSessionGuc) == 0)
			{
				return false;
			}
			return IsNonVolatileSingleFilterExpr(cast->child.get());
		}
		case ExpressionType::BOUND_CONJUNCTION: {
			for (const auto &ch : static_cast<const BoundConjunctionExpression *>(e)->children)
			{
				if (!IsNonVolatileSingleFilterExpr(ch.get()))
					return false;
			}
			return true;
		}
		case ExpressionType::BOUND_CASE: {
			const auto *c = static_cast<const BoundCaseExpression *>(e);
			for (const auto &chk : c->case_checks)
			{
				if (!IsNonVolatileSingleFilterExpr(chk.when_expr.get()) ||
					!IsNonVolatileSingleFilterExpr(chk.then_expr.get()))
				{
					return false;
				}
			}
			return !c->else_expr || IsNonVolatileSingleFilterExpr(c->else_expr.get());
		}
		default:
			return false;
	}
}

}  // namespace

OptimizerPass
SingleJoinPlacement::Pass() const
{
	return OptimizerPass::SINGLE_JOIN_PLACEMENT;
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

	const bool inner_has_barrier = SubtreeHasCardinalityOrScopeBarrier(inner_op);

	/*
	 * 1. Hoist an inner LogicalProjection above the uncorrelated JOIN_SINGLE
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
	 * 1b. Push an uncorrelated JOIN_SINGLE chain and group-key-only filters
	 * below `(LogicalFilter ->)? LogicalAggregate` when any post-aggregate
	 * predicates are guaranteed non-throwing and independent of the
	 * JOIN_SINGLE outputs.
	 */
	if (!keep_filters.empty())
	{
		LogicalFilter *post_agg_filter = nullptr;
		LogicalAggregate *agg = nullptr;
		if (inner_op->type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY)
		{
			agg = static_cast<LogicalAggregate *>(inner_op);
		}
		else if (inner_op->type == LogicalOperatorType::LOGICAL_FILTER &&
				 inner_op->children.size() == 1 &&
				 inner_op->children[0] != nullptr &&
				 inner_op->children[0]->type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY)
		{
			post_agg_filter = static_cast<LogicalFilter *>(inner_op);
			agg = static_cast<LogicalAggregate *>(inner_op->children[0].get());
		}

		bool post_agg_ok =
			agg != nullptr &&
			agg->children.size() == 1 &&
			agg->children[0] != nullptr &&
			!agg->groups.empty() &&
			!IsDummyRootedGateSubtree(agg->children[0].get());
		if (post_agg_ok && post_agg_filter != nullptr)
		{
			for (const auto &pe : post_agg_filter->expressions)
			{
				if (!IsGuaranteedNonThrowingOptimizerExpr(pe.get()))
				{
					post_agg_ok = false;
					break;
				}
			}
		}

		if (post_agg_ok)
		{
			bool single_used_above = false;
			for (size_t st : chain_single_tables)
			{
				if (ancestor_tables.count(st) != 0)
				{
					single_used_above = true;
					break;
				}
			}
			const std::set<size_t> agg_out_tables{
				agg->group_index.index, agg->aggregate_index.index};
			bool chain_refs_agg = false;
			for (const LogicalOperator *s_op : single_chain)
			{
				const auto *sj = static_cast<const LogicalComparisonJoin *>(s_op);
				for (const auto &cond : sj->conditions)
				{
					if (ExpressionReferencesAnyAllowedTable(cond.get(), agg_out_tables))
					{
						chain_refs_agg = true;
						break;
					}
				}
				if (!chain_refs_agg &&
					(s_op->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
					 s_op->type == LogicalOperatorType::LOGICAL_DELIM_JOIN))
				{
					const auto *dj = static_cast<const LogicalDependentJoin *>(s_op);
					for (const auto &cc : dj->correlated_columns)
					{
						if (agg_out_tables.count(cc.table_index.index) != 0)
						{
							chain_refs_agg = true;
							break;
						}
					}
				}
				if (!chain_refs_agg &&
					SubtreeReferencesAnyTable(s_op->children[1].get(), agg_out_tables))
				{
					chain_refs_agg = true;
				}
				if (chain_refs_agg)
					break;
			}

			if (!single_used_above && !chain_refs_agg)
			{
				std::map<BindingKey, Expression *> replacements;
				for (size_t i = 0; i < agg->groups.size(); ++i)
				{
					replacements.emplace(BindingKey{agg->group_index.index, i},
										 agg->groups[i].get());
				}
				std::set<size_t> allowed_push_tables = chain_single_tables;
				allowed_push_tables.insert(agg->group_index.index);

				struct CandidatePush {
					size_t idx = 0;
					std::unique_ptr<Expression> rewritten;
				};
				std::vector<CandidatePush> pushed_candidates;
				std::vector<size_t> keep_indices;
				bool can_partition = true;
				bool any_touches_single = false;
				for (size_t fi = 0; fi < keep_filters.size(); ++fi)
				{
					const Expression *f = keep_filters[fi].get();
					std::set<size_t> refs;
					CollectReferencedTables(f, refs);
					const bool touches_single =
						ExpressionReferencesAnyAllowedTable(f, chain_single_tables);
					if (IsSubset(refs, allowed_push_tables) &&
						IsNonVolatileSingleFilterExpr(f))
					{
						auto rw = CloneExpressionWithExpressionReplacements(f, replacements);
						if (IsNonVolatileSingleFilterExpr(rw.get()))
						{
							if (touches_single)
								any_touches_single = true;
							pushed_candidates.push_back(CandidatePush{fi, std::move(rw)});
							continue;
						}
					}
					if (touches_single || !IsGuaranteedNonThrowingOptimizerExpr(f))
					{
						can_partition = false;
						break;
					}
					keep_indices.push_back(fi);
				}

				if (can_partition && any_touches_single)
				{
					std::vector<std::unique_ptr<Expression>> pushed_filters;
					pushed_filters.reserve(pushed_candidates.size());
					for (auto &cand : pushed_candidates)
						pushed_filters.push_back(std::move(cand.rewritten));

					std::vector<std::unique_ptr<Expression>> remaining_post_agg;
					remaining_post_agg.reserve(keep_indices.size());
					for (size_t ki : keep_indices)
						remaining_post_agg.push_back(std::move(keep_filters[ki]));

					auto outer_spine = std::move(bottom_single->children[0]);
					LogicalAggregate *agg_ptr = post_agg_filter != nullptr
						? static_cast<LogicalAggregate *>(outer_spine->children[0].get())
						: static_cast<LogicalAggregate *>(outer_spine.get());
					bottom_single->children[0] = std::move(agg_ptr->children[0]);
					const size_t base_card = bottom_single->children[0]->estimated_cardinality;
					for (LogicalOperator *s_op : single_chain)
						s_op->estimated_cardinality = base_card;

					std::set<size_t> sub_anc;
					for (const auto &ge : agg_ptr->groups)
						if (ge) CollectReferencedTables(ge.get(), sub_anc);
					for (const auto &ae : agg_ptr->expressions)
						if (ae) CollectReferencedTables(ae.get(), sub_anc);

					agg_ptr->children[0] = Rewrite(
						MakeFilterNode(std::move(join_plan), std::move(pushed_filters)),
						sub_anc);
					if (!remaining_post_agg.empty())
					{
						if (post_agg_filter != nullptr)
						{
							for (auto &rf : remaining_post_agg)
								post_agg_filter->expressions.push_back(std::move(rf));
							return outer_spine;
						}
						return MakeFilterNode(std::move(outer_spine), std::move(remaining_post_agg));
					}
					return outer_spine;
				}
			}
		}
	}

	/*
	 * 1c. Push a safe uncorrelated JOIN_SINGLE chain + guaranteed non-throwing
	 * filters below an inner LogicalFilter so selective scalar-subquery filters
	 * can continue down into underlying projections, joins, or cross products
	 * ahead of more expensive inner filters.
	 */
	if (!keep_filters.empty() &&
		chain_all_safe &&
		inner_op->type == LogicalOperatorType::LOGICAL_FILTER &&
		inner_op->children.size() == 1 &&
		inner_op->children[0] &&
		!inner_has_barrier &&
		!IsDummyRootedGateSubtree(inner_op))
	{
		bool has_pushable_single_filter = false;
		for (const auto &f : keep_filters)
		{
			if (!IsGuaranteedNonThrowingOptimizerExpr(f.get()))
				continue;
			std::set<size_t> refs;
			CollectReferencedTables(f.get(), refs);
			for (size_t t : refs)
			{
				if (chain_single_tables.count(t) != 0)
				{
					has_pushable_single_filter = true;
					break;
				}
			}
			if (has_pushable_single_filter)
				break;
		}
		if (has_pushable_single_filter)
		{
			std::vector<std::unique_ptr<Expression>> pushed_filters;
			std::vector<std::unique_ptr<Expression>> remaining_filters;
			for (auto &f : keep_filters)
			{
				if (IsGuaranteedNonThrowingOptimizerExpr(f.get()))
					pushed_filters.push_back(std::move(f));
				else
					remaining_filters.push_back(std::move(f));
			}
			auto inner_filter_plan = std::move(bottom_single->children[0]);
			auto *inner_flt = static_cast<LogicalFilter *>(inner_filter_plan.get());
			bottom_single->children[0] = std::move(inner_flt->children[0]);
			const size_t base_card = bottom_single->children[0]->estimated_cardinality;
			for (LogicalOperator *s_op : single_chain)
				s_op->estimated_cardinality = base_card;

			std::set<size_t> sub_anc = ancestor_tables;
			for (const auto &rf : remaining_filters)
				if (rf) CollectReferencedTables(rf.get(), sub_anc);
			for (const auto &inf : inner_flt->expressions)
				if (inf) CollectReferencedTables(inf.get(), sub_anc);

			inner_flt->children[0] = Rewrite(
				MakeFilterNode(std::move(join_plan), std::move(pushed_filters)),
				sub_anc);
			inner_filter_plan->estimated_cardinality =
				inner_flt->children[0]->estimated_cardinality;
			if (remaining_filters.empty())
				return inner_filter_plan;
			return Rewrite(
				MakeFilterNode(std::move(inner_filter_plan), std::move(remaining_filters)),
				ancestor_tables);
		}
	}

	/*
	 * 2. Push the JOIN_SINGLE chain + referencing filters into the owning arm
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

	if (IsUncorrelatedSingleJoinLink(plan->children[0].get()))
		return PlaceFilterOverSingleJoinChain(std::move(plan), node_ancestors);

	return plan;
}

std::unique_ptr<LogicalOperator>
SingleJoinPlacement::Optimize(std::unique_ptr<LogicalOperator> plan)
{
	if (!plan)
		return nullptr;

	const std::set<size_t> root_ancestors = CollectRootPositionalAncestorTables(plan.get());
	return Rewrite(std::move(plan), root_ancestors);
}

}  // namespace yaap
