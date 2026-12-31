#include "optimizer/rules/subquery/onetime_gate_extraction.hpp"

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

}  // namespace

OptimizerPass
OnetimeGateExtraction::Pass() const
{
	return OptimizerPass::ONETIME_GATE_EXTRACTION;
}

std::unique_ptr<LogicalOperator>
OnetimeGateExtraction::AttachDummyOnetimeGate(
	std::unique_ptr<LogicalOperator> base_plan,
	std::vector<std::unique_ptr<LogicalOperator>> extracted_singles,
	std::vector<std::unique_ptr<Expression>> gate_filters,
	const std::set<size_t> &gate_ancestors)
{
	const bool base_empty_and_safe =
		IsSubtreeStaticallyEmpty(base_plan.get()) &&
		IsSubplanGuaranteedNonThrowing(base_plan.get(),
									   /*allow_single_join_if_at_most_one=*/true);
	if (base_empty_and_safe)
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
			if (zero_gate_safe)
			{
				ForceSubtreeScansEmpty(base_plan.get(),
									   /*preserve_limit_barrier=*/false);
				return base_plan;
			}
		}
		else
		{
			std::set<size_t> extracted_tables;
			for (const auto &s : extracted_singles)
			{
				if (s && s->children.size() > 1 && s->children[1])
					CollectOutputTables(s->children[1].get(), extracted_tables);
			}
			bool any_referenced = false;
			for (size_t t : extracted_tables)
			{
				if (gate_ancestors.count(t) > 0)
				{
					any_referenced = true;
					break;
				}
			}
			if (!any_referenced)
			{
				ForceSubtreeScansEmpty(base_plan.get(),
									   /*preserve_limit_barrier=*/false);
				return base_plan;
			}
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

	if (base_empty_and_safe)
	{
		ForceSubtreeScansEmpty(
			base_plan.get(),
			/*preserve_limit_barrier=*/false);
		ForceSubtreeScansEmpty(
			gate_plan.get(),
			/*preserve_limit_barrier=*/false);
		gate_plan->estimated_cardinality = 0;
	}

	auto cp = std::make_unique<LogicalCrossProduct>();
	cp->estimated_cardinality =
		(gate_plan->estimated_cardinality == 0) ? 0 : base_plan->estimated_cardinality;
	cp->children.push_back(std::move(base_plan));
	cp->children.push_back(std::move(gate_plan));
	return cp;
}

std::unique_ptr<LogicalOperator>
OnetimeGateExtraction::ExtractFromFilterOverProjection(
	std::unique_ptr<LogicalOperator> filter_plan,
	const std::set<size_t> &ancestor_tables)
{
	auto *filter = static_cast<LogicalFilter *>(filter_plan.get());
	auto projection_plan = std::move(filter_plan->children[0]);
	auto *projection = static_cast<LogicalProjection *>(projection_plan.get());
	if (projection->children.size() != 1 || !projection->children[0] ||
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
OnetimeGateExtraction::ExtractFromFilterOverSingleJoinChain(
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
	if (!inner_op || IsDummyRootedGateSubtree(inner_op))
		return MakeFilterNode(std::move(join_plan), std::move(keep_filters));

	const bool inner_has_barrier = SubtreeHasCardinalityOrScopeBarrier(inner_op);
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

	return MakeFilterNode(std::move(join_plan), std::move(non_single_filters));
}

std::unique_ptr<LogicalOperator>
OnetimeGateExtraction::Rewrite(std::unique_ptr<LogicalOperator> plan,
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
		return ExtractFromFilterOverProjection(std::move(plan), node_ancestors);

	if (IsUncorrelatedSingleJoinLink(plan->children[0].get()))
		return ExtractFromFilterOverSingleJoinChain(std::move(plan), node_ancestors);

	return plan;
}

std::unique_ptr<LogicalOperator>
OnetimeGateExtraction::Optimize(std::unique_ptr<LogicalOperator> plan)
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
