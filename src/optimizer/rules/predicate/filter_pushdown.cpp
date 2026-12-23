#include "optimizer/rules/predicate/filter_pushdown.hpp"

#include "optimizer/analysis/binding_analysis.hpp"
#include "optimizer/analysis/expression_properties.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/analysis/output_schema.hpp"
#include "optimizer/logical_operator.hpp"
#include "optimizer/rewrite/constant_null_folding.hpp"
#include "optimizer/rewrite/expression_rewriter.hpp"
#include "optimizer/rewrite/filter_rewrite_utils.hpp"
#include "optimizer/rewrite/mark_join_normalization.hpp"
#include "optimizer/rules/predicate/empty_result_propagation.hpp"
#include "optimizer/rules/predicate/filter_pushdown_join.hpp"
#include "optimizer/rules/predicate/predicate_ordering.hpp"
#include "optimizer/statistics/relation_statistics.hpp"

#include <algorithm>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace yaap {

namespace {

const LogicalOperator *
UnwrapPositionalOutputProducer(const LogicalOperator *op) noexcept
{
	while (op != nullptr)
	{
		switch (op->type)
		{
			case LogicalOperatorType::LOGICAL_FILTER:
			case LogicalOperatorType::LOGICAL_ORDER:
			case LogicalOperatorType::LOGICAL_DISTINCT:
			case LogicalOperatorType::LOGICAL_LIMIT:
			case LogicalOperatorType::LOGICAL_WINDOW:
			case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
				if (op->children.size() == 1 && op->children[0] != nullptr)
				{
					op = op->children[0].get();
					continue;
				}
				return op;
			case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
				if (op->children.size() == 2 && op->children[1] != nullptr)
				{
					op = op->children[1].get();
					continue;
				}
				return op;
			case LogicalOperatorType::LOGICAL_RECURSIVE_CTE:
				if (op->children.size() == 3 && op->children[2] != nullptr)
				{
					op = op->children[2].get();
					continue;
				}
				return op;
			default:
				return op;
		}
	}
	return nullptr;
}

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
IsBranchStaticallyFalse(const LogicalOperator *branch,
						const std::vector<std::unique_ptr<Expression>> &branch_filters)
{
	if (!branch || branch_filters.empty())
		return false;
	for (const auto &f : branch_filters)
	{
		if (IsExpressionStaticallyFalse(f.get()))
			return true;
	}
	while (branch)
	{
		if (branch->type == LogicalOperatorType::LOGICAL_FILTER ||
			branch->type == LogicalOperatorType::LOGICAL_ORDER ||
			branch->type == LogicalOperatorType::LOGICAL_DISTINCT ||
			branch->type == LogicalOperatorType::LOGICAL_LIMIT ||
			branch->type == LogicalOperatorType::LOGICAL_EXPAND_ROWS)
		{
			if (branch->children.size() != 1)
				return false;
			branch = branch->children[0].get();
			continue;
		}
		if (branch->type == LogicalOperatorType::LOGICAL_MATERIALIZED_CTE)
		{
			if (branch->children.size() != 2)
				return false;
			branch = branch->children[1].get();
			continue;
		}
		if (branch->type == LogicalOperatorType::LOGICAL_RECURSIVE_CTE)
		{
			if (branch->children.size() != 3)
				return false;
			branch = branch->children[2].get();
			continue;
		}
		break;
	}
	if (!branch)
		return false;
	if (branch->type == LogicalOperatorType::LOGICAL_PROJECTION)
	{
		const auto *proj = static_cast<const LogicalProjection *>(branch);
		std::map<BindingKey, Expression *> replacements;
		for (size_t i = 0; i < proj->expressions.size(); ++i)
			replacements.emplace(BindingKey{proj->table_index.index, i}, proj->expressions[i].get());
		for (const auto &f : branch_filters)
		{
			if (CanRewriteProjectionFilter(f.get(), replacements))
			{
				auto rewritten = CloneExpressionWithExpressionReplacements(f.get(), replacements);
				if (IsExpressionStaticallyFalse(rewritten.get()))
					return true;
			}
		}
		return false;
	}
	if (branch->type == LogicalOperatorType::LOGICAL_SET_OPERATION)
	{
		const auto *sub = static_cast<const LogicalSetOperation *>(branch);
		if (sub->setop_type != SetOperationType::UNION || !sub->all ||
			sub->children.size() != 2 || !sub->children[0] || !sub->children[1])
		{
			return false;
		}
		const size_t ncols = sub->output_names.size();
		for (size_t b = 0; b < 2; ++b)
		{
			std::vector<ColumnBinding> child_bindings;
			std::vector<std::string> child_names;
			std::vector<core::LogicalType> child_types;
			if (!TryExtractBranchOutputs(
					sub->children[b].get(), ncols, child_bindings, child_names, &child_types))
			{
				return false;
			}
			std::vector<std::unique_ptr<BoundColumnRefExpression>> refs;
			std::map<BindingKey, Expression *> replacements;
			refs.reserve(ncols);
			for (size_t i = 0; i < ncols; ++i)
			{
				refs.push_back(std::make_unique<BoundColumnRefExpression>(
					child_bindings[i],
					"setop_branch",
					child_names[i],
					i < child_types.size() ? child_types[i] : core::LogicalType::Invalid()));
				replacements.emplace(BindingKey{sub->table_index.index, i}, refs.back().get());
			}
			std::vector<std::unique_ptr<Expression>> child_filters;
			child_filters.reserve(branch_filters.size());
			for (const auto &f : branch_filters)
			{
				child_filters.push_back(
					CloneExpressionWithExpressionReplacements(f.get(), replacements));
			}
			if (!IsBranchStaticallyFalse(sub->children[b].get(), child_filters))
				return false;
		}
		return true;
	}
	return false;
}

bool
IsNonVolatileScalarProjectionExpr(const Expression *e)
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
				if (!IsNonVolatileScalarProjectionExpr(ch.get()))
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
			return IsNonVolatileScalarProjectionExpr(cast->child.get());
		}
		case ExpressionType::BOUND_CONJUNCTION: {
			for (const auto &ch : static_cast<const BoundConjunctionExpression *>(e)->children)
			{
				if (!IsNonVolatileScalarProjectionExpr(ch.get()))
					return false;
			}
			return true;
		}
		case ExpressionType::BOUND_CASE: {
			const auto *c = static_cast<const BoundCaseExpression *>(e);
			for (const auto &chk : c->case_checks)
			{
				if (!IsNonVolatileScalarProjectionExpr(chk.when_expr.get()) ||
					!IsNonVolatileScalarProjectionExpr(chk.then_expr.get()))
				{
					return false;
				}
			}
			return !c->else_expr || IsNonVolatileScalarProjectionExpr(c->else_expr.get());
		}
		default:
			return false;
	}
}

bool
CanSubstituteSingleUseScalarProjectionRefs(
	const Expression *e,
	const std::map<BindingKey, Expression *> &replacements,
	std::map<BindingKey, size_t> &ref_counts)
{
	if (!e)
		return false;
	switch (e->type)
	{
		case ExpressionType::BOUND_COLUMN_REF: {
			const BindingKey bk = ToBindingKey(
				static_cast<const BoundColumnRefExpression *>(e)->binding);
			const auto it = replacements.find(bk);
			if (it == replacements.end())
				return true;
			if (!IsNonVolatileScalarProjectionExpr(it->second))
				return false;
			if (it->second->type != ExpressionType::BOUND_COLUMN_REF &&
				it->second->type != ExpressionType::BOUND_CONSTANT &&
				++ref_counts[bk] > 1)
			{
				return false;
			}
			return true;
		}
		case ExpressionType::BOUND_CONSTANT:
		case ExpressionType::BOUND_SQL_VALUE:
		case ExpressionType::BOUND_PARAM:
			return true;
		case ExpressionType::BOUND_FUNCTION: {
			const auto *fn = static_cast<const BoundFunctionExpression *>(e);
			if (fn->winref != 0 || fn->filter_expr != nullptr)
				return false;
			for (const auto &ch : fn->children)
			{
				if (!CanSubstituteSingleUseScalarProjectionRefs(ch.get(), replacements, ref_counts))
					return false;
			}
			return true;
		}
		case ExpressionType::BOUND_CAST:
			return CanSubstituteSingleUseScalarProjectionRefs(
				static_cast<const BoundCastExpression *>(e)->child.get(),
				replacements,
				ref_counts);
		case ExpressionType::BOUND_CONJUNCTION: {
			for (const auto &ch : static_cast<const BoundConjunctionExpression *>(e)->children)
			{
				if (!CanSubstituteSingleUseScalarProjectionRefs(ch.get(), replacements, ref_counts))
					return false;
			}
			return true;
		}
		case ExpressionType::BOUND_CASE: {
			const auto *c = static_cast<const BoundCaseExpression *>(e);
			for (const auto &chk : c->case_checks)
			{
				if (!CanSubstituteSingleUseScalarProjectionRefs(
						chk.when_expr.get(), replacements, ref_counts) ||
					!CanSubstituteSingleUseScalarProjectionRefs(
						chk.then_expr.get(), replacements, ref_counts))
				{
					return false;
				}
			}
			return !c->else_expr ||
				   CanSubstituteSingleUseScalarProjectionRefs(
					   c->else_expr.get(), replacements, ref_counts);
		}
		default:
			return false;
	}
}

/*
 * When a projection wraps an INNER JOIN or CROSS PRODUCT, allow substituting
 * single-use non-volatile scalar projection expressions into an outer filter
 * if the rewritten filter references only one side of that join. Pushing the
 * filter below the join avoids multiplying expensive scalar calls (e.g.
 * full-text/regex) by the cardinality of the other side.
 */
std::unique_ptr<Expression>
TryRewriteSingleSideScalarProjectionFilter(
	const Expression *expr,
	const std::map<BindingKey, Expression *> &replacements,
	const std::set<size_t> &left_tables,
	const std::set<size_t> &right_tables)
{
	if (!expr)
		return nullptr;
	std::map<BindingKey, size_t> ref_counts;
	if (!CanSubstituteSingleUseScalarProjectionRefs(expr, replacements, ref_counts))
		return nullptr;
	auto rewritten = CloneExpressionWithExpressionReplacements(expr, replacements);
	std::set<size_t> refs;
	CollectReferencedTables(rewritten.get(), refs);
	if (refs.empty() || (!IsSubset(refs, left_tables) && !IsSubset(refs, right_tables)))
		return nullptr;
	return rewritten;
}

}  // namespace

OptimizerPass
FilterPushdown::Pass() const
{
	return OptimizerPass::FILTER_PUSHDOWN;
}

void
FilterPushdown::SplitConjunctions(std::vector<std::unique_ptr<Expression>> &expressions)
{
	SplitConjunctionList(expressions);
}

void
FilterPushdown::CheckMarkToSemi(LogicalOperator *plan, std::set<size_t> table_bindings)
{
	DisableMarkJoinConversionForConsumedMarkers(plan, std::move(table_bindings));
}

std::unique_ptr<LogicalOperator>
FilterPushdown::PushIntoCrossProduct(std::unique_ptr<LogicalOperator> filter_plan,
									 const std::set<size_t> &ancestor_tables)
{
	auto *filter = static_cast<LogicalFilter *>(filter_plan.get());
	SplitConjunctions(filter->expressions);

	auto cross_product = std::move(filter_plan->children[0]);
	auto *cross = static_cast<LogicalCrossProduct *>(cross_product.get());

	std::set<size_t> left_tables;
	std::set<size_t> right_tables;
	CollectOutputTables(cross->children[0].get(), left_tables);
	CollectOutputTables(cross->children[1].get(), right_tables);

	std::vector<std::unique_ptr<Expression>> keep_filters;
	std::vector<std::unique_ptr<Expression>> left_filters;
	std::vector<std::unique_ptr<Expression>> right_filters;
	SplitFiltersByChildTables(filter->expressions, left_tables, right_tables, false,
							  keep_filters, left_filters, right_filters);

	if (!left_filters.empty())
	{
		std::set<size_t> sub_anc = ancestor_tables;
		for (const auto &kf : keep_filters)
			if (kf) CollectReferencedTables(kf.get(), sub_anc);
		for (const auto &rf : right_filters)
			if (rf) CollectReferencedTables(rf.get(), sub_anc);
		cross->children[0] = Rewrite(
			MakeFilterNode(std::move(cross->children[0]), std::move(left_filters)),
			sub_anc);
	}
	if (!right_filters.empty())
	{
		std::set<size_t> sub_anc = ancestor_tables;
		for (const auto &kf : keep_filters)
			if (kf) CollectReferencedTables(kf.get(), sub_anc);
		cross->children[1] = Rewrite(
			MakeFilterNode(std::move(cross->children[1]), std::move(right_filters)),
			sub_anc);
	}

	if (!keep_filters.empty() && cross->children.size() == 2 && cross->children[0] && cross->children[1])
	{
		std::map<BindingKey, const BoundConstantExpression *> left_const_eqs;
		std::map<BindingKey, const BoundConstantExpression *> right_const_eqs;
		CollectKnownOutputConstants(cross->children[0].get(), left_const_eqs);
		CollectKnownOutputConstants(cross->children[1].get(), right_const_eqs);

		std::vector<std::unique_ptr<Expression>> derived_right_filters;
		std::vector<std::unique_ptr<Expression>> derived_left_filters;
		for (const auto &cond : keep_filters)
		{
			if (!cond || cond->type != ExpressionType::BOUND_FUNCTION)
				continue;
			const auto *fn = static_cast<const BoundFunctionExpression *>(cond.get());
			if (!left_const_eqs.empty())
			{
				if (auto derived = TryDeriveRightFilterFromLeftConstant(
						fn, left_const_eqs, right_tables, &right_const_eqs))
				{
					derived_right_filters.push_back(std::move(derived));
				}
			}
			if (!right_const_eqs.empty())
			{
				if (auto derived = TryDeriveRightFilterFromLeftConstant(
						fn, right_const_eqs, left_tables, &left_const_eqs))
				{
					derived_left_filters.push_back(std::move(derived));
				}
			}
		}
		if (!derived_left_filters.empty())
		{
			std::set<size_t> sub_anc = ancestor_tables;
			for (const auto &kf : keep_filters)
				if (kf) CollectReferencedTables(kf.get(), sub_anc);
			for (const auto &df : derived_right_filters)
				if (df) CollectReferencedTables(df.get(), sub_anc);
			cross->children[0] = Rewrite(
				MakeFilterNode(std::move(cross->children[0]), std::move(derived_left_filters)),
				sub_anc);
		}
		if (!derived_right_filters.empty())
		{
			std::set<size_t> sub_anc = ancestor_tables;
			for (const auto &kf : keep_filters)
				if (kf) CollectReferencedTables(kf.get(), sub_anc);
			cross->children[1] = Rewrite(
				MakeFilterNode(std::move(cross->children[1]), std::move(derived_right_filters)),
				sub_anc);
		}
	}

	if (keep_filters.empty())
	{
		cross_product->estimated_cardinality = SaturatingCardinalityMul(
			cross_product->children[0]->estimated_cardinality,
			cross_product->children[1]->estimated_cardinality);
		return cross_product;
	}
	return MakeFilterNode(std::move(cross_product), std::move(keep_filters));
}

std::unique_ptr<LogicalOperator>
FilterPushdown::PushIntoProjection(std::unique_ptr<LogicalOperator> filter_plan,
								   const std::set<size_t> &ancestor_tables)
{
	auto *filter = static_cast<LogicalFilter *>(filter_plan.get());
	SplitConjunctions(filter->expressions);

	auto projection_plan = std::move(filter_plan->children[0]);
	auto *projection = static_cast<LogicalProjection *>(projection_plan.get());
	if (projection->children.size() != 1 || !projection->children[0] ||
		projection->guards.BlocksFilterPushdown())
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
	if (cursor != nullptr &&
		cursor->type == LogicalOperatorType::LOGICAL_WINDOW &&
		LogicalWindowTargetlistMayThrow(*projection, static_cast<const LogicalWindow &>(*cursor)))
	{
		return MakeFilterNode(std::move(projection_plan), std::move(filter->expressions));
	}

	std::map<BindingKey, Expression *> replacements;
	for (size_t i = 0; i < projection->expressions.size(); ++i)
		replacements.emplace(BindingKey{projection->table_index.index, i}, projection->expressions[i].get());

	std::vector<std::unique_ptr<Expression>> keep_filters;
	std::vector<std::unique_ptr<Expression>> push_filters;
	std::vector<std::unique_ptr<Expression>> zero_table_gate_filters;

	const LogicalOperator *proj_child = projection->children[0].get();
	bool proj_over_inner_or_cross = false;
	std::set<size_t> proj_child_left_tables;
	std::set<size_t> proj_child_right_tables;
	if (proj_child && proj_child->children.size() == 2 &&
		proj_child->children[0] && proj_child->children[1] &&
		(proj_child->type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT ||
		 (proj_child->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
		  !static_cast<const LogicalComparisonJoin *>(proj_child)->dependent &&
		  static_cast<const LogicalComparisonJoin *>(proj_child)->join_type == JOIN_INNER)))
	{
		proj_over_inner_or_cross = true;
		CollectOutputTables(proj_child->children[0].get(), proj_child_left_tables);
		CollectOutputTables(proj_child->children[1].get(), proj_child_right_tables);
	}

	for (auto &expression : filter->expressions)
	{
		if (CanRewriteProjectionFilter(expression.get(), replacements))
		{
			auto rewritten = CloneExpressionWithExpressionReplacements(expression.get(), replacements);
			if (!IsExpressionStaticallyTrue(rewritten.get()))
				push_filters.push_back(std::move(rewritten));
			continue;
		}
		if (proj_over_inner_or_cross)
		{
			if (auto rewritten = TryRewriteSingleSideScalarProjectionFilter(
					expression.get(),
					replacements,
					proj_child_left_tables,
					proj_child_right_tables))
			{
				if (!IsExpressionStaticallyTrue(rewritten.get()))
					push_filters.push_back(std::move(rewritten));
				continue;
			}
		}
		size_t filter_budget = 64;
		if (can_extract_pulled_up_gate &&
			CanRewritePulledUpSingleOrConstFilter(expression.get(), replacements, filter_budget))
		{
			auto rewritten = CloneExpressionWithExpressionReplacements(expression.get(), replacements);
			FoldConstantNullExpr(rewritten, /*in_filter_truth_context=*/true);
			std::set<size_t> refs;
			CollectReferencedTables(rewritten.get(), refs);
			if (IsSubset(refs, chain_single_tables))
			{
				if (!IsExpressionStaticallyTrue(rewritten.get()))
				{
					if (has_single_chain)
						push_filters.push_back(std::move(rewritten));
					else
						zero_table_gate_filters.push_back(std::move(rewritten));
				}
				continue;
			}
		}
		keep_filters.push_back(std::move(expression));
	}

	if (!push_filters.empty())
	{
		std::set<size_t> sub_anc = ancestor_tables;
		for (const auto &pe : projection->expressions)
		{
			if (pe)
				CollectReferencedTables(pe.get(), sub_anc);
		}
		for (const auto &kf : keep_filters)
		{
			if (kf)
				CollectReferencedTables(kf.get(), sub_anc);
		}
		projection->children[0] = Rewrite(
			MakeFilterNode(std::move(projection->children[0]), std::move(push_filters)),
			sub_anc);
		projection_plan->estimated_cardinality = projection->children[0]->estimated_cardinality;
	}

	if (!zero_table_gate_filters.empty())
	{
		bool zero_gate_safe = true;
		for (const auto &zf : zero_table_gate_filters)
		{
			if (ExprMayThrow(zf.get()))
			{
				zero_gate_safe = false;
				break;
			}
		}
		if (zero_gate_safe &&
			IsSubtreeStaticallyEmpty(projection->children[0].get()) &&
			IsSubplanGuaranteedNonThrowing(projection->children[0].get(),
										   /*allow_single_join_if_at_most_one=*/true))
		{
			ForceSubtreeScansEmpty(projection->children[0].get(),
								   /*preserve_limit_barrier=*/false,
								   /*clear_onetime_gates=*/true);
			projection_plan->estimated_cardinality = 0;
		}
		else
		{
			std::set<size_t> gate_anc = ancestor_tables;
			for (const auto &pe : projection->expressions)
			{
				if (pe)
					CollectReferencedTables(pe.get(), gate_anc);
			}
			for (const auto &kf : keep_filters)
			{
				if (kf)
					CollectReferencedTables(kf.get(), gate_anc);
			}
			std::unique_ptr<LogicalOperator> gate_plan =
				std::make_unique<LogicalDummyScan>(AllocTableIndex());
			gate_plan->estimated_cardinality = 1;
			gate_plan = Rewrite(
				MakeFilterNode(std::move(gate_plan), std::move(zero_table_gate_filters)),
				gate_anc);
			auto cp = std::make_unique<LogicalCrossProduct>();
			cp->estimated_cardinality = (gate_plan->estimated_cardinality == 0)
											? 0
											: projection->children[0]->estimated_cardinality;
			cp->children.push_back(std::move(projection->children[0]));
			cp->children.push_back(std::move(gate_plan));
			projection_plan->estimated_cardinality = cp->estimated_cardinality;
			projection->children[0] = std::move(cp);
		}
	}

	if (keep_filters.empty())
		return projection_plan;
	return MakeFilterNode(std::move(projection_plan), std::move(keep_filters));
}

std::unique_ptr<LogicalOperator>
FilterPushdown::PushIntoAggregate(std::unique_ptr<LogicalOperator> filter_plan,
								  const std::set<size_t> &ancestor_tables)
{
	auto *filter = static_cast<LogicalFilter *>(filter_plan.get());
	SplitConjunctions(filter->expressions);

	auto aggregate_plan = std::move(filter_plan->children[0]);
	auto *aggregate = static_cast<LogicalAggregate *>(aggregate_plan.get());
	if (aggregate->children.size() != 1 || !aggregate->children[0] || aggregate->groups.empty())
		return MakeFilterNode(std::move(aggregate_plan), std::move(filter->expressions));

	std::map<BindingKey, Expression *> replacements;
	for (size_t i = 0; i < aggregate->groups.size(); ++i)
		replacements.emplace(BindingKey{aggregate->group_index.index, i}, aggregate->groups[i].get());

	std::vector<std::unique_ptr<Expression>> keep_filters;
	std::vector<std::unique_ptr<Expression>> push_filters;
	for (auto &expression : filter->expressions)
	{
		std::set<size_t> referenced_tables;
		CollectReferencedTables(expression.get(), referenced_tables);
		if (referenced_tables.empty() ||
			referenced_tables.find(aggregate->aggregate_index.index) != referenced_tables.end() ||
			!IsSubset(referenced_tables, std::set<size_t>{aggregate->group_index.index}))
		{
			keep_filters.push_back(std::move(expression));
			continue;
		}
		push_filters.push_back(
			CloneExpressionWithExpressionReplacements(expression.get(), replacements));
	}

	if (!push_filters.empty())
	{
		std::set<size_t> sub_anc = ancestor_tables;
		for (const auto &g : aggregate->groups)
			if (g) CollectReferencedTables(g.get(), sub_anc);
		for (const auto &e : aggregate->expressions)
			if (e) CollectReferencedTables(e.get(), sub_anc);
		for (const auto &kf : keep_filters)
			if (kf) CollectReferencedTables(kf.get(), sub_anc);
		aggregate->children[0] = Rewrite(
			MakeFilterNode(std::move(aggregate->children[0]), std::move(push_filters)),
			sub_anc);
	}

	if (keep_filters.empty())
		return aggregate_plan;
	return MakeFilterNode(std::move(aggregate_plan), std::move(keep_filters));
}

std::unique_ptr<LogicalOperator>
FilterPushdown::PushIntoSetOperation(std::unique_ptr<LogicalOperator> filter_plan,
									 const std::set<size_t> &ancestor_tables)
{
	auto *filter = static_cast<LogicalFilter *>(filter_plan.get());
	SplitConjunctions(filter->expressions);

	auto setop_plan = std::move(filter_plan->children[0]);
	auto *setop = static_cast<LogicalSetOperation *>(setop_plan.get());
	if (setop->setop_type != SetOperationType::UNION || !setop->all ||
		setop->children.size() != 2 || !setop->children[0] || !setop->children[1] ||
		setop->output_names.empty())
	{
		return MakeFilterNode(std::move(setop_plan), std::move(filter->expressions));
	}

	const size_t ncols = setop->output_names.size();
	std::vector<ColumnBinding> branch_bindings[2];
	std::vector<std::string> branch_names[2];
	std::vector<core::LogicalType> branch_types[2];
	for (size_t b = 0; b < 2; ++b)
	{
		if (!TryExtractBranchOutputs(
				setop->children[b].get(), ncols, branch_bindings[b], branch_names[b], &branch_types[b]))
		{
			return MakeFilterNode(std::move(setop_plan), std::move(filter->expressions));
		}
	}

	std::vector<std::unique_ptr<Expression>> keep_filters;
	std::vector<std::unique_ptr<Expression>> push_filters;
	const std::set<size_t> setop_table{setop->table_index.index};
	for (auto &expression : filter->expressions)
	{
		std::set<size_t> referenced_tables;
		CollectReferencedTables(expression.get(), referenced_tables);
		if (!referenced_tables.empty() && IsSubset(referenced_tables, setop_table))
			push_filters.push_back(std::move(expression));
		else
			keep_filters.push_back(std::move(expression));
	}

	if (push_filters.empty())
		return MakeFilterNode(std::move(setop_plan), std::move(keep_filters));

	std::vector<std::unique_ptr<Expression>> branch_filters[2];
	bool branch_false[2] = {false, false};
	for (size_t b = 0; b < 2; ++b)
	{
		std::vector<std::unique_ptr<BoundColumnRefExpression>> refs;
		std::map<BindingKey, Expression *> replacements;
		refs.reserve(ncols);
		for (size_t i = 0; i < ncols; ++i)
		{
			refs.push_back(std::make_unique<BoundColumnRefExpression>(
				branch_bindings[b][i],
				"setop_branch",
				branch_names[b][i],
				i < branch_types[b].size() ? branch_types[b][i] : core::LogicalType::Invalid()));
			replacements.emplace(BindingKey{setop->table_index.index, i}, refs.back().get());
		}
		branch_filters[b].reserve(push_filters.size());
		for (const auto &expression : push_filters)
		{
			branch_filters[b].push_back(
				CloneExpressionWithExpressionReplacements(expression.get(), replacements));
		}
		branch_false[b] = IsBranchStaticallyFalse(setop->children[b].get(), branch_filters[b]);
	}

	std::set<size_t> sub_anc = ancestor_tables;
	for (const auto &kf : keep_filters)
		if (kf) CollectReferencedTables(kf.get(), sub_anc);

	if (branch_false[0] != branch_false[1])
	{
		const size_t survivor = branch_false[0] ? 1 : 0;
		auto survivor_child = std::move(setop->children[survivor]);
		if (!branch_filters[survivor].empty())
		{
			std::set<size_t> surv_anc = sub_anc;
			for (const auto &cb : branch_bindings[survivor])
				surv_anc.insert(cb.table_index.index);
			survivor_child = Rewrite(
				MakeFilterNode(std::move(survivor_child), std::move(branch_filters[survivor])),
				surv_anc);
		}
		auto proj = std::make_unique<LogicalProjection>(setop->table_index);
		proj->output_names = setop->output_names;
		proj->output_semantic_keys = setop->output_semantic_keys;
		proj->expressions.reserve(ncols);
		for (size_t i = 0; i < ncols; ++i)
		{
			std::string col_name = i < setop->output_names.size()
				? setop->output_names[i]
				: "col" + std::to_string(i + 1);
			proj->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
				branch_bindings[survivor][i],
				"setop",
				std::move(col_name),
				i < branch_types[survivor].size()
					? branch_types[survivor][i]
					: core::LogicalType::Invalid()));
		}
		proj->estimated_cardinality = survivor_child ? survivor_child->estimated_cardinality : 0;
		proj->children.push_back(std::move(survivor_child));
		if (keep_filters.empty())
			return proj;
		return MakeFilterNode(std::move(proj), std::move(keep_filters));
	}

	for (size_t b = 0; b < 2; ++b)
	{
		if (!branch_filters[b].empty())
		{
			std::set<size_t> branch_anc = sub_anc;
			const LogicalOperator *prod = UnwrapPositionalOutputProducer(setop->children[b].get());
			if (prod && prod->type != LogicalOperatorType::LOGICAL_PROJECTION &&
				prod->type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY)
			{
				CollectOutputTables(setop->children[b].get(), branch_anc);
			}
			setop->children[b] = Rewrite(
				MakeFilterNode(std::move(setop->children[b]), std::move(branch_filters[b])),
				branch_anc);
		}
	}
	setop->estimated_cardinality = SaturatingCardinalityAdd(
		setop->children[0] ? setop->children[0]->estimated_cardinality : 0,
		setop->children[1] ? setop->children[1]->estimated_cardinality : 0);

	if (keep_filters.empty())
		return setop_plan;
	return MakeFilterNode(std::move(setop_plan), std::move(keep_filters));
}

std::unique_ptr<LogicalOperator>
FilterPushdown::Rewrite(std::unique_ptr<LogicalOperator> plan,
						const std::set<size_t> &ancestor_tables)
{
	class JoinCtx final : public FilterPushdownJoinContext {
	public:
		explicit JoinCtx(FilterPushdown &self) noexcept : self_(self) {}
		TableIndex AllocTableIndex() noexcept override { return self_.AllocTableIndex(); }
		std::unique_ptr<LogicalOperator> OptimizeSubplan(
			std::unique_ptr<LogicalOperator> sub,
			const std::set<size_t> &anc) override
		{
			return self_.OptimizeSubplan(std::move(sub), anc);
		}
		std::unique_ptr<LogicalOperator> RewriteSubplan(
			std::unique_ptr<LogicalOperator> sub,
			const std::set<size_t> &anc) override
		{
			return self_.Rewrite(std::move(sub), anc);
		}
		std::unique_ptr<LogicalOperator> PushIntoCrossProductSubplan(
			std::unique_ptr<LogicalOperator> flt,
			const std::set<size_t> &anc) override
		{
			return self_.PushIntoCrossProduct(std::move(flt), anc);
		}
	private:
		FilterPushdown &self_;
	};
	JoinCtx join_ctx(*this);

	std::set<size_t> node_ancestors = ancestor_tables;
	if (plan->type != LogicalOperatorType::LOGICAL_FILTER)
	{
		auto add_expr_refs = [&](const Expression *e) {
			if (e)
				CollectReferencedTables(e, node_ancestors);
		};
		switch (plan->type)
		{
			case LogicalOperatorType::LOGICAL_PROJECTION:
				for (const auto &e : static_cast<const LogicalProjection *>(plan.get())->expressions)
					add_expr_refs(e.get());
				break;
			case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
				const auto *agg = static_cast<const LogicalAggregate *>(plan.get());
				for (const auto &e : agg->groups)
					add_expr_refs(e.get());
				for (const auto &e : agg->expressions)
					add_expr_refs(e.get());
				break;
			}
			case LogicalOperatorType::LOGICAL_ORDER:
				for (const auto &o : static_cast<const LogicalOrder *>(plan.get())->orders)
					add_expr_refs(o.expression.get());
				break;
			case LogicalOperatorType::LOGICAL_DISTINCT:
				for (const auto &e : static_cast<const LogicalDistinct *>(plan.get())->expressions)
					add_expr_refs(e.get());
				break;
			case LogicalOperatorType::LOGICAL_LIMIT: {
				const auto *lim = static_cast<const LogicalLimit *>(plan.get());
				add_expr_refs(lim->limit_count.get());
				add_expr_refs(lim->limit_offset.get());
				break;
			}
			case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
				add_expr_refs(static_cast<const LogicalExpandRows *>(plan.get())->repeat_count.get());
				break;
			case LogicalOperatorType::LOGICAL_WINDOW: {
				const auto *win = static_cast<const LogicalWindow *>(plan.get());
				for (const auto &e : win->partitions)
					add_expr_refs(e.get());
				for (const auto &o : win->orders)
					add_expr_refs(o.expression.get());
				for (const auto &we : win->window_exprs)
				{
					for (const auto &a : we.args)
						add_expr_refs(a.get());
					add_expr_refs(we.filter_expr.get());
				}
				break;
			}
			case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
			case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
			case LogicalOperatorType::LOGICAL_DELIM_JOIN:
				for (const auto &e : static_cast<const LogicalComparisonJoin *>(plan.get())->conditions)
					add_expr_refs(e.get());
				if (plan->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
					plan->type == LogicalOperatorType::LOGICAL_DELIM_JOIN)
				{
					for (const auto &cc :
						 static_cast<const LogicalDependentJoin *>(plan.get())->correlated_columns)
					{
						node_ancestors.insert(cc.table_index.index);
					}
				}
				break;
			case LogicalOperatorType::LOGICAL_SET_OPERATION:
				for (const auto &ch : plan->children)
				{
					const LogicalOperator *prod = UnwrapPositionalOutputProducer(ch.get());
					if (prod && prod->type != LogicalOperatorType::LOGICAL_PROJECTION &&
						prod->type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY)
					{
						CollectOutputTables(ch.get(), node_ancestors);
					}
				}
				break;
			case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
				for (const auto &ob :
					 static_cast<const LogicalMaterializedCTE *>(plan.get())->output_bindings)
				{
					node_ancestors.insert(ob.table_index.index);
				}
				break;
			case LogicalOperatorType::LOGICAL_RECURSIVE_CTE: {
				const auto *rcte = static_cast<const LogicalRecursiveCTE *>(plan.get());
				for (const auto &ob : rcte->output_bindings)
					node_ancestors.insert(ob.table_index.index);
				for (const auto &rob : rcte->recursive_output_bindings)
					node_ancestors.insert(rob.table_index.index);
				break;
			}
			default:
				break;
		}
	}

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

	if (plan->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
		plan->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
		plan->type == LogicalOperatorType::LOGICAL_DELIM_JOIN)
	{
		plan = PushJoinConditionFilters(join_ctx, std::move(plan), node_ancestors);
	}

	if (plan->type != LogicalOperatorType::LOGICAL_FILTER ||
		plan->children.size() != 1 ||
		!plan->children[0])
	{
		return plan;
	}

	auto *filter = static_cast<LogicalFilter *>(plan.get());
	SplitConjunctions(filter->expressions);
	filter->expressions.erase(
		std::remove_if(filter->expressions.begin(), filter->expressions.end(),
					   [](const std::unique_ptr<Expression> &e) {
						   return IsExpressionStaticallyTrue(e.get());
					   }),
		filter->expressions.end());
	if (filter->expressions.empty())
		return std::move(plan->children[0]);

	if (plan->children[0]->type == LogicalOperatorType::LOGICAL_PROJECTION &&
		plan->children[0]->children.size() == 1 &&
		plan->children[0]->children[0] &&
		!ExprListHasConstFalseOrNull(filter->expressions))
	{
		return PushIntoProjection(std::move(plan), node_ancestors);
	}

	if (HasContradictoryConjuncts(filter->expressions))
	{
		const bool has_const_false = ExprListHasConstFalseOrNull(filter->expressions);
		if (has_const_false)
		{
			ForceSubtreeScansEmpty(plan->children[0].get(),
								   /*preserve_limit_barrier=*/false,
								   /*clear_onetime_gates=*/true);
		}
		else
		{
			ForceSubtreeScansEmptyIfSafe(plan->children[0].get());
		}
		if (has_const_false ||
			IsSubplanGuaranteedNonThrowing(plan->children[0].get(),
										   /*allow_single_join_if_at_most_one=*/true))
		{
			filter->expressions.clear();
			filter->expressions.push_back(
				std::make_unique<BoundConstantExpression>(core::Value::Boolean(false)));
		}
		plan->estimated_cardinality = 0;
		return plan;
	}

	auto &child = plan->children[0];
	if (child->type == LogicalOperatorType::LOGICAL_FILTER &&
		child->children.size() == 1 &&
		child->children[0])
	{
		auto *child_filter = static_cast<LogicalFilter *>(child.get());
		for (auto &expression : filter->expressions)
			child_filter->expressions.push_back(std::move(expression));
		return Rewrite(std::move(child), node_ancestors);
	}
	if (child->type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT)
		return PushIntoCrossProduct(std::move(plan), node_ancestors);

	if (child->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
		child->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
		child->type == LogicalOperatorType::LOGICAL_DELIM_JOIN)
	{
		return PushFilterIntoComparisonJoin(join_ctx, std::move(plan), node_ancestors);
	}

	if (child->type == LogicalOperatorType::LOGICAL_PROJECTION &&
		child->children.size() == 1 && child->children[0])
	{
		return PushIntoProjection(std::move(plan), node_ancestors);
	}

	if (child->type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY &&
		child->children.size() == 1 && child->children[0])
	{
		return PushIntoAggregate(std::move(plan), node_ancestors);
	}

	if (child->type == LogicalOperatorType::LOGICAL_SET_OPERATION &&
		child->children.size() == 2 && child->children[0] && child->children[1])
	{
		return PushIntoSetOperation(std::move(plan), node_ancestors);
	}

	if ((child->type == LogicalOperatorType::LOGICAL_ORDER ||
		 child->type == LogicalOperatorType::LOGICAL_DISTINCT ||
		 child->type == LogicalOperatorType::LOGICAL_EXPAND_ROWS) &&
		child->children.size() == 1 && child->children[0])
	{
		auto wrapper_plan = std::move(child);
		std::set<size_t> child_tables;
		CollectOutputTables(wrapper_plan->children[0].get(), child_tables);

		std::set<BindingKey> distinct_bindings;
		bool check_distinct_keys = false;
		if (wrapper_plan->type == LogicalOperatorType::LOGICAL_DISTINCT)
		{
			const auto &distinct = static_cast<const LogicalDistinct &>(*wrapper_plan);
			if (!distinct.expressions.empty())
			{
				check_distinct_keys = true;
				for (const auto &de : distinct.expressions)
				{
					if (de && de->type == ExpressionType::BOUND_COLUMN_REF)
					{
						distinct_bindings.insert(ToBindingKey(
							static_cast<const BoundColumnRefExpression *>(de.get())->binding));
					}
				}
			}
		}

		auto cols_in_distinct = [&](const Expression *e) -> bool {
			std::set<BindingKey> expr_bindings;
			CollectExpressionBindings(e, expr_bindings);
			for (const auto &bk : expr_bindings)
			{
				if (distinct_bindings.count(bk) == 0)
					return false;
			}
			return true;
		};

		std::vector<std::unique_ptr<Expression>> keep_filters;
		std::vector<std::unique_ptr<Expression>> push_filters;
		for (auto &expression : filter->expressions)
		{
			std::set<size_t> referenced_tables;
			CollectReferencedTables(expression.get(), referenced_tables);
			const bool distinct_ok = !check_distinct_keys || cols_in_distinct(expression.get());
			if (distinct_ok && !referenced_tables.empty() &&
				IsSubset(referenced_tables, child_tables))
			{
				push_filters.push_back(std::move(expression));
			}
			else
			{
				keep_filters.push_back(std::move(expression));
			}
		}

		if (!push_filters.empty())
		{
			std::set<size_t> sub_anc = node_ancestors;
			for (const auto &kf : keep_filters)
				if (kf) CollectReferencedTables(kf.get(), sub_anc);
			wrapper_plan->children[0] = Rewrite(
				MakeFilterNode(std::move(wrapper_plan->children[0]), std::move(push_filters)),
				sub_anc);
			wrapper_plan->estimated_cardinality =
				wrapper_plan->children[0]->estimated_cardinality;
		}
		if (keep_filters.empty())
			return wrapper_plan;
		return MakeFilterNode(std::move(wrapper_plan), std::move(keep_filters));
	}

	if (child->type == LogicalOperatorType::LOGICAL_WINDOW &&
		child->children.size() == 1 && child->children[0])
	{
		auto *win = static_cast<LogicalWindow *>(child.get());
		if (!win->partitions.empty())
		{
			std::vector<std::unique_ptr<Expression>> keep_filters;
			std::vector<std::unique_ptr<Expression>> push_filters;
			for (auto &expression : filter->expressions)
			{
				if (CanPushFilterThroughWindow(expression.get(), *win))
					push_filters.push_back(std::move(expression));
				else
					keep_filters.push_back(std::move(expression));
			}
			if (!push_filters.empty())
			{
				auto window_plan = std::move(child);
				std::set<size_t> sub_anc = node_ancestors;
				for (const auto &kf : keep_filters)
					if (kf) CollectReferencedTables(kf.get(), sub_anc);
				for (const auto &p : win->partitions)
					if (p) CollectReferencedTables(p.get(), sub_anc);
				for (const auto &o : win->orders)
					if (o.expression) CollectReferencedTables(o.expression.get(), sub_anc);
				for (const auto &we : win->window_exprs)
				{
					for (const auto &a : we.args)
						if (a) CollectReferencedTables(a.get(), sub_anc);
					if (we.filter_expr)
						CollectReferencedTables(we.filter_expr.get(), sub_anc);
				}
				window_plan->children[0] = Rewrite(
					MakeFilterNode(std::move(window_plan->children[0]), std::move(push_filters)),
					sub_anc);
				window_plan->estimated_cardinality =
					window_plan->children[0]->estimated_cardinality;
				if (keep_filters.empty())
					return window_plan;
				return MakeFilterNode(std::move(window_plan), std::move(keep_filters));
			}
			filter->expressions = std::move(keep_filters);
		}
		return plan;
	}

	return plan;
}

std::unique_ptr<LogicalOperator>
FilterPushdown::OptimizeSubplan(std::unique_ptr<LogicalOperator> plan,
								const std::set<size_t> &ancestor_tables)
{
	if (!plan)
		return nullptr;

	size_t &counter =
		shared_next_table_index_ ? *shared_next_table_index_ : local_next_table_index_;
	counter = std::max(counter, FindMaxTableIndex(plan.get()) + 1);

	FoldConstantNullExpressionsInPlan(plan.get());
	PruneConstantOrderKeysInPlan(plan);
	CheckMarkToSemi(plan.get(), {});
	plan = Rewrite(std::move(plan), ancestor_tables);
	PropagateEmptySubtreesIfSafe(plan.get());
	OrderFilterConjunctsInPlan(plan.get());
	return plan;
}

std::unique_ptr<LogicalOperator>
FilterPushdown::Optimize(std::unique_ptr<LogicalOperator> plan)
{
	if (!plan)
		return nullptr;

	std::set<size_t> root_ancestors;
	const LogicalOperator *root_prod = UnwrapPositionalOutputProducer(plan.get());
	if (root_prod &&
		root_prod->type != LogicalOperatorType::LOGICAL_PROJECTION &&
		root_prod->type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY)
	{
		CollectOutputTables(plan.get(), root_ancestors);
	}
	return OptimizeSubplan(std::move(plan), root_ancestors);
}

}  // namespace yaap
