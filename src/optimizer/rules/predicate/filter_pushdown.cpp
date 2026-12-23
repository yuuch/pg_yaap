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
#include "optimizer/rules/predicate/predicate_ordering.hpp"
#include "optimizer/statistics/relation_statistics.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <functional>
#include <map>
#include <string>
#include <utility>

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

std::unique_ptr<LogicalOperator>
PushJoinConditionFilters(FilterPushdown &rewriter, std::unique_ptr<LogicalOperator> join_plan)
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
		join->children[0] =
			rewriter.Optimize(MakeFilterNode(std::move(join->children[0]), std::move(left_filters)));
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
		join->children[1] = rewriter.Optimize(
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

/*
 * For unordered ROW_NUMBER() OVER (PARTITION BY p...) <= K above a
 * CROSS_PRODUCT(U, C) where U is disjoint from the partition keys and C
 * contains all partition keys:
 *   min(|C_g| * |U|, K) == min(min(|C_g|, K) * min(|U|, K), K)
 * (and 0 iff |C_g| == 0 or |U| == 0).
 * Capping U to LIMIT K and C to K rows per partition avoids exploding the
 * cross product by |C| * |U| before the outer window drops rows > K.
 */
void
TryCapCrossProductUnderUnorderedRankWindow(
	LogicalWindow &win,
	const std::function<TableIndex()> &alloc_table_index)
{
	if (win.rank_limit == 0 || win.rank_limit > 65536 ||
		!win.orders.empty() || win.partitions.empty() ||
		win.window_exprs.size() != 1 ||
		win.window_exprs[0].kind != WindowFunctionKind::ROW_NUMBER ||
		win.children.empty() || win.children[0] == nullptr)
	{
		return;
	}

	LogicalProjection *mid_proj = nullptr;
	LogicalOperator *cross = win.children[0].get();
	if (cross->type == LogicalOperatorType::LOGICAL_PROJECTION &&
		cross->children.size() == 1 && cross->children[0] != nullptr)
	{
		mid_proj = static_cast<LogicalProjection *>(cross);
		cross = mid_proj->children[0].get();
	}
	if (!cross || cross->type != LogicalOperatorType::LOGICAL_CROSS_PRODUCT ||
		cross->children.size() != 2 || !cross->children[0] || !cross->children[1])
	{
		return;
	}

	std::map<BindingKey, Expression *> proj_replacements;
	if (mid_proj)
	{
		for (size_t i = 0; i < mid_proj->expressions.size(); ++i)
		{
			if (mid_proj->expressions[i])
			{
				proj_replacements[{mid_proj->table_index.index, i}] =
					mid_proj->expressions[i].get();
			}
		}
	}

	std::vector<std::unique_ptr<Expression>> remapped_parts;
	std::set<size_t> part_tables;
	for (const auto &p : win.partitions)
	{
		if (!p)
			return;
		std::unique_ptr<Expression> rp;
		if (mid_proj)
		{
			if (!CanRewriteProjectionFilter(p.get(), proj_replacements))
				return;
			rp = CloneExpressionWithExpressionReplacements(p.get(), proj_replacements);
		}
		else
		{
			rp = p->Copy();
		}
		if (!rp || ExprMayThrow(rp.get()))
			return;
		CollectReferencedTables(rp.get(), part_tables);
		remapped_parts.push_back(std::move(rp));
	}
	if (part_tables.empty())
		return;

	std::set<size_t> t0;
	std::set<size_t> t1;
	CollectOutputTables(cross->children[0].get(), t0);
	CollectOutputTables(cross->children[1].get(), t1);
	auto disjoint = [](const std::set<size_t> &a, const std::set<size_t> &b) {
		for (size_t x : a)
		{
			if (b.find(x) != b.end())
				return false;
		}
		return true;
	};
	int u_idx = -1;
	if (disjoint(part_tables, t0) && IsSubset(part_tables, t1))
		u_idx = 0;
	else if (disjoint(part_tables, t1) && IsSubset(part_tables, t0))
		u_idx = 1;
	if (u_idx < 0)
		return;

	const int c_idx = 1 - u_idx;
	LogicalOperator *u_side = cross->children[u_idx].get();
	LogicalOperator *c_side = cross->children[c_idx].get();
	if (IsSubplanProvablyAtMostOneRow(u_side) ||
		IsSubplanProvablyAtMostOneRow(c_side) ||
		!IsSubplanGuaranteedNonThrowing(u_side, /*allow_single_join_if_at_most_one=*/true) ||
		SubtreeContainsDelimGet(u_side) ||
		SubtreeContainsRecursiveCte(u_side))
	{
		return;
	}

	const uint64_t k = win.rank_limit;
	if (u_side->type != LogicalOperatorType::LOGICAL_LIMIT)
	{
		auto lim = std::make_unique<LogicalLimit>();
		lim->limit_count = std::make_unique<BoundConstantExpression>(
			core::Value::Bigint(static_cast<int64_t>(k)));
		lim->estimated_cardinality = std::min<size_t>(
			u_side->estimated_cardinality, static_cast<size_t>(k));
		lim->children.push_back(std::move(cross->children[u_idx]));
		cross->children[u_idx] = std::move(lim);
	}

	if (c_side->type == LogicalOperatorType::LOGICAL_FILTER &&
		c_side->children.size() == 1 && c_side->children[0] &&
		c_side->children[0]->type == LogicalOperatorType::LOGICAL_WINDOW)
	{
		const auto *cw = static_cast<const LogicalWindow *>(c_side->children[0].get());
		if (cw->rank_limit > 0 && cw->rank_limit <= k)
			return;
	}

	const TableIndex inner_win_ti = alloc_table_index();
	auto inner_win = std::make_unique<LogicalWindow>(inner_win_ti);
	inner_win->estimated_cardinality = c_side->estimated_cardinality;
	inner_win->rank_limit = k;
	WindowExprNode wn;
	wn.function_name = "row_number";
	wn.kind = WindowFunctionKind::ROW_NUMBER;
	wn.return_type = core::LogicalType::Bigint();
	wn.output_name = "cross_cap_rownum";
	inner_win->function_names.push_back(wn.function_name);
	inner_win->output_names.push_back(wn.output_name);
	inner_win->window_exprs.push_back(std::move(wn));
	inner_win->partitions = std::move(remapped_parts);
	inner_win->children.push_back(std::move(cross->children[c_idx]));

	auto rn_ref = std::make_unique<BoundColumnRefExpression>(
		ColumnBinding{inner_win_ti, ProjectionIndex{0}},
		"window",
		"cross_cap_rownum",
		core::LogicalType::Bigint());
	auto k_const = std::make_unique<BoundConstantExpression>(
		core::Value::Bigint(static_cast<int64_t>(k)));
	auto rn_pred = MakeBoundComparison("<=", std::move(rn_ref), std::move(k_const));

	auto inner_flt = std::make_unique<LogicalFilter>();
	inner_flt->estimated_cardinality = inner_win->estimated_cardinality;
	inner_flt->expressions.push_back(std::move(rn_pred));
	inner_flt->children.push_back(std::move(inner_win));
	cross->children[c_idx] = std::move(inner_flt);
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
FilterPushdown::PushIntoCrossProduct(std::unique_ptr<LogicalOperator> filter_plan)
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
		std::set<size_t> saved_anc = ancestor_referenced_tables_;
		for (const auto &kf : keep_filters)
			if (kf) CollectReferencedTables(kf.get(), ancestor_referenced_tables_);
		for (const auto &rf : right_filters)
			if (rf) CollectReferencedTables(rf.get(), ancestor_referenced_tables_);
		cross->children[0] = Rewrite(MakeFilterNode(std::move(cross->children[0]), std::move(left_filters)));
		ancestor_referenced_tables_ = std::move(saved_anc);
	}
	if (!right_filters.empty())
	{
		std::set<size_t> saved_anc = ancestor_referenced_tables_;
		for (const auto &kf : keep_filters)
			if (kf) CollectReferencedTables(kf.get(), ancestor_referenced_tables_);
		cross->children[1] = Rewrite(MakeFilterNode(std::move(cross->children[1]), std::move(right_filters)));
		ancestor_referenced_tables_ = std::move(saved_anc);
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
			std::set<size_t> saved_anc = ancestor_referenced_tables_;
			for (const auto &kf : keep_filters)
				if (kf) CollectReferencedTables(kf.get(), ancestor_referenced_tables_);
			for (const auto &df : derived_right_filters)
				if (df) CollectReferencedTables(df.get(), ancestor_referenced_tables_);
			cross->children[0] =
				Rewrite(MakeFilterNode(std::move(cross->children[0]), std::move(derived_left_filters)));
			ancestor_referenced_tables_ = std::move(saved_anc);
		}
		if (!derived_right_filters.empty())
		{
			std::set<size_t> saved_anc = ancestor_referenced_tables_;
			for (const auto &kf : keep_filters)
				if (kf) CollectReferencedTables(kf.get(), ancestor_referenced_tables_);
			cross->children[1] =
				Rewrite(MakeFilterNode(std::move(cross->children[1]), std::move(derived_right_filters)));
			ancestor_referenced_tables_ = std::move(saved_anc);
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
FilterPushdown::PushIntoProjection(std::unique_ptr<LogicalOperator> filter_plan)
{
	auto *filter = static_cast<LogicalFilter *>(filter_plan.get());
	SplitConjunctions(filter->expressions);

	auto projection_plan = std::move(filter_plan->children[0]);
	auto *projection = static_cast<LogicalProjection *>(projection_plan.get());
	if (projection->children.size() != 1 || !projection->children[0] ||
		(projection->preserve_throwing_expressions && projection->is_onetime_gate))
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
		std::set<size_t> saved_anc = ancestor_referenced_tables_;
		for (const auto &pe : projection->expressions)
		{
			if (pe)
				CollectReferencedTables(pe.get(), ancestor_referenced_tables_);
		}
		for (const auto &kf : keep_filters)
		{
			if (kf)
				CollectReferencedTables(kf.get(), ancestor_referenced_tables_);
		}
		projection->children[0] =
			Rewrite(MakeFilterNode(std::move(projection->children[0]), std::move(push_filters)));
		ancestor_referenced_tables_ = std::move(saved_anc);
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
			std::unique_ptr<LogicalOperator> gate_plan =
				std::make_unique<LogicalDummyScan>(AllocTableIndex());
			gate_plan->estimated_cardinality = 1;
			gate_plan =
				Rewrite(MakeFilterNode(std::move(gate_plan), std::move(zero_table_gate_filters)));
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
FilterPushdown::PushIntoAggregate(std::unique_ptr<LogicalOperator> filter_plan)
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
		aggregate->children[0] =
			Rewrite(MakeFilterNode(std::move(aggregate->children[0]), std::move(push_filters)));
	}

	if (keep_filters.empty())
		return aggregate_plan;
	return MakeFilterNode(std::move(aggregate_plan), std::move(keep_filters));
}

std::unique_ptr<LogicalOperator>
FilterPushdown::PushIntoSetOperation(std::unique_ptr<LogicalOperator> filter_plan)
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

	if (branch_false[0] != branch_false[1])
	{
		const size_t survivor = branch_false[0] ? 1 : 0;
		auto survivor_child = std::move(setop->children[survivor]);
		if (!branch_filters[survivor].empty())
		{
			survivor_child = Rewrite(
				MakeFilterNode(std::move(survivor_child), std::move(branch_filters[survivor])));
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
			setop->children[b] = Rewrite(
				MakeFilterNode(std::move(setop->children[b]), std::move(branch_filters[b])));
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
FilterPushdown::Rewrite(std::unique_ptr<LogicalOperator> plan)
{
	std::set<size_t> saved_ancestor_tables = ancestor_referenced_tables_;
	if (plan->type != LogicalOperatorType::LOGICAL_FILTER)
	{
		auto add_expr_refs = [&](const Expression *e) {
			if (e)
				CollectReferencedTables(e, ancestor_referenced_tables_);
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
						ancestor_referenced_tables_.insert(cc.table_index.index);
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
						CollectOutputTables(ch.get(), ancestor_referenced_tables_);
					}
				}
				break;
			case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
				for (const auto &ob :
					 static_cast<const LogicalMaterializedCTE *>(plan.get())->output_bindings)
				{
					ancestor_referenced_tables_.insert(ob.table_index.index);
				}
				break;
			case LogicalOperatorType::LOGICAL_RECURSIVE_CTE: {
				const auto *rcte = static_cast<const LogicalRecursiveCTE *>(plan.get());
				for (const auto &ob : rcte->output_bindings)
					ancestor_referenced_tables_.insert(ob.table_index.index);
				for (const auto &rob : rcte->recursive_output_bindings)
					ancestor_referenced_tables_.insert(rob.table_index.index);
				break;
			}
			default:
				break;
		}
	}
	struct AncestorTablesGuard {
		std::set<size_t> &dst;
		std::set<size_t> saved;
		~AncestorTablesGuard()
		{
			dst = std::move(saved);
		}
	} ancestor_guard{ancestor_referenced_tables_, std::move(saved_ancestor_tables)};

	{
		std::set<size_t> saved_before_children = ancestor_referenced_tables_;
		if (plan->type == LogicalOperatorType::LOGICAL_FILTER)
		{
			for (const auto &e : static_cast<const LogicalFilter *>(plan.get())->expressions)
			{
				if (e)
					CollectReferencedTables(e.get(), ancestor_referenced_tables_);
			}
		}
		for (auto &child : plan->children)
			child = Rewrite(std::move(child));
		ancestor_referenced_tables_ = std::move(saved_before_children);
	}

	if (plan->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
		plan->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
		plan->type == LogicalOperatorType::LOGICAL_DELIM_JOIN)
	{
		plan = PushJoinConditionFilters(*this, std::move(plan));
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
		return PushIntoProjection(std::move(plan));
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
		return Rewrite(std::move(child));
	}
	if (child->type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT)
		return PushIntoCrossProduct(std::move(plan));

	if (child->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
		child->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
		child->type == LogicalOperatorType::LOGICAL_DELIM_JOIN)
	{
		auto join_plan = std::move(child);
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
					join_plan = PushJoinConditionFilters(*this, std::move(join_plan));
					if (join_plan->type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT)
					{
						plan->children[0] = std::move(join_plan);
						return PushIntoCrossProduct(std::move(plan));
					}
					join = static_cast<LogicalComparisonJoin *>(join_plan.get());
				}
			}
			else if (join->join_type == JOIN_RIGHT)
			{
				if (FiltersRejectNullTables(filter->expressions, left_tables))
				{
					join->join_type = JOIN_INNER;
					join_plan = PushJoinConditionFilters(*this, std::move(join_plan));
					if (join_plan->type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT)
					{
						plan->children[0] = std::move(join_plan);
						return PushIntoCrossProduct(std::move(plan));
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
					join_plan = PushJoinConditionFilters(*this, std::move(join_plan));
					if (join_plan->type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT)
					{
						plan->children[0] = std::move(join_plan);
						return PushIntoCrossProduct(std::move(plan));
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
						SplitConjunctions(join->conditions);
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
							std::set<size_t> saved_anc = ancestor_referenced_tables_;
							for (const auto &kf : keep_filters)
								if (kf) CollectReferencedTables(kf.get(), ancestor_referenced_tables_);
							for (const auto &lf : left_filters)
								if (lf) CollectReferencedTables(lf.get(), ancestor_referenced_tables_);
							for (const auto &rf : right_filters)
								if (rf) CollectReferencedTables(rf.get(), ancestor_referenced_tables_);
							for (const auto &jc : join->conditions)
								if (jc) CollectReferencedTables(jc.get(), ancestor_referenced_tables_);
							join->children[1] = Rewrite(MakeFilterNode(
								std::move(join->children[1]), std::move(derived_right_filters)));
							ancestor_referenced_tables_ = std::move(saved_anc);
						}
					}
				}
				std::set<size_t> saved_anc = ancestor_referenced_tables_;
				for (const auto &kf : keep_filters)
					if (kf) CollectReferencedTables(kf.get(), ancestor_referenced_tables_);
				for (const auto &rf : right_filters)
					if (rf) CollectReferencedTables(rf.get(), ancestor_referenced_tables_);
				for (const auto &jc : join->conditions)
					if (jc) CollectReferencedTables(jc.get(), ancestor_referenced_tables_);
				join->children[0] =
					Rewrite(MakeFilterNode(std::move(join->children[0]), std::move(left_filters)));
				ancestor_referenced_tables_ = std::move(saved_anc);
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
				std::set<size_t> saved_anc = ancestor_referenced_tables_;
				for (const auto &kf : keep_filters)
					if (kf) CollectReferencedTables(kf.get(), ancestor_referenced_tables_);
				for (const auto &jc : join->conditions)
					if (jc) CollectReferencedTables(jc.get(), ancestor_referenced_tables_);
				join->children[1] =
					Rewrite(MakeFilterNode(std::move(join->children[1]), std::move(right_filters)));
				ancestor_referenced_tables_ = std::move(saved_anc);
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
			 * is_onetime_gate; predicates whose column refs were only folded away
			 * later remained per-row subquery filters, so never hoist throwing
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
							MakeFilterNode(std::move(gate_plan), std::move(single_only_filters)));

						std::unique_ptr<LogicalOperator> base_plan =
							base_only_filters.empty()
								? std::move(join_plan)
								: Rewrite(MakeFilterNode(
									  std::move(join_plan), std::move(base_only_filters)));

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
					if (ancestor_referenced_tables_.count(st) != 0)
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
						std::set<size_t> saved_anc = ancestor_referenced_tables_;
						for (const auto &pe : proj->expressions)
						{
							if (pe)
								CollectReferencedTables(pe.get(), ancestor_referenced_tables_);
						}
						proj->children[0] = Rewrite(
							MakeFilterNode(std::move(join_plan), std::move(rewritten_filters)));
						ancestor_referenced_tables_ = std::move(saved_anc);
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
					std::set<size_t> saved_anc = ancestor_referenced_tables_;
					for (const auto &rf : remaining_filters)
					{
						if (rf)
							CollectReferencedTables(rf.get(), ancestor_referenced_tables_);
					}
					if (inner_plan->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
						inner_plan->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
						inner_plan->type == LogicalOperatorType::LOGICAL_DELIM_JOIN)
					{
						for (const auto &jc :
							 static_cast<const LogicalComparisonJoin *>(inner_plan.get())->conditions)
						{
							if (jc)
								CollectReferencedTables(jc.get(), ancestor_referenced_tables_);
						}
						if (inner_plan->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
							inner_plan->type == LogicalOperatorType::LOGICAL_DELIM_JOIN)
						{
							for (const auto &cc :
								 static_cast<const LogicalDependentJoin *>(inner_plan.get())
									 ->correlated_columns)
							{
								ancestor_referenced_tables_.insert(cc.table_index.index);
							}
						}
					}
					inner_plan->children[target_side] =
						Rewrite(MakeFilterNode(std::move(join_plan), std::move(pushed_filters)));
					if (remaining_filters.empty())
					{
						ancestor_referenced_tables_ = std::move(saved_anc);
						return inner_plan;
					}
					auto rewritten = Rewrite(
						MakeFilterNode(std::move(inner_plan), std::move(remaining_filters)));
					ancestor_referenced_tables_ = std::move(saved_anc);
					return rewritten;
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

	if (child->type == LogicalOperatorType::LOGICAL_PROJECTION &&
		child->children.size() == 1 && child->children[0])
	{
		return PushIntoProjection(std::move(plan));
	}

	if (child->type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY &&
		child->children.size() == 1 && child->children[0])
	{
		return PushIntoAggregate(std::move(plan));
	}

	if (child->type == LogicalOperatorType::LOGICAL_SET_OPERATION &&
		child->children.size() == 2 && child->children[0] && child->children[1])
	{
		return PushIntoSetOperation(std::move(plan));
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
			wrapper_plan->children[0] =
				Rewrite(MakeFilterNode(std::move(wrapper_plan->children[0]), std::move(push_filters)));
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
		if (win->window_exprs.size() == 1)
		{
			std::string wfn = win->window_exprs[0].function_name;
			std::transform(wfn.begin(), wfn.end(), wfn.begin(),
						   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
			if (wfn == "row_number" ||
				(!win->orders.empty() && (wfn == "rank" || wfn == "dense_rank")))
			{
				auto unwrap_cast = [](const Expression *e) -> const Expression * {
					while (e)
					{
						if (e->type == ExpressionType::BOUND_CAST)
						{
							const auto *cast = static_cast<const BoundCastExpression *>(e);
							const auto kid = cast->bound_fn.native_kernel_id;
							if (kid == core::NativeKernelId::kCastIntToInt ||
								kid == core::NativeKernelId::kCastIntToDec ||
								kid == core::NativeKernelId::kCastIntToFloat)
							{
								e = cast->child.get();
								continue;
							}
							break;
						}
						if (e->type == ExpressionType::BOUND_FUNCTION)
						{
							const auto *fn = static_cast<const BoundFunctionExpression *>(e);
							if (fn->children.size() == 1 &&
								core::IsNumericCoercionCastName(fn->function_name))
							{
								e = fn->children[0].get();
								continue;
							}
						}
						break;
					}
					return e;
				};
				auto parse_pos_int = [](const BoundConstantExpression *c, int64_t &out) -> bool {
					if (!c || c->IsNull())
						return false;
					if (c->val.HasInt64())
					{
						out = c->val.GetInt64();
						return true;
					}
					const std::string &txt = c->Text();
					if (txt.empty())
						return false;
					char *end = nullptr;
					errno = 0;
					const long long val = std::strtoll(txt.c_str(), &end, 10);
					if (errno != 0 || end == txt.c_str() || *end != '\0')
						return false;
					out = static_cast<int64_t>(val);
					return true;
				};
				for (const auto &expr : filter->expressions)
				{
					if (!expr || expr->type != ExpressionType::BOUND_FUNCTION)
						continue;
					const auto *fn = static_cast<const BoundFunctionExpression *>(expr.get());
					if (fn->children.size() != 2)
						continue;
					const Expression *lhs = unwrap_cast(fn->children[0].get());
					const Expression *rhs = unwrap_cast(fn->children[1].get());
					const BoundColumnRefExpression *col = nullptr;
					const BoundConstantExpression *con = nullptr;
					bool col_on_left = true;
					if (lhs && rhs &&
						lhs->type == ExpressionType::BOUND_COLUMN_REF &&
						rhs->type == ExpressionType::BOUND_CONSTANT)
					{
						col = static_cast<const BoundColumnRefExpression *>(lhs);
						con = static_cast<const BoundConstantExpression *>(rhs);
						col_on_left = true;
					}
					else if (lhs && rhs &&
							 rhs->type == ExpressionType::BOUND_COLUMN_REF &&
							 lhs->type == ExpressionType::BOUND_CONSTANT)
					{
						col = static_cast<const BoundColumnRefExpression *>(rhs);
						con = static_cast<const BoundConstantExpression *>(lhs);
						col_on_left = false;
					}
					else
					{
						continue;
					}
					if (col->binding.table_index.index != win->table_index.index ||
						col->binding.column_index.index != 0)
					{
						continue;
					}
					int64_t k = 0;
					if (!parse_pos_int(con, k))
						continue;
					int64_t eff_k = 0;
					const std::string &op = fn->function_name;
					if ((col_on_left && (op == "<=" || op == "=")) ||
						(!col_on_left && (op == ">=" || op == "=")))
					{
						eff_k = k;
					}
					else if ((col_on_left && op == "<") || (!col_on_left && op == ">"))
					{
						eff_k = k - 1;
					}
					else
					{
						continue;
					}
					if (eff_k > 0)
					{
						const uint64_t lim = static_cast<uint64_t>(eff_k);
						win->rank_limit =
							(win->rank_limit == 0) ? lim : std::min(win->rank_limit, lim);
					}
				}
			}
		}

		TryCapCrossProductUnderUnorderedRankWindow(*win, [&]() { return AllocTableIndex(); });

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
				window_plan->children[0] = Rewrite(
					MakeFilterNode(std::move(window_plan->children[0]), std::move(push_filters)));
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
FilterPushdown::Optimize(std::unique_ptr<LogicalOperator> plan)
{
	if (!plan)
		return nullptr;

	const bool is_root_call = (optimize_depth_ == 0);
	std::set<size_t> saved_anc = ancestor_referenced_tables_;
	++optimize_depth_;
	struct OptimizeScopeGuard {
		size_t &depth;
		std::set<size_t> &anc;
		std::set<size_t> prev_anc;
		~OptimizeScopeGuard()
		{
			--depth;
			anc = std::move(prev_anc);
		}
	} opt_guard{optimize_depth_, ancestor_referenced_tables_, std::move(saved_anc)};

	size_t &counter =
		shared_next_table_index_ ? *shared_next_table_index_ : local_next_table_index_;
	const size_t min_next_index = FindMaxTableIndex(plan.get()) + 1;
	if (is_root_call)
	{
		ancestor_referenced_tables_.clear();
		counter = std::max(counter, min_next_index);
		const LogicalOperator *root_prod = UnwrapPositionalOutputProducer(plan.get());
		if (root_prod &&
			root_prod->type != LogicalOperatorType::LOGICAL_PROJECTION &&
			root_prod->type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY)
		{
			CollectOutputTables(plan.get(), ancestor_referenced_tables_);
		}
	}
	else
	{
		counter = std::max(counter, min_next_index);
	}

	FoldConstantNullExpressionsInPlan(plan.get());
	PruneConstantOrderKeysInPlan(plan);
	CheckMarkToSemi(plan.get(), {});
	plan = Rewrite(std::move(plan));
	PropagateEmptySubtreesIfSafe(plan.get());
	OrderFilterConjunctsInPlan(plan.get());
	return plan;
}

}  // namespace yaap
