#include "optimizer/rules/predicate/filter_pushdown.hpp"

#include "optimizer/analysis/binding_analysis.hpp"
#include "optimizer/analysis/expression_properties.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/analysis/output_schema.hpp"
#include "optimizer/logical_operator.hpp"
#include "optimizer/rewrite/expression_rewriter.hpp"
#include "optimizer/rewrite/filter_rewrite_utils.hpp"
#include "optimizer/rules/predicate/filter_pushdown_join.hpp"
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
 * filter below the join avoids multiplying expensive scalar calls by the
 * cardinality of the other side.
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
		cross->children[0] = Rewrite(
			MakeFilterNode(std::move(cross->children[0]), std::move(left_filters)));
	}
	if (!right_filters.empty())
	{
		cross->children[1] = Rewrite(
			MakeFilterNode(std::move(cross->children[1]), std::move(right_filters)));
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
	if (projection->children.size() != 1 || !projection->children[0])
	{
		return MakeFilterNode(std::move(projection_plan), std::move(filter->expressions));
	}

	const LogicalOperator *cursor = projection->children[0].get();
	while (IsUncorrelatedSingleJoinLink(cursor))
		cursor = cursor->children[0].get();
	if (cursor != nullptr &&
		cursor->type == LogicalOperatorType::LOGICAL_WINDOW &&
		LogicalWindowTargetlistMayThrow(*projection, static_cast<const LogicalWindow &>(*cursor)))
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
	std::vector<std::unique_ptr<Expression>> push_filters;

	const LogicalOperator *proj_child = projection->children[0].get();
	bool proj_over_inner_or_cross = false;
	std::set<size_t> proj_child_left_tables;
	std::set<size_t> proj_child_right_tables;
	if (proj_child && proj_child->children.size() == 2 &&
		proj_child->children[0] && proj_child->children[1] &&
		(proj_child->type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT ||
		 (proj_child->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
		  !static_cast<const LogicalComparisonJoin *>(proj_child)->IsCorrelated() &&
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
			auto rewritten =
				CloneExpressionWithExpressionReplacements(expression.get(), replacements);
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
		keep_filters.push_back(std::move(expression));
	}

	if (!push_filters.empty())
	{
		projection->children[0] = Rewrite(
			MakeFilterNode(std::move(projection->children[0]), std::move(push_filters)));
		projection_plan->estimated_cardinality = projection->children[0]->estimated_cardinality;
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
	const std::set<size_t> group_table{aggregate->group_index.index};
	for (auto &expression : filter->expressions)
	{
		std::set<size_t> referenced_tables;
		CollectReferencedTables(expression.get(), referenced_tables);
		if (!IsNonVolatileScalarProjectionExpr(expression.get()) ||
			referenced_tables.find(aggregate->aggregate_index.index) != referenced_tables.end() ||
			(!referenced_tables.empty() && !IsSubset(referenced_tables, group_table)))
		{
			keep_filters.push_back(std::move(expression));
			continue;
		}
		auto rewritten =
			CloneExpressionWithExpressionReplacements(expression.get(), replacements);
		if (!IsNonVolatileScalarProjectionExpr(rewritten.get()))
		{
			keep_filters.push_back(std::move(expression));
			continue;
		}
		push_filters.push_back(std::move(rewritten));
	}

	if (!push_filters.empty())
	{
		aggregate->children[0] = Rewrite(
			MakeFilterNode(std::move(aggregate->children[0]), std::move(push_filters)));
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
		if (!referenced_tables.empty() &&
			IsSubset(referenced_tables, setop_table) &&
			IsNonVolatileScalarProjectionExpr(expression.get()))
			push_filters.push_back(std::move(expression));
		else
			keep_filters.push_back(std::move(expression));
	}

	if (push_filters.empty())
		return MakeFilterNode(std::move(setop_plan), std::move(keep_filters));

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
		std::vector<std::unique_ptr<Expression>> branch_filters;
		branch_filters.reserve(push_filters.size());
		for (const auto &expression : push_filters)
		{
			branch_filters.push_back(
				CloneExpressionWithExpressionReplacements(expression.get(), replacements));
		}
		if (!branch_filters.empty())
		{
			setop->children[b] = Rewrite(
				MakeFilterNode(std::move(setop->children[b]), std::move(branch_filters)));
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
	if (!plan)
		return nullptr;

	class JoinCtx final : public FilterPushdownJoinContext {
	public:
		explicit JoinCtx(FilterPushdown &self) noexcept : self_(self) {}
		std::unique_ptr<LogicalOperator> RewriteSubplan(
			std::unique_ptr<LogicalOperator> sub) override
		{
			return self_.Rewrite(std::move(sub));
		}
	private:
		FilterPushdown &self_;
	};
	JoinCtx join_ctx(*this);

	for (auto &child : plan->children)
		child = Rewrite(std::move(child));

	if (plan->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN)
	{
		plan = PushJoinConditionFilters(join_ctx, std::move(plan));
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

	if (ExprListHasConstFalseOrNull(filter->expressions))
		return plan;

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

	if (child->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN)
	{
		return PushFilterIntoComparisonJoin(join_ctx, std::move(plan));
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
		const bool is_distinct =
			(wrapper_plan->type == LogicalOperatorType::LOGICAL_DISTINCT);
		const bool is_expand_rows =
			(wrapper_plan->type == LogicalOperatorType::LOGICAL_EXPAND_ROWS);
		bool is_setop_distinct = false;
		if (is_distinct)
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
			const LogicalOperator *under_distinct = wrapper_plan->children[0].get();
			while (under_distinct != nullptr &&
				   under_distinct->type == LogicalOperatorType::LOGICAL_FILTER &&
				   under_distinct->children.size() == 1)
			{
				under_distinct = under_distinct->children[0].get();
			}
			if (under_distinct != nullptr &&
				under_distinct->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN)
			{
				const auto &uj = static_cast<const LogicalComparisonJoin &>(*under_distinct);
				if (!uj.IsCorrelated() &&
					uj.null_keys_match &&
					(uj.join_type == JOIN_ANTI || uj.join_type == JOIN_SEMI))
				{
					is_setop_distinct = true;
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
			const bool distinct_ok =
				(!check_distinct_keys || cols_in_distinct(expression.get())) &&
				(!is_distinct || IsNonVolatileScalarProjectionExpr(expression.get())) &&
				(!is_setop_distinct || IsSafeSetopPushFilter(expression.get()));
			const bool expand_ok =
				!is_expand_rows ||
				(IsGuaranteedNonThrowingOptimizerExpr(expression.get()) &&
				 IsSingleEvalSafeForDuplicateInlining(expression.get()));
			if (distinct_ok && expand_ok && !referenced_tables.empty() &&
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
			wrapper_plan->children[0] = Rewrite(
				MakeFilterNode(std::move(wrapper_plan->children[0]), std::move(push_filters)));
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
	return Rewrite(std::move(plan));
}

}  // namespace yaap
