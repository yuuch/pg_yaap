#include "optimizer/rewrite/mark_join_normalization.hpp"

#include "optimizer/analysis/binding_analysis.hpp"
#include "optimizer/analysis/expression_properties.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/analysis/output_schema.hpp"
#include "optimizer/logical_operator.hpp"
#include "optimizer/rewrite/expression_rewriter.hpp"
#include "optimizer/rewrite/filter_rewrite_utils.hpp"

#include <map>
#include <optional>
#include <utility>

namespace yaap {

namespace {

LogicalOperator *
SkipTransparentOperators(LogicalOperator *input)
{
	while (input &&
		   ((input->type == LogicalOperatorType::LOGICAL_FILTER && input->children.size() == 1) ||
			(input->type == LogicalOperatorType::LOGICAL_DISTINCT && input->children.size() == 1) ||
			(input->type == LogicalOperatorType::LOGICAL_ORDER && input->children.size() == 1) ||
			(input->type == LogicalOperatorType::LOGICAL_LIMIT && input->children.size() == 1)))
	{
		input = input->children[0].get();
	}
	return input;
}

bool
IsExistsStyleMarkJoinCandidate(LogicalOperator *plan)
{
	if (!plan ||
		(plan->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
		 plan->type != LogicalOperatorType::LOGICAL_DEPENDENT_JOIN &&
		 plan->type != LogicalOperatorType::LOGICAL_DELIM_JOIN))
	{
		return false;
	}

	auto *join = static_cast<LogicalComparisonJoin *>(plan);
	if (join->join_type != JOIN_MARK || !join->convert_mark_to_semi || plan->children.size() != 2)
		return false;
	if (join->null_aware_mark)
		return false;
	return true;
}

void
ConvertMarkJoinToSemiOrAnti(std::unique_ptr<LogicalOperator> &plan, bool positive)
{
	auto *join = static_cast<LogicalComparisonJoin *>(plan.get());
	join->join_type = positive ? JOIN_SEMI : JOIN_ANTI;
	join->invert_result = false;
	join->has_mark_index = false;
	join->mark_index = TableIndex{static_cast<size_t>(-1)};

	if (plan->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
		plan->type == LogicalOperatorType::LOGICAL_DELIM_JOIN)
	{
		auto *dependent_join = static_cast<LogicalDependentJoin *>(plan.get());
		dependent_join->any_join = false;
	}
}

bool
IsUnreferencedMarkSubtreeSafeToPrune(const LogicalOperator *op,
									 const std::set<size_t> &owned_outer_tables)
{
	if (!op)
		return true;
	auto all_safe = [](const std::vector<std::unique_ptr<Expression>> &exprs) {
		for (const auto &e : exprs)
		{
			if (!IsGuaranteedNonThrowingOptimizerExpr(e.get()))
				return false;
		}
		return true;
	};
	auto non_neg_const_or_null = [](const Expression *e) {
		if (!e || core::IsNullLimitConstantExpr(e))
			return true;
		if (!IsGuaranteedNonThrowingOptimizerExpr(e))
			return false;
		uint64_t parsed = 0;
		return core::TryParseLimitConstantUInt64(e, parsed);
	};
	switch (op->type)
	{
		case LogicalOperatorType::LOGICAL_GET:
			if (!all_safe(static_cast<const LogicalGet *>(op)->filters))
				return false;
			break;
		case LogicalOperatorType::LOGICAL_FILTER:
			if (!all_safe(static_cast<const LogicalFilter *>(op)->expressions))
				return false;
			break;
		case LogicalOperatorType::LOGICAL_PROJECTION:
			if (!all_safe(static_cast<const LogicalProjection *>(op)->expressions))
				return false;
			break;
		case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
			const auto *agg = static_cast<const LogicalAggregate *>(op);
			if (!all_safe(agg->groups) || !all_safe(agg->expressions))
				return false;
			break;
		}
		case LogicalOperatorType::LOGICAL_ORDER:
			for (const auto &o : static_cast<const LogicalOrder *>(op)->orders)
			{
				if (!IsGuaranteedNonThrowingOptimizerExpr(o.expression.get()))
					return false;
			}
			break;
		case LogicalOperatorType::LOGICAL_DISTINCT:
			if (!all_safe(static_cast<const LogicalDistinct *>(op)->expressions))
				return false;
			break;
		case LogicalOperatorType::LOGICAL_LIMIT: {
			const auto *lim = static_cast<const LogicalLimit *>(op);
			if (!non_neg_const_or_null(lim->limit_count.get()) ||
				!non_neg_const_or_null(lim->limit_offset.get()))
			{
				return false;
			}
			break;
		}
		case LogicalOperatorType::LOGICAL_DELIM_GET: {
			const auto *dg = static_cast<const LogicalDelimGet *>(op);
			for (const auto &cb : dg->outer_bindings)
			{
				if (owned_outer_tables.find(cb.table_index.index) == owned_outer_tables.end())
					return false;
			}
			for (const auto &cb : dg->correlated_columns)
			{
				if (owned_outer_tables.find(cb.table_index.index) == owned_outer_tables.end())
					return false;
			}
			break;
		}
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
		case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
		case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
			const auto *j = static_cast<const LogicalComparisonJoin *>(op);
			if (j->join_type == JOIN_SINGLE || !all_safe(j->conditions))
				return false;
			std::set<size_t> child_owned = owned_outer_tables;
			if (op->type == LogicalOperatorType::LOGICAL_DELIM_JOIN &&
				!op->children.empty() && op->children[0])
			{
				CollectOutputTables(op->children[0].get(), child_owned);
			}
			for (size_t i = 0; i < op->children.size(); ++i)
			{
				if (!IsUnreferencedMarkSubtreeSafeToPrune(
						op->children[i].get(), i == 1 ? child_owned : owned_outer_tables))
				{
					return false;
				}
			}
			return true;
		}
		case LogicalOperatorType::LOGICAL_VALUES:
			for (const auto &row : static_cast<const LogicalValues *>(op)->rows)
			{
				if (!all_safe(row))
					return false;
			}
			break;
		case LogicalOperatorType::LOGICAL_DUMMY:
		case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
		case LogicalOperatorType::LOGICAL_CTE_REF:
			break;
		default:
			return false;
	}
	for (const auto &ch : op->children)
	{
		if (!IsUnreferencedMarkSubtreeSafeToPrune(ch.get(), owned_outer_tables))
			return false;
	}
	return true;
}

void
MarkChanged(bool *changed)
{
	if (changed)
		*changed = true;
}

struct JoinShape {
	LogicalOperatorType type;
	int join_type;
	bool has_mark_index;
	size_t mark_index;
	bool invert_result;
	bool any_join;
};

JoinShape
CaptureJoinShape(LogicalOperator *plan)
{
	auto *join = static_cast<LogicalComparisonJoin *>(plan);
	JoinShape shape{plan->type,
					join->join_type,
					join->has_mark_index,
					join->mark_index.index,
					join->invert_result,
					false};
	if (plan->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
		plan->type == LogicalOperatorType::LOGICAL_DELIM_JOIN)
	{
		shape.any_join = static_cast<LogicalDependentJoin *>(plan)->any_join;
	}
	return shape;
}

bool
JoinShapeChanged(const JoinShape &before, LogicalOperator *after)
{
	if (!after ||
		(after->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
		 after->type != LogicalOperatorType::LOGICAL_DEPENDENT_JOIN &&
		 after->type != LogicalOperatorType::LOGICAL_DELIM_JOIN))
	{
		return true;
	}
	auto current = CaptureJoinShape(after);
	return before.type != current.type ||
		   before.join_type != current.join_type ||
		   before.has_mark_index != current.has_mark_index ||
		   before.mark_index != current.mark_index ||
		   before.invert_result != current.invert_result ||
		   before.any_join != current.any_join;
}

std::unique_ptr<LogicalOperator> NormalizeExistsStyleMarkFilters(
	std::unique_ptr<LogicalOperator> plan, bool *changed);

std::unique_ptr<LogicalOperator>
PushExistsStyleMarkFilterIntoProjection(
	std::unique_ptr<LogicalOperator> filter_plan,
	bool *changed)
{
	auto *filter = static_cast<LogicalFilter *>(filter_plan.get());
	SplitConjunctionList(filter->expressions);

	auto projection_plan = std::move(filter_plan->children[0]);
	auto *projection = static_cast<LogicalProjection *>(projection_plan.get());
	if (projection->children.size() != 1 || !projection->children[0] ||
		(projection->preserve_throwing_expressions && projection->is_onetime_gate))
	{
		return MakeFilterNode(std::move(projection_plan), std::move(filter->expressions));
	}

	auto is_uncorr_single_link = [](const LogicalOperator *op) -> bool {
		if (!op || op->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
			op->children.size() != 2 || !op->children[0] || !op->children[1])
		{
			return false;
		}
		const auto *sj = static_cast<const LogicalComparisonJoin *>(op);
		return sj->join_type == JOIN_SINGLE &&
			   !sj->dependent &&
			   !sj->has_mark_index &&
			   sj->conditions.empty() &&
			   !SubtreeContainsDelimGet(sj->children[1].get());
	};
	const LogicalOperator *cursor = projection->children[0].get();
	bool has_single_chain = false;
	while (is_uncorr_single_link(cursor))
	{
		has_single_chain = true;
		cursor = cursor->children[0].get();
	}
	const LogicalWindow *guarded_window = nullptr;
	if (cursor != nullptr &&
		cursor->type == LogicalOperatorType::LOGICAL_WINDOW &&
		LogicalWindowTargetlistMayThrow(*projection, static_cast<const LogicalWindow &>(*cursor)))
	{
		guarded_window = static_cast<const LogicalWindow *>(cursor);
	}

	std::map<BindingKey, Expression *> replacements;
	for (size_t i = 0; i < projection->expressions.size(); ++i)
		replacements.emplace(BindingKey{projection->table_index.index, i}, projection->expressions[i].get());

	std::vector<std::unique_ptr<Expression>> keep_filters;
	std::vector<std::unique_ptr<Expression>> push_filters;
	for (auto &expression : filter->expressions)
	{
		if (CanRewriteProjectionFilter(expression.get(), replacements))
		{
			auto rewritten =
				CloneExpressionWithExpressionReplacements(expression.get(), replacements);
			if (guarded_window != nullptr &&
				(has_single_chain || !CanPushFilterThroughWindow(rewritten.get(), *guarded_window)))
			{
				keep_filters.push_back(std::move(expression));
				continue;
			}
			push_filters.push_back(std::move(rewritten));
		}
		else
		{
			keep_filters.push_back(std::move(expression));
		}
	}

	if (!push_filters.empty())
	{
		projection->children[0] = NormalizeExistsStyleMarkFilters(
			MakeFilterNode(std::move(projection->children[0]), std::move(push_filters)), changed);
		projection_plan->estimated_cardinality = projection->children[0]->estimated_cardinality;
		MarkChanged(changed);
	}

	if (keep_filters.empty())
	{
		MarkChanged(changed);
		return projection_plan;
	}
	return MakeFilterNode(std::move(projection_plan), std::move(keep_filters));
}

bool
FilterReferencesOnlyDistinctKeys(const Expression *expr, const LogicalDistinct &distinct)
{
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
	std::set<BindingKey> expr_bindings;
	CollectExpressionBindings(expr, expr_bindings);
	for (const auto &bk : expr_bindings)
	{
		if (distinct_bindings.count(bk) == 0)
			return false;
	}
	return true;
}

std::unique_ptr<LogicalOperator>
PushExistsStyleMarkFilterThroughWrapper(
	std::unique_ptr<LogicalOperator> filter_plan,
	bool *changed)
{
	auto *filter = static_cast<LogicalFilter *>(filter_plan.get());
	SplitConjunctionList(filter->expressions);

	auto wrapper_plan = std::move(filter_plan->children[0]);
	if (wrapper_plan->children.size() != 1 || !wrapper_plan->children[0])
		return MakeFilterNode(std::move(wrapper_plan), std::move(filter->expressions));

	std::set<size_t> child_tables;
	CollectOutputTables(wrapper_plan->children[0].get(), child_tables);

	std::vector<std::unique_ptr<Expression>> keep_filters;
	std::vector<std::unique_ptr<Expression>> push_filters;
	for (auto &expression : filter->expressions)
	{
		std::set<size_t> referenced_tables;
		CollectReferencedTables(expression.get(), referenced_tables);
		const bool distinct_ok =
			wrapper_plan->type != LogicalOperatorType::LOGICAL_DISTINCT ||
			FilterReferencesOnlyDistinctKeys(
				expression.get(), static_cast<const LogicalDistinct &>(*wrapper_plan));
		if (distinct_ok && !referenced_tables.empty() && IsSubset(referenced_tables, child_tables))
			push_filters.push_back(std::move(expression));
		else
			keep_filters.push_back(std::move(expression));
	}

	if (!push_filters.empty())
	{
		wrapper_plan->children[0] = NormalizeExistsStyleMarkFilters(
			MakeFilterNode(std::move(wrapper_plan->children[0]), std::move(push_filters)), changed);
		wrapper_plan->estimated_cardinality = wrapper_plan->children[0]->estimated_cardinality;
		MarkChanged(changed);
	}

	if (keep_filters.empty())
	{
		MarkChanged(changed);
		return wrapper_plan;
	}
	return MakeFilterNode(std::move(wrapper_plan), std::move(keep_filters));
}

std::unique_ptr<LogicalOperator>
PushExistsStyleMarkFilterThroughWindow(
	std::unique_ptr<LogicalOperator> filter_plan,
	bool *changed)
{
	auto *filter = static_cast<LogicalFilter *>(filter_plan.get());
	SplitConjunctionList(filter->expressions);

	auto window_plan = std::move(filter_plan->children[0]);
	auto *window = static_cast<LogicalWindow *>(window_plan.get());
	if (window_plan->children.size() != 1 || !window_plan->children[0])
		return MakeFilterNode(std::move(window_plan), std::move(filter->expressions));

	std::vector<std::unique_ptr<Expression>> keep_filters;
	std::vector<std::unique_ptr<Expression>> push_filters;
	for (auto &expression : filter->expressions)
	{
		if (CanPushFilterThroughWindow(expression.get(), *window))
			push_filters.push_back(std::move(expression));
		else
			keep_filters.push_back(std::move(expression));
	}

	if (!push_filters.empty())
	{
		window_plan->children[0] = NormalizeExistsStyleMarkFilters(
			MakeFilterNode(std::move(window_plan->children[0]), std::move(push_filters)), changed);
		window_plan->estimated_cardinality = window_plan->children[0]->estimated_cardinality;
		MarkChanged(changed);
	}

	if (keep_filters.empty())
	{
		MarkChanged(changed);
		return window_plan;
	}
	return MakeFilterNode(std::move(window_plan), std::move(keep_filters));
}

std::unique_ptr<LogicalOperator>
NormalizeExistsStyleMarkFilters(std::unique_ptr<LogicalOperator> plan, bool *changed)
{
	if (!plan)
		return nullptr;

	for (auto &child : plan->children)
		child = NormalizeExistsStyleMarkFilters(std::move(child), changed);

	if (plan->type != LogicalOperatorType::LOGICAL_FILTER ||
		plan->children.size() != 1 ||
		!plan->children[0])
	{
		return plan;
	}

	auto *filter = static_cast<LogicalFilter *>(plan.get());
	SplitConjunctionList(filter->expressions);

	auto &child = plan->children[0];
	if (child->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
		child->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
		child->type == LogicalOperatorType::LOGICAL_DELIM_JOIN)
	{
		auto join_plan = std::move(child);
		auto before_shape = CaptureJoinShape(join_plan.get());
		auto original_filter_count = filter->expressions.size();
		auto keep_filters = std::move(filter->expressions);
		SimplifyExistsStyleMarkJoinFilter(join_plan, keep_filters);
		auto *join = static_cast<LogicalComparisonJoin *>(join_plan.get());
		if (!keep_filters.empty() &&
			join->children.size() == 2 &&
			join->children[0] &&
			join->join_type != JOIN_RIGHT &&
			join->join_type != JOIN_FULL &&
			!(join->null_keys_match &&
			  (join->join_type == JOIN_ANTI || join->join_type == JOIN_SEMI)))
		{
			std::set<size_t> left_tables;
			CollectOutputTables(join->children[0].get(), left_tables);
			std::vector<std::unique_ptr<Expression>> remaining_filters;
			std::vector<std::unique_ptr<Expression>> push_left_filters;
			for (auto &expression : keep_filters)
			{
				std::set<size_t> referenced_tables;
				CollectReferencedTables(expression.get(), referenced_tables);
				if (!referenced_tables.empty() && IsSubset(referenced_tables, left_tables))
					push_left_filters.push_back(std::move(expression));
				else
					remaining_filters.push_back(std::move(expression));
			}
			if (!push_left_filters.empty())
			{
				const bool hold_throwing_for_single =
					(join->join_type == JOIN_SINGLE && !remaining_filters.empty());
				const bool hold_runtime_folded_throwing =
					(join->join_type == JOIN_INNER ||
					 join->join_type == JOIN_SEMI ||
					 join->join_type == JOIN_ANTI);
				if (hold_throwing_for_single || hold_runtime_folded_throwing)
				{
					std::vector<std::unique_ptr<Expression>> safe_left;
					safe_left.reserve(push_left_filters.size());
					for (auto &lf : push_left_filters)
					{
						const bool may_throw = !IsGuaranteedNonThrowingOptimizerExpr(lf.get());
						if (may_throw &&
							(hold_throwing_for_single ||
							 (hold_runtime_folded_throwing &&
							  ExprHasNonNotNullRuntimeDerivedConst(lf.get()))))
						{
							remaining_filters.push_back(std::move(lf));
						}
						else
						{
							safe_left.push_back(std::move(lf));
						}
					}
					push_left_filters = std::move(safe_left);
				}
			}
			if (!push_left_filters.empty())
			{
				join->children[0] = NormalizeExistsStyleMarkFilters(
					MakeFilterNode(std::move(join->children[0]), std::move(push_left_filters)), changed);
				MarkChanged(changed);
			}
			keep_filters = std::move(remaining_filters);
		}
		if (JoinShapeChanged(before_shape, join_plan.get()) ||
			keep_filters.size() != original_filter_count)
		{
			MarkChanged(changed);
		}
		if (keep_filters.empty())
			return join_plan;
		return MakeFilterNode(std::move(join_plan), std::move(keep_filters));
	}

	if (child->type == LogicalOperatorType::LOGICAL_PROJECTION)
		return PushExistsStyleMarkFilterIntoProjection(std::move(plan), changed);

	if (child->type == LogicalOperatorType::LOGICAL_ORDER ||
		child->type == LogicalOperatorType::LOGICAL_DISTINCT ||
		child->type == LogicalOperatorType::LOGICAL_EXPAND_ROWS)
	{
		return PushExistsStyleMarkFilterThroughWrapper(std::move(plan), changed);
	}

	if (child->type == LogicalOperatorType::LOGICAL_WINDOW)
		return PushExistsStyleMarkFilterThroughWindow(std::move(plan), changed);

	return plan;
}

std::unique_ptr<LogicalOperator>
SimplifyExistsStyleMarkJoinsRecursively(std::unique_ptr<LogicalOperator> plan, bool *changed)
{
	if (!plan)
		return nullptr;

	for (auto &child : plan->children)
		child = SimplifyExistsStyleMarkJoinsRecursively(std::move(child), changed);

	if (plan->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
		plan->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
		plan->type == LogicalOperatorType::LOGICAL_DELIM_JOIN)
	{
		auto before_shape = CaptureJoinShape(plan.get());
		SimplifyExistsStyleMarkJoin(plan);
		if (JoinShapeChanged(before_shape, plan.get()))
			MarkChanged(changed);
	}
	return plan;
}

}  // namespace

void
DisableMarkJoinConversionForConsumedMarkers(LogicalOperator *plan,
											std::set<size_t> table_bindings,
											bool allow_standalone_filter_marks)
{
	if (!plan)
		return;

	switch (plan->type)
	{
		case LogicalOperatorType::LOGICAL_GET: {
			for (const auto &filter : static_cast<LogicalGet *>(plan)->filters)
				CollectReferencedTables(filter.get(), table_bindings);
			break;
		}
		case LogicalOperatorType::LOGICAL_VALUES: {
			for (const auto &row : static_cast<LogicalValues *>(plan)->rows)
			{
				for (const auto &expr : row)
					CollectReferencedTables(expr.get(), table_bindings);
			}
			break;
		}
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
		case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
		case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
			auto *join = static_cast<LogicalComparisonJoin *>(plan);
			if (join->join_type == JOIN_MARK && join->has_mark_index &&
				table_bindings.find(join->mark_index.index) != table_bindings.end())
			{
				join->convert_mark_to_semi = false;
			}
			for (auto &condition : join->conditions)
				CollectReferencedTables(condition.get(), table_bindings);
			if (plan->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
				plan->type == LogicalOperatorType::LOGICAL_DELIM_JOIN)
			{
				for (const auto &b : static_cast<LogicalDependentJoin *>(plan)->correlated_columns)
					table_bindings.insert(b.table_index.index);
			}
			break;
		}
		case LogicalOperatorType::LOGICAL_DELIM_GET: {
			const auto *delim = static_cast<LogicalDelimGet *>(plan);
			for (const auto &b : delim->correlated_columns)
				table_bindings.insert(b.table_index.index);
			for (const auto &b : delim->outer_bindings)
				table_bindings.insert(b.table_index.index);
			break;
		}
		case LogicalOperatorType::LOGICAL_FILTER: {
			auto *filter = static_cast<LogicalFilter *>(plan);
			for (auto &expression : filter->expressions)
			{
				if (!expression)
					continue;
				bool is_standalone_mark_test = false;
				if (allow_standalone_filter_marks)
				{
					if (expression->type == ExpressionType::BOUND_COLUMN_REF)
					{
						is_standalone_mark_test = true;
					}
					else if (expression->type == ExpressionType::BOUND_CONJUNCTION)
					{
						auto *conj = static_cast<BoundConjunctionExpression *>(expression.get());
						if (conj->conjunction_kind == ConjunctionKind::NOT &&
							conj->children.size() == 1 && conj->children[0] &&
							conj->children[0]->type == ExpressionType::BOUND_COLUMN_REF)
						{
							is_standalone_mark_test = true;
						}
					}
					else if (expression->type == ExpressionType::BOUND_FUNCTION)
					{
						auto *fn = static_cast<BoundFunctionExpression *>(expression.get());
						if (fn->children.size() == 1 && fn->children[0] &&
							fn->children[0]->type == ExpressionType::BOUND_COLUMN_REF &&
							(fn->function_name == "is_true" || fn->function_name == "is_false" ||
							 fn->function_name == "is_not_true" ||
							 fn->function_name == "is_not_false"))
						{
							is_standalone_mark_test = true;
						}
					}
				}
				if (!is_standalone_mark_test)
					CollectReferencedTables(expression.get(), table_bindings);
			}
			break;
		}
		case LogicalOperatorType::LOGICAL_PROJECTION: {
			auto *projection = static_cast<LogicalProjection *>(plan);
			for (auto &expression : projection->expressions)
				CollectReferencedTables(expression.get(), table_bindings);
			break;
		}
		case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
			auto *aggregate = static_cast<LogicalAggregate *>(plan);
			for (auto &expression : aggregate->groups)
				CollectReferencedTables(expression.get(), table_bindings);
			for (auto &expression : aggregate->expressions)
				CollectReferencedTables(expression.get(), table_bindings);
			break;
		}
		case LogicalOperatorType::LOGICAL_DISTINCT: {
			for (const auto &expr : static_cast<LogicalDistinct *>(plan)->expressions)
				CollectReferencedTables(expr.get(), table_bindings);
			break;
		}
		case LogicalOperatorType::LOGICAL_ORDER: {
			for (const auto &order : static_cast<LogicalOrder *>(plan)->orders)
				CollectReferencedTables(order.expression.get(), table_bindings);
			break;
		}
		case LogicalOperatorType::LOGICAL_LIMIT: {
			const auto *lim = static_cast<LogicalLimit *>(plan);
			CollectReferencedTables(lim->limit_count.get(), table_bindings);
			CollectReferencedTables(lim->limit_offset.get(), table_bindings);
			break;
		}
		case LogicalOperatorType::LOGICAL_EXPAND_ROWS: {
			CollectReferencedTables(
				static_cast<LogicalExpandRows *>(plan)->repeat_count.get(), table_bindings);
			break;
		}
		case LogicalOperatorType::LOGICAL_WINDOW: {
			auto *window = static_cast<LogicalWindow *>(plan);
			for (auto &expression : window->partitions)
				CollectReferencedTables(expression.get(), table_bindings);
			for (auto &order : window->orders)
				CollectReferencedTables(order.expression.get(), table_bindings);
			for (auto &wexpr : window->window_exprs)
			{
				for (auto &arg : wexpr.args)
					CollectReferencedTables(arg.get(), table_bindings);
				if (wexpr.filter_expr)
					CollectReferencedTables(wexpr.filter_expr.get(), table_bindings);
			}
			break;
		}
		case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE: {
			for (const auto &b : static_cast<LogicalMaterializedCTE *>(plan)->output_bindings)
				table_bindings.insert(b.table_index.index);
			break;
		}
		case LogicalOperatorType::LOGICAL_RECURSIVE_CTE: {
			const auto *rec = static_cast<LogicalRecursiveCTE *>(plan);
			for (const auto &b : rec->output_bindings)
				table_bindings.insert(b.table_index.index);
			for (const auto &b : rec->recursive_output_bindings)
				table_bindings.insert(b.table_index.index);
			break;
		}
		default:
			break;
	}

	if (plan->children.size() <= 1)
	{
		for (auto &child : plan->children)
		{
			DisableMarkJoinConversionForConsumedMarkers(
				child.get(), table_bindings, allow_standalone_filter_marks);
		}
		return;
	}

	std::vector<std::set<size_t>> child_ref_tables(plan->children.size());
	for (size_t i = 0; i < plan->children.size(); ++i)
	{
		std::set<BindingKey> bks;
		CollectSubtreeBindings(plan->children[i].get(), bks);
		for (const auto &bk : bks)
			child_ref_tables[i].insert(bk.first);
	}
	for (size_t i = 0; i < plan->children.size(); ++i)
	{
		std::set<size_t> child_bindings = table_bindings;
		for (size_t j = 0; j < plan->children.size(); ++j)
		{
			if (j != i)
				child_bindings.insert(child_ref_tables[j].begin(), child_ref_tables[j].end());
		}
		DisableMarkJoinConversionForConsumedMarkers(
			plan->children[i].get(), std::move(child_bindings), allow_standalone_filter_marks);
	}
}

bool
IsExistsStyleMarkJoinRHS(LogicalOperator *rhs)
{
	rhs = SkipTransparentOperators(rhs);
	if (!rhs || rhs->type != LogicalOperatorType::LOGICAL_PROJECTION)
		return false;

	auto *projection = static_cast<LogicalProjection *>(rhs);
	if (projection->expressions.empty())
		return false;
	auto *marker = projection->expressions[0].get();
	return marker && marker->type == ExpressionType::BOUND_CONSTANT;
}

bool
ExtractMarkerFilterPolarity(Expression *expression, TableIndex mark_index, bool &positive)
{
	if (!expression)
		return false;

	if (expression->type == ExpressionType::BOUND_COLUMN_REF)
	{
		auto *column = static_cast<BoundColumnRefExpression *>(expression);
		if (column->binding.table_index.index != mark_index.index)
			return false;
		positive = true;
		return true;
	}

	if (expression->type == ExpressionType::BOUND_CONJUNCTION)
	{
		auto *conjunction = static_cast<BoundConjunctionExpression *>(expression);
		if (conjunction->conjunction_kind != ConjunctionKind::NOT ||
			conjunction->children.size() != 1)
		{
			return false;
		}
		if (!ExtractMarkerFilterPolarity(conjunction->children[0].get(), mark_index, positive))
			return false;
		positive = !positive;
		return true;
	}

	if (expression->type != ExpressionType::BOUND_FUNCTION)
		return false;

	auto *function = static_cast<BoundFunctionExpression *>(expression);
	if (function->children.size() != 1 ||
		!ExtractMarkerFilterPolarity(function->children[0].get(), mark_index, positive))
	{
		return false;
	}

	if (function->function_name == "is_true" || function->function_name == "is_not_false")
		return true;
	if (function->function_name == "is_false" || function->function_name == "is_not_true")
	{
		positive = !positive;
		return true;
	}
	return false;
}

void
SimplifyExistsStyleMarkJoinFilter(std::unique_ptr<LogicalOperator> &join_plan,
								  std::vector<std::unique_ptr<Expression>> &filters)
{
	if (!IsExistsStyleMarkJoinCandidate(join_plan.get()))
		return;

	auto *join = static_cast<LogicalComparisonJoin *>(join_plan.get());
	std::optional<bool> marker_polarity;
	for (const auto &filter : filters)
	{
		bool positive = false;
		if (!ExtractMarkerFilterPolarity(filter.get(), join->mark_index, positive))
			continue;
		if (!marker_polarity.has_value())
			marker_polarity = positive;
		else if (marker_polarity.value() != positive)
			return;
	}

	if (!marker_polarity.has_value())
		return;

	std::vector<std::unique_ptr<Expression>> keep_filters;
	for (auto &filter : filters)
	{
		bool positive = false;
		if (ExtractMarkerFilterPolarity(filter.get(), join->mark_index, positive))
			continue;
		keep_filters.push_back(std::move(filter));
	}
	filters = std::move(keep_filters);

	ConvertMarkJoinToSemiOrAnti(join_plan, marker_polarity.value());
}

void
SimplifyExistsStyleMarkJoin(std::unique_ptr<LogicalOperator> &plan)
{
	if (!IsExistsStyleMarkJoinCandidate(plan.get()))
		return;

	auto *join = static_cast<LogicalComparisonJoin *>(plan.get());
	std::set<size_t> left_tables;
	std::set<size_t> right_tables;
	CollectOutputTables(plan->children[0].get(), left_tables);
	CollectOutputTables(plan->children[1].get(), right_tables);

	if (!join->invert_result)
	{
		bool conds_safe = true;
		for (const auto &condition : join->conditions)
		{
			if (!IsGuaranteedNonThrowingOptimizerExpr(condition.get()))
			{
				conds_safe = false;
				break;
			}
		}
		const std::set<size_t> owned_outer =
			(plan->type == LogicalOperatorType::LOGICAL_DELIM_JOIN)
				? left_tables
				: std::set<size_t>{};
		if (conds_safe && plan->children[0] != nullptr &&
			IsUnreferencedMarkSubtreeSafeToPrune(plan->children[1].get(), owned_outer))
		{
			plan = std::move(plan->children[0]);
			return;
		}
		join->convert_mark_to_semi = false;
		return;
	}

	for (auto &condition : join->conditions)
	{
		std::set<size_t> referenced_tables;
		CollectReferencedTables(condition.get(), referenced_tables);
		if (referenced_tables.empty() ||
			IsSubset(referenced_tables, left_tables) ||
			IsSubset(referenced_tables, right_tables))
		{
			return;
		}
	}

	ConvertMarkJoinToSemiOrAnti(plan, !join->invert_result);
}

std::unique_ptr<LogicalOperator>
NormalizeExistsStyleMarkJoins(std::unique_ptr<LogicalOperator> plan, bool *changed)
{
	if (!plan)
		return nullptr;
	DisableMarkJoinConversionForConsumedMarkers(plan.get(), {}, true);
	plan = NormalizeExistsStyleMarkFilters(std::move(plan), changed);
	DisableMarkJoinConversionForConsumedMarkers(plan.get(), {}, false);
	return SimplifyExistsStyleMarkJoinsRecursively(std::move(plan), changed);
}

}  // namespace yaap
