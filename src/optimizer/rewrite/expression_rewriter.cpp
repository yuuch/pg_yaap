#include "optimizer/rewrite/expression_rewriter.hpp"

#include "optimizer/logical_operator.hpp"

#include <utility>

namespace yaap {

namespace {

template <typename ColumnRefFn>
std::unique_ptr<Expression>
CloneExpressionWithLeafRewrite(
	const Expression *expr,
	ColumnRefFn &&col_fn,
	bool reject_window_func,
	bool reject_subquery,
	bool &ok)
{
	if (expr == nullptr)
		return nullptr;

	switch (expr->type)
	{
		case ExpressionType::BOUND_COLUMN_REF:
			return col_fn(static_cast<const BoundColumnRefExpression *>(expr), ok);
		case ExpressionType::BOUND_CONSTANT:
		case ExpressionType::BOUND_SQL_VALUE:
		case ExpressionType::BOUND_PARAM:
			return expr->Copy();
		case ExpressionType::BOUND_FUNCTION: {
			const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
			if (reject_window_func && fn->winref != 0)
			{
				ok = false;
				return nullptr;
			}
			auto clone = fn->CloneHeader();
			clone->children.reserve(fn->children.size());
			for (const auto &ch : fn->children)
			{
				clone->children.push_back(CloneExpressionWithLeafRewrite(
					ch.get(), col_fn, reject_window_func, reject_subquery, ok));
				if (!ok)
					return nullptr;
			}
			if (fn->filter_expr)
			{
				clone->filter_expr = CloneExpressionWithLeafRewrite(
					fn->filter_expr.get(), col_fn, reject_window_func, reject_subquery, ok);
				if (!ok)
					return nullptr;
			}
			return clone;
		}
		case ExpressionType::BOUND_AGGREGATE: {
			const auto *agg = static_cast<const BoundAggregateExpression *>(expr);
			auto clone = agg->CloneHeader();
			clone->children.reserve(agg->children.size());
			for (const auto &ch : agg->children)
			{
				clone->children.push_back(CloneExpressionWithLeafRewrite(
					ch.get(), col_fn, reject_window_func, reject_subquery, ok));
				if (!ok)
					return nullptr;
			}
			if (agg->filter_expr)
			{
				clone->filter_expr = CloneExpressionWithLeafRewrite(
					agg->filter_expr.get(), col_fn, reject_window_func, reject_subquery, ok);
				if (!ok)
					return nullptr;
			}
			clone->order_by.reserve(agg->order_by.size());
			for (const auto &ord : agg->order_by)
			{
				clone->order_by.push_back(AggregateOrderKey{
					CloneExpressionWithLeafRewrite(
						ord.expr.get(), col_fn, reject_window_func, reject_subquery, ok),
					ord.ascending,
					ord.nulls_first,
					ord.collation_tag,
					ord.byte_orderable});
				if (!ok)
					return nullptr;
			}
			clone->direct_args.reserve(agg->direct_args.size());
			for (const auto &da : agg->direct_args)
			{
				clone->direct_args.push_back(CloneExpressionWithLeafRewrite(
					da.get(), col_fn, reject_window_func, reject_subquery, ok));
				if (!ok)
					return nullptr;
			}
			return clone;
		}
		case ExpressionType::BOUND_CONJUNCTION: {
			const auto *conj = static_cast<const BoundConjunctionExpression *>(expr);
			auto clone = std::make_unique<BoundConjunctionExpression>(conj->conjunction_kind);
			clone->return_type = conj->return_type;
			clone->children.reserve(conj->children.size());
			for (const auto &ch : conj->children)
			{
				clone->children.push_back(CloneExpressionWithLeafRewrite(
					ch.get(), col_fn, reject_window_func, reject_subquery, ok));
				if (!ok)
					return nullptr;
			}
			return clone;
		}
		case ExpressionType::BOUND_CASE: {
			const auto *c = static_cast<const BoundCaseExpression *>(expr);
			auto clone = std::make_unique<BoundCaseExpression>(c->return_type);
			clone->case_checks.reserve(c->case_checks.size());
			for (const auto &chk : c->case_checks)
			{
				CaseCheck cc;
				cc.when_expr = CloneExpressionWithLeafRewrite(
					chk.when_expr.get(), col_fn, reject_window_func, reject_subquery, ok);
				if (!ok)
					return nullptr;
				cc.then_expr = CloneExpressionWithLeafRewrite(
					chk.then_expr.get(), col_fn, reject_window_func, reject_subquery, ok);
				if (!ok)
					return nullptr;
				clone->case_checks.push_back(std::move(cc));
			}
			if (c->else_expr)
			{
				clone->else_expr = CloneExpressionWithLeafRewrite(
					c->else_expr.get(), col_fn, reject_window_func, reject_subquery, ok);
				if (!ok)
					return nullptr;
			}
			return clone;
		}
		case ExpressionType::BOUND_CAST: {
			const auto *cast = static_cast<const BoundCastExpression *>(expr);
			auto inner = CloneExpressionWithLeafRewrite(
				cast->child.get(), col_fn, reject_window_func, reject_subquery, ok);
			if (!ok)
				return nullptr;
			return std::make_unique<BoundCastExpression>(
				std::move(inner), cast->return_type, cast->bound_fn, cast->try_cast);
		}
		case ExpressionType::BOUND_SUBQUERY: {
			if (reject_subquery)
			{
				ok = false;
				return nullptr;
			}
			const auto *subquery = static_cast<const BoundSubqueryExpression *>(expr);
			if (subquery->subquery_plan != nullptr)
			{
				throw InternalPlanInvariantException(
					"CloneExpressionWithLeafRewrite cannot clone a live BoundSubqueryExpression::subquery_plan");
			}
			auto clone = std::make_unique<BoundSubqueryExpression>(subquery->subquery_kind);
			clone->return_type = subquery->return_type;
			clone->subplan_semantic_key = subquery->subplan_semantic_key;
			clone->inner_output_bindings = subquery->inner_output_bindings;
			if (subquery->empty_array_const != nullptr)
				clone->empty_array_const = subquery->empty_array_const->Clone();
			clone->subquery_plan = nullptr;
			clone->children.reserve(subquery->children.size());
			for (const auto &ch : subquery->children)
			{
				clone->children.push_back(CloneExpressionWithLeafRewrite(
					ch.get(), col_fn, reject_window_func, reject_subquery, ok));
				if (!ok)
					return nullptr;
			}
			return clone;
		}
		case ExpressionType::BOUND_LET: {
			if (reject_subquery)
			{
				ok = false;
				return nullptr;
			}
			const auto *let = static_cast<const BoundLetExpression *>(expr);
			std::vector<std::unique_ptr<Expression>> cloned_bindings;
			cloned_bindings.reserve(let->bindings.size());
			for (const auto &b : let->bindings)
			{
				cloned_bindings.push_back(CloneExpressionWithLeafRewrite(
					b.get(), col_fn, reject_window_func, reject_subquery, ok));
				if (!ok)
					return nullptr;
			}
			auto cloned_body = CloneExpressionWithLeafRewrite(
				let->body.get(), col_fn, reject_window_func, reject_subquery, ok);
			if (!ok)
				return nullptr;
			const core::LogicalType cloned_ret =
				(cloned_body && cloned_body->return_type.IsValid())
					? cloned_body->return_type
					: let->return_type;
			return std::make_unique<BoundLetExpression>(
				let->let_table_index, std::move(cloned_bindings), std::move(cloned_body), cloned_ret);
		}
		default:
			ok = false;
			return nullptr;
	}
}

}  // namespace

std::unique_ptr<Expression>
CloneExpressionWithExpressionReplacements(
	const Expression *expression,
	const std::map<BindingKey, Expression *> &replacements)
{
	bool ok = true;
	return CloneExpressionWithLeafRewrite(
		expression,
		[&](const BoundColumnRefExpression *column, bool &) -> std::unique_ptr<Expression> {
			const auto it = replacements.find(ToBindingKey(column->binding));
			if (it != replacements.end())
				return it->second != nullptr ? it->second->Copy() : nullptr;
			return column->Clone();
		},
		/*reject_window_func=*/false,
		/*reject_subquery=*/false,
		ok);
}

std::unique_ptr<Expression>
CloneExpressionWithBindingReplacements(
	const Expression *expression,
	const std::map<BindingKey, ColumnBinding> &replacements)
{
	bool ok = true;
	return CloneExpressionWithLeafRewrite(
		expression,
		[&](const BoundColumnRefExpression *column, bool &) -> std::unique_ptr<Expression> {
			const auto it = replacements.find(ToBindingKey(column->binding));
			if (it != replacements.end())
			{
				auto cloned = std::make_unique<BoundColumnRefExpression>(
					it->second, column->table_name, column->column_name, column->return_type);
				cloned->not_null = column->not_null;
				return cloned;
			}
			return column->Clone();
		},
		/*reject_window_func=*/false,
		/*reject_subquery=*/false,
		ok);
}

std::unique_ptr<Expression>
SubstituteBindingsWithExprMap(
	const Expression *expr,
	const std::map<BindingKey, const Expression *> &subst_map,
	bool &ok)
{
	return CloneExpressionWithLeafRewrite(
		expr,
		[&](const BoundColumnRefExpression *col, bool &inner_ok) -> std::unique_ptr<Expression> {
			const auto it = subst_map.find(ToBindingKey(col->binding));
			if (it == subst_map.end())
				return col->Clone();
			if (it->second == nullptr)
			{
				inner_ok = false;
				return nullptr;
			}
			return it->second->Copy();
		},
		/*reject_window_func=*/true,
		/*reject_subquery=*/true,
		ok);
}

namespace {

void
ReplacePlanExprBindingsInPlace(LogicalOperator *op,
							   const std::map<BindingKey, Expression *> &replacements)
{
	if (op == nullptr || replacements.empty())
		return;
	switch (op->type)
	{
		case LogicalOperatorType::LOGICAL_GET:
			for (auto &f : static_cast<LogicalGet *>(op)->filters)
				ReplaceExpressionBindingsInPlace(f, replacements);
			break;
		case LogicalOperatorType::LOGICAL_FILTER:
			for (auto &e : static_cast<LogicalFilter *>(op)->expressions)
				ReplaceExpressionBindingsInPlace(e, replacements);
			break;
		case LogicalOperatorType::LOGICAL_PROJECTION:
			for (auto &e : static_cast<LogicalProjection *>(op)->expressions)
				ReplaceExpressionBindingsInPlace(e, replacements);
			break;
		case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
			auto *agg = static_cast<LogicalAggregate *>(op);
			for (auto &g : agg->groups)
				ReplaceExpressionBindingsInPlace(g, replacements);
			for (auto &e : agg->expressions)
				ReplaceExpressionBindingsInPlace(e, replacements);
			break;
		}
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
			for (auto &c : static_cast<LogicalComparisonJoin *>(op)->conditions)
				ReplaceExpressionBindingsInPlace(c, replacements);
			break;
		case LogicalOperatorType::LOGICAL_ORDER:
			for (auto &ord : static_cast<LogicalOrder *>(op)->orders)
				ReplaceExpressionBindingsInPlace(ord.expression, replacements);
			break;
		case LogicalOperatorType::LOGICAL_DISTINCT: {
			auto *dist = static_cast<LogicalDistinct *>(op);
			for (auto &e : dist->expressions)
				ReplaceExpressionBindingsInPlace(e, replacements);
			for (auto &ord : dist->distinct_on_orders)
				ReplaceExpressionBindingsInPlace(ord.expression, replacements);
			break;
		}
		case LogicalOperatorType::LOGICAL_WINDOW: {
			auto *win = static_cast<LogicalWindow *>(op);
			for (auto &p : win->partitions)
				ReplaceExpressionBindingsInPlace(p, replacements);
			for (auto &ord : win->orders)
				ReplaceExpressionBindingsInPlace(ord.expression, replacements);
			for (auto &we : win->window_exprs)
			{
				for (auto &a : we.args)
					ReplaceExpressionBindingsInPlace(a, replacements);
				ReplaceExpressionBindingsInPlace(we.filter_expr, replacements);
			}
			break;
		}
		case LogicalOperatorType::LOGICAL_LIMIT: {
			auto *lim = static_cast<LogicalLimit *>(op);
			ReplaceExpressionBindingsInPlace(lim->limit_count, replacements);
			ReplaceExpressionBindingsInPlace(lim->limit_offset, replacements);
			break;
		}
		case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
			ReplaceExpressionBindingsInPlace(
				static_cast<LogicalExpandRows *>(op)->repeat_count, replacements);
			break;
		case LogicalOperatorType::LOGICAL_VALUES:
			for (auto &row : static_cast<LogicalValues *>(op)->rows)
			{
				for (auto &cell : row)
					ReplaceExpressionBindingsInPlace(cell, replacements);
			}
			break;
		default:
			break;
	}
	for (auto &ch : op->children)
		ReplacePlanExprBindingsInPlace(ch.get(), replacements);
}

void
RemapPlanExprBindingsInPlace(LogicalOperator *op,
							 const std::map<BindingKey, ColumnBinding> &replacements)
{
	if (op == nullptr || replacements.empty())
		return;
	switch (op->type)
	{
		case LogicalOperatorType::LOGICAL_GET:
			for (auto &f : static_cast<LogicalGet *>(op)->filters)
				RemapExpressionBindingsInPlace(f.get(), replacements);
			break;
		case LogicalOperatorType::LOGICAL_FILTER:
			for (auto &e : static_cast<LogicalFilter *>(op)->expressions)
				RemapExpressionBindingsInPlace(e.get(), replacements);
			break;
		case LogicalOperatorType::LOGICAL_PROJECTION:
			for (auto &e : static_cast<LogicalProjection *>(op)->expressions)
				RemapExpressionBindingsInPlace(e.get(), replacements);
			break;
		case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
			auto *agg = static_cast<LogicalAggregate *>(op);
			for (auto &g : agg->groups)
				RemapExpressionBindingsInPlace(g.get(), replacements);
			for (auto &e : agg->expressions)
				RemapExpressionBindingsInPlace(e.get(), replacements);
			break;
		}
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
			for (auto &c : static_cast<LogicalComparisonJoin *>(op)->conditions)
				RemapExpressionBindingsInPlace(c.get(), replacements);
			break;
		case LogicalOperatorType::LOGICAL_ORDER:
			for (auto &ord : static_cast<LogicalOrder *>(op)->orders)
				RemapExpressionBindingsInPlace(ord.expression.get(), replacements);
			break;
		case LogicalOperatorType::LOGICAL_DISTINCT: {
			auto *dist = static_cast<LogicalDistinct *>(op);
			for (auto &e : dist->expressions)
				RemapExpressionBindingsInPlace(e.get(), replacements);
			for (auto &ord : dist->distinct_on_orders)
				RemapExpressionBindingsInPlace(ord.expression.get(), replacements);
			break;
		}
		case LogicalOperatorType::LOGICAL_WINDOW: {
			auto *win = static_cast<LogicalWindow *>(op);
			for (auto &p : win->partitions)
				RemapExpressionBindingsInPlace(p.get(), replacements);
			for (auto &ord : win->orders)
				RemapExpressionBindingsInPlace(ord.expression.get(), replacements);
			for (auto &we : win->window_exprs)
			{
				for (auto &a : we.args)
					RemapExpressionBindingsInPlace(a.get(), replacements);
				RemapExpressionBindingsInPlace(we.filter_expr.get(), replacements);
			}
			break;
		}
		case LogicalOperatorType::LOGICAL_LIMIT: {
			auto *lim = static_cast<LogicalLimit *>(op);
			RemapExpressionBindingsInPlace(lim->limit_count.get(), replacements);
			RemapExpressionBindingsInPlace(lim->limit_offset.get(), replacements);
			break;
		}
		case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
			RemapExpressionBindingsInPlace(
				static_cast<LogicalExpandRows *>(op)->repeat_count.get(), replacements);
			break;
		case LogicalOperatorType::LOGICAL_VALUES:
			for (auto &row : static_cast<LogicalValues *>(op)->rows)
			{
				for (auto &cell : row)
					RemapExpressionBindingsInPlace(cell.get(), replacements);
			}
			break;
		default:
			break;
	}
	for (auto &ch : op->children)
		RemapPlanExprBindingsInPlace(ch.get(), replacements);
}

}  // namespace

void
ReplaceExpressionBindingsInPlace(
	std::unique_ptr<Expression> &expression,
	const std::map<BindingKey, Expression *> &replacements)
{
	if (!expression || replacements.empty())
		return;
	switch (expression->type)
	{
		case ExpressionType::BOUND_COLUMN_REF: {
			const auto *col = static_cast<const BoundColumnRefExpression *>(expression.get());
			const auto it = replacements.find(ToBindingKey(col->binding));
			if (it != replacements.end() && it->second != nullptr)
				expression = it->second->Copy();
			return;
		}
		case ExpressionType::BOUND_FUNCTION: {
			auto *fn = static_cast<BoundFunctionExpression *>(expression.get());
			for (auto &ch : fn->children)
				ReplaceExpressionBindingsInPlace(ch, replacements);
			ReplaceExpressionBindingsInPlace(fn->filter_expr, replacements);
			return;
		}
		case ExpressionType::BOUND_AGGREGATE: {
			auto *agg = static_cast<BoundAggregateExpression *>(expression.get());
			for (auto &ch : agg->children)
				ReplaceExpressionBindingsInPlace(ch, replacements);
			ReplaceExpressionBindingsInPlace(agg->filter_expr, replacements);
			for (auto &ord : agg->order_by)
				ReplaceExpressionBindingsInPlace(ord.expr, replacements);
			for (auto &da : agg->direct_args)
				ReplaceExpressionBindingsInPlace(da, replacements);
			return;
		}
		case ExpressionType::BOUND_CONJUNCTION:
			for (auto &ch : static_cast<BoundConjunctionExpression *>(expression.get())->children)
				ReplaceExpressionBindingsInPlace(ch, replacements);
			return;
		case ExpressionType::BOUND_CASE: {
			auto *c = static_cast<BoundCaseExpression *>(expression.get());
			for (auto &chk : c->case_checks)
			{
				ReplaceExpressionBindingsInPlace(chk.when_expr, replacements);
				ReplaceExpressionBindingsInPlace(chk.then_expr, replacements);
			}
			ReplaceExpressionBindingsInPlace(c->else_expr, replacements);
			return;
		}
		case ExpressionType::BOUND_CAST:
			ReplaceExpressionBindingsInPlace(
				static_cast<BoundCastExpression *>(expression.get())->child, replacements);
			return;
		case ExpressionType::BOUND_SUBQUERY: {
			auto *subq = static_cast<BoundSubqueryExpression *>(expression.get());
			for (auto &ch : subq->children)
				ReplaceExpressionBindingsInPlace(ch, replacements);
			if (subq->subquery_plan)
				ReplacePlanExprBindingsInPlace(subq->subquery_plan.get(), replacements);
			return;
		}
		case ExpressionType::BOUND_LET: {
			auto *let = static_cast<BoundLetExpression *>(expression.get());
			for (auto &b : let->bindings)
				ReplaceExpressionBindingsInPlace(b, replacements);
			ReplaceExpressionBindingsInPlace(let->body, replacements);
			if (let->body && let->body->return_type.IsValid())
				let->return_type = let->body->return_type;
			return;
		}
		default:
			return;
	}
}

void
RemapExpressionBindingsInPlace(
	Expression *expression,
	const std::map<BindingKey, ColumnBinding> &replacements)
{
	if (!expression || replacements.empty())
		return;
	switch (expression->type)
	{
		case ExpressionType::BOUND_COLUMN_REF: {
			auto *col = static_cast<BoundColumnRefExpression *>(expression);
			const auto it = replacements.find(ToBindingKey(col->binding));
			if (it != replacements.end())
				col->binding = it->second;
			return;
		}
		case ExpressionType::BOUND_FUNCTION: {
			auto *fn = static_cast<BoundFunctionExpression *>(expression);
			for (auto &ch : fn->children)
				RemapExpressionBindingsInPlace(ch.get(), replacements);
			RemapExpressionBindingsInPlace(fn->filter_expr.get(), replacements);
			return;
		}
		case ExpressionType::BOUND_AGGREGATE: {
			auto *agg = static_cast<BoundAggregateExpression *>(expression);
			for (auto &ch : agg->children)
				RemapExpressionBindingsInPlace(ch.get(), replacements);
			RemapExpressionBindingsInPlace(agg->filter_expr.get(), replacements);
			for (auto &ord : agg->order_by)
				RemapExpressionBindingsInPlace(ord.expr.get(), replacements);
			for (auto &da : agg->direct_args)
				RemapExpressionBindingsInPlace(da.get(), replacements);
			return;
		}
		case ExpressionType::BOUND_CONJUNCTION:
			for (auto &ch : static_cast<BoundConjunctionExpression *>(expression)->children)
				RemapExpressionBindingsInPlace(ch.get(), replacements);
			return;
		case ExpressionType::BOUND_CASE: {
			auto *c = static_cast<BoundCaseExpression *>(expression);
			for (auto &chk : c->case_checks)
			{
				RemapExpressionBindingsInPlace(chk.when_expr.get(), replacements);
				RemapExpressionBindingsInPlace(chk.then_expr.get(), replacements);
			}
			RemapExpressionBindingsInPlace(c->else_expr.get(), replacements);
			return;
		}
		case ExpressionType::BOUND_CAST:
			RemapExpressionBindingsInPlace(
				static_cast<BoundCastExpression *>(expression)->child.get(), replacements);
			return;
		case ExpressionType::BOUND_SUBQUERY: {
			auto *subq = static_cast<BoundSubqueryExpression *>(expression);
			for (auto &cb : subq->inner_output_bindings)
			{
				const auto it = replacements.find(ToBindingKey(cb));
				if (it != replacements.end())
					cb = it->second;
			}
			for (auto &ch : subq->children)
				RemapExpressionBindingsInPlace(ch.get(), replacements);
			if (subq->subquery_plan)
				RemapPlanExprBindingsInPlace(subq->subquery_plan.get(), replacements);
			return;
		}
		case ExpressionType::BOUND_LET: {
			auto *let = static_cast<BoundLetExpression *>(expression);
			for (auto &b : let->bindings)
				RemapExpressionBindingsInPlace(b.get(), replacements);
			RemapExpressionBindingsInPlace(let->body.get(), replacements);
			return;
		}
		default:
			return;
	}
}

}  // namespace yaap
