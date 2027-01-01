#include "optimizer/rewrite/binding_remapper.hpp"

#include "optimizer/logical_operator.hpp"

namespace yaap {

void
RemapExpressionBindings(Expression *expression,
						const std::map<BindingKey, ColumnBinding> &replacements)
{
	if (!expression || replacements.empty())
		return;
	switch (expression->type)
	{
		case ExpressionType::BOUND_COLUMN_REF: {
			auto *cr = static_cast<BoundColumnRefExpression *>(expression);
			auto it = replacements.find(ToBindingKey(cr->binding));
			if (it != replacements.end())
				cr->binding = it->second;
			return;
		}
		case ExpressionType::BOUND_FUNCTION: {
			auto *fn = static_cast<BoundFunctionExpression *>(expression);
			for (auto &ch : fn->children)
				RemapExpressionBindings(ch.get(), replacements);
			RemapExpressionBindings(fn->filter_expr.get(), replacements);
			return;
		}
		case ExpressionType::BOUND_AGGREGATE: {
			auto *agg = static_cast<BoundAggregateExpression *>(expression);
			for (auto &ch : agg->children)
				RemapExpressionBindings(ch.get(), replacements);
			RemapExpressionBindings(agg->filter_expr.get(), replacements);
			for (auto &ok : agg->order_by)
				RemapExpressionBindings(ok.expr.get(), replacements);
			for (auto &da : agg->direct_args)
				RemapExpressionBindings(da.get(), replacements);
			return;
		}
		case ExpressionType::BOUND_CONJUNCTION:
			for (auto &ch : static_cast<BoundConjunctionExpression *>(expression)->children)
				RemapExpressionBindings(ch.get(), replacements);
			return;
		case ExpressionType::BOUND_SUBQUERY: {
			auto *sq = static_cast<BoundSubqueryExpression *>(expression);
			for (auto &cb : sq->inner_output_bindings)
			{
				auto it = replacements.find(ToBindingKey(cb));
				if (it != replacements.end())
					cb = it->second;
			}
			for (auto &ch : sq->children)
				RemapExpressionBindings(ch.get(), replacements);
			if (sq->subquery_plan)
				RemapPlanColumnBindings(sq->subquery_plan.get(), replacements);
			return;
		}
		case ExpressionType::BOUND_LET: {
			auto *let = static_cast<BoundLetExpression *>(expression);
			for (auto &b : let->bindings)
				RemapExpressionBindings(b.get(), replacements);
			RemapExpressionBindings(let->body.get(), replacements);
			return;
		}
		case ExpressionType::BOUND_CASE: {
			auto *c = static_cast<BoundCaseExpression *>(expression);
			for (auto &chk : c->case_checks)
			{
				RemapExpressionBindings(chk.when_expr.get(), replacements);
				RemapExpressionBindings(chk.then_expr.get(), replacements);
			}
			RemapExpressionBindings(c->else_expr.get(), replacements);
			return;
		}
		case ExpressionType::BOUND_CAST:
			RemapExpressionBindings(
				static_cast<BoundCastExpression *>(expression)->child.get(), replacements);
			return;
		default:
			return;
	}
}

void
RemapPlanColumnBindings(LogicalOperator *op,
						const std::map<BindingKey, ColumnBinding> &replacements,
						const LogicalOperator *skip_subtree,
						const LogicalOperator *skip_cte_output_bindings)
{
	if (!op || op == skip_subtree || replacements.empty())
		return;

	auto remap_cb = [&](ColumnBinding &cb) {
		auto it = replacements.find(ToBindingKey(cb));
		if (it != replacements.end())
			cb = it->second;
	};

	switch (op->type)
	{
		case LogicalOperatorType::LOGICAL_GET:
			for (auto &e : static_cast<LogicalGet *>(op)->filters)
				RemapExpressionBindings(e.get(), replacements);
			break;
		case LogicalOperatorType::LOGICAL_VALUES:
			for (auto &r : static_cast<LogicalValues *>(op)->rows)
			{
				for (auto &e : r)
					RemapExpressionBindings(e.get(), replacements);
			}
			break;
		case LogicalOperatorType::LOGICAL_FILTER:
			for (auto &e : static_cast<LogicalFilter *>(op)->expressions)
				RemapExpressionBindings(e.get(), replacements);
			break;
		case LogicalOperatorType::LOGICAL_PROJECTION:
			for (auto &e : static_cast<LogicalProjection *>(op)->expressions)
				RemapExpressionBindings(e.get(), replacements);
			break;
		case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
			auto *agg = static_cast<LogicalAggregate *>(op);
			for (auto &e : agg->groups)
				RemapExpressionBindings(e.get(), replacements);
			for (auto &e : agg->expressions)
				RemapExpressionBindings(e.get(), replacements);
			break;
		}
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN: {
			auto *j = static_cast<LogicalComparisonJoin *>(op);
			for (auto &e : j->conditions)
				RemapExpressionBindings(e.get(), replacements);
			for (auto &cb : j->correlated_columns)
				remap_cb(cb);
			break;
		}
		case LogicalOperatorType::LOGICAL_ORDER:
			for (auto &o : static_cast<LogicalOrder *>(op)->orders)
				RemapExpressionBindings(o.expression.get(), replacements);
			break;
		case LogicalOperatorType::LOGICAL_DISTINCT: {
			auto *dist = static_cast<LogicalDistinct *>(op);
			for (auto &e : dist->expressions)
				RemapExpressionBindings(e.get(), replacements);
			for (auto &o : dist->distinct_on_orders)
				RemapExpressionBindings(o.expression.get(), replacements);
			break;
		}
		case LogicalOperatorType::LOGICAL_WINDOW: {
			auto *win = static_cast<LogicalWindow *>(op);
			for (auto &e : win->partitions)
				RemapExpressionBindings(e.get(), replacements);
			for (auto &o : win->orders)
				RemapExpressionBindings(o.expression.get(), replacements);
			for (auto &w : win->window_exprs)
			{
				for (auto &a : w.args)
					RemapExpressionBindings(a.get(), replacements);
				RemapExpressionBindings(w.filter_expr.get(), replacements);
			}
			break;
		}
		case LogicalOperatorType::LOGICAL_LIMIT: {
			auto *lim = static_cast<LogicalLimit *>(op);
			RemapExpressionBindings(lim->limit_count.get(), replacements);
			RemapExpressionBindings(lim->limit_offset.get(), replacements);
			break;
		}
		case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
			RemapExpressionBindings(
				static_cast<LogicalExpandRows *>(op)->repeat_count.get(), replacements);
			break;
		case LogicalOperatorType::LOGICAL_DELIM_GET: {
			auto *dg = static_cast<LogicalDelimGet *>(op);
			for (auto &cb : dg->outer_bindings)
				remap_cb(cb);
			for (auto &cb : dg->correlated_columns)
				remap_cb(cb);
			break;
		}
		case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
			if (op != skip_cte_output_bindings)
			{
				for (auto &cb : static_cast<LogicalMaterializedCTE *>(op)->output_bindings)
					remap_cb(cb);
			}
			break;
		case LogicalOperatorType::LOGICAL_RECURSIVE_CTE: {
			auto *rec = static_cast<LogicalRecursiveCTE *>(op);
			for (auto &cb : rec->output_bindings)
				remap_cb(cb);
			for (auto &cb : rec->recursive_output_bindings)
				remap_cb(cb);
			break;
		}
		default:
			break;
	}
	for (auto &ch : op->children)
		RemapPlanColumnBindings(ch.get(), replacements, skip_subtree, skip_cte_output_bindings);
}

}  // namespace yaap
