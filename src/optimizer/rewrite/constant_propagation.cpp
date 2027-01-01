#include "optimizer/rewrite/constant_propagation.hpp"

#include "optimizer/analysis/expression_properties.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/rewrite/constant_null_folding.hpp"

#include <utility>

namespace yaap {

namespace {

void
RewriteExprWithConstMap(std::unique_ptr<Expression> &expr_ptr,
						const ProjectionConstantMap &cmap,
						bool &changed)
{
	if (!expr_ptr || cmap.empty())
		return;
	Expression *e = expr_ptr.get();
	switch (e->type)
	{
		case ExpressionType::BOUND_COLUMN_REF: {
			const auto *cr = static_cast<const BoundColumnRefExpression *>(e);
			auto it = cmap.find(ToBindingKey(cr->binding));
			if (it != cmap.end() && it->second.expr != nullptr &&
				it->second.expr->return_type.ExactEquals(cr->return_type))
			{
				auto cloned = it->second.expr->Clone();
				if (cloned)
				{
					expr_ptr = std::move(cloned);
					changed = true;
				}
			}
			return;
		}
		case ExpressionType::BOUND_FUNCTION: {
			auto *fn = static_cast<BoundFunctionExpression *>(e);
			for (auto &ch : fn->children)
				RewriteExprWithConstMap(ch, cmap, changed);
			RewriteExprWithConstMap(fn->filter_expr, cmap, changed);
			return;
		}
		case ExpressionType::BOUND_AGGREGATE: {
			auto *agg = static_cast<BoundAggregateExpression *>(e);
			for (auto &ch : agg->children)
				RewriteExprWithConstMap(ch, cmap, changed);
			RewriteExprWithConstMap(agg->filter_expr, cmap, changed);
			for (auto &ok : agg->order_by)
				RewriteExprWithConstMap(ok.expr, cmap, changed);
			for (auto &da : agg->direct_args)
				RewriteExprWithConstMap(da, cmap, changed);
			return;
		}
		case ExpressionType::BOUND_CONJUNCTION:
			for (auto &ch : static_cast<BoundConjunctionExpression *>(e)->children)
				RewriteExprWithConstMap(ch, cmap, changed);
			return;
		case ExpressionType::BOUND_CASE: {
			auto *c = static_cast<BoundCaseExpression *>(e);
			for (auto &chk : c->case_checks)
			{
				RewriteExprWithConstMap(chk.when_expr, cmap, changed);
				RewriteExprWithConstMap(chk.then_expr, cmap, changed);
			}
			RewriteExprWithConstMap(c->else_expr, cmap, changed);
			return;
		}
		case ExpressionType::BOUND_CAST:
			RewriteExprWithConstMap(static_cast<BoundCastExpression *>(e)->child, cmap, changed);
			return;
		default:
			return;
	}
}

bool
IsRewritableConstColRef(const Expression *e, const ProjectionConstantMap &cmap)
{
	if (!e || e->type != ExpressionType::BOUND_COLUMN_REF)
		return false;
	const auto *cr = static_cast<const BoundColumnRefExpression *>(e);
	auto it = cmap.find(ToBindingKey(cr->binding));
	return it != cmap.end() && it->second.expr != nullptr &&
		   it->second.expr->return_type.ExactEquals(cr->return_type);
}

bool
IsPureConstantOrderExpr(const Expression *e)
{
	return e != nullptr && e->type == ExpressionType::BOUND_CONSTANT;
}

bool
ExprHasColumnRefOrSubquery(const Expression *e) noexcept
{
	if (!e)
		return false;
	switch (e->type)
	{
		case ExpressionType::BOUND_COLUMN_REF:
		case ExpressionType::BOUND_SUBQUERY:
			return true;
		case ExpressionType::BOUND_FUNCTION: {
			const auto *fn = static_cast<const BoundFunctionExpression *>(e);
			for (const auto &ch : fn->children)
			{
				if (ExprHasColumnRefOrSubquery(ch.get()))
					return true;
			}
			return ExprHasColumnRefOrSubquery(fn->filter_expr.get());
		}
		case ExpressionType::BOUND_AGGREGATE: {
			const auto *agg = static_cast<const BoundAggregateExpression *>(e);
			for (const auto &ch : agg->children)
			{
				if (ExprHasColumnRefOrSubquery(ch.get()))
					return true;
			}
			if (ExprHasColumnRefOrSubquery(agg->filter_expr.get()))
				return true;
			for (const auto &ok : agg->order_by)
			{
				if (ExprHasColumnRefOrSubquery(ok.expr.get()))
					return true;
			}
			for (const auto &da : agg->direct_args)
			{
				if (ExprHasColumnRefOrSubquery(da.get()))
					return true;
			}
			return false;
		}
		case ExpressionType::BOUND_CONJUNCTION: {
			for (const auto &ch : static_cast<const BoundConjunctionExpression *>(e)->children)
			{
				if (ExprHasColumnRefOrSubquery(ch.get()))
					return true;
			}
			return false;
		}
		case ExpressionType::BOUND_CASE: {
			const auto *c = static_cast<const BoundCaseExpression *>(e);
			for (const auto &chk : c->case_checks)
			{
				if (ExprHasColumnRefOrSubquery(chk.when_expr.get()) ||
					ExprHasColumnRefOrSubquery(chk.then_expr.get()))
				{
					return true;
				}
			}
			return ExprHasColumnRefOrSubquery(c->else_expr.get());
		}
		case ExpressionType::BOUND_CAST:
			return ExprHasColumnRefOrSubquery(static_cast<const BoundCastExpression *>(e)->child.get());
		default:
			return false;
	}
}

void
TryFoldGroundConstantExpr(std::unique_ptr<Expression> &expr_ptr, bool &changed)
{
	if (!expr_ptr || expr_ptr->type == ExpressionType::BOUND_CONSTANT ||
		ExprHasColumnRefOrSubquery(expr_ptr.get()))
	{
		return;
	}
	const Expression *before = expr_ptr.get();
	FoldConstantNullExpr(expr_ptr, /*in_filter_truth_context=*/false);
	if (expr_ptr.get() != before)
		changed = true;
}

}  // namespace

ProjectionConstantMap
PropagateNonNullableProjectionConstants(LogicalOperator *op,
										bool &changed,
										bool under_limit_with_ties)
{
	if (!op)
		return {};

	switch (op->type)
	{
		case LogicalOperatorType::LOGICAL_PROJECTION: {
			auto *proj = static_cast<LogicalProjection *>(op);
			ProjectionConstantMap child_map = !op->children.empty()
				? PropagateNonNullableProjectionConstants(
					  op->children[0].get(), changed, under_limit_with_ties)
				: ProjectionConstantMap{};
			for (auto &e : proj->expressions)
			{
				RewriteExprWithConstMap(e, child_map, changed);
				TryFoldGroundConstantExpr(e, changed);
			}
			ProjectionConstantMap out;
			for (size_t idx = 0; idx < proj->expressions.size(); ++idx)
			{
				if (proj->expressions[idx] &&
					proj->expressions[idx]->type == ExpressionType::BOUND_CONSTANT)
				{
					const auto *c =
						static_cast<const BoundConstantExpression *>(proj->expressions[idx].get());
					if (c->return_type.IsValid())
						out[{proj->table_index.index, idx}] = PropagatedConstant{c};
				}
			}
			return out;
		}
		case LogicalOperatorType::LOGICAL_FILTER: {
			ProjectionConstantMap m = !op->children.empty()
				? PropagateNonNullableProjectionConstants(op->children[0].get(), changed, false)
				: ProjectionConstantMap{};
			for (auto &e : static_cast<LogicalFilter *>(op)->expressions)
				RewriteExprWithConstMap(e, m, changed);
			return m;
		}
		case LogicalOperatorType::LOGICAL_ORDER: {
			ProjectionConstantMap m = !op->children.empty()
				? PropagateNonNullableProjectionConstants(op->children[0].get(), changed, false)
				: ProjectionConstantMap{};
			auto *ord = static_cast<LogicalOrder *>(op);
			bool preserve_one_col_ref = false;
			if (under_limit_with_ties && !ord->orders.empty())
			{
				bool all_const_after_rewrite = true;
				bool has_bare_col_ref = false;
				for (const auto &o : ord->orders)
				{
					if (o.expression && o.expression->type == ExpressionType::BOUND_COLUMN_REF)
						has_bare_col_ref = true;
					if (!IsPureConstantOrderExpr(o.expression.get()) &&
						!IsRewritableConstColRef(o.expression.get(), m))
					{
						all_const_after_rewrite = false;
						break;
					}
				}
				preserve_one_col_ref = all_const_after_rewrite && has_bare_col_ref;
			}
			bool skipped_first_col_ref = false;
			for (auto &o : ord->orders)
			{
				if (preserve_one_col_ref && !skipped_first_col_ref &&
					o.expression && o.expression->type == ExpressionType::BOUND_COLUMN_REF)
				{
					skipped_first_col_ref = true;
					continue;
				}
				RewriteExprWithConstMap(o.expression, m, changed);
			}
			return m;
		}
		case LogicalOperatorType::LOGICAL_DISTINCT: {
			ProjectionConstantMap m = !op->children.empty()
				? PropagateNonNullableProjectionConstants(op->children[0].get(), changed, false)
				: ProjectionConstantMap{};
			for (auto &e : static_cast<LogicalDistinct *>(op)->expressions)
			{
				if (e && e->type != ExpressionType::BOUND_COLUMN_REF)
					RewriteExprWithConstMap(e, m, changed);
			}
			return m;
		}
		case LogicalOperatorType::LOGICAL_WINDOW: {
			ProjectionConstantMap m = !op->children.empty()
				? PropagateNonNullableProjectionConstants(op->children[0].get(), changed, false)
				: ProjectionConstantMap{};
			auto *win = static_cast<LogicalWindow *>(op);
			for (auto &p : win->partitions)
				RewriteExprWithConstMap(p, m, changed);
			for (auto &o : win->orders)
				RewriteExprWithConstMap(o.expression, m, changed);
			for (auto &w : win->window_exprs)
			{
				for (auto &a : w.args)
					RewriteExprWithConstMap(a, m, changed);
				RewriteExprWithConstMap(w.filter_expr, m, changed);
			}
			return m;
		}
		case LogicalOperatorType::LOGICAL_LIMIT: {
			auto *lim = static_cast<LogicalLimit *>(op);
			ProjectionConstantMap m = !op->children.empty()
				? PropagateNonNullableProjectionConstants(
					  op->children[0].get(), changed, lim->limit_with_ties)
				: ProjectionConstantMap{};
			RewriteExprWithConstMap(lim->limit_count, m, changed);
			RewriteExprWithConstMap(lim->limit_offset, m, changed);
			return m;
		}
		case LogicalOperatorType::LOGICAL_EXPAND_ROWS: {
			ProjectionConstantMap m = !op->children.empty()
				? PropagateNonNullableProjectionConstants(op->children[0].get(), changed, false)
				: ProjectionConstantMap{};
			RewriteExprWithConstMap(
				static_cast<LogicalExpandRows *>(op)->repeat_count, m, changed);
			return m;
		}
		case LogicalOperatorType::LOGICAL_CROSS_PRODUCT: {
			if (op->children.size() != 2)
				return {};
			ProjectionConstantMap lm =
				PropagateNonNullableProjectionConstants(op->children[0].get(), changed, false);
			ProjectionConstantMap rm =
				PropagateNonNullableProjectionConstants(op->children[1].get(), changed, false);
			lm.insert(rm.begin(), rm.end());
			return lm;
		}
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN: {
			if (op->children.size() != 2)
				return {};
			auto *j = static_cast<LogicalComparisonJoin *>(op);
			ProjectionConstantMap lm =
				PropagateNonNullableProjectionConstants(op->children[0].get(), changed, false);
			ProjectionConstantMap rm =
				PropagateNonNullableProjectionConstants(op->children[1].get(), changed, false);
			ProjectionConstantMap cond_map = lm;
			cond_map.insert(rm.begin(), rm.end());
			if (!j->null_keys_match)
			{
				for (auto &c : j->conditions)
					RewriteExprWithConstMap(c, cond_map, changed);
			}
			if (j->join_type == JOIN_INNER)
				return cond_map;
			if (j->join_type == JOIN_LEFT || j->join_type == JOIN_SEMI ||
				j->join_type == JOIN_ANTI || j->join_type == JOIN_MARK ||
				j->join_type == JOIN_SINGLE)
			{
				if (j->join_type == JOIN_MARK &&
					j->mark_index.has_value() &&
					!j->invert_result &&
					IsSubtreeStaticallyEmpty(op->children[1].get()))
				{
					static const BoundConstantExpression kConstFalse(core::Value::Boolean(false));
					lm[{j->mark_index->index, 0}] = PropagatedConstant{&kConstFalse};
				}
				return lm;
			}
			if (j->join_type == JOIN_RIGHT)
				return rm;
			return {};
		}
		case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
			auto *agg = static_cast<LogicalAggregate *>(op);
			ProjectionConstantMap child_map = !op->children.empty()
				? PropagateNonNullableProjectionConstants(
					  op->children[0].get(), changed, false)
				: ProjectionConstantMap{};
			for (auto &g : agg->groups)
			{
				if (g && g->type != ExpressionType::BOUND_COLUMN_REF)
				{
					RewriteExprWithConstMap(g, child_map, changed);
					TryFoldGroundConstantExpr(g, changed);
				}
			}
			for (auto &e : agg->expressions)
				RewriteExprWithConstMap(e, child_map, changed);
			ProjectionConstantMap out;
			for (size_t idx = 0; idx < agg->groups.size(); ++idx)
			{
				if (!agg->groups[idx])
					continue;
				if (agg->groups[idx]->type == ExpressionType::BOUND_CONSTANT)
				{
					const auto *c =
						static_cast<const BoundConstantExpression *>(agg->groups[idx].get());
					if (c->return_type.IsValid())
						out[{agg->group_index.index, idx}] = PropagatedConstant{c};
				}
				else if (agg->groups[idx]->type == ExpressionType::BOUND_COLUMN_REF)
				{
					const auto *cr =
						static_cast<const BoundColumnRefExpression *>(agg->groups[idx].get());
					auto it = child_map.find(ToBindingKey(cr->binding));
					if (it != child_map.end() && it->second.expr != nullptr &&
						it->second.expr->return_type.ExactEquals(cr->return_type))
					{
						out[{agg->group_index.index, idx}] = it->second;
					}
				}
			}
			return out;
		}
		default:
			for (auto &ch : op->children)
				(void) PropagateNonNullableProjectionConstants(ch.get(), changed, false);
			return {};
	}
}

}  // namespace yaap
