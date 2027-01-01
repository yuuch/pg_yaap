#include "optimizer/rewrite/constant_propagation.hpp"

#include "optimizer/analysis/expression_properties.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/rewrite/constant_null_folding.hpp"

#include <map>
#include <utility>
#include <vector>

namespace yaap {

namespace {

using CteConstantMap = std::map<size_t, std::vector<const BoundConstantExpression *>>;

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
IsGroundScalarFoldCandidate(const Expression *e) noexcept
{
	if (!e)
		return false;
	switch (e->type)
	{
		case ExpressionType::BOUND_CONSTANT:
			return true;
		case ExpressionType::BOUND_COLUMN_REF:
		case ExpressionType::BOUND_SUBQUERY:
		case ExpressionType::BOUND_PARAM:
		case ExpressionType::BOUND_SQL_VALUE:
		case ExpressionType::BOUND_AGGREGATE:
		case ExpressionType::BOUND_BINDER_DEFERRED:
			return false;
		case ExpressionType::BOUND_FUNCTION: {
			const auto *fn = static_cast<const BoundFunctionExpression *>(e);
			if (fn->winref != 0 || fn->filter_expr != nullptr)
				return false;
			for (const auto &ch : fn->children)
			{
				if (!IsGroundScalarFoldCandidate(ch.get()))
					return false;
			}
			return true;
		}
		case ExpressionType::BOUND_CONJUNCTION: {
			for (const auto &ch : static_cast<const BoundConjunctionExpression *>(e)->children)
			{
				if (!IsGroundScalarFoldCandidate(ch.get()))
					return false;
			}
			return true;
		}
		case ExpressionType::BOUND_CASE: {
			const auto *c = static_cast<const BoundCaseExpression *>(e);
			for (const auto &chk : c->case_checks)
			{
				if (!IsGroundScalarFoldCandidate(chk.when_expr.get()) ||
					!IsGroundScalarFoldCandidate(chk.then_expr.get()))
				{
					return false;
				}
			}
			return c->else_expr == nullptr ||
				   IsGroundScalarFoldCandidate(c->else_expr.get());
		}
		case ExpressionType::BOUND_CAST:
			return IsGroundScalarFoldCandidate(
				static_cast<const BoundCastExpression *>(e)->child.get());
	}
	return false;
}

void
TryFoldGroundConstantExpr(std::unique_ptr<Expression> &expr_ptr, bool &changed)
{
	if (!expr_ptr || expr_ptr->type == ExpressionType::BOUND_CONSTANT ||
		!IsGroundScalarFoldCandidate(expr_ptr.get()))
	{
		return;
	}
	auto snapshot = expr_ptr->Copy();
	FoldConstantNullExpr(expr_ptr, /*in_filter_truth_context=*/false);
	if (!expr_ptr || !snapshot || !snapshot->Equals(*expr_ptr))
		changed = true;
}

ProjectionConstantMap
PropagateConstantsImpl(LogicalOperator *op,
					   bool &changed,
					   bool under_limit_with_ties,
					   CteConstantMap &cte_consts)
{
	if (!op)
		return {};

	switch (op->type)
	{
		case LogicalOperatorType::LOGICAL_PROJECTION: {
			auto *proj = static_cast<LogicalProjection *>(op);
			ProjectionConstantMap child_map = !op->children.empty()
				? PropagateConstantsImpl(
					  op->children[0].get(), changed, under_limit_with_ties, cte_consts)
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
				? PropagateConstantsImpl(op->children[0].get(), changed, false, cte_consts)
				: ProjectionConstantMap{};
			for (auto &e : static_cast<LogicalFilter *>(op)->expressions)
				RewriteExprWithConstMap(e, m, changed);
			return m;
		}
		case LogicalOperatorType::LOGICAL_ORDER: {
			ProjectionConstantMap m = !op->children.empty()
				? PropagateConstantsImpl(op->children[0].get(), changed, false, cte_consts)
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
				? PropagateConstantsImpl(op->children[0].get(), changed, false, cte_consts)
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
				? PropagateConstantsImpl(op->children[0].get(), changed, false, cte_consts)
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
				? PropagateConstantsImpl(
					  op->children[0].get(), changed, lim->limit_with_ties, cte_consts)
				: ProjectionConstantMap{};
			RewriteExprWithConstMap(lim->limit_count, m, changed);
			RewriteExprWithConstMap(lim->limit_offset, m, changed);
			return m;
		}
		case LogicalOperatorType::LOGICAL_EXPAND_ROWS: {
			ProjectionConstantMap m = !op->children.empty()
				? PropagateConstantsImpl(op->children[0].get(), changed, false, cte_consts)
				: ProjectionConstantMap{};
			RewriteExprWithConstMap(
				static_cast<LogicalExpandRows *>(op)->repeat_count, m, changed);
			return m;
		}
		case LogicalOperatorType::LOGICAL_CROSS_PRODUCT: {
			if (op->children.size() != 2)
				return {};
			ProjectionConstantMap lm =
				PropagateConstantsImpl(op->children[0].get(), changed, false, cte_consts);
			ProjectionConstantMap rm =
				PropagateConstantsImpl(op->children[1].get(), changed, false, cte_consts);
			lm.insert(rm.begin(), rm.end());
			return lm;
		}
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN: {
			if (op->children.size() != 2)
				return {};
			auto *j = static_cast<LogicalComparisonJoin *>(op);
			ProjectionConstantMap lm =
				PropagateConstantsImpl(op->children[0].get(), changed, false, cte_consts);
			ProjectionConstantMap rm =
				PropagateConstantsImpl(op->children[1].get(), changed, false, cte_consts);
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
				? PropagateConstantsImpl(
					  op->children[0].get(), changed, false, cte_consts)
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
		case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE: {
			if (op->children.size() != 2 || !op->children[0] || !op->children[1])
			{
				for (auto &ch : op->children)
					(void) PropagateConstantsImpl(ch.get(), changed, false, cte_consts);
				return {};
			}
			const auto *mat_cte = static_cast<const LogicalMaterializedCTE *>(op);
			ProjectionConstantMap prod_map =
				PropagateConstantsImpl(op->children[0].get(), changed, false, cte_consts);
			std::vector<const BoundConstantExpression *> exported(
				mat_cte->output_bindings.size(), nullptr);
			bool any_const = false;
			for (size_t idx = 0; idx < mat_cte->output_bindings.size(); ++idx)
			{
				auto it = prod_map.find(ToBindingKey(mat_cte->output_bindings[idx]));
				if (it != prod_map.end() && it->second.expr != nullptr &&
					it->second.expr->return_type.IsValid())
				{
					exported[idx] = it->second.expr;
					any_const = true;
				}
			}
			const size_t cte_key = mat_cte->table_index.index;
			bool had_prev = false;
			std::vector<const BoundConstantExpression *> prev_exported;
			if (any_const)
			{
				auto prev_it = cte_consts.find(cte_key);
				if (prev_it != cte_consts.end())
				{
					had_prev = true;
					prev_exported = std::move(prev_it->second);
				}
				cte_consts[cte_key] = std::move(exported);
			}
			ProjectionConstantMap cons_map = PropagateConstantsImpl(
				op->children[1].get(), changed, under_limit_with_ties, cte_consts);
			if (any_const)
			{
				if (had_prev)
					cte_consts[cte_key] = std::move(prev_exported);
				else
					cte_consts.erase(cte_key);
			}
			return cons_map;
		}
		case LogicalOperatorType::LOGICAL_CTE_REF: {
			const auto *cte_ref = static_cast<const LogicalCTERef *>(op);
			auto it = cte_consts.find(cte_ref->cte_index.index);
			if (it == cte_consts.end())
				return {};
			ProjectionConstantMap out;
			for (size_t idx = 0; idx < it->second.size(); ++idx)
			{
				const BoundConstantExpression *c = it->second[idx];
				if (c == nullptr || !c->return_type.IsValid())
					continue;
				if (idx < cte_ref->output_types.size() &&
					cte_ref->output_types[idx].logical_type.IsValid() &&
					!c->return_type.ExactEquals(cte_ref->output_types[idx].logical_type))
				{
					continue;
				}
				out[{cte_ref->table_index.index, idx}] = PropagatedConstant{c};
			}
			return out;
		}
		default:
			for (auto &ch : op->children)
				(void) PropagateConstantsImpl(ch.get(), changed, false, cte_consts);
			return {};
	}
}

}  // namespace

ProjectionConstantMap
PropagateNonNullableProjectionConstants(LogicalOperator *op,
										bool &changed,
										bool under_limit_with_ties)
{
	CteConstantMap cte_consts;
	return PropagateConstantsImpl(op, changed, under_limit_with_ties, cte_consts);
}

}  // namespace yaap
