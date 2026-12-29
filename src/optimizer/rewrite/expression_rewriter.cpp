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
			auto clone = std::make_unique<BoundSubqueryExpression>(
				subquery->sublink_type, subquery->sublink_name);
			clone->return_type = subquery->return_type;
			clone->subplan_semantic_key = subquery->subplan_semantic_key;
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

}  // namespace yaap
