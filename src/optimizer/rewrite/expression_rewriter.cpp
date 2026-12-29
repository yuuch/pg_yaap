#include "optimizer/rewrite/expression_rewriter.hpp"

#include "optimizer/logical_operator.hpp"

#include <utility>

namespace yaap {

std::unique_ptr<Expression>
CloneExpressionWithExpressionReplacements(
	const Expression *expression,
	const std::map<BindingKey, Expression *> &replacements)
{
	if (expression == nullptr)
		return nullptr;

	switch (expression->type)
	{
		case ExpressionType::BOUND_COLUMN_REF: {
			const auto *column = static_cast<const BoundColumnRefExpression *>(expression);
			const auto it = replacements.find(ToBindingKey(column->binding));
			if (it != replacements.end())
				return it->second != nullptr ? it->second->Copy() : nullptr;
			return column->Clone();
		}
		case ExpressionType::BOUND_CONSTANT:
			return static_cast<const BoundConstantExpression *>(expression)->Clone();
		case ExpressionType::BOUND_SQL_VALUE:
		case ExpressionType::BOUND_PARAM:
			return expression->Copy();
		case ExpressionType::BOUND_FUNCTION: {
			const auto *function = static_cast<const BoundFunctionExpression *>(expression);
			auto clone = function->CloneHeader();
			clone->children.reserve(function->children.size());
			for (const auto &child : function->children)
			{
				clone->children.push_back(
					CloneExpressionWithExpressionReplacements(child.get(), replacements));
			}
			if (function->filter_expr)
			{
				clone->filter_expr = CloneExpressionWithExpressionReplacements(
					function->filter_expr.get(), replacements);
			}
			return clone;
		}
		case ExpressionType::BOUND_AGGREGATE: {
			const auto *aggregate = static_cast<const BoundAggregateExpression *>(expression);
			auto clone = aggregate->CloneHeader();
			clone->children.reserve(aggregate->children.size());
			for (const auto &child : aggregate->children)
			{
				clone->children.push_back(
					CloneExpressionWithExpressionReplacements(child.get(), replacements));
			}
			if (aggregate->filter_expr)
			{
				clone->filter_expr = CloneExpressionWithExpressionReplacements(
					aggregate->filter_expr.get(), replacements);
			}
			clone->order_by.reserve(aggregate->order_by.size());
			for (const auto &ok : aggregate->order_by)
			{
				clone->order_by.push_back(AggregateOrderKey{
					CloneExpressionWithExpressionReplacements(ok.expr.get(), replacements),
					ok.ascending,
					ok.nulls_first,
					ok.collation_tag,
					ok.byte_orderable});
			}
			clone->direct_args.reserve(aggregate->direct_args.size());
			for (const auto &da : aggregate->direct_args)
			{
				clone->direct_args.push_back(
					CloneExpressionWithExpressionReplacements(da.get(), replacements));
			}
			return clone;
		}
		case ExpressionType::BOUND_CONJUNCTION: {
			const auto *conjunction = static_cast<const BoundConjunctionExpression *>(expression);
			auto clone = std::make_unique<BoundConjunctionExpression>(conjunction->conjunction_kind);
			clone->return_type = conjunction->return_type;
			clone->children.reserve(conjunction->children.size());
			for (const auto &child : conjunction->children)
			{
				clone->children.push_back(
					CloneExpressionWithExpressionReplacements(child.get(), replacements));
			}
			return clone;
		}
		case ExpressionType::BOUND_CASE: {
			const auto *c = static_cast<const BoundCaseExpression *>(expression);
			auto clone = std::make_unique<BoundCaseExpression>(c->return_type);
			clone->case_checks.reserve(c->case_checks.size());
			for (const auto &chk : c->case_checks)
			{
				CaseCheck cc;
				cc.when_expr = CloneExpressionWithExpressionReplacements(
					chk.when_expr.get(), replacements);
				cc.then_expr = CloneExpressionWithExpressionReplacements(
					chk.then_expr.get(), replacements);
				clone->case_checks.push_back(std::move(cc));
			}
			clone->else_expr = CloneExpressionWithExpressionReplacements(
				c->else_expr.get(), replacements);
			return clone;
		}
		case ExpressionType::BOUND_CAST: {
			const auto *cast = static_cast<const BoundCastExpression *>(expression);
			return std::make_unique<BoundCastExpression>(
				CloneExpressionWithExpressionReplacements(cast->child.get(), replacements),
				cast->return_type,
				cast->bound_fn,
				cast->try_cast);
		}
		case ExpressionType::BOUND_SUBQUERY: {
			const auto *subquery = static_cast<const BoundSubqueryExpression *>(expression);
			auto clone = std::make_unique<BoundSubqueryExpression>(
				subquery->sublink_type, subquery->sublink_name);
			clone->subquery_plan = nullptr;
			clone->children.reserve(subquery->children.size());
			for (const auto &child : subquery->children)
			{
				clone->children.push_back(
					CloneExpressionWithExpressionReplacements(child.get(), replacements));
			}
			return clone;
		}
		default:
			return nullptr;
	}
}

std::unique_ptr<Expression>
CloneExpressionWithBindingReplacements(
	const Expression *expression,
	const std::map<BindingKey, ColumnBinding> &replacements)
{
	if (expression == nullptr)
		return nullptr;

	switch (expression->type)
	{
		case ExpressionType::BOUND_COLUMN_REF: {
			const auto *column = static_cast<const BoundColumnRefExpression *>(expression);
			const auto it = replacements.find(ToBindingKey(column->binding));
			if (it != replacements.end())
			{
				auto cloned = std::make_unique<BoundColumnRefExpression>(
					it->second, column->table_name, column->column_name, column->return_type);
				cloned->not_null = column->not_null;
				return cloned;
			}
			return column->Clone();
		}
		case ExpressionType::BOUND_CONSTANT:
			return static_cast<const BoundConstantExpression *>(expression)->Clone();
		case ExpressionType::BOUND_SQL_VALUE:
		case ExpressionType::BOUND_PARAM:
			return expression->Copy();
		case ExpressionType::BOUND_FUNCTION: {
			const auto *function = static_cast<const BoundFunctionExpression *>(expression);
			auto clone = function->CloneHeader();
			clone->children.reserve(function->children.size());
			for (const auto &child : function->children)
			{
				clone->children.push_back(
					CloneExpressionWithBindingReplacements(child.get(), replacements));
			}
			if (function->filter_expr)
			{
				clone->filter_expr = CloneExpressionWithBindingReplacements(
					function->filter_expr.get(), replacements);
			}
			return clone;
		}
		case ExpressionType::BOUND_AGGREGATE: {
			const auto *aggregate = static_cast<const BoundAggregateExpression *>(expression);
			auto clone = aggregate->CloneHeader();
			clone->children.reserve(aggregate->children.size());
			for (const auto &child : aggregate->children)
			{
				clone->children.push_back(
					CloneExpressionWithBindingReplacements(child.get(), replacements));
			}
			if (aggregate->filter_expr)
			{
				clone->filter_expr = CloneExpressionWithBindingReplacements(
					aggregate->filter_expr.get(), replacements);
			}
			clone->order_by.reserve(aggregate->order_by.size());
			for (const auto &ok : aggregate->order_by)
			{
				clone->order_by.push_back(AggregateOrderKey{
					CloneExpressionWithBindingReplacements(ok.expr.get(), replacements),
					ok.ascending,
					ok.nulls_first,
					ok.collation_tag,
					ok.byte_orderable});
			}
			clone->direct_args.reserve(aggregate->direct_args.size());
			for (const auto &da : aggregate->direct_args)
			{
				clone->direct_args.push_back(
					CloneExpressionWithBindingReplacements(da.get(), replacements));
			}
			return clone;
		}
		case ExpressionType::BOUND_CONJUNCTION: {
			const auto *conjunction = static_cast<const BoundConjunctionExpression *>(expression);
			auto clone = std::make_unique<BoundConjunctionExpression>(conjunction->conjunction_kind);
			clone->return_type = conjunction->return_type;
			clone->children.reserve(conjunction->children.size());
			for (const auto &child : conjunction->children)
			{
				clone->children.push_back(
					CloneExpressionWithBindingReplacements(child.get(), replacements));
			}
			return clone;
		}
		case ExpressionType::BOUND_CASE: {
			const auto *c = static_cast<const BoundCaseExpression *>(expression);
			auto clone = std::make_unique<BoundCaseExpression>(c->return_type);
			clone->case_checks.reserve(c->case_checks.size());
			for (const auto &chk : c->case_checks)
			{
				CaseCheck cc;
				cc.when_expr = CloneExpressionWithBindingReplacements(
					chk.when_expr.get(), replacements);
				cc.then_expr = CloneExpressionWithBindingReplacements(
					chk.then_expr.get(), replacements);
				clone->case_checks.push_back(std::move(cc));
			}
			clone->else_expr = CloneExpressionWithBindingReplacements(
				c->else_expr.get(), replacements);
			return clone;
		}
		case ExpressionType::BOUND_CAST: {
			const auto *cast = static_cast<const BoundCastExpression *>(expression);
			return std::make_unique<BoundCastExpression>(
				CloneExpressionWithBindingReplacements(cast->child.get(), replacements),
				cast->return_type,
				cast->bound_fn,
				cast->try_cast);
		}
		case ExpressionType::BOUND_SUBQUERY: {
			const auto *subquery = static_cast<const BoundSubqueryExpression *>(expression);
			auto clone = std::make_unique<BoundSubqueryExpression>(
				subquery->sublink_type, subquery->sublink_name);
			clone->subquery_plan = nullptr;
			clone->children.reserve(subquery->children.size());
			for (const auto &child : subquery->children)
			{
				clone->children.push_back(
					CloneExpressionWithBindingReplacements(child.get(), replacements));
			}
			return clone;
		}
		default:
			return nullptr;
	}
}

std::unique_ptr<Expression>
SubstituteBindingsWithExprMap(
	const Expression *expr,
	const std::map<BindingKey, const Expression *> &subst_map,
	bool &ok)
{
	if (expr == nullptr)
		return nullptr;

	switch (expr->type)
	{
		case ExpressionType::BOUND_COLUMN_REF: {
			const auto *col = static_cast<const BoundColumnRefExpression *>(expr);
			const auto it = subst_map.find(ToBindingKey(col->binding));
			if (it == subst_map.end())
				return col->Clone();
			if (it->second == nullptr)
			{
				ok = false;
				return nullptr;
			}
			return it->second->Copy();
		}
		case ExpressionType::BOUND_CONSTANT:
		case ExpressionType::BOUND_PARAM:
		case ExpressionType::BOUND_SQL_VALUE:
			return expr->Copy();
		case ExpressionType::BOUND_FUNCTION: {
			const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
			if (fn->winref != 0)
			{
				ok = false;
				return nullptr;
			}
			auto clone = fn->CloneHeader();
			clone->children.reserve(fn->children.size());
			for (const auto &ch : fn->children)
			{
				clone->children.push_back(SubstituteBindingsWithExprMap(ch.get(), subst_map, ok));
				if (!ok)
					return nullptr;
			}
			if (fn->filter_expr)
			{
				clone->filter_expr = SubstituteBindingsWithExprMap(
					fn->filter_expr.get(), subst_map, ok);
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
				clone->children.push_back(SubstituteBindingsWithExprMap(ch.get(), subst_map, ok));
				if (!ok)
					return nullptr;
			}
			if (agg->filter_expr)
			{
				clone->filter_expr = SubstituteBindingsWithExprMap(
					agg->filter_expr.get(), subst_map, ok);
				if (!ok)
					return nullptr;
			}
			clone->order_by.reserve(agg->order_by.size());
			for (const auto &ord : agg->order_by)
			{
				clone->order_by.push_back(AggregateOrderKey{
					SubstituteBindingsWithExprMap(ord.expr.get(), subst_map, ok),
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
				clone->direct_args.push_back(
					SubstituteBindingsWithExprMap(da.get(), subst_map, ok));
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
				clone->children.push_back(SubstituteBindingsWithExprMap(ch.get(), subst_map, ok));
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
				cc.when_expr = SubstituteBindingsWithExprMap(chk.when_expr.get(), subst_map, ok);
				if (!ok)
					return nullptr;
				cc.then_expr = SubstituteBindingsWithExprMap(chk.then_expr.get(), subst_map, ok);
				if (!ok)
					return nullptr;
				clone->case_checks.push_back(std::move(cc));
			}
			if (c->else_expr)
			{
				clone->else_expr = SubstituteBindingsWithExprMap(c->else_expr.get(), subst_map, ok);
				if (!ok)
					return nullptr;
			}
			return clone;
		}
		case ExpressionType::BOUND_CAST: {
			const auto *cast = static_cast<const BoundCastExpression *>(expr);
			auto inner = SubstituteBindingsWithExprMap(cast->child.get(), subst_map, ok);
			if (!ok)
				return nullptr;
			return std::make_unique<BoundCastExpression>(
				std::move(inner), cast->return_type, cast->bound_fn, cast->try_cast);
		}
		default:
			ok = false;
			return nullptr;
	}
}

}  // namespace yaap
