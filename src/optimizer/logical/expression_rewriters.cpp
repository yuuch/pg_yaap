#include "expression_rewriters.hpp"

#include "logical_utils.hpp"

#include "optimizer/logical_operator.hpp"

namespace yaap {

std::unique_ptr<Expression> CloneExpressionWithExpressionReplacements(
    Expression* expression,
    const std::map<std::pair<size_t, size_t>, Expression*>& replacements) {
    if (!expression) {
        return nullptr;
    }

    switch (expression->type) {
        case ExpressionType::BOUND_COLUMN_REF: {
            auto* column = static_cast<BoundColumnRefExpression*>(expression);
            auto key = std::make_pair(column->binding.table_index.index, column->binding.column_index.index);
            auto it = replacements.find(key);
            if (it != replacements.end()) {
                return it->second ? it->second->Copy() : nullptr;
            }
            return column->Clone();
        }
        case ExpressionType::BOUND_CONSTANT: {
            auto* constant = static_cast<BoundConstantExpression*>(expression);
            return constant->Clone();
        }
        case ExpressionType::BOUND_SQL_VALUE:
        case ExpressionType::BOUND_PARAM:
            return expression->Copy();
        case ExpressionType::BOUND_FUNCTION: {
            auto* function = static_cast<BoundFunctionExpression*>(expression);
            auto clone = function->CloneHeader();
            for (auto& child : function->children) {
                clone->children.push_back(CloneExpressionWithExpressionReplacements(child.get(), replacements));
            }
            return clone;
        }
        case ExpressionType::BOUND_AGGREGATE: {
            auto* aggregate = static_cast<BoundAggregateExpression*>(expression);
            auto clone = aggregate->CloneHeader();
            for (auto& child : aggregate->children) {
                clone->children.push_back(CloneExpressionWithExpressionReplacements(child.get(), replacements));
            }
            if (aggregate->filter_expr) {
                clone->filter_expr = CloneExpressionWithExpressionReplacements(
                    aggregate->filter_expr.get(), replacements);
            }
            clone->order_by.reserve(aggregate->order_by.size());
            for (const auto& ok : aggregate->order_by) {
                clone->order_by.push_back(AggregateOrderKey{
                    CloneExpressionWithExpressionReplacements(ok.expr.get(), replacements),
                    ok.ascending,
                    ok.nulls_first,
                    ok.collation_tag});
            }
            for (auto& da : aggregate->direct_args) {
                clone->direct_args.push_back(
                    CloneExpressionWithExpressionReplacements(da.get(), replacements));
            }
            return clone;
        }
        case ExpressionType::BOUND_CONJUNCTION: {
            auto* conjunction = static_cast<BoundConjunctionExpression*>(expression);
            auto clone = std::make_unique<BoundConjunctionExpression>(conjunction->conjunction_kind);
            clone->return_type = conjunction->return_type;
            for (auto& child : conjunction->children) {
                clone->children.push_back(CloneExpressionWithExpressionReplacements(child.get(), replacements));
            }
            return clone;
        }
        case ExpressionType::BOUND_CASE: {
            auto* c = static_cast<BoundCaseExpression*>(expression);
            auto clone = std::make_unique<BoundCaseExpression>(c->return_type);
            clone->case_checks.reserve(c->case_checks.size());
            for (auto& chk : c->case_checks) {
                CaseCheck cc;
                cc.when_expr = CloneExpressionWithExpressionReplacements(chk.when_expr.get(), replacements);
                cc.then_expr = CloneExpressionWithExpressionReplacements(chk.then_expr.get(), replacements);
                clone->case_checks.push_back(std::move(cc));
            }
            clone->else_expr = CloneExpressionWithExpressionReplacements(c->else_expr.get(), replacements);
            return clone;
        }
        case ExpressionType::BOUND_CAST: {
            auto* cast = static_cast<BoundCastExpression*>(expression);
            return std::make_unique<BoundCastExpression>(
                CloneExpressionWithExpressionReplacements(cast->child.get(), replacements),
                cast->return_type,
                cast->bound_fn,
                cast->try_cast);
        }
        case ExpressionType::BOUND_SUBQUERY: {
            auto* subquery = static_cast<BoundSubqueryExpression*>(expression);
            auto clone = std::make_unique<BoundSubqueryExpression>(subquery->sublink_type, subquery->sublink_name);
            clone->subquery_plan = nullptr;
            for (auto& child : subquery->children) {
                clone->children.push_back(CloneExpressionWithExpressionReplacements(child.get(), replacements));
            }
            return clone;
        }
        default:
            return nullptr;
    }
}

} // namespace yaap
