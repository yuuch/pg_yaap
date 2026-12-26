#include "optimizer/planner/decorrelation/decorrelate_dependent_join.hpp"

#include "functions/function_registry.hpp"
#include "optimizer/analysis/binding_analysis.hpp"
#include "optimizer/analysis/expression_properties.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/analysis/output_schema.hpp"
#include "optimizer/logical_operator.hpp"
#include "optimizer/planner/decorrelation/decorrelate_internal.hpp"
#include "optimizer/planner/decorrelation/decorrelate_rewrite_utils.hpp"
#include "optimizer/rewrite/expression_rewriter.hpp"
#include "optimizer/rewrite/filter_rewrite_utils.hpp"
#include "optimizer/statistics/relation_statistics.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <map>

namespace yaap {


namespace decorrelate_detail {

LogicalAggregate* FindTopUngroupedAggregate(LogicalOperator* op,
                                            std::vector<LogicalProjection*>* proj_chain) {
    if (proj_chain) {
        proj_chain->clear();
    }
    LogicalOperator* cur = op;
    while (cur && cur->type == LogicalOperatorType::LOGICAL_PROJECTION && cur->children.size() == 1) {
        if (proj_chain) {
            proj_chain->push_back(static_cast<LogicalProjection*>(cur));
        }
        cur = cur->children[0].get();
    }
    if (cur && cur->type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
        auto* agg = static_cast<LogicalAggregate*>(cur);
        if (agg->groups.empty()) {
            return agg;
        }
    }
    if (proj_chain) {
        proj_chain->clear();
    }
    return nullptr;
}

} // namespace decorrelate_detail


void DecorrelateDependentJoin::WrapZeroOnNullCountExpr(
    std::unique_ptr<Expression>& expr, const std::set<size_t>* table_filter) {
    if (!expr || (zero_on_null_count_bindings_.empty() && empty_group_fallback_bindings_.empty())) {
        return;
    }
    if (table_filter != nullptr && table_filter->empty()) {
        return;
    }
    if (expr->type == ExpressionType::BOUND_COLUMN_REF) {
        auto* cr = static_cast<BoundColumnRefExpression*>(expr.get());
        if (table_filter != nullptr &&
            table_filter->count(cr->binding.table_index.index) == 0) {
            return;
        }
        const std::pair<size_t, size_t> bkey{
            cr->binding.table_index.index, cr->binding.column_index.index};
        auto fb_it = empty_group_fallback_bindings_.find(bkey);
        if (fb_it != empty_group_fallback_bindings_.end() && fb_it->second.empty_expr) {
            const core::LogicalType out_type = expr->return_type.IsValid()
                ? expr->return_type
                : fb_it->second.empty_expr->return_type;
            auto marker_ref = std::make_unique<BoundColumnRefExpression>(
                ColumnBinding{TableIndex{fb_it->second.marker_table},
                              ProjectionIndex{fb_it->second.marker_col}},
                "subquery",
                "__yaap_empty_agg_marker",
                core::LogicalType::Integer());
            auto is_null_fn = core::FunctionRegistry::Instance().MakeNativeBoundFunction(
                core::NativeKernelId::kIsNull,
                "is_null",
                {core::LogicalType::Integer()},
                core::LogicalType::Boolean());
            auto when_cond = std::make_unique<BoundFunctionExpression>(
                "is_null", std::move(is_null_fn), core::LogicalType::Boolean());
            when_cond->children.push_back(std::move(marker_ref));

            auto case_expr = std::make_unique<BoundCaseExpression>(out_type);
            CaseCheck chk;
            chk.when_expr = std::move(when_cond);
            chk.then_expr = fb_it->second.empty_expr->Copy();
            case_expr->case_checks.push_back(std::move(chk));
            case_expr->else_expr = std::move(expr);
            expr = std::move(case_expr);
            return;
        }
        if (zero_on_null_count_bindings_.count(bkey)) {
            const core::LogicalType count_type = expr->return_type.IsValid()
                ? expr->return_type
                : core::LogicalType::Bigint();
            auto coalesce = std::make_unique<BoundFunctionExpression>(
                "coalesce",
                core::FunctionRegistry::Instance().MakeNativeBoundFunction(
                    core::NativeKernelId::kCoalesce,
                    "coalesce",
                    {count_type, count_type},
                    count_type),
                count_type);
            coalesce->children.push_back(std::move(expr));
            coalesce->children.push_back(
                std::make_unique<BoundConstantExpression>(core::Value::Zero(count_type)));
            expr = std::move(coalesce);
        }
        return;
    }
    switch (expr->type) {
        case ExpressionType::BOUND_FUNCTION: {
            auto* fn = static_cast<BoundFunctionExpression*>(expr.get());
            size_t start_idx = 0;
            auto is_const_zero = [](const Expression* e) -> bool {
                if (!e || e->type != ExpressionType::BOUND_CONSTANT) {
                    return false;
                }
                const auto* c = static_cast<const BoundConstantExpression*>(e);
                if (c->val.IsNull() ||
                    !(c->val.type().IsIntegral() || c->val.type().id == core::LogicalTypeId::DECIMAL)) {
                    return false;
                }
                if (c->val.HasInt64()) {
                    return c->val.GetInt64() == 0;
                }
                if (c->val.HasInt128()) {
                    return c->val.GetInt128() == core::WideIntFromInt64(0);
                }
                return false;
            };
            if (fn->function_name == "coalesce" && fn->children.size() == 2 &&
                fn->children[0] &&
                fn->children[0]->type == ExpressionType::BOUND_COLUMN_REF &&
                is_const_zero(fn->children[1].get())) {
                const auto* cr0 = static_cast<const BoundColumnRefExpression*>(fn->children[0].get());
                const std::pair<size_t, size_t> key0{
                    cr0->binding.table_index.index, cr0->binding.column_index.index};
                if (zero_on_null_count_bindings_.count(key0) > 0) {
                    start_idx = 1;
                }
            }
            for (size_t i = start_idx; i < fn->children.size(); ++i) {
                WrapZeroOnNullCountExpr(fn->children[i], table_filter);
            }
            break;
        }
        case ExpressionType::BOUND_AGGREGATE: {
            auto* agg = static_cast<BoundAggregateExpression*>(expr.get());
            for (auto& ch : agg->children) {
                WrapZeroOnNullCountExpr(ch, table_filter);
            }
            if (agg->filter_expr) {
                WrapZeroOnNullCountExpr(agg->filter_expr, table_filter);
            }
            for (auto& ok : agg->order_by) {
                WrapZeroOnNullCountExpr(ok.expr, table_filter);
            }
            for (auto& da : agg->direct_args) {
                WrapZeroOnNullCountExpr(da, table_filter);
            }
            break;
        }
        case ExpressionType::BOUND_CONJUNCTION: {
            auto* conj = static_cast<BoundConjunctionExpression*>(expr.get());
            for (auto& ch : conj->children) {
                WrapZeroOnNullCountExpr(ch, table_filter);
            }
            break;
        }
        case ExpressionType::BOUND_CASE: {
            auto* c = static_cast<BoundCaseExpression*>(expr.get());
            bool skip_else = false;
            if (c->case_checks.size() == 1 && c->else_expr &&
                c->else_expr->type == ExpressionType::BOUND_COLUMN_REF) {
                const auto* else_cr = static_cast<const BoundColumnRefExpression*>(c->else_expr.get());
                const std::pair<size_t, size_t> else_key{
                    else_cr->binding.table_index.index, else_cr->binding.column_index.index};
                auto fb_it = empty_group_fallback_bindings_.find(else_key);
                if (fb_it != empty_group_fallback_bindings_.end() &&
                    c->case_checks[0].when_expr &&
                    c->case_checks[0].when_expr->type == ExpressionType::BOUND_FUNCTION) {
                    const auto* wfn = static_cast<const BoundFunctionExpression*>(
                        c->case_checks[0].when_expr.get());
                    if (wfn->function_name == "is_null" && wfn->children.size() == 1 &&
                        wfn->children[0] &&
                        wfn->children[0]->type == ExpressionType::BOUND_COLUMN_REF) {
                        const auto* m_cr = static_cast<const BoundColumnRefExpression*>(
                            wfn->children[0].get());
                        if (m_cr->binding.table_index.index == fb_it->second.marker_table &&
                            m_cr->binding.column_index.index == fb_it->second.marker_col) {
                            skip_else = true;
                        }
                    }
                }
            }
            for (auto& chk : c->case_checks) {
                WrapZeroOnNullCountExpr(chk.when_expr, table_filter);
                WrapZeroOnNullCountExpr(chk.then_expr, table_filter);
            }
            if (c->else_expr && !skip_else) {
                WrapZeroOnNullCountExpr(c->else_expr, table_filter);
            }
            break;
        }
        case ExpressionType::BOUND_CAST: {
            auto* cast = static_cast<BoundCastExpression*>(expr.get());
            WrapZeroOnNullCountExpr(cast->child, table_filter);
            break;
        }
        default:
            break;
    }
}

void DecorrelateDependentJoin::WrapZeroOnNullCountBindings(
    LogicalOperator* op, const std::set<size_t>* table_filter) {
    if (!op || (zero_on_null_count_bindings_.empty() && empty_group_fallback_bindings_.empty())) {
        return;
    }
    if (table_filter != nullptr && table_filter->empty()) {
        return;
    }

    switch (op->type) {
        case LogicalOperatorType::LOGICAL_GET: {
            auto* get = static_cast<LogicalGet*>(op);
            for (auto& e : get->filters) WrapZeroOnNullCountExpr(e, table_filter);
            break;
        }
        case LogicalOperatorType::LOGICAL_VALUES: {
            auto* vals = static_cast<LogicalValues*>(op);
            for (auto& row : vals->rows) {
                for (auto& e : row) WrapZeroOnNullCountExpr(e, table_filter);
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_LIMIT: {
            auto* lim = static_cast<LogicalLimit*>(op);
            if (lim->limit_count) WrapZeroOnNullCountExpr(lim->limit_count, table_filter);
            if (lim->limit_offset) WrapZeroOnNullCountExpr(lim->limit_offset, table_filter);
            break;
        }
        case LogicalOperatorType::LOGICAL_PROJECTION: {
            auto* proj = static_cast<LogicalProjection*>(op);
            for (auto& e : proj->expressions) WrapZeroOnNullCountExpr(e, table_filter);
            break;
        }
        case LogicalOperatorType::LOGICAL_FILTER: {
            auto* flt = static_cast<LogicalFilter*>(op);
            for (auto& e : flt->expressions) WrapZeroOnNullCountExpr(e, table_filter);
            break;
        }
        case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
            auto* agg = static_cast<LogicalAggregate*>(op);
            for (auto& e : agg->groups) WrapZeroOnNullCountExpr(e, table_filter);
            for (auto& e : agg->expressions) WrapZeroOnNullCountExpr(e, table_filter);
            break;
        }
        case LogicalOperatorType::LOGICAL_ORDER: {
            auto* ord = static_cast<LogicalOrder*>(op);
            for (auto& o : ord->orders) WrapZeroOnNullCountExpr(o.expression, table_filter);
            break;
        }
        case LogicalOperatorType::LOGICAL_WINDOW: {
            auto* win = static_cast<LogicalWindow*>(op);
            for (auto& e : win->partitions) WrapZeroOnNullCountExpr(e, table_filter);
            for (auto& o : win->orders) WrapZeroOnNullCountExpr(o.expression, table_filter);
            for (auto& w : win->window_exprs) {
                for (auto& a : w.args) WrapZeroOnNullCountExpr(a, table_filter);
                if (w.filter_expr) WrapZeroOnNullCountExpr(w.filter_expr, table_filter);
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_DISTINCT: {
            auto* dist = static_cast<LogicalDistinct*>(op);
            for (auto& e : dist->expressions) WrapZeroOnNullCountExpr(e, table_filter);
            break;
        }
        case LogicalOperatorType::LOGICAL_EXPAND_ROWS: {
            auto* expand = static_cast<LogicalExpandRows*>(op);
            if (expand->repeat_count) WrapZeroOnNullCountExpr(expand->repeat_count, table_filter);
            break;
        }
        case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
            auto* j = static_cast<LogicalComparisonJoin*>(op);
            auto* dj = static_cast<LogicalDependentJoin*>(op);
            if (!j->dependent && !dj->correlated_columns.empty()) {
                break;
            }
            for (auto& e : j->conditions) WrapZeroOnNullCountExpr(e, table_filter);
            break;
        }
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
        case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN: {
            auto* j = static_cast<LogicalComparisonJoin*>(op);
            for (auto& e : j->conditions) WrapZeroOnNullCountExpr(e, table_filter);
            break;
        }
        default:
            break;
    }
}

void DecorrelateDependentJoin::WrapSubtreeZeroOnNullCountBindings(
    LogicalOperator* op, const std::set<size_t>* table_filter) {
    if (!op || (zero_on_null_count_bindings_.empty() && empty_group_fallback_bindings_.empty())) {
        return;
    }
    if (table_filter != nullptr && table_filter->empty()) {
        return;
    }
    WrapZeroOnNullCountBindings(op, table_filter);
    for (auto& child : op->children) {
        WrapSubtreeZeroOnNullCountBindings(child.get(), table_filter);
    }
}

} // namespace yaap
