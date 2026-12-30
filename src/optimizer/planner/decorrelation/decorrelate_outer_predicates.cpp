#include "optimizer/planner/decorrelation/decorrelate_dependent_join.hpp"

#include "functions/function_registry.hpp"
#include "optimizer/analysis/binding_analysis.hpp"
#include "optimizer/analysis/expression_identity.hpp"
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

void VisitColumnRefsInExpression(Expression* expr, const std::function<void(BoundColumnRefExpression*)>& fn) {
    if (!expr) {
        return;
    }
    switch (expr->type) {
        case ExpressionType::BOUND_COLUMN_REF:
            fn(static_cast<BoundColumnRefExpression*>(expr));
            return;
        case ExpressionType::BOUND_FUNCTION: {
            auto* f = static_cast<BoundFunctionExpression*>(expr);
            for (auto& ch : f->children) {
                VisitColumnRefsInExpression(ch.get(), fn);
            }
            VisitColumnRefsInExpression(f->filter_expr.get(), fn);
            return;
        }
        case ExpressionType::BOUND_AGGREGATE: {
            auto* agg = static_cast<BoundAggregateExpression*>(expr);
            for (auto& ch : agg->children) {
                VisitColumnRefsInExpression(ch.get(), fn);
            }
            VisitColumnRefsInExpression(agg->filter_expr.get(), fn);
            for (auto& ok : agg->order_by) {
                VisitColumnRefsInExpression(ok.expr.get(), fn);
            }
            for (auto& da : agg->direct_args) {
                VisitColumnRefsInExpression(da.get(), fn);
            }
            return;
        }
        case ExpressionType::BOUND_CONJUNCTION:
            for (auto& ch : static_cast<BoundConjunctionExpression*>(expr)->children) {
                VisitColumnRefsInExpression(ch.get(), fn);
            }
            return;
        case ExpressionType::BOUND_CASE: {
            auto* c = static_cast<BoundCaseExpression*>(expr);
            for (auto& chk : c->case_checks) {
                VisitColumnRefsInExpression(chk.when_expr.get(), fn);
                VisitColumnRefsInExpression(chk.then_expr.get(), fn);
            }
            VisitColumnRefsInExpression(c->else_expr.get(), fn);
            return;
        }
        case ExpressionType::BOUND_CAST:
            VisitColumnRefsInExpression(static_cast<BoundCastExpression*>(expr)->child.get(), fn);
            return;
        case ExpressionType::BOUND_SUBQUERY:
            for (auto& ch : static_cast<BoundSubqueryExpression*>(expr)->children) {
                VisitColumnRefsInExpression(ch.get(), fn);
            }
            return;
        default:
            return;
    }
}

bool IsPureOuterOnlyExpr(const Expression* expr, const std::set<size_t>& outer_tables) {
    return expr &&
           !outer_tables.empty() &&
           ExpressionReferencesAnyAllowedTable(expr, outer_tables) &&
           ExpressionReferencesOnlyAllowedTables(expr, outer_tables);
}

namespace {

void VisitOperatorDirectExpressions(LogicalOperator* op,
                                    const std::function<void(Expression*)>& visit_expr) {
    if (!op) {
        return;
    }
    switch (op->type) {
        case LogicalOperatorType::LOGICAL_GET:
            for (auto& e : static_cast<LogicalGet*>(op)->filters) {
                visit_expr(e.get());
            }
            break;
        case LogicalOperatorType::LOGICAL_FILTER:
            for (auto& e : static_cast<LogicalFilter*>(op)->expressions) {
                visit_expr(e.get());
            }
            break;
        case LogicalOperatorType::LOGICAL_PROJECTION:
            for (auto& e : static_cast<LogicalProjection*>(op)->expressions) {
                visit_expr(e.get());
            }
            break;
        case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
            auto* agg = static_cast<LogicalAggregate*>(op);
            for (auto& e : agg->groups) {
                visit_expr(e.get());
            }
            for (auto& e : agg->expressions) {
                visit_expr(e.get());
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_DISTINCT:
            for (auto& e : static_cast<LogicalDistinct*>(op)->expressions) {
                visit_expr(e.get());
            }
            break;
        case LogicalOperatorType::LOGICAL_ORDER:
            for (auto& o : static_cast<LogicalOrder*>(op)->orders) {
                visit_expr(o.expression.get());
            }
            break;
        case LogicalOperatorType::LOGICAL_WINDOW: {
            auto* w = static_cast<LogicalWindow*>(op);
            for (auto& p : w->partitions) {
                visit_expr(p.get());
            }
            for (auto& o : w->orders) {
                visit_expr(o.expression.get());
            }
            for (auto& we : w->window_exprs) {
                for (auto& a : we.args) {
                    visit_expr(a.get());
                }
                visit_expr(we.filter_expr.get());
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_LIMIT: {
            auto* lim = static_cast<LogicalLimit*>(op);
            visit_expr(lim->limit_count.get());
            visit_expr(lim->limit_offset.get());
            break;
        }
        case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
            visit_expr(static_cast<LogicalExpandRows*>(op)->repeat_count.get());
            break;
        case LogicalOperatorType::LOGICAL_VALUES:
            for (auto& row : static_cast<LogicalValues*>(op)->rows) {
                for (auto& e : row) {
                    visit_expr(e.get());
                }
            }
            break;
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
            for (auto& e : static_cast<LogicalComparisonJoin*>(op)->conditions) {
                visit_expr(e.get());
            }
            break;
        default:
            break;
    }
}

void VisitSubtreeColumnRefsAndBindings(
    LogicalOperator* op,
    const std::function<void(BoundColumnRefExpression*)>& ref_fn,
    const std::function<void(ColumnBinding&)>& extra_binding_fn) {
    if (!op) {
        return;
    }
    VisitOperatorDirectExpressions(op, [&](Expression* expr) {
        VisitColumnRefsInExpression(expr, ref_fn);
    });
    if (extra_binding_fn) {
        if (op->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
            for (auto& b : static_cast<LogicalComparisonJoin*>(op)->correlated_columns) {
                extra_binding_fn(b);
            }
        } else if (op->type == LogicalOperatorType::LOGICAL_DELIM_GET) {
            for (auto& b : static_cast<LogicalDelimGet*>(op)->outer_bindings) {
                extra_binding_fn(b);
            }
        }
    }
    for (auto& child : op->children) {
        VisitSubtreeColumnRefsAndBindings(child.get(), ref_fn, extra_binding_fn);
    }
}

bool ExprConjunctsArePureOuterOrUncorr(const Expression* expr,
                                       const std::set<size_t>& outer_tables,
                                       bool ancestor_has_throwing_inner,
                                       bool& out_has_throwing_uncorr) {
    if (!expr) {
        return true;
    }
    if (expr->type == ExpressionType::BOUND_CONJUNCTION) {
        const auto* conj = static_cast<const BoundConjunctionExpression*>(expr);
        if (conj->conjunction_kind == ConjunctionKind::AND) {
            for (const auto& ch : conj->children) {
                if (!ExprConjunctsArePureOuterOrUncorr(
                        ch.get(), outer_tables, ancestor_has_throwing_inner, out_has_throwing_uncorr)) {
                    return false;
                }
            }
            return true;
        }
    }
    if (ExpressionReferencesAnyAllowedTable(expr, outer_tables)) {
        return !ancestor_has_throwing_inner && IsPureOuterOnlyExpr(expr, outer_tables);
    }
    if (!IsGuaranteedNonThrowingOptimizerExpr(expr)) {
        out_has_throwing_uncorr = true;
    }
    return true;
}


bool IsConstTrueFilterExpr(const Expression* e) noexcept {
    bool bval = false;
    return TryGetBoolConstantValue(e, bval) && bval;
}


} // namespace

bool CanExtractPureOuterPredicatesFromSubtree(const LogicalOperator* op,
                                              const std::set<size_t>& outer_tables,
                                              bool ancestor_has_throwing_inner) {
    if (!op) {
        return true;
    }
    if (!SubtreeReferencesAnyTable(op, outer_tables)) {
        return true;
    }
    switch (op->type) {
        case LogicalOperatorType::LOGICAL_GET: {
            const auto* get = static_cast<const LogicalGet*>(op);
            bool dummy_throw = false;
            for (const auto& f : get->filters) {
                if (!ExprConjunctsArePureOuterOrUncorr(
                        f.get(), outer_tables, ancestor_has_throwing_inner, dummy_throw)) {
                    return false;
                }
            }
            return true;
        }
        case LogicalOperatorType::LOGICAL_FILTER: {
            const auto* flt = static_cast<const LogicalFilter*>(op);
            if (flt->children.size() != 1) {
                return false;
            }
            bool local_throw = false;
            for (const auto& e : flt->expressions) {
                if (!ExprConjunctsArePureOuterOrUncorr(
                        e.get(), outer_tables, ancestor_has_throwing_inner, local_throw)) {
                    return false;
                }
            }
            return CanExtractPureOuterPredicatesFromSubtree(
                flt->children[0].get(), outer_tables, ancestor_has_throwing_inner || local_throw);
        }
        case LogicalOperatorType::LOGICAL_PROJECTION: {
            const auto* proj = static_cast<const LogicalProjection*>(op);
            if (proj->children.size() != 1) {
                return false;
            }
            bool local_throw = false;
            for (const auto& e : proj->expressions) {
                if (ExpressionReferencesAnyAllowedTable(e.get(), outer_tables)) {
                    return false;
                }
                if (e && !IsGuaranteedNonThrowingOptimizerExpr(e.get())) {
                    local_throw = true;
                }
            }
            return CanExtractPureOuterPredicatesFromSubtree(
                proj->children[0].get(), outer_tables, ancestor_has_throwing_inner || local_throw);
        }
        case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
            return op->children.size() == 2 &&
                   CanExtractPureOuterPredicatesFromSubtree(
                       op->children[0].get(), outer_tables, ancestor_has_throwing_inner) &&
                   CanExtractPureOuterPredicatesFromSubtree(
                       op->children[1].get(), outer_tables, ancestor_has_throwing_inner);
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN: {
            const auto* join = static_cast<const LogicalComparisonJoin*>(op);
            if (join->IsCorrelated() || join->children.size() != 2) {
                return false;
            }
            if (join->join_type == JOIN_SINGLE) {
                if (!join->conditions.empty() ||
                    SubtreeReferencesAnyTable(join->children[1].get(), outer_tables) ||
                    !IsSubplanProvablyAtMostOneRow(join->children[1].get()) ||
                    !IsSubplanGuaranteedNonThrowing(join->children[1].get(), true)) {
                    return false;
                }
                return CanExtractPureOuterPredicatesFromSubtree(
                    join->children[0].get(), outer_tables, ancestor_has_throwing_inner);
            }
            if (join->join_type != JOIN_INNER) {
                return false;
            }
            bool local_throw = false;
            for (const auto& c : join->conditions) {
                if (!ExprConjunctsArePureOuterOrUncorr(
                        c.get(), outer_tables, ancestor_has_throwing_inner, local_throw)) {
                    return false;
                }
            }
            return CanExtractPureOuterPredicatesFromSubtree(
                       join->children[0].get(), outer_tables, ancestor_has_throwing_inner || local_throw) &&
                   CanExtractPureOuterPredicatesFromSubtree(
                       join->children[1].get(), outer_tables, ancestor_has_throwing_inner || local_throw);
        }
        default:
            return false;
    }
}

void ExtractPureOuterPredicatesFromSubtree(std::unique_ptr<LogicalOperator>& op,
                                           const std::set<size_t>& outer_tables,
                                           std::vector<std::unique_ptr<Expression>>& extracted) {
    if (!op || !SubtreeReferencesAnyTable(op.get(), outer_tables)) {
        return;
    }
    auto partition_list = [&](std::vector<std::unique_ptr<Expression>>& exprs) {
        SplitConjunctionList(exprs);
        std::vector<std::unique_ptr<Expression>> kept;
        kept.reserve(exprs.size());
        for (auto& e : exprs) {
            if (IsPureOuterOnlyExpr(e.get(), outer_tables)) {
                extracted.push_back(std::move(e));
            } else {
                kept.push_back(std::move(e));
            }
        }
        exprs = std::move(kept);
    };
    switch (op->type) {
        case LogicalOperatorType::LOGICAL_GET:
            partition_list(static_cast<LogicalGet*>(op.get())->filters);
            return;
        case LogicalOperatorType::LOGICAL_FILTER: {
            auto* flt = static_cast<LogicalFilter*>(op.get());
            partition_list(flt->expressions);
            if (!flt->children.empty()) {
                ExtractPureOuterPredicatesFromSubtree(flt->children[0], outer_tables, extracted);
            }
            if (flt->expressions.empty() && flt->children.size() == 1) {
                op = std::move(flt->children[0]);
            }
            return;
        }
        case LogicalOperatorType::LOGICAL_PROJECTION:
            if (!op->children.empty()) {
                ExtractPureOuterPredicatesFromSubtree(op->children[0], outer_tables, extracted);
            }
            return;
        case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
            for (auto& ch : op->children) {
                ExtractPureOuterPredicatesFromSubtree(ch, outer_tables, extracted);
            }
            return;
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN: {
            auto* join = static_cast<LogicalComparisonJoin*>(op.get());
            if (join->IsCorrelated()) {
                return;
            }
            if (join->join_type == JOIN_SINGLE) {
                if (!join->children.empty()) {
                    ExtractPureOuterPredicatesFromSubtree(join->children[0], outer_tables, extracted);
                }
                return;
            }
            partition_list(join->conditions);
            for (auto& ch : join->children) {
                ExtractPureOuterPredicatesFromSubtree(ch, outer_tables, extracted);
            }
            if (join->join_type == JOIN_INNER && join->conditions.empty() && join->children.size() == 2) {
                auto cp = std::make_unique<LogicalCrossProduct>();
                cp->estimated_cardinality = SaturatingCardinalityMul(
                    std::max<size_t>(1, join->children[0]->estimated_cardinality),
                    std::max<size_t>(1, join->children[1]->estimated_cardinality));
                cp->children.push_back(std::move(join->children[0]));
                cp->children.push_back(std::move(join->children[1]));
                op = std::move(cp);
            }
            return;
        }
        default:
            return;
    }
}


namespace {

bool MatchGuardedInnerCase(const Expression* expr,
                           const std::set<size_t>& outer_tables,
                           const Expression*& out_guard) {
    if (!expr || expr->type != ExpressionType::BOUND_CASE) {
        return false;
    }
    const auto* c = static_cast<const BoundCaseExpression*>(expr);
    if (c->case_checks.size() != 1 || !c->else_expr) {
        return false;
    }
    bool else_val = true;
    if (!TryGetBoolConstantValue(c->else_expr.get(), else_val) || else_val) {
        return false;
    }
    const Expression* when_e = c->case_checks[0].when_expr.get();
    const Expression* then_e = c->case_checks[0].then_expr.get();
    if (!when_e || !then_e) {
        return false;
    }
    if (!ExpressionReferencesAnyAllowedTable(when_e, outer_tables) ||
        !IsPureOuterOnlyExpr(when_e, outer_tables) ||
        !IsGuaranteedNonThrowingOptimizerExpr(when_e)) {
        return false;
    }
    if (ExpressionReferencesAnyAllowedTable(then_e, outer_tables)) {
        return false;
    }
    out_guard = when_e;
    return true;
}

void PushUniqueGuardExpr(std::vector<std::unique_ptr<Expression>>& out,
                         std::unique_ptr<Expression> expr) {
    if (!expr) {
        return;
    }
    for (const auto& existing : out) {
        if (ExpressionsSemanticallyEqual(existing.get(), expr.get())) {
            return;
        }
    }
    out.push_back(std::move(expr));
}

} // namespace

bool CanUnwrapGuardedOuterPredicates(const LogicalOperator* op,
                                     const std::set<size_t>& outer_tables,
                                     bool& saw_guarded_case,
                                     bool& saw_outer_guard) {
    if (!op) {
        return true;
    }
    auto check_expr = [&](auto&& self, const Expression* e) -> bool {
        if (!e) {
            return true;
        }
        if (!ExpressionReferencesAnyAllowedTable(e, outer_tables)) {
            return true;
        }
        if (e->type == ExpressionType::BOUND_CONJUNCTION &&
            static_cast<const BoundConjunctionExpression*>(e)->conjunction_kind == ConjunctionKind::AND) {
            for (const auto& ch : static_cast<const BoundConjunctionExpression*>(e)->children) {
                if (!self(self, ch.get())) {
                    return false;
                }
            }
            return true;
        }
        const Expression* g = nullptr;
        if (IsPureOuterOnlyExpr(e, outer_tables) &&
            IsGuaranteedNonThrowingOptimizerExpr(e)) {
            saw_outer_guard = true;
            return true;
        }
        if (MatchGuardedInnerCase(e, outer_tables, g)) {
            saw_guarded_case = true;
            saw_outer_guard = true;
            return true;
        }
        return false;
    };
    auto check_list = [&](const std::vector<std::unique_ptr<Expression>>& exprs) -> bool {
        for (const auto& e : exprs) {
            if (!check_expr(check_expr, e.get())) {
                return false;
            }
        }
        return true;
    };
    switch (op->type) {
        case LogicalOperatorType::LOGICAL_GET:
            return check_list(static_cast<const LogicalGet*>(op)->filters);
        case LogicalOperatorType::LOGICAL_FILTER: {
            const auto* flt = static_cast<const LogicalFilter*>(op);
            return flt->children.size() == 1 &&
                   check_list(flt->expressions) &&
                   CanUnwrapGuardedOuterPredicates(
                       flt->children[0].get(), outer_tables, saw_guarded_case, saw_outer_guard);
        }
        case LogicalOperatorType::LOGICAL_PROJECTION: {
            const auto* proj = static_cast<const LogicalProjection*>(op);
            if (proj->children.size() != 1) {
                return false;
            }
            for (const auto& e : proj->expressions) {
                if (ExpressionReferencesAnyAllowedTable(e.get(), outer_tables)) {
                    return false;
                }
            }
            return CanUnwrapGuardedOuterPredicates(
                proj->children[0].get(), outer_tables, saw_guarded_case, saw_outer_guard);
        }
        case LogicalOperatorType::LOGICAL_LIMIT: {
            const auto* lim = static_cast<const LogicalLimit*>(op);
            if (lim->children.size() != 1) {
                return false;
            }
            if (ExpressionReferencesAnyAllowedTable(lim->limit_count.get(), outer_tables) ||
                ExpressionReferencesAnyAllowedTable(lim->limit_offset.get(), outer_tables)) {
                return false;
            }
            if (!IsGuaranteedNonThrowingOptimizerExpr(lim->limit_count.get()) ||
                !IsGuaranteedNonThrowingOptimizerExpr(lim->limit_offset.get())) {
                return false;
            }
            return CanUnwrapGuardedOuterPredicates(
                lim->children[0].get(), outer_tables, saw_guarded_case, saw_outer_guard);
        }
        case LogicalOperatorType::LOGICAL_WINDOW: {
            const auto* win = static_cast<const LogicalWindow*>(op);
            if (win->children.size() != 1) {
                return false;
            }
            for (const auto& p : win->partitions) {
                if (ExpressionReferencesAnyAllowedTable(p.get(), outer_tables)) {
                    return false;
                }
            }
            for (const auto& o : win->orders) {
                if (ExpressionReferencesAnyAllowedTable(o.expression.get(), outer_tables)) {
                    return false;
                }
            }
            for (const auto& w : win->window_exprs) {
                for (const auto& a : w.args) {
                    if (ExpressionReferencesAnyAllowedTable(a.get(), outer_tables)) {
                        return false;
                    }
                }
                if (ExpressionReferencesAnyAllowedTable(w.filter_expr.get(), outer_tables)) {
                    return false;
                }
            }
            return CanUnwrapGuardedOuterPredicates(
                win->children[0].get(), outer_tables, saw_guarded_case, saw_outer_guard);
        }
        case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
            return op->children.size() == 2 &&
                   CanUnwrapGuardedOuterPredicates(
                       op->children[0].get(), outer_tables, saw_guarded_case, saw_outer_guard) &&
                   CanUnwrapGuardedOuterPredicates(
                       op->children[1].get(), outer_tables, saw_guarded_case, saw_outer_guard);
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN: {
            const auto* join = static_cast<const LogicalComparisonJoin*>(op);
            if ((join->join_type != JOIN_INNER && join->join_type != JOIN_SEMI) ||
                join->null_aware_mark ||
                join->children.size() != 2) {
                return false;
            }
            for (const auto& cb : join->correlated_columns) {
                if (outer_tables.count(cb.table_index.index) > 0) {
                    return false;
                }
            }
            return check_list(join->conditions) &&
                   CanUnwrapGuardedOuterPredicates(
                       join->children[0].get(), outer_tables, saw_guarded_case, saw_outer_guard) &&
                   CanUnwrapGuardedOuterPredicates(
                       join->children[1].get(), outer_tables, saw_guarded_case, saw_outer_guard);
        }
        default:
            return !SubtreeReferencesAnyTable(op, outer_tables);
    }
}

void UnwrapGuardedOuterPredicates(std::unique_ptr<LogicalOperator>& op,
                                  const std::set<size_t>& outer_tables,
                                  std::vector<std::unique_ptr<Expression>>& extracted) {
    if (!op || !SubtreeReferencesAnyTable(op.get(), outer_tables)) {
        return;
    }
    auto rewrite_list = [&](std::vector<std::unique_ptr<Expression>>& exprs) {
        SplitConjunctionList(exprs);
        std::vector<std::unique_ptr<Expression>> kept;
        kept.reserve(exprs.size());
        for (auto& e : exprs) {
            if (!e || !ExpressionReferencesAnyAllowedTable(e.get(), outer_tables)) {
                kept.push_back(std::move(e));
                continue;
            }
            if (IsPureOuterOnlyExpr(e.get(), outer_tables)) {
                PushUniqueGuardExpr(extracted, std::move(e));
                continue;
            }
            const Expression* g = nullptr;
            if (MatchGuardedInnerCase(e.get(), outer_tables, g)) {
                auto* c = static_cast<BoundCaseExpression*>(e.get());
                PushUniqueGuardExpr(extracted, std::move(c->case_checks[0].when_expr));
                kept.push_back(std::move(c->case_checks[0].then_expr));
                continue;
            }
            kept.push_back(std::move(e));
        }
        exprs = std::move(kept);
    };
    switch (op->type) {
        case LogicalOperatorType::LOGICAL_GET:
            rewrite_list(static_cast<LogicalGet*>(op.get())->filters);
            return;
        case LogicalOperatorType::LOGICAL_FILTER: {
            auto* flt = static_cast<LogicalFilter*>(op.get());
            rewrite_list(flt->expressions);
            if (!flt->children.empty()) {
                UnwrapGuardedOuterPredicates(flt->children[0], outer_tables, extracted);
            }
            if (flt->expressions.empty() && flt->children.size() == 1) {
                op = std::move(flt->children[0]);
            }
            return;
        }
        case LogicalOperatorType::LOGICAL_PROJECTION:
        case LogicalOperatorType::LOGICAL_LIMIT:
        case LogicalOperatorType::LOGICAL_WINDOW:
        case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
            for (auto& ch : op->children) {
                UnwrapGuardedOuterPredicates(ch, outer_tables, extracted);
            }
            return;
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN: {
            auto* join = static_cast<LogicalComparisonJoin*>(op.get());
            if ((join->join_type != JOIN_INNER && join->join_type != JOIN_SEMI) ||
                join->null_aware_mark) {
                return;
            }
            for (const auto& cb : join->correlated_columns) {
                if (outer_tables.count(cb.table_index.index) > 0) {
                    return;
                }
            }
            rewrite_list(join->conditions);
            for (auto& ch : join->children) {
                UnwrapGuardedOuterPredicates(ch, outer_tables, extracted);
            }
            if (join->join_type == JOIN_INNER && !join->IsCorrelated() &&
                join->conditions.empty() && join->children.size() == 2) {
                auto cp = std::make_unique<LogicalCrossProduct>();
                cp->estimated_cardinality = SaturatingCardinalityMul(
                    std::max<size_t>(1, join->children[0]->estimated_cardinality),
                    std::max<size_t>(1, join->children[1]->estimated_cardinality));
                cp->children.push_back(std::move(join->children[0]));
                cp->children.push_back(std::move(join->children[1]));
                op = std::move(cp);
            }
            return;
        }
        default:
            return;
    }
}

void CapUncorrelatedCrossArmsUnderLimit(std::unique_ptr<LogicalOperator>& op, int64_t limit_val) {
    if (!op || limit_val <= 0) {
        return;
    }
    LogicalOperator* cur = op.get();
    std::unique_ptr<LogicalOperator>* slot = &op;
    while (cur) {
        if (cur->type == LogicalOperatorType::LOGICAL_PROJECTION && cur->children.size() == 1) {
            bool all_safe = true;
            for (const auto& e : static_cast<LogicalProjection*>(cur)->expressions) {
                if (e && !IsGuaranteedNonThrowingOptimizerExpr(e.get())) {
                    all_safe = false;
                    break;
                }
            }
            if (!all_safe) {
                return;
            }
            slot = &cur->children[0];
            cur = slot->get();
            continue;
        }
        if (cur->type == LogicalOperatorType::LOGICAL_FILTER && cur->children.size() == 1) {
            bool all_true = true;
            for (const auto& e : static_cast<LogicalFilter*>(cur)->expressions) {
                if (!IsConstTrueFilterExpr(e.get())) {
                    all_true = false;
                    break;
                }
            }
            if (!all_true) {
                return;
            }
            slot = &cur->children[0];
            cur = slot->get();
            continue;
        }
        break;
    }
    if (!cur || cur->type != LogicalOperatorType::LOGICAL_CROSS_PRODUCT ||
        cur->children.size() != 2 || !cur->children[0] || !cur->children[1]) {
        return;
    }
    if (!IsSubplanGuaranteedNonThrowing(cur->children[0].get(), false, true) ||
        !IsSubplanGuaranteedNonThrowing(cur->children[1].get(), false, true)) {
        return;
    }
    const size_t cap = static_cast<size_t>(limit_val);
    for (size_t s = 0; s < 2; ++s) {
        auto& arm = cur->children[s];
        if (arm->type == LogicalOperatorType::LOGICAL_LIMIT ||
            arm->estimated_cardinality <= cap) {
            continue;
        }
        auto arm_lim = std::make_unique<LogicalLimit>();
        arm_lim->limit_count = std::make_unique<BoundConstantExpression>(core::Value::Bigint(limit_val));
        arm_lim->estimated_cardinality = std::min(arm->estimated_cardinality, cap);
        arm_lim->children.push_back(std::move(arm));
        arm = std::move(arm_lim);
    }
    cur->estimated_cardinality = SaturatingCardinalityMul(
        cur->children[0]->estimated_cardinality,
        cur->children[1]->estimated_cardinality);
    (void)slot;
}


bool HasNestedDependentJoinWithExternalCorrelation(const LogicalOperator* op,
                                                  const std::set<size_t>& outer_tables) {
    if (!op || outer_tables.empty()) {
        return false;
    }
    if (op->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
        static_cast<const LogicalComparisonJoin*>(op)->IsDependent()) {
        if (SubtreeReferencesAnyTable(op, outer_tables)) {
            return true;
        }
    }
    for (const auto& child : op->children) {
        if (HasNestedDependentJoinWithExternalCorrelation(child.get(), outer_tables)) {
            return true;
        }
    }
    return false;
}


void CollectOuterColumnDescriptors(const LogicalOperator* op,
                                   const std::set<size_t>& outer_tables,
                                   std::vector<LogicalOutputColumn>& out) {
    std::map<std::pair<size_t, size_t>, size_t> index_by_key;
    VisitSubtreeColumnRefsAndBindings(
        const_cast<LogicalOperator*>(op),
        [&](BoundColumnRefExpression* cr) {
            if (outer_tables.count(cr->binding.table_index.index) == 0) {
                return;
            }
            const std::pair<size_t, size_t> key{
                cr->binding.table_index.index, cr->binding.column_index.index};
            auto it = index_by_key.find(key);
            if (it == index_by_key.end()) {
                index_by_key.emplace(key, out.size());
                LogicalOutputColumn desc;
                desc.binding = cr->binding;
                desc.name = cr->column_name.empty()
                    ? ("outer" + std::to_string(out.size() + 1))
                    : cr->column_name;
                desc.type = cr->return_type;
                out.push_back(std::move(desc));
            } else if (!out[it->second].type.IsValid() && cr->return_type.IsValid()) {
                out[it->second].type = cr->return_type;
            }
        },
        nullptr);
}

void RewriteExprBindingsInPlace(Expression* expr,
                                const std::map<std::pair<size_t, size_t>, ColumnBinding>& replacements) {
    if (!expr || replacements.empty()) {
        return;
    }
    VisitColumnRefsInExpression(expr, [&](BoundColumnRefExpression* cr) {
        auto it = replacements.find({cr->binding.table_index.index, cr->binding.column_index.index});
        if (it != replacements.end()) {
            cr->binding = it->second;
        }
    });
}

void RewriteSubtreeBindingsInPlace(LogicalOperator* op,
                                   const std::map<std::pair<size_t, size_t>, ColumnBinding>& replacements) {
    if (!op || replacements.empty()) {
        return;
    }
    VisitSubtreeColumnRefsAndBindings(
        op,
        [&](BoundColumnRefExpression* cr) {
            auto it = replacements.find({cr->binding.table_index.index, cr->binding.column_index.index});
            if (it != replacements.end()) {
                cr->binding = it->second;
            }
        },
        [&](ColumnBinding& b) {
            auto it = replacements.find({b.table_index.index, b.column_index.index});
            if (it != replacements.end()) {
                b = it->second;
            }
        });
}

size_t EstimateDelimCardinality(LogicalOperator& left_child,
                                const std::vector<OuterColDesc>& outer_descs,
                                const StatsProvider* stats_provider) {
    RelationStatisticsHelper statistics_helper(stats_provider);
    auto outer_stats = statistics_helper.Extract(left_child);
    size_t delim_cardinality = std::max<size_t>(1, outer_stats.cardinality);
    double correlated_distinct = 1.0;
    bool used_outer_stats = false;
    for (const auto& od : outer_descs) {
        auto distinct_upper_bound = FindBindingDistinctUpperBound(
            left_child, od.binding, statistics_helper);
        if (distinct_upper_bound == 0) {
            auto column = statistics_helper.LookupColumnStats(outer_stats, od.binding);
            if (!column.HasStats() || column.distinct.distinct_count == 0) {
                continue;
            }
            distinct_upper_bound = column.distinct.distinct_count;
        }
        correlated_distinct *= static_cast<double>(distinct_upper_bound);
        used_outer_stats = true;
    }
    if (used_outer_stats) {
        delim_cardinality = std::min(
            delim_cardinality,
            std::max<size_t>(1, static_cast<size_t>(std::ceil(correlated_distinct))));
    }
    return delim_cardinality;
}

void WrapWithPureOuterDelimGate(
    std::unique_ptr<LogicalOperator>& inner_rhs,
    const std::vector<OuterColDesc>& outer_descs,
    std::vector<std::unique_ptr<Expression>> outer_only_preds,
    size_t delim_cardinality,
    TableIndex delim_ti,
    std::vector<ColumnBinding>& out_delim_bindings) {
    auto dg = std::make_unique<LogicalDelimGet>(delim_ti);
    dg->estimated_cardinality = delim_cardinality;
    out_delim_bindings.clear();
    out_delim_bindings.reserve(outer_descs.size());
    std::map<std::pair<size_t, size_t>, ColumnBinding> replacements;
    for (size_t i = 0; i < outer_descs.size(); ++i) {
        ColumnBinding b{delim_ti, ProjectionIndex{i}};
        dg->correlated_columns.push_back(b);
        dg->outer_bindings.push_back(outer_descs[i].binding);
        dg->output_names.push_back(outer_descs[i].name);
        dg->output_types.push_back(outer_descs[i].type);
        out_delim_bindings.push_back(b);
        replacements[{outer_descs[i].binding.table_index.index,
                      outer_descs[i].binding.column_index.index}] = b;
    }

    std::unique_ptr<LogicalOperator> dg_side = std::move(dg);
    if (!outer_only_preds.empty()) {
        for (auto& p : outer_only_preds) {
            RewriteExprBindingsInPlace(p.get(), replacements);
        }
        auto dg_flt = std::make_unique<LogicalFilter>();
        dg_flt->estimated_cardinality = delim_cardinality;
        dg_flt->expressions = std::move(outer_only_preds);
        dg_flt->children.push_back(std::move(dg_side));
        dg_side = std::move(dg_flt);
    }

    CapUncorrelatedCrossArmsUnderLimit(inner_rhs, 1);
    auto one_lim = std::make_unique<LogicalLimit>();
    one_lim->estimated_cardinality = 1;
    one_lim->limit_count =
        std::make_unique<BoundConstantExpression>(core::Value::Bigint(1));
    one_lim->children.push_back(std::move(inner_rhs));

    auto cp = std::make_unique<LogicalCrossProduct>();
    cp->estimated_cardinality = delim_cardinality;
    cp->children.push_back(std::move(dg_side));
    cp->children.push_back(std::move(one_lim));
    inner_rhs = std::move(cp);
}

void FinalizeDelimJoinEqualities(
    LogicalComparisonJoin* join,
    const std::vector<OuterColDesc>& outer_descs,
    const std::vector<ColumnBinding>& right_delim_bindings) {
    join->correlated_columns.clear();
    join->correlated_columns.reserve(outer_descs.size());
    join->conditions.clear();
    join->conditions.reserve(outer_descs.size());
    for (size_t i = 0; i < outer_descs.size(); ++i) {
        join->correlated_columns.push_back(outer_descs[i].binding);
        auto lref = std::make_unique<BoundColumnRefExpression>(
            outer_descs[i].binding, "outer", outer_descs[i].name, outer_descs[i].type);
        auto rref = std::make_unique<BoundColumnRefExpression>(
            right_delim_bindings[i], "delim", outer_descs[i].name, outer_descs[i].type);
        join->conditions.push_back(
            MakeBoundComparison("=", std::move(lref), std::move(rref)));
    }
    join->correlation_mode = CorrelationMode::DELIM;
    join->null_keys_match = true;
}

} // namespace decorrelate_detail

namespace {

void CollectExposedHashableOuterColumns(
    const LogicalOperator* op,
    std::vector<decorrelate_detail::OuterColDesc>& out) {
    if (!op) {
        return;
    }
    auto append_if_hashable = [&](decorrelate_detail::OuterColDesc col) {
        if (col.type.IsValid() && col.type.SupportsHashEq()) {
            if (col.name.empty()) {
                col.name = "outer" + std::to_string(out.size() + 1);
            }
            out.push_back(std::move(col));
        }
    };
    switch (op->type) {
        case LogicalOperatorType::LOGICAL_FILTER:
        case LogicalOperatorType::LOGICAL_ORDER:
        case LogicalOperatorType::LOGICAL_DISTINCT:
        case LogicalOperatorType::LOGICAL_LIMIT:
        case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
            if (!op->children.empty()) {
                CollectExposedHashableOuterColumns(op->children[0].get(), out);
            }
            return;
        case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
            if (op->children.size() == 2) {
                CollectExposedHashableOuterColumns(op->children[1].get(), out);
            }
            return;
        case LogicalOperatorType::LOGICAL_RECURSIVE_CTE:
            if (op->children.size() == 3) {
                CollectExposedHashableOuterColumns(op->children[2].get(), out);
            }
            return;
        case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
            for (const auto& ch : op->children) {
                CollectExposedHashableOuterColumns(ch.get(), out);
            }
            return;
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN: {
            const auto* j = static_cast<const LogicalComparisonJoin*>(op);
            if (!j->children.empty()) {
                CollectExposedHashableOuterColumns(j->children[0].get(), out);
            }
            if (j->mark_index.has_value()) {
                decorrelate_detail::OuterColDesc mark_col;
                mark_col.binding = ColumnBinding{*j->mark_index, ProjectionIndex{0}};
                mark_col.name = "mark";
                mark_col.type = core::LogicalType::Boolean();
                append_if_hashable(std::move(mark_col));
            }
            if (j->join_type != JOIN_SEMI && j->join_type != JOIN_ANTI &&
                j->join_type != JOIN_MARK && j->children.size() >= 2) {
                CollectExposedHashableOuterColumns(j->children[1].get(), out);
            }
            return;
        }
        case LogicalOperatorType::LOGICAL_WINDOW: {
            const auto* win = static_cast<const LogicalWindow*>(op);
            if (!win->children.empty()) {
                CollectExposedHashableOuterColumns(win->children[0].get(), out);
            }
            const size_t wcols = std::max(win->function_names.size(), win->window_exprs.size());
            for (size_t i = 0; i < wcols; ++i) {
                decorrelate_detail::OuterColDesc col;
                col.binding = ColumnBinding{win->table_index, ProjectionIndex{i}};
                col.name = i < win->output_names.size() ? win->output_names[i] : "";
                col.type = i < win->window_exprs.size()
                    ? win->window_exprs[i].return_type
                    : core::LogicalType::Invalid();
                append_if_hashable(std::move(col));
            }
            return;
        }
        case LogicalOperatorType::LOGICAL_DELIM_GET: {
            const auto* dg = static_cast<const LogicalDelimGet*>(op);
            for (size_t i = 0; i < dg->correlated_columns.size(); ++i) {
                decorrelate_detail::OuterColDesc col;
                col.binding = dg->correlated_columns[i];
                col.name = i < dg->output_names.size() ? dg->output_names[i] : "";
                col.type = i < dg->output_types.size()
                    ? dg->output_types[i]
                    : core::LogicalType::Invalid();
                append_if_hashable(std::move(col));
            }
            return;
        }
        default: {
            std::vector<LogicalOutputColumn> cols;
            if (TryCollectLogicalOutputs(op, cols, /*respect_projected_columns=*/true)) {
                for (auto& col : cols) {
                    append_if_hashable(std::move(col));
                }
            }
            return;
        }
    }
}

bool TryPickHashableOuterColumn(
    const LogicalOperator* left_child,
    const std::vector<ColumnBinding>& preferred_bindings,
    decorrelate_detail::OuterColDesc& out) {
    std::vector<decorrelate_detail::OuterColDesc> candidates;
    CollectExposedHashableOuterColumns(left_child, candidates);
    if (candidates.empty()) {
        return false;
    }
    for (const auto& pref : preferred_bindings) {
        for (const auto& cand : candidates) {
            if (cand.binding.table_index.index == pref.table_index.index &&
                cand.binding.column_index.index == pref.column_index.index) {
                out = cand;
                return true;
            }
        }
    }
    out = candidates.front();
    return true;
}

} // namespace

bool DecorrelateDependentJoin::TryBuildPureOuterDelimMarkJoin(
    LogicalComparisonJoin* join,
    std::unique_ptr<LogicalOperator>& candidate_right,
    std::vector<std::unique_ptr<Expression>>& lifted_filters) {
    using namespace decorrelate_detail;
    if (!join || !candidate_right || join->children.size() != 2 || !join->children[0]) {
        return false;
    }
    if (join->join_type != JOIN_MARK || join->null_aware_mark ||
        !join->conditions.empty()) {
        return false;
    }
    if (!IsSubplanGuaranteedNonThrowing(candidate_right.get(), true)) {
        return false;
    }

    std::set<size_t> exposed_left_tables;
    CollectExposedOutputTables(join->children[0].get(), exposed_left_tables);
    if (exposed_left_tables.empty() ||
        SubtreeReferencesAnyTable(candidate_right.get(), exposed_left_tables)) {
        return false;
    }

    std::vector<OuterColDesc> outer_descs;
    std::vector<std::unique_ptr<Expression>> deduped_preds;
    if (lifted_filters.empty()) {
        /*
         * All outer predicates inside this conditionless JOIN_MARK were folded
         * away (e.g. NOT NULL NullTest folding), leaving an uncorrelated inner
         * body.  Anchor the MARK hash join on one hashable exposed outer column
         * via DELIM_GET (with null_keys_match = true and LIMIT 1 on the inner
         * body) so PhysicalCapabilityValidator has a valid equi-join key.
         */
        OuterColDesc picked;
        if (!TryPickHashableOuterColumn(
                join->children[0].get(), join->correlated_columns, picked)) {
            return false;
        }
        outer_descs.push_back(std::move(picked));
    } else {
        std::map<std::pair<size_t, size_t>, size_t> index_by_key;
        for (const auto& f : lifted_filters) {
            if (!f || !ExpressionReferencesOnlyAllowedTables(f.get(), exposed_left_tables)) {
                return false;
            }
            VisitColumnRefsInExpression(f.get(), [&](BoundColumnRefExpression* cr) {
                if (exposed_left_tables.count(cr->binding.table_index.index) == 0) {
                    return;
                }
                const std::pair<size_t, size_t> key{
                    cr->binding.table_index.index, cr->binding.column_index.index};
                auto it = index_by_key.find(key);
                if (it == index_by_key.end()) {
                    index_by_key.emplace(key, outer_descs.size());
                    OuterColDesc desc;
                    desc.binding = cr->binding;
                    desc.name = cr->column_name.empty()
                        ? ("outer" + std::to_string(outer_descs.size() + 1))
                        : cr->column_name;
                    desc.type = cr->return_type;
                    outer_descs.push_back(std::move(desc));
                } else if (!outer_descs[it->second].type.IsValid() && cr->return_type.IsValid()) {
                    outer_descs[it->second].type = cr->return_type;
                }
            });
        }
        if (outer_descs.empty()) {
            return false;
        }
        for (const auto& od : outer_descs) {
            if (!od.type.IsValid() || !od.type.SupportsHashEq()) {
                return false;
            }
        }
        for (auto& f : lifted_filters) {
            AppendUniqueFilter(deduped_preds, std::move(f));
        }
    }

    const size_t delim_cardinality = EstimateDelimCardinality(
        *join->children[0], outer_descs, stats_provider_);
    std::vector<ColumnBinding> right_delim_bindings;
    WrapWithPureOuterDelimGate(
        candidate_right,
        outer_descs,
        std::move(deduped_preds),
        delim_cardinality,
        AllocateTableIndex(),
        right_delim_bindings);
    join->children[1] = std::move(candidate_right);
    FinalizeDelimJoinEqualities(join, outer_descs, right_delim_bindings);
    return true;
}

} // namespace yaap
