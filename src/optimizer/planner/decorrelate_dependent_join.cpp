#include "decorrelate_dependent_join.hpp"
#include "decorrelate_internal.hpp"
#include "decorrelate_rewrite_utils.hpp"

#include "functions/function_registry.hpp"
#include "optimizer/logical_operator.hpp"
#include "optimizer/logical/expression_rewriters.hpp"
#include "optimizer/logical/filter_rewrite_utils.hpp"
#include "optimizer/logical/logical_utils.hpp"
#include "optimizer/rules/optimizer_stats.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <functional>
#include <map>

namespace yaap {

namespace decorrelate_detail {

bool ExpressionsReferenceOnlyAllowedTables(const std::vector<std::unique_ptr<Expression>>& expressions,
                                           const std::set<size_t>& allowed_tables) {
    for (const auto& expression : expressions) {
        if (!ExpressionReferencesOnlyAllowedTables(expression.get(), allowed_tables)) {
            return false;
        }
    }
    return true;
}

bool IsCountAggregateExpr(const BoundAggregateExpression* agg_expr) {
    if (!agg_expr) {
        return false;
    }
    if (agg_expr->bound_agg.IsCountStar() ||
        agg_expr->bound_agg.IsCount() ||
        agg_expr->bound_agg.IsRegrCount()) {
        return true;
    }
    std::string lower_name = agg_expr->function_name;
    for (char& ch : lower_name) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return lower_name == "count" || lower_name == "count_star" || lower_name == "regr_count";
}

bool IsSafeEmptyGroupEvalExpr(const Expression* expr, const std::set<size_t>& valid_tables) {
    if (!expr) {
        return true;
    }
    switch (expr->type) {
        case ExpressionType::BOUND_COLUMN_REF: {
            const auto* cr = static_cast<const BoundColumnRefExpression*>(expr);
            return valid_tables.count(cr->binding.table_index.index) > 0;
        }
        case ExpressionType::BOUND_CONSTANT:
        case ExpressionType::BOUND_SQL_VALUE:
        case ExpressionType::BOUND_PARAM:
            return true;
        case ExpressionType::BOUND_FUNCTION: {
            const auto* fn = static_cast<const BoundFunctionExpression*>(expr);
            if (fn->bound_fn.IsValid() && !fn->bound_fn.properties.deterministic) {
                return false;
            }
            for (const auto& ch : fn->children) {
                if (!IsSafeEmptyGroupEvalExpr(ch.get(), valid_tables)) {
                    return false;
                }
            }
            return true;
        }
        case ExpressionType::BOUND_CONJUNCTION: {
            const auto* conj = static_cast<const BoundConjunctionExpression*>(expr);
            for (const auto& ch : conj->children) {
                if (!IsSafeEmptyGroupEvalExpr(ch.get(), valid_tables)) {
                    return false;
                }
            }
            return true;
        }
        case ExpressionType::BOUND_CASE: {
            const auto* c = static_cast<const BoundCaseExpression*>(expr);
            for (const auto& chk : c->case_checks) {
                if (!IsSafeEmptyGroupEvalExpr(chk.when_expr.get(), valid_tables) ||
                    !IsSafeEmptyGroupEvalExpr(chk.then_expr.get(), valid_tables)) {
                    return false;
                }
            }
            return !c->else_expr || IsSafeEmptyGroupEvalExpr(c->else_expr.get(), valid_tables);
        }
        case ExpressionType::BOUND_CAST: {
            const auto* cast = static_cast<const BoundCastExpression*>(expr);
            if (cast->bound_fn.IsValid() && !cast->bound_fn.properties.deterministic) {
                return false;
            }
            return IsSafeEmptyGroupEvalExpr(cast->child.get(), valid_tables);
        }
        default:
            return false;
    }
}


void RestoreLiftedFiltersToChild(std::unique_ptr<LogicalOperator>& child,
                                 size_t fallback_cardinality,
                                 std::vector<std::unique_ptr<Expression>>& child_lifted_filters) {
    if (child_lifted_filters.empty()) {
        return;
    }
    auto restored_filter = std::make_unique<LogicalFilter>();
    restored_filter->estimated_cardinality = child ? child->estimated_cardinality : fallback_cardinality;
    restored_filter->expressions = std::move(child_lifted_filters);
    restored_filter->children.push_back(std::move(child));
    child = std::move(restored_filter);
}

size_t FindBindingDistinctUpperBound(LogicalOperator& op,
                                     ColumnBinding binding,
                                     const RelationStatisticsHelper& statistics_helper) {
    size_t best = 0;

    auto stats = statistics_helper.Extract(op);
    auto column = statistics_helper.LookupColumnStats(stats, binding);
    if (column.has_stats && column.distinct.distinct_count > 0) {
        best = std::max<size_t>(
            1,
            std::min(column.distinct.distinct_count, std::max<size_t>(1, stats.cardinality)));
    }

    for (const auto& child : op.children) {
        if (!child) {
            continue;
        }
        auto child_best = FindBindingDistinctUpperBound(*child, binding, statistics_helper);
        if (child_best == 0) {
            continue;
        }
        best = best == 0 ? child_best : std::min(best, child_best);
    }

    return best;
}

std::unique_ptr<Expression> CloneExpressionWithBindingReplacements(
    Expression* expression,
    const std::map<std::pair<size_t, size_t>, ColumnBinding>& replacements) {
    if (!expression) {
        return nullptr;
    }

    switch (expression->type) {
        case ExpressionType::BOUND_COLUMN_REF: {
            auto* column = static_cast<BoundColumnRefExpression*>(expression);
            auto key = std::make_pair(column->binding.table_index.index, column->binding.column_index.index);
            auto it = replacements.find(key);
            if (it != replacements.end()) {
                return std::make_unique<BoundColumnRefExpression>(
                    it->second, column->table_name, column->column_name, column->return_type);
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
                clone->children.push_back(CloneExpressionWithBindingReplacements(child.get(), replacements));
            }
            return clone;
        }
        case ExpressionType::BOUND_AGGREGATE: {
            auto* aggregate = static_cast<BoundAggregateExpression*>(expression);
            auto clone = aggregate->CloneHeader();
            for (auto& child : aggregate->children) {
                clone->children.push_back(CloneExpressionWithBindingReplacements(child.get(), replacements));
            }
            if (aggregate->filter_expr) {
                clone->filter_expr = CloneExpressionWithBindingReplacements(
                    aggregate->filter_expr.get(), replacements);
            }
            clone->order_by.reserve(aggregate->order_by.size());
            for (const auto& ok : aggregate->order_by) {
                clone->order_by.push_back(AggregateOrderKey{
                    CloneExpressionWithBindingReplacements(ok.expr.get(), replacements),
                    ok.ascending,
                    ok.nulls_first,
                    ok.collation_tag});
            }
            for (auto& da : aggregate->direct_args) {
                clone->direct_args.push_back(
                    CloneExpressionWithBindingReplacements(da.get(), replacements));
            }
            return clone;
        }
        case ExpressionType::BOUND_CONJUNCTION: {
            auto* conjunction = static_cast<BoundConjunctionExpression*>(expression);
            auto clone = std::make_unique<BoundConjunctionExpression>(conjunction->conjunction_kind);
            clone->return_type = conjunction->return_type;
            for (auto& child : conjunction->children) {
                clone->children.push_back(CloneExpressionWithBindingReplacements(child.get(), replacements));
            }
            return clone;
        }
        case ExpressionType::BOUND_CASE: {
            auto* c = static_cast<BoundCaseExpression*>(expression);
            auto clone = std::make_unique<BoundCaseExpression>(c->return_type);
            clone->case_checks.reserve(c->case_checks.size());
            for (auto& chk : c->case_checks) {
                CaseCheck cc;
                cc.when_expr = CloneExpressionWithBindingReplacements(chk.when_expr.get(), replacements);
                cc.then_expr = CloneExpressionWithBindingReplacements(chk.then_expr.get(), replacements);
                clone->case_checks.push_back(std::move(cc));
            }
            clone->else_expr = CloneExpressionWithBindingReplacements(c->else_expr.get(), replacements);
            return clone;
        }
        case ExpressionType::BOUND_CAST: {
            auto* cast = static_cast<BoundCastExpression*>(expression);
            return std::make_unique<BoundCastExpression>(
                CloneExpressionWithBindingReplacements(cast->child.get(), replacements),
                cast->return_type,
                cast->bound_fn,
                cast->try_cast);
        }
        case ExpressionType::BOUND_SUBQUERY: {
            auto* subquery = static_cast<BoundSubqueryExpression*>(expression);
            auto clone = std::make_unique<BoundSubqueryExpression>(subquery->sublink_type, subquery->sublink_name);
            clone->subquery_plan = nullptr;
            for (auto& child : subquery->children) {
                clone->children.push_back(CloneExpressionWithBindingReplacements(child.get(), replacements));
            }
            return clone;
        }
        default:
            return nullptr;
    }
}


bool ValidateDecorrelatedLimitSpecs(const LogicalLimit* limit,
                                    Expression*& out_effective_count,
                                    Expression*& out_effective_offset) {
    out_effective_count = nullptr;
    out_effective_offset = nullptr;
    if (!limit || limit->children.size() != 1 || !limit->children[0]) {
        return false;
    }
    if (limit->limit_with_ties && limit->limit_offset != nullptr) {
        return false;
    }
    auto inspect_bound = [](Expression* expr, Expression*& eff) -> bool {
        if (!expr) {
            eff = nullptr;
            return true;
        }
        if (expr->type != ExpressionType::BOUND_CONSTANT) {
            return false;
        }
        auto* c = static_cast<BoundConstantExpression*>(expr);
        if (c->IsNull()) {
            eff = nullptr;
            return true;
        }
        if (c->val.HasInt64() && c->val.GetInt64() < 0) {
            return false;
        }
        eff = expr;
        return true;
    };
    return inspect_bound(limit->limit_count.get(), out_effective_count) &&
           inspect_bound(limit->limit_offset.get(), out_effective_offset);
}

void CollectExposedOutputTables(const LogicalOperator* op, std::set<size_t>& out) {
    if (!op) {
        return;
    }
    switch (op->type) {
        case LogicalOperatorType::LOGICAL_GET:
            out.insert(static_cast<const LogicalGet*>(op)->table_index.index);
            return;
        case LogicalOperatorType::LOGICAL_DUMMY:
            out.insert(static_cast<const LogicalDummyScan*>(op)->table_index.index);
            return;
        case LogicalOperatorType::LOGICAL_VALUES:
            out.insert(static_cast<const LogicalValues*>(op)->table_index.index);
            return;
        case LogicalOperatorType::LOGICAL_PROJECTION:
            out.insert(static_cast<const LogicalProjection*>(op)->table_index.index);
            return;
        case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
            const auto* agg = static_cast<const LogicalAggregate*>(op);
            out.insert(agg->group_index.index);
            out.insert(agg->aggregate_index.index);
            return;
        }
        case LogicalOperatorType::LOGICAL_SET_OPERATION:
            out.insert(static_cast<const LogicalSetOperation*>(op)->table_index.index);
            return;
        case LogicalOperatorType::LOGICAL_DELIM_GET:
            out.insert(static_cast<const LogicalDelimGet*>(op)->table_index.index);
            return;
        case LogicalOperatorType::LOGICAL_CTE_REF:
            out.insert(static_cast<const LogicalCTERef*>(op)->table_index.index);
            return;
        case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
            if (op->children.size() == 2 && op->children[1]) {
                CollectExposedOutputTables(op->children[1].get(), out);
            }
            return;
        case LogicalOperatorType::LOGICAL_RECURSIVE_CTE:
            if (op->children.size() == 3 && op->children[2]) {
                CollectExposedOutputTables(op->children[2].get(), out);
            }
            return;
        case LogicalOperatorType::LOGICAL_WINDOW: {
            const auto* win = static_cast<const LogicalWindow*>(op);
            if (!win->children.empty() && win->children[0]) {
                CollectExposedOutputTables(win->children[0].get(), out);
            }
            out.insert(win->table_index.index);
            return;
        }
        case LogicalOperatorType::LOGICAL_FILTER:
        case LogicalOperatorType::LOGICAL_ORDER:
        case LogicalOperatorType::LOGICAL_DISTINCT:
        case LogicalOperatorType::LOGICAL_LIMIT:
        case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
            if (!op->children.empty() && op->children[0]) {
                CollectExposedOutputTables(op->children[0].get(), out);
            }
            return;
        case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
            for (const auto& ch : op->children) {
                CollectExposedOutputTables(ch.get(), out);
            }
            return;
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
        case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
        case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
            const auto* join = static_cast<const LogicalComparisonJoin*>(op);
            if (!join->children.empty() && join->children[0]) {
                CollectExposedOutputTables(join->children[0].get(), out);
            }
            if (join->has_mark_index) {
                out.insert(join->mark_index.index);
            }
            if (join->join_type != JOIN_SEMI &&
                join->join_type != JOIN_ANTI &&
                join->join_type != JOIN_MARK &&
                join->children.size() >= 2 &&
                join->children[1]) {
                CollectExposedOutputTables(join->children[1].get(), out);
            }
            return;
        }
        default:
            for (const auto& ch : op->children) {
                CollectExposedOutputTables(ch.get(), out);
            }
            return;
    }
}


} // namespace decorrelate_detail

namespace {

using namespace decorrelate_detail;

void MarkChanged(bool* changed) {
    if (changed) {
        *changed = true;
    }
}


bool SubtreeCoversExposedTables(const LogicalOperator* op, const std::set<size_t>& required_tables) {
    if (!op) {
        return false;
    }
    std::set<size_t> exposed;
    CollectExposedOutputTables(op, exposed);
    for (auto table_index : required_tables) {
        if (exposed.find(table_index) == exposed.end()) {
            return false;
        }
    }
    return true;
}

std::unique_ptr<LogicalOperator>* FindDeepestCoveringSubtree(
    std::unique_ptr<LogicalOperator>& plan,
    const std::set<size_t>& required_tables) {
    if (!plan || !SubtreeCoversExposedTables(plan.get(), required_tables)) {
        return nullptr;
    }
    switch (plan->type) {
        case LogicalOperatorType::LOGICAL_FILTER:
            if (plan->children.size() == 1) {
                if (auto* result = FindDeepestCoveringSubtree(plan->children[0], required_tables)) {
                    return result;
                }
            }
            break;
        case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
            for (auto& child : plan->children) {
                if (auto* result = FindDeepestCoveringSubtree(child, required_tables)) {
                    return result;
                }
            }
            break;
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
        case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
        case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
            if (plan->children.size() == 2) {
                const auto* join = static_cast<const LogicalComparisonJoin*>(plan.get());
                switch (join->join_type) {
                    case JOIN_INNER:
                        for (auto& child : plan->children) {
                            if (auto* result = FindDeepestCoveringSubtree(child, required_tables)) {
                                return result;
                            }
                        }
                        break;
                    case JOIN_LEFT:
                    case JOIN_SEMI:
                    case JOIN_ANTI:
                    case JOIN_MARK:
                    case JOIN_SINGLE:
                        if (auto* result = FindDeepestCoveringSubtree(plan->children[0], required_tables)) {
                            return result;
                        }
                        break;
                    case JOIN_RIGHT:
                        if (auto* result = FindDeepestCoveringSubtree(plan->children[1], required_tables)) {
                            return result;
                        }
                        break;
                    default:
                        break;
                }
            }
            break;
        }
        default:
            break;
    }
    return &plan;
}


} // namespace

bool DecorrelateDependentJoin::DecorrelateScalarAggregateJoin(std::unique_ptr<LogicalOperator>& plan) {
    if (!plan || (plan->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
                  plan->type != LogicalOperatorType::LOGICAL_DEPENDENT_JOIN &&
                  plan->type != LogicalOperatorType::LOGICAL_DELIM_JOIN)) {
        return false;
    }

    auto* join = static_cast<LogicalComparisonJoin*>(plan.get());
    auto* dependent_join = (plan->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
                            plan->type == LogicalOperatorType::LOGICAL_DELIM_JOIN)
        ? static_cast<LogicalDependentJoin*>(plan.get())
        : nullptr;
    const bool allow_lateral_agg =
        (join->join_type == JOIN_INNER || join->join_type == JOIN_LEFT) &&
        join->conditions.empty();
    if (!join->dependent ||
        (join->join_type != JOIN_SINGLE && !allow_lateral_agg) ||
        plan->children.size() != 2) {
        return false;
    }

    if (!plan->children[1]) {
        return false;
    }

    std::vector<LogicalProjection*> proj_chain;
    auto* aggregate_root = plan->children[1].get();
    while (aggregate_root &&
           aggregate_root->type == LogicalOperatorType::LOGICAL_PROJECTION &&
           aggregate_root->children.size() == 1) {
        proj_chain.push_back(static_cast<LogicalProjection*>(aggregate_root));
        aggregate_root = aggregate_root->children[0].get();
    }

    if (!aggregate_root || aggregate_root->type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
        return false;
    }

    auto* aggregate = static_cast<LogicalAggregate*>(aggregate_root);
    if (aggregate->children.size() != 1) {
        return false;
    }
    if (join->join_type != JOIN_SINGLE && !aggregate->groups.empty()) {
        return false;
    }

    if (ContainsBlockingOperator(aggregate->children[0].get())) {
        return false;
    }

    std::set<size_t> allowed_tables;
    CollectOutputTables(aggregate->children[0].get(), allowed_tables);

    if (!ExpressionsReferenceOnlyAllowedTables(aggregate->groups, allowed_tables) ||
        !ExpressionsReferenceOnlyAllowedTables(aggregate->expressions, allowed_tables)) {
        return false;
    }

    {
        std::set<size_t> cur_valid_tables{aggregate->aggregate_index.index};
        if (!aggregate->groups.empty()) {
            cur_valid_tables.insert(aggregate->group_index.index);
        }
        for (auto it = proj_chain.rbegin(); it != proj_chain.rend(); ++it) {
            LogicalProjection* proj = *it;
            for (const auto& expr : proj->expressions) {
                if (!IsSafeEmptyGroupEvalExpr(expr.get(), cur_valid_tables)) {
                    return false;
                }
            }
            cur_valid_tables = {proj->table_index.index};
        }
    }

    struct Correlation {
        std::unique_ptr<Expression> inner;
        std::unique_ptr<Expression> outer;
    };
    std::vector<Correlation> correlations;

    auto analyze_expression_list =
        [&](std::vector<std::unique_ptr<Expression>>& expressions) -> bool {
            SplitConjunctions(expressions);
            for (auto& expression : expressions) {
                if (ExpressionReferencesAllowedTables(expression.get(), allowed_tables)) {
                    continue;
                }

                std::unique_ptr<Expression> inner_expr;
                std::unique_ptr<Expression> outer_expr;
                if (!ExtractDecorrelatedEquality(expression.get(), allowed_tables, inner_expr, outer_expr)) {
                    return false;
                }
                correlations.push_back({std::move(inner_expr), std::move(outer_expr)});
            }
            return true;
        };

    auto analyze = [&](auto&& self, LogicalOperator* op) -> bool {
        if (!op) {
            return true;
        }

        for (auto& child : op->children) {
            if (!self(self, child.get())) {
                return false;
            }
        }

        if (op->type == LogicalOperatorType::LOGICAL_FILTER) {
            auto* filter = static_cast<LogicalFilter*>(op);
            return analyze_expression_list(filter->expressions);
        }

        if (op->type == LogicalOperatorType::LOGICAL_GET) {
            auto* get = static_cast<LogicalGet*>(op);
            return analyze_expression_list(get->filters);
        }

        if (op->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
            op->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
            op->type == LogicalOperatorType::LOGICAL_DELIM_JOIN) {
            auto* nested_join = static_cast<LogicalComparisonJoin*>(op);
            return analyze_expression_list(nested_join->conditions);
        }

        if (op->type == LogicalOperatorType::LOGICAL_PROJECTION) {
            auto* projection = static_cast<LogicalProjection*>(op);
            for (auto& expression : projection->expressions) {
                if (!ExpressionReferencesAllowedTables(expression.get(), allowed_tables)) {
                    return false;
                }
            }
            return true;
        }

        return true;
    };

    if (!analyze(analyze, aggregate->children[0].get())) {
        return false;
    }

    if (correlations.empty()) {
        return false;
    }

    std::set<size_t> correlation_inner_tables;
    for (const auto& correlation : correlations) {
        CollectReferencedTables(correlation.inner.get(), correlation_inner_tables);
    }
    if (correlation_inner_tables.empty()) {
        return false;
    }

    std::vector<std::unique_ptr<Expression>> lifted_filters;
    if (!PushDownCorrelatedNode(aggregate->children[0], allowed_tables, lifted_filters)) {
        return false;
    }

    {
        std::set<size_t> exposed_agg_child_tables;
        CollectExposedOutputTables(aggregate->children[0].get(), exposed_agg_child_tables);
        std::vector<Correlation> rewritten_correlations;
        std::set<size_t> rewritten_inner_tables;
        for (const auto& lifted : lifted_filters) {
            std::unique_ptr<Expression> inner_expr;
            std::unique_ptr<Expression> outer_expr;
            if (!ExtractDecorrelatedEquality(lifted.get(), exposed_agg_child_tables, inner_expr, outer_expr)) {
                RestoreLiftedFiltersToChild(
                    aggregate->children[0], aggregate->estimated_cardinality, lifted_filters);
                return false;
            }
            CollectReferencedTables(inner_expr.get(), rewritten_inner_tables);
            rewritten_correlations.push_back({std::move(inner_expr), std::move(outer_expr)});
        }
        if (lifted_filters.empty() || rewritten_inner_tables.empty()) {
            RestoreLiftedFiltersToChild(
                aggregate->children[0], aggregate->estimated_cardinality, lifted_filters);
            return false;
        }
        correlations = std::move(rewritten_correlations);
        correlation_inner_tables = std::move(rewritten_inner_tables);
    }

    bool all_outer_column_refs = (dependent_join != nullptr);
    for (const auto& correlation : correlations) {
        if (!correlation.outer || correlation.outer->type != ExpressionType::BOUND_COLUMN_REF) {
            all_outer_column_refs = false;
            break;
        }
    }

    std::vector<ColumnBinding> delim_bindings;
    std::vector<std::unique_ptr<Expression>> unique_outer_exprs;

    if (all_outer_column_refs) {
        RelationStatisticsHelper statistics_helper(stats_provider_);
        auto outer_stats = plan->children[0] ? statistics_helper.Extract(*plan->children[0]) : RelationStats{};
        size_t delim_cardinality = std::max<size_t>(1, outer_stats.cardinality);
        double correlated_distinct = 1.0;
        bool used_outer_stats = false;

        std::vector<ColumnBinding> unique_outer_bindings;
        std::set<std::pair<size_t, size_t>> seen_outer_bindings;
        for (auto& correlation : correlations) {
            auto* cr = static_cast<BoundColumnRefExpression*>(correlation.outer.get());
            std::pair<size_t, size_t> key{cr->binding.table_index.index, cr->binding.column_index.index};
            if (!seen_outer_bindings.insert(key).second) {
                continue;
            }
            unique_outer_bindings.push_back(cr->binding);
            unique_outer_exprs.push_back(std::move(correlation.outer));

            auto distinct_upper_bound = plan->children[0]
                ? FindBindingDistinctUpperBound(*plan->children[0], cr->binding, statistics_helper)
                : 0;
            if (distinct_upper_bound == 0) {
                auto column = statistics_helper.LookupColumnStats(outer_stats, cr->binding);
                if (!column.has_stats || column.distinct.distinct_count == 0) {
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

        dependent_join->correlated_columns = unique_outer_bindings;
        dependent_join->perform_delim = true;

        auto delim_table_index = AllocateTableIndex();
        auto delim_get = std::make_unique<LogicalDelimGet>(delim_table_index);
        delim_get->estimated_cardinality = delim_cardinality;
        delim_bindings.reserve(unique_outer_bindings.size());
        std::vector<std::string> delim_output_names;
        delim_output_names.reserve(unique_outer_bindings.size());
        std::map<std::pair<size_t, size_t>, ColumnBinding> outer_binding_replacements;
        for (size_t idx = 0; idx < unique_outer_bindings.size(); ++idx) {
            auto output_name = DerivedDecorrelatedOutputName(unique_outer_exprs[idx].get(), idx);
            const auto outer_type = unique_outer_exprs[idx]
                ? unique_outer_exprs[idx]->return_type
                : core::LogicalType::Invalid();
            ColumnBinding delim_binding{delim_table_index, ProjectionIndex{idx}};
            delim_get->correlated_columns.push_back(delim_binding);
            delim_get->outer_bindings.push_back(unique_outer_bindings[idx]);
            delim_get->output_names.push_back(output_name);
            delim_get->output_types.push_back(outer_type);
            delim_bindings.push_back(delim_binding);
            delim_output_names.push_back(output_name);
            outer_binding_replacements[std::make_pair(
                unique_outer_bindings[idx].table_index.index,
                unique_outer_bindings[idx].column_index.index)] = delim_binding;
        }

        auto* target_subtree = FindDeepestCoveringSubtree(aggregate->children[0], correlation_inner_tables);
        if (!target_subtree) {
            RestoreLiftedFiltersToChild(
                aggregate->children[0], aggregate->estimated_cardinality, lifted_filters);
            next_table_index_--;
            dependent_join->correlated_columns.clear();
            dependent_join->perform_delim = false;
            return false;
        }
        const size_t target_cardinality = *target_subtree ? (*target_subtree)->estimated_cardinality : 0;
        auto delim_cross = std::make_unique<LogicalCrossProduct>();
        delim_cross->estimated_cardinality = target_cardinality > 0
            ? target_cardinality * delim_cardinality
            : delim_cardinality;
        delim_cross->children.push_back(std::move(*target_subtree));
        delim_cross->children.push_back(std::move(delim_get));
        if (!lifted_filters.empty()) {
            auto delim_filter = std::make_unique<LogicalFilter>();
            delim_filter->estimated_cardinality = target_cardinality > 0 ? target_cardinality : delim_cardinality;
            for (const auto& lifted : lifted_filters) {
                auto rewritten = CloneExpressionWithBindingReplacements(lifted.get(), outer_binding_replacements);
                if (rewritten) {
                    delim_filter->expressions.push_back(std::move(rewritten));
                }
            }
            delim_filter->children.push_back(std::move(delim_cross));
            *target_subtree = std::move(delim_filter);
        } else {
            *target_subtree = std::move(delim_cross);
        }
    }

    auto add_group_key = [&](std::unique_ptr<Expression> inner_expr) -> size_t {
        auto fingerprint = DecorrelatedExpressionFingerprint(inner_expr.get());
        for (size_t idx = 0; idx < aggregate->groups.size(); ++idx) {
            if (DecorrelatedExpressionFingerprint(aggregate->groups[idx].get()) == fingerprint) {
                return idx;
            }
        }

        size_t group_idx = aggregate->groups.size();
        aggregate->group_names.push_back(DerivedDecorrelatedOutputName(inner_expr.get(), group_idx));
        aggregate->groups.push_back(std::move(inner_expr));
        return group_idx;
    };

    const bool originally_ungrouped = aggregate->groups.empty();
    std::set<std::pair<size_t, size_t>> ungrouped_count_bindings;
    std::map<std::pair<size_t, size_t>, std::unique_ptr<Expression>> agg_empty_defaults;
    if (originally_ungrouped) {
        for (size_t idx = 0; idx < aggregate->expressions.size(); ++idx) {
            if (!aggregate->expressions[idx] ||
                aggregate->expressions[idx]->type != ExpressionType::BOUND_AGGREGATE) {
                continue;
            }
            auto* agg_expr = static_cast<BoundAggregateExpression*>(aggregate->expressions[idx].get());
            const std::pair<size_t, size_t> key{aggregate->aggregate_index.index, idx};
            const core::LogicalType ret_t = agg_expr->return_type;
            if (IsCountAggregateExpr(agg_expr)) {
                ungrouped_count_bindings.insert(key);
                const core::LogicalType cnt_t = ret_t.IsValid() ? ret_t : core::LogicalType::Bigint();
                agg_empty_defaults[key] = std::make_unique<BoundConstantExpression>(core::Value::Zero(cnt_t));
            } else {
                agg_empty_defaults[key] = std::make_unique<BoundConstantExpression>(core::Value::Null(ret_t));
            }
        }
    }

    if (all_outer_column_refs) {
        for (size_t idx = 0; idx < delim_bindings.size(); ++idx) {
            const auto outer_type = unique_outer_exprs[idx] ? unique_outer_exprs[idx]->return_type : core::LogicalType::Invalid();
            auto delim_ref = std::make_unique<BoundColumnRefExpression>(
                delim_bindings[idx],
                "delim",
                DerivedDecorrelatedOutputName(unique_outer_exprs[idx].get(), idx),
                outer_type);
            size_t group_idx = add_group_key(std::move(delim_ref));
            std::string group_name = group_idx < aggregate->group_names.size()
                ? aggregate->group_names[group_idx]
                : DerivedDecorrelatedOutputName(nullptr, group_idx);
            auto group_ref = std::make_unique<BoundColumnRefExpression>(
                ColumnBinding{aggregate->group_index, ProjectionIndex{group_idx}},
                "agg",
                group_name,
                outer_type);
            auto condition = MakeBoundComparison("=", std::move(unique_outer_exprs[idx]), std::move(group_ref));
            AppendUniqueFilter(join->conditions, std::move(condition));
        }
    } else {
        for (size_t idx = 0; idx < correlations.size(); ++idx) {
            const auto inner_type = correlations[idx].inner ? correlations[idx].inner->return_type : core::LogicalType::Invalid();
            size_t group_idx = add_group_key(std::move(correlations[idx].inner));
            std::string group_name = group_idx < aggregate->group_names.size()
                ? aggregate->group_names[group_idx]
                : DerivedDecorrelatedOutputName(nullptr, group_idx);
            auto group_ref = std::make_unique<BoundColumnRefExpression>(
                ColumnBinding{aggregate->group_index, ProjectionIndex{group_idx}},
                "agg",
                group_name,
                inner_type);
            auto condition = MakeBoundComparison("=", std::move(correlations[idx].outer), std::move(group_ref));
            AppendUniqueFilter(join->conditions, std::move(condition));
        }
    }

    if (originally_ungrouped) {
        if (proj_chain.empty()) {
            for (const auto& b : ungrouped_count_bindings) {
                zero_on_null_count_bindings_.insert(b);
            }
        } else {
            std::map<std::pair<size_t, size_t>, std::unique_ptr<Expression>> layer_owned;
            std::map<std::pair<size_t, size_t>, Expression*> layer_ptrs;
            for (auto it = proj_chain.rbegin(); it != proj_chain.rend(); ++it) {
                LogicalProjection* proj = *it;
                std::map<std::pair<size_t, size_t>, std::unique_ptr<Expression>> next_owned;
                std::map<std::pair<size_t, size_t>, Expression*> next_ptrs;
                for (size_t p = 0; p < proj->expressions.size(); ++p) {
                    std::unique_ptr<Expression> composed = layer_ptrs.empty()
                        ? (proj->expressions[p] ? proj->expressions[p]->Copy() : nullptr)
                        : CloneExpressionWithExpressionReplacements(proj->expressions[p].get(), layer_ptrs);
                    const std::pair<size_t, size_t> key{proj->table_index.index, p};
                    next_ptrs[key] = composed.get();
                    next_owned[key] = std::move(composed);
                }
                layer_owned = std::move(next_owned);
                layer_ptrs = std::move(next_ptrs);
            }

            std::map<std::pair<size_t, size_t>, Expression*> default_ptrs;
            for (const auto& kv : agg_empty_defaults) {
                default_ptrs[kv.first] = kv.second.get();
            }

            LogicalProjection* top_proj = proj_chain.front();
            const size_t orig_expr_count = top_proj->expressions.size();
            bool has_marker = false;
            ColumnBinding marker_binding{};
            for (size_t p = 0; p < orig_expr_count; ++p) {
                const std::pair<size_t, size_t> out_key{top_proj->table_index.index, p};
                Expression* composed = layer_ptrs[out_key];
                if (!composed) {
                    continue;
                }
                if (composed->type == ExpressionType::BOUND_COLUMN_REF) {
                    const auto* cr = static_cast<const BoundColumnRefExpression*>(composed);
                    if (ungrouped_count_bindings.count(
                            {cr->binding.table_index.index, cr->binding.column_index.index})) {
                        zero_on_null_count_bindings_.insert(out_key);
                    }
                    continue;
                }
                if (!has_marker) {
                    marker_binding = ColumnBinding{
                        top_proj->table_index, ProjectionIndex{top_proj->expressions.size()}};
                    top_proj->expressions.push_back(
                        std::make_unique<BoundConstantExpression>(core::Value::Integer(1)));
                    top_proj->output_names.push_back("__yaap_empty_agg_marker");
                    has_marker = true;
                }
                auto empty_expr = CloneExpressionWithExpressionReplacements(composed, default_ptrs);
                if (empty_expr) {
                    if (top_proj->expressions[p] && top_proj->expressions[p]->return_type.IsValid()) {
                        empty_expr->return_type = top_proj->expressions[p]->return_type;
                    }
                    empty_group_fallback_bindings_[out_key] = EmptyGroupFallback{
                        marker_binding.table_index.index,
                        marker_binding.column_index.index,
                        std::move(empty_expr),
                    };
                }
            }
        }
    }

    if (join->join_type == JOIN_INNER && originally_ungrouped) {
        join->join_type = JOIN_LEFT;
    }

    join->dependent = false;
    if (plan->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
        plan->type == LogicalOperatorType::LOGICAL_DELIM_JOIN) {
        if (!all_outer_column_refs) {
            plan->type = LogicalOperatorType::LOGICAL_COMPARISON_JOIN;
            if (dependent_join != nullptr) {
                dependent_join->correlated_columns.clear();
                dependent_join->perform_delim = false;
            }
        } else {
            auto decorrelated_type =
                (join->join_type == JOIN_MARK ||
                 join->join_type == JOIN_SEMI ||
                 join->join_type == JOIN_ANTI ||
                 join->join_type == JOIN_SINGLE)
                    ? LogicalOperatorType::LOGICAL_DELIM_JOIN
                    : (dependent_join == nullptr ||
                       dependent_join->correlated_columns.empty() ||
                       !dependent_join->perform_delim
                           ? LogicalOperatorType::LOGICAL_COMPARISON_JOIN
                           : LogicalOperatorType::LOGICAL_DELIM_JOIN);
            plan->type = decorrelated_type;
            if (decorrelated_type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN && dependent_join != nullptr) {
                dependent_join->correlated_columns.clear();
                dependent_join->perform_delim = false;
            }
        }
    }
    return true;
}


std::unique_ptr<LogicalOperator> DecorrelateDependentJoin::Rewrite(std::unique_ptr<LogicalOperator> plan,
                                                                   bool* changed) {
    if (!plan) {
        return nullptr;
    }

    bool left_already_rewritten = false;
    if ((plan->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
         plan->type == LogicalOperatorType::LOGICAL_DELIM_JOIN) &&
        plan->children.size() == 2) {
        auto* join_check = static_cast<LogicalComparisonJoin*>(plan.get());
        if (join_check->dependent) {
            plan->children[0] = Rewrite(std::move(plan->children[0]), changed);
            left_already_rewritten = true;
            std::set<size_t> exposed_left_tables;
            CollectExposedOutputTables(plan->children[0].get(), exposed_left_tables);
            if (HasNestedDependentJoinWithExternalCorrelation(plan->children[1].get(), exposed_left_tables)) {
                if (!zero_on_null_count_bindings_.empty() || !empty_group_fallback_bindings_.empty()) {
                    WrapSubtreeZeroOnNullCountBindings(plan->children[1].get(), &exposed_left_tables);
                    WrapZeroOnNullCountBindings(plan.get(), &exposed_left_tables);
                }
                std::set<std::pair<size_t, size_t>> pending_zeros;
                std::map<std::pair<size_t, size_t>, EmptyGroupFallback> pending_fallbacks;
                if (FlattenDependentJoinWithDelimGet(plan, pending_zeros, pending_fallbacks)) {
                    MarkChanged(changed);
                    LogicalOperator* delim_node =
                        (plan->type == LogicalOperatorType::LOGICAL_FILTER && !plan->children.empty())
                            ? plan->children[0].get()
                            : plan.get();
                    for (size_t i = 1; i < delim_node->children.size(); ++i) {
                        delim_node->children[i] = Rewrite(std::move(delim_node->children[i]), changed);
                    }
                    zero_on_null_count_bindings_.insert(pending_zeros.begin(), pending_zeros.end());
                    for (auto& kv : pending_fallbacks) {
                        empty_group_fallback_bindings_[kv.first] = std::move(kv.second);
                    }
                    if (delim_node != plan.get()) {
                        WrapZeroOnNullCountBindings(plan.get());
                    }
                    return plan;
                }
            }
        }
    }

    for (size_t i = left_already_rewritten ? 1 : 0; i < plan->children.size(); ++i) {
        plan->children[i] = Rewrite(std::move(plan->children[i]), changed);
    }

    if (plan->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
        plan->type != LogicalOperatorType::LOGICAL_DEPENDENT_JOIN &&
        plan->type != LogicalOperatorType::LOGICAL_DELIM_JOIN) {
        if (!zero_on_null_count_bindings_.empty() || !empty_group_fallback_bindings_.empty()) {
            WrapZeroOnNullCountBindings(plan.get());
        }
        return plan;
    }

    auto* join = static_cast<LogicalComparisonJoin*>(plan.get());
    auto* dependent_join = (plan->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
                            plan->type == LogicalOperatorType::LOGICAL_DELIM_JOIN)
        ? static_cast<LogicalDependentJoin*>(plan.get())
        : nullptr;
    if (!join->dependent || plan->children.size() != 2) {
        if (!zero_on_null_count_bindings_.empty() || !empty_group_fallback_bindings_.empty()) {
            WrapZeroOnNullCountBindings(plan.get());
        }
        return plan;
    }

    const bool force_leaf_delim = (dependent_join != nullptr && dependent_join->has_branch_guard);
    const size_t orig_cond_count = join->conditions.size();
    if (!force_leaf_delim && DecorrelateScalarAggregateJoin(plan)) {
        if (!zero_on_null_count_bindings_.empty() || !empty_group_fallback_bindings_.empty()) {
            auto* cur_join = static_cast<LogicalComparisonJoin*>(plan.get());
            for (size_t i = 0; i < orig_cond_count && i < cur_join->conditions.size(); ++i) {
                WrapZeroOnNullCountExpr(cur_join->conditions[i]);
            }
        }
        MarkChanged(changed);
        return plan;
    }

    if (!zero_on_null_count_bindings_.empty() || !empty_group_fallback_bindings_.empty()) {
        WrapZeroOnNullCountBindings(plan.get());
    }

    auto try_flatten = [&]() -> bool {
        if (plan->type != LogicalOperatorType::LOGICAL_DEPENDENT_JOIN &&
            plan->type != LogicalOperatorType::LOGICAL_DELIM_JOIN) {
            return false;
        }
        std::set<std::pair<size_t, size_t>> pending_zeros;
        std::map<std::pair<size_t, size_t>, EmptyGroupFallback> pending_fallbacks;
        if (!FlattenDependentJoinWithDelimGet(plan, pending_zeros, pending_fallbacks)) {
            return false;
        }
        zero_on_null_count_bindings_.insert(pending_zeros.begin(), pending_zeros.end());
        for (auto& kv : pending_fallbacks) {
            empty_group_fallback_bindings_[kv.first] = std::move(kv.second);
        }
        if (plan->type == LogicalOperatorType::LOGICAL_FILTER) {
            WrapZeroOnNullCountBindings(plan.get());
        }
        MarkChanged(changed);
        return true;
    };

    if (force_leaf_delim || FindTopUngroupedAggregate(plan->children[1].get(), nullptr) != nullptr) {
        try_flatten();
        return plan;
    }

    if (join->join_type == JOIN_SINGLE) {
        auto* agg_check = plan->children[1].get();
        while (agg_check &&
               (agg_check->type == LogicalOperatorType::LOGICAL_PROJECTION ||
                agg_check->type == LogicalOperatorType::LOGICAL_FILTER) &&
               agg_check->children.size() == 1) {
            agg_check = agg_check->children[0].get();
        }
        if (agg_check &&
            agg_check->type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY &&
            static_cast<LogicalAggregate*>(agg_check)->groups.empty()) {
            /* Ungrouped scalar aggregates (including those with HAVING filters)
             * require empty-group / outer-row-preserving handling from
             * DecorrelateScalarAggregateJoin; never convert them via the generic
             * PushDownCorrelatedNode path. */
            return plan;
        }
    }

    std::set<size_t> allowed_tables;
    CollectOutputTables(plan->children[1].get(), allowed_tables);
    std::vector<std::unique_ptr<Expression>> lifted_filters;
    auto right = std::move(plan->children[1]);
    if (!PushDownCorrelatedNode(right, allowed_tables, lifted_filters)) {
        plan->children[1] = std::move(right);
        try_flatten();
        return plan;
    }

    plan->children[1] = std::move(right);
    if (!lifted_filters.empty()) {
        for (auto& lifted : lifted_filters) {
            AppendUniqueFilter(join->conditions, std::move(lifted));
        }
    }

    auto subtree_has_delim_get = [](auto&& self, const LogicalOperator* op) -> bool {
        if (!op) {
            return false;
        }
        if (op->type == LogicalOperatorType::LOGICAL_DELIM_GET) {
            return true;
        }
        for (const auto& ch : op->children) {
            if (self(self, ch.get())) {
                return true;
            }
        }
        return false;
    };

    join->dependent = false;
    if (plan->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
        plan->type == LogicalOperatorType::LOGICAL_DELIM_JOIN) {
        if (!subtree_has_delim_get(subtree_has_delim_get, plan->children[1].get()) &&
            (join->join_type == JOIN_INNER || join->join_type == JOIN_LEFT)) {
            plan->type = LogicalOperatorType::LOGICAL_COMPARISON_JOIN;
            dependent_join->correlated_columns.clear();
            dependent_join->perform_delim = false;
        } else {
            auto decorrelated_type =
                (join->join_type == JOIN_MARK ||
                 join->join_type == JOIN_SEMI ||
                 join->join_type == JOIN_ANTI ||
                 join->join_type == JOIN_SINGLE)
                    ? LogicalOperatorType::LOGICAL_DELIM_JOIN
                    : (dependent_join == nullptr ||
                       dependent_join->correlated_columns.empty() ||
                       !dependent_join->perform_delim
                           ? LogicalOperatorType::LOGICAL_COMPARISON_JOIN
                           : LogicalOperatorType::LOGICAL_DELIM_JOIN);
            plan->type = decorrelated_type;
            if (decorrelated_type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN && dependent_join != nullptr) {
                dependent_join->correlated_columns.clear();
                dependent_join->perform_delim = false;
            }
        }
    }

    MarkChanged(changed);
    return plan;
}

DecorrelateDependentJoin::DecorrelateDependentJoin(const StatsProvider *stats_provider)
    : stats_provider_(stats_provider) {}
DecorrelateDependentJoin::~DecorrelateDependentJoin() = default;

std::unique_ptr<LogicalOperator> DecorrelateDependentJoin::Optimize(std::unique_ptr<LogicalOperator> plan,
                                                                    bool* changed) {
    if (!plan) {
        return nullptr;
    }
    zero_on_null_count_bindings_.clear();
    empty_group_fallback_bindings_.clear();
    InitializeTableIndexAllocator(plan.get());
    return Rewrite(std::move(plan), changed);
}

} // namespace yaap
