#include "mark_join_cleanup.hpp"

#include "optimizer/logical_operator.hpp"
#include "optimizer/logical/expression_rewriters.hpp"
#include "optimizer/logical/filter_rewrite_utils.hpp"
#include "optimizer/logical/logical_utils.hpp"
#include "optimizer/logical/mark_join_normalization.hpp"

namespace yaap {

namespace {

void MarkChanged(bool* changed) {
    if (changed) {
        *changed = true;
    }
}

struct JoinShape {
    LogicalOperatorType type;
    int join_type;
    bool has_mark_index;
    size_t mark_index;
    bool invert_result;
    bool any_join;
};

JoinShape CaptureJoinShape(LogicalOperator* plan) {
    auto* join = static_cast<LogicalComparisonJoin*>(plan);
    JoinShape shape{plan->type,
                    join->join_type,
                    join->has_mark_index,
                    join->mark_index.index,
                    join->invert_result,
                    false};
    if (plan->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
        plan->type == LogicalOperatorType::LOGICAL_DELIM_JOIN) {
        shape.any_join = static_cast<LogicalDependentJoin*>(plan)->any_join;
    }
    return shape;
}

bool JoinShapeChanged(const JoinShape& before, LogicalOperator* after) {
    auto current = CaptureJoinShape(after);
    return before.type != current.type ||
           before.join_type != current.join_type ||
           before.has_mark_index != current.has_mark_index ||
           before.mark_index != current.mark_index ||
           before.invert_result != current.invert_result ||
           before.any_join != current.any_join;
}

std::unique_ptr<LogicalOperator> NormalizeExistsStyleMarkFilters(std::unique_ptr<LogicalOperator> plan,
                                                                 bool* changed);
std::unique_ptr<LogicalOperator> SimplifyExistsStyleMarkJoinsRecursively(std::unique_ptr<LogicalOperator> plan,
                                                                         bool* changed);

std::unique_ptr<LogicalOperator> PushExistsStyleMarkFilterIntoProjection(
    std::unique_ptr<LogicalOperator> filter_plan,
    bool* changed) {
    auto* filter = static_cast<LogicalFilter*>(filter_plan.get());
    SplitConjunctionList(filter->expressions);

    auto projection_plan = std::move(filter_plan->children[0]);
    auto* projection = static_cast<LogicalProjection*>(projection_plan.get());
    if (projection->children.size() != 1 || !projection->children[0]) {
        return MakeFilterNode(std::move(projection_plan), std::move(filter->expressions));
    }

    std::map<std::pair<size_t, size_t>, Expression*> replacements;
    for (size_t i = 0; i < projection->expressions.size(); ++i) {
        replacements.emplace(std::make_pair(projection->table_index.index, i), projection->expressions[i].get());
    }

    std::vector<std::unique_ptr<Expression>> keep_filters;
    std::vector<std::unique_ptr<Expression>> push_filters;
    for (auto& expression : filter->expressions) {
        if (CanRewriteProjectionFilter(expression.get(), replacements)) {
            push_filters.push_back(CloneExpressionWithExpressionReplacements(expression.get(), replacements));
        } else {
            keep_filters.push_back(std::move(expression));
        }
    }

    if (!push_filters.empty()) {
        projection->children[0] = NormalizeExistsStyleMarkFilters(
            MakeFilterNode(std::move(projection->children[0]), std::move(push_filters)), changed);
        projection_plan->estimated_cardinality = projection->children[0]->estimated_cardinality;
        MarkChanged(changed);
    }

    if (keep_filters.empty()) {
        MarkChanged(changed);
        return projection_plan;
    }
    return MakeFilterNode(std::move(projection_plan), std::move(keep_filters));
}

bool ExpressionColumnsAllInSet(const Expression* expr,
                               const std::set<std::pair<size_t, size_t>>& allowed) {
    if (!expr) {
        return true;
    }
    switch (expr->type) {
        case ExpressionType::BOUND_COLUMN_REF: {
            const auto* cr = static_cast<const BoundColumnRefExpression*>(expr);
            return allowed.count({cr->binding.table_index.index, cr->binding.column_index.index}) > 0;
        }
        case ExpressionType::BOUND_FUNCTION: {
            const auto* fn = static_cast<const BoundFunctionExpression*>(expr);
            for (const auto& ch : fn->children) {
                if (!ExpressionColumnsAllInSet(ch.get(), allowed)) return false;
            }
            return ExpressionColumnsAllInSet(fn->filter_expr.get(), allowed);
        }
        case ExpressionType::BOUND_AGGREGATE: {
            const auto* agg = static_cast<const BoundAggregateExpression*>(expr);
            for (const auto& ch : agg->children) {
                if (!ExpressionColumnsAllInSet(ch.get(), allowed)) return false;
            }
            if (!ExpressionColumnsAllInSet(agg->filter_expr.get(), allowed)) return false;
            for (const auto& ok : agg->order_by) {
                if (!ExpressionColumnsAllInSet(ok.expr.get(), allowed)) return false;
            }
            for (const auto& da : agg->direct_args) {
                if (!ExpressionColumnsAllInSet(da.get(), allowed)) return false;
            }
            return true;
        }
        case ExpressionType::BOUND_CONJUNCTION: {
            const auto* conj = static_cast<const BoundConjunctionExpression*>(expr);
            for (const auto& ch : conj->children) {
                if (!ExpressionColumnsAllInSet(ch.get(), allowed)) return false;
            }
            return true;
        }
        case ExpressionType::BOUND_CASE: {
            const auto* c = static_cast<const BoundCaseExpression*>(expr);
            for (const auto& chk : c->case_checks) {
                if (!ExpressionColumnsAllInSet(chk.when_expr.get(), allowed) ||
                    !ExpressionColumnsAllInSet(chk.then_expr.get(), allowed)) {
                    return false;
                }
            }
            return ExpressionColumnsAllInSet(c->else_expr.get(), allowed);
        }
        case ExpressionType::BOUND_CAST:
            return ExpressionColumnsAllInSet(static_cast<const BoundCastExpression*>(expr)->child.get(), allowed);
        case ExpressionType::BOUND_SUBQUERY: {
            const auto* sq = static_cast<const BoundSubqueryExpression*>(expr);
            for (const auto& ch : sq->children) {
                if (!ExpressionColumnsAllInSet(ch.get(), allowed)) return false;
            }
            return true;
        }
        default:
            return true;
    }
}

bool FilterReferencesOnlyDistinctKeys(const Expression* expr, const LogicalDistinct& distinct) {
    if (distinct.expressions.empty()) {
        return true;
    }
    std::set<std::pair<size_t, size_t>> distinct_bindings;
    for (const auto& de : distinct.expressions) {
        if (de && de->type == ExpressionType::BOUND_COLUMN_REF) {
            const auto* cr = static_cast<const BoundColumnRefExpression*>(de.get());
            distinct_bindings.insert({cr->binding.table_index.index, cr->binding.column_index.index});
        }
    }
    return ExpressionColumnsAllInSet(expr, distinct_bindings);
}

std::unique_ptr<LogicalOperator> PushExistsStyleMarkFilterThroughWrapper(
    std::unique_ptr<LogicalOperator> filter_plan,
    bool* changed) {
    auto* filter = static_cast<LogicalFilter*>(filter_plan.get());
    SplitConjunctionList(filter->expressions);

    auto wrapper_plan = std::move(filter_plan->children[0]);
    if (wrapper_plan->children.size() != 1 || !wrapper_plan->children[0]) {
        return MakeFilterNode(std::move(wrapper_plan), std::move(filter->expressions));
    }

    std::set<size_t> child_tables;
    CollectOutputTables(wrapper_plan->children[0].get(), child_tables);

    std::vector<std::unique_ptr<Expression>> keep_filters;
    std::vector<std::unique_ptr<Expression>> push_filters;
    for (auto& expression : filter->expressions) {
        std::set<size_t> referenced_tables;
        CollectReferencedTables(expression.get(), referenced_tables);
        const bool distinct_ok =
            wrapper_plan->type != LogicalOperatorType::LOGICAL_DISTINCT ||
            FilterReferencesOnlyDistinctKeys(
                expression.get(), static_cast<const LogicalDistinct&>(*wrapper_plan));
        if (distinct_ok && !referenced_tables.empty() && IsSubset(referenced_tables, child_tables)) {
            push_filters.push_back(std::move(expression));
        } else {
            keep_filters.push_back(std::move(expression));
        }
    }

    if (!push_filters.empty()) {
        wrapper_plan->children[0] = NormalizeExistsStyleMarkFilters(
            MakeFilterNode(std::move(wrapper_plan->children[0]), std::move(push_filters)), changed);
        wrapper_plan->estimated_cardinality = wrapper_plan->children[0]->estimated_cardinality;
        MarkChanged(changed);
    }

    if (keep_filters.empty()) {
        MarkChanged(changed);
        return wrapper_plan;
    }
    return MakeFilterNode(std::move(wrapper_plan), std::move(keep_filters));
}

std::unique_ptr<LogicalOperator> PushExistsStyleMarkFilterThroughWindow(
    std::unique_ptr<LogicalOperator> filter_plan,
    bool* changed) {
    auto* filter = static_cast<LogicalFilter*>(filter_plan.get());
    SplitConjunctionList(filter->expressions);

    auto window_plan = std::move(filter_plan->children[0]);
    auto* window = static_cast<LogicalWindow*>(window_plan.get());
    if (window_plan->children.size() != 1 || !window_plan->children[0]) {
        return MakeFilterNode(std::move(window_plan), std::move(filter->expressions));
    }

    std::vector<std::unique_ptr<Expression>> keep_filters;
    std::vector<std::unique_ptr<Expression>> push_filters;
    for (auto& expression : filter->expressions) {
        if (CanPushFilterThroughWindow(expression.get(), *window)) {
            push_filters.push_back(std::move(expression));
        } else {
            keep_filters.push_back(std::move(expression));
        }
    }

    if (!push_filters.empty()) {
        window_plan->children[0] = NormalizeExistsStyleMarkFilters(
            MakeFilterNode(std::move(window_plan->children[0]), std::move(push_filters)), changed);
        window_plan->estimated_cardinality = window_plan->children[0]->estimated_cardinality;
        MarkChanged(changed);
    }

    if (keep_filters.empty()) {
        MarkChanged(changed);
        return window_plan;
    }
    return MakeFilterNode(std::move(window_plan), std::move(keep_filters));
}

std::unique_ptr<LogicalOperator> NormalizeExistsStyleMarkFilters(std::unique_ptr<LogicalOperator> plan,
                                                                 bool* changed) {
    if (!plan) {
        return nullptr;
    }

    for (auto& child : plan->children) {
        child = NormalizeExistsStyleMarkFilters(std::move(child), changed);
    }

    if (plan->type != LogicalOperatorType::LOGICAL_FILTER ||
        plan->children.size() != 1 ||
        !plan->children[0]) {
        return plan;
    }

    auto* filter = static_cast<LogicalFilter*>(plan.get());
    SplitConjunctionList(filter->expressions);

    auto& child = plan->children[0];
    if (child->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
        child->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
        child->type == LogicalOperatorType::LOGICAL_DELIM_JOIN) {
        auto join_plan = std::move(child);
        auto before_shape = CaptureJoinShape(join_plan.get());
        auto original_filter_count = filter->expressions.size();
        auto keep_filters = std::move(filter->expressions);
        SimplifyExistsStyleMarkJoinFilter(join_plan, keep_filters);
        auto* join = static_cast<LogicalComparisonJoin*>(join_plan.get());
        if (!keep_filters.empty() &&
            join->children.size() == 2 &&
            join->children[0] &&
            join->join_type != JOIN_RIGHT &&
            join->join_type != JOIN_FULL &&
            !(join->null_keys_match &&
              (join->join_type == JOIN_ANTI || join->join_type == JOIN_SEMI))) {
            std::set<size_t> left_tables;
            CollectOutputTables(join->children[0].get(), left_tables);
            std::vector<std::unique_ptr<Expression>> remaining_filters;
            std::vector<std::unique_ptr<Expression>> push_left_filters;
            for (auto& expression : keep_filters) {
                std::set<size_t> referenced_tables;
                CollectReferencedTables(expression.get(), referenced_tables);
                if (!referenced_tables.empty() && IsSubset(referenced_tables, left_tables)) {
                    push_left_filters.push_back(std::move(expression));
                } else {
                    remaining_filters.push_back(std::move(expression));
                }
            }
            if (!push_left_filters.empty()) {
                join->children[0] = NormalizeExistsStyleMarkFilters(
                    MakeFilterNode(std::move(join->children[0]), std::move(push_left_filters)), changed);
                MarkChanged(changed);
            }
            keep_filters = std::move(remaining_filters);
        }
        if (JoinShapeChanged(before_shape, join_plan.get()) ||
            keep_filters.size() != original_filter_count) {
            MarkChanged(changed);
        }
        if (keep_filters.empty()) {
            return join_plan;
        }
        return MakeFilterNode(std::move(join_plan), std::move(keep_filters));
    }

    if (child->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        return PushExistsStyleMarkFilterIntoProjection(std::move(plan), changed);
    }

    if (child->type == LogicalOperatorType::LOGICAL_ORDER ||
        child->type == LogicalOperatorType::LOGICAL_DISTINCT ||
        child->type == LogicalOperatorType::LOGICAL_EXPAND_ROWS) {
        return PushExistsStyleMarkFilterThroughWrapper(std::move(plan), changed);
    }

    if (child->type == LogicalOperatorType::LOGICAL_WINDOW) {
        return PushExistsStyleMarkFilterThroughWindow(std::move(plan), changed);
    }

    return plan;
}

std::unique_ptr<LogicalOperator> SimplifyExistsStyleMarkJoinsRecursively(std::unique_ptr<LogicalOperator> plan,
                                                                         bool* changed) {
    if (!plan) {
        return nullptr;
    }

    for (auto& child : plan->children) {
        child = SimplifyExistsStyleMarkJoinsRecursively(std::move(child), changed);
    }

    if (plan->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
        plan->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
        plan->type == LogicalOperatorType::LOGICAL_DELIM_JOIN) {
        auto before_shape = CaptureJoinShape(plan.get());
        SimplifyExistsStyleMarkJoin(plan);
        if (JoinShapeChanged(before_shape, plan.get())) {
            MarkChanged(changed);
        }
    }
    return plan;
}

} // namespace

std::unique_ptr<LogicalOperator> NormalizeExistsStyleMarkJoins(std::unique_ptr<LogicalOperator> plan,
                                                               bool* changed) {
    if (!plan) {
        return nullptr;
    }
    plan = NormalizeExistsStyleMarkFilters(std::move(plan), changed);
    DisableMarkJoinConversionForConsumedMarkers(plan.get(), {}, false);
    return SimplifyExistsStyleMarkJoinsRecursively(std::move(plan), changed);
}

} // namespace yaap
