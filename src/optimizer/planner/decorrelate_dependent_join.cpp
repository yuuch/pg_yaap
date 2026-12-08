#include "decorrelate_dependent_join.hpp"
#include "decorrelate_rewrite_utils.hpp"

#include "functions/function_registry.hpp"
#include "optimizer/logical_operator.hpp"
#include "optimizer/logical/expression_rewriters.hpp"
#include "optimizer/logical/filter_rewrite_utils.hpp"
#include "optimizer/logical/logical_utils.hpp"
#include "optimizer/rules/optimizer_stats.hpp"

#include <algorithm>
#include <cctype>
#include <functional>
#include <map>
#include <cmath>

namespace yaap {

namespace {

void MarkChanged(bool* changed) {
    if (changed) {
        *changed = true;
    }
}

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
    if (agg_expr->bound_agg.IsCountStar() || agg_expr->bound_agg.IsCount()) {
        return true;
    }
    std::string lower_name = agg_expr->function_name;
    for (char& ch : lower_name) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return lower_name == "count" || lower_name == "count_star";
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

bool OrdersReferenceOnlyAllowedTables(const LogicalOrder& order, const std::set<size_t>& allowed_tables) {
    for (const auto& entry : order.orders) {
        if (!ExpressionReferencesOnlyAllowedTables(entry.expression.get(), allowed_tables)) {
            return false;
        }
    }
    return true;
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

bool IsEqualityColumnComparison(Expression* expression,
                                BoundColumnRefExpression*& left,
                                BoundColumnRefExpression*& right) {
    left = nullptr;
    right = nullptr;
    if (!expression || expression->type != ExpressionType::BOUND_FUNCTION) {
        return false;
    }
    auto* function = static_cast<BoundFunctionExpression*>(expression);
    if (function->function_name != "=" || function->children.size() != 2) {
        return false;
    }
    left = dynamic_cast<BoundColumnRefExpression*>(function->children[0].get());
    right = dynamic_cast<BoundColumnRefExpression*>(function->children[1].get());
    return left != nullptr && right != nullptr;
}

void CollectSubtreeReferencedTables(LogicalOperator* op, std::set<size_t>& out) {
    if (!op) {
        return;
    }
    CollectOutputTables(op, out);
    switch (op->type) {
        case LogicalOperatorType::LOGICAL_GET: {
            auto* get = static_cast<LogicalGet*>(op);
            for (auto& expression : get->filters) {
                CollectReferencedTables(expression.get(), out);
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_FILTER: {
            auto* filter = static_cast<LogicalFilter*>(op);
            for (auto& expression : filter->expressions) {
                CollectReferencedTables(expression.get(), out);
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_PROJECTION: {
            auto* projection = static_cast<LogicalProjection*>(op);
            for (auto& expression : projection->expressions) {
                CollectReferencedTables(expression.get(), out);
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
            auto* aggregate = static_cast<LogicalAggregate*>(op);
            for (auto& expression : aggregate->groups) {
                CollectReferencedTables(expression.get(), out);
            }
            for (auto& expression : aggregate->expressions) {
                CollectReferencedTables(expression.get(), out);
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
        case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
        case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
            auto* join = static_cast<LogicalComparisonJoin*>(op);
            for (auto& expression : join->conditions) {
                CollectReferencedTables(expression.get(), out);
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_DISTINCT: {
            auto* distinct = static_cast<LogicalDistinct*>(op);
            for (auto& expression : distinct->expressions) {
                CollectReferencedTables(expression.get(), out);
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_ORDER: {
            auto* order = static_cast<LogicalOrder*>(op);
            for (auto& entry : order->orders) {
                CollectReferencedTables(entry.expression.get(), out);
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_WINDOW: {
            auto* window = static_cast<LogicalWindow*>(op);
            for (auto& expression : window->partitions) {
                CollectReferencedTables(expression.get(), out);
            }
            for (auto& entry : window->orders) {
                CollectReferencedTables(entry.expression.get(), out);
            }
            for (auto& we : window->window_exprs) {
                for (auto& a : we.args) {
                    CollectReferencedTables(a.get(), out);
                }
                CollectReferencedTables(we.filter_expr.get(), out);
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_LIMIT: {
            auto* limit = static_cast<LogicalLimit*>(op);
            CollectReferencedTables(limit->limit_count.get(), out);
            CollectReferencedTables(limit->limit_offset.get(), out);
            break;
        }
        case LogicalOperatorType::LOGICAL_EXPAND_ROWS: {
            auto* expand = static_cast<LogicalExpandRows*>(op);
            CollectReferencedTables(expand->repeat_count.get(), out);
            break;
        }
        default:
            break;
    }
    for (auto& child : op->children) {
        CollectSubtreeReferencedTables(child.get(), out);
    }
}

bool BuildSemiJoinVisibleBindingReplacements(
    const LogicalComparisonJoin& join,
    std::set<size_t>& hidden_tables,
    std::map<std::pair<size_t, size_t>, ColumnBinding>& replacements) {
    hidden_tables.clear();
    replacements.clear();
    if ((join.join_type != JOIN_SEMI &&
         join.join_type != JOIN_ANTI &&
         join.join_type != JOIN_MARK) ||
        join.children.size() != 2 || !join.children[0] || !join.children[1]) {
        return true;
    }

    std::set<size_t> visible_tables;
    CollectOutputTables(join.children[0].get(), visible_tables);
    CollectOutputTables(join.children[1].get(), hidden_tables);

    for (const auto& condition : join.conditions) {
        BoundColumnRefExpression* left = nullptr;
        BoundColumnRefExpression* right = nullptr;
        if (!IsEqualityColumnComparison(condition.get(), left, right)) {
            continue;
        }
        const bool left_visible = visible_tables.find(left->binding.table_index.index) != visible_tables.end();
        const bool right_visible = visible_tables.find(right->binding.table_index.index) != visible_tables.end();
        if (left_visible && !right_visible) {
            replacements[std::make_pair(right->binding.table_index.index, right->binding.column_index.index)] =
                left->binding;
        } else if (right_visible && !left_visible) {
            replacements[std::make_pair(left->binding.table_index.index, left->binding.column_index.index)] =
                right->binding;
        }
    }
    return true;
}

bool RewriteSemiJoinExpressionsToVisibleOutputs(
    const std::set<size_t>& hidden_tables,
    const std::map<std::pair<size_t, size_t>, ColumnBinding>& replacements,
    std::vector<std::unique_ptr<Expression>>& expressions,
    bool drop_tautologies) {
    if (expressions.empty() || (hidden_tables.empty() && replacements.empty())) {
        return true;
    }

    std::vector<std::unique_ptr<Expression>> rewritten_filters;
    rewritten_filters.reserve(expressions.size());
    for (auto& expression : expressions) {
        auto rewritten = CloneExpressionWithBindingReplacements(expression.get(), replacements);
        if (!rewritten) {
            return false;
        }
        BoundColumnRefExpression* left = nullptr;
        BoundColumnRefExpression* right = nullptr;
        if (drop_tautologies &&
            IsEqualityColumnComparison(rewritten.get(), left, right) &&
            left->binding.table_index.index == right->binding.table_index.index &&
            left->binding.column_index.index == right->binding.column_index.index) {
            continue;
        }
        std::set<size_t> referenced_tables;
        CollectReferencedTables(rewritten.get(), referenced_tables);
        for (auto table_index : referenced_tables) {
            if (hidden_tables.find(table_index) != hidden_tables.end()) {
                return false;
            }
        }
        rewritten_filters.push_back(std::move(rewritten));
    }
    expressions = std::move(rewritten_filters);
    return true;
}

void KeepSemiJoinHiddenLiftedFiltersOnRight(
    const std::set<size_t>& allowed_tables,
    LogicalComparisonJoin& join,
    std::unique_ptr<LogicalOperator>& right_child,
    std::vector<std::unique_ptr<Expression>>& lifted_filters) {
    if ((join.join_type != JOIN_SEMI &&
         join.join_type != JOIN_ANTI &&
         join.join_type != JOIN_MARK) ||
        !right_child || lifted_filters.empty()) {
        return;
    }

    std::set<size_t> right_subtree_tables;
    CollectSubtreeReferencedTables(right_child.get(), right_subtree_tables);

    std::vector<std::unique_ptr<Expression>> hidden_filters;
    std::vector<std::unique_ptr<Expression>> keep_filters;
    hidden_filters.reserve(lifted_filters.size());
    keep_filters.reserve(lifted_filters.size());
    for (auto& expression : lifted_filters) {
        std::set<size_t> referenced_tables;
        CollectReferencedTables(expression.get(), referenced_tables);
        if (!referenced_tables.empty() && IsSubset(referenced_tables, right_subtree_tables)) {
            hidden_filters.push_back(std::move(expression));
        } else {
            keep_filters.push_back(std::move(expression));
        }
    }
    if (!hidden_filters.empty()) {
        right_child = MakeFilterNode(std::move(right_child), std::move(hidden_filters));
    }
    lifted_filters = std::move(keep_filters);
}

void CollectExposedOutputTables(const LogicalOperator* op, std::set<size_t>& out);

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

struct ParsedLiftedEquality {
    std::string key;
    std::string inner_fingerprint;
    std::unique_ptr<Expression> inner_expr;
    std::unique_ptr<Expression> outer_expr;
};

ssize_t FindProjectionExpressionIndex(LogicalProjection& projection, const std::string& fingerprint);
bool ParseLiftedEquality(Expression* expression,
                         const std::set<size_t>& allowed_tables,
                         ParsedLiftedEquality& parsed);

bool CollectUnaryBranchEqualities(LogicalProjection& projection,
                                  LogicalOperator* op,
                                  const std::set<size_t>& branch_allowed_tables,
                                  std::map<std::string, size_t>& equalities,
                                  std::map<std::string, ParsedLiftedEquality>* parsed_equalities) {
    bool found = false;
    while (op) {
        if (op->type == LogicalOperatorType::LOGICAL_FILTER) {
            auto* filter = static_cast<LogicalFilter*>(op);
            for (const auto& expression : filter->expressions) {
                if (ExpressionReferencesOnlyAllowedTables(expression.get(), branch_allowed_tables)) {
                    return false;
                }
                ParsedLiftedEquality parsed;
                if (!ParseLiftedEquality(expression.get(), branch_allowed_tables, parsed)) {
                    return false;
                }
                ssize_t projection_index = FindProjectionExpressionIndex(projection, parsed.inner_fingerprint);
                if (projection_index < 0) {
                    return false;
                }
                auto key = std::to_string(projection_index) + "==" +
                    DecorrelatedExpressionFingerprint(parsed.outer_expr.get());
                if (equalities.find(key) != equalities.end()) {
                    return false;
                }
                equalities.emplace(key, static_cast<size_t>(projection_index));
                if (parsed_equalities) {
                    parsed_equalities->emplace(std::move(key), std::move(parsed));
                }
                found = true;
            }
        } else if (op->type == LogicalOperatorType::LOGICAL_GET) {
            auto* get = static_cast<LogicalGet*>(op);
            for (const auto& expression : get->filters) {
                if (ExpressionReferencesOnlyAllowedTables(expression.get(), branch_allowed_tables)) {
                    return false;
                }
                ParsedLiftedEquality parsed;
                if (!ParseLiftedEquality(expression.get(), branch_allowed_tables, parsed)) {
                    return false;
                }
                ssize_t projection_index = FindProjectionExpressionIndex(projection, parsed.inner_fingerprint);
                if (projection_index < 0) {
                    return false;
                }
                auto key = std::to_string(projection_index) + "==" +
                    DecorrelatedExpressionFingerprint(parsed.outer_expr.get());
                if (equalities.find(key) != equalities.end()) {
                    return false;
                }
                equalities.emplace(key, static_cast<size_t>(projection_index));
                if (parsed_equalities) {
                    parsed_equalities->emplace(std::move(key), std::move(parsed));
                }
                found = true;
            }
            return found;
        }

        if (op->children.size() != 1) {
            return false;
        }
        op = op->children[0].get();
    }
    return false;
}

LogicalOperator* FindUnaryLeafRoot(LogicalOperator* op) {
    while (op && op->type != LogicalOperatorType::LOGICAL_GET) {
        if (op->children.size() != 1) {
            return nullptr;
        }
        op = op->children[0].get();
    }
    return op;
}

bool ParseLiftedEquality(Expression* expression,
                         const std::set<size_t>& allowed_tables,
                         ParsedLiftedEquality& parsed) {
    std::unique_ptr<Expression> inner_expr;
    std::unique_ptr<Expression> outer_expr;
    if (!ExtractDecorrelatedEquality(expression, allowed_tables, inner_expr, outer_expr)) {
        return false;
    }

    parsed.inner_fingerprint = DecorrelatedExpressionFingerprint(inner_expr.get());
    auto outer_fingerprint = DecorrelatedExpressionFingerprint(outer_expr.get());
    parsed.key = parsed.inner_fingerprint + "==" + outer_fingerprint;
    parsed.inner_expr = std::move(inner_expr);
    parsed.outer_expr = std::move(outer_expr);
    return true;
}

ssize_t FindProjectionExpressionIndex(LogicalProjection& projection, const std::string& fingerprint) {
    for (size_t idx = 0; idx < projection.expressions.size(); ++idx) {
        if (DecorrelatedExpressionFingerprint(projection.expressions[idx].get()) == fingerprint) {
            return static_cast<ssize_t>(idx);
        }
    }
    return -1;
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
        case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
        case LogicalOperatorType::LOGICAL_DELIM_JOIN:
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
        if (op->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
            op->type == LogicalOperatorType::LOGICAL_DELIM_JOIN) {
            for (auto& b : static_cast<LogicalDependentJoin*>(op)->correlated_columns) {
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

bool ExprReferencesAnyTable(const Expression* expr, const std::set<size_t>& tables) {
    bool found = false;
    VisitColumnRefsInExpression(const_cast<Expression*>(expr), [&](BoundColumnRefExpression* cr) {
        if (tables.count(cr->binding.table_index.index) > 0) {
            found = true;
        }
    });
    return found;
}

bool SubtreeReferencesAnyTable(const LogicalOperator* op, const std::set<size_t>& tables) {
    if (!op || tables.empty()) {
        return false;
    }
    bool found = false;
    VisitSubtreeColumnRefsAndBindings(
        const_cast<LogicalOperator*>(op),
        [&](BoundColumnRefExpression* cr) {
            if (tables.count(cr->binding.table_index.index) > 0) {
                found = true;
            }
        },
        [&](ColumnBinding& b) {
            if (tables.count(b.table_index.index) > 0) {
                found = true;
            }
        });
    return found;
}

bool SubtreeReferencesBinding(const LogicalOperator* op, const ColumnBinding& target) {
    if (!op) {
        return false;
    }
    bool found = false;
    VisitSubtreeColumnRefsAndBindings(
        const_cast<LogicalOperator*>(op),
        [&](BoundColumnRefExpression* cr) {
            if (cr->binding.table_index.index == target.table_index.index &&
                cr->binding.column_index.index == target.column_index.index) {
                found = true;
            }
        },
        [&](ColumnBinding& b) {
            if (b.table_index.index == target.table_index.index &&
                b.column_index.index == target.column_index.index) {
                found = true;
            }
        });
    return found;
}

bool HasNestedDependentJoinWithExternalCorrelation(const LogicalOperator* op,
                                                  const std::set<size_t>& outer_tables) {
    if (!op || outer_tables.empty()) {
        return false;
    }
    if ((op->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
         op->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
         op->type == LogicalOperatorType::LOGICAL_DELIM_JOIN) &&
        static_cast<const LogicalComparisonJoin*>(op)->dependent) {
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

struct OuterColDesc {
    ColumnBinding binding;
    std::string name;
    core::LogicalType type;
};

void CollectOuterColumnDescriptors(const LogicalOperator* op,
                                   const std::set<size_t>& outer_tables,
                                   std::vector<OuterColDesc>& out) {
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
                OuterColDesc desc;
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

bool TryCollectLogicalOutputs(const LogicalOperator* op, std::vector<OuterColDesc>& out) {
    out.clear();
    if (!op) {
        return false;
    }
    switch (op->type) {
        case LogicalOperatorType::LOGICAL_PROJECTION: {
            const auto* proj = static_cast<const LogicalProjection*>(op);
            out.reserve(proj->expressions.size());
            for (size_t i = 0; i < proj->expressions.size(); ++i) {
                OuterColDesc d;
                d.binding = ColumnBinding{proj->table_index, ProjectionIndex{i}};
                d.name = i < proj->output_names.size() ? proj->output_names[i] : ("col" + std::to_string(i + 1));
                d.type = proj->expressions[i] ? proj->expressions[i]->return_type : core::LogicalType::Invalid();
                out.push_back(std::move(d));
            }
            return !out.empty();
        }
        case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
            const auto* agg = static_cast<const LogicalAggregate*>(op);
            for (size_t i = 0; i < agg->groups.size(); ++i) {
                OuterColDesc d;
                d.binding = ColumnBinding{agg->group_index, ProjectionIndex{i}};
                d.name = i < agg->group_names.size() ? agg->group_names[i] : ("grp" + std::to_string(i + 1));
                d.type = agg->groups[i] ? agg->groups[i]->return_type : core::LogicalType::Invalid();
                out.push_back(std::move(d));
            }
            for (size_t i = 0; i < agg->expressions.size(); ++i) {
                OuterColDesc d;
                d.binding = ColumnBinding{agg->aggregate_index, ProjectionIndex{i}};
                d.name = i < agg->aggregate_names.size() ? agg->aggregate_names[i] : ("agg" + std::to_string(i + 1));
                d.type = agg->expressions[i] ? agg->expressions[i]->return_type : core::LogicalType::Invalid();
                out.push_back(std::move(d));
            }
            return !out.empty();
        }
        case LogicalOperatorType::LOGICAL_SET_OPERATION: {
            const auto* setop = static_cast<const LogicalSetOperation*>(op);
            out.reserve(setop->output_names.size());
            for (size_t i = 0; i < setop->output_names.size(); ++i) {
                OuterColDesc d;
                d.binding = ColumnBinding{setop->table_index, ProjectionIndex{i}};
                d.name = setop->output_names[i];
                d.type = i < setop->output_types.size() ? setop->output_types[i] : core::LogicalType::Invalid();
                out.push_back(std::move(d));
            }
            return !out.empty();
        }
        case LogicalOperatorType::LOGICAL_GET: {
            const auto* get = static_cast<const LogicalGet*>(op);
            out.reserve(get->output_names.size());
            for (size_t i = 0; i < get->output_names.size(); ++i) {
                OuterColDesc d;
                d.binding = ColumnBinding{get->table_index, ProjectionIndex{i}};
                d.name = get->output_names[i];
                d.type = i < get->output_types.size() ? get->output_types[i].logical_type : core::LogicalType::Invalid();
                out.push_back(std::move(d));
            }
            return !out.empty();
        }
        case LogicalOperatorType::LOGICAL_VALUES: {
            const auto* vals = static_cast<const LogicalValues*>(op);
            for (size_t i = 0; i < vals->output_types.size(); ++i) {
                OuterColDesc d;
                d.binding = ColumnBinding{vals->table_index, ProjectionIndex{i}};
                d.name = i < vals->output_names.size() ? vals->output_names[i] : ("column" + std::to_string(i + 1));
                d.type = vals->output_types[i].logical_type;
                out.push_back(std::move(d));
            }
            return !out.empty();
        }
        case LogicalOperatorType::LOGICAL_WINDOW: {
            const auto* win = static_cast<const LogicalWindow*>(op);
            if (win->children.size() != 1 || !TryCollectLogicalOutputs(win->children[0].get(), out)) {
                return false;
            }
            for (size_t i = 0; i < win->function_names.size(); ++i) {
                OuterColDesc d;
                d.binding = ColumnBinding{win->table_index, ProjectionIndex{i}};
                d.name = i < win->output_names.size() ? win->output_names[i] : ("window" + std::to_string(i + 1));
                d.type = i < win->window_exprs.size() ? win->window_exprs[i].return_type : core::LogicalType::Invalid();
                out.push_back(std::move(d));
            }
            return !out.empty();
        }
        case LogicalOperatorType::LOGICAL_CTE_REF: {
            const auto* cte = static_cast<const LogicalCTERef*>(op);
            for (size_t i = 0; i < cte->output_names.size(); ++i) {
                OuterColDesc d;
                d.binding = ColumnBinding{cte->table_index, ProjectionIndex{i}};
                d.name = cte->output_names[i];
                d.type = i < cte->output_types.size() ? cte->output_types[i].logical_type : core::LogicalType::Invalid();
                out.push_back(std::move(d));
            }
            return !out.empty();
        }
        case LogicalOperatorType::LOGICAL_FILTER:
        case LogicalOperatorType::LOGICAL_ORDER:
        case LogicalOperatorType::LOGICAL_DISTINCT:
        case LogicalOperatorType::LOGICAL_LIMIT:
        case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
            return op->children.size() == 1 && TryCollectLogicalOutputs(op->children[0].get(), out);
        case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
            return op->children.size() == 2 && TryCollectLogicalOutputs(op->children[1].get(), out);
        case LogicalOperatorType::LOGICAL_RECURSIVE_CTE:
            return op->children.size() == 3 && TryCollectLogicalOutputs(op->children[2].get(), out);
        default:
            return false;
    }
}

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

bool CanPushDownDelimGet(const LogicalOperator* node,
                         bool allow_ungrouped_agg_at_top,
                         const std::set<size_t>& outer_tables) {
    if (!node) {
        return false;
    }
    switch (node->type) {
        case LogicalOperatorType::LOGICAL_DUMMY:
        case LogicalOperatorType::LOGICAL_GET:
        case LogicalOperatorType::LOGICAL_DELIM_GET:
        case LogicalOperatorType::LOGICAL_CTE_REF:
            return true;
        case LogicalOperatorType::LOGICAL_VALUES: {
            const auto* vals = static_cast<const LogicalValues*>(node);
            for (const auto& row : vals->rows) {
                for (const auto& e : row) {
                    if (ExprReferencesAnyTable(e.get(), outer_tables)) {
                        return false;
                    }
                }
            }
            return true;
        }
        case LogicalOperatorType::LOGICAL_FILTER:
        case LogicalOperatorType::LOGICAL_ORDER:
        case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
            return node->children.size() == 1 &&
                   CanPushDownDelimGet(node->children[0].get(), false, outer_tables);
        case LogicalOperatorType::LOGICAL_PROJECTION:
            return node->children.size() == 1 &&
                   CanPushDownDelimGet(node->children[0].get(), allow_ungrouped_agg_at_top, outer_tables);
        case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
            const auto* agg = static_cast<const LogicalAggregate*>(node);
            if (agg->children.size() != 1) {
                return false;
            }
            if (agg->groups.empty() && !allow_ungrouped_agg_at_top) {
                return false;
            }
            return CanPushDownDelimGet(agg->children[0].get(), false, outer_tables);
        }
        case LogicalOperatorType::LOGICAL_DISTINCT: {
            const auto* distinct = static_cast<const LogicalDistinct*>(node);
            return !distinct->expressions.empty() &&
                   node->children.size() == 1 &&
                   CanPushDownDelimGet(node->children[0].get(), false, outer_tables);
        }
        case LogicalOperatorType::LOGICAL_WINDOW:
            return node->children.size() == 1 &&
                   CanPushDownDelimGet(node->children[0].get(), false, outer_tables);
        case LogicalOperatorType::LOGICAL_LIMIT: {
            const auto* lim = static_cast<const LogicalLimit*>(node);
            Expression* eff_count = nullptr;
            Expression* eff_offset = nullptr;
            if (!ValidateDecorrelatedLimitSpecs(lim, eff_count, eff_offset)) {
                return false;
            }
            const LogicalOperator* base = lim->children[0].get();
            if (base && base->type == LogicalOperatorType::LOGICAL_ORDER) {
                if (base->children.size() != 1) {
                    return false;
                }
                base = base->children[0].get();
            }
            return CanPushDownDelimGet(base, false, outer_tables);
        }
        case LogicalOperatorType::LOGICAL_CROSS_PRODUCT: {
            if (node->children.size() != 2) {
                return false;
            }
            const bool left_corr = SubtreeReferencesAnyTable(node->children[0].get(), outer_tables);
            const bool right_corr = SubtreeReferencesAnyTable(node->children[1].get(), outer_tables);
            if (left_corr && right_corr) {
                return CanPushDownDelimGet(node->children[0].get(), false, outer_tables) &&
                       CanPushDownDelimGet(node->children[1].get(), false, outer_tables);
            }
            if (right_corr) {
                return CanPushDownDelimGet(node->children[1].get(), false, outer_tables);
            }
            return CanPushDownDelimGet(node->children[0].get(), false, outer_tables);
        }
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
        case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
        case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
            const auto* join = static_cast<const LogicalComparisonJoin*>(node);
            if (join->children.size() != 2) {
                return false;
            }
            if (join->dependent) {
                if (join->join_type == JOIN_RIGHT || join->join_type == JOIN_FULL) {
                    return false;
                }
                return CanPushDownDelimGet(join->children[0].get(), false, outer_tables);
            }
            const bool left_corr = SubtreeReferencesAnyTable(join->children[0].get(), outer_tables);
            const bool right_corr = SubtreeReferencesAnyTable(join->children[1].get(), outer_tables);
            switch (join->join_type) {
                case JOIN_INNER:
                    if (left_corr && right_corr) {
                        return CanPushDownDelimGet(join->children[0].get(), false, outer_tables) &&
                               CanPushDownDelimGet(join->children[1].get(), false, outer_tables);
                    }
                    if (right_corr) {
                        return CanPushDownDelimGet(join->children[1].get(), false, outer_tables);
                    }
                    return CanPushDownDelimGet(join->children[0].get(), false, outer_tables);
                case JOIN_LEFT:
                case JOIN_SEMI:
                case JOIN_ANTI:
                case JOIN_MARK:
                case JOIN_SINGLE:
                    return !right_corr &&
                           CanPushDownDelimGet(join->children[0].get(), false, outer_tables);
                case JOIN_RIGHT:
                    return !left_corr &&
                           CanPushDownDelimGet(join->children[1].get(), false, outer_tables);
                default:
                    return false;
            }
        }
        case LogicalOperatorType::LOGICAL_SET_OPERATION: {
            const auto* setop = static_cast<const LogicalSetOperation*>(node);
            if (setop->setop_type != SetOperationType::UNION || !setop->all ||
                setop->children.size() != 2) {
                return false;
            }
            std::vector<OuterColDesc> louts;
            std::vector<OuterColDesc> routs;
            if (!TryCollectLogicalOutputs(setop->children[0].get(), louts) ||
                !TryCollectLogicalOutputs(setop->children[1].get(), routs) ||
                louts.size() != setop->output_names.size() ||
                routs.size() != setop->output_names.size()) {
                return false;
            }
            return CanPushDownDelimGet(setop->children[0].get(), false, outer_tables) &&
                   CanPushDownDelimGet(setop->children[1].get(), false, outer_tables);
        }
        default:
            return false;
    }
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

bool DecorrelateDependentJoin::ExpressionReferencesAllowedTables(
    Expression* expression,
    const std::set<size_t>& allowed_tables) const {
    if (!expression) {
        return true;
    }

    std::set<size_t> referenced_tables;
    CollectReferencedTables(expression, referenced_tables);
    for (auto table_index : referenced_tables) {
        if (allowed_tables.find(table_index) == allowed_tables.end()) {
            return false;
        }
    }
    return true;
}

bool DecorrelateDependentJoin::SubtreeHasCorrelatedReferences(
    LogicalOperator* op,
    const std::set<size_t>& allowed_tables) const {
    if (!op) {
        return false;
    }

    switch (op->type) {
        case LogicalOperatorType::LOGICAL_GET: {
            auto* get = static_cast<LogicalGet*>(op);
            if (!ExpressionsReferenceOnlyAllowedTables(get->filters, allowed_tables)) {
                return true;
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_FILTER: {
            auto* filter = static_cast<LogicalFilter*>(op);
            if (!ExpressionsReferenceOnlyAllowedTables(filter->expressions, allowed_tables)) {
                return true;
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_PROJECTION: {
            auto* projection = static_cast<LogicalProjection*>(op);
            if (!ExpressionsReferenceOnlyAllowedTables(projection->expressions, allowed_tables)) {
                return true;
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
            auto* aggregate = static_cast<LogicalAggregate*>(op);
            if (!ExpressionsReferenceOnlyAllowedTables(aggregate->groups, allowed_tables) ||
                !ExpressionsReferenceOnlyAllowedTables(aggregate->expressions, allowed_tables)) {
                return true;
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_SET_OPERATION:
            break;
        case LogicalOperatorType::LOGICAL_DISTINCT: {
            auto* distinct = static_cast<LogicalDistinct*>(op);
            if (!ExpressionsReferenceOnlyAllowedTables(distinct->expressions, allowed_tables)) {
                return true;
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_ORDER: {
            auto* order = static_cast<LogicalOrder*>(op);
            if (!OrdersReferenceOnlyAllowedTables(*order, allowed_tables)) {
                return true;
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_WINDOW: {
            auto* window = static_cast<LogicalWindow*>(op);
            if (!ExpressionsReferenceOnlyAllowedTables(window->partitions, allowed_tables)) {
                return true;
            }
            for (const auto& order : window->orders) {
                if (!ExpressionReferencesAllowedTables(order.expression.get(), allowed_tables)) {
                    return true;
                }
            }
            for (const auto& we : window->window_exprs) {
                if (!ExpressionsReferenceOnlyAllowedTables(we.args, allowed_tables) ||
                    !ExpressionReferencesAllowedTables(we.filter_expr.get(), allowed_tables)) {
                    return true;
                }
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_LIMIT: {
            auto* limit = static_cast<LogicalLimit*>(op);
            if (!ExpressionReferencesAllowedTables(limit->limit_count.get(), allowed_tables) ||
                !ExpressionReferencesAllowedTables(limit->limit_offset.get(), allowed_tables)) {
                return true;
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_EXPAND_ROWS: {
            auto* expand = static_cast<LogicalExpandRows*>(op);
            if (!ExpressionReferencesAllowedTables(expand->repeat_count.get(), allowed_tables)) {
                return true;
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
        case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
        case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
            auto* join = static_cast<LogicalComparisonJoin*>(op);
            if (!ExpressionsReferenceOnlyAllowedTables(join->conditions, allowed_tables)) {
                return true;
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
        case LogicalOperatorType::LOGICAL_DELIM_GET:
        case LogicalOperatorType::LOGICAL_DUMMY:
            break;
        case LogicalOperatorType::LOGICAL_VALUES: {
            const auto* values = static_cast<const LogicalValues*>(op);
            for (const auto& row : values->rows) {
                if (!ExpressionsReferenceOnlyAllowedTables(row, allowed_tables)) {
                    return true;
                }
            }
            break;
        }
        default:
            return true;
    }

    for (auto& child : op->children) {
        if (SubtreeHasCorrelatedReferences(child.get(), allowed_tables)) {
            return true;
        }
    }
    return false;
}

void DecorrelateDependentJoin::InitializeTableIndexAllocator(LogicalOperator* plan) {
    next_table_index_ = 0;
    std::set<size_t> table_indexes;
    CollectOutputTables(plan, table_indexes);
    for (auto table_index : table_indexes) {
        next_table_index_ = std::max(next_table_index_, table_index + 1);
    }
}

TableIndex DecorrelateDependentJoin::AllocateTableIndex() {
    return TableIndex{next_table_index_++};
}

void DecorrelateDependentJoin::SplitConjunctions(std::vector<std::unique_ptr<Expression>>& expressions) {
    SplitConjunctionList(expressions);
}

bool DecorrelateDependentJoin::ContainsBlockingOperator(LogicalOperator* op) const {
    if (!op) {
        return false;
    }

    switch (op->type) {
        case LogicalOperatorType::LOGICAL_GET:
        case LogicalOperatorType::LOGICAL_FILTER:
        case LogicalOperatorType::LOGICAL_PROJECTION:
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
        case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
        case LogicalOperatorType::LOGICAL_DELIM_JOIN:
        case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
        case LogicalOperatorType::LOGICAL_DELIM_GET:
        case LogicalOperatorType::LOGICAL_DUMMY:
        case LogicalOperatorType::LOGICAL_VALUES:
            break;
        default:
            return true;
    }

    for (auto& child : op->children) {
        if (ContainsBlockingOperator(child.get())) {
            return true;
        }
    }
    return false;
}

void DecorrelateDependentJoin::ExtractCorrelatedExpressions(
    std::vector<std::unique_ptr<Expression>>& expressions,
    const std::set<size_t>& allowed_tables,
    std::vector<std::unique_ptr<Expression>>& lifted_filters) {
    SplitConjunctions(expressions);

    std::vector<std::unique_ptr<Expression>> keep_filters;
    for (auto& expression : expressions) {
        if (ExpressionReferencesAllowedTables(expression.get(), allowed_tables)) {
            keep_filters.push_back(std::move(expression));
        } else {
            lifted_filters.push_back(std::move(expression));
        }
    }
    expressions = std::move(keep_filters);
}

bool DecorrelateDependentJoin::PushDownGet(
    std::unique_ptr<LogicalOperator>& plan,
    const std::set<size_t>& allowed_tables,
    std::vector<std::unique_ptr<Expression>>& lifted_filters) {
    auto* get = static_cast<LogicalGet*>(plan.get());
    ExtractCorrelatedExpressions(get->filters, allowed_tables, lifted_filters);
    return true;
}

bool DecorrelateDependentJoin::PushDownFilter(
    std::unique_ptr<LogicalOperator>& plan,
    const std::set<size_t>& allowed_tables,
    std::vector<std::unique_ptr<Expression>>& lifted_filters) {
    if (plan->children.size() != 1 || !PushDownCorrelatedNode(plan->children[0], allowed_tables, lifted_filters)) {
        return false;
    }

    auto* filter = static_cast<LogicalFilter*>(plan.get());
    ExtractCorrelatedExpressions(filter->expressions, allowed_tables, lifted_filters);
    if (filter->expressions.empty()) {
        auto child = std::move(plan->children[0]);
        plan = std::move(child);
    }
    return true;
}

bool DecorrelateDependentJoin::PushDownProjection(
    std::unique_ptr<LogicalOperator>& plan,
    const std::set<size_t>& allowed_tables,
    std::vector<std::unique_ptr<Expression>>& lifted_filters) {
    auto* projection = static_cast<LogicalProjection*>(plan.get());
    if (!ExpressionsReferenceOnlyAllowedTables(projection->expressions, allowed_tables) ||
        plan->children.size() != 1) {
        return false;
    }
    std::vector<std::unique_ptr<Expression>> child_lifted_filters;
    if (!PushDownCorrelatedNode(plan->children[0], allowed_tables, child_lifted_filters) ||
        !RewriteLiftedFiltersThroughProjection(*projection, allowed_tables, child_lifted_filters)) {
        RestoreLiftedFiltersToChild(plan->children[0], plan->estimated_cardinality, child_lifted_filters);
        return false;
    }
    for (auto& expression : child_lifted_filters) {
        lifted_filters.push_back(std::move(expression));
    }
    return true;
}

bool DecorrelateDependentJoin::PushDownAggregate(
    std::unique_ptr<LogicalOperator>& plan,
    const std::set<size_t>& allowed_tables,
    std::vector<std::unique_ptr<Expression>>& lifted_filters) {
    auto* aggregate = static_cast<LogicalAggregate*>(plan.get());
    if (!ExpressionsReferenceOnlyAllowedTables(aggregate->groups, allowed_tables) ||
        !ExpressionsReferenceOnlyAllowedTables(aggregate->expressions, allowed_tables) ||
        plan->children.size() != 1) {
        return false;
    }
    std::vector<std::unique_ptr<Expression>> child_lifted_filters;
    if (!PushDownCorrelatedNode(plan->children[0], allowed_tables, child_lifted_filters) ||
        !RewriteLiftedFiltersThroughAggregate(*aggregate, allowed_tables, child_lifted_filters)) {
        RestoreLiftedFiltersToChild(plan->children[0], plan->estimated_cardinality, child_lifted_filters);
        return false;
    }
    for (auto& expression : child_lifted_filters) {
        lifted_filters.push_back(std::move(expression));
    }
    return true;
}

bool DecorrelateDependentJoin::PushDownDistinct(
    std::unique_ptr<LogicalOperator>& plan,
    const std::set<size_t>& allowed_tables,
    std::vector<std::unique_ptr<Expression>>& lifted_filters) {
    auto* distinct = static_cast<LogicalDistinct*>(plan.get());
    if (!ExpressionsReferenceOnlyAllowedTables(distinct->expressions, allowed_tables) ||
        plan->children.size() != 1) {
        return false;
    }
    std::vector<std::unique_ptr<Expression>> child_lifted_filters;
    if (!PushDownCorrelatedNode(plan->children[0], allowed_tables, child_lifted_filters) ||
        !AddCorrelatedKeysToDistinct(*distinct, allowed_tables, child_lifted_filters)) {
        RestoreLiftedFiltersToChild(plan->children[0], plan->estimated_cardinality, child_lifted_filters);
        return false;
    }
    for (auto& expression : child_lifted_filters) {
        lifted_filters.push_back(std::move(expression));
    }
    return true;
}

bool DecorrelateDependentJoin::PushDownSetOperation(
    std::unique_ptr<LogicalOperator>& plan,
    const std::set<size_t>& allowed_tables,
    std::vector<std::unique_ptr<Expression>>& lifted_filters) {
    auto* setop = static_cast<LogicalSetOperation*>(plan.get());
    if (setop->setop_type != SetOperationType::UNION || !setop->all || plan->children.size() != 2) {
        return false;
    }

    auto* left_projection = plan->children[0] && plan->children[0]->type == LogicalOperatorType::LOGICAL_PROJECTION
        ? static_cast<LogicalProjection*>(plan->children[0].get())
        : nullptr;
    auto* right_projection = plan->children[1] && plan->children[1]->type == LogicalOperatorType::LOGICAL_PROJECTION
        ? static_cast<LogicalProjection*>(plan->children[1].get())
        : nullptr;
    if (!left_projection || !right_projection ||
        !ExpressionsReferenceOnlyAllowedTables(left_projection->expressions, allowed_tables) ||
        !ExpressionsReferenceOnlyAllowedTables(right_projection->expressions, allowed_tables) ||
        plan->children[0]->children.size() != 1 ||
        plan->children[1]->children.size() != 1) {
        return false;
    }

    std::set<size_t> left_allowed_tables;
    std::set<size_t> right_allowed_tables;
    CollectOutputTables(plan->children[0]->children[0].get(), left_allowed_tables);
    CollectOutputTables(plan->children[1]->children[0].get(), right_allowed_tables);

    if (!FindUnaryLeafRoot(plan->children[0]->children[0].get()) ||
        !FindUnaryLeafRoot(plan->children[1]->children[0].get())) {
        return false;
    }

    std::map<std::string, size_t> left_equalities;
    std::map<std::string, size_t> right_equalities;
    std::map<std::string, ParsedLiftedEquality> rewritten_equalities;
    if (!CollectUnaryBranchEqualities(*left_projection, plan->children[0]->children[0].get(), left_allowed_tables,
                                      left_equalities, &rewritten_equalities) ||
        !CollectUnaryBranchEqualities(*right_projection, plan->children[1]->children[0].get(), right_allowed_tables,
                                      right_equalities, nullptr)) {
        return false;
    }

    if (left_equalities.size() != right_equalities.size()) {
        return false;
    }
    for (const auto& entry : left_equalities) {
        auto right_it = right_equalities.find(entry.first);
        if (right_it == right_equalities.end() || right_it->second != entry.second ||
            entry.second >= setop->output_names.size()) {
            return false;
        }
    }

    std::vector<std::unique_ptr<Expression>> left_lifted_filters;
    std::vector<std::unique_ptr<Expression>> right_lifted_filters;
    if (!PushDownCorrelatedNode(plan->children[0]->children[0], left_allowed_tables, left_lifted_filters) ||
        !PushDownCorrelatedNode(plan->children[1]->children[0], right_allowed_tables, right_lifted_filters) ||
        left_lifted_filters.size() != rewritten_equalities.size() ||
        right_lifted_filters.size() != rewritten_equalities.size()) {
        return false;
    }

    std::vector<std::unique_ptr<Expression>> rewritten_filters;
    for (auto& entry : rewritten_equalities) {
        auto left_it = left_equalities.find(entry.first);
        if (left_it == left_equalities.end() || left_it->second >= setop->output_names.size()) {
            return false;
        }

        const auto out_type = entry.second.outer_expr ? entry.second.outer_expr->return_type : core::LogicalType::Invalid();
        auto equality = MakeBoundComparison(
            "=",
            std::make_unique<BoundColumnRefExpression>(
                ColumnBinding{setop->table_index, ProjectionIndex{left_it->second}},
                "setop",
                setop->output_names[left_it->second],
                out_type),
            std::move(entry.second.outer_expr));
        rewritten_filters.push_back(std::move(equality));
    }

    lifted_filters = std::move(rewritten_filters);
    return true;
}

bool DecorrelateDependentJoin::PushDownOrder(
    std::unique_ptr<LogicalOperator>& plan,
    const std::set<size_t>& allowed_tables,
    std::vector<std::unique_ptr<Expression>>& lifted_filters) {
    auto* order = static_cast<LogicalOrder*>(plan.get());
    if (!OrdersReferenceOnlyAllowedTables(*order, allowed_tables) || plan->children.size() != 1) {
        return false;
    }
    return PushDownCorrelatedNode(plan->children[0], allowed_tables, lifted_filters);
}

bool DecorrelateDependentJoin::PushDownExpandRows(
    std::unique_ptr<LogicalOperator>& plan,
    const std::set<size_t>& allowed_tables,
    std::vector<std::unique_ptr<Expression>>& lifted_filters) {
    auto* expand = static_cast<LogicalExpandRows*>(plan.get());
    if (!ExpressionReferencesAllowedTables(expand->repeat_count.get(), allowed_tables) ||
        plan->children.size() != 1) {
        return false;
    }
    return PushDownCorrelatedNode(plan->children[0], allowed_tables, lifted_filters);
}

bool DecorrelateDependentJoin::PushDownWindow(
    std::unique_ptr<LogicalOperator>& plan,
    const std::set<size_t>& allowed_tables,
    std::vector<std::unique_ptr<Expression>>& lifted_filters) {
    auto* window = static_cast<LogicalWindow*>(plan.get());
    if (!ExpressionsReferenceOnlyAllowedTables(window->partitions, allowed_tables) ||
        plan->children.size() != 1) {
        return false;
    }
    for (const auto& order : window->orders) {
        if (!ExpressionReferencesAllowedTables(order.expression.get(), allowed_tables)) {
            return false;
        }
    }
    for (const auto& we : window->window_exprs) {
        if (!ExpressionsReferenceOnlyAllowedTables(we.args, allowed_tables) ||
            !ExpressionReferencesAllowedTables(we.filter_expr.get(), allowed_tables)) {
            return false;
        }
    }

    std::vector<std::unique_ptr<Expression>> child_lifted_filters;
    if (!PushDownCorrelatedNode(plan->children[0], allowed_tables, child_lifted_filters)) {
        RestoreLiftedFiltersToChild(plan->children[0], plan->estimated_cardinality, child_lifted_filters);
        return false;
    }

    const size_t initial_part_count = window->partitions.size();
    std::set<std::string> partition_fingerprints;
    for (const auto& part : window->partitions) {
        partition_fingerprints.insert(DecorrelatedExpressionFingerprint(part.get()));
    }

    for (const auto& expression : child_lifted_filters) {
        std::unique_ptr<Expression> inner_expr;
        std::unique_ptr<Expression> outer_expr;
        if (ExtractDecorrelatedEquality(expression.get(), allowed_tables, inner_expr, outer_expr)) {
            auto* fn = static_cast<BoundFunctionExpression*>(expression.get());
            if ((fn->bound_fn.IsValid() && fn->bound_fn.provider != core::FunctionProviderKind::NATIVE) ||
                !inner_expr->return_type.SupportsHashEq()) {
                window->partitions.resize(initial_part_count);
                RestoreLiftedFiltersToChild(plan->children[0], plan->estimated_cardinality, child_lifted_filters);
                return false;
            }
            const auto fp = DecorrelatedExpressionFingerprint(inner_expr.get());
            if (partition_fingerprints.insert(fp).second) {
                window->partitions.push_back(std::move(inner_expr));
            }
            continue;
        }
        if (ExpressionReferencesAnyAllowedTable(expression.get(), allowed_tables)) {
            window->partitions.resize(initial_part_count);
            RestoreLiftedFiltersToChild(plan->children[0], plan->estimated_cardinality, child_lifted_filters);
            return false;
        }
    }

    for (auto& expression : child_lifted_filters) {
        lifted_filters.push_back(std::move(expression));
    }
    return true;
}

bool DecorrelateDependentJoin::PushDownLimit(
    std::unique_ptr<LogicalOperator>& plan,
    const std::set<size_t>& allowed_tables,
    std::vector<std::unique_ptr<Expression>>& lifted_filters) {
    auto* limit = static_cast<LogicalLimit*>(plan.get());
    Expression* eff_limit_count = nullptr;
    Expression* eff_limit_offset = nullptr;
    if (!ValidateDecorrelatedLimitSpecs(limit, eff_limit_count, eff_limit_offset) ||
        !ExpressionReferencesAllowedTables(limit->limit_count.get(), allowed_tables) ||
        !ExpressionReferencesAllowedTables(limit->limit_offset.get(), allowed_tables) ||
        plan->children.size() != 1) {
        return false;
    }

    LogicalOperator* base_child = plan->children[0].get();
    if (base_child && base_child->type == LogicalOperatorType::LOGICAL_ORDER) {
        auto* order = static_cast<LogicalOrder*>(base_child);
        if (!OrdersReferenceOnlyAllowedTables(*order, allowed_tables) || order->children.size() != 1) {
            return false;
        }
        base_child = order->children[0].get();
    }

    if (!SubtreeHasCorrelatedReferences(base_child, allowed_tables)) {
        return PushDownCorrelatedNode(plan->children[0], allowed_tables, lifted_filters);
    }

    std::vector<OrderByNode> orders;
    std::unique_ptr<LogicalOperator> child = std::move(plan->children[0]);
    std::unique_ptr<LogicalOperator> order_holder;
    if (child && child->type == LogicalOperatorType::LOGICAL_ORDER) {
        auto* order = static_cast<LogicalOrder*>(child.get());
        orders = CloneDecorrelatedOrders(order->orders);
        order_holder = std::move(child);
        child = std::move(order->children[0]);
    }

    std::vector<std::unique_ptr<Expression>> child_lifted_filters;
    auto restore_child = [&]() {
        if (!child_lifted_filters.empty()) {
            auto restored_filter = std::make_unique<LogicalFilter>();
            restored_filter->estimated_cardinality = child ? child->estimated_cardinality : plan->estimated_cardinality;
            restored_filter->expressions = std::move(child_lifted_filters);
            restored_filter->children.push_back(std::move(child));
            child = std::move(restored_filter);
        }
        if (order_holder) {
            order_holder->children[0] = std::move(child);
            plan->children[0] = std::move(order_holder);
        } else {
            plan->children[0] = std::move(child);
        }
    };

    if (!PushDownCorrelatedNode(child, allowed_tables, child_lifted_filters)) {
        restore_child();
        return false;
    }

    if (eff_limit_count == nullptr && eff_limit_offset == nullptr) {
        if (order_holder) {
            order_holder->children[0] = std::move(child);
            plan = std::move(order_holder);
        } else {
            plan = std::move(child);
        }
        for (auto& expression : child_lifted_filters) {
            lifted_filters.push_back(std::move(expression));
        }
        return true;
    }

    auto rownum_filter = BuildDecorrelatedLimitRowNumberFilter(
        eff_limit_count,
        eff_limit_offset,
        AllocateTableIndex());
    if (!rownum_filter) {
        next_table_index_--;
        restore_child();
        return false;
    }

    std::vector<std::unique_ptr<Expression>> partitions;
    std::set<std::string> partition_fingerprints;
    for (const auto& expression : child_lifted_filters) {
        std::set<size_t> referenced_tables;
        CollectReferencedTables(expression.get(), referenced_tables);

        bool has_allowed_ref = false;
        for (auto table_index : referenced_tables) {
            if (allowed_tables.find(table_index) != allowed_tables.end()) {
                has_allowed_ref = true;
                break;
            }
        }

        std::unique_ptr<Expression> inner_expr;
        std::unique_ptr<Expression> outer_expr;
        if (ExtractDecorrelatedEquality(expression.get(), allowed_tables, inner_expr, outer_expr)) {
            auto* fn = static_cast<BoundFunctionExpression*>(expression.get());
            if ((fn->bound_fn.IsValid() && fn->bound_fn.provider != core::FunctionProviderKind::NATIVE) ||
                !inner_expr->return_type.SupportsHashEq()) {
                next_table_index_--;
                restore_child();
                return false;
            }
            const auto fp = DecorrelatedExpressionFingerprint(inner_expr.get());
            if (partition_fingerprints.insert(fp).second) {
                partitions.push_back(std::move(inner_expr));
            }
            continue;
        }
        if (has_allowed_ref) {
            next_table_index_--;
            restore_child();
            return false;
        }
    }

    if (partitions.empty()) {
        next_table_index_--;
        restore_child();
        return false;
    }

    const TableIndex window_table_index{next_table_index_ - 1};
    const bool use_rank = limit->limit_with_ties;
    auto window = std::make_unique<LogicalWindow>(window_table_index);
    window->estimated_cardinality = child->estimated_cardinality;
    WindowExprNode wn;
    wn.function_name = use_rank ? "rank" : "row_number";
    wn.kind = use_rank ? WindowFunctionKind::RANK : WindowFunctionKind::ROW_NUMBER;
    wn.return_type = core::LogicalType::Bigint();
    wn.output_name = "limit_rownum";
    window->function_names.push_back(wn.function_name);
    window->output_names.push_back(wn.output_name);
    window->window_exprs.push_back(std::move(wn));
    window->partitions = std::move(partitions);
    window->orders = std::move(orders);
    window->children.push_back(std::move(child));

    auto filter = std::make_unique<LogicalFilter>();
    filter->estimated_cardinality = plan->estimated_cardinality;
    filter->expressions.push_back(std::move(rownum_filter));
    filter->children.push_back(std::move(window));
    plan = std::move(filter);

    for (auto& expression : child_lifted_filters) {
        lifted_filters.push_back(std::move(expression));
    }
    return true;
}

bool DecorrelateDependentJoin::PushDownJoin(
    std::unique_ptr<LogicalOperator>& plan,
    const std::set<size_t>& allowed_tables,
    std::vector<std::unique_ptr<Expression>>& lifted_filters) {
    auto* join = static_cast<LogicalComparisonJoin*>(plan.get());
    if (join->dependent || plan->children.size() != 2) {
        return false;
    }

    std::set<size_t> semi_join_hidden_tables;
    std::map<std::pair<size_t, size_t>, ColumnBinding> semi_join_replacements;
    if (!BuildSemiJoinVisibleBindingReplacements(*join, semi_join_hidden_tables, semi_join_replacements) ||
        !RewriteSemiJoinExpressionsToVisibleOutputs(
            semi_join_hidden_tables, semi_join_replacements, join->conditions, true)) {
        return false;
    }

    bool left_has_correlation = SubtreeHasCorrelatedReferences(plan->children[0].get(), allowed_tables);
    bool right_has_correlation = SubtreeHasCorrelatedReferences(plan->children[1].get(), allowed_tables);
    bool join_conditions_are_local = ExpressionsReferenceOnlyAllowedTables(join->conditions, allowed_tables);

    // Correlated predicates inside an outer join ON clause are not safe to lift into
    // the parent dependent-join condition set in this simplified rewrite model.
    if (IsOuterJoinType(join->join_type) && !join_conditions_are_local) {
        return false;
    }

    std::vector<std::unique_ptr<Expression>> local_lifted_filters;
    switch (join->join_type) {
        case JOIN_INNER:
            if ((left_has_correlation &&
                 !PushDownCorrelatedNode(plan->children[0], allowed_tables, local_lifted_filters)) ||
                (right_has_correlation &&
                 !PushDownCorrelatedNode(plan->children[1], allowed_tables, local_lifted_filters))) {
                return false;
            }
            break;
        case JOIN_LEFT:
            if (right_has_correlation) {
                return false;
            }
            if (left_has_correlation &&
                !PushDownCorrelatedNode(plan->children[0], allowed_tables, local_lifted_filters)) {
                return false;
            }
            break;
        case JOIN_RIGHT:
            if (left_has_correlation) {
                return false;
            }
            if (right_has_correlation &&
                !PushDownCorrelatedNode(plan->children[1], allowed_tables, local_lifted_filters)) {
                return false;
            }
            break;
        case JOIN_FULL:
            if (left_has_correlation || right_has_correlation) {
                return false;
            }
            break;
        default:
            if (!PushDownCorrelatedNode(plan->children[0], allowed_tables, local_lifted_filters) ||
                !PushDownCorrelatedNode(plan->children[1], allowed_tables, local_lifted_filters)) {
                return false;
            }
            break;
    }

    ExtractCorrelatedExpressions(join->conditions, allowed_tables, local_lifted_filters);
    KeepSemiJoinHiddenLiftedFiltersOnRight(allowed_tables, *join, plan->children[1], local_lifted_filters);
    if (!RewriteSemiJoinExpressionsToVisibleOutputs(
            semi_join_hidden_tables, semi_join_replacements, local_lifted_filters, false)) {
        return false;
    }
    for (auto& expression : local_lifted_filters) {
        lifted_filters.push_back(std::move(expression));
    }
    if (plan->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
        join->join_type == JOIN_INNER &&
        join->conditions.empty()) {
        auto cross = std::make_unique<LogicalCrossProduct>();
        cross->estimated_cardinality = plan->estimated_cardinality;
        cross->children.push_back(std::move(plan->children[0]));
        cross->children.push_back(std::move(plan->children[1]));
        plan = std::move(cross);
    }
    return true;
}

bool DecorrelateDependentJoin::PushDownCrossProduct(
    std::unique_ptr<LogicalOperator>& plan,
    const std::set<size_t>& allowed_tables,
    std::vector<std::unique_ptr<Expression>>& lifted_filters) {
    if (plan->children.size() != 2) {
        return false;
    }

    bool left_has_correlation = SubtreeHasCorrelatedReferences(plan->children[0].get(), allowed_tables);
    bool right_has_correlation = SubtreeHasCorrelatedReferences(plan->children[1].get(), allowed_tables);

    std::vector<std::unique_ptr<Expression>> local_lifted_filters;
    if ((left_has_correlation &&
         !PushDownCorrelatedNode(plan->children[0], allowed_tables, local_lifted_filters)) ||
        (right_has_correlation &&
         !PushDownCorrelatedNode(plan->children[1], allowed_tables, local_lifted_filters))) {
        return false;
    }

    for (auto& expression : local_lifted_filters) {
        lifted_filters.push_back(std::move(expression));
    }
    return true;
}

bool DecorrelateDependentJoin::PushDownCorrelatedNode(
    std::unique_ptr<LogicalOperator>& plan,
    const std::set<size_t>& allowed_tables,
    std::vector<std::unique_ptr<Expression>>& lifted_filters) {
    if (!plan) {
        return true;
    }

    switch (plan->type) {
        case LogicalOperatorType::LOGICAL_FILTER:
            return PushDownFilter(plan, allowed_tables, lifted_filters);
        case LogicalOperatorType::LOGICAL_PROJECTION:
            return PushDownProjection(plan, allowed_tables, lifted_filters);
        case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
            return PushDownAggregate(plan, allowed_tables, lifted_filters);
        case LogicalOperatorType::LOGICAL_DISTINCT:
            return PushDownDistinct(plan, allowed_tables, lifted_filters);
        case LogicalOperatorType::LOGICAL_SET_OPERATION:
            return PushDownSetOperation(plan, allowed_tables, lifted_filters);
        case LogicalOperatorType::LOGICAL_ORDER:
            return PushDownOrder(plan, allowed_tables, lifted_filters);
        case LogicalOperatorType::LOGICAL_WINDOW:
            return PushDownWindow(plan, allowed_tables, lifted_filters);
        case LogicalOperatorType::LOGICAL_LIMIT:
            return PushDownLimit(plan, allowed_tables, lifted_filters);
        case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
            return PushDownExpandRows(plan, allowed_tables, lifted_filters);
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
        case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
        case LogicalOperatorType::LOGICAL_DELIM_JOIN:
            return PushDownJoin(plan, allowed_tables, lifted_filters);
        case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
            return PushDownCrossProduct(plan, allowed_tables, lifted_filters);
        case LogicalOperatorType::LOGICAL_GET:
            return PushDownGet(plan, allowed_tables, lifted_filters);
        case LogicalOperatorType::LOGICAL_DELIM_GET:
        case LogicalOperatorType::LOGICAL_DUMMY:
        case LogicalOperatorType::LOGICAL_VALUES:
            return true;
        default:
            return false;
    }
}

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
            if (!j->dependent && dj->perform_delim) {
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

bool DecorrelateDependentJoin::FlattenDependentJoinWithDelimGet(
    std::unique_ptr<LogicalOperator>& plan,
    std::set<std::pair<size_t, size_t>>& out_zero_counts,
    std::map<std::pair<size_t, size_t>, EmptyGroupFallback>& out_empty_fallbacks) {
    out_zero_counts.clear();
    out_empty_fallbacks.clear();
    if (!plan ||
        (plan->type != LogicalOperatorType::LOGICAL_DEPENDENT_JOIN &&
         plan->type != LogicalOperatorType::LOGICAL_DELIM_JOIN) ||
        plan->children.size() != 2 || !plan->children[0] || !plan->children[1]) {
        return false;
    }

    auto* dependent_join = static_cast<LogicalDependentJoin*>(plan.get());
    if (!dependent_join->dependent) {
        return false;
    }
    if (dependent_join->join_type == JOIN_MARK && !dependent_join->conditions.empty()) {
        return false;
    }

    std::set<size_t> exposed_left_tables;
    CollectExposedOutputTables(plan->children[0].get(), exposed_left_tables);
    if (exposed_left_tables.empty()) {
        return false;
    }

    std::vector<LogicalProjection*> top_proj_chain;
    LogicalAggregate* top_ungrouped_agg = FindTopUngroupedAggregate(plan->children[1].get(), &top_proj_chain);
    if (top_ungrouped_agg != nullptr) {
        if (dependent_join->join_type == JOIN_LEFT && !dependent_join->conditions.empty()) {
            return false;
        }
        if (dependent_join->join_type != JOIN_SINGLE &&
            dependent_join->join_type != JOIN_INNER &&
            dependent_join->join_type != JOIN_LEFT) {
            return false;
        }
        std::set<size_t> cur_valid_tables = exposed_left_tables;
        cur_valid_tables.insert(top_ungrouped_agg->aggregate_index.index);
        for (auto it = top_proj_chain.rbegin(); it != top_proj_chain.rend(); ++it) {
            LogicalProjection* proj = *it;
            for (const auto& expr : proj->expressions) {
                if (!IsSafeEmptyGroupEvalExpr(expr.get(), cur_valid_tables)) {
                    return false;
                }
            }
            cur_valid_tables = {proj->table_index.index};
        }
    } else if (dependent_join->join_type != JOIN_INNER &&
               dependent_join->join_type != JOIN_LEFT &&
               dependent_join->join_type != JOIN_SINGLE &&
               dependent_join->join_type != JOIN_SEMI &&
               dependent_join->join_type != JOIN_ANTI &&
               dependent_join->join_type != JOIN_MARK) {
        return false;
    }

    std::vector<OuterColDesc> outer_descs;
    CollectOuterColumnDescriptors(plan->children[1].get(), exposed_left_tables, outer_descs);
    if (top_ungrouped_agg == nullptr && !dependent_join->conditions.empty()) {
        for (const auto& cond : dependent_join->conditions) {
            VisitColumnRefsInExpression(cond.get(), [&](BoundColumnRefExpression* cr) {
                if (exposed_left_tables.count(cr->binding.table_index.index) == 0) {
                    return;
                }
                for (const auto& existing : outer_descs) {
                    if (existing.binding.table_index.index == cr->binding.table_index.index &&
                        existing.binding.column_index.index == cr->binding.column_index.index) {
                        return;
                    }
                }
                OuterColDesc d;
                d.binding = cr->binding;
                d.name = cr->column_name.empty() ? ("outer" + std::to_string(outer_descs.size() + 1)) : cr->column_name;
                d.type = cr->return_type;
                outer_descs.push_back(std::move(d));
            });
        }
    }
    if (outer_descs.empty()) {
        return false;
    }
    for (const auto& od : outer_descs) {
        if (!od.type.IsValid() || !od.type.SupportsHashEq()) {
            return false;
        }
    }

    if (!CanPushDownDelimGet(plan->children[1].get(), top_ungrouped_agg != nullptr, exposed_left_tables)) {
        return false;
    }

    /* Separate pre-existing join conditions before mutating the right subtree so
     * regular SQL predicates are never evaluated under null_keys_match = true. */
    std::vector<std::unique_ptr<Expression>> post_inner_filters;
    if (!dependent_join->conditions.empty()) {
        if (dependent_join->join_type == JOIN_INNER) {
            post_inner_filters = std::move(dependent_join->conditions);
            dependent_join->conditions.clear();
        } else if (top_ungrouped_agg == nullptr &&
                   (dependent_join->join_type == JOIN_LEFT ||
                    dependent_join->join_type == JOIN_SEMI ||
                    dependent_join->join_type == JOIN_ANTI)) {
            auto wrapped_filter = std::make_unique<LogicalFilter>();
            wrapped_filter->estimated_cardinality = plan->children[1]->estimated_cardinality;
            wrapped_filter->expressions = std::move(dependent_join->conditions);
            wrapped_filter->children.push_back(std::move(plan->children[1]));
            plan->children[1] = std::move(wrapped_filter);
            dependent_join->conditions.clear();
        }
    }

    /* Snapshot ungrouped aggregate empty-group metadata BEFORE PushDownDelimGet
     * appends correlated delim columns onto top_proj / top_ungrouped_agg. */
    bool originally_ungrouped = (top_ungrouped_agg != nullptr);
    size_t top_proj_orig_expr_count = top_proj_chain.empty() ? 0 : top_proj_chain.front()->expressions.size();
    std::set<std::pair<size_t, size_t>> ungrouped_count_bindings;
    std::map<std::pair<size_t, size_t>, std::unique_ptr<Expression>> agg_empty_defaults;
    std::vector<std::pair<size_t, std::unique_ptr<Expression>>> fallback_top_proj_entries;
    if (originally_ungrouped) {
        for (size_t idx = 0; idx < top_ungrouped_agg->expressions.size(); ++idx) {
            if (!top_ungrouped_agg->expressions[idx] ||
                top_ungrouped_agg->expressions[idx]->type != ExpressionType::BOUND_AGGREGATE) {
                continue;
            }
            auto* agg_expr = static_cast<BoundAggregateExpression*>(top_ungrouped_agg->expressions[idx].get());
            const std::pair<size_t, size_t> key{top_ungrouped_agg->aggregate_index.index, idx};
            const core::LogicalType ret_t = agg_expr->return_type;
            if (IsCountAggregateExpr(agg_expr)) {
                ungrouped_count_bindings.insert(key);
                const core::LogicalType cnt_t = ret_t.IsValid() ? ret_t : core::LogicalType::Bigint();
                agg_empty_defaults[key] = std::make_unique<BoundConstantExpression>(core::Value::Zero(cnt_t));
            } else {
                agg_empty_defaults[key] = std::make_unique<BoundConstantExpression>(core::Value::Null(ret_t));
            }
        }
        if (top_proj_chain.empty()) {
            out_zero_counts = ungrouped_count_bindings;
        } else {
            std::map<std::pair<size_t, size_t>, std::unique_ptr<Expression>> layer_owned;
            std::map<std::pair<size_t, size_t>, Expression*> layer_ptrs;
            for (auto it = top_proj_chain.rbegin(); it != top_proj_chain.rend(); ++it) {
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

            LogicalProjection* top_proj = top_proj_chain.front();
            for (size_t p = 0; p < top_proj_orig_expr_count; ++p) {
                const std::pair<size_t, size_t> out_key{top_proj->table_index.index, p};
                Expression* composed = layer_ptrs[out_key];
                if (!composed) {
                    continue;
                }
                if (composed->type == ExpressionType::BOUND_COLUMN_REF) {
                    const auto* cr = static_cast<const BoundColumnRefExpression*>(composed);
                    if (ungrouped_count_bindings.count(
                            {cr->binding.table_index.index, cr->binding.column_index.index})) {
                        out_zero_counts.insert(out_key);
                    }
                    continue;
                }
                auto empty_expr = CloneExpressionWithExpressionReplacements(composed, default_ptrs);
                if (empty_expr) {
                    if (top_proj->expressions[p] && top_proj->expressions[p]->return_type.IsValid()) {
                        empty_expr->return_type = top_proj->expressions[p]->return_type;
                    }
                    fallback_top_proj_entries.emplace_back(p, std::move(empty_expr));
                }
            }
        }
    }

    /* Compute delim_get cardinality from the outer relation statistics. */
    RelationStatisticsHelper statistics_helper(stats_provider_);
    auto outer_stats = statistics_helper.Extract(*plan->children[0]);
    size_t delim_cardinality = std::max<size_t>(1, outer_stats.cardinality);
    double correlated_distinct = 1.0;
    bool used_outer_stats = false;
    for (const auto& od : outer_descs) {
        auto distinct_upper_bound = FindBindingDistinctUpperBound(
            *plan->children[0], od.binding, statistics_helper);
        if (distinct_upper_bound == 0) {
            auto column = statistics_helper.LookupColumnStats(outer_stats, od.binding);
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

    auto make_delim_get = [&](std::vector<ColumnBinding>& out_bindings) -> std::unique_ptr<LogicalDelimGet> {
        const TableIndex delim_ti = AllocateTableIndex();
        auto dg = std::make_unique<LogicalDelimGet>(delim_ti);
        dg->estimated_cardinality = delim_cardinality;
        out_bindings.clear();
        out_bindings.reserve(outer_descs.size());
        for (size_t i = 0; i < outer_descs.size(); ++i) {
            ColumnBinding b{delim_ti, ProjectionIndex{i}};
            dg->correlated_columns.push_back(b);
            dg->outer_bindings.push_back(outer_descs[i].binding);
            dg->output_names.push_back(outer_descs[i].name);
            dg->output_types.push_back(outer_descs[i].type);
            out_bindings.push_back(b);
        }
        return dg;
    };

    auto build_replacements = [&](const std::vector<ColumnBinding>& delim_bindings) {
        std::map<std::pair<size_t, size_t>, ColumnBinding> map;
        for (size_t i = 0; i < outer_descs.size(); ++i) {
            map[{outer_descs[i].binding.table_index.index, outer_descs[i].binding.column_index.index}] =
                delim_bindings[i];
        }
        return map;
    };

    std::function<bool(std::unique_ptr<LogicalOperator>&, bool, std::vector<ColumnBinding>&)> push_down =
        [&](std::unique_ptr<LogicalOperator>& node,
            bool allow_ungrouped_agg,
            std::vector<ColumnBinding>& out_delim_bindings) -> bool {
            if (!node) {
                return false;
            }
            switch (node->type) {
                case LogicalOperatorType::LOGICAL_DUMMY: {
                    auto dg = make_delim_get(out_delim_bindings);
                    const auto* dummy = static_cast<const LogicalDummyScan*>(node.get());
                    if (SubtreeReferencesAnyTable(plan->children[1].get(), {dummy->table_index.index})) {
                        auto cp = std::make_unique<LogicalCrossProduct>();
                        cp->estimated_cardinality = delim_cardinality;
                        cp->children.push_back(std::move(node));
                        cp->children.push_back(std::move(dg));
                        node = std::move(cp);
                    } else {
                        node = std::move(dg);
                    }
                    return true;
                }
                case LogicalOperatorType::LOGICAL_GET: {
                    auto* get = static_cast<LogicalGet*>(node.get());
                    std::vector<std::unique_ptr<Expression>> corr_filters;
                    std::vector<std::unique_ptr<Expression>> keep_filters;
                    SplitConjunctions(get->filters);
                    for (auto& f : get->filters) {
                        if (ExprReferencesAnyTable(f.get(), exposed_left_tables)) {
                            corr_filters.push_back(std::move(f));
                        } else {
                            keep_filters.push_back(std::move(f));
                        }
                    }
                    get->filters = std::move(keep_filters);
                    auto dg = make_delim_get(out_delim_bindings);
                    auto cp = std::make_unique<LogicalCrossProduct>();
                    cp->estimated_cardinality = std::max<size_t>(1, node->estimated_cardinality) * delim_cardinality;
                    cp->children.push_back(std::move(node));
                    cp->children.push_back(std::move(dg));
                    node = std::move(cp);
                    if (!corr_filters.empty()) {
                        auto rep = build_replacements(out_delim_bindings);
                        for (auto& f : corr_filters) {
                            RewriteExprBindingsInPlace(f.get(), rep);
                        }
                        auto flt = std::make_unique<LogicalFilter>();
                        flt->estimated_cardinality = node->estimated_cardinality;
                        flt->expressions = std::move(corr_filters);
                        flt->children.push_back(std::move(node));
                        node = std::move(flt);
                    }
                    return true;
                }
                case LogicalOperatorType::LOGICAL_VALUES:
                case LogicalOperatorType::LOGICAL_CTE_REF:
                case LogicalOperatorType::LOGICAL_DELIM_GET: {
                    auto dg = make_delim_get(out_delim_bindings);
                    auto cp = std::make_unique<LogicalCrossProduct>();
                    cp->estimated_cardinality = std::max<size_t>(1, node->estimated_cardinality) * delim_cardinality;
                    cp->children.push_back(std::move(node));
                    cp->children.push_back(std::move(dg));
                    node = std::move(cp);
                    return true;
                }
                case LogicalOperatorType::LOGICAL_FILTER: {
                    auto* flt = static_cast<LogicalFilter*>(node.get());
                    if (flt->children.size() != 1 || !push_down(flt->children[0], false, out_delim_bindings)) {
                        return false;
                    }
                    auto rep = build_replacements(out_delim_bindings);
                    for (auto& expr : flt->expressions) {
                        RewriteExprBindingsInPlace(expr.get(), rep);
                    }
                    return true;
                }
                case LogicalOperatorType::LOGICAL_PROJECTION: {
                    auto* proj = static_cast<LogicalProjection*>(node.get());
                    if (proj->children.size() != 1 ||
                        !push_down(proj->children[0], allow_ungrouped_agg, out_delim_bindings)) {
                        return false;
                    }
                    auto rep = build_replacements(out_delim_bindings);
                    for (auto& expr : proj->expressions) {
                        RewriteExprBindingsInPlace(expr.get(), rep);
                    }
                    for (size_t i = 0; i < out_delim_bindings.size(); ++i) {
                        const ColumnBinding src_b = out_delim_bindings[i];
                        ssize_t existing_idx = -1;
                        for (size_t p = 0; p < proj->expressions.size(); ++p) {
                            if (proj->expressions[p] &&
                                proj->expressions[p]->type == ExpressionType::BOUND_COLUMN_REF) {
                                const auto* cr = static_cast<const BoundColumnRefExpression*>(proj->expressions[p].get());
                                if (cr->binding.table_index.index == src_b.table_index.index &&
                                    cr->binding.column_index.index == src_b.column_index.index) {
                                    existing_idx = static_cast<ssize_t>(p);
                                    break;
                                }
                            }
                        }
                        if (existing_idx < 0) {
                            existing_idx = static_cast<ssize_t>(proj->expressions.size());
                            proj->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
                                src_b, "delim", outer_descs[i].name, outer_descs[i].type));
                            proj->output_names.push_back(outer_descs[i].name);
                        }
                        out_delim_bindings[i] = ColumnBinding{
                            proj->table_index, ProjectionIndex{static_cast<size_t>(existing_idx)}};
                    }
                    return true;
                }
                case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
                    auto* agg = static_cast<LogicalAggregate*>(node.get());
                    if (agg->children.size() != 1 || (agg->groups.empty() && !allow_ungrouped_agg)) {
                        return false;
                    }
                    if (!push_down(agg->children[0], false, out_delim_bindings)) {
                        return false;
                    }
                    auto rep = build_replacements(out_delim_bindings);
                    for (auto& g : agg->groups) {
                        RewriteExprBindingsInPlace(g.get(), rep);
                    }
                    for (auto& e : agg->expressions) {
                        RewriteExprBindingsInPlace(e.get(), rep);
                    }
                    for (size_t i = 0; i < out_delim_bindings.size(); ++i) {
                        const ColumnBinding src_b = out_delim_bindings[i];
                        ssize_t existing_grp = -1;
                        for (size_t g = 0; g < agg->groups.size(); ++g) {
                            if (agg->groups[g] && agg->groups[g]->type == ExpressionType::BOUND_COLUMN_REF) {
                                const auto* cr = static_cast<const BoundColumnRefExpression*>(agg->groups[g].get());
                                if (cr->binding.table_index.index == src_b.table_index.index &&
                                    cr->binding.column_index.index == src_b.column_index.index) {
                                    existing_grp = static_cast<ssize_t>(g);
                                    break;
                                }
                            }
                        }
                        if (existing_grp < 0) {
                            existing_grp = static_cast<ssize_t>(agg->groups.size());
                            agg->groups.push_back(std::make_unique<BoundColumnRefExpression>(
                                src_b, "delim", outer_descs[i].name, outer_descs[i].type));
                            agg->group_names.push_back(outer_descs[i].name);
                        }
                        out_delim_bindings[i] = ColumnBinding{
                            agg->group_index, ProjectionIndex{static_cast<size_t>(existing_grp)}};
                    }
                    return true;
                }
                case LogicalOperatorType::LOGICAL_DISTINCT: {
                    auto* distinct = static_cast<LogicalDistinct*>(node.get());
                    if (distinct->children.size() != 1 || !push_down(distinct->children[0], false, out_delim_bindings)) {
                        return false;
                    }
                    auto rep = build_replacements(out_delim_bindings);
                    for (auto& e : distinct->expressions) {
                        RewriteExprBindingsInPlace(e.get(), rep);
                    }
                    std::set<std::pair<size_t, size_t>> seen_dist;
                    for (const auto& e : distinct->expressions) {
                        if (e && e->type == ExpressionType::BOUND_COLUMN_REF) {
                            const auto* cr = static_cast<const BoundColumnRefExpression*>(e.get());
                            seen_dist.insert({cr->binding.table_index.index, cr->binding.column_index.index});
                        }
                    }
                    for (size_t i = 0; i < out_delim_bindings.size(); ++i) {
                        const auto& b = out_delim_bindings[i];
                        if (seen_dist.insert({b.table_index.index, b.column_index.index}).second) {
                            distinct->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
                                b, "delim", outer_descs[i].name, outer_descs[i].type));
                        }
                    }
                    return true;
                }
                case LogicalOperatorType::LOGICAL_ORDER: {
                    auto* ord = static_cast<LogicalOrder*>(node.get());
                    if (ord->children.size() != 1 || !push_down(ord->children[0], false, out_delim_bindings)) {
                        return false;
                    }
                    auto rep = build_replacements(out_delim_bindings);
                    for (auto& o : ord->orders) {
                        RewriteExprBindingsInPlace(o.expression.get(), rep);
                    }
                    return true;
                }
                case LogicalOperatorType::LOGICAL_WINDOW: {
                    auto* win = static_cast<LogicalWindow*>(node.get());
                    if (win->children.size() != 1 || !push_down(win->children[0], false, out_delim_bindings)) {
                        return false;
                    }
                    auto rep = build_replacements(out_delim_bindings);
                    for (auto& p : win->partitions) {
                        RewriteExprBindingsInPlace(p.get(), rep);
                    }
                    for (auto& o : win->orders) {
                        RewriteExprBindingsInPlace(o.expression.get(), rep);
                    }
                    for (auto& we : win->window_exprs) {
                        for (auto& a : we.args) {
                            RewriteExprBindingsInPlace(a.get(), rep);
                        }
                        RewriteExprBindingsInPlace(we.filter_expr.get(), rep);
                    }
                    std::set<std::pair<size_t, size_t>> seen_parts;
                    for (const auto& p : win->partitions) {
                        if (p && p->type == ExpressionType::BOUND_COLUMN_REF) {
                            const auto* cr = static_cast<const BoundColumnRefExpression*>(p.get());
                            seen_parts.insert({cr->binding.table_index.index, cr->binding.column_index.index});
                        }
                    }
                    for (size_t i = 0; i < out_delim_bindings.size(); ++i) {
                        const auto& b = out_delim_bindings[i];
                        if (seen_parts.insert({b.table_index.index, b.column_index.index}).second) {
                            win->partitions.push_back(std::make_unique<BoundColumnRefExpression>(
                                b, "delim", outer_descs[i].name, outer_descs[i].type));
                        }
                    }
                    return true;
                }
                case LogicalOperatorType::LOGICAL_EXPAND_ROWS: {
                    auto* exp = static_cast<LogicalExpandRows*>(node.get());
                    if (exp->children.size() != 1 || !push_down(exp->children[0], false, out_delim_bindings)) {
                        return false;
                    }
                    auto rep = build_replacements(out_delim_bindings);
                    RewriteExprBindingsInPlace(exp->repeat_count.get(), rep);
                    return true;
                }
                case LogicalOperatorType::LOGICAL_LIMIT: {
                    auto* lim = static_cast<LogicalLimit*>(node.get());
                    Expression* eff_count = nullptr;
                    Expression* eff_offset = nullptr;
                    if (!ValidateDecorrelatedLimitSpecs(lim, eff_count, eff_offset)) {
                        return false;
                    }
                    std::vector<OrderByNode> orders;
                    std::unique_ptr<LogicalOperator> base = std::move(lim->children[0]);
                    std::unique_ptr<LogicalOperator> order_holder;
                    if (base && base->type == LogicalOperatorType::LOGICAL_ORDER) {
                        auto* ord = static_cast<LogicalOrder*>(base.get());
                        orders = CloneDecorrelatedOrders(ord->orders);
                        order_holder = std::move(base);
                        base = std::move(ord->children[0]);
                    }
                    if (!push_down(base, false, out_delim_bindings)) {
                        return false;
                    }
                    auto rep = build_replacements(out_delim_bindings);
                    for (auto& o : orders) {
                        RewriteExprBindingsInPlace(o.expression.get(), rep);
                    }
                    if (eff_count == nullptr && eff_offset == nullptr) {
                        if (order_holder) {
                            auto* ord = static_cast<LogicalOrder*>(order_holder.get());
                            ord->orders = std::move(orders);
                            ord->children[0] = std::move(base);
                            node = std::move(order_holder);
                        } else {
                            node = std::move(base);
                        }
                        return true;
                    }
                    const TableIndex win_ti = AllocateTableIndex();
                    auto rownum_filter = BuildDecorrelatedLimitRowNumberFilter(eff_count, eff_offset, win_ti);
                    if (!rownum_filter) {
                        return false;
                    }
                    auto win = std::make_unique<LogicalWindow>(win_ti);
                    win->estimated_cardinality = base->estimated_cardinality;
                    const bool use_rank = lim->limit_with_ties;
                    WindowExprNode wn;
                    wn.function_name = use_rank ? "rank" : "row_number";
                    wn.kind = use_rank ? WindowFunctionKind::RANK : WindowFunctionKind::ROW_NUMBER;
                    wn.return_type = core::LogicalType::Bigint();
                    wn.output_name = "limit_rownum";
                    win->function_names.push_back(wn.function_name);
                    win->output_names.push_back(wn.output_name);
                    win->window_exprs.push_back(std::move(wn));
                    for (size_t i = 0; i < out_delim_bindings.size(); ++i) {
                        win->partitions.push_back(std::make_unique<BoundColumnRefExpression>(
                            out_delim_bindings[i], "delim", outer_descs[i].name, outer_descs[i].type));
                    }
                    win->orders = std::move(orders);
                    win->children.push_back(std::move(base));

                    auto flt = std::make_unique<LogicalFilter>();
                    flt->estimated_cardinality = node->estimated_cardinality;
                    flt->expressions.push_back(std::move(rownum_filter));
                    flt->children.push_back(std::move(win));
                    node = std::move(flt);
                    return true;
                }
                case LogicalOperatorType::LOGICAL_CROSS_PRODUCT: {
                    if (node->children.size() != 2) {
                        return false;
                    }
                    const bool left_corr = SubtreeReferencesAnyTable(node->children[0].get(), exposed_left_tables);
                    const bool right_corr = SubtreeReferencesAnyTable(node->children[1].get(), exposed_left_tables);
                    if (left_corr && right_corr) {
                        std::vector<ColumnBinding> left_delim;
                        std::vector<ColumnBinding> right_delim;
                        if (!push_down(node->children[0], false, left_delim) ||
                            !push_down(node->children[1], false, right_delim)) {
                            return false;
                        }
                        auto eq_join = std::make_unique<LogicalComparisonJoin>(JOIN_INNER);
                        eq_join->null_keys_match = true;
                        eq_join->estimated_cardinality = node->estimated_cardinality;
                        eq_join->children.push_back(std::move(node->children[0]));
                        eq_join->children.push_back(std::move(node->children[1]));
                        for (size_t i = 0; i < outer_descs.size(); ++i) {
                            auto lref = std::make_unique<BoundColumnRefExpression>(
                                left_delim[i], "delim", outer_descs[i].name, outer_descs[i].type);
                            auto rref = std::make_unique<BoundColumnRefExpression>(
                                right_delim[i], "delim", outer_descs[i].name, outer_descs[i].type);
                            eq_join->conditions.push_back(
                                MakeBoundComparison("=", std::move(lref), std::move(rref)));
                        }
                        node = std::move(eq_join);
                        out_delim_bindings = std::move(left_delim);
                        return true;
                    }
                    if (right_corr) {
                        return push_down(node->children[1], false, out_delim_bindings);
                    }
                    return push_down(node->children[0], false, out_delim_bindings);
                }
                case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
                case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
                case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
                    auto* join = static_cast<LogicalComparisonJoin*>(node.get());
                    if (join->children.size() != 2) {
                        return false;
                    }
                    if (join->dependent) {
                        auto* dep = static_cast<LogicalDependentJoin*>(node.get());
                        if (!push_down(dep->children[0], false, out_delim_bindings)) {
                            return false;
                        }
                        auto rep = build_replacements(out_delim_bindings);
                        for (auto& cond : dep->conditions) {
                            RewriteExprBindingsInPlace(cond.get(), rep);
                        }
                        RewriteSubtreeBindingsInPlace(dep->children[1].get(), rep);
                        for (const auto& new_b : out_delim_bindings) {
                            if (!SubtreeReferencesBinding(dep->children[1].get(), new_b)) {
                                continue;
                            }
                            bool already = false;
                            for (const auto& cur_b : dep->correlated_columns) {
                                if (cur_b.table_index.index == new_b.table_index.index &&
                                    cur_b.column_index.index == new_b.column_index.index) {
                                    already = true;
                                    break;
                                }
                            }
                            if (!already) {
                                dep->correlated_columns.push_back(new_b);
                            }
                        }
                        dep->perform_delim = !dep->correlated_columns.empty();
                        return true;
                    }
                    const bool left_corr = SubtreeReferencesAnyTable(join->children[0].get(), exposed_left_tables);
                    const bool right_corr = SubtreeReferencesAnyTable(join->children[1].get(), exposed_left_tables);
                    if (join->join_type == JOIN_RIGHT) {
                        if (left_corr || !push_down(join->children[1], false, out_delim_bindings)) {
                            return false;
                        }
                        auto rep = build_replacements(out_delim_bindings);
                        for (auto& cond : join->conditions) {
                            RewriteExprBindingsInPlace(cond.get(), rep);
                        }
                        return true;
                    }
                    if (join->join_type != JOIN_INNER) {
                        if (right_corr || !push_down(join->children[0], false, out_delim_bindings)) {
                            return false;
                        }
                        auto rep = build_replacements(out_delim_bindings);
                        for (auto& cond : join->conditions) {
                            RewriteExprBindingsInPlace(cond.get(), rep);
                        }
                        return true;
                    }
                    if (left_corr && right_corr) {
                        std::vector<ColumnBinding> left_delim;
                        std::vector<ColumnBinding> right_delim;
                        if (!push_down(join->children[0], false, left_delim) ||
                            !push_down(join->children[1], false, right_delim)) {
                            return false;
                        }
                        std::vector<std::unique_ptr<Expression>> orig_conds = std::move(join->conditions);
                        join->conditions.clear();
                        auto rep = build_replacements(left_delim);
                        for (auto& cond : orig_conds) {
                            RewriteExprBindingsInPlace(cond.get(), rep);
                        }
                        join->null_keys_match = true;
                        for (size_t i = 0; i < outer_descs.size(); ++i) {
                            auto lref = std::make_unique<BoundColumnRefExpression>(
                                left_delim[i], "delim", outer_descs[i].name, outer_descs[i].type);
                            auto rref = std::make_unique<BoundColumnRefExpression>(
                                right_delim[i], "delim", outer_descs[i].name, outer_descs[i].type);
                            join->conditions.push_back(
                                MakeBoundComparison("=", std::move(lref), std::move(rref)));
                        }
                        if (!orig_conds.empty()) {
                            auto flt = std::make_unique<LogicalFilter>();
                            flt->estimated_cardinality = node->estimated_cardinality;
                            flt->expressions = std::move(orig_conds);
                            flt->children.push_back(std::move(node));
                            node = std::move(flt);
                        }
                        out_delim_bindings = std::move(left_delim);
                        return true;
                    }
                    std::unique_ptr<LogicalOperator>& chosen = right_corr ? join->children[1] : join->children[0];
                    if (!push_down(chosen, false, out_delim_bindings)) {
                        return false;
                    }
                    auto rep = build_replacements(out_delim_bindings);
                    for (auto& cond : join->conditions) {
                        RewriteExprBindingsInPlace(cond.get(), rep);
                    }
                    return true;
                }
                case LogicalOperatorType::LOGICAL_SET_OPERATION: {
                    auto* setop = static_cast<LogicalSetOperation*>(node.get());
                    if (setop->setop_type != SetOperationType::UNION || !setop->all ||
                        setop->children.size() != 2) {
                        return false;
                    }
                    std::vector<OuterColDesc> louts;
                    std::vector<OuterColDesc> routs;
                    if (!TryCollectLogicalOutputs(setop->children[0].get(), louts) ||
                        !TryCollectLogicalOutputs(setop->children[1].get(), routs)) {
                        return false;
                    }
                    const size_t orig_width = setop->output_names.size();
                    std::vector<ColumnBinding> left_delim;
                    std::vector<ColumnBinding> right_delim;
                    if (!push_down(setop->children[0], false, left_delim) ||
                        !push_down(setop->children[1], false, right_delim)) {
                        return false;
                    }
                    auto wrap_branch = [&](std::unique_ptr<LogicalOperator>& branch,
                                           const std::vector<OuterColDesc>& orig_cols,
                                           const std::vector<ColumnBinding>& delim_cols) {
                        auto proj = std::make_unique<LogicalProjection>(AllocateTableIndex());
                        proj->estimated_cardinality = branch->estimated_cardinality;
                        for (size_t i = 0; i < orig_cols.size(); ++i) {
                            proj->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
                                orig_cols[i].binding, "setop_br", orig_cols[i].name, orig_cols[i].type));
                            proj->output_names.push_back(orig_cols[i].name);
                        }
                        for (size_t i = 0; i < delim_cols.size(); ++i) {
                            proj->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
                                delim_cols[i], "delim", outer_descs[i].name, outer_descs[i].type));
                            proj->output_names.push_back(outer_descs[i].name);
                        }
                        proj->children.push_back(std::move(branch));
                        branch = std::move(proj);
                    };
                    wrap_branch(setop->children[0], louts, left_delim);
                    wrap_branch(setop->children[1], routs, right_delim);
                    out_delim_bindings.clear();
                    out_delim_bindings.reserve(outer_descs.size());
                    for (size_t i = 0; i < outer_descs.size(); ++i) {
                        setop->output_names.push_back(outer_descs[i].name);
                        setop->output_types.push_back(outer_descs[i].type);
                        out_delim_bindings.push_back(ColumnBinding{
                            setop->table_index, ProjectionIndex{orig_width + i}});
                    }
                    return true;
                }
                default:
                    return false;
            }
        };

    std::vector<ColumnBinding> right_delim_bindings;
    if (!push_down(plan->children[1], top_ungrouped_agg != nullptr, right_delim_bindings) ||
        right_delim_bindings.size() != outer_descs.size()) {
        return false;
    }

    if (originally_ungrouped && !fallback_top_proj_entries.empty()) {
        LogicalProjection* top_proj = top_proj_chain.front();
        const ColumnBinding marker_binding{
            top_proj->table_index, ProjectionIndex{top_proj->expressions.size()}};
        top_proj->expressions.push_back(
            std::make_unique<BoundConstantExpression>(core::Value::Integer(1)));
        top_proj->output_names.push_back("__yaap_empty_agg_marker");
        for (auto& entry : fallback_top_proj_entries) {
            out_empty_fallbacks[{top_proj->table_index.index, entry.first}] = EmptyGroupFallback{
                marker_binding.table_index.index,
                marker_binding.column_index.index,
                std::move(entry.second)};
        }
    }

    if (originally_ungrouped && dependent_join->join_type == JOIN_INNER) {
        dependent_join->join_type = JOIN_LEFT;
    }

    dependent_join->correlated_columns.clear();
    dependent_join->correlated_columns.reserve(outer_descs.size());
    dependent_join->conditions.clear();
    dependent_join->conditions.reserve(outer_descs.size());
    for (size_t i = 0; i < outer_descs.size(); ++i) {
        dependent_join->correlated_columns.push_back(outer_descs[i].binding);
        auto lref = std::make_unique<BoundColumnRefExpression>(
            outer_descs[i].binding, "outer", outer_descs[i].name, outer_descs[i].type);
        auto rref = std::make_unique<BoundColumnRefExpression>(
            right_delim_bindings[i], "delim", outer_descs[i].name, outer_descs[i].type);
        dependent_join->conditions.push_back(
            MakeBoundComparison("=", std::move(lref), std::move(rref)));
    }
    dependent_join->perform_delim = true;
    dependent_join->dependent = false;
    dependent_join->null_keys_match = true;
    plan->type = LogicalOperatorType::LOGICAL_DELIM_JOIN;

    if (!post_inner_filters.empty()) {
        auto outer_filter = std::make_unique<LogicalFilter>();
        outer_filter->estimated_cardinality = plan->estimated_cardinality;
        outer_filter->expressions = std::move(post_inner_filters);
        outer_filter->children.push_back(std::move(plan));
        plan = std::move(outer_filter);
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

    const size_t orig_cond_count = join->conditions.size();
    if (DecorrelateScalarAggregateJoin(plan)) {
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

    if (FindTopUngroupedAggregate(plan->children[1].get(), nullptr) != nullptr) {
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
