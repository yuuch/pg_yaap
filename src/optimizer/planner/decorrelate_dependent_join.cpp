#include "decorrelate_dependent_join.hpp"
#include "decorrelate_rewrite_utils.hpp"

#include "functions/function_registry.hpp"
#include "optimizer/logical_operator.hpp"
#include "../logical/expression_rewriters.hpp"
#include "../logical/filter_rewrite_utils.hpp"
#include "../logical/logical_utils.hpp"
#include "../rules/optimizer_stats.hpp"

#include <algorithm>
#include <cctype>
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

bool SubtreeCoversTables(LogicalOperator* op, const std::set<size_t>& required_tables) {
    if (!op) {
        return false;
    }
    std::set<size_t> output_tables;
    CollectOutputTables(op, output_tables);
    for (auto table_index : required_tables) {
        if (output_tables.find(table_index) == output_tables.end()) {
            return false;
        }
    }
    return true;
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

std::unique_ptr<LogicalOperator>* FindDeepestCoveringSubtree(
    std::unique_ptr<LogicalOperator>& plan,
    const std::set<size_t>& required_tables) {
    if (!plan || !SubtreeCoversTables(plan.get(), required_tables)) {
        return nullptr;
    }
    for (auto& child : plan->children) {
        if (auto* result = FindDeepestCoveringSubtree(child, required_tables)) {
            return result;
        }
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
    if (!join->dependent || join->join_type != JOIN_SINGLE || plan->children.size() != 2) {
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
        RelationStatisticsHelper statistics_helper;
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
            ColumnBinding delim_binding{delim_table_index, ProjectionIndex{idx}};
            delim_get->correlated_columns.push_back(delim_binding);
            delim_get->output_names.push_back(output_name);
            delim_bindings.push_back(delim_binding);
            delim_output_names.push_back(output_name);
            outer_binding_replacements[std::make_pair(
                unique_outer_bindings[idx].table_index.index,
                unique_outer_bindings[idx].column_index.index)] = delim_binding;
        }

        auto* target_subtree = FindDeepestCoveringSubtree(aggregate->children[0], correlation_inner_tables);
        if (!target_subtree) {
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
    if (!ExpressionReferencesAllowedTables(limit->limit_count.get(), allowed_tables) ||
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

    auto rownum_filter = BuildDecorrelatedLimitRowNumberFilter(
        limit->limit_count.get(),
        limit->limit_offset.get(),
        AllocateTableIndex());
    if (!rownum_filter) {
        next_table_index_--;
        restore_child();
        return false;
    }

    size_t partition_count = 0;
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
            partition_count++;
            continue;
        }
        if (!has_allowed_ref) {
            continue;
        }
        next_table_index_--;
        restore_child();
        return false;
    }

    if (partition_count == 0) {
        next_table_index_--;
        restore_child();
        return false;
    }

    const TableIndex window_table_index{next_table_index_ - 1};
    std::vector<std::unique_ptr<Expression>> partitions;
    std::vector<std::unique_ptr<Expression>> remaining_lifted;
    for (auto& expression : child_lifted_filters) {
        std::unique_ptr<Expression> inner_expr;
        std::unique_ptr<Expression> outer_expr;
        if (ExtractDecorrelatedEquality(expression.get(), allowed_tables, inner_expr, outer_expr)) {
            partitions.push_back(std::move(inner_expr));
            remaining_lifted.push_back(std::move(expression));
            continue;
        }
        remaining_lifted.push_back(std::move(expression));
    }

    auto window = std::make_unique<LogicalWindow>(window_table_index);
    window->estimated_cardinality = child->estimated_cardinality;
    window->function_names.push_back("row_number");
    window->output_names.push_back("limit_rownum");
    window->partitions = std::move(partitions);
    window->orders = std::move(orders);
    window->children.push_back(std::move(child));

    auto filter = std::make_unique<LogicalFilter>();
    filter->estimated_cardinality = plan->estimated_cardinality;
    filter->expressions.push_back(std::move(rownum_filter));
    filter->children.push_back(std::move(window));
    plan = std::move(filter);

    for (auto& expression : remaining_lifted) {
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

void DecorrelateDependentJoin::WrapZeroOnNullCountBindings(LogicalOperator* op) {
    if (!op || (zero_on_null_count_bindings_.empty() && empty_group_fallback_bindings_.empty())) {
        return;
    }
    auto wrap_expr = [&](auto&& self, std::unique_ptr<Expression>& expr) -> void {
        if (!expr) {
            return;
        }
        if (expr->type == ExpressionType::BOUND_COLUMN_REF) {
            auto* cr = static_cast<BoundColumnRefExpression*>(expr.get());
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
                for (auto& ch : fn->children) {
                    self(self, ch);
                }
                break;
            }
            case ExpressionType::BOUND_AGGREGATE: {
                auto* agg = static_cast<BoundAggregateExpression*>(expr.get());
                for (auto& ch : agg->children) {
                    self(self, ch);
                }
                if (agg->filter_expr) {
                    self(self, agg->filter_expr);
                }
                for (auto& ok : agg->order_by) {
                    self(self, ok.expr);
                }
                for (auto& da : agg->direct_args) {
                    self(self, da);
                }
                break;
            }
            case ExpressionType::BOUND_CONJUNCTION: {
                auto* conj = static_cast<BoundConjunctionExpression*>(expr.get());
                for (auto& ch : conj->children) {
                    self(self, ch);
                }
                break;
            }
            case ExpressionType::BOUND_CASE: {
                auto* c = static_cast<BoundCaseExpression*>(expr.get());
                for (auto& chk : c->case_checks) {
                    self(self, chk.when_expr);
                    self(self, chk.then_expr);
                }
                if (c->else_expr) {
                    self(self, c->else_expr);
                }
                break;
            }
            case ExpressionType::BOUND_CAST: {
                auto* cast = static_cast<BoundCastExpression*>(expr.get());
                self(self, cast->child);
                break;
            }
            default:
                break;
        }
    };

    switch (op->type) {
        case LogicalOperatorType::LOGICAL_PROJECTION: {
            auto* proj = static_cast<LogicalProjection*>(op);
            for (auto& e : proj->expressions) wrap_expr(wrap_expr, e);
            break;
        }
        case LogicalOperatorType::LOGICAL_FILTER: {
            auto* flt = static_cast<LogicalFilter*>(op);
            for (auto& e : flt->expressions) wrap_expr(wrap_expr, e);
            break;
        }
        case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
            auto* agg = static_cast<LogicalAggregate*>(op);
            for (auto& e : agg->groups) wrap_expr(wrap_expr, e);
            for (auto& e : agg->expressions) wrap_expr(wrap_expr, e);
            break;
        }
        case LogicalOperatorType::LOGICAL_ORDER: {
            auto* ord = static_cast<LogicalOrder*>(op);
            for (auto& o : ord->orders) wrap_expr(wrap_expr, o.expression);
            break;
        }
        case LogicalOperatorType::LOGICAL_WINDOW: {
            auto* win = static_cast<LogicalWindow*>(op);
            for (auto& e : win->partitions) wrap_expr(wrap_expr, e);
            for (auto& o : win->orders) wrap_expr(wrap_expr, o.expression);
            for (auto& w : win->window_exprs) {
                for (auto& a : w.args) wrap_expr(wrap_expr, a);
                if (w.filter_expr) wrap_expr(wrap_expr, w.filter_expr);
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_DISTINCT: {
            auto* dist = static_cast<LogicalDistinct*>(op);
            for (auto& e : dist->expressions) wrap_expr(wrap_expr, e);
            break;
        }
        case LogicalOperatorType::LOGICAL_EXPAND_ROWS: {
            auto* expand = static_cast<LogicalExpandRows*>(op);
            if (expand->repeat_count) wrap_expr(wrap_expr, expand->repeat_count);
            break;
        }
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
        case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
        case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
            auto* j = static_cast<LogicalComparisonJoin*>(op);
            for (auto& e : j->conditions) wrap_expr(wrap_expr, e);
            break;
        }
        default:
            break;
    }
}

std::unique_ptr<LogicalOperator> DecorrelateDependentJoin::Rewrite(std::unique_ptr<LogicalOperator> plan,
                                                                   bool* changed) {
    for (auto& child : plan->children) {
        child = Rewrite(std::move(child), changed);
    }

    if (!zero_on_null_count_bindings_.empty() || !empty_group_fallback_bindings_.empty()) {
        WrapZeroOnNullCountBindings(plan.get());
    }

    if (plan->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
        plan->type != LogicalOperatorType::LOGICAL_DEPENDENT_JOIN &&
        plan->type != LogicalOperatorType::LOGICAL_DELIM_JOIN) {
        return plan;
    }

    auto* join = static_cast<LogicalComparisonJoin*>(plan.get());
    auto* dependent_join = (plan->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
                            plan->type == LogicalOperatorType::LOGICAL_DELIM_JOIN)
        ? static_cast<LogicalDependentJoin*>(plan.get())
        : nullptr;
    if (!join->dependent || plan->children.size() != 2) {
        return plan;
    }

    if (DecorrelateScalarAggregateJoin(plan)) {
        MarkChanged(changed);
        return plan;
    }

    if (join->join_type == JOIN_SINGLE) {
        auto* agg_check = plan->children[1].get();
        while (agg_check &&
               agg_check->type == LogicalOperatorType::LOGICAL_PROJECTION &&
               agg_check->children.size() == 1) {
            agg_check = agg_check->children[0].get();
        }
        if (agg_check &&
            agg_check->type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY &&
            static_cast<LogicalAggregate*>(agg_check)->groups.empty()) {
            /* Ungrouped scalar aggregates require empty-group count/fallback handling
             * from DecorrelateScalarAggregateJoin; never convert them via PushDownAggregate. */
            return plan;
        }
    }

    std::set<size_t> allowed_tables;
    CollectOutputTables(plan->children[1].get(), allowed_tables);
    std::vector<std::unique_ptr<Expression>> lifted_filters;
    auto right = std::move(plan->children[1]);
    if (!PushDownCorrelatedNode(right, allowed_tables, lifted_filters)) {
        plan->children[1] = std::move(right);
        return plan;
    }

    plan->children[1] = std::move(right);
    if (!lifted_filters.empty()) {
        for (auto& lifted : lifted_filters) {
            AppendUniqueFilter(join->conditions, std::move(lifted));
        }
    }

    join->dependent = false;
    if (plan->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
        plan->type == LogicalOperatorType::LOGICAL_DELIM_JOIN) {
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

    MarkChanged(changed);
    return plan;
}

DecorrelateDependentJoin::DecorrelateDependentJoin() = default;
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
