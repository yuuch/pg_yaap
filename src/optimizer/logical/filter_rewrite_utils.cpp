#include "filter_rewrite_utils.hpp"

#include "optimizer/logical_operator.hpp"
#include "optimizer/rules/optimizer_stats.hpp"
#include "optimizer/planner/decorrelate_rewrite_utils.hpp"

#include <set>

namespace yaap {

namespace {

bool IsProjectionExpressionPushdownSafe(Expression* expression) {
    if (!expression) {
        return false;
    }

    switch (expression->type) {
        case ExpressionType::BOUND_COLUMN_REF:
        case ExpressionType::BOUND_CONSTANT:
        case ExpressionType::BOUND_SQL_VALUE:
        case ExpressionType::BOUND_PARAM:
            return true;
        default:
            return false;
    }
}

void FlattenDisjuncts(std::unique_ptr<Expression> expression,
                      std::vector<std::unique_ptr<Expression>>& out) {
    if (!expression) {
        return;
    }
    if (expression->type == ExpressionType::BOUND_CONJUNCTION &&
        static_cast<BoundConjunctionExpression*>(expression.get())->conjunction_kind == ConjunctionKind::OR) {
        auto* conj = static_cast<BoundConjunctionExpression*>(expression.get());
        for (auto& child : conj->children) {
            FlattenDisjuncts(std::move(child), out);
        }
        return;
    }
    out.push_back(std::move(expression));
}

void FlattenRawConjuncts(std::unique_ptr<Expression> expression,
                         std::vector<std::unique_ptr<Expression>>& out) {
    if (!expression) {
        return;
    }
    if (expression->type == ExpressionType::BOUND_CONJUNCTION &&
        static_cast<BoundConjunctionExpression*>(expression.get())->conjunction_kind == ConjunctionKind::AND) {
        auto* conj = static_cast<BoundConjunctionExpression*>(expression.get());
        for (auto& child : conj->children) {
            FlattenRawConjuncts(std::move(child), out);
        }
        return;
    }
    out.push_back(std::move(expression));
}

void AppendConjuncts(std::unique_ptr<Expression> expression,
                     std::vector<std::unique_ptr<Expression>>& output) {
    if (!expression) {
        return;
    }
    if (expression->type != ExpressionType::BOUND_CONJUNCTION) {
        output.push_back(std::move(expression));
        return;
    }

    auto* conjunction = static_cast<BoundConjunctionExpression*>(expression.get());
    if (conjunction->conjunction_kind == ConjunctionKind::AND) {
        for (auto& child : conjunction->children) {
            AppendConjuncts(std::move(child), output);
        }
        return;
    }

    if (conjunction->conjunction_kind == ConjunctionKind::OR && conjunction->children.size() >= 2) {
        /* Factor common AND-conjuncts out of OR branches:
         * (X AND A) OR (X AND B) -> X AND (A OR B), which is exact under
         * SQL 3-valued logic and enables decorrelation / pushdown of X. */
        std::vector<std::unique_ptr<Expression>> branches;
        FlattenDisjuncts(std::move(expression), branches);
        if (branches.size() >= 2) {
            std::vector<std::vector<std::unique_ptr<Expression>>> branch_conjuncts(branches.size());
            std::vector<std::set<std::string>> branch_keys(branches.size());
            for (size_t i = 0; i < branches.size(); ++i) {
                FlattenRawConjuncts(std::move(branches[i]), branch_conjuncts[i]);
                for (const auto& c : branch_conjuncts[i]) {
                    branch_keys[i].insert(DecorrelatedExpressionFingerprint(c.get()));
                }
            }
            std::set<std::string> common_keys;
            for (const auto& k : branch_keys[0]) {
                bool in_all = true;
                for (size_t i = 1; i < branch_keys.size(); ++i) {
                    if (branch_keys[i].find(k) == branch_keys[i].end()) {
                        in_all = false;
                        break;
                    }
                }
                if (in_all) {
                    common_keys.insert(k);
                }
            }
            if (!common_keys.empty()) {
                std::set<std::string> emitted_common;
                bool any_branch_empty = false;
                std::vector<std::unique_ptr<Expression>> residual_branches;
                for (size_t i = 0; i < branch_conjuncts.size(); ++i) {
                    std::vector<std::unique_ptr<Expression>> rem;
                    for (auto& c : branch_conjuncts[i]) {
                        auto key = DecorrelatedExpressionFingerprint(c.get());
                        if (common_keys.find(key) != common_keys.end()) {
                            if (emitted_common.insert(key).second) {
                                AppendConjuncts(std::move(c), output);
                            }
                        } else {
                            rem.push_back(std::move(c));
                        }
                    }
                    if (rem.empty()) {
                        any_branch_empty = true;
                    } else if (rem.size() == 1) {
                        residual_branches.push_back(std::move(rem[0]));
                    } else {
                        auto and_node = std::make_unique<BoundConjunctionExpression>(ConjunctionKind::AND);
                        and_node->children = std::move(rem);
                        residual_branches.push_back(std::move(and_node));
                    }
                }
                if (!any_branch_empty && !residual_branches.empty()) {
                    if (residual_branches.size() == 1) {
                        AppendConjuncts(std::move(residual_branches[0]), output);
                    } else {
                        auto or_node = std::make_unique<BoundConjunctionExpression>(ConjunctionKind::OR);
                        or_node->children = std::move(residual_branches);
                        output.push_back(std::move(or_node));
                    }
                }
                return;
            }
            /* No common conjuncts: rebuild original OR cleanly. */
            auto rebuilt_or = std::make_unique<BoundConjunctionExpression>(ConjunctionKind::OR);
            for (size_t i = 0; i < branch_conjuncts.size(); ++i) {
                if (branch_conjuncts[i].size() == 1) {
                    rebuilt_or->children.push_back(std::move(branch_conjuncts[i][0]));
                } else {
                    auto and_node = std::make_unique<BoundConjunctionExpression>(ConjunctionKind::AND);
                    and_node->children = std::move(branch_conjuncts[i]);
                    rebuilt_or->children.push_back(std::move(and_node));
                }
            }
            output.push_back(std::move(rebuilt_or));
            return;
        }
        if (branches.size() == 1) {
            AppendConjuncts(std::move(branches[0]), output);
        }
        return;
    }

    output.push_back(std::move(expression));
}

} // namespace

void SplitConjunctionList(std::vector<std::unique_ptr<Expression>>& expressions) {
    std::vector<std::unique_ptr<Expression>> split;
    for (auto& expression : expressions) {
        AppendConjuncts(std::move(expression), split);
    }
    expressions = std::move(split);
}

std::unique_ptr<LogicalOperator> MakeFilterNode(
    std::unique_ptr<LogicalOperator> child,
    std::vector<std::unique_ptr<Expression>> expressions) {
    if (!child || expressions.empty()) {
        return child;
    }

    auto filter = std::make_unique<LogicalFilter>();
    filter->expressions = std::move(expressions);
    filter->children.push_back(std::move(child));
    RelationStatisticsHelper statistics_helper;
    filter->estimated_cardinality = statistics_helper.EstimateFilterCardinality(
        statistics_helper.Extract(*filter->children[0]), filter->expressions);
    return filter;
}

bool CanRewriteProjectionFilter(
    Expression* expression,
    const std::map<std::pair<size_t, size_t>, Expression*>& replacements) {
    if (!expression) {
        return false;
    }

    switch (expression->type) {
        case ExpressionType::BOUND_COLUMN_REF: {
            auto* column = static_cast<BoundColumnRefExpression*>(expression);
            auto key = std::make_pair(column->binding.table_index.index, column->binding.column_index.index);
            auto it = replacements.find(key);
            if (it == replacements.end()) {
                return true;
            }
            return IsProjectionExpressionPushdownSafe(it->second);
        }
        case ExpressionType::BOUND_CONSTANT:
        case ExpressionType::BOUND_SQL_VALUE:
        case ExpressionType::BOUND_PARAM:
            return true;
        case ExpressionType::BOUND_FUNCTION: {
            auto* function = static_cast<BoundFunctionExpression*>(expression);
            for (auto& child : function->children) {
                if (!CanRewriteProjectionFilter(child.get(), replacements)) {
                    return false;
                }
            }
            return true;
        }
        case ExpressionType::BOUND_CONJUNCTION: {
            auto* conjunction = static_cast<BoundConjunctionExpression*>(expression);
            for (auto& child : conjunction->children) {
                if (!CanRewriteProjectionFilter(child.get(), replacements)) {
                    return false;
                }
            }
            return true;
        }
        case ExpressionType::BOUND_CASE: {
            auto* c = static_cast<BoundCaseExpression*>(expression);
            for (auto& chk : c->case_checks) {
                if (!CanRewriteProjectionFilter(chk.when_expr.get(), replacements) ||
                    !CanRewriteProjectionFilter(chk.then_expr.get(), replacements)) {
                    return false;
                }
            }
            return !c->else_expr || CanRewriteProjectionFilter(c->else_expr.get(), replacements);
        }
        case ExpressionType::BOUND_CAST: {
            auto* cast = static_cast<BoundCastExpression*>(expression);
            return CanRewriteProjectionFilter(cast->child.get(), replacements);
        }
        default:
            return false;
    }
}

namespace {

bool HasExactPartitionValueIdentity(const core::LogicalType& t) noexcept {
    switch (t.id) {
        case core::LogicalTypeId::BOOLEAN:
        case core::LogicalTypeId::TINYINT:
        case core::LogicalTypeId::SMALLINT:
        case core::LogicalTypeId::INTEGER:
        case core::LogicalTypeId::BIGINT:
        case core::LogicalTypeId::HUGEINT:
        case core::LogicalTypeId::UINTEGER:
        case core::LogicalTypeId::DATE:
        case core::LogicalTypeId::TIME:
        case core::LogicalTypeId::TIMESTAMP:
        case core::LogicalTypeId::TIMESTAMPTZ:
        case core::LogicalTypeId::UUID:
        case core::LogicalTypeId::VARBINARY:
            return true;
        case core::LogicalTypeId::DECIMAL:
            return !t.IsUnconstrainedDecimal();
        case core::LogicalTypeId::VARCHAR:
            return t.SupportsByteHashEq() && !t.TrimsTrailingSpaces();
        default:
            return false;
    }
}

bool CheckWindowPartitionFilterExpr(
    const Expression* expr,
    const std::set<std::pair<size_t, size_t>>& allowed_partition_cols,
    bool& saw_column_ref) {
    if (!expr) {
        return false;
    }
    switch (expr->type) {
        case ExpressionType::BOUND_COLUMN_REF: {
            const auto* col = static_cast<const BoundColumnRefExpression*>(expr);
            if (!HasExactPartitionValueIdentity(col->return_type)) {
                return false;
            }
            const auto key = std::make_pair(col->binding.table_index.index, col->binding.column_index.index);
            if (allowed_partition_cols.find(key) == allowed_partition_cols.end()) {
                return false;
            }
            saw_column_ref = true;
            return true;
        }
        case ExpressionType::BOUND_CONSTANT:
        case ExpressionType::BOUND_SQL_VALUE:
        case ExpressionType::BOUND_PARAM:
            return true;
        case ExpressionType::BOUND_FUNCTION: {
            const auto* fn = static_cast<const BoundFunctionExpression*>(expr);
            if (fn->winref != 0 || fn->filter_expr != nullptr || !fn->bound_fn.properties.deterministic) {
                return false;
            }
            for (const auto& ch : fn->children) {
                if (!CheckWindowPartitionFilterExpr(ch.get(), allowed_partition_cols, saw_column_ref)) {
                    return false;
                }
            }
            return true;
        }
        case ExpressionType::BOUND_CAST: {
            const auto* cast = static_cast<const BoundCastExpression*>(expr);
            if (!cast->bound_fn.properties.deterministic) {
                return false;
            }
            return CheckWindowPartitionFilterExpr(cast->child.get(), allowed_partition_cols, saw_column_ref);
        }
        case ExpressionType::BOUND_CONJUNCTION: {
            const auto* conj = static_cast<const BoundConjunctionExpression*>(expr);
            for (const auto& ch : conj->children) {
                if (!CheckWindowPartitionFilterExpr(ch.get(), allowed_partition_cols, saw_column_ref)) {
                    return false;
                }
            }
            return true;
        }
        case ExpressionType::BOUND_CASE: {
            const auto* c = static_cast<const BoundCaseExpression*>(expr);
            for (const auto& chk : c->case_checks) {
                if (!CheckWindowPartitionFilterExpr(chk.when_expr.get(), allowed_partition_cols, saw_column_ref) ||
                    !CheckWindowPartitionFilterExpr(chk.then_expr.get(), allowed_partition_cols, saw_column_ref)) {
                    return false;
                }
            }
            return !c->else_expr ||
                   CheckWindowPartitionFilterExpr(c->else_expr.get(), allowed_partition_cols, saw_column_ref);
        }
        default:
            return false;
    }
}

} // namespace

bool CanPushFilterThroughWindow(const Expression* expression, const LogicalWindow& window) {
    if (!expression || window.partitions.empty()) {
        return false;
    }

    std::set<std::pair<size_t, size_t>> allowed_partition_cols;
    for (const auto& part_expr : window.partitions) {
        if (!part_expr || part_expr->type != ExpressionType::BOUND_COLUMN_REF) {
            continue;
        }
        const auto* col = static_cast<const BoundColumnRefExpression*>(part_expr.get());
        if (HasExactPartitionValueIdentity(col->return_type)) {
            allowed_partition_cols.emplace(col->binding.table_index.index, col->binding.column_index.index);
        }
    }
    if (allowed_partition_cols.empty()) {
        return false;
    }

    bool saw_column_ref = false;
    if (!CheckWindowPartitionFilterExpr(expression, allowed_partition_cols, saw_column_ref)) {
        return false;
    }
    return saw_column_ref;
}

} // namespace yaap
