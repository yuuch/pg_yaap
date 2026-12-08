#include "logical_utils.hpp"

#include "optimizer/logical_operator.hpp"

#include <sstream>

namespace yaap {

void CollectReferencedTables(Expression* expression, std::set<size_t>& table_indexes) {
    if (!expression) {
        return;
    }

    switch (expression->type) {
        case ExpressionType::BOUND_COLUMN_REF: {
            auto* column_ref = static_cast<BoundColumnRefExpression*>(expression);
            table_indexes.insert(column_ref->binding.table_index.index);
            break;
        }
        case ExpressionType::BOUND_FUNCTION: {
            auto* function = static_cast<BoundFunctionExpression*>(expression);
            for (auto& child : function->children) {
                CollectReferencedTables(child.get(), table_indexes);
            }
            break;
        }
        case ExpressionType::BOUND_AGGREGATE: {
            auto* aggregate = static_cast<BoundAggregateExpression*>(expression);
            for (auto& child : aggregate->children) {
                CollectReferencedTables(child.get(), table_indexes);
            }
            if (aggregate->filter_expr) {
                CollectReferencedTables(aggregate->filter_expr.get(), table_indexes);
            }
            for (auto& ok : aggregate->order_by) {
                CollectReferencedTables(ok.expr.get(), table_indexes);
            }
            for (auto& da : aggregate->direct_args) {
                CollectReferencedTables(da.get(), table_indexes);
            }
            break;
        }
        case ExpressionType::BOUND_CONJUNCTION: {
            auto* conjunction = static_cast<BoundConjunctionExpression*>(expression);
            for (auto& child : conjunction->children) {
                CollectReferencedTables(child.get(), table_indexes);
            }
            break;
        }
        case ExpressionType::BOUND_SUBQUERY: {
            auto* subquery = static_cast<BoundSubqueryExpression*>(expression);
            for (auto& child : subquery->children) {
                CollectReferencedTables(child.get(), table_indexes);
            }
            break;
        }
        case ExpressionType::BOUND_CASE: {
            auto* c = static_cast<BoundCaseExpression*>(expression);
            for (auto& chk : c->case_checks) {
                CollectReferencedTables(chk.when_expr.get(), table_indexes);
                CollectReferencedTables(chk.then_expr.get(), table_indexes);
            }
            CollectReferencedTables(c->else_expr.get(), table_indexes);
            break;
        }
        case ExpressionType::BOUND_CAST: {
            auto* cast = static_cast<BoundCastExpression*>(expression);
            CollectReferencedTables(cast->child.get(), table_indexes);
            break;
        }
        default:
            break;
    }
}

void CollectOutputTables(LogicalOperator* op, std::set<size_t>& table_indexes) {
    if (!op) {
        return;
    }

    switch (op->type) {
        case LogicalOperatorType::LOGICAL_GET: {
            auto* get = static_cast<LogicalGet*>(op);
            table_indexes.insert(get->table_index.index);
            break;
        }
        case LogicalOperatorType::LOGICAL_DUMMY: {
            auto* dummy = static_cast<LogicalDummyScan*>(op);
            table_indexes.insert(dummy->table_index.index);
            break;
        }
        case LogicalOperatorType::LOGICAL_VALUES: {
            auto* values = static_cast<LogicalValues*>(op);
            table_indexes.insert(values->table_index.index);
            break;
        }
        case LogicalOperatorType::LOGICAL_PROJECTION: {
            auto* projection = static_cast<LogicalProjection*>(op);
            table_indexes.insert(projection->table_index.index);
            for (auto& child : op->children) {
                CollectOutputTables(child.get(), table_indexes);
            }
            return;
        }
        case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
            auto* aggregate = static_cast<LogicalAggregate*>(op);
            table_indexes.insert(aggregate->group_index.index);
            table_indexes.insert(aggregate->aggregate_index.index);
            for (auto& child : op->children) {
                CollectOutputTables(child.get(), table_indexes);
            }
            return;
        }
        case LogicalOperatorType::LOGICAL_SET_OPERATION: {
            auto* setop = static_cast<LogicalSetOperation*>(op);
            table_indexes.insert(setop->table_index.index);
            for (auto& child : op->children) {
                CollectOutputTables(child.get(), table_indexes);
            }
            return;
        }
        case LogicalOperatorType::LOGICAL_DISTINCT:
        case LogicalOperatorType::LOGICAL_ORDER:
        case LogicalOperatorType::LOGICAL_WINDOW:
        case LogicalOperatorType::LOGICAL_LIMIT:
        case LogicalOperatorType::LOGICAL_EXPAND_ROWS: {
            for (auto& child : op->children) {
                CollectOutputTables(child.get(), table_indexes);
            }
            if (op->type == LogicalOperatorType::LOGICAL_WINDOW) {
                auto* window = static_cast<LogicalWindow*>(op);
                table_indexes.insert(window->table_index.index);
            }
            return;
        }
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
        case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
        case LogicalOperatorType::LOGICAL_DELIM_JOIN:
            for (auto& child : op->children) {
                CollectOutputTables(child.get(), table_indexes);
            }
            return;
        case LogicalOperatorType::LOGICAL_DELIM_GET: {
            auto* delim_get = static_cast<LogicalDelimGet*>(op);
            table_indexes.insert(delim_get->table_index.index);
            break;
        }
        case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE: {
            if (op->children.size() == 2) {
                CollectOutputTables(op->children[1].get(), table_indexes);
            }
            return;
        }
        case LogicalOperatorType::LOGICAL_RECURSIVE_CTE: {
            if (op->children.size() == 3) {
                CollectOutputTables(op->children[2].get(), table_indexes);
            }
            return;
        }
        case LogicalOperatorType::LOGICAL_CTE_REF: {
            auto* cte_ref = static_cast<LogicalCTERef*>(op);
            table_indexes.insert(cte_ref->table_index.index);
            break;
        }
        default:
            for (auto& child : op->children) {
                CollectOutputTables(child.get(), table_indexes);
            }
            break;
    }
}

bool IsSubset(const std::set<size_t>& candidate, const std::set<size_t>& container) {
    for (auto value : candidate) {
        if (container.find(value) == container.end()) {
            return false;
        }
    }
    return true;
}

void AppendUniqueFilter(std::vector<std::unique_ptr<Expression>>& filters, std::unique_ptr<Expression> expression) {
    if (!expression) {
        return;
    }

    for (const auto& existing : filters) {
        if (existing && existing->Equals(*expression)) {
            return;
        }
    }

    filters.push_back(std::move(expression));
}

} // namespace yaap
