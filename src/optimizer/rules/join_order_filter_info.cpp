#include "join_order_filter_info.hpp"

namespace yaap {

JoinOrderFilterInfo::JoinOrderFilterInfo(const JoinOrderJoinCondition& condition,
                                         JoinOrderRelationSet& left_set,
                                         JoinOrderRelationSet& right_set,
                                         size_t filter_index,
                                         int join_type)
    : condition(condition),
      left_set(left_set),
      right_set(right_set),
      filter_index(filter_index),
      join_type(join_type) {
}

namespace {

bool IsSimpleCastName(const std::string& function_name) {
    return function_name == "timestamp" || function_name == "date" ||
           function_name == "numeric" || function_name == "int8" ||
           function_name == "int4" || function_name == "int2" ||
           function_name == "bpchar" || function_name == "text" ||
           function_name == "varchar";
}

Expression* UnwrapSimpleCast(Expression* expr) {
    while (expr && expr->type == ExpressionType::BOUND_FUNCTION) {
        auto* fn = static_cast<BoundFunctionExpression*>(expr);
        if (fn->children.size() == 1 && IsSimpleCastName(fn->function_name)) {
            expr = fn->children[0].get();
        } else {
            break;
        }
    }
    return expr;
}

uint64_t TableBit(size_t table_index) {
    return table_index < 64 ? (uint64_t{1} << table_index) : 0;
}

} // namespace

void CollectColumnBindingsByMask(Expression* expression,
                                 uint64_t left_mask,
                                 uint64_t right_mask,
                                 JoinOrderFilterInfo& filter_info) {
    if (!expression || (filter_info.has_left_binding && filter_info.has_right_binding)) {
        return;
    }

    switch (expression->type) {
        case ExpressionType::BOUND_FUNCTION: {
            auto* function = static_cast<BoundFunctionExpression*>(expression);
            if (function->function_name != "=" || function->children.size() != 2) {
                return;
            }
            auto* lhs = UnwrapSimpleCast(function->children[0].get());
            auto* rhs = UnwrapSimpleCast(function->children[1].get());
            if (!lhs || !rhs ||
                lhs->type != ExpressionType::BOUND_COLUMN_REF ||
                rhs->type != ExpressionType::BOUND_COLUMN_REF) {
                return;
            }
            auto* lhs_col = static_cast<BoundColumnRefExpression*>(lhs);
            auto* rhs_col = static_cast<BoundColumnRefExpression*>(rhs);
            const uint64_t lhs_bit = TableBit(lhs_col->binding.table_index.index);
            const uint64_t rhs_bit = TableBit(rhs_col->binding.table_index.index);
            if ((left_mask & lhs_bit) != 0 && (right_mask & rhs_bit) != 0) {
                filter_info.left_binding = lhs_col->binding;
                filter_info.has_left_binding = true;
                filter_info.right_binding = rhs_col->binding;
                filter_info.has_right_binding = true;
            } else if ((left_mask & rhs_bit) != 0 && (right_mask & lhs_bit) != 0) {
                filter_info.left_binding = rhs_col->binding;
                filter_info.has_left_binding = true;
                filter_info.right_binding = lhs_col->binding;
                filter_info.has_right_binding = true;
            }
            return;
        }
        case ExpressionType::BOUND_CONJUNCTION: {
            auto* conjunction = static_cast<BoundConjunctionExpression*>(expression);
            if (conjunction->conjunction_kind != ConjunctionKind::AND) {
                return;
            }
            for (auto& child : conjunction->children) {
                CollectColumnBindingsByMask(child.get(), left_mask, right_mask, filter_info);
                if (filter_info.has_left_binding && filter_info.has_right_binding) {
                    return;
                }
            }
            return;
        }
        case ExpressionType::BOUND_COLUMN_REF:
        case ExpressionType::BOUND_AGGREGATE:
        case ExpressionType::BOUND_SUBQUERY:
        case ExpressionType::BOUND_CONSTANT:
        case ExpressionType::BOUND_SQL_VALUE:
        case ExpressionType::BOUND_PARAM:
        case ExpressionType::BOUND_COMPARISON:
        case ExpressionType::OPAQUE:
            return;
        case ExpressionType::BOUND_CASE: {
            auto* c = static_cast<BoundCaseExpression*>(expression);
            for (auto& chk : c->case_checks) {
                CollectColumnBindingsByMask(chk.when_expr.get(), left_mask, right_mask, filter_info);
                CollectColumnBindingsByMask(chk.then_expr.get(), left_mask, right_mask, filter_info);
            }
            CollectColumnBindingsByMask(c->else_expr.get(), left_mask, right_mask, filter_info);
            return;
        }
        case ExpressionType::BOUND_CAST: {
            CollectColumnBindingsByMask(
                static_cast<BoundCastExpression*>(expression)->child.get(), left_mask, right_mask, filter_info);
            return;
        }
    }
}

uint64_t ExtractExpressionMask(Expression* expression) {
    if (!expression) {
        return 0;
    }

    switch (expression->type) {
        case ExpressionType::BOUND_COLUMN_REF: {
            auto* column_ref = static_cast<BoundColumnRefExpression*>(expression);
            return uint64_t{1} << column_ref->binding.table_index.index;
        }
        case ExpressionType::BOUND_FUNCTION: {
            auto* function = static_cast<BoundFunctionExpression*>(expression);
            uint64_t mask = 0;
            for (auto& child : function->children) {
                mask |= ExtractExpressionMask(child.get());
            }
            return mask;
        }
        case ExpressionType::BOUND_CONJUNCTION: {
            auto* conjunction = static_cast<BoundConjunctionExpression*>(expression);
            uint64_t mask = 0;
            for (auto& child : conjunction->children) {
                mask |= ExtractExpressionMask(child.get());
            }
            return mask;
        }
        case ExpressionType::BOUND_AGGREGATE: {
            auto* aggregate = static_cast<BoundAggregateExpression*>(expression);
            uint64_t mask = 0;
            for (auto& child : aggregate->children) {
                mask |= ExtractExpressionMask(child.get());
            }
            if (aggregate->filter_expr) {
                mask |= ExtractExpressionMask(aggregate->filter_expr.get());
            }
            for (auto& ok : aggregate->order_by) {
                mask |= ExtractExpressionMask(ok.expr.get());
            }
            for (auto& da : aggregate->direct_args) {
                mask |= ExtractExpressionMask(da.get());
            }
            return mask;
        }
        case ExpressionType::BOUND_CASE: {
            auto* c = static_cast<BoundCaseExpression*>(expression);
            uint64_t mask = 0;
            for (auto& chk : c->case_checks) {
                mask |= ExtractExpressionMask(chk.when_expr.get());
                mask |= ExtractExpressionMask(chk.then_expr.get());
            }
            mask |= ExtractExpressionMask(c->else_expr.get());
            return mask;
        }
        case ExpressionType::BOUND_CAST:
            return ExtractExpressionMask(static_cast<BoundCastExpression*>(expression)->child.get());
        case ExpressionType::BOUND_SUBQUERY:
        case ExpressionType::BOUND_CONSTANT:
        case ExpressionType::BOUND_SQL_VALUE:
        case ExpressionType::BOUND_PARAM:
        case ExpressionType::BOUND_COMPARISON:
        case ExpressionType::OPAQUE:
            return 0;
    }
}

bool TryExtractJoinSides(Expression* expression, uint64_t& left_mask, uint64_t& right_mask) {
    if (!expression) {
        return false;
    }

    switch (expression->type) {
        case ExpressionType::BOUND_FUNCTION: {
            auto* function = static_cast<BoundFunctionExpression*>(expression);
            if (function->children.size() != 2) {
                return false;
            }
            auto first_mask = ExtractExpressionMask(function->children[0].get());
            auto second_mask = ExtractExpressionMask(function->children[1].get());
            if (first_mask == 0 || second_mask == 0 || (first_mask & second_mask) != 0) {
                return false;
            }
            left_mask = first_mask;
            right_mask = second_mask;
            return true;
        }
        case ExpressionType::BOUND_CONJUNCTION: {
            auto* conjunction = static_cast<BoundConjunctionExpression*>(expression);
            if (conjunction->conjunction_kind != ConjunctionKind::AND || conjunction->children.empty()) {
                return false;
            }
            uint64_t aggregate_left = 0;
            uint64_t aggregate_right = 0;
            bool initialized = false;
            for (auto& child : conjunction->children) {
                uint64_t child_left = 0;
                uint64_t child_right = 0;
                if (!TryExtractJoinSides(child.get(), child_left, child_right)) {
                    return false;
                }
                if (!initialized) {
                    aggregate_left = child_left;
                    aggregate_right = child_right;
                    initialized = true;
                    continue;
                }
                bool same_orientation = (child_left & aggregate_right) == 0 && (child_right & aggregate_left) == 0;
                bool reverse_orientation = (child_left & aggregate_left) == 0 && (child_right & aggregate_right) == 0;
                if (same_orientation) {
                    aggregate_left |= child_left;
                    aggregate_right |= child_right;
                } else if (reverse_orientation) {
                    aggregate_left |= child_right;
                    aggregate_right |= child_left;
                } else {
                    return false;
                }
            }
            if (!initialized || aggregate_left == 0 || aggregate_right == 0 || (aggregate_left & aggregate_right) != 0) {
                return false;
            }
            left_mask = aggregate_left;
            right_mask = aggregate_right;
            return true;
        }
        case ExpressionType::BOUND_COLUMN_REF:
        case ExpressionType::BOUND_CONSTANT:
        case ExpressionType::BOUND_SQL_VALUE:
        case ExpressionType::BOUND_PARAM:
        case ExpressionType::BOUND_AGGREGATE:
        case ExpressionType::BOUND_CASE:
        case ExpressionType::BOUND_CAST:
        case ExpressionType::BOUND_SUBQUERY:
        case ExpressionType::BOUND_COMPARISON:
        case ExpressionType::OPAQUE:
            return false;
    }
}

} // namespace yaap

