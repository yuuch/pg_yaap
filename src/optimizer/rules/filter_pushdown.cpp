#include "optimizer_core.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <functional>
#include <limits>
#include <map>
#include <utility>

#include "optimizer/logical/expression_rewriters.hpp"
#include "optimizer/logical/filter_rewrite_utils.hpp"
#include "optimizer/logical/logical_utils.hpp"
#include "optimizer/logical/mark_join_normalization.hpp"

namespace yaap {

namespace {

bool IsParamConstant(const BoundConstantExpression* c) {
    return c && !c->IsNull() && c->Text().size() >= 6 && c->Text().compare(0, 6, "param$") == 0;
}

bool IsNanConstant(const BoundConstantExpression* c) {
    return c && !c->IsNull() && (c->Text() == "NaN" || c->Text() == "nan" || c->Text() == "NAN");
}

bool TryParseStrictInt64(const std::string& s, int64_t& out) {
    if (s.empty()) {
        return false;
    }
    size_t start = 0;
    if (s[0] == '-') {
        if (s.size() == 1) {
            return false;
        }
        start = 1;
    }
    for (size_t i = start; i < s.size(); ++i) {
        if (!std::isdigit(static_cast<unsigned char>(s[i]))) {
            return false;
        }
    }
    char* end = nullptr;
    errno = 0;
    long long val = std::strtoll(s.c_str(), &end, 10);
    if (errno != 0 || !end || *end != '\0') {
        return false;
    }
    out = static_cast<int64_t>(val);
    return true;
}

bool IsKnownStringType(core::LogicalType type) {
    return type.IsStringLike() ||
           type.id == core::LogicalTypeId::TINYINT ||
           (type.id == core::LogicalTypeId::EXTERNAL &&
            type.physical_type == core::PhysicalType::FIXED_BYTES);
}

bool HasNonNumericChar(const std::string& s) {
    if (s.empty()) {
        return true;
    }
    for (unsigned char ch : s) {
        if (!std::isdigit(ch) && ch != '.' && ch != '+' && ch != '-' && ch != 'e' && ch != 'E') {
            return true;
        }
    }
    return false;
}

std::string TrimTrailingSpaces(const std::string& s) {
    size_t end = s.size();
    while (end > 0 && s[end - 1] == ' ') {
        --end;
    }
    return s.substr(0, end);
}

const BoundConstantExpression* UnwrapConstantExpr(const Expression* expr) {
    while (expr) {
        if (expr->type == ExpressionType::BOUND_CONSTANT) {
            return static_cast<const BoundConstantExpression*>(expr);
        }
        if (expr->type == ExpressionType::BOUND_CAST) {
            const auto* cast = static_cast<const BoundCastExpression*>(expr);
            const auto kid = cast->bound_fn.native_kernel_id;
            if (kid == yaap::core::NativeKernelId::kCastReinterpret ||
                kid == yaap::core::NativeKernelId::kCastBpcharTrim) {
                expr = cast->child.get();
                continue;
            }
            if (cast->child &&
                cast->child->return_type.IsIntegral() &&
                cast->return_type.IsIntegral() &&
                cast->child->return_type.id != core::LogicalTypeId::BOOLEAN &&
                cast->return_type.id != core::LogicalTypeId::BOOLEAN) {
                const auto src_id = cast->child->return_type.id;
                const auto dst_id = cast->return_type.id;
                const bool widening =
                    (dst_id == core::LogicalTypeId::BIGINT) ||
                    (dst_id == core::LogicalTypeId::INTEGER &&
                     (src_id == core::LogicalTypeId::TINYINT ||
                      src_id == core::LogicalTypeId::SMALLINT ||
                      src_id == core::LogicalTypeId::INTEGER)) ||
                    (dst_id == core::LogicalTypeId::SMALLINT &&
                     (src_id == core::LogicalTypeId::TINYINT ||
                      src_id == core::LogicalTypeId::SMALLINT));
                if (widening) {
                    expr = cast->child.get();
                    continue;
                }
            }
            return nullptr;
        }
        if (expr->type == ExpressionType::BOUND_FUNCTION) {
            const auto* fn = static_cast<const BoundFunctionExpression*>(expr);
            if (fn->children.size() == 1 && core::IsStringCastFunctionName(fn->function_name)) {
                expr = fn->children[0].get();
                continue;
            }
        }
        return nullptr;
    }
    return nullptr;
}

bool CanFoldStaticComparison(const BoundFunctionExpression* fn,
                             const BoundConstantExpression* c0,
                             const BoundConstantExpression* c1,
                             std::string& out_s0,
                             std::string& out_s1) {
    if (fn->bound_fn.IsValid() && fn->bound_fn.provider != core::FunctionProviderKind::NATIVE) {
        return false;
    }
    const core::LogicalType types[4] = {
        fn->children[0]->return_type,
        fn->children[1]->return_type,
        c0->return_type,
        c1->return_type,
    };
    for (const auto& t : types) {
        if (t.IsStringLike() && !t.SupportsByteHashEq()) {
            return false;
        }
    }
    const bool trim0 = fn->children[0]->return_type.TrimsTrailingSpaces() ||
                       c0->return_type.TrimsTrailingSpaces();
    const bool trim1 = fn->children[1]->return_type.TrimsTrailingSpaces() ||
                       c1->return_type.TrimsTrailingSpaces();
    out_s0 = trim0 ? TrimTrailingSpaces(c0->Text()) : c0->Text();
    out_s1 = trim1 ? TrimTrailingSpaces(c1->Text()) : c1->Text();
    return true;
}

bool IsExpressionStaticallyTrue(const Expression* expr) {
    if (!expr || expr->type != ExpressionType::BOUND_FUNCTION) {
        return false;
    }
    const auto* fn = static_cast<const BoundFunctionExpression*>(expr);
    if (fn->function_name != "=" || fn->children.size() != 2) {
        return false;
    }
    const auto* c0 = UnwrapConstantExpr(fn->children[0].get());
    const auto* c1 = UnwrapConstantExpr(fn->children[1].get());
    if (!c0 || !c1 || c0->IsNull() || c1->IsNull() ||
        IsParamConstant(c0) || IsParamConstant(c1) ||
        IsNanConstant(c0) || IsNanConstant(c1)) {
        return false;
    }
    std::string s0, s1;
    if (!CanFoldStaticComparison(fn, c0, c1, s0, s1)) {
        return false;
    }
    return s0 == s1;
}

bool IsExpressionStaticallyFalse(const Expression* expr) {
    if (!expr) {
        return false;
    }
    if (expr->type == ExpressionType::BOUND_CONSTANT) {
        const auto* c = static_cast<const BoundConstantExpression*>(expr);
        if (IsParamConstant(c)) {
            return false;
        }
        if (c->IsNull()) {
            return true;
        }
        if (c->return_type.id == core::LogicalTypeId::BOOLEAN) {
            if (c->val.HasInt64()) {
                return c->val.GetInt64() == 0;
            }
            const std::string& t = c->Text();
            return t == "false" || t == "FALSE" || t == "f" || t == "0";
        }
        return false;
    }
    if (expr->type == ExpressionType::BOUND_CONJUNCTION) {
        const auto* conj = static_cast<const BoundConjunctionExpression*>(expr);
        if (conj->conjunction_kind == ConjunctionKind::AND) {
            for (const auto& ch : conj->children) {
                if (IsExpressionStaticallyFalse(ch.get())) {
                    return true;
                }
            }
            return false;
        }
        if (conj->conjunction_kind == ConjunctionKind::OR && !conj->children.empty()) {
            for (const auto& ch : conj->children) {
                if (!IsExpressionStaticallyFalse(ch.get())) {
                    return false;
                }
            }
            return true;
        }
        return false;
    }
    if (expr->type != ExpressionType::BOUND_FUNCTION) {
        return false;
    }
    const auto* fn = static_cast<const BoundFunctionExpression*>(expr);
    if (fn->children.size() != 2) {
        return false;
    }
    const auto* c0 = UnwrapConstantExpr(fn->children[0].get());
    const auto* c1 = UnwrapConstantExpr(fn->children[1].get());
    if (!c0 || !c1 || c0->IsNull() || c1->IsNull() ||
        IsParamConstant(c0) || IsParamConstant(c1) ||
        IsNanConstant(c0) || IsNanConstant(c1)) {
        return false;
    }
    std::string s0, s1;
    if (!CanFoldStaticComparison(fn, c0, c1, s0, s1)) {
        return false;
    }
    if (fn->function_name == "=") {
        int64_t v0 = 0, v1 = 0;
        if (TryParseStrictInt64(c0->Text(), v0) && TryParseStrictInt64(c1->Text(), v1)) {
            return v0 != v1;
        }
        const bool both_string_types = IsKnownStringType(c0->return_type) && IsKnownStringType(c1->return_type);
        if (both_string_types || HasNonNumericChar(c0->Text()) || HasNonNumericChar(c1->Text())) {
            return s0 != s1;
        }
        return false;
    }
    if (fn->function_name == "<>" || fn->function_name == "!=") {
        return s0 == s1;
    }
    return false;
}

bool ExprMayThrow(const Expression* expr) {
    if (!expr) {
        return false;
    }
    switch (expr->type) {
        case ExpressionType::BOUND_FUNCTION: {
            const auto* fn = static_cast<const BoundFunctionExpression*>(expr);
            if (fn->bound_fn.IsValid()) {
                if (fn->bound_fn.provider != core::FunctionProviderKind::NATIVE ||
                    fn->bound_fn.properties.can_throw_on_active_row) {
                    return true;
                }
            }
            for (const auto& ch : fn->children) {
                if (ExprMayThrow(ch.get())) {
                    return true;
                }
            }
            return ExprMayThrow(fn->filter_expr.get());
        }
        case ExpressionType::BOUND_CAST: {
            const auto* cast = static_cast<const BoundCastExpression*>(expr);
            if (!cast->try_cast && cast->bound_fn.IsValid()) {
                if (cast->bound_fn.provider != core::FunctionProviderKind::NATIVE ||
                    cast->bound_fn.properties.can_throw_on_active_row) {
                    return true;
                }
            }
            return ExprMayThrow(cast->child.get());
        }
        case ExpressionType::BOUND_CONJUNCTION: {
            const auto* conj = static_cast<const BoundConjunctionExpression*>(expr);
            for (const auto& ch : conj->children) {
                if (ExprMayThrow(ch.get())) {
                    return true;
                }
            }
            return false;
        }
        case ExpressionType::BOUND_CASE: {
            const auto* c = static_cast<const BoundCaseExpression*>(expr);
            for (const auto& chk : c->case_checks) {
                if (ExprMayThrow(chk.when_expr.get()) || ExprMayThrow(chk.then_expr.get())) {
                    return true;
                }
            }
            return ExprMayThrow(c->else_expr.get());
        }
        case ExpressionType::BOUND_AGGREGATE: {
            const auto* agg = static_cast<const BoundAggregateExpression*>(expr);
            for (const auto& ch : agg->children) {
                if (ExprMayThrow(ch.get())) {
                    return true;
                }
            }
            return ExprMayThrow(agg->filter_expr.get());
        }
        default:
            return false;
    }
}

bool IsSafeSetopPushFilter(const Expression* expr) {
    if (!expr || ExprMayThrow(expr)) {
        return false;
    }
    if (expr->type == ExpressionType::BOUND_CONJUNCTION) {
        const auto* conj = static_cast<const BoundConjunctionExpression*>(expr);
        for (const auto& ch : conj->children) {
            if (!IsSafeSetopPushFilter(ch.get())) {
                return false;
            }
        }
        return !conj->children.empty();
    }
    if (expr->type != ExpressionType::BOUND_FUNCTION) {
        return false;
    }
    const auto* fn = static_cast<const BoundFunctionExpression*>(expr);
    if (fn->winref != 0 || fn->filter_expr != nullptr) {
        return false;
    }
    auto is_leaf_col_or_const = [](const Expression* op) -> bool {
        if (!op) return false;
        if (op->type == ExpressionType::BOUND_CONSTANT) return true;
        if (op->type == ExpressionType::BOUND_COLUMN_REF) {
            const auto& lt = op->return_type;
            if (lt.IsStringLike() && !lt.SupportsByteHashEq()) return false;
            return true;
        }
        return false;
    };
    if (fn->children.size() == 1 &&
        (fn->function_name == "is_null" || fn->function_name == "is_not_null")) {
        return is_leaf_col_or_const(fn->children[0].get());
    }
    if (fn->children.size() == 2 &&
        (fn->function_name == "=" || fn->function_name == "<>" || fn->function_name == "!=" ||
         fn->function_name == "<" || fn->function_name == "<=" ||
         fn->function_name == ">" || fn->function_name == ">=")) {
        return is_leaf_col_or_const(fn->children[0].get()) &&
               is_leaf_col_or_const(fn->children[1].get());
    }
    return false;
}

bool HasContradictoryConjuncts(const std::vector<std::unique_ptr<Expression>>& exprs) {
    struct ColIntBounds {
        bool has_eq = false;
        int64_t eq_val = 0;
        bool has_min = false;
        int64_t min_incl = 0;
        bool has_max = false;
        int64_t max_incl = 0;
        std::vector<int64_t> ne_vals;
    };
    struct ColStrBounds {
        bool has_eq = false;
        std::string eq_val;
        std::vector<std::string> ne_vals;
    };
    std::map<std::pair<size_t, size_t>, ColIntBounds> int_bounds;
    std::map<std::pair<size_t, size_t>, ColStrBounds> str_bounds;

    std::function<bool(const Expression*)> visit = [&](const Expression* e) -> bool {
        if (!e) {
            return false;
        }
        if (IsExpressionStaticallyFalse(e)) {
            return true;
        }
        if (e->type == ExpressionType::BOUND_CONJUNCTION) {
            const auto* conj = static_cast<const BoundConjunctionExpression*>(e);
            if (conj->conjunction_kind == ConjunctionKind::AND) {
                for (const auto& ch : conj->children) {
                    if (visit(ch.get())) {
                        return true;
                    }
                }
            }
            return false;
        }
        if (e->type != ExpressionType::BOUND_FUNCTION) {
            return false;
        }
        const auto* fn = static_cast<const BoundFunctionExpression*>(e);
        if (fn->children.size() != 2 || !fn->children[0] || !fn->children[1]) {
            return false;
        }
        const BoundColumnRefExpression* col = nullptr;
        const BoundConstantExpression* con = nullptr;
        std::string op = fn->function_name;
        if (fn->children[0]->type == ExpressionType::BOUND_COLUMN_REF) {
            col = static_cast<const BoundColumnRefExpression*>(fn->children[0].get());
            con = UnwrapConstantExpr(fn->children[1].get());
        } else if (fn->children[1]->type == ExpressionType::BOUND_COLUMN_REF) {
            col = static_cast<const BoundColumnRefExpression*>(fn->children[1].get());
            con = UnwrapConstantExpr(fn->children[0].get());
            if (op == "<") op = ">";
            else if (op == "<=") op = ">=";
            else if (op == ">") op = "<";
            else if (op == ">=") op = "<=";
        }
        if (!col || !con || IsParamConstant(con) || IsNanConstant(con)) {
            return false;
        }
        const bool is_cross_width_int_cmp =
            col->return_type.IsIntegral() && con->return_type.IsIntegral() &&
            col->return_type.id != core::LogicalTypeId::BOOLEAN &&
            con->return_type.id != core::LogicalTypeId::BOOLEAN;
        if (fn->bound_fn.IsValid() &&
            fn->bound_fn.provider != core::FunctionProviderKind::NATIVE &&
            !is_cross_width_int_cmp) {
            return false;
        }
        if (con->IsNull()) {
            if (op == "=" || op == "<>" || op == "!=" || op == "<" || op == "<=" || op == ">" || op == ">=") {
                return true;
            }
            return false;
        }
        const auto key = std::make_pair(col->binding.table_index.index, col->binding.column_index.index);
        if (col->return_type.IsIntegral()) {
            int64_t cv = 0;
            if (!TryParseStrictInt64(con->Text(), cv)) {
                return false;
            }
            auto& b = int_bounds[key];
            if (op == "=") {
                if (b.has_eq && b.eq_val != cv) return true;
                b.has_eq = true;
                b.eq_val = cv;
            } else if (op == "<>" || op == "!=") {
                b.ne_vals.push_back(cv);
            } else if (op == "<") {
                if (cv == std::numeric_limits<int64_t>::min()) return true;
                b.max_incl = b.has_max ? std::min(b.max_incl, cv - 1) : (cv - 1);
                b.has_max = true;
            } else if (op == "<=") {
                b.max_incl = b.has_max ? std::min(b.max_incl, cv) : cv;
                b.has_max = true;
            } else if (op == ">") {
                if (cv == std::numeric_limits<int64_t>::max()) return true;
                b.min_incl = b.has_min ? std::max(b.min_incl, cv + 1) : (cv + 1);
                b.has_min = true;
            } else if (op == ">=") {
                b.min_incl = b.has_min ? std::max(b.min_incl, cv) : cv;
                b.has_min = true;
            } else {
                return false;
            }
            if (b.has_min && b.has_max && b.min_incl > b.max_incl) return true;
            if (b.has_eq) {
                if ((b.has_min && b.eq_val < b.min_incl) || (b.has_max && b.eq_val > b.max_incl)) return true;
                for (int64_t nv : b.ne_vals) {
                    if (nv == b.eq_val) return true;
                }
            }
            if (b.has_min && b.has_max && b.min_incl == b.max_incl) {
                for (int64_t nv : b.ne_vals) {
                    if (nv == b.min_incl) return true;
                }
            }
            return false;
        }
        if (IsKnownStringType(col->return_type) && col->return_type.SupportsByteHashEq() &&
            !col->return_type.TrimsTrailingSpaces() && !con->return_type.TrimsTrailingSpaces()) {
            auto& b = str_bounds[key];
            if (op == "=") {
                if (b.has_eq && b.eq_val != con->Text()) return true;
                b.has_eq = true;
                b.eq_val = con->Text();
            } else if (op == "<>" || op == "!=") {
                b.ne_vals.push_back(con->Text());
            } else {
                return false;
            }
            if (b.has_eq) {
                for (const auto& nv : b.ne_vals) {
                    if (nv == b.eq_val) return true;
                }
            }
        }
        return false;
    };

    for (const auto& expr : exprs) {
        if (visit(expr.get())) {
            return true;
        }
    }
    return false;
}

bool SubtreeIsStaticallyEmpty(const LogicalOperator* op) {
    if (!op) {
        return false;
    }
    switch (op->type) {
        case LogicalOperatorType::LOGICAL_FILTER: {
            const auto* f = static_cast<const LogicalFilter*>(op);
            if (HasContradictoryConjuncts(f->expressions)) {
                return true;
            }
            return !f->children.empty() && SubtreeIsStaticallyEmpty(f->children[0].get());
        }
        case LogicalOperatorType::LOGICAL_GET: {
            const auto* get = static_cast<const LogicalGet*>(op);
            return HasContradictoryConjuncts(get->filters);
        }
        case LogicalOperatorType::LOGICAL_VALUES: {
            const auto* v = static_cast<const LogicalValues*>(op);
            return v->rows.empty();
        }
        case LogicalOperatorType::LOGICAL_PROJECTION:
        case LogicalOperatorType::LOGICAL_ORDER:
        case LogicalOperatorType::LOGICAL_DISTINCT:
        case LogicalOperatorType::LOGICAL_LIMIT:
        case LogicalOperatorType::LOGICAL_WINDOW:
        case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
            return !op->children.empty() && SubtreeIsStaticallyEmpty(op->children[0].get());
        case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
            return op->children.size() == 2 &&
                   (SubtreeIsStaticallyEmpty(op->children[0].get()) ||
                    SubtreeIsStaticallyEmpty(op->children[1].get()));
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
        case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
        case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
            const auto* j = static_cast<const LogicalComparisonJoin*>(op);
            if (j->children.size() != 2) {
                return false;
            }
            if (j->join_type == JOIN_INNER && HasContradictoryConjuncts(j->conditions)) {
                return true;
            }
            const bool l_empty = SubtreeIsStaticallyEmpty(j->children[0].get());
            const bool r_empty = SubtreeIsStaticallyEmpty(j->children[1].get());
            if (j->join_type == JOIN_INNER || j->join_type == JOIN_SEMI) {
                return l_empty || r_empty;
            }
            if (j->join_type == JOIN_LEFT || j->join_type == JOIN_ANTI ||
                j->join_type == JOIN_MARK || j->join_type == JOIN_SINGLE) {
                return l_empty;
            }
            if (j->join_type == JOIN_RIGHT) {
                return r_empty;
            }
            if (j->join_type == JOIN_FULL) {
                return l_empty && r_empty;
            }
            return false;
        }
        default:
            return false;
    }
}

void ForceSubtreeScansEmpty(LogicalOperator* op) {
    if (!op) {
        return;
    }
    op->estimated_cardinality = 0;
    if (op->type == LogicalOperatorType::LOGICAL_GET) {
        auto* get = static_cast<LogicalGet*>(op);
        get->filters.clear();
        get->filters.push_back(
            std::make_unique<BoundConstantExpression>(core::Value::Boolean(false)));
        return;
    }
    if (op->type == LogicalOperatorType::LOGICAL_FILTER) {
        auto* filter = static_cast<LogicalFilter*>(op);
        filter->expressions.clear();
        filter->expressions.push_back(
            std::make_unique<BoundConstantExpression>(core::Value::Boolean(false)));
    }
    if (op->type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
        auto* agg = static_cast<LogicalAggregate*>(op);
        if (agg->groups.empty()) {
            /* Scalar aggregation over empty input still emits 1 summary row;
             * empty its input subtree without zeroing the aggregate's output. */
            op->estimated_cardinality = 1;
            if (!op->children.empty()) {
                ForceSubtreeScansEmpty(op->children[0].get());
            }
            return;
        }
    }
    for (auto& ch : op->children) {
        ForceSubtreeScansEmpty(ch.get());
    }
}

bool IsNullConstantExpr(const Expression* expr) {
    if (!expr || expr->type != ExpressionType::BOUND_CONSTANT) {
        return false;
    }
    const auto* c = static_cast<const BoundConstantExpression*>(expr);
    return c->IsNull() && !IsParamConstant(c);
}

bool TryGetBoolConstantValue(const Expression* expr, bool& out) {
    if (!expr || expr->type != ExpressionType::BOUND_CONSTANT) {
        return false;
    }
    const auto* c = static_cast<const BoundConstantExpression*>(expr);
    if (c->IsNull() || IsParamConstant(c) || c->return_type.id != core::LogicalTypeId::BOOLEAN) {
        return false;
    }
    if (c->val.HasInt64()) {
        out = (c->val.GetInt64() != 0);
        return true;
    }
    const std::string& t = c->Text();
    if (t == "true" || t == "TRUE" || t == "t" || t == "1") {
        out = true;
        return true;
    }
    if (t == "false" || t == "FALSE" || t == "f" || t == "0") {
        out = false;
        return true;
    }
    return false;
}

bool IsPureFoldableExpr(const Expression* expr) {
    if (!expr) {
        return true;
    }
    switch (expr->type) {
        case ExpressionType::BOUND_CONSTANT:
        case ExpressionType::BOUND_COLUMN_REF:
            return true;
        case ExpressionType::BOUND_CAST:
            return IsPureFoldableExpr(static_cast<const BoundCastExpression*>(expr)->child.get());
        case ExpressionType::BOUND_CONJUNCTION: {
            const auto* conj = static_cast<const BoundConjunctionExpression*>(expr);
            for (const auto& ch : conj->children) {
                if (!IsPureFoldableExpr(ch.get())) {
                    return false;
                }
            }
            return true;
        }
        case ExpressionType::BOUND_CASE: {
            const auto* c = static_cast<const BoundCaseExpression*>(expr);
            for (const auto& chk : c->case_checks) {
                if (!IsPureFoldableExpr(chk.when_expr.get()) || !IsPureFoldableExpr(chk.then_expr.get())) {
                    return false;
                }
            }
            return IsPureFoldableExpr(c->else_expr.get());
        }
        case ExpressionType::BOUND_FUNCTION: {
            const auto* fn = static_cast<const BoundFunctionExpression*>(expr);
            if (fn->winref != 0 || fn->filter_expr != nullptr) {
                return false;
            }
            if (fn->bound_fn.IsValid() && !fn->bound_fn.properties.deterministic) {
                return false;
            }
            for (const auto& ch : fn->children) {
                if (!IsPureFoldableExpr(ch.get())) {
                    return false;
                }
            }
            return true;
        }
        default:
            return false;
    }
}

bool IsBoolNotFunction(const BoundFunctionExpression* fn) {
    if (!fn || fn->children.size() != 1 || fn->winref != 0 || fn->filter_expr != nullptr) {
        return false;
    }
    if (fn->bound_fn.IsValid() &&
        fn->bound_fn.provider == core::FunctionProviderKind::NATIVE &&
        fn->bound_fn.native_kernel_id == core::NativeKernelId::kBoolNot) {
        return true;
    }
    return fn->function_name == "bool_not" || fn->function_name == "not";
}

bool IsNonStrictFunctionName(const std::string& raw_name) {
    std::string name = raw_name;
    std::transform(name.begin(), name.end(), name.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return name == "is_null" || name == "is_not_null" ||
           name == "is_false" || name == "is_not_false" ||
           name == "is_true" || name == "is_not_true" ||
           name == "is_unknown" || name == "is_not_unknown" ||
           name == "is_distinct" || name == "is_not_distinct" ||
           name == "is_distinct_from" || name == "is_not_distinct_from" ||
           name == "coalesce" || name == "nullif" ||
           name == "greatest" || name == "least" ||
           name == "concat" || name == "concat_ws" ||
           name == "and" || name == "or" ||
           name == "in" || name == "not_in" || name == "in_const_set" ||
           name == "array_agg" || name == "string_agg";
}

bool IsStrictComparisonName(const std::string& n) {
    return n == "=" || n == "<>" || n == "!=" ||
           n == "<" || n == "<=" || n == ">" || n == ">=";
}

bool IsStrictFoldableFunction(const BoundFunctionExpression* fn) {
    if (!fn || fn->winref != 0 || fn->filter_expr != nullptr) {
        return false;
    }
    if (IsNonStrictFunctionName(fn->function_name)) {
        return false;
    }
    if (IsStrictComparisonName(fn->function_name)) {
        return !fn->bound_fn.IsValid() || fn->bound_fn.properties.deterministic;
    }
    if (!fn->return_type.IsValid()) {
        return false;
    }
    if (fn->bound_fn.IsValid()) {
        if (!fn->bound_fn.properties.deterministic || !fn->bound_fn.properties.default_null_behavior) {
            return false;
        }
        if (fn->bound_fn.provider == core::FunctionProviderKind::NATIVE &&
            fn->bound_fn.native_kernel_id == core::NativeKernelId::kInConstSet) {
            return false;
        }
        return true;
    }
    const std::string& n = fn->function_name;
    return n == "+" || n == "-" || n == "*" || n == "/" || n == "%" ||
           n == "||" || n == "unary_minus" || n == "unary_plus";
}

void FoldConstantNullExpr(std::unique_ptr<Expression>& expr);

void FoldNotIntoExpr(std::unique_ptr<Expression>& out_expr, std::unique_ptr<Expression> child) {
    if (!child) {
        return;
    }
    if (IsNullConstantExpr(child.get())) {
        out_expr = std::make_unique<BoundConstantExpression>(
            core::Value::Null(core::LogicalType::Boolean()));
        return;
    }
    bool bval = false;
    if (TryGetBoolConstantValue(child.get(), bval)) {
        out_expr = std::make_unique<BoundConstantExpression>(core::Value::Boolean(!bval));
        return;
    }
    if (child->type == ExpressionType::BOUND_CONJUNCTION) {
        auto* inner_conj = static_cast<BoundConjunctionExpression*>(child.get());
        if (inner_conj->conjunction_kind == ConjunctionKind::NOT && inner_conj->children.size() == 1) {
            out_expr = std::move(inner_conj->children[0]);
            return;
        }
        if ((inner_conj->conjunction_kind == ConjunctionKind::OR ||
             inner_conj->conjunction_kind == ConjunctionKind::AND) &&
            !inner_conj->children.empty()) {
            const ConjunctionKind flipped = (inner_conj->conjunction_kind == ConjunctionKind::OR)
                                                ? ConjunctionKind::AND
                                                : ConjunctionKind::OR;
            auto rebuilt = std::make_unique<BoundConjunctionExpression>(flipped);
            rebuilt->children.reserve(inner_conj->children.size());
            for (auto& sub : inner_conj->children) {
                auto neg = std::make_unique<BoundConjunctionExpression>(ConjunctionKind::NOT);
                neg->children.push_back(std::move(sub));
                rebuilt->children.push_back(std::move(neg));
            }
            out_expr = std::move(rebuilt);
            FoldConstantNullExpr(out_expr);
            return;
        }
    } else if (child->type == ExpressionType::BOUND_FUNCTION) {
        auto* inner_fn = static_cast<BoundFunctionExpression*>(child.get());
        if (IsBoolNotFunction(inner_fn)) {
            out_expr = std::move(inner_fn->children[0]);
            return;
        }
    }
    if (out_expr && out_expr->type == ExpressionType::BOUND_CONJUNCTION) {
        auto* conj = static_cast<BoundConjunctionExpression*>(out_expr.get());
        conj->children.clear();
        conj->children.push_back(std::move(child));
    } else if (out_expr && out_expr->type == ExpressionType::BOUND_FUNCTION) {
        auto* fn = static_cast<BoundFunctionExpression*>(out_expr.get());
        fn->children.clear();
        fn->children.push_back(std::move(child));
    }
}

void FoldConstantNullExpr(std::unique_ptr<Expression>& expr) {
    if (!expr) {
        return;
    }
    switch (expr->type) {
        case ExpressionType::BOUND_CAST: {
            auto* cast = static_cast<BoundCastExpression*>(expr.get());
            FoldConstantNullExpr(cast->child);
            if (IsNullConstantExpr(cast->child.get()) && cast->return_type.IsValid()) {
                expr = std::make_unique<BoundConstantExpression>(
                    core::Value::Null(cast->return_type));
            }
            return;
        }
        case ExpressionType::BOUND_CASE: {
            auto* c = static_cast<BoundCaseExpression*>(expr.get());
            for (auto& chk : c->case_checks) {
                FoldConstantNullExpr(chk.when_expr);
                FoldConstantNullExpr(chk.then_expr);
            }
            FoldConstantNullExpr(c->else_expr);
            return;
        }
        case ExpressionType::BOUND_AGGREGATE: {
            auto* agg = static_cast<BoundAggregateExpression*>(expr.get());
            for (auto& ch : agg->children) {
                FoldConstantNullExpr(ch);
            }
            FoldConstantNullExpr(agg->filter_expr);
            return;
        }
        case ExpressionType::BOUND_FUNCTION: {
            auto* fn = static_cast<BoundFunctionExpression*>(expr.get());
            if (fn->winref != 0 || fn->filter_expr != nullptr) {
                return;
            }
            for (auto& ch : fn->children) {
                FoldConstantNullExpr(ch);
            }
            if (fn->children.size() == 1 && fn->children[0]) {
                if (IsBoolNotFunction(fn)) {
                    auto child = std::move(fn->children[0]);
                    FoldNotIntoExpr(expr, std::move(child));
                    return;
                }
                if (fn->children[0]->type == ExpressionType::BOUND_CONSTANT) {
                    const auto* c = static_cast<const BoundConstantExpression*>(fn->children[0].get());
                    if (!IsParamConstant(c)) {
                        if (fn->function_name == "is_null") {
                            expr = std::make_unique<BoundConstantExpression>(
                                core::Value::Boolean(c->IsNull()));
                            return;
                        }
                        if (fn->function_name == "is_not_null") {
                            expr = std::make_unique<BoundConstantExpression>(
                                core::Value::Boolean(!c->IsNull()));
                            return;
                        }
                        if (fn->function_name == "is_false" || fn->function_name == "is_not_false") {
                            const bool invert = (fn->function_name == "is_not_false");
                            if (c->IsNull()) {
                                expr = std::make_unique<BoundConstantExpression>(
                                    core::Value::Boolean(invert));
                                return;
                            }
                            bool bval = false;
                            if (TryGetBoolConstantValue(c, bval)) {
                                expr = std::make_unique<BoundConstantExpression>(
                                    core::Value::Boolean(invert ? bval : !bval));
                                return;
                            }
                        }
                    }
                }
            }
            if (IsStrictFoldableFunction(fn)) {
                bool has_null_arg = false;
                for (const auto& ch : fn->children) {
                    if (IsNullConstantExpr(ch.get())) {
                        has_null_arg = true;
                        break;
                    }
                }
                if (has_null_arg && IsPureFoldableExpr(fn)) {
                    const core::LogicalType null_type = fn->return_type.IsValid()
                        ? fn->return_type
                        : core::LogicalType::Boolean();
                    expr = std::make_unique<BoundConstantExpression>(
                        core::Value::Null(null_type));
                    return;
                }
            }
            return;
        }
        case ExpressionType::BOUND_CONJUNCTION: {
            auto* conj = static_cast<BoundConjunctionExpression*>(expr.get());
            for (auto& ch : conj->children) {
                FoldConstantNullExpr(ch);
            }
            if (conj->conjunction_kind == ConjunctionKind::NOT) {
                if (conj->children.size() == 1) {
                    auto child = std::move(conj->children[0]);
                    FoldNotIntoExpr(expr, std::move(child));
                }
                return;
            }
            const bool is_and = (conj->conjunction_kind == ConjunctionKind::AND);
            const bool short_circuit_val = !is_and; /* false for AND, true for OR */
            const bool identity_val = is_and;       /* true for AND, false for OR */
            std::vector<std::unique_ptr<Expression>> flattened;
            flattened.reserve(conj->children.size());
            for (auto& ch : conj->children) {
                if (ch && ch->type == ExpressionType::BOUND_CONJUNCTION &&
                    static_cast<BoundConjunctionExpression*>(ch.get())->conjunction_kind == conj->conjunction_kind) {
                    auto* sub = static_cast<BoundConjunctionExpression*>(ch.get());
                    for (auto& gch : sub->children) {
                        flattened.push_back(std::move(gch));
                    }
                } else {
                    flattened.push_back(std::move(ch));
                }
            }
            bool saw_short_circuit = false;
            bool all_pure = true;
            for (const auto& ch : flattened) {
                bool bval = false;
                if (TryGetBoolConstantValue(ch.get(), bval) && bval == short_circuit_val) {
                    saw_short_circuit = true;
                }
                if (!IsPureFoldableExpr(ch.get())) {
                    all_pure = false;
                }
            }
            if (saw_short_circuit && all_pure) {
                expr = std::make_unique<BoundConstantExpression>(
                    core::Value::Boolean(short_circuit_val));
                return;
            }
            std::vector<std::unique_ptr<Expression>> kept;
            kept.reserve(flattened.size());
            bool kept_null = false;
            for (auto& ch : flattened) {
                bool bval = false;
                if (TryGetBoolConstantValue(ch.get(), bval) && bval == identity_val) {
                    continue;
                }
                if (IsNullConstantExpr(ch.get())) {
                    if (kept_null) {
                        continue;
                    }
                    kept_null = true;
                }
                kept.push_back(std::move(ch));
            }
            if (kept.empty()) {
                expr = std::make_unique<BoundConstantExpression>(
                    core::Value::Boolean(identity_val));
                return;
            }
            if (kept.size() == 1) {
                expr = std::move(kept[0]);
                return;
            }
            conj->children = std::move(kept);
            return;
        }
        default:
            return;
    }
}

void FoldConstantNullExpressionsInPlan(LogicalOperator* op) {
    if (!op) {
        return;
    }
    switch (op->type) {
        case LogicalOperatorType::LOGICAL_FILTER: {
            auto* f = static_cast<LogicalFilter*>(op);
            for (auto& e : f->expressions) {
                FoldConstantNullExpr(e);
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_GET: {
            auto* get = static_cast<LogicalGet*>(op);
            for (auto& e : get->filters) {
                FoldConstantNullExpr(e);
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_PROJECTION: {
            auto* proj = static_cast<LogicalProjection*>(op);
            for (auto& e : proj->expressions) {
                FoldConstantNullExpr(e);
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
        case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
        case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
            auto* j = static_cast<LogicalComparisonJoin*>(op);
            /* Only fold constant-NULL conditions on plain INNER joins.
             * Non-inner joins (ANTI/SEMI/MARK/OUTER, e.g. CAST(NULL AS INT) NOT IN
             * (SELECT id FROM t) lowered to JOIN_ANTI with IS NOT FALSE(NULL = id))
             * must preserve their RHS table references and null-aware semantics. */
            if (j->join_type == JOIN_INNER && !j->null_aware_mark) {
                for (auto& e : j->conditions) {
                    FoldConstantNullExpr(e);
                }
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
            auto* agg = static_cast<LogicalAggregate*>(op);
            for (auto& e : agg->groups) {
                FoldConstantNullExpr(e);
            }
            for (auto& e : agg->expressions) {
                FoldConstantNullExpr(e);
            }
            break;
        }
        default:
            break;
    }
    for (auto& ch : op->children) {
        FoldConstantNullExpressionsInPlan(ch.get());
    }
}

bool TryExtractBranchOutputs(const LogicalOperator* branch,
                             size_t expected_cols,
                             std::vector<ColumnBinding>& out_bindings,
                             std::vector<std::string>& out_names,
                             std::vector<core::LogicalType>* out_types = nullptr) {
    out_bindings.clear();
    out_names.clear();
    if (out_types != nullptr) {
        out_types->clear();
    }
    while (branch) {
        switch (branch->type) {
            case LogicalOperatorType::LOGICAL_FILTER:
            case LogicalOperatorType::LOGICAL_ORDER:
            case LogicalOperatorType::LOGICAL_DISTINCT:
            case LogicalOperatorType::LOGICAL_LIMIT:
            case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
                if (branch->children.size() != 1) {
                    return false;
                }
                branch = branch->children[0].get();
                continue;
            case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
                if (branch->children.size() != 2) {
                    return false;
                }
                branch = branch->children[1].get();
                continue;
            case LogicalOperatorType::LOGICAL_RECURSIVE_CTE:
                if (branch->children.size() != 3) {
                    return false;
                }
                branch = branch->children[2].get();
                continue;
            case LogicalOperatorType::LOGICAL_PROJECTION: {
                const auto* proj = static_cast<const LogicalProjection*>(branch);
                if (proj->expressions.size() != expected_cols) {
                    return false;
                }
                out_bindings.reserve(expected_cols);
                out_names.reserve(expected_cols);
                if (out_types != nullptr) {
                    out_types->reserve(expected_cols);
                }
                for (size_t i = 0; i < expected_cols; ++i) {
                    out_bindings.push_back(ColumnBinding{proj->table_index, ProjectionIndex{i}});
                    out_names.push_back(i < proj->output_names.size() ? proj->output_names[i]
                                                                      : "col" + std::to_string(i + 1));
                    if (out_types != nullptr) {
                        out_types->push_back(proj->expressions[i]
                                                 ? proj->expressions[i]->return_type
                                                 : core::LogicalType::Invalid());
                    }
                }
                return true;
            }
            case LogicalOperatorType::LOGICAL_SET_OPERATION: {
                const auto* sub = static_cast<const LogicalSetOperation*>(branch);
                if (sub->output_names.size() != expected_cols) {
                    return false;
                }
                if (out_types != nullptr) {
                    if (!sub->children.empty() && sub->children[0] != nullptr) {
                        std::vector<ColumnBinding> sub_bindings;
                        std::vector<std::string> sub_names;
                        if (!TryExtractBranchOutputs(
                                sub->children[0].get(), expected_cols, sub_bindings, sub_names, out_types) ||
                            out_types->size() != expected_cols) {
                            out_types->assign(expected_cols, core::LogicalType::Invalid());
                        }
                    } else {
                        out_types->assign(expected_cols, core::LogicalType::Invalid());
                    }
                }
                out_bindings.reserve(expected_cols);
                out_names.reserve(expected_cols);
                for (size_t i = 0; i < expected_cols; ++i) {
                    out_bindings.push_back(ColumnBinding{sub->table_index, ProjectionIndex{i}});
                    out_names.push_back(sub->output_names[i]);
                }
                return true;
            }
            case LogicalOperatorType::LOGICAL_CTE_REF: {
                const auto* cte_ref = static_cast<const LogicalCTERef*>(branch);
                if (cte_ref->output_names.size() != expected_cols) {
                    return false;
                }
                out_bindings.reserve(expected_cols);
                out_names.reserve(expected_cols);
                if (out_types != nullptr) {
                    out_types->reserve(expected_cols);
                }
                for (size_t i = 0; i < expected_cols; ++i) {
                    out_bindings.push_back(ColumnBinding{cte_ref->table_index, ProjectionIndex{i}});
                    out_names.push_back(cte_ref->output_names[i]);
                    if (out_types != nullptr) {
                        out_types->push_back(i < cte_ref->output_types.size()
                                                 ? cte_ref->output_types[i].logical_type
                                                 : core::LogicalType::Invalid());
                    }
                }
                return true;
            }
            case LogicalOperatorType::LOGICAL_GET: {
                const auto* get = static_cast<const LogicalGet*>(branch);
                if (get->projected_columns.size() != expected_cols) {
                    return false;
                }
                out_bindings.reserve(expected_cols);
                out_names.reserve(expected_cols);
                if (out_types != nullptr) {
                    out_types->reserve(expected_cols);
                }
                for (size_t i = 0; i < expected_cols; ++i) {
                    auto proj_idx = get->projected_columns[i];
                    out_bindings.push_back(ColumnBinding{get->table_index, proj_idx});
                    out_names.push_back(proj_idx.index < get->output_names.size()
                                            ? get->output_names[proj_idx.index]
                                            : "col" + std::to_string(i + 1));
                    if (out_types != nullptr) {
                        out_types->push_back(proj_idx.index < get->output_types.size()
                                                 ? get->output_types[proj_idx.index].logical_type
                                                 : core::LogicalType::Invalid());
                    }
                }
                return true;
            }
            case LogicalOperatorType::LOGICAL_VALUES: {
                const auto* values = static_cast<const LogicalValues*>(branch);
                const size_t n_cols = values->projected_columns.empty()
                    ? values->output_types.size()
                    : values->projected_columns.size();
                if (n_cols != expected_cols) {
                    return false;
                }
                out_bindings.reserve(expected_cols);
                out_names.reserve(expected_cols);
                if (out_types != nullptr) {
                    out_types->reserve(expected_cols);
                }
                for (size_t i = 0; i < expected_cols; ++i) {
                    auto proj_idx = values->projected_columns.empty()
                        ? ProjectionIndex{i}
                        : values->projected_columns[i];
                    out_bindings.push_back(ColumnBinding{values->table_index, proj_idx});
                    out_names.push_back(proj_idx.index < values->output_names.size()
                                            ? values->output_names[proj_idx.index]
                                            : "column" + std::to_string(i + 1));
                    if (out_types != nullptr) {
                        out_types->push_back(proj_idx.index < values->output_types.size()
                                                 ? values->output_types[proj_idx.index].logical_type
                                                 : core::LogicalType::Invalid());
                    }
                }
                return true;
            }
            default:
                return false;
        }
    }
    return false;
}

bool IsBranchStaticallyFalse(const LogicalOperator* branch,
                             const std::vector<std::unique_ptr<Expression>>& branch_filters) {
    if (!branch || branch_filters.empty()) {
        return false;
    }
    for (const auto& f : branch_filters) {
        if (IsExpressionStaticallyFalse(f.get())) {
            return true;
        }
    }
    while (branch) {
        if (branch->type == LogicalOperatorType::LOGICAL_FILTER ||
            branch->type == LogicalOperatorType::LOGICAL_ORDER ||
            branch->type == LogicalOperatorType::LOGICAL_DISTINCT ||
            branch->type == LogicalOperatorType::LOGICAL_LIMIT ||
            branch->type == LogicalOperatorType::LOGICAL_EXPAND_ROWS) {
            if (branch->children.size() != 1) {
                return false;
            }
            branch = branch->children[0].get();
            continue;
        }
        if (branch->type == LogicalOperatorType::LOGICAL_MATERIALIZED_CTE) {
            if (branch->children.size() != 2) {
                return false;
            }
            branch = branch->children[1].get();
            continue;
        }
        if (branch->type == LogicalOperatorType::LOGICAL_RECURSIVE_CTE) {
            if (branch->children.size() != 3) {
                return false;
            }
            branch = branch->children[2].get();
            continue;
        }
        break;
    }
    if (!branch) {
        return false;
    }
    if (branch->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        const auto* proj = static_cast<const LogicalProjection*>(branch);
        std::map<std::pair<size_t, size_t>, Expression*> replacements;
        for (size_t i = 0; i < proj->expressions.size(); ++i) {
            replacements.emplace(std::make_pair(proj->table_index.index, i), proj->expressions[i].get());
        }
        for (const auto& f : branch_filters) {
            if (CanRewriteProjectionFilter(f.get(), replacements)) {
                auto rewritten = CloneExpressionWithExpressionReplacements(f.get(), replacements);
                if (IsExpressionStaticallyFalse(rewritten.get())) {
                    return true;
                }
            }
        }
        return false;
    }
    if (branch->type == LogicalOperatorType::LOGICAL_SET_OPERATION) {
        const auto* sub = static_cast<const LogicalSetOperation*>(branch);
        if (sub->setop_type != SetOperationType::UNION || !sub->all ||
            sub->children.size() != 2 || !sub->children[0] || !sub->children[1]) {
            return false;
        }
        const size_t ncols = sub->output_names.size();
        for (size_t b = 0; b < 2; ++b) {
            std::vector<ColumnBinding> child_bindings;
            std::vector<std::string> child_names;
            std::vector<core::LogicalType> child_types;
            if (!TryExtractBranchOutputs(sub->children[b].get(), ncols, child_bindings, child_names, &child_types)) {
                return false;
            }
            std::vector<std::unique_ptr<BoundColumnRefExpression>> refs;
            std::map<std::pair<size_t, size_t>, Expression*> replacements;
            refs.reserve(ncols);
            for (size_t i = 0; i < ncols; ++i) {
                refs.push_back(std::make_unique<BoundColumnRefExpression>(
                    child_bindings[i],
                    "setop_branch",
                    child_names[i],
                    i < child_types.size() ? child_types[i] : core::LogicalType::Invalid()));
                replacements.emplace(std::make_pair(sub->table_index.index, i), refs.back().get());
            }
            std::vector<std::unique_ptr<Expression>> child_filters;
            child_filters.reserve(branch_filters.size());
            for (const auto& f : branch_filters) {
                child_filters.push_back(CloneExpressionWithExpressionReplacements(f.get(), replacements));
            }
            if (!IsBranchStaticallyFalse(sub->children[b].get(), child_filters)) {
                return false;
            }
        }
        return true;
    }
    return false;
}

void SplitFiltersByChildTables(std::vector<std::unique_ptr<Expression>>& expressions,
                               const std::set<size_t>& left_tables,
                               const std::set<size_t>& right_tables,
                               bool route_non_left_to_right,
                               std::vector<std::unique_ptr<Expression>>& keep_filters,
                               std::vector<std::unique_ptr<Expression>>& left_filters,
                               std::vector<std::unique_ptr<Expression>>& right_filters) {
    for (auto& expression : expressions) {
        std::set<size_t> referenced_tables;
        CollectReferencedTables(expression.get(), referenced_tables);

        if (!referenced_tables.empty() && IsSubset(referenced_tables, left_tables)) {
            left_filters.push_back(std::move(expression));
        } else if (!referenced_tables.empty() && IsSubset(referenced_tables, right_tables)) {
            right_filters.push_back(std::move(expression));
        } else if (route_non_left_to_right && !referenced_tables.empty()) {
            bool references_left = false;
            for (auto table_index : referenced_tables) {
                if (left_tables.find(table_index) != left_tables.end()) {
                    references_left = true;
                    break;
                }
            }
            if (!references_left) {
                right_filters.push_back(std::move(expression));
            } else {
                keep_filters.push_back(std::move(expression));
            }
        } else {
            keep_filters.push_back(std::move(expression));
        }
    }
}

std::unique_ptr<LogicalOperator> MakeCrossProductNode(std::unique_ptr<LogicalOperator> left,
                                                      std::unique_ptr<LogicalOperator> right) {
    auto cross_product = std::make_unique<LogicalCrossProduct>();
    cross_product->children.push_back(std::move(left));
    cross_product->children.push_back(std::move(right));
    cross_product->estimated_cardinality =
        cross_product->children[0]->estimated_cardinality * cross_product->children[1]->estimated_cardinality;
    return cross_product;
}

struct JoinConditionPushPolicy {
    bool push_left = false;
    bool push_right = false;
    bool convert_empty_inner_join = false;
};

JoinConditionPushPolicy GetJoinConditionPushPolicy(const LogicalOperator& join_plan) {
    if (join_plan.type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
        join_plan.type == LogicalOperatorType::LOGICAL_DELIM_JOIN) {
        auto& dep = static_cast<const LogicalComparisonJoin&>(join_plan);
        if (dep.join_type == JOIN_MARK && dep.null_aware_mark) {
            return {false, false, false};
        }
        return {false, true, false};
    }
    if (join_plan.type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
        return {};
    }

    auto& join = static_cast<const LogicalComparisonJoin&>(join_plan);
    switch (join.join_type) {
        case JOIN_INNER:
            return {true, true, true};
        case JOIN_LEFT:
            /* Right-only ON predicates can be applied before the join without
             * removing preserved left rows. Left-only predicates must stay in
             * ON so those rows still receive null-extended output. */
            return {false, true, false};
        case JOIN_RIGHT:
            /* Symmetric rule for RIGHT OUTER JOIN. */
            return {true, false, false};
        case JOIN_SEMI:
            return {true, true, false};
        case JOIN_ANTI:
            return {false, true, false};
        case JOIN_MARK:
            return {false, !join.null_aware_mark, false};
        case JOIN_SINGLE:
            return {false, true, false};
        default:
            return {};
    }
}

void CollectKnownOutputConstants(const LogicalOperator* op,
                                 std::map<std::pair<size_t, size_t>, const BoundConstantExpression*>& out) {
    if (!op) {
        return;
    }
    auto scan_exprs = [&](const std::vector<std::unique_ptr<Expression>>& exprs) {
        std::function<void(const Expression*)> visit = [&](const Expression* e) {
            if (!e) return;
            if (e->type == ExpressionType::BOUND_CONJUNCTION) {
                const auto* conj = static_cast<const BoundConjunctionExpression*>(e);
                if (conj->conjunction_kind == ConjunctionKind::AND) {
                    for (const auto& ch : conj->children) visit(ch.get());
                }
                return;
            }
            if (e->type != ExpressionType::BOUND_FUNCTION) return;
            const auto* fn = static_cast<const BoundFunctionExpression*>(e);
            if (fn->function_name != "=" || fn->children.size() != 2) return;
            const BoundColumnRefExpression* col = nullptr;
            const BoundConstantExpression* con = nullptr;
            if (fn->children[0]->type == ExpressionType::BOUND_COLUMN_REF) {
                col = static_cast<const BoundColumnRefExpression*>(fn->children[0].get());
                con = UnwrapConstantExpr(fn->children[1].get());
            } else if (fn->children[1]->type == ExpressionType::BOUND_COLUMN_REF) {
                col = static_cast<const BoundColumnRefExpression*>(fn->children[1].get());
                con = UnwrapConstantExpr(fn->children[0].get());
            }
            if (col && con && !con->IsNull() && !IsParamConstant(con)) {
                out[{col->binding.table_index.index, col->binding.column_index.index}] = con;
            }
        };
        for (const auto& expr : exprs) visit(expr.get());
    };

    switch (op->type) {
        case LogicalOperatorType::LOGICAL_GET: {
            const auto* get = static_cast<const LogicalGet*>(op);
            scan_exprs(get->filters);
            return;
        }
        case LogicalOperatorType::LOGICAL_FILTER: {
            const auto* f = static_cast<const LogicalFilter*>(op);
            if (!f->children.empty()) CollectKnownOutputConstants(f->children[0].get(), out);
            scan_exprs(f->expressions);
            return;
        }
        case LogicalOperatorType::LOGICAL_PROJECTION: {
            const auto* proj = static_cast<const LogicalProjection*>(op);
            if (!proj->children.empty()) CollectKnownOutputConstants(proj->children[0].get(), out);
            for (size_t i = 0; i < proj->expressions.size(); ++i) {
                const Expression* pe = proj->expressions[i].get();
                if (!pe) continue;
                if (pe->type == ExpressionType::BOUND_CONSTANT) {
                    const auto* con = static_cast<const BoundConstantExpression*>(pe);
                    if (!con->IsNull() && !IsParamConstant(con)) {
                        out[{proj->table_index.index, i}] = con;
                    }
                } else if (pe->type == ExpressionType::BOUND_COLUMN_REF) {
                    const auto* ref = static_cast<const BoundColumnRefExpression*>(pe);
                    auto it = out.find({ref->binding.table_index.index, ref->binding.column_index.index});
                    if (it != out.end()) {
                        out[{proj->table_index.index, i}] = it->second;
                    }
                }
            }
            return;
        }
        case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
            const auto* agg = static_cast<const LogicalAggregate*>(op);
            if (!agg->children.empty()) CollectKnownOutputConstants(agg->children[0].get(), out);
            for (size_t i = 0; i < agg->groups.size(); ++i) {
                const Expression* ge = agg->groups[i].get();
                if (ge && ge->type == ExpressionType::BOUND_COLUMN_REF) {
                    const auto* ref = static_cast<const BoundColumnRefExpression*>(ge);
                    auto it = out.find({ref->binding.table_index.index, ref->binding.column_index.index});
                    if (it != out.end()) {
                        out[{agg->group_index.index, i}] = it->second;
                    }
                }
            }
            return;
        }
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
        case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
        case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
            const auto* j = static_cast<const LogicalComparisonJoin*>(op);
            if (j->children.size() == 2) {
                if (j->join_type == JOIN_INNER) {
                    CollectKnownOutputConstants(j->children[0].get(), out);
                    CollectKnownOutputConstants(j->children[1].get(), out);
                } else if (j->join_type == JOIN_RIGHT) {
                    CollectKnownOutputConstants(j->children[1].get(), out);
                } else if (j->join_type != JOIN_FULL) {
                    CollectKnownOutputConstants(j->children[0].get(), out);
                }
            }
            return;
        }
        case LogicalOperatorType::LOGICAL_CROSS_PRODUCT: {
            for (const auto& ch : op->children) CollectKnownOutputConstants(ch.get(), out);
            return;
        }
        case LogicalOperatorType::LOGICAL_ORDER:
        case LogicalOperatorType::LOGICAL_DISTINCT:
        case LogicalOperatorType::LOGICAL_LIMIT:
        case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
        case LogicalOperatorType::LOGICAL_WINDOW: {
            if (!op->children.empty()) CollectKnownOutputConstants(op->children[0].get(), out);
            return;
        }
        default:
            return;
    }
}

std::unique_ptr<Expression> TryDeriveRightFilterFromLeftConstant(
    const BoundFunctionExpression* fn,
    const std::map<std::pair<size_t, size_t>, const BoundConstantExpression*>& left_const_eqs,
    const std::set<size_t>& right_tables,
    const std::map<std::pair<size_t, size_t>, const BoundConstantExpression*>* right_const_eqs = nullptr) {
    if (!fn || fn->function_name != "=" || fn->children.size() != 2 ||
        !fn->children[0] || !fn->children[1] ||
        fn->children[0]->type != ExpressionType::BOUND_COLUMN_REF ||
        fn->children[1]->type != ExpressionType::BOUND_COLUMN_REF) {
        return nullptr;
    }
    if (fn->bound_fn.IsValid() && !fn->bound_fn.properties.deterministic) {
        return nullptr;
    }
    const auto* c0 = static_cast<const BoundColumnRefExpression*>(fn->children[0].get());
    const auto* c1 = static_cast<const BoundColumnRefExpression*>(fn->children[1].get());
    const BoundColumnRefExpression* lcol = nullptr;
    const BoundColumnRefExpression* rcol = nullptr;
    const BoundConstantExpression* con = nullptr;
    bool left_on_lhs = false;
    auto it0 = left_const_eqs.find({c0->binding.table_index.index, c0->binding.column_index.index});
    if (it0 != left_const_eqs.end() && right_tables.count(c1->binding.table_index.index)) {
        lcol = c0;
        rcol = c1;
        con = it0->second;
        left_on_lhs = true;
    } else {
        auto it1 = left_const_eqs.find({c1->binding.table_index.index, c1->binding.column_index.index});
        if (it1 != left_const_eqs.end() && right_tables.count(c0->binding.table_index.index)) {
            lcol = c1;
            rcol = c0;
            con = it1->second;
            left_on_lhs = false;
        }
    }
    if (!lcol || !rcol || !con) {
        return nullptr;
    }
    std::unique_ptr<BoundConstantExpression> typed_con;
    if (con->return_type == lcol->return_type &&
        con->return_type.StoragePhysicalType() == lcol->return_type.StoragePhysicalType() &&
        con->return_type.TrimsTrailingSpaces() == lcol->return_type.TrimsTrailingSpaces()) {
        typed_con = con->Clone();
    } else if (con->return_type.IsIntegral() && lcol->return_type.IsIntegral() &&
               con->return_type.id != core::LogicalTypeId::BOOLEAN &&
               lcol->return_type.id != core::LogicalTypeId::BOOLEAN) {
        int64_t iv = 0;
        if (!TryParseStrictInt64(con->Text(), iv)) {
            return nullptr;
        }
        if (lcol->return_type.id == core::LogicalTypeId::BIGINT) {
            typed_con = std::make_unique<BoundConstantExpression>(core::Value::Bigint(iv));
        } else if (lcol->return_type.id == core::LogicalTypeId::INTEGER &&
                   iv >= std::numeric_limits<int32_t>::min() &&
                   iv <= std::numeric_limits<int32_t>::max()) {
            typed_con = std::make_unique<BoundConstantExpression>(core::Value::Integer(static_cast<int32_t>(iv)));
        } else if (lcol->return_type.id == core::LogicalTypeId::SMALLINT &&
                   iv >= std::numeric_limits<int16_t>::min() &&
                   iv <= std::numeric_limits<int16_t>::max()) {
            typed_con = std::make_unique<BoundConstantExpression>(core::Value::Smallint(static_cast<int16_t>(iv)));
        } else {
            return nullptr;
        }
    } else {
        return nullptr;
    }
    if (lcol->return_type.IsStringLike() && !lcol->return_type.SupportsByteHashEq()) {
        return nullptr;
    }
    if (right_const_eqs != nullptr) {
        auto rit = right_const_eqs->find({rcol->binding.table_index.index, rcol->binding.column_index.index});
        if (rit != right_const_eqs->end() && rit->second &&
            rit->second->return_type == con->return_type &&
            rit->second->Text() == con->Text()) {
            return nullptr;
        }
    }
    auto derived = fn->CloneHeader();
    auto rref = std::make_unique<BoundColumnRefExpression>(
        rcol->binding, rcol->table_name, rcol->column_name, rcol->return_type);
    if (left_on_lhs) {
        derived->children.push_back(std::move(typed_con));
        derived->children.push_back(std::move(rref));
    } else {
        derived->children.push_back(std::move(rref));
        derived->children.push_back(std::move(typed_con));
    }
    return derived;
}

std::unique_ptr<LogicalOperator> PushJoinConditionFilters(FilterPushdown& rewriter,
                                                          std::unique_ptr<LogicalOperator> join_plan) {
    if (!join_plan ||
        (join_plan->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
         join_plan->type != LogicalOperatorType::LOGICAL_DEPENDENT_JOIN &&
         join_plan->type != LogicalOperatorType::LOGICAL_DELIM_JOIN)) {
        return join_plan;
    }

    auto* join = static_cast<LogicalComparisonJoin*>(join_plan.get());
    SplitConjunctionList(join->conditions);

    std::set<size_t> left_tables;
    std::set<size_t> right_tables;
    CollectOutputTables(join->children[0].get(), left_tables);
    CollectOutputTables(join->children[1].get(), right_tables);

    std::vector<std::unique_ptr<Expression>> keep_conditions;
    std::vector<std::unique_ptr<Expression>> left_filters;
    std::vector<std::unique_ptr<Expression>> right_filters;

    auto push_policy = GetJoinConditionPushPolicy(*join_plan);
    auto* comparison_join = static_cast<LogicalComparisonJoin*>(join_plan.get());
    const bool route_non_left_to_right =
        push_policy.push_right &&
        (comparison_join->join_type == JOIN_SEMI || comparison_join->join_type == JOIN_ANTI);
    SplitFiltersByChildTables(join->conditions, left_tables, right_tables, route_non_left_to_right,
                              keep_conditions, left_filters, right_filters);

    if (push_policy.push_left && !left_filters.empty()) {
        join->children[0] = rewriter.Optimize(MakeFilterNode(std::move(join->children[0]), std::move(left_filters)));
    } else {
        for (auto& expression : left_filters) {
            keep_conditions.push_back(std::move(expression));
        }
    }

    if ((comparison_join->join_type == JOIN_INNER ||
         comparison_join->join_type == JOIN_LEFT ||
         comparison_join->join_type == JOIN_SEMI ||
         comparison_join->join_type == JOIN_ANTI) &&
        join->children.size() == 2 && join->children[0] && join->children[1]) {
        std::map<std::pair<size_t, size_t>, const BoundConstantExpression*> left_const_eqs;
        CollectKnownOutputConstants(join->children[0].get(), left_const_eqs);
        if (!left_const_eqs.empty()) {
            std::map<std::pair<size_t, size_t>, const BoundConstantExpression*> right_const_eqs;
            CollectKnownOutputConstants(join->children[1].get(), right_const_eqs);
            for (const auto& cond : keep_conditions) {
                if (!cond || cond->type != ExpressionType::BOUND_FUNCTION) continue;
                const auto* fn = static_cast<const BoundFunctionExpression*>(cond.get());
                if (auto derived = TryDeriveRightFilterFromLeftConstant(
                        fn, left_const_eqs, right_tables, &right_const_eqs)) {
                    right_filters.push_back(std::move(derived));
                }
            }
        }
    }

    if (push_policy.push_right && !right_filters.empty()) {
        join->children[1] = rewriter.Optimize(MakeFilterNode(std::move(join->children[1]), std::move(right_filters)));
    } else {
        for (auto& expression : right_filters) {
            keep_conditions.push_back(std::move(expression));
        }
    }

    join->conditions = std::move(keep_conditions);
    if (push_policy.convert_empty_inner_join && join->conditions.empty()) {
        return MakeCrossProductNode(std::move(join->children[0]), std::move(join->children[1]));
    }
    return join_plan;
}

} // namespace

OptimizerPass FilterPushdown::Pass() const {
    return OptimizerPass::FILTER_PUSHDOWN;
}

void FilterPushdown::SplitConjunctions(std::vector<std::unique_ptr<Expression>>& expressions) {
    SplitConjunctionList(expressions);
}

void FilterPushdown::CheckMarkToSemi(LogicalOperator* plan, std::set<size_t> table_bindings) {
    DisableMarkJoinConversionForConsumedMarkers(plan, std::move(table_bindings));
}

std::unique_ptr<LogicalOperator> FilterPushdown::PushIntoCrossProduct(std::unique_ptr<LogicalOperator> filter_plan) {
    auto* filter = static_cast<LogicalFilter*>(filter_plan.get());
    SplitConjunctions(filter->expressions);

    auto cross_product = std::move(filter_plan->children[0]);
    auto* cross = static_cast<LogicalCrossProduct*>(cross_product.get());

    std::set<size_t> left_tables;
    std::set<size_t> right_tables;
    CollectOutputTables(cross->children[0].get(), left_tables);
    CollectOutputTables(cross->children[1].get(), right_tables);

    std::vector<std::unique_ptr<Expression>> keep_filters;
    std::vector<std::unique_ptr<Expression>> left_filters;
    std::vector<std::unique_ptr<Expression>> right_filters;
    SplitFiltersByChildTables(filter->expressions, left_tables, right_tables, false,
                              keep_filters, left_filters, right_filters);

    if (!left_filters.empty()) {
        cross->children[0] = Rewrite(MakeFilterNode(std::move(cross->children[0]), std::move(left_filters)));
    }
    if (!right_filters.empty()) {
        cross->children[1] = Rewrite(MakeFilterNode(std::move(cross->children[1]), std::move(right_filters)));
    }

    if (!keep_filters.empty() && cross->children.size() == 2 && cross->children[0] && cross->children[1]) {
        std::map<std::pair<size_t, size_t>, const BoundConstantExpression*> left_const_eqs;
        std::map<std::pair<size_t, size_t>, const BoundConstantExpression*> right_const_eqs;
        CollectKnownOutputConstants(cross->children[0].get(), left_const_eqs);
        CollectKnownOutputConstants(cross->children[1].get(), right_const_eqs);

        std::vector<std::unique_ptr<Expression>> derived_right_filters;
        std::vector<std::unique_ptr<Expression>> derived_left_filters;
        for (const auto& cond : keep_filters) {
            if (!cond || cond->type != ExpressionType::BOUND_FUNCTION) continue;
            const auto* fn = static_cast<const BoundFunctionExpression*>(cond.get());
            if (!left_const_eqs.empty()) {
                if (auto derived = TryDeriveRightFilterFromLeftConstant(
                        fn, left_const_eqs, right_tables, &right_const_eqs)) {
                    derived_right_filters.push_back(std::move(derived));
                }
            }
            if (!right_const_eqs.empty()) {
                if (auto derived = TryDeriveRightFilterFromLeftConstant(
                        fn, right_const_eqs, left_tables, &left_const_eqs)) {
                    derived_left_filters.push_back(std::move(derived));
                }
            }
        }
        if (!derived_left_filters.empty()) {
            cross->children[0] = Rewrite(MakeFilterNode(std::move(cross->children[0]), std::move(derived_left_filters)));
        }
        if (!derived_right_filters.empty()) {
            cross->children[1] = Rewrite(MakeFilterNode(std::move(cross->children[1]), std::move(derived_right_filters)));
        }
    }

    if (cross->children.size() == 2 && cross->children[0] && cross->children[1] &&
        (SubtreeIsStaticallyEmpty(cross->children[0].get()) ||
         SubtreeIsStaticallyEmpty(cross->children[1].get()))) {
        ForceSubtreeScansEmpty(cross->children[0].get());
        ForceSubtreeScansEmpty(cross->children[1].get());
        cross_product->estimated_cardinality = 0;
    }

    if (keep_filters.empty()) {
        cross_product->estimated_cardinality =
            cross_product->children[0]->estimated_cardinality * cross_product->children[1]->estimated_cardinality;
        return cross_product;
    }
    return MakeFilterNode(std::move(cross_product), std::move(keep_filters));
}

std::unique_ptr<LogicalOperator> FilterPushdown::PushIntoProjection(std::unique_ptr<LogicalOperator> filter_plan) {
    auto* filter = static_cast<LogicalFilter*>(filter_plan.get());
    SplitConjunctions(filter->expressions);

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
            auto rewritten = CloneExpressionWithExpressionReplacements(expression.get(), replacements);
            if (!IsExpressionStaticallyTrue(rewritten.get())) {
                push_filters.push_back(std::move(rewritten));
            }
        } else {
            keep_filters.push_back(std::move(expression));
        }
    }

    if (!push_filters.empty()) {
        projection->children[0] = Rewrite(MakeFilterNode(std::move(projection->children[0]), std::move(push_filters)));
        projection_plan->estimated_cardinality = projection->children[0]->estimated_cardinality;
    }

    if (keep_filters.empty()) {
        return projection_plan;
    }
    return MakeFilterNode(std::move(projection_plan), std::move(keep_filters));
}

std::unique_ptr<LogicalOperator> FilterPushdown::PushIntoAggregate(std::unique_ptr<LogicalOperator> filter_plan) {
    auto* filter = static_cast<LogicalFilter*>(filter_plan.get());
    SplitConjunctions(filter->expressions);

    auto aggregate_plan = std::move(filter_plan->children[0]);
    auto* aggregate = static_cast<LogicalAggregate*>(aggregate_plan.get());
    if (aggregate->children.size() != 1 || !aggregate->children[0] || aggregate->groups.empty()) {
        return MakeFilterNode(std::move(aggregate_plan), std::move(filter->expressions));
    }

    std::map<std::pair<size_t, size_t>, Expression*> replacements;
    for (size_t i = 0; i < aggregate->groups.size(); ++i) {
        replacements.emplace(std::make_pair(aggregate->group_index.index, i), aggregate->groups[i].get());
    }

    std::vector<std::unique_ptr<Expression>> keep_filters;
    std::vector<std::unique_ptr<Expression>> push_filters;
    for (auto& expression : filter->expressions) {
        std::set<size_t> referenced_tables;
        CollectReferencedTables(expression.get(), referenced_tables);
        if (referenced_tables.empty() ||
            referenced_tables.find(aggregate->aggregate_index.index) != referenced_tables.end() ||
            !IsSubset(referenced_tables, std::set<size_t>{aggregate->group_index.index})) {
            keep_filters.push_back(std::move(expression));
            continue;
        }
        push_filters.push_back(CloneExpressionWithExpressionReplacements(expression.get(), replacements));
    }

    if (!push_filters.empty()) {
        aggregate->children[0] = Rewrite(MakeFilterNode(std::move(aggregate->children[0]), std::move(push_filters)));
    }

    if (keep_filters.empty()) {
        return aggregate_plan;
    }
    return MakeFilterNode(std::move(aggregate_plan), std::move(keep_filters));
}

std::unique_ptr<LogicalOperator> FilterPushdown::PushIntoSetOperation(std::unique_ptr<LogicalOperator> filter_plan) {
    auto* filter = static_cast<LogicalFilter*>(filter_plan.get());
    SplitConjunctions(filter->expressions);

    auto setop_plan = std::move(filter_plan->children[0]);
    auto* setop = static_cast<LogicalSetOperation*>(setop_plan.get());
    if (setop->setop_type != SetOperationType::UNION || !setop->all ||
        setop->children.size() != 2 || !setop->children[0] || !setop->children[1] ||
        setop->output_names.empty()) {
        return MakeFilterNode(std::move(setop_plan), std::move(filter->expressions));
    }

    const size_t ncols = setop->output_names.size();
    std::vector<ColumnBinding> branch_bindings[2];
    std::vector<std::string> branch_names[2];
    std::vector<core::LogicalType> branch_types[2];
    for (size_t b = 0; b < 2; ++b) {
        if (!TryExtractBranchOutputs(
                setop->children[b].get(), ncols, branch_bindings[b], branch_names[b], &branch_types[b])) {
            return MakeFilterNode(std::move(setop_plan), std::move(filter->expressions));
        }
    }

    std::vector<std::unique_ptr<Expression>> keep_filters;
    std::vector<std::unique_ptr<Expression>> push_filters;
    const std::set<size_t> setop_table{setop->table_index.index};
    for (auto& expression : filter->expressions) {
        std::set<size_t> referenced_tables;
        CollectReferencedTables(expression.get(), referenced_tables);
        if (!referenced_tables.empty() && IsSubset(referenced_tables, setop_table)) {
            push_filters.push_back(std::move(expression));
        } else {
            keep_filters.push_back(std::move(expression));
        }
    }

    if (push_filters.empty()) {
        return MakeFilterNode(std::move(setop_plan), std::move(keep_filters));
    }

    std::vector<std::unique_ptr<Expression>> branch_filters[2];
    bool branch_false[2] = {false, false};
    for (size_t b = 0; b < 2; ++b) {
        std::vector<std::unique_ptr<BoundColumnRefExpression>> refs;
        std::map<std::pair<size_t, size_t>, Expression*> replacements;
        refs.reserve(ncols);
        for (size_t i = 0; i < ncols; ++i) {
            refs.push_back(std::make_unique<BoundColumnRefExpression>(
                branch_bindings[b][i],
                "setop_branch",
                branch_names[b][i],
                i < branch_types[b].size() ? branch_types[b][i] : core::LogicalType::Invalid()));
            replacements.emplace(std::make_pair(setop->table_index.index, i), refs.back().get());
        }
        branch_filters[b].reserve(push_filters.size());
        for (const auto& expression : push_filters) {
            branch_filters[b].push_back(
                CloneExpressionWithExpressionReplacements(expression.get(), replacements));
        }
        branch_false[b] = IsBranchStaticallyFalse(setop->children[b].get(), branch_filters[b]);
    }

    if (branch_false[0] != branch_false[1]) {
        const size_t survivor = branch_false[0] ? 1 : 0;
        auto survivor_child = std::move(setop->children[survivor]);
        if (!branch_filters[survivor].empty()) {
            survivor_child = Rewrite(MakeFilterNode(
                std::move(survivor_child), std::move(branch_filters[survivor])));
        }
        auto proj = std::make_unique<LogicalProjection>(setop->table_index);
        proj->output_names = setop->output_names;
        proj->output_semantic_keys = setop->output_semantic_keys;
        proj->expressions.reserve(ncols);
        for (size_t i = 0; i < ncols; ++i) {
            std::string col_name = i < setop->output_names.size()
                                       ? setop->output_names[i]
                                       : "col" + std::to_string(i + 1);
            proj->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
                branch_bindings[survivor][i],
                "setop",
                std::move(col_name),
                i < branch_types[survivor].size() ? branch_types[survivor][i] : core::LogicalType::Invalid()));
        }
        proj->estimated_cardinality = survivor_child ? survivor_child->estimated_cardinality : 0;
        proj->children.push_back(std::move(survivor_child));
        if (keep_filters.empty()) {
            return proj;
        }
        return MakeFilterNode(std::move(proj), std::move(keep_filters));
    }

    for (size_t b = 0; b < 2; ++b) {
        if (!branch_filters[b].empty()) {
            setop->children[b] = Rewrite(MakeFilterNode(
                std::move(setop->children[b]), std::move(branch_filters[b])));
        }
    }
    setop->estimated_cardinality =
        (setop->children[0] ? setop->children[0]->estimated_cardinality : 0) +
        (setop->children[1] ? setop->children[1]->estimated_cardinality : 0);

    if (keep_filters.empty()) {
        return setop_plan;
    }
    return MakeFilterNode(std::move(setop_plan), std::move(keep_filters));
}

std::unique_ptr<LogicalOperator> FilterPushdown::Rewrite(std::unique_ptr<LogicalOperator> plan) {
    for (auto& child : plan->children) {
        child = Rewrite(std::move(child));
    }

    if (plan->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
        plan->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
        plan->type == LogicalOperatorType::LOGICAL_DELIM_JOIN) {
        plan = PushJoinConditionFilters(*this, std::move(plan));
    }

    if (plan->type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT &&
        plan->children.size() == 2 && plan->children[0] && plan->children[1]) {
        if (SubtreeIsStaticallyEmpty(plan->children[0].get()) ||
            SubtreeIsStaticallyEmpty(plan->children[1].get())) {
            ForceSubtreeScansEmpty(plan->children[0].get());
            ForceSubtreeScansEmpty(plan->children[1].get());
            plan->estimated_cardinality = 0;
        }
    } else if ((plan->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
                plan->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
                plan->type == LogicalOperatorType::LOGICAL_DELIM_JOIN) &&
               plan->children.size() == 2 && plan->children[0] && plan->children[1]) {
        auto* j = static_cast<LogicalComparisonJoin*>(plan.get());
        if (j->join_type == JOIN_INNER && SubtreeIsStaticallyEmpty(plan.get())) {
            ForceSubtreeScansEmpty(j->children[0].get());
            ForceSubtreeScansEmpty(j->children[1].get());
            plan->estimated_cardinality = 0;
        } else if (j->join_type == JOIN_SEMI && SubtreeIsStaticallyEmpty(plan.get())) {
            ForceSubtreeScansEmpty(j->children[0].get());
            ForceSubtreeScansEmpty(j->children[1].get());
            plan->estimated_cardinality = 0;
        } else if ((j->join_type == JOIN_LEFT || j->join_type == JOIN_ANTI) &&
                   SubtreeIsStaticallyEmpty(j->children[0].get())) {
            ForceSubtreeScansEmpty(j->children[1].get());
            plan->estimated_cardinality = 0;
        } else if (j->join_type == JOIN_RIGHT &&
                   SubtreeIsStaticallyEmpty(j->children[1].get())) {
            ForceSubtreeScansEmpty(j->children[0].get());
            plan->estimated_cardinality = 0;
        }
    }

    if (plan->type != LogicalOperatorType::LOGICAL_FILTER ||
        plan->children.size() != 1 ||
        !plan->children[0]) {
        return plan;
    }

    auto* filter = static_cast<LogicalFilter*>(plan.get());
    SplitConjunctions(filter->expressions);
    if (HasContradictoryConjuncts(filter->expressions)) {
        ForceSubtreeScansEmpty(plan->children[0].get());
        filter->expressions.clear();
        filter->expressions.push_back(
            std::make_unique<BoundConstantExpression>(core::Value::Boolean(false)));
        plan->estimated_cardinality = 0;
        return plan;
    }

    auto& child = plan->children[0];
    if (child->type == LogicalOperatorType::LOGICAL_FILTER &&
        child->children.size() == 1 &&
        child->children[0]) {
        auto* child_filter = static_cast<LogicalFilter*>(child.get());
        for (auto& expression : filter->expressions) {
            child_filter->expressions.push_back(std::move(expression));
        }
        return Rewrite(std::move(child));
    }
    if (child->type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT) {
        return PushIntoCrossProduct(std::move(plan));
    }

    if (child->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
        child->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
        child->type == LogicalOperatorType::LOGICAL_DELIM_JOIN) {
        auto join_plan = std::move(child);
        auto* join = static_cast<LogicalComparisonJoin*>(join_plan.get());
        auto push_policy = GetJoinConditionPushPolicy(*join_plan);

        std::set<size_t> left_tables;
        std::set<size_t> right_tables;
        CollectOutputTables(join->children[0].get(), left_tables);
        CollectOutputTables(join->children[1].get(), right_tables);

        std::vector<std::unique_ptr<Expression>> keep_filters;
        std::vector<std::unique_ptr<Expression>> left_filters;
        std::vector<std::unique_ptr<Expression>> right_filters;
        const bool route_non_left_to_right =
            push_policy.push_right &&
            (join->join_type == JOIN_SEMI || join->join_type == JOIN_ANTI);
        SplitFiltersByChildTables(filter->expressions, left_tables, right_tables, route_non_left_to_right,
                                  keep_filters, left_filters, right_filters);

        const bool is_setop_join =
            join->null_keys_match &&
            (join->join_type == JOIN_ANTI || join->join_type == JOIN_SEMI);
        auto reject_throwing_setop_filters = [&](std::vector<std::unique_ptr<Expression>>& side_filters) {
            if (!is_setop_join) {
                return;
            }
            std::vector<std::unique_ptr<Expression>> safe;
            safe.reserve(side_filters.size());
            for (auto& expr : side_filters) {
                /* EXCEPT / INTERSECT lower to null-matching ANTI / SEMI joins.
                 * Predicates that can throw (e.g. 1 / x < 0 on -0.0 eliminated by
                 * 0.0) or inspect textual formatting of values treated as equal by
                 * EXCEPT/INTERSECT (e.g. INTERVAL '30 days' vs '1 month') must stay
                 * above the setop join. */
                if (!IsSafeSetopPushFilter(expr.get())) {
                    keep_filters.push_back(std::move(expr));
                } else {
                    safe.push_back(std::move(expr));
                }
            }
            side_filters = std::move(safe);
        };
        reject_throwing_setop_filters(left_filters);
        reject_throwing_setop_filters(right_filters);

        const bool can_push_where_left =
            join->join_type != JOIN_RIGHT && join->join_type != JOIN_FULL;
        const bool can_push_where_right =
            join->join_type == JOIN_INNER ||
            join->join_type == JOIN_RIGHT ||
            join->join_type == JOIN_SEMI ||
            join->join_type == JOIN_ANTI;

        if (!left_filters.empty()) {
            if (can_push_where_left) {
                /* For LEFT JOIN, any equality L.a = const pushed to the left
                 * side implies R.b = const on the right side whenever L.a = R.b
                 * is a top-level ON condition: non-matching right rows can never
                 * match a surviving left row. */
                if (join->join_type == JOIN_LEFT ||
                    join->join_type == JOIN_ANTI ||
                    join->join_type == JOIN_SEMI) {
                    std::map<std::pair<size_t, size_t>, const BoundConstantExpression*> left_const_eqs;
                    for (const auto& lf : left_filters) {
                        if (!lf || lf->type != ExpressionType::BOUND_FUNCTION) continue;
                        const auto* fn = static_cast<const BoundFunctionExpression*>(lf.get());
                        if (fn->function_name != "=" || fn->children.size() != 2) continue;
                        const BoundColumnRefExpression* col = nullptr;
                        const BoundConstantExpression* con = nullptr;
                        if (fn->children[0]->type == ExpressionType::BOUND_COLUMN_REF) {
                            col = static_cast<const BoundColumnRefExpression*>(fn->children[0].get());
                            con = UnwrapConstantExpr(fn->children[1].get());
                        } else if (fn->children[1]->type == ExpressionType::BOUND_COLUMN_REF) {
                            col = static_cast<const BoundColumnRefExpression*>(fn->children[1].get());
                            con = UnwrapConstantExpr(fn->children[0].get());
                        }
                        if (col && con && !con->IsNull() && !IsParamConstant(con)) {
                            left_const_eqs[{col->binding.table_index.index, col->binding.column_index.index}] = con;
                        }
                    }
                    if (!left_const_eqs.empty()) {
                        SplitConjunctions(join->conditions);
                        std::vector<std::unique_ptr<Expression>> derived_right_filters;
                        for (const auto& cond : join->conditions) {
                            if (!cond || cond->type != ExpressionType::BOUND_FUNCTION) continue;
                            const auto* fn = static_cast<const BoundFunctionExpression*>(cond.get());
                            if (auto derived = TryDeriveRightFilterFromLeftConstant(
                                    fn, left_const_eqs, right_tables)) {
                                derived_right_filters.push_back(std::move(derived));
                            }
                        }
                        if (!derived_right_filters.empty()) {
                            join->children[1] = Rewrite(MakeFilterNode(
                                std::move(join->children[1]), std::move(derived_right_filters)));
                        }
                    }
                }
                join->children[0] = Rewrite(MakeFilterNode(std::move(join->children[0]), std::move(left_filters)));
            } else {
                for (auto& expression : left_filters) {
                    keep_filters.push_back(std::move(expression));
                }
            }
        }
        if (!right_filters.empty()) {
            if (can_push_where_right && push_policy.push_right) {
                join->children[1] = Rewrite(MakeFilterNode(std::move(join->children[1]), std::move(right_filters)));
            } else {
                for (auto& expression : right_filters) {
                    keep_filters.push_back(std::move(expression));
                }
            }
        }

		if (keep_filters.empty()) {
			return join_plan;
		}
		SimplifyExistsStyleMarkJoinFilter(join_plan, keep_filters);
		if (keep_filters.empty()) {
			return join_plan;
		}
		if (join->join_type == JOIN_INNER && !join->null_keys_match) {
			for (auto& expression : keep_filters) {
				join->conditions.push_back(std::move(expression));
			}
			return join_plan;
		}
		return MakeFilterNode(std::move(join_plan), std::move(keep_filters));
	}

    if (child->type == LogicalOperatorType::LOGICAL_PROJECTION &&
        child->children.size() == 1 &&
        child->children[0]) {
        return PushIntoProjection(std::move(plan));
    }

    if (child->type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY &&
        child->children.size() == 1 &&
        child->children[0]) {
        return PushIntoAggregate(std::move(plan));
    }

    if (child->type == LogicalOperatorType::LOGICAL_SET_OPERATION &&
        child->children.size() == 2 &&
        child->children[0] &&
        child->children[1]) {
        return PushIntoSetOperation(std::move(plan));
    }

    if ((child->type == LogicalOperatorType::LOGICAL_ORDER ||
         child->type == LogicalOperatorType::LOGICAL_DISTINCT ||
         child->type == LogicalOperatorType::LOGICAL_EXPAND_ROWS) &&
        child->children.size() == 1 &&
        child->children[0]) {
        auto wrapper_plan = std::move(child);
        std::set<size_t> child_tables;
        CollectOutputTables(wrapper_plan->children[0].get(), child_tables);

        std::set<std::pair<size_t, size_t>> distinct_bindings;
        bool check_distinct_keys = false;
        if (wrapper_plan->type == LogicalOperatorType::LOGICAL_DISTINCT) {
            const auto& distinct = static_cast<const LogicalDistinct&>(*wrapper_plan);
            if (!distinct.expressions.empty()) {
                check_distinct_keys = true;
                for (const auto& de : distinct.expressions) {
                    if (de && de->type == ExpressionType::BOUND_COLUMN_REF) {
                        const auto* cr = static_cast<const BoundColumnRefExpression*>(de.get());
                        distinct_bindings.insert({cr->binding.table_index.index, cr->binding.column_index.index});
                    }
                }
            }
        }

        std::function<bool(const Expression*)> cols_in_distinct = [&](const Expression* e) -> bool {
            if (!e) return true;
            switch (e->type) {
                case ExpressionType::BOUND_COLUMN_REF: {
                    const auto* cr = static_cast<const BoundColumnRefExpression*>(e);
                    return distinct_bindings.count({cr->binding.table_index.index, cr->binding.column_index.index}) > 0;
                }
                case ExpressionType::BOUND_FUNCTION: {
                    const auto* fn = static_cast<const BoundFunctionExpression*>(e);
                    for (const auto& ch : fn->children) if (!cols_in_distinct(ch.get())) return false;
                    return cols_in_distinct(fn->filter_expr.get());
                }
                case ExpressionType::BOUND_AGGREGATE: {
                    const auto* agg = static_cast<const BoundAggregateExpression*>(e);
                    for (const auto& ch : agg->children) if (!cols_in_distinct(ch.get())) return false;
                    if (!cols_in_distinct(agg->filter_expr.get())) return false;
                    for (const auto& ok : agg->order_by) if (!cols_in_distinct(ok.expr.get())) return false;
                    for (const auto& da : agg->direct_args) if (!cols_in_distinct(da.get())) return false;
                    return true;
                }
                case ExpressionType::BOUND_CONJUNCTION: {
                    const auto* conj = static_cast<const BoundConjunctionExpression*>(e);
                    for (const auto& ch : conj->children) if (!cols_in_distinct(ch.get())) return false;
                    return true;
                }
                case ExpressionType::BOUND_CASE: {
                    const auto* c = static_cast<const BoundCaseExpression*>(e);
                    for (const auto& chk : c->case_checks) {
                        if (!cols_in_distinct(chk.when_expr.get()) || !cols_in_distinct(chk.then_expr.get())) return false;
                    }
                    return cols_in_distinct(c->else_expr.get());
                }
                case ExpressionType::BOUND_CAST:
                    return cols_in_distinct(static_cast<const BoundCastExpression*>(e)->child.get());
                case ExpressionType::BOUND_SUBQUERY: {
                    const auto* sq = static_cast<const BoundSubqueryExpression*>(e);
                    for (const auto& ch : sq->children) if (!cols_in_distinct(ch.get())) return false;
                    return true;
                }
                default:
                    return true;
            }
        };

        std::vector<std::unique_ptr<Expression>> keep_filters;
        std::vector<std::unique_ptr<Expression>> push_filters;
        for (auto& expression : filter->expressions) {
            std::set<size_t> referenced_tables;
            CollectReferencedTables(expression.get(), referenced_tables);
            const bool distinct_ok = !check_distinct_keys || cols_in_distinct(expression.get());
            if (distinct_ok && !referenced_tables.empty() && IsSubset(referenced_tables, child_tables)) {
                push_filters.push_back(std::move(expression));
            } else {
                keep_filters.push_back(std::move(expression));
            }
        }

        if (!push_filters.empty()) {
            wrapper_plan->children[0] = Rewrite(MakeFilterNode(std::move(wrapper_plan->children[0]), std::move(push_filters)));
            wrapper_plan->estimated_cardinality = wrapper_plan->children[0]->estimated_cardinality;
        }
        if (keep_filters.empty()) {
            return wrapper_plan;
        }
        return MakeFilterNode(std::move(wrapper_plan), std::move(keep_filters));
    }

    if (child->type == LogicalOperatorType::LOGICAL_WINDOW &&
        child->children.size() == 1 &&
        child->children[0]) {
        auto* win = static_cast<LogicalWindow*>(child.get());
        if (win->window_exprs.size() == 1 && !win->orders.empty()) {
            std::string wfn = win->window_exprs[0].function_name;
            std::transform(wfn.begin(), wfn.end(), wfn.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (wfn == "rank" || wfn == "dense_rank" || wfn == "row_number") {
                auto unwrap_cast = [](const Expression* e) -> const Expression* {
                    while (e) {
                        if (e->type == ExpressionType::BOUND_CAST) {
                            const auto* cast = static_cast<const BoundCastExpression*>(e);
                            const auto kid = cast->bound_fn.native_kernel_id;
                            if (kid == yaap::core::NativeKernelId::kCastIntToInt ||
                                kid == yaap::core::NativeKernelId::kCastIntToDec ||
                                kid == yaap::core::NativeKernelId::kCastIntToFloat) {
                                e = cast->child.get();
                                continue;
                            }
                            break;
                        }
                        if (e->type == ExpressionType::BOUND_FUNCTION) {
                            const auto* fn = static_cast<const BoundFunctionExpression*>(e);
                            if (fn->children.size() == 1 && core::IsNumericCoercionCastName(fn->function_name)) {
                                e = fn->children[0].get();
                                continue;
                            }
                        }
                        break;
                    }
                    return e;
                };
                auto parse_pos_int = [](const BoundConstantExpression* c, int64_t& out) -> bool {
                    if (!c || c->IsNull() || IsParamConstant(c)) {
                        return false;
                    }
                    if (c->val.HasInt64()) {
                        out = c->val.GetInt64();
                        return true;
                    }
                    const std::string& txt = c->Text();
                    if (txt.empty()) {
                        return false;
                    }
                    char* end = nullptr;
                    errno = 0;
                    long long val = std::strtoll(txt.c_str(), &end, 10);
                    if (errno != 0 || end == txt.c_str() || *end != '\0') {
                        return false;
                    }
                    out = static_cast<int64_t>(val);
                    return true;
                };
                for (const auto& expr : filter->expressions) {
                    if (!expr || expr->type != ExpressionType::BOUND_FUNCTION) {
                        continue;
                    }
                    const auto* fn = static_cast<const BoundFunctionExpression*>(expr.get());
                    if (fn->children.size() != 2) {
                        continue;
                    }
                    const Expression* lhs = unwrap_cast(fn->children[0].get());
                    const Expression* rhs = unwrap_cast(fn->children[1].get());
                    const BoundColumnRefExpression* col = nullptr;
                    const BoundConstantExpression* con = nullptr;
                    bool col_on_left = true;
                    if (lhs && rhs &&
                        lhs->type == ExpressionType::BOUND_COLUMN_REF &&
                        rhs->type == ExpressionType::BOUND_CONSTANT) {
                        col = static_cast<const BoundColumnRefExpression*>(lhs);
                        con = static_cast<const BoundConstantExpression*>(rhs);
                        col_on_left = true;
                    } else if (lhs && rhs &&
                               rhs->type == ExpressionType::BOUND_COLUMN_REF &&
                               lhs->type == ExpressionType::BOUND_CONSTANT) {
                        col = static_cast<const BoundColumnRefExpression*>(rhs);
                        con = static_cast<const BoundConstantExpression*>(lhs);
                        col_on_left = false;
                    } else {
                        continue;
                    }
                    if (col->binding.table_index.index != win->table_index.index || col->binding.column_index.index != 0) {
                        continue;
                    }
                    int64_t k = 0;
                    if (!parse_pos_int(con, k)) {
                        continue;
                    }
                    int64_t eff_k = 0;
                    const std::string& op = fn->function_name;
                    if ((col_on_left && (op == "<=" || op == "=")) ||
                        (!col_on_left && (op == ">=" || op == "="))) {
                        eff_k = k;
                    } else if ((col_on_left && op == "<") || (!col_on_left && op == ">")) {
                        eff_k = k - 1;
                    } else {
                        continue;
                    }
                    if (eff_k > 0) {
                        const uint64_t lim = static_cast<uint64_t>(eff_k);
                        win->rank_limit = (win->rank_limit == 0) ? lim : std::min(win->rank_limit, lim);
                    }
                }
            }
        }

        if (!win->partitions.empty()) {
            std::vector<std::unique_ptr<Expression>> keep_filters;
            std::vector<std::unique_ptr<Expression>> push_filters;
            for (auto& expression : filter->expressions) {
                if (CanPushFilterThroughWindow(expression.get(), *win)) {
                    push_filters.push_back(std::move(expression));
                } else {
                    keep_filters.push_back(std::move(expression));
                }
            }
            if (!push_filters.empty()) {
                auto window_plan = std::move(child);
                window_plan->children[0] = Rewrite(
                    MakeFilterNode(std::move(window_plan->children[0]), std::move(push_filters)));
                window_plan->estimated_cardinality = window_plan->children[0]->estimated_cardinality;
                if (keep_filters.empty()) {
                    return window_plan;
                }
                return MakeFilterNode(std::move(window_plan), std::move(keep_filters));
            }
            filter->expressions = std::move(keep_filters);
        }
        return plan;
    }

    return plan;
}

uint32_t EstimateConjunctEvalCost(const Expression* expr) {
    if (!expr) {
        return 0;
    }
    switch (expr->type) {
        case ExpressionType::BOUND_CONSTANT:
        case ExpressionType::BOUND_COLUMN_REF:
            return 1;
        case ExpressionType::BOUND_CAST:
            return 2 + EstimateConjunctEvalCost(static_cast<const BoundCastExpression*>(expr)->child.get());
        case ExpressionType::BOUND_CONJUNCTION: {
            const auto* conj = static_cast<const BoundConjunctionExpression*>(expr);
            uint32_t cost = 1;
            for (const auto& ch : conj->children) {
                cost += EstimateConjunctEvalCost(ch.get());
            }
            return cost;
        }
        case ExpressionType::BOUND_CASE: {
            const auto* c = static_cast<const BoundCaseExpression*>(expr);
            uint32_t cost = 2 + EstimateConjunctEvalCost(c->else_expr.get());
            for (const auto& chk : c->case_checks) {
                cost += EstimateConjunctEvalCost(chk.when_expr.get()) +
                        EstimateConjunctEvalCost(chk.then_expr.get());
            }
            return cost;
        }
        case ExpressionType::BOUND_FUNCTION: {
            const auto* fn = static_cast<const BoundFunctionExpression*>(expr);
            const std::string& n = fn->function_name;
            const bool heavy_arith = (n == "*" || n == "/" || n == "%" || n == "+" || n == "-");
            uint32_t cost = heavy_arith ? 3 : 2;
            for (const auto& ch : fn->children) {
                cost += EstimateConjunctEvalCost(ch.get());
            }
            return cost;
        }
        default:
            return 4;
    }
}

void OrderFilterConjunctsInPlan(LogicalOperator* op) {
    if (!op) {
        return;
    }
    auto sort_vec = [](std::vector<std::unique_ptr<Expression>>& exprs) {
        if (exprs.size() <= 1) {
            return;
        }
        std::stable_sort(exprs.begin(), exprs.end(),
                         [](const std::unique_ptr<Expression>& a, const std::unique_ptr<Expression>& b) {
                             return EstimateConjunctEvalCost(a.get()) < EstimateConjunctEvalCost(b.get());
                         });
    };
    if (op->type == LogicalOperatorType::LOGICAL_FILTER) {
        sort_vec(static_cast<LogicalFilter*>(op)->expressions);
    } else if (op->type == LogicalOperatorType::LOGICAL_GET) {
        sort_vec(static_cast<LogicalGet*>(op)->filters);
    }
    for (auto& ch : op->children) {
        OrderFilterConjunctsInPlan(ch.get());
    }
}

std::unique_ptr<LogicalOperator> FilterPushdown::Optimize(std::unique_ptr<LogicalOperator> plan) {
    if (!plan) {
        return nullptr;
    }
    FoldConstantNullExpressionsInPlan(plan.get());
    CheckMarkToSemi(plan.get(), {});
    plan = Rewrite(std::move(plan));
    OrderFilterConjunctsInPlan(plan.get());
    return plan;
}

} // namespace yaap
