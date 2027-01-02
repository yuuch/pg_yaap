#pragma once

#include "expression/expression.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace yaap {

/*
 * Shared constant, truth-value, table-scope, contradiction, three-valued null
 * rejection, and exception property analyzers over Expression ASTs.
 */

bool IsNullConstantExpr(const Expression *expr) noexcept;
bool IsNanConstant(const BoundConstantExpression *c) noexcept;

bool TryGetBoolConstantValue(const Expression *expr, bool &out) noexcept;
bool TryParseStrictInt64(const std::string &s, int64_t &out) noexcept;
bool TryExtractConstNonNegInt64(const Expression *expr, int64_t &out) noexcept;
bool IsZeroOrNullOffsetExpr(const Expression *expr) noexcept;
bool IsConstFalseOrNullFilterExpr(const Expression *expr) noexcept;

bool ExprListHasConstFalseOrNull(const std::vector<std::unique_ptr<Expression>> &exprs) noexcept;

const BoundConstantExpression *UnwrapConstantExpr(const Expression *expr) noexcept;

bool IsExpressionStaticallyTrue(const Expression *expr);
bool IsExpressionStaticallyFalse(const Expression *expr);
bool HasContradictoryConjuncts(const std::vector<std::unique_ptr<Expression>> &exprs);

bool ExprMayThrow(const Expression *expr) noexcept;
bool IsGuaranteedNonThrowingOptimizerExpr(const Expression *expr) noexcept;

bool CanPropagateNativeEquality(const BoundFunctionExpression *fn) noexcept;

bool IsBoolNotFunctionExpr(const BoundFunctionExpression *fn) noexcept;
bool IsFunctionNonStrict(const BoundFunctionExpression *fn) noexcept;

bool TryEvalStaticBool3Val(const Expression *cond, bool &out_is_null, bool &out_val) noexcept;
bool TryEvalStaticBoolWhen(const Expression *cond, bool &out_truth) noexcept;

enum class NullEvalState : uint8_t {
	ALWAYS_NULL = 0,
	ALWAYS_FALSE,
	NEVER_TRUE,
	ALWAYS_TRUE,
	ALWAYS_NON_NULL,
	UNKNOWN,
};

NullEvalState EvaluateExprUnderNullTables(const Expression *expr,
										  const std::set<size_t> &null_tables);
bool FiltersRejectNullTables(const std::vector<std::unique_ptr<Expression>> &filters,
							 const std::set<size_t> &null_tables);

bool ExpressionReferencesOnlyAllowedTables(const Expression *expression,
										   const std::set<size_t> &allowed_tables);
bool ExpressionReferencesAnyAllowedTable(const Expression *expression,
										 const std::set<size_t> &allowed_tables);
bool ExpressionsReferenceOnlyAllowedTables(
	const std::vector<std::unique_ptr<Expression>> &expressions,
	const std::set<size_t> &allowed_tables);

/*
 * Host-neutral constant expression evaluation via YAAP's ExprCompiler +
 * ExprExecutor (using the registered HostRuntimeBridge for HOST_ADAPTER nodes).
 * Returns false on compilation/runtime evaluation failure without throwing
 * (except std::bad_alloc), optionally flagging NUMERIC_OUT_OF_RANGE.
 */
bool TryEvaluateConstantExpr(const Expression *expr,
							 core::Value &out_val,
							 bool *out_numeric_overflow = nullptr);

/*
 * Return true if `expr` is a deterministic constant DECIMAL expression or
 * unconstrained DECIMAL cast whose exact evaluation overflows YAAP's 128-bit
 * fixed-point range (NUMERIC_OUT_OF_RANGE).
 */
bool ConstantDecimalExprOverflows128Bit(const Expression &expr);

/*
 * Return true when evaluating `expr` multiple times within a single query
 * execution produces the exact same value per row without volatile side
 * effects (safe for multi-reference BoundLetExpression macro inlining).
 */
bool IsSingleEvalSafeForDuplicateInlining(const Expression *expr, int depth = 0) noexcept;

/*
 * Return true when `expr` is a pure scalar expression tree whose referenced
 * columns all have representation-injective SQL equality (a = b under IS NOT
 * DISTINCT FROM implies identical underlying value bytes, ruling out floating
 * point -0.0/+0.0, trailing-space-trimmed BPCHAR, variable-scale VARNUMERIC,
 * multi-field INTERVAL, non-binary collations, and opaque external/nested
 * types). Any deterministic predicate over such columns is well-defined on
 * set-operation (INTERSECT / EXCEPT) equivalence classes.
 */
bool ExpressionUsesOnlyInjectiveEqualityColumns(const Expression *expr) noexcept;

/*
 * Return true when `expr` is deterministic, guaranteed non-throwing, and
 * congruence-invariant across SQL set-operation equivalence classes (either
 * referencing only representation-injective equality columns or applying
 * native leaf comparisons / IS [NOT] NULL over hash/order-compatible columns).
 */
bool IsSafeSetopPushFilter(const Expression *expr);

}  // namespace yaap
