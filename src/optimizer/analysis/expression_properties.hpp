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
bool IsPlanTimeConstFalseOrNullFilterExpr(const Expression *expr) noexcept;
bool IsRestrictionAlwaysFalseFilterExpr(const Expression *expr) noexcept;

bool ExprListHasConstFalseOrNull(const std::vector<std::unique_ptr<Expression>> &exprs) noexcept;
bool ExprListHasPlanTimeConstFalseOrNull(
	const std::vector<std::unique_ptr<Expression>> &exprs) noexcept;

const BoundConstantExpression *UnwrapConstantExpr(const Expression *expr) noexcept;

bool IsExpressionStaticallyTrue(const Expression *expr);
bool IsExpressionStaticallyFalse(const Expression *expr);
bool HasContradictoryConjuncts(const std::vector<std::unique_ptr<Expression>> &exprs);

bool ExprMayThrow(const Expression *expr) noexcept;
bool IsGuaranteedNonThrowingOptimizerExpr(const Expression *expr) noexcept;

bool ExprContainsNoExecAcl(const Expression *expr) noexcept;
bool ExprListHasNoExecAcl(const std::vector<std::unique_ptr<Expression>> &exprs) noexcept;
bool ExprUsesHostAdapterFunction(const Expression *expr) noexcept;
enum ConstProvenanceFlags : uint8_t {
	kConstProvNone                  = 0,
	kConstProvRuntimeDerived        = 1u << 0,
	kConstProvNonNotNullRuntime     = 1u << 1,
};

uint8_t GetExprConstProvenance(const Expression *expr) noexcept;

inline bool
ExprHasRuntimeDerivedConst(const Expression *expr) noexcept
{
	return (GetExprConstProvenance(expr) & kConstProvRuntimeDerived) != 0;
}

inline bool
ExprHasNonNotNullRuntimeDerivedConst(const Expression *expr) noexcept
{
	return (GetExprConstProvenance(expr) & kConstProvNonNotNullRuntime) != 0;
}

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

}  // namespace yaap
