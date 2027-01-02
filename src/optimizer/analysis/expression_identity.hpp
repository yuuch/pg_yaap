#pragma once

#include "expression/expression.hpp"
#include "optimizer/logical_operator.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace yaap {

/*
 * Three-tier expression identity infrastructure for the optimizer:
 *
 *  1. Semantic / Structural Identity (ExprPtrHash + ExprPtrEqual):
 *     O(1) hash lookup backed by exact Expression::Equals() verification
 *     (including LogicalType::ExactEquals, BoundFunction kernel/collation/payload,
 *     and BoundAggregate properties). Eliminates theoretical hash-collision
 *     miscompilations in rewrite passes.
 *
 *  2. Canonical Identity (CanonicalizeExpr / CanonicalSingleGetFilterKey):
 *     Deterministic structural serialization modulo a local TableIndex ->
 *     canonical index mapping, used by Common Subplan Elimination and single-table
 *     filter equivalence checks across distinct scan instances.
 *
 *  3. Diagnostic Serialization (SerializeExpression):
 *     Human-readable structural formatting for trace logging and debugging.
 */

inline bool
ExpressionsSemanticallyEqual(const Expression *lhs, const Expression *rhs)
{
	if (lhs == rhs)
		return true;
	if (lhs == nullptr || rhs == nullptr)
		return false;
	return lhs->Equals(*rhs);
}

struct ExprPtrHash {
	size_t operator()(const Expression *expr) const noexcept
	{
		return expr != nullptr ? static_cast<size_t>(expr->Hash()) : 0u;
	}
};

struct ExprPtrEqual {
	bool operator()(const Expression *lhs, const Expression *rhs) const
	{
		return ExpressionsSemanticallyEqual(lhs, rhs);
	}
};

using ExprIdentitySet = std::unordered_set<const Expression *, ExprPtrHash, ExprPtrEqual>;

template <typename ValueT>
using ExprIdentityMap = std::unordered_map<const Expression *, ValueT, ExprPtrHash, ExprPtrEqual>;

std::string SerializeExpression(const Expression *expression);

std::string CanonicalizeExpr(const Expression *expr,
							 const std::map<size_t, size_t> &table_to_canon,
							 bool &ok);

std::string CanonicalSingleGetFilterKey(const Expression *expr,
										size_t get_table_index,
										bool &ok);

bool SameLogicalGetFilters(const LogicalGet &a, const LogicalGet &b);

/* Clone an expression tree while preserving BoundSubqueryExpression semantic
 * metadata (subplan_semantic_key, inner_output_bindings, empty_array_const,
 * children) without cloning any attached subquery_plan operator subtree. */
std::unique_ptr<Expression> CloneSemanticKeyExpression(const Expression *expr);

}  // namespace yaap
