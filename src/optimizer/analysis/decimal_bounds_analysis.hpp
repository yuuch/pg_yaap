#pragma once

#include "expression/expression.hpp"
#include "types/logical_type.hpp"

#include <vector>

namespace yaap {

/*
 * Authoritative shared DECIMAL integer-digit and scale bound analyzer for
 * untyped CASE/COALESCE/UNION DECIMAL branch reconciliation and strict-mode
 * 128-bit 38-digit overflow admission.
 */
bool InferTightDecimalBounds(
	const Expression *expr,
	int &out_int_digits,
	int &out_scale,
	int depth = 0) noexcept;

int InferTightBranchDecimalIntDigits(const Expression *branch) noexcept;

core::LogicalType ReconcileUntypedDecimalBranches(
	const core::LogicalType &base_ret,
	const std::vector<const Expression *> &branches);

}  // namespace yaap
