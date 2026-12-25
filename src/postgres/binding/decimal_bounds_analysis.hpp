#pragma once

#include "expression/expression.hpp"
#include "types/logical_type.hpp"

#include <vector>

namespace yaap::postgres {

/*
 * Authoritative shared DECIMAL integer-digit and scale bound analyzer for both
 * QueryBinder (untyped CASE/COALESCE/UNION DECIMAL branch reconciliation) and
 * PlanCapabilityValidator (strict-mode 128-bit 38-digit overflow admission).
 */
bool InferTightDecimalBounds(
	const yaap::Expression *expr,
	int &out_int_digits,
	int &out_scale,
	int depth = 0) noexcept;

int InferTightBranchDecimalIntDigits(const yaap::Expression *branch) noexcept;

yaap::core::LogicalType ReconcileUntypedDecimalBranches(
	const yaap::core::LogicalType &base_ret,
	const std::vector<const yaap::Expression *> &branches);

}  // namespace yaap::postgres
