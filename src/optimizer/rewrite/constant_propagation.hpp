#pragma once

#include "optimizer/analysis/binding_analysis.hpp"
#include "optimizer/logical_operator.hpp"

#include <map>

namespace yaap {

struct PropagatedConstant {
	const BoundConstantExpression *expr = nullptr;
};

using ProjectionConstantMap = std::map<BindingKey, PropagatedConstant>;

/*
 * Bottom-up non-nullable constant propagation across projections, filters,
 * joins, window specs, sort keys (preserving one column ref under LIMIT WITH TIES),
 * and limit bounds.
 */
ProjectionConstantMap PropagateNonNullableProjectionConstants(
	LogicalOperator *op,
	bool &changed,
	bool under_limit_with_ties = false);

}  // namespace yaap
