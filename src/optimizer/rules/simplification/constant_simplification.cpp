#include "optimizer/rules/simplification/constant_simplification.hpp"

#include "optimizer/logical_operator.hpp"
#include "optimizer/rewrite/constant_null_folding.hpp"
#include "optimizer/rewrite/constant_propagation.hpp"

#include <utility>

namespace yaap {

OptimizerPass
ConstantSimplification::Pass() const
{
	return OptimizerPass::CONSTANT_SIMPLIFICATION;
}

std::unique_ptr<LogicalOperator>
ConstantSimplification::Optimize(std::unique_ptr<LogicalOperator> plan)
{
	if (!plan)
		return nullptr;
	bool changed = false;
	PropagateNonNullableProjectionConstants(plan.get(), changed);
	FoldConstantNullExpressionsInPlan(plan.get());
	PruneConstantOrderKeysInPlan(plan);
	return plan;
}

}  // namespace yaap
