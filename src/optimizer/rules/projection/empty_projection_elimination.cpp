#include "optimizer/rules/projection/empty_projection_elimination.hpp"

#include "optimizer/logical_operator.hpp"
#include "optimizer/rewrite/projection_inlining.hpp"

#include <utility>

namespace yaap {

OptimizerPass
EmptyProjectionElimination::Pass() const
{
	return OptimizerPass::EMPTY_PROJECTION_ELIMINATION;
}

std::unique_ptr<LogicalOperator>
EmptyProjectionElimination::Optimize(std::unique_ptr<LogicalOperator> plan)
{
	if (!plan)
		return nullptr;
	InlinePassThroughProjectionsInPlan(plan);
	return plan;
}

}  // namespace yaap
