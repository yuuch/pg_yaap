#include "logical_planner.hpp"

#include "optimizer/logical_operator.hpp"
#include "planner_normalizer.hpp"

namespace yaap {

std::unique_ptr<LogicalOperator>
LogicalPlanner::Normalize(std::unique_ptr<LogicalOperator> plan)
{
	if (!plan)
		return nullptr;
	PlannerNormalizer normalizer;
	return normalizer.Normalize(std::move(plan));
}

}  // namespace yaap
