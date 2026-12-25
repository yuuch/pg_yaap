#include "optimizer/rules/join/mark_join_simplification.hpp"

#include "optimizer/logical_operator.hpp"
#include "optimizer/rewrite/mark_join_normalization.hpp"

#include <utility>

namespace yaap {

OptimizerPass
MarkJoinSimplification::Pass() const
{
	return OptimizerPass::MARK_JOIN_SIMPLIFICATION;
}

std::unique_ptr<LogicalOperator>
MarkJoinSimplification::Optimize(std::unique_ptr<LogicalOperator> plan)
{
	if (!plan)
		return nullptr;
	return NormalizeExistsStyleMarkJoins(std::move(plan));
}

}  // namespace yaap
