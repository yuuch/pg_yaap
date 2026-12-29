#include "optimizer/rules/join/residual_join_filter_folding.hpp"

#include "optimizer/logical_operator.hpp"

#include <utility>

namespace yaap {

namespace {

void
FoldResidualInnerJoinFilters(std::unique_ptr<LogicalOperator> &plan)
{
	if (!plan)
		return;
	for (auto &child : plan->children)
		FoldResidualInnerJoinFilters(child);

	if (plan->type != LogicalOperatorType::LOGICAL_FILTER ||
		plan->children.size() != 1 ||
		!plan->children[0])
	{
		return;
	}

	auto *filter = static_cast<LogicalFilter *>(plan.get());
	LogicalOperator *child = plan->children[0].get();
	if (child->type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT &&
		child->children.size() == 2 &&
		child->children[0] &&
		child->children[1])
	{
		auto join = std::make_unique<LogicalComparisonJoin>(JOIN_INNER);
		join->estimated_cardinality = filter->estimated_cardinality;
		join->conditions = std::move(filter->expressions);
		join->children.push_back(std::move(child->children[0]));
		join->children.push_back(std::move(child->children[1]));
		plan = std::move(join);
		return;
	}

	if (child->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN)
	{
		auto *join = static_cast<LogicalComparisonJoin *>(child);
		if (join->join_type == JOIN_INNER && !join->IsCorrelated() && !join->null_keys_match)
		{
			for (auto &expr : filter->expressions)
			{
				if (expr)
					join->conditions.push_back(std::move(expr));
			}
			join->estimated_cardinality = filter->estimated_cardinality;
			plan = std::move(plan->children[0]);
		}
	}
}

}  // namespace

OptimizerPass
ResidualJoinFilterFolding::Pass() const
{
	return OptimizerPass::RESIDUAL_JOIN_FILTER_FOLDING;
}

std::unique_ptr<LogicalOperator>
ResidualJoinFilterFolding::Optimize(std::unique_ptr<LogicalOperator> plan)
{
	if (!plan)
		return nullptr;
	FoldResidualInnerJoinFilters(plan);
	return plan;
}

}  // namespace yaap
