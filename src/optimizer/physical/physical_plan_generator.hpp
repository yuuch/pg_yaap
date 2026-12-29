#pragma once

#include "optimizer/physical/physical_plan.hpp"

#include <cstddef>
#include <map>
#include <memory>
#include <vector>

namespace yaap {

class PhysicalPlanGenerator {
public:
	std::unique_ptr<PhysicalOperator> PlanRaw(std::unique_ptr<LogicalOperator> op);
	std::unique_ptr<PhysicalOperator> Plan(std::unique_ptr<LogicalOperator> op);

private:
	std::unique_ptr<PhysicalOperator> CreatePlan(LogicalOperator &op);
	std::unique_ptr<PhysicalOperator> CreatePlan(LogicalGet &op);
	std::unique_ptr<PhysicalOperator> CreatePlan(LogicalDummyScan &op);
	std::unique_ptr<PhysicalOperator> CreatePlan(LogicalValues &op);
	std::unique_ptr<PhysicalOperator> CreatePlan(LogicalProjection &op);
	std::unique_ptr<PhysicalOperator> CreatePlan(LogicalFilter &op);
	std::unique_ptr<PhysicalOperator> CreatePlan(LogicalDistinct &op);
	std::unique_ptr<PhysicalOperator> CreatePlan(LogicalSetOperation &op);
	std::unique_ptr<PhysicalOperator> CreatePlan(LogicalLimit &op);
	std::unique_ptr<PhysicalOperator> CreatePlan(LogicalExpandRows &op);
	std::unique_ptr<PhysicalOperator> CreatePlan(LogicalWindow &op);
	std::unique_ptr<PhysicalOperator> CreatePlan(LogicalComparisonJoin &op);
	std::unique_ptr<PhysicalOperator> CreatePlan(LogicalDelimGet &op);
	std::unique_ptr<PhysicalOperator> CreatePlan(LogicalMaterializedCTE &op);
	std::unique_ptr<PhysicalOperator> CreatePlan(LogicalRecursiveCTE &op);
	std::unique_ptr<PhysicalOperator> CreatePlan(LogicalCTERef &op);
	std::unique_ptr<PhysicalOperator> CreatePlan(LogicalCrossProduct &op);
	std::unique_ptr<PhysicalOperator> CreatePlan(LogicalAggregate &op);
	std::unique_ptr<PhysicalOperator> CreatePlan(LogicalOrder &op);

	std::map<size_t, std::vector<PhysicalOperator::OutputColumn>> cte_outputs_;
	size_t next_delim_index_ = 0;
};

}  // namespace yaap
