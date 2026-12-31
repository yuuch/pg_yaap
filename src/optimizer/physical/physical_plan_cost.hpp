#pragma once

#include "optimizer/physical/physical_plan.hpp"

namespace yaap {

struct PhysicalPlanCost {
	double startup = 0.0;
	double total = 0.01;
};

/*
 * Bottom-up cost estimator for a YAAP PhysicalOperator tree, producing
 * startup/total cost estimates in PostgreSQL-compatible cost units for
 * EXPLAIN and CustomScan plan costing.
 */
PhysicalPlanCost EstimatePhysicalOperatorCost(const PhysicalOperator *op) noexcept;
PhysicalPlanCost EstimatePhysicalPlanCost(const PhysicalPlan &plan) noexcept;

}  // namespace yaap
