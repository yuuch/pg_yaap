#include "optimizer/physical/physical_planner.hpp"

#include "optimizer/physical/access_path_selection.hpp"
#include "optimizer/physical/physical_operator_selection.hpp"
#include "optimizer/physical/physical_plan_generator.hpp"
#include "optimizer/physical/physical_plan_normalizer.hpp"
#include "optimizer/physical/physical_plan_validator.hpp"

#include <utility>

namespace yaap {

PhysicalPlan
PhysicalPlanner::CreatePlan(
	std::unique_ptr<LogicalOperator> op,
	const AccessPathProvider *access_path_provider,
	core::TypeRegistry type_registry)
{
	if (!op) {
		return PhysicalPlan{};
	}
	PhysicalPlanGenerator generator;
	PhysicalPlan plan(generator.Plan(std::move(op)), std::move(type_registry));
	if (plan.Empty()) {
		return PhysicalPlan{};
	}
	if (access_path_provider != nullptr) {
		SelectAccessPaths(plan, *access_path_provider);
	} else {
		SelectPhysicalOperators(plan.root);
		if (!plan.Empty()) {
			ValidatePhysicalPlanBindings(*plan.root);
		}
	}
	return plan;
}

void
PhysicalPlanner::SelectAccessPaths(
	PhysicalPlan &plan,
	const AccessPathProvider &access_path_provider)
{
	if (plan.Empty()) {
		return;
	}
	SelectPhysicalAccessPaths(plan, access_path_provider);
	if (!plan.Empty()) {
		PrunePhysicalColumns(*plan.root);
		SelectPhysicalOperators(plan.root);
		if (!plan.Empty()) {
			ValidatePhysicalPlanBindings(*plan.root);
		}
	}
}

}  // namespace yaap
