#include "optimizer/physical/physical_planner.hpp"

#include "optimizer/physical/access_path_selection.hpp"
#include "optimizer/physical/physical_operator_selection.hpp"
#include "optimizer/physical/physical_plan_generator.hpp"
#include "optimizer/physical/physical_plan_normalizer.hpp"
#include "optimizer/physical/physical_plan_validator.hpp"

#include <utility>

namespace yaap {

std::unique_ptr<PhysicalOperator>
PhysicalPlanner::CreatePlan(
	std::unique_ptr<LogicalOperator> op,
	const AccessPathProvider *access_path_provider,
	const core::TypeRegistry *type_registry)
{
	if (!op) {
		return nullptr;
	}
	PhysicalPlanGenerator generator;
	auto plan = generator.Plan(std::move(op));
	if (plan == nullptr) {
		return nullptr;
	}
	if (access_path_provider != nullptr) {
		SelectAccessPaths(plan, *access_path_provider, type_registry);
	} else {
		SelectPhysicalOperators(plan);
		if (plan != nullptr) {
			ValidatePhysicalPlanBindings(*plan);
		}
	}
	return plan;
}

void
PhysicalPlanner::SelectAccessPaths(
	std::unique_ptr<PhysicalOperator> &root,
	const AccessPathProvider &access_path_provider,
	const core::TypeRegistry *type_registry)
{
	if (root == nullptr) {
		return;
	}
	SelectPhysicalAccessPaths(root, access_path_provider, type_registry);
	if (root != nullptr) {
		PrunePhysicalColumns(*root);
		SelectPhysicalOperators(root);
		if (root != nullptr) {
			ValidatePhysicalPlanBindings(*root);
		}
	}
}

}  // namespace yaap
