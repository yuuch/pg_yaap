#include "optimizer/physical/physical_planner.hpp"

#include "optimizer/physical/access_path_selection.hpp"
#include "optimizer/physical/physical_operator_selection.hpp"
#include "optimizer/physical/physical_plan_generator.hpp"
#include "optimizer/physical/physical_plan_normalizer.hpp"
#include "optimizer/physical/physical_plan_validator.hpp"

#include <utility>

namespace yaap {

namespace {

bool
ShouldVerifyPhysicalStages(bool verify_plan) noexcept
{
	if (verify_plan) {
		return true;
	}
#ifndef NDEBUG
	return true;
#else
	return false;
#endif
}

}  // namespace

PhysicalPlan
PhysicalPlanner::CreatePlan(
	std::unique_ptr<LogicalOperator> op,
	const AccessPathProvider *access_path_provider,
	core::TypeRegistry type_registry,
	bool verify_plan,
	bool enable_join_runtime_filters)
{
	if (!op) {
		return PhysicalPlan{};
	}
	PhysicalPlanGenerator generator;
	PhysicalPlan plan(generator.PlanRaw(std::move(op)), std::move(type_registry));
	if (plan.Empty()) {
		return PhysicalPlan{};
	}
	ValidatePhysicalPlan(*plan.root);
	const auto root_schema = CapturePhysicalRootSchema(*plan.root);
	/*
	 * Always run full physical normalization (including column pruning and
	 * right-output semi-join finalization) before access path selection so
	 * SelectTableAccessPath sees pruned projected_columns (enabling IndexOnlyScan)
	 * and ValidatePhysicalPlanBindings sees finalized join modes.
	 */
	NormalizePhysicalPlan(*plan.root);
	AssertPhysicalRootSchemaCompatible(
		root_schema, CapturePhysicalRootSchema(*plan.root), "PhysicalPlanner::NormalizePhysicalPlan");
	ValidatePhysicalPlanBindings(*plan.root);

	if (access_path_provider != nullptr) {
		SelectAccessPaths(plan, *access_path_provider, verify_plan, enable_join_runtime_filters);
	} else {
		SelectPhysicalOperators(plan.root, enable_join_runtime_filters);
		if (!plan.Empty()) {
			AssertPhysicalRootSchemaCompatible(
				root_schema, CapturePhysicalRootSchema(*plan.root), "PhysicalPlanner::SelectPhysicalOperators");
			CheckPhysicalPlanInvariants(
				*plan.root, InvariantLevel::Executable, "PhysicalPlanner::SelectPhysicalOperators");
		}
	}
	return plan;
}

void
PhysicalPlanner::SelectAccessPaths(
	PhysicalPlan &plan,
	const AccessPathProvider &access_path_provider,
	bool verify_plan,
	bool enable_join_runtime_filters)
{
	if (plan.Empty()) {
		return;
	}
	const bool verify_each_stage = ShouldVerifyPhysicalStages(verify_plan);
	const auto root_schema = CapturePhysicalRootSchema(*plan.root);

	const bool elided_order_by = SelectPhysicalAccessPaths(plan, access_path_provider);
	if (plan.Empty()) {
		return;
	}
	AssertPhysicalRootSchemaCompatible(
		root_schema, CapturePhysicalRootSchema(*plan.root), "PhysicalPlanner::SelectPhysicalAccessPaths");
	if (verify_each_stage) {
		CheckPhysicalPlanInvariants(
			*plan.root, InvariantLevel::Executable, "PhysicalPlanner::SelectPhysicalAccessPaths");
	}

	if (elided_order_by) {
		PrunePhysicalColumns(*plan.root);
		AssertPhysicalRootSchemaCompatible(
			root_schema, CapturePhysicalRootSchema(*plan.root), "PhysicalPlanner::PrunePhysicalColumns");
		if (verify_each_stage) {
			CheckPhysicalPlanInvariants(
				*plan.root, InvariantLevel::Executable, "PhysicalPlanner::PrunePhysicalColumns");
		}
	}

	SelectPhysicalOperators(plan.root, enable_join_runtime_filters);
	if (!plan.Empty()) {
		AssertPhysicalRootSchemaCompatible(
			root_schema, CapturePhysicalRootSchema(*plan.root), "PhysicalPlanner::SelectPhysicalOperators");
		CheckPhysicalPlanInvariants(
			*plan.root, InvariantLevel::Executable, "PhysicalPlanner::SelectPhysicalOperators");
	}
}

}  // namespace yaap
