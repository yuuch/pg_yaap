#include "physical_planner.hpp"

#include "physical_plan_generator.hpp"

namespace yaap {

std::unique_ptr<PhysicalOperator> PhysicalPlanner::CreatePlan(
    LogicalOperator& op,
    const StatsProvider* stats_provider,
    const core::TypeRegistry* type_registry) {
    PhysicalPlanGenerator generator;
    auto plan = generator.Plan(op);
    if (plan != nullptr && stats_provider != nullptr) {
        generator.SelectAccessPaths(plan, *stats_provider, type_registry);
    }
    return plan;
}

void PhysicalPlanner::SelectAccessPaths(
    std::unique_ptr<PhysicalOperator>& root,
    const StatsProvider& stats_provider,
    const core::TypeRegistry* type_registry) {
    if (root == nullptr) {
        return;
    }
    PhysicalPlanGenerator generator;
    generator.SelectAccessPaths(root, stats_provider, type_registry);
}

} // namespace yaap
