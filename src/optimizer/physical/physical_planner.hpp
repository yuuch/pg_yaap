#pragma once

#include "optimizer/stats_provider.hpp"
#include "physical_plan.hpp"

namespace yaap {

class LogicalOperator;

class PhysicalPlanner {
public:
    std::unique_ptr<PhysicalOperator> CreatePlan(
        LogicalOperator& op,
        const StatsProvider* stats_provider = nullptr,
        const core::TypeRegistry* type_registry = nullptr);

    void SelectAccessPaths(
        std::unique_ptr<PhysicalOperator>& root,
        const StatsProvider& stats_provider,
        const core::TypeRegistry* type_registry = nullptr);
};

} // namespace yaap
