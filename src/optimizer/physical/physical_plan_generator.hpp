#pragma once

#include <map>
#include <vector>

#include "optimizer/stats_provider.hpp"
#include "physical_plan.hpp"

namespace yaap {

class PhysicalPlanGenerator {
public:
    std::unique_ptr<PhysicalOperator> Plan(LogicalOperator& op);

    void SelectAccessPaths(
        std::unique_ptr<PhysicalOperator>& root,
        const StatsProvider& stats_provider,
        const core::TypeRegistry* type_registry = nullptr);

private:
    std::unique_ptr<PhysicalOperator> CreatePlan(LogicalOperator& op);
    std::unique_ptr<PhysicalOperator> CreatePlan(LogicalGet& op);
    std::unique_ptr<PhysicalOperator> CreatePlan(LogicalDummyScan& op);
    std::unique_ptr<PhysicalOperator> CreatePlan(LogicalValues& op);
    std::unique_ptr<PhysicalOperator> CreatePlan(LogicalProjection& op);
    std::unique_ptr<PhysicalOperator> CreatePlan(LogicalFilter& op);
    std::unique_ptr<PhysicalOperator> CreatePlan(LogicalDistinct& op);
    std::unique_ptr<PhysicalOperator> CreatePlan(LogicalSetOperation& op);
    std::unique_ptr<PhysicalOperator> CreatePlan(LogicalLimit& op);
    std::unique_ptr<PhysicalOperator> CreatePlan(LogicalExpandRows& op);
    std::unique_ptr<PhysicalOperator> CreatePlan(LogicalWindow& op);
    std::unique_ptr<PhysicalOperator> CreatePlan(LogicalComparisonJoin& op);
    std::unique_ptr<PhysicalOperator> CreatePlan(LogicalDependentJoin& op);
    std::unique_ptr<PhysicalOperator> CreatePlan(LogicalDelimGet& op);
    std::unique_ptr<PhysicalOperator> CreatePlan(LogicalMaterializedCTE& op);
    std::unique_ptr<PhysicalOperator> CreatePlan(LogicalRecursiveCTE& op);
    std::unique_ptr<PhysicalOperator> CreatePlan(LogicalCTERef& op);
    std::unique_ptr<PhysicalOperator> CreatePlan(LogicalCrossProduct& op);
    std::unique_ptr<PhysicalOperator> CreatePlan(LogicalAggregate& op);
    std::unique_ptr<PhysicalOperator> CreatePlan(LogicalOrder& op);

    size_t EstimateCardinality(LogicalOperator& op);

    std::map<size_t, std::vector<PhysicalOperator::OutputColumn>> cte_outputs_;
};

} // namespace yaap
