#pragma once

#include "optimizer/access_path_provider.hpp"
#include "optimizer/physical/physical_plan.hpp"

#include <memory>

namespace yaap {

class LogicalOperator;

class PhysicalPlanner {
public:
	PhysicalPlan CreatePlan(
		std::unique_ptr<LogicalOperator> op,
		const AccessPathProvider *access_path_provider = nullptr,
		core::TypeRegistry type_registry = {},
		bool verify_plan = false,
		bool enable_join_runtime_filters = true);

	void SelectAccessPaths(
		PhysicalPlan &plan,
		const AccessPathProvider &access_path_provider,
		bool verify_plan = false,
		bool enable_join_runtime_filters = true);
};

}  // namespace yaap
