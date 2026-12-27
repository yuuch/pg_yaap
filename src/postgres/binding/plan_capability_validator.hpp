#pragma once

#include "physical/physical_plan.hpp"

#include <string>

namespace yaap::postgres {

struct CapabilityValidationResult {
	bool supported = true;
	std::string reason;
	bool used_live_heap_sample = false;
};

class PlanCapabilityValidator {
public:
	static CapabilityValidationResult Validate(const yaap::PhysicalPlan &plan);
};

}  // namespace yaap::postgres
