#pragma once

#include "optimizer/physical/physical_plan.hpp"

#include <string>

namespace yaap {

struct PhysicalCapabilityResult {
	bool supported = true;
	std::string reason;
};

class PhysicalCapabilityValidator {
public:
	static PhysicalCapabilityResult Validate(const PhysicalPlan &plan);
};

}  // namespace yaap
