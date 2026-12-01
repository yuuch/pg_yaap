#pragma once

#include "physical/physical_plan.hpp"
#include "types/external_type.hpp"

#include <string>

namespace yaap::adapter::postgres {

struct CapabilityValidationResult {
	bool supported = true;
	std::string reason;
};

class PlanCapabilityValidator {
public:
	static CapabilityValidationResult Validate(
		const yaap::PhysicalOperator &root,
		const yaap::core::TypeRegistry &reg);
};

}  // namespace yaap::adapter::postgres
