#pragma once

#include "optimizer/physical/physical_plan.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace yaap {

struct PhysicalCapabilityResult {
	bool supported = true;
	std::string reason;
};

using TableScanBigintCapCheckFn = bool (*)(const PhysicalTableScan &scan,
                                           size_t col_idx,
                                           int64_t cap,
                                           void *ctx);

class PhysicalCapabilityValidator {
public:
	static PhysicalCapabilityResult Validate(
		const PhysicalPlan &plan,
		TableScanBigintCapCheckFn scan_col_exceeds_cap = nullptr,
		void *cap_ctx = nullptr);
};

}  // namespace yaap
