#pragma once

#include <string>

#include "optimizer/physical/physical_plan.hpp"

namespace yaap {

const char *FormatPhysicalOperatorName(const PhysicalOperator &op) noexcept;
std::string FormatPhysicalPlanTree(const PhysicalOperator &root);

} // namespace yaap
