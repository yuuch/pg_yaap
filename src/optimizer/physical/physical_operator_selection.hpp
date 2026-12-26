#pragma once

#include "optimizer/physical/physical_plan.hpp"

#include <memory>

namespace yaap {

bool ChooseCrossProductBuildLeft(const PhysicalOperator &left, const PhysicalOperator &right) noexcept;
void SelectPhysicalOperators(std::unique_ptr<PhysicalOperator> &root);

}  // namespace yaap
