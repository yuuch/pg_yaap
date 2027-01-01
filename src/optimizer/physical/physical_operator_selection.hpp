#pragma once

#include "optimizer/physical/physical_plan.hpp"

#include <memory>

namespace yaap {

bool IsPhysicalDelimGateSubtree(const PhysicalOperator *op) noexcept;
bool ChooseCrossProductBuildLeft(const PhysicalOperator &left, const PhysicalOperator &right) noexcept;
void FinalizePhysicalHashJoinExecMode(PhysicalHashJoin &join,
                                      bool has_right_output_hint = false,
                                      bool right_output_hint = false) noexcept;
void SelectPhysicalOperators(std::unique_ptr<PhysicalOperator> &root,
                             bool enable_join_runtime_filters = true);

}  // namespace yaap
