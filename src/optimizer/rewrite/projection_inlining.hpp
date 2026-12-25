#pragma once

#include <memory>

namespace yaap {

class LogicalOperator;

void InlinePassThroughProjectionsInPlan(std::unique_ptr<LogicalOperator> &plan);

}  // namespace yaap
