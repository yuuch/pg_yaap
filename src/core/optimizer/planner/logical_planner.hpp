#pragma once

#include <memory>

namespace yaap {

class LogicalOperator;

class LogicalPlanner {
public:
	std::unique_ptr<LogicalOperator> Normalize(std::unique_ptr<LogicalOperator> plan);
};

}  // namespace yaap
