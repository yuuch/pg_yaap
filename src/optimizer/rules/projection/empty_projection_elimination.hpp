#pragma once

#include "optimizer/rules/optimizer_rule.hpp"

#include <memory>

namespace yaap {

class EmptyProjectionElimination : public OptimizerRule {
public:
	OptimizerPass Pass() const override;
	std::unique_ptr<LogicalOperator> Optimize(std::unique_ptr<LogicalOperator> plan) override;
};

}  // namespace yaap
