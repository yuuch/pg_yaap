#pragma once

#include "expression/expression.hpp"
#include "optimizer/logical_operator.hpp"
#include "optimizer/rules/optimizer_rule.hpp"

#include <cstdint>
#include <memory>

namespace yaap {

uint32_t EstimateConjunctEvalCost(const Expression *expr);
void OrderFilterConjunctsInPlan(LogicalOperator *op);

class PredicateOrdering : public OptimizerRule {
public:
	OptimizerPass Pass() const override;
	std::unique_ptr<LogicalOperator> Optimize(std::unique_ptr<LogicalOperator> plan) override;
};

}  // namespace yaap
