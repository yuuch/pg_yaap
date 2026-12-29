#pragma once

#include "optimizer/partition_pruner.hpp"
#include "optimizer/rules/optimizer_rule.hpp"
#include "optimizer/stats_provider.hpp"

#include <cstdint>
#include <memory>

namespace yaap {

struct LogicalPlanSignature;
struct LogicalRootSchema;

class LogicalOptimizer {
public:
	explicit LogicalOptimizer(const StatsProvider *stats_provider = nullptr,
							  const PartitionPruner *partition_pruner = nullptr,
							  uint64_t disabled_passes = 0,
							  bool verify_plan = false) noexcept
		: stats_provider_(stats_provider),
		  partition_pruner_(partition_pruner),
		  disabled_passes_(disabled_passes),
		  verify_plan_(verify_plan) {}
	~LogicalOptimizer() = default;

	std::unique_ptr<LogicalOperator> Optimize(std::unique_ptr<LogicalOperator> plan);

private:
	bool RunOptimizer(OptimizerPass pass,
					  OptimizerRule &rule,
					  std::unique_ptr<LogicalOperator> &plan,
					  LogicalRootSchema &current_schema,
					  LogicalPlanSignature &current_sig);
	bool ShouldVerify() const noexcept
	{
		if (verify_plan_) {
			return true;
		}
#ifndef NDEBUG
		return true;
#else
		return false;
#endif
	}

	const StatsProvider *stats_provider_ = nullptr;
	const PartitionPruner *partition_pruner_ = nullptr;
	uint64_t disabled_passes_ = 0;
	bool verify_plan_ = false;
};

}  // namespace yaap
