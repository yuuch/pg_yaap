#pragma once

#include <memory>

namespace yaap {

class LogicalOperator;
class StatsProvider;

class LogicalPlanner {
public:
	explicit LogicalPlanner(const StatsProvider *stats_provider = nullptr) noexcept
		: stats_provider_(stats_provider) {}

	std::unique_ptr<LogicalOperator> Normalize(std::unique_ptr<LogicalOperator> plan);

private:
	const StatsProvider *stats_provider_ = nullptr;
};

}  // namespace yaap
