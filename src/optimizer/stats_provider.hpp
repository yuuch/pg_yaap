#pragma once

#include "optimizer/logical_operator.hpp"

#include <memory>
#include <string>
#include <vector>

namespace yaap {

struct ColumnStats;
struct RelationStats;

struct ColumnFilterConstraint {
	BoundConstantExpression *constant = nullptr;
	std::string op_name;
	Expression *expression = nullptr;
};

class StatsProvider {
public:
	virtual ~StatsProvider() = default;

	virtual bool PopulateGetStats(const LogicalGet &get, RelationStats &out_stats) const = 0;

	virtual double EstimateComparisonSelectivity(
		const ColumnStats &column,
		const BoundConstantExpression *constant,
		const std::string &op_name) const = 0;

	virtual double EstimateCombinedSelectivity(
		const ColumnStats &column,
		const std::vector<ColumnFilterConstraint> &constraints) const = 0;
};

void RegisterOptimizerStatsProvider(const StatsProvider *provider) noexcept;
const StatsProvider *GetOptimizerStatsProvider() noexcept;

class ScopedOptimizerStatsProvider {
public:
	explicit ScopedOptimizerStatsProvider(const StatsProvider *provider) noexcept;
	~ScopedOptimizerStatsProvider();
	ScopedOptimizerStatsProvider(const ScopedOptimizerStatsProvider &) = delete;
	ScopedOptimizerStatsProvider &operator=(const ScopedOptimizerStatsProvider &) = delete;

private:
	const StatsProvider *prev_ = nullptr;
	bool active_ = false;
};

}  // namespace yaap
