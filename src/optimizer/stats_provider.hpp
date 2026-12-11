#pragma once

#include "optimizer/access_path.hpp"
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

	virtual bool SelectTableAccessPath(
		const TableAccessPathRequest &request,
		TableAccessPath &out_path) const
	{
		(void) request;
		(void) out_path;
		return false;
	}
};

void RegisterOptimizerStatsProvider(const StatsProvider *provider) noexcept;
const StatsProvider *GetOptimizerStatsProvider() noexcept;

}  // namespace yaap
