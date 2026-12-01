#pragma once

#include "optimizer/stats_provider.hpp"

namespace yaap::adapter::postgres {

class PgStatsProvider final : public yaap::StatsProvider {
public:
	bool PopulateGetStats(const yaap::LogicalGet &get, yaap::RelationStats &out_stats) const override;

	double EstimateComparisonSelectivity(
		const yaap::ColumnStats &column,
		const yaap::BoundConstantExpression *constant,
		const std::string &op_name) const override;

	double EstimateCombinedSelectivity(
		const yaap::ColumnStats &column,
		const std::vector<yaap::ColumnFilterConstraint> &constraints) const override;
};

void RegisterPgStatsProvider();

}  // namespace yaap::adapter::postgres
