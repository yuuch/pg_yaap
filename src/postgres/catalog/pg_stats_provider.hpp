#pragma once

#include "optimizer/stats_provider.hpp"

namespace yaap::postgres {

class PgStatsProvider final : public yaap::StatsProvider {
public:
	static const PgStatsProvider &Instance() noexcept;

	bool PopulateGetStats(const yaap::LogicalGet &get, yaap::RelationStats &out_stats) const override;

	double EstimateComparisonSelectivity(
		const yaap::ColumnStats &column,
		const yaap::BoundConstantExpression *constant,
		const std::string &op_name) const override;

	double EstimateCombinedSelectivity(
		const yaap::ColumnStats &column,
		const std::vector<yaap::ColumnFilterConstraint> &constraints) const override;

	bool SelectTableAccessPath(
		const yaap::TableAccessPathRequest &request,
		yaap::TableAccessPath &out_path) const override;
};

void RegisterPgStatsProvider();

}  // namespace yaap::postgres
