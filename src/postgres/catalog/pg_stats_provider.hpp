#pragma once

#include "optimizer/stats_provider.hpp"

#include <cstddef>
#include <cstdint>

namespace yaap::postgres {

class PgStatsProvider final : public yaap::StatsProvider {
public:
	static const PgStatsProvider &Instance() noexcept;

	static size_t EstimateBaseRelationCardinality(
		uint32_t relid,
		size_t fallback = 0);

	static size_t EstimatePartitionLeafCardinality(uint32_t relid);

	static bool InspectBareNumericAttrStats(
		uint32_t relid,
		int16_t attnum,
		bool inh,
		bool &out_found_tuple,
		int &io_max_int_digits,
		int &io_max_scale,
		bool &io_needs_wide128);

	bool PopulateGetStats(const yaap::LogicalGet &get, yaap::BaseRelationStats &out_stats) const override;

	double EstimateComparisonSelectivity(
		const yaap::ColumnStats &column,
		const yaap::BoundConstantExpression *constant,
		const std::string &op_name) const override;

	double EstimateCombinedSelectivity(
		const yaap::ColumnStats &column,
		const std::vector<yaap::ColumnFilterConstraint> &constraints) const override;
};

}  // namespace yaap::postgres
