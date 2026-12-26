#pragma once

#include "optimizer/logical_operator.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace yaap {

struct DistinctCount {
	size_t distinct_count = 0;
};

struct ColumnStats {
	ColumnBinding binding{};
	DistinctCount distinct{};
	size_t base_distinct_count = 0;
	size_t filtered_distinct_count = 0;
	size_t base_cardinality = 0;
	size_t base_table_index = SIZE_MAX;
	double null_fraction = 0.0;
	bool has_stats = false;
	bool has_catalog_stats = false;
	bool has_scalar_bounds = false;
	double scalar_min = 0.0;
	double scalar_max = 0.0;
	std::string table_name;
	std::string column_name;
	std::shared_ptr<const void> host_column_stats;
};

struct CatalogUniqueKey {
	std::vector<ProjectionIndex> columns;
	size_t domain_cardinality = 0;
};

struct BaseRelationStats {
	size_t cardinality = 0;
	std::map<size_t, ColumnStats> column_stats;
	std::vector<CatalogUniqueKey> unique_keys;
};

struct ColumnFilterConstraint {
	BoundConstantExpression *constant = nullptr;
	std::string op_name;
	Expression *expression = nullptr;
};

/*
 * Pure catalog statistics & predicate selectivity interface for logical
 * optimization (Layer 0 -> Layer 2b). Orthogonal to physical AccessPathProvider
 * (Layer 0 -> Layer 4); host adapters implement each interface independently.
 */
class StatsProvider {
public:
	virtual ~StatsProvider() = default;

	virtual bool PopulateGetStats(const LogicalGet &get, BaseRelationStats &out_stats) const = 0;

	virtual double EstimateComparisonSelectivity(
		const ColumnStats &column,
		const BoundConstantExpression *constant,
		const std::string &op_name) const = 0;

	virtual double EstimateCombinedSelectivity(
		const ColumnStats &column,
		const std::vector<ColumnFilterConstraint> &constraints) const = 0;
};

}  // namespace yaap
