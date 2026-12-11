#pragma once

#include "optimizer/logical_operator.hpp"
#include "optimizer/stats_provider.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace yaap {

struct DistinctCount {
	size_t distinct_count = 0;
	bool from_hll = false;
};

struct ColumnBindingKey {
	size_t table_index = 0;
	size_t column_index = 0;

	bool operator<(const ColumnBindingKey &other) const
	{
		if (table_index != other.table_index)
			return table_index < other.table_index;
		return column_index < other.column_index;
	}

	bool operator==(const ColumnBindingKey &other) const
	{
		return table_index == other.table_index && column_index == other.column_index;
	}

	bool operator!=(const ColumnBindingKey &other) const
	{
		return !(*this == other);
	}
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

struct UniqueKeyInfo {
	std::vector<ColumnBindingKey> columns;
	size_t domain_cardinality = 0;
};

struct AggregateOutputStats {
	bool has_stats = false;
	bool is_count_like = false;
	bool is_count_star = false;
	bool is_count_distinct = false;
	size_t input_cardinality = 0;
	size_t effective_input_cardinality = 0;
	size_t group_cardinality = 0;
};

struct RelationStats {
	std::vector<DistinctCount> column_distinct_count;
	size_t cardinality = 0;
	double filter_strength = 1.0;
	bool stats_initialized = false;
	std::vector<std::string> column_names;
	std::string table_name;
	std::map<ColumnBindingKey, ColumnStats> column_stats;
	std::map<ColumnBindingKey, AggregateOutputStats> aggregate_output_stats;
	std::map<ColumnBindingKey, ColumnBindingKey> equiv_parent;
	std::vector<UniqueKeyInfo> unique_keys;
};

struct JoinKeyStats {
	size_t left_distinct = 0;
	size_t right_distinct = 0;
	size_t left_base_cardinality = 0;
	size_t right_base_cardinality = 0;
	size_t left_table_index = 0;
	size_t right_table_index = 0;
	double effective_divisor = 0.0;
	size_t left_base_distinct = 0;
	size_t right_base_distinct = 0;
};

class RelationStatisticsHelper {
public:
	static constexpr double DEFAULT_SELECTIVITY = 0.2;

	explicit RelationStatisticsHelper(const StatsProvider *provider = nullptr) noexcept
		: provider_(provider) {}

	static ColumnBindingKey FindEquivRoot(const RelationStats &stats, ColumnBindingKey key);
	static void UnionEquiv(RelationStats &stats, ColumnBindingKey a, ColumnBindingKey b);

	static double EstimateKeyJoinDivisor(const ColumnStats &left_column,
										 const RelationStats &left_stats,
										 const ColumnStats &right_column,
										 const RelationStats &right_stats);

	static double EstimateCompositeJoinDivisor(const std::vector<JoinKeyStats> &keys,
											   size_t left_fallback_card,
											   size_t right_fallback_card);

	RelationStats Extract(LogicalOperator &op) const;
	void RegisterCTEStats(size_t cte_index,
						  RelationStats stats,
						  std::vector<ColumnBinding> output_bindings) const;
	void UnregisterCTEStats(size_t cte_index) const;
	size_t EstimateFilterCardinality(const RelationStats &input_stats,
									 const std::vector<std::unique_ptr<Expression>> &filters) const;
	void ApplyFilterColumnStats(RelationStats &stats,
								const std::vector<std::unique_ptr<Expression>> &filters) const;
	size_t EstimateDistinctCardinality(const RelationStats &input_stats,
									   const std::vector<std::unique_ptr<Expression>> &distincts) const;
	size_t EstimateLimitCardinality(const RelationStats &input_stats,
									Expression *limit_count,
									Expression *limit_offset) const;
	size_t EstimateJoinCardinality(const RelationStats &left_stats,
								   const RelationStats &right_stats,
								   const std::vector<Expression *> &join_conditions) const;
	size_t EstimateSemiOrAntiJoinCardinality(const RelationStats &left_stats,
											 const RelationStats &right_stats,
											 const std::vector<Expression *> &join_conditions,
											 bool anti) const;
	RelationStats CombineReorderableStats(const RelationStats &left_stats,
										  const RelationStats &right_stats,
										  size_t cardinality) const;
	void ApplyJoinStatsPropagation(RelationStats &combined_stats,
								   const RelationStats &left_stats,
								   const RelationStats &right_stats,
								   const std::vector<Expression *> &join_conditions,
								   int join_type) const;
	ColumnStats LookupColumnStats(const RelationStats &stats, ColumnBinding binding) const;

private:
	RelationStats ExtractGetStats(LogicalGet &get) const;
	RelationStats ExtractProjectionStats(LogicalProjection &projection) const;
	RelationStats ExtractAggregateStats(LogicalAggregate &aggregate) const;
	RelationStats ExtractFilterStats(LogicalFilter &filter) const;
	RelationStats ExtractDistinctStats(LogicalDistinct &distinct) const;
	RelationStats ExtractLimitStats(LogicalLimit &limit) const;
	RelationStats ExtractDelimGetStats(LogicalDelimGet &delim_get) const;
	RelationStats ExtractUnaryStats(LogicalOperator &op) const;
	RelationStats ExtractCTERefStats(LogicalCTERef &cte_ref) const;
	RelationStats ExtractJoinStats(LogicalOperator &op) const;

	struct CteStatsEntry {
		RelationStats stats;
		std::vector<ColumnBinding> output_bindings;
	};
	mutable std::map<size_t, CteStatsEntry> cte_stats_;
	const StatsProvider *provider_ = nullptr;

	size_t EstimateSingleFilter(size_t input_cardinality,
								const RelationStats &input_stats,
								Expression *filter) const;
	bool TryExtractColumnConstantComparison(Expression *expression,
											ColumnBinding &binding,
											BoundConstantExpression *&constant,
											std::string &op_name) const;
	bool EstimateCountFilter(const AggregateOutputStats &aggregate_stats,
							 const std::string &op_name,
							 double constant_value,
							 size_t &estimated_cardinality) const;
	bool TryExtractEqualityColumns(Expression *expression,
								   ColumnBinding &left,
								   ColumnBinding &right) const;
	void CollectColumnRefs(Expression *expression, std::vector<ColumnBinding> &bindings) const;
};

ColumnBindingKey MakeColumnBindingKey(ColumnBinding binding);
ColumnBindingKey FindEquivRep(const std::map<ColumnBindingKey, ColumnBindingKey> &parent, ColumnBindingKey key);
bool UnionEquiv(std::map<ColumnBindingKey, ColumnBindingKey> &parent, ColumnBindingKey a, ColumnBindingKey b);

}  // namespace yaap
