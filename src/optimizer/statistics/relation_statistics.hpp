#pragma once

#include "optimizer/statistics/column_statistics.hpp"
#include "optimizer/stats_provider.hpp"

#include <cstddef>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace yaap {

size_t SaturatingCardinalityAdd(size_t left, size_t right) noexcept;
size_t SaturatingCardinalityMul(size_t left, size_t right) noexcept;

struct RelationStats {
	std::vector<DistinctCount> column_distinct_count;
	size_t cardinality = 0;
	double filter_strength = 1.0;
	bool stats_initialized = false;
	size_t min_delim_get_cardinality = 0;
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
	size_t left_sample_rows = 0;
	size_t right_sample_rows = 0;
};

class RelationStatisticsHelper {
public:
	static constexpr double DEFAULT_SELECTIVITY = 0.2;

	explicit RelationStatisticsHelper(const StatsProvider *provider = nullptr) noexcept
		: provider_(provider) {}

	static void UnionEquiv(RelationStats &stats, ColumnBindingKey a, ColumnBindingKey b);

	static double EstimateKeyJoinDivisor(const ColumnStats &left_column,
										 const RelationStats &left_stats,
										 const ColumnStats &right_column,
										 const RelationStats &right_stats);

	static double EstimateCompositeJoinDivisor(const std::vector<JoinKeyStats> &keys,
											   size_t left_fallback_card,
											   size_t right_fallback_card);

	static size_t EstimatePreJoinGroupCount(size_t input_cardinality,
											const ColumnStats &agg_key_stats,
											const ColumnStats &joined_domain_key_stats) noexcept;

	struct CteStatsEntry {
		RelationStats stats;
		std::vector<ColumnBinding> output_bindings;
	};
	using CteStatsMap = std::map<size_t, CteStatsEntry>;

	/* Pure read-only recursive extraction for ad-hoc subtree queries. */
	RelationStats Extract(const LogicalOperator &op) const;

	/* Pure read-only single-step bottom-up operators for O(N) CardinalityEstimator. */
	RelationStats ExtractLeafStats(const LogicalOperator &op,
								   const CteStatsMap *cte_stats = nullptr) const;
	RelationStats PropagateProjectionStats(const LogicalProjection &projection,
										   const RelationStats &input_stats) const;
	RelationStats PropagateAggregateStats(const LogicalAggregate &aggregate,
										  const RelationStats &input_stats,
										  size_t delim_cap) const;
	RelationStats PropagateDistinctStats(const LogicalDistinct &distinct,
										 const RelationStats &input_stats) const;
	RelationStats PropagateFilterStats(const LogicalFilter &filter,
									   const RelationStats &input_stats) const;
	RelationStats PropagateLimitStats(const LogicalLimit &limit,
									  const RelationStats &input_stats) const;
	RelationStats PropagateUnaryStats(const LogicalOperator &op,
									  const RelationStats &input_stats) const;
	RelationStats PropagateJoinStats(const LogicalOperator &op,
									 const RelationStats &left_stats,
									 const RelationStats &right_stats) const;

	size_t EstimateBinaryJoinCardinality(const LogicalOperator &op,
										 const RelationStats &left_stats,
										 const RelationStats &right_stats) const;
	void PropagateOuterCardinalityToDelimGets(LogicalOperator &join_op) const;
	void RecomputeBinaryOperatorCardinality(LogicalOperator &op,
											bool cap_delim_rhs = true) const;
	void RecomputeUnaryOperatorCardinality(LogicalOperator &op) const;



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
	RelationStats ExtractImpl(const LogicalOperator &op, CteStatsMap &cte_stats) const;
	RelationStats ExtractGetStats(const LogicalGet &get) const;
	RelationStats ExtractDelimGetStats(const LogicalDelimGet &delim_get) const;
	RelationStats ExtractCTERefStats(const LogicalCTERef &cte_ref,
									 const CteStatsMap *cte_stats) const;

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
};

}  // namespace yaap
