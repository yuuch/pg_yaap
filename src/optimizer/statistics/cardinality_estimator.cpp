#include "optimizer/statistics/cardinality_estimator.hpp"

#include "optimizer/statistics/statistics_internal.hpp"

#include <algorithm>
#include <cstdint>
#include <map>
#include <utility>
#include <vector>

namespace yaap {

namespace {

class ScopedCteCardinality {
public:
	ScopedCteCardinality(std::map<size_t, size_t> &map, size_t idx, size_t card)
		: map_(map), idx_(idx)
	{
		auto it = map_.find(idx_);
		if (it != map_.end())
		{
			had_prev_ = true;
			prev_card_ = it->second;
		}
		map_[idx_] = card;
	}

	~ScopedCteCardinality() noexcept
	{
		if (had_prev_)
			map_[idx_] = prev_card_;
		else
			map_.erase(idx_);
	}

	ScopedCteCardinality(const ScopedCteCardinality &) = delete;
	ScopedCteCardinality &operator=(const ScopedCteCardinality &) = delete;

private:
	std::map<size_t, size_t> &map_;
	size_t idx_ = 0;
	bool had_prev_ = false;
	size_t prev_card_ = 0;
};

class ScopedCteStats {
public:
	ScopedCteStats(RelationStatisticsHelper::CteStatsMap &map,
				   size_t idx,
				   RelationStats stats,
				   std::vector<ColumnBinding> output_bindings)
		: map_(map), idx_(idx)
	{
		auto it = map_.find(idx_);
		if (it != map_.end())
		{
			had_prev_ = true;
			prev_entry_ = std::move(it->second);
		}
		stats_detail::CapColumnDistinctCounts(stats);
		map_[idx_] = RelationStatisticsHelper::CteStatsEntry{
			std::move(stats), std::move(output_bindings)};
	}

	~ScopedCteStats() noexcept
	{
		if (had_prev_)
			map_[idx_] = std::move(prev_entry_);
		else
			map_.erase(idx_);
	}

	ScopedCteStats(const ScopedCteStats &) = delete;
	ScopedCteStats &operator=(const ScopedCteStats &) = delete;

private:
	RelationStatisticsHelper::CteStatsMap &map_;
	size_t idx_ = 0;
	bool had_prev_ = false;
	RelationStatisticsHelper::CteStatsEntry prev_entry_;
};

}  // namespace



RelationStats
CardinalityEstimator::Rewrite(LogicalOperator &plan)
{
	if (plan.type == LogicalOperatorType::LOGICAL_MATERIALIZED_CTE &&
		plan.children.size() == 2 && plan.children[0] && plan.children[1])
	{
		auto &cte = static_cast<LogicalMaterializedCTE &>(plan);
		RelationStats prod_stats = Rewrite(*plan.children[0]);
		prod_stats.cardinality = std::max<size_t>(1, plan.children[0]->estimated_cardinality);
		ScopedCteCardinality card_guard(
			cte_cardinalities_, cte.table_index.index, prod_stats.cardinality);
		ScopedCteStats stats_guard(
			cte_stats_, cte.table_index.index, std::move(prod_stats), cte.output_bindings);
		RelationStats cons_stats = Rewrite(*plan.children[1]);
		plan.estimated_cardinality = plan.children[1]->estimated_cardinality;
		return cons_stats;
	}

	if (plan.type == LogicalOperatorType::LOGICAL_RECURSIVE_CTE &&
		plan.children.size() == 3 && plan.children[0] && plan.children[1] && plan.children[2])
	{
		auto &rec = static_cast<LogicalRecursiveCTE &>(plan);
		RelationStats non_rec_stats = Rewrite(*plan.children[0]);
		non_rec_stats.cardinality = std::max<size_t>(1, plan.children[0]->estimated_cardinality);
		{
			RelationStats working_stats = non_rec_stats;
			ScopedCteCardinality work_card_guard(
				cte_cardinalities_, rec.working_table_index.index, working_stats.cardinality);
			ScopedCteStats work_stats_guard(
				cte_stats_,
				rec.working_table_index.index,
				std::move(working_stats),
				rec.output_bindings);
			(void) Rewrite(*plan.children[1]);
		}

		RelationStats final_est = non_rec_stats;
		final_est.cardinality =
			std::max<size_t>(1, SaturatingCardinalityMul(non_rec_stats.cardinality, 4));
		final_est.unique_keys.clear();
		ScopedCteCardinality final_card_guard(
			cte_cardinalities_, rec.table_index.index, final_est.cardinality);
		ScopedCteStats final_stats_guard(
			cte_stats_, rec.table_index.index, std::move(final_est), rec.output_bindings);
		RelationStats cons_stats = Rewrite(*plan.children[2]);
		plan.estimated_cardinality = plan.children[2]->estimated_cardinality;
		return cons_stats;
	}

	switch (plan.type)
	{
		case LogicalOperatorType::LOGICAL_GET:
		case LogicalOperatorType::LOGICAL_DUMMY:
		case LogicalOperatorType::LOGICAL_VALUES: {
			RelationStats stats = statistics_helper_.ExtractLeafStats(plan, &cte_stats_);
			plan.estimated_cardinality = stats.cardinality;
			return stats;
		}
		case LogicalOperatorType::LOGICAL_DELIM_GET:
			return statistics_helper_.ExtractLeafStats(plan, &cte_stats_);
		case LogicalOperatorType::LOGICAL_CTE_REF: {
			auto &cte_ref = static_cast<LogicalCTERef &>(plan);
			auto it = cte_cardinalities_.find(cte_ref.cte_index.index);
			if (it != cte_cardinalities_.end())
				plan.estimated_cardinality = it->second;
			return statistics_helper_.ExtractLeafStats(plan, &cte_stats_);
		}
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
		case LogicalOperatorType::LOGICAL_CROSS_PRODUCT: {
			if (plan.children.size() != 2 || !plan.children[0] || !plan.children[1])
			{
				for (auto &child : plan.children)
				{
					if (child)
						(void) Rewrite(*child);
				}
				RelationStats stats;
				stats.cardinality = plan.estimated_cardinality;
				return stats;
			}
			RelationStats left_stats = Rewrite(*plan.children[0]);
			if (plan.type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
				(static_cast<const LogicalComparisonJoin &>(plan).IsDelim() ||
				 static_cast<const LogicalComparisonJoin &>(plan).join_type == JOIN_SINGLE))
			{
				stats_detail::CapDelimGetCardinality(plan.children[1].get(), left_stats.cardinality);
			}
			RelationStats right_stats = Rewrite(*plan.children[1]);
			plan.estimated_cardinality =
				statistics_helper_.EstimateBinaryJoinCardinality(plan, left_stats, right_stats);
			return statistics_helper_.PropagateJoinStats(plan, left_stats, right_stats);
		}
		case LogicalOperatorType::LOGICAL_SET_OPERATION: {
			if (plan.children.size() == 2 && plan.children[0] && plan.children[1])
			{
				const auto &setop = static_cast<const LogicalSetOperation &>(plan);
				RelationStats left_stats = Rewrite(*plan.children[0]);
				RelationStats right_stats = Rewrite(*plan.children[1]);
				const size_t left_card = plan.children[0]->estimated_cardinality;
				const size_t right_card = plan.children[1]->estimated_cardinality;
				switch (setop.setop_type)
				{
					case SetOperationType::UNION:
						plan.estimated_cardinality = SaturatingCardinalityAdd(left_card, right_card);
						break;
					case SetOperationType::INTERSECT:
						plan.estimated_cardinality = std::min(left_card, right_card);
						break;
					case SetOperationType::EXCEPT:
						plan.estimated_cardinality = left_card;
						break;
				}
				RelationStats stats = statistics_helper_.PropagateUnaryStats(plan, left_stats);
				stats.min_delim_get_cardinality = stats_detail::MergeMinDelimCard(
					left_stats.min_delim_get_cardinality, right_stats.min_delim_get_cardinality);
				stats.cardinality = plan.estimated_cardinality;
				stats.unique_keys.clear();
				return stats;
			}
			for (auto &child : plan.children)
			{
				if (child)
					(void) Rewrite(*child);
			}
			RelationStats stats;
			stats.cardinality = plan.estimated_cardinality;
			return stats;
		}
		default:
			break;
	}

	std::vector<RelationStats> child_stats;
	child_stats.reserve(plan.children.size());
	for (auto &child : plan.children)
		child_stats.push_back(child ? Rewrite(*child) : RelationStats{});

	const RelationStats input_stats =
		child_stats.empty() ? RelationStats{} : std::move(child_stats[0]);

	switch (plan.type)
	{
		case LogicalOperatorType::LOGICAL_FILTER: {
			auto &filter = static_cast<LogicalFilter &>(plan);
			RelationStats stats = statistics_helper_.PropagateFilterStats(filter, input_stats);
			filter.estimated_cardinality = stats.cardinality;
			return stats;
		}
		case LogicalOperatorType::LOGICAL_PROJECTION: {
			auto &proj = static_cast<LogicalProjection &>(plan);
			if (plan.children.size() == 1 && plan.children[0])
				plan.estimated_cardinality = plan.children[0]->estimated_cardinality;
			return statistics_helper_.PropagateProjectionStats(proj, input_stats);
		}
		case LogicalOperatorType::LOGICAL_ORDER:
		case LogicalOperatorType::LOGICAL_WINDOW:
		case LogicalOperatorType::LOGICAL_EXPAND_ROWS: {
			if (plan.children.size() == 1 && plan.children[0])
				plan.estimated_cardinality = plan.children[0]->estimated_cardinality;
			return statistics_helper_.PropagateUnaryStats(plan, input_stats);
		}
		case LogicalOperatorType::LOGICAL_DISTINCT: {
			auto &distinct = static_cast<LogicalDistinct &>(plan);
			RelationStats stats = statistics_helper_.PropagateDistinctStats(distinct, input_stats);
			if (plan.children.size() == 1)
				plan.estimated_cardinality = stats.cardinality;
			return stats;
		}
		case LogicalOperatorType::LOGICAL_LIMIT: {
			auto &limit = static_cast<LogicalLimit &>(plan);
			RelationStats stats = statistics_helper_.PropagateLimitStats(limit, input_stats);
			if (plan.children.size() == 1)
				plan.estimated_cardinality = stats.cardinality;
			return stats;
		}
		case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
			auto &aggregate = static_cast<LogicalAggregate &>(plan);
			const size_t delim_cap = input_stats.min_delim_get_cardinality;
			RelationStats stats =
				statistics_helper_.PropagateAggregateStats(aggregate, input_stats, delim_cap);
			if (plan.children.size() == 1)
				plan.estimated_cardinality = stats.cardinality;
			return stats;
		}
		default:
			if (child_stats.empty())
			{
				RelationStats stats;
				stats.cardinality = plan.estimated_cardinality;
				return stats;
			}
			return statistics_helper_.PropagateUnaryStats(plan, input_stats);
	}
}

void
CardinalityEstimator::Estimate(LogicalOperator &plan)
{
	cte_cardinalities_.clear();
	cte_stats_.clear();
	(void) Rewrite(plan);
}

}  // namespace yaap
