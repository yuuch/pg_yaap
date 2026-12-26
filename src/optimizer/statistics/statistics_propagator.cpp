#include "optimizer/statistics/statistics_internal.hpp"

#include "optimizer/analysis/binding_analysis.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <set>
#include <utility>

namespace yaap {

namespace {

constexpr size_t kMaxSaturatedCardinality = SIZE_MAX / 4;

size_t
FindMinDelimGetCardFallback(const LogicalOperator *op)
{
	if (op == nullptr)
		return 0;
	size_t best = 0;
	if (op->type == LogicalOperatorType::LOGICAL_DELIM_GET)
		best = std::max<size_t>(1, op->estimated_cardinality);
	for (const auto &child : op->children)
		best = stats_detail::MergeMinDelimCard(best, FindMinDelimGetCardFallback(child.get()));
	return best;
}

}  // namespace

size_t
SaturatingCardinalityAdd(size_t left, size_t right) noexcept
{
	const size_t cap = std::max({kMaxSaturatedCardinality, left, right});
	if (left > cap - std::min(right, cap))
		return cap;
	return left + right;
}

size_t
SaturatingCardinalityMul(size_t left, size_t right) noexcept
{
	if (left == 0 || right == 0)
		return 0;
	const size_t cap = std::max({kMaxSaturatedCardinality, left, right});
	if (left > cap / right)
		return cap;
	return left * right;
}

namespace stats_detail {

void
CapDelimGetCardinality(LogicalOperator *plan, size_t upper_bound) noexcept
{
	if (plan == nullptr)
		return;
	if (plan->type == LogicalOperatorType::LOGICAL_DELIM_GET)
	{
		plan->estimated_cardinality = std::max<size_t>(
			1,
			std::min(std::max<size_t>(1, plan->estimated_cardinality),
					 std::max<size_t>(1, upper_bound)));
	}
	for (auto &child : plan->children)
		CapDelimGetCardinality(child.get(), upper_bound);
}

size_t
ClampCardinality(double value, size_t upper_bound)
{
	if (value <= 0.0)
		return 0;
	constexpr double kMaxCardinality = 1e15;
	if (!std::isfinite(value) || value >= kMaxCardinality)
		return upper_bound != 0 ? upper_bound : static_cast<size_t>(1000000000000000ULL);
	auto rounded = static_cast<size_t>(std::ceil(value));
	if (upper_bound != 0)
		rounded = std::min(rounded, upper_bound);
	return std::max<size_t>(rounded, 1);
}

size_t
MergeMinDelimCard(size_t a, size_t b) noexcept
{
	if (a == 0)
		return b;
	if (b == 0)
		return a;
	return std::min(a, b);
}

void
CapColumnDistinctCounts(RelationStats &stats)
{
	const size_t card_cap = std::max<size_t>(1, stats.cardinality);
	for (auto &entry : stats.column_stats)
	{
		if (entry.second.distinct.distinct_count > card_cap)
			entry.second.distinct.distinct_count = card_cap;
	}
	for (auto &d : stats.column_distinct_count)
	{
		if (d.distinct_count > card_cap)
			d.distinct_count = card_cap;
	}
}

void
AppendUniqueKeyDedup(std::vector<UniqueKeyInfo> &target, UniqueKeyInfo uk)
{
	if (uk.columns.empty())
		return;
	std::sort(uk.columns.begin(), uk.columns.end());
	uk.columns.erase(std::unique(uk.columns.begin(), uk.columns.end()), uk.columns.end());
	for (auto &existing : target)
	{
		if (existing.columns == uk.columns)
		{
			existing.domain_cardinality =
				std::max(existing.domain_cardinality, uk.domain_cardinality);
			return;
		}
	}
	target.push_back(std::move(uk));
}

void
RemapUniqueKeys(const RelationStats &src_stats,
				const std::map<ColumnBindingKey, ColumnBindingKey> &src_to_dst,
				size_t min_domain_card,
				std::vector<UniqueKeyInfo> &out_keys)
{
	if (src_stats.unique_keys.empty() || src_to_dst.empty())
		return;
	for (const auto &uk : src_stats.unique_keys)
	{
		if (uk.columns.empty())
			continue;
		UniqueKeyInfo mapped;
		mapped.domain_cardinality = std::max({size_t{1}, uk.domain_cardinality, min_domain_card});
		mapped.columns.reserve(uk.columns.size());
		bool all_mapped = true;
		for (const auto &col : uk.columns)
		{
			auto it = src_to_dst.find(col);
			if (it == src_to_dst.end())
				it = src_to_dst.find(FindEquivRep(src_stats.equiv_parent, col));
			if (it == src_to_dst.end())
			{
				all_mapped = false;
				break;
			}
			mapped.columns.push_back(it->second);
		}
		if (all_mapped && !mapped.columns.empty())
			AppendUniqueKeyDedup(out_keys, std::move(mapped));
	}
}

void
FlattenAndConditions(Expression *expr, std::vector<Expression *> &out)
{
	if (expr == nullptr)
		return;
	if (expr->type == ExpressionType::BOUND_CONJUNCTION)
	{
		auto *conj = static_cast<BoundConjunctionExpression *>(expr);
		if (conj->conjunction_kind == ConjunctionKind::AND)
		{
			for (const auto &ch : conj->children)
				FlattenAndConditions(ch.get(), out);
			return;
		}
	}
	out.push_back(expr);
}

bool
IsComparisonOperator(const std::string &op_name) noexcept
{
	return op_name == "=" || op_name == ">" || op_name == ">=" || op_name == "<" || op_name == "<=";
}

bool
IsEqualityConditionExpr(const Expression *expression) noexcept
{
	if (expression == nullptr)
		return false;
	if (expression->type == ExpressionType::BOUND_FUNCTION)
	{
		const auto *fn = static_cast<const BoundFunctionExpression *>(expression);
		return fn->function_name == "=" && fn->children.size() == 2;
	}
	if (expression->type == ExpressionType::BOUND_CONJUNCTION)
	{
		const auto *conj = static_cast<const BoundConjunctionExpression *>(expression);
		if (conj->conjunction_kind != ConjunctionKind::AND)
			return false;
		for (const auto &child : conj->children)
		{
			if (IsEqualityConditionExpr(child.get()))
				return true;
		}
	}
	return false;
}

}  // namespace stats_detail

namespace {

class ScopedCteStatsEntry {
public:
	ScopedCteStatsEntry(RelationStatisticsHelper::CteStatsMap &map,
						size_t cte_index,
						RelationStats stats,
						std::vector<ColumnBinding> output_bindings)
		: map_(map), cte_index_(cte_index)
	{
		auto it = map_.find(cte_index_);
		if (it != map_.end())
		{
			had_prev_ = true;
			prev_entry_ = std::move(it->second);
		}
		stats_detail::CapColumnDistinctCounts(stats);
		map_[cte_index_] = RelationStatisticsHelper::CteStatsEntry{
			std::move(stats), std::move(output_bindings)};
	}

	~ScopedCteStatsEntry() noexcept
	{
		if (had_prev_)
			map_[cte_index_] = std::move(prev_entry_);
		else
			map_.erase(cte_index_);
	}

	ScopedCteStatsEntry(const ScopedCteStatsEntry &) = delete;
	ScopedCteStatsEntry &operator=(const ScopedCteStatsEntry &) = delete;

private:
	RelationStatisticsHelper::CteStatsMap &map_;
	size_t cte_index_ = 0;
	bool had_prev_ = false;
	RelationStatisticsHelper::CteStatsEntry prev_entry_;
};

}  // namespace

ColumnStats
RelationStatisticsHelper::LookupColumnStats(const RelationStats &stats, ColumnBinding binding) const
{
	auto entry = stats.column_stats.find(MakeColumnBindingKey(binding));
	if (entry == stats.column_stats.end())
		return ColumnStats{};
	return entry->second;
}

RelationStats
RelationStatisticsHelper::ExtractLeafStats(const LogicalOperator &op,
										   const CteStatsMap *cte_stats) const
{
	switch (op.type)
	{
		case LogicalOperatorType::LOGICAL_GET:
			return ExtractGetStats(static_cast<const LogicalGet &>(op));
		case LogicalOperatorType::LOGICAL_DUMMY: {
			RelationStats stats;
			stats.cardinality = 1;
			stats.stats_initialized = true;
			stats.table_name = "dummy";
			return stats;
		}
		case LogicalOperatorType::LOGICAL_VALUES: {
			const auto &values = static_cast<const LogicalValues &>(op);
			RelationStats stats;
			stats.cardinality = values.rows.size();
			stats.stats_initialized = true;
			stats.table_name = "values";
			return stats;
		}
		case LogicalOperatorType::LOGICAL_DELIM_GET:
			return ExtractDelimGetStats(static_cast<const LogicalDelimGet &>(op));
		case LogicalOperatorType::LOGICAL_CTE_REF:
			return ExtractCTERefStats(static_cast<const LogicalCTERef &>(op), cte_stats);
		default: {
			RelationStats stats;
			stats.cardinality = op.estimated_cardinality;
			return stats;
		}
	}
}

RelationStats
RelationStatisticsHelper::ExtractCTERefStats(const LogicalCTERef &cte_ref,
											 const CteStatsMap *cte_stats) const
{
	RelationStats stats;
	stats.cardinality = cte_ref.estimated_cardinality;
	if (cte_stats == nullptr)
		return stats;
	auto it = cte_stats->find(cte_ref.cte_index.index);
	if (it == cte_stats->end())
		return stats;

	const CteStatsEntry &entry = it->second;
	stats.stats_initialized = entry.stats.stats_initialized;
	stats.cardinality = entry.stats.cardinality > 0
		? entry.stats.cardinality
		: cte_ref.estimated_cardinality;
	stats.filter_strength = entry.stats.filter_strength;
	stats.min_delim_get_cardinality = entry.stats.min_delim_get_cardinality;
	stats.table_name = !cte_ref.cte_name.empty() ? cte_ref.cte_name : entry.stats.table_name;

	std::map<ColumnBindingKey, ColumnBindingKey> src_to_dst;
	for (size_t idx = 0; idx < entry.output_bindings.size(); ++idx)
	{
		const ColumnBinding &src_binding = entry.output_bindings[idx];
		const ColumnBindingKey src_key = MakeColumnBindingKey(src_binding);
		ColumnStats col = LookupColumnStats(entry.stats, src_binding);
		ColumnBinding dst_binding{cte_ref.table_index, ProjectionIndex{idx}};
		const ColumnBindingKey dst_key = MakeColumnBindingKey(dst_binding);
		src_to_dst.emplace(src_key, dst_key);
		src_to_dst.emplace(FindEquivRep(entry.stats.equiv_parent, src_key), dst_key);
		if (col.HasStats())
		{
			col.binding = dst_binding;
			if (idx < cte_ref.output_names.size() && !cte_ref.output_names[idx].empty())
				col.column_name = cte_ref.output_names[idx];
			stats.column_distinct_count.push_back(col.distinct);
			stats.column_names.push_back(col.column_name);
			stats.column_stats[dst_key] = col;
		}
		auto agg_it = entry.stats.aggregate_output_stats.find(src_key);
		if (agg_it != entry.stats.aggregate_output_stats.end())
			stats.aggregate_output_stats[dst_key] = agg_it->second;
	}
	stats_detail::RemapUniqueKeys(entry.stats, src_to_dst, stats.cardinality, stats.unique_keys);
	stats_detail::CapColumnDistinctCounts(stats);
	return stats;
}

RelationStats
RelationStatisticsHelper::ExtractGetStats(const LogicalGet &get) const
{
	RelationStats stats;
	stats.stats_initialized = true;
	stats.table_name = get.table_name;
	stats.cardinality = get.base_cardinality;

	auto apply_tablesample_stats = [&](RelationStats &target) {
		if (get.tablesample.method != TableSampleMethod::NONE)
		{
			if (get.tablesample.sample_percent <= 0.0)
			{
				target.cardinality = 0;
			}
			else
			{
				target.cardinality = std::max<size_t>(
					1,
					static_cast<size_t>(std::llround(
						static_cast<double>(target.cardinality) *
						(get.tablesample.sample_percent / 100.0))));
			}
		}
	};

	BaseRelationStats base_stats;
	if (provider_ != nullptr && provider_->PopulateGetStats(get, base_stats))
	{
		stats.cardinality = base_stats.cardinality;
		for (auto &[col_idx, col] : base_stats.column_stats)
		{
			(void) col_idx;
			stats.column_distinct_count.push_back(col.distinct);
			stats.column_names.push_back(col.column_name);
			stats.column_stats[MakeColumnBindingKey(col.binding)] = std::move(col);
		}
		for (const auto &cuk : base_stats.unique_keys)
		{
			UniqueKeyInfo uk;
			uk.domain_cardinality = cuk.domain_cardinality;
			uk.columns.reserve(cuk.columns.size());
			for (const auto &col_idx : cuk.columns)
				uk.columns.push_back(ColumnBindingKey{get.table_index.index, col_idx.index});
			stats_detail::AppendUniqueKeyDedup(stats.unique_keys, std::move(uk));
		}
		apply_tablesample_stats(stats);
		const size_t base_cardinality = stats.cardinality;
		if (!get.filters.empty())
		{
			stats.cardinality = EstimateFilterCardinality(stats, get.filters);
			stats.filter_strength = base_cardinality > 0
				? std::clamp(static_cast<double>(stats.cardinality) /
								 static_cast<double>(base_cardinality),
							 0.0,
							 1.0)
				: 1.0;
			ApplyFilterColumnStats(stats, get.filters);
		}
		return stats;
	}

	apply_tablesample_stats(stats);

	for (size_t idx = 0; idx < get.output_names.size(); ++idx)
	{
		ColumnStats col;
		col.binding = ColumnBinding{get.table_index, ProjectionIndex{idx}};
		col.base_cardinality = stats.cardinality;
		col.base_table_index = get.table_index.index;
		col.SetHasStats();
		col.table_name = get.table_name;
		col.column_name = get.output_names[idx];
		col.distinct.distinct_count =
			std::max<size_t>(1, stats.cardinality == 0 ? 1 : stats.cardinality);
		col.base_distinct_count = col.distinct.distinct_count;
		col.filtered_distinct_count = col.base_distinct_count;
		stats.column_distinct_count.push_back(col.distinct);
		stats.column_names.push_back(col.column_name);
		stats.column_stats[MakeColumnBindingKey(col.binding)] = std::move(col);
	}

	if (!get.filters.empty())
	{
		const size_t base_cardinality = stats.cardinality;
		stats.cardinality = EstimateFilterCardinality(stats, get.filters);
		stats.filter_strength = base_cardinality > 0
			? std::clamp(static_cast<double>(stats.cardinality) /
							 static_cast<double>(base_cardinality),
						 0.0,
						 1.0)
			: 1.0;
		ApplyFilterColumnStats(stats, get.filters);
		stats_detail::CapColumnDistinctCounts(stats);
	}

	return stats;
}

RelationStats
RelationStatisticsHelper::ExtractDelimGetStats(const LogicalDelimGet &delim_get) const
{
	RelationStats stats;
	stats.cardinality = std::max<size_t>(1, delim_get.estimated_cardinality);
	stats.stats_initialized = true;
	stats.min_delim_get_cardinality = stats.cardinality;
	stats.table_name = "delim_get";

	UniqueKeyInfo delim_uk;
	delim_uk.domain_cardinality = stats.cardinality;
	for (size_t i = 0; i < delim_get.correlated_columns.size(); ++i)
	{
		ColumnBinding binding{delim_get.table_index, ProjectionIndex{i}};
		const ColumnBindingKey key = MakeColumnBindingKey(binding);
		delim_uk.columns.push_back(key);
		DistinctCount distinct{stats.cardinality};
		stats.column_distinct_count.push_back(distinct);
		std::string column_name = i < delim_get.output_names.size()
			? delim_get.output_names[i]
			: "delim" + std::to_string(i + 1);
		stats.column_names.push_back(column_name);
		ColumnStats column;
		column.binding = binding;
		column.distinct = distinct;
		column.base_distinct_count = stats.cardinality;
		column.filtered_distinct_count = stats.cardinality;
		column.SetHasStats();
		column.table_name = "delim_get";
		column.column_name = column_name;
		stats.column_stats[key] = column;
	}
	if (!delim_uk.columns.empty())
		stats_detail::AppendUniqueKeyDedup(stats.unique_keys, std::move(delim_uk));

	return stats;
}

RelationStats
RelationStatisticsHelper::PropagateProjectionStats(const LogicalProjection &projection,
												   const RelationStats &input_stats) const
{
	RelationStats stats;
	stats.cardinality =
		(input_stats.stats_initialized || input_stats.cardinality > 0 ||
		 projection.estimated_cardinality == 0)
			? input_stats.cardinality
			: projection.estimated_cardinality;
	stats.filter_strength = input_stats.filter_strength;
	stats.stats_initialized = input_stats.stats_initialized;
	stats.min_delim_get_cardinality = input_stats.min_delim_get_cardinality;
	stats.table_name = input_stats.table_name;

	std::map<ColumnBindingKey, ColumnBindingKey> injective_src_to_dst;
	for (size_t idx = 0; idx < projection.expressions.size(); ++idx)
	{
		const auto &expression = projection.expressions[idx];
		const ColumnBinding output_binding{projection.table_index, ProjectionIndex{idx}};
		const ColumnBindingKey dst_key = MakeColumnBindingKey(output_binding);

		const Expression *unwrapped = core::UnwrapStatsCastExpression(expression.get());
		if (unwrapped != nullptr && unwrapped->type == ExpressionType::BOUND_COLUMN_REF)
		{
			const ColumnBinding src_binding =
				static_cast<const BoundColumnRefExpression *>(unwrapped)->binding;
			const ColumnBindingKey src_key = MakeColumnBindingKey(src_binding);
			injective_src_to_dst.emplace(src_key, dst_key);
			injective_src_to_dst.emplace(FindEquivRep(input_stats.equiv_parent, src_key), dst_key);

			auto column = LookupColumnStats(input_stats, src_binding);
			if (column.HasStats())
			{
				column.binding = output_binding;
				column.column_name =
					idx < projection.output_names.size() && !projection.output_names[idx].empty()
						? projection.output_names[idx]
						: column.column_name;
				stats.column_distinct_count.push_back(column.distinct);
				stats.column_names.push_back(column.column_name);
				stats.column_stats[dst_key] = column;
			}
			auto agg_it = input_stats.aggregate_output_stats.find(src_key);
			if (agg_it != input_stats.aggregate_output_stats.end())
				stats.aggregate_output_stats[dst_key] = agg_it->second;
			continue;
		}

		std::vector<ColumnBinding> bindings;
		CollectExpressionColumnRefs(expression.get(), bindings);
		if (bindings.size() == 1)
		{
			auto column = LookupColumnStats(input_stats, bindings[0]);
			if (column.HasStats())
			{
				column.binding = output_binding;
				column.column_name =
					idx < projection.output_names.size() && !projection.output_names[idx].empty()
						? projection.output_names[idx]
						: column.column_name;
				stats.column_distinct_count.push_back(column.distinct);
				stats.column_names.push_back(column.column_name);
				stats.column_stats[dst_key] = column;
			}
		}
		else if (bindings.size() >= 2)
		{
			std::set<ColumnBindingKey> uniq_refs;
			for (const auto &b : bindings)
				uniq_refs.insert(MakeColumnBindingKey(b));
			double expr_ndv = 1.0;
			bool any_stats = false;
			for (const auto &rk : uniq_refs)
			{
				auto ref_col = LookupColumnStats(
					input_stats,
					ColumnBinding{TableIndex{rk.table_index}, ProjectionIndex{rk.column_index}});
				if (ref_col.HasStats() && ref_col.distinct.distinct_count > 0)
				{
					expr_ndv *= static_cast<double>(ref_col.distinct.distinct_count);
					any_stats = true;
				}
			}
			const size_t cap = std::max<size_t>(1, stats.cardinality);
			const size_t est_ndv = any_stats ? stats_detail::ClampCardinality(expr_ndv, cap) : cap;
			ColumnStats synth;
			synth.binding = output_binding;
			synth.base_cardinality = stats.cardinality;
			synth.SetHasStats();
			synth.table_name = stats.table_name;
			synth.column_name = idx < projection.output_names.size()
				? projection.output_names[idx]
				: "";
			synth.distinct.distinct_count = est_ndv;
			synth.base_distinct_count = est_ndv;
			synth.filtered_distinct_count = est_ndv;
			stats.column_distinct_count.push_back(synth.distinct);
			stats.column_names.push_back(synth.column_name);
			stats.column_stats[dst_key] = std::move(synth);
		}
	}

	stats_detail::RemapUniqueKeys(input_stats, injective_src_to_dst, stats.cardinality, stats.unique_keys);
	return stats;
}

RelationStats
RelationStatisticsHelper::PropagateAggregateStats(const LogicalAggregate &aggregate,
												  const RelationStats &input_stats,
												  size_t delim_cap) const
{
	RelationStats stats;
	const size_t eff_delim_cap = delim_cap > 0 ? delim_cap : input_stats.min_delim_get_cardinality;
	if (input_stats.stats_initialized || input_stats.cardinality > 0)
	{
		if (aggregate.groups.empty())
		{
			stats.cardinality = 1;
		}
		else
		{
			stats.cardinality = EstimateDistinctCardinality(input_stats, aggregate.groups);
			if (eff_delim_cap > 0)
				stats.cardinality = std::min(stats.cardinality, eff_delim_cap);
		}
	}
	else
	{
		stats.cardinality = aggregate.estimated_cardinality;
	}
	stats.stats_initialized = input_stats.stats_initialized;
	stats.min_delim_get_cardinality = eff_delim_cap;
	stats.table_name = input_stats.table_name;
	const size_t input_cardinality = input_stats.cardinality;

	UniqueKeyInfo group_uk;
	double group_domain_scale = 1.0;
	for (size_t i = 0; i < aggregate.groups.size(); ++i)
	{
		const auto &group = aggregate.groups[i];
		const ColumnBinding output_binding{aggregate.group_index, ProjectionIndex{i}};
		const ColumnBindingKey out_key = MakeColumnBindingKey(output_binding);
		group_uk.columns.push_back(out_key);

		std::vector<ColumnBinding> bindings;
		CollectExpressionColumnRefs(group.get(), bindings);
		if (bindings.size() == 1)
		{
			auto column = LookupColumnStats(input_stats, bindings[0]);
			if (column.HasStats())
			{
				column.binding = output_binding;
				if (column.distinct.distinct_count > std::max<size_t>(1, stats.cardinality))
					column.distinct.distinct_count = std::max<size_t>(1, stats.cardinality);
				if (column.base_distinct_count > 0 && column.filtered_distinct_count > 0 &&
					column.filtered_distinct_count < column.base_distinct_count)
				{
					group_domain_scale *= static_cast<double>(column.base_distinct_count) /
										  static_cast<double>(column.filtered_distinct_count);
				}
				stats.column_distinct_count.push_back(column.distinct);
				stats.column_names.push_back(column.column_name);
				stats.column_stats[out_key] = column;
				continue;
			}
		}

		const size_t fallback_ndv = std::max<size_t>(1, stats.cardinality);
		ColumnStats synth;
		synth.binding = output_binding;
		synth.base_cardinality = stats.cardinality;
		synth.SetHasStats();
		synth.table_name = "agg_group";
		synth.column_name = i < aggregate.group_names.size() ? aggregate.group_names[i] : "";
		synth.distinct.distinct_count = fallback_ndv;
		synth.base_distinct_count = fallback_ndv;
		synth.filtered_distinct_count = fallback_ndv;
		stats.column_distinct_count.push_back(synth.distinct);
		stats.column_names.push_back(synth.column_name);
		stats.column_stats[out_key] = std::move(synth);
	}

	if (!group_uk.columns.empty())
	{
		group_uk.domain_cardinality = stats_detail::ClampCardinality(
			static_cast<double>(std::max<size_t>(1, stats.cardinality)) * group_domain_scale, 0);
		stats_detail::AppendUniqueKeyDedup(stats.unique_keys, std::move(group_uk));
	}

	for (size_t i = 0; i < aggregate.expressions.size(); ++i)
	{
		const auto *expression = aggregate.expressions[i].get();
		if (!expression || expression->type != ExpressionType::BOUND_AGGREGATE)
			continue;

		const auto *agg_expr = static_cast<const BoundAggregateExpression *>(expression);
		ColumnBinding binding{aggregate.aggregate_index, ProjectionIndex{i}};
		ColumnStats column;
		column.binding = binding;
		column.base_cardinality = stats.cardinality;
		column.SetHasStats();
		column.table_name = "agg";
		column.column_name = i < aggregate.aggregate_names.size()
			? aggregate.aggregate_names[i]
			: agg_expr->function_name;
		column.distinct.distinct_count =
			std::max<size_t>(1, stats.cardinality == 0 ? 1 : stats.cardinality);
		column.base_distinct_count = column.distinct.distinct_count;
		column.filtered_distinct_count = column.distinct.distinct_count;
		stats.column_distinct_count.push_back(column.distinct);
		stats.column_names.push_back(column.column_name);
		stats.column_stats[MakeColumnBindingKey(binding)] = column;

		AggregateOutputStats output_stats;
		if (agg_expr->function_name == "count")
		{
			output_stats.kind = agg_expr->children.empty()
				? AggregateOutputKind::COUNT_STAR
				: (agg_expr->is_distinct
					? AggregateOutputKind::COUNT_DISTINCT
					: AggregateOutputKind::COUNT_EXPR);
		}
		else
		{
			output_stats.kind = AggregateOutputKind::OTHER;
		}
		output_stats.input_cardinality = input_cardinality;
		output_stats.group_cardinality = stats.cardinality;
		output_stats.effective_input_cardinality = input_cardinality;
		if (output_stats.IsCountDistinct())
		{
			output_stats.effective_input_cardinality =
				EstimateDistinctCardinality(input_stats, agg_expr->children);
		}
		else if (output_stats.kind == AggregateOutputKind::COUNT_EXPR)
		{
			size_t effective = input_cardinality;
			for (const auto &child : agg_expr->children)
			{
				std::vector<ColumnBinding> bindings;
				CollectExpressionColumnRefs(child.get(), bindings);
				if (bindings.size() == 1)
				{
					auto child_column = LookupColumnStats(input_stats, bindings[0]);
					if (child_column.HasStats())
					{
						double non_null =
							static_cast<double>(effective) * (1.0 - child_column.null_fraction);
						effective = stats_detail::ClampCardinality(non_null, input_cardinality);
					}
				}
			}
			output_stats.effective_input_cardinality = effective;
		}
		stats.aggregate_output_stats[MakeColumnBindingKey(binding)] = output_stats;
	}

	return stats;
}

RelationStats
RelationStatisticsHelper::PropagateDistinctStats(const LogicalDistinct &distinct,
												 const RelationStats &input_stats) const
{
	RelationStats stats = input_stats;
	stats.cardinality = EstimateDistinctCardinality(input_stats, distinct.expressions);
	if (!distinct.expressions.empty())
	{
		UniqueKeyInfo distinct_uk;
		bool all_simple_cols = true;
		for (const auto &expr : distinct.expressions)
		{
			const Expression *unwrapped = core::UnwrapStatsCastExpression(expr.get());
			if (!unwrapped || unwrapped->type != ExpressionType::BOUND_COLUMN_REF)
			{
				all_simple_cols = false;
				break;
			}
			distinct_uk.columns.push_back(MakeColumnBindingKey(
				static_cast<const BoundColumnRefExpression *>(unwrapped)->binding));
		}
		if (all_simple_cols && !distinct_uk.columns.empty())
		{
			distinct_uk.domain_cardinality = std::max<size_t>(1, stats.cardinality);
			stats_detail::AppendUniqueKeyDedup(stats.unique_keys, std::move(distinct_uk));
		}
	}
	stats_detail::CapColumnDistinctCounts(stats);
	return stats;
}

RelationStats
RelationStatisticsHelper::PropagateFilterStats(const LogicalFilter &filter,
											   const RelationStats &input_stats) const
{
	RelationStats stats = input_stats;
	stats.cardinality = EstimateFilterCardinality(input_stats, filter.expressions);
	if (input_stats.cardinality > 0)
	{
		stats.filter_strength *= static_cast<double>(stats.cardinality) /
								 static_cast<double>(input_stats.cardinality);
	}
	ApplyFilterColumnStats(stats, filter.expressions);
	stats_detail::CapColumnDistinctCounts(stats);
	return stats;
}

RelationStats
RelationStatisticsHelper::PropagateLimitStats(const LogicalLimit &limit,
											  const RelationStats &input_stats) const
{
	RelationStats stats = input_stats;
	stats.cardinality =
		EstimateLimitCardinality(input_stats, limit.limit_count.get(), limit.limit_offset.get());
	return stats;
}

RelationStats
RelationStatisticsHelper::PropagateUnaryStats(const LogicalOperator &op,
											  const RelationStats &input_stats) const
{
	RelationStats stats = input_stats;
	if (op.type == LogicalOperatorType::LOGICAL_EXPAND_ROWS)
		stats.unique_keys.clear();
	if (!stats.stats_initialized && stats.cardinality == 0 && op.estimated_cardinality > 0)
		stats.cardinality = op.estimated_cardinality;
	return stats;
}

size_t
RelationStatisticsHelper::EstimateBinaryJoinCardinality(const LogicalOperator &op,
														const RelationStats &left_stats,
														const RelationStats &right_stats) const
{
	if (op.type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT)
		return SaturatingCardinalityMul(left_stats.cardinality, right_stats.cardinality);

	if (op.type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
		op.type != LogicalOperatorType::LOGICAL_DEPENDENT_JOIN &&
		op.type != LogicalOperatorType::LOGICAL_DELIM_JOIN)
	{
		return op.estimated_cardinality;
	}

	const auto &join = static_cast<const LogicalComparisonJoin &>(op);
	std::vector<Expression *> conditions;
	conditions.reserve(join.conditions.size());
	for (const auto &condition : join.conditions)
		conditions.push_back(condition.get());

	if (join.dependent || join.join_type != JOIN_INNER)
	{
		size_t estimated_cardinality = left_stats.cardinality;
		if (join.join_type == JOIN_MARK)
		{
			estimated_cardinality = left_stats.cardinality;
		}
		else if (IsSemiOrAntiJoinType(join.join_type))
		{
			estimated_cardinality = EstimateSemiOrAntiJoinCardinality(
				left_stats, right_stats, conditions, join.join_type == JOIN_ANTI);
		}
		if (join.join_type == JOIN_LEFT)
			estimated_cardinality = std::max(estimated_cardinality, left_stats.cardinality);
		else if (join.join_type == JOIN_RIGHT)
			estimated_cardinality = std::max(estimated_cardinality, right_stats.cardinality);
		else if (join.join_type == JOIN_FULL)
		{
			estimated_cardinality =
				std::max({estimated_cardinality, left_stats.cardinality, right_stats.cardinality});
		}
		return estimated_cardinality;
	}

	return EstimateJoinCardinality(left_stats, right_stats, conditions);
}

void
RelationStatisticsHelper::PropagateOuterCardinalityToDelimGets(LogicalOperator &join_op) const
{
	if (join_op.children.size() != 2 || !join_op.children[0] || !join_op.children[1])
		return;
	if (join_op.type != LogicalOperatorType::LOGICAL_DELIM_JOIN &&
		!((join_op.type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
		   join_op.type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN) &&
		  static_cast<const LogicalComparisonJoin &>(join_op).join_type == JOIN_SINGLE))
	{
		return;
	}
	RelationStats left_stats = Extract(*join_op.children[0]);
	stats_detail::CapDelimGetCardinality(join_op.children[1].get(), left_stats.cardinality);
}

void
RelationStatisticsHelper::RecomputeBinaryOperatorCardinality(LogicalOperator &op,
															 bool cap_delim_rhs) const
{
	if (op.children.size() != 2 || !op.children[0] || !op.children[1])
		return;

	RelationStats left_stats = Extract(*op.children[0]);
	if (cap_delim_rhs &&
		(op.type == LogicalOperatorType::LOGICAL_DELIM_JOIN ||
		 ((op.type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
		   op.type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN) &&
		  static_cast<const LogicalComparisonJoin &>(op).join_type == JOIN_SINGLE)))
	{
		stats_detail::CapDelimGetCardinality(op.children[1].get(), left_stats.cardinality);
	}
	RelationStats right_stats = Extract(*op.children[1]);
	op.estimated_cardinality = EstimateBinaryJoinCardinality(op, left_stats, right_stats);
}

void
RelationStatisticsHelper::RecomputeUnaryOperatorCardinality(LogicalOperator &op) const
{
	if (op.children.size() != 1 || !op.children[0])
		return;

	switch (op.type)
	{
		case LogicalOperatorType::LOGICAL_FILTER: {
			const auto &filter = static_cast<const LogicalFilter &>(op);
			op.estimated_cardinality =
				EstimateFilterCardinality(Extract(*op.children[0]), filter.expressions);
			return;
		}
		case LogicalOperatorType::LOGICAL_PROJECTION:
		case LogicalOperatorType::LOGICAL_ORDER:
		case LogicalOperatorType::LOGICAL_WINDOW:
		case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
			op.estimated_cardinality = op.children[0]->estimated_cardinality;
			return;
		case LogicalOperatorType::LOGICAL_LIMIT: {
			const auto &limit = static_cast<const LogicalLimit &>(op);
			op.estimated_cardinality = EstimateLimitCardinality(
				Extract(*op.children[0]), limit.limit_count.get(), limit.limit_offset.get());
			return;
		}
		case LogicalOperatorType::LOGICAL_DISTINCT: {
			const auto &distinct = static_cast<const LogicalDistinct &>(op);
			op.estimated_cardinality =
				EstimateDistinctCardinality(Extract(*op.children[0]), distinct.expressions);
			return;
		}
		case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
			const auto &aggregate = static_cast<const LogicalAggregate &>(op);
			RelationStats input_stats = Extract(*op.children[0]);
			if (aggregate.groups.empty())
			{
				op.estimated_cardinality = 1;
				return;
			}
			op.estimated_cardinality = EstimateDistinctCardinality(input_stats, aggregate.groups);
			const size_t delim_upper_bound = input_stats.min_delim_get_cardinality > 0
				? input_stats.min_delim_get_cardinality
				: FindMinDelimGetCardFallback(op.children[0].get());
			if (delim_upper_bound > 0)
				op.estimated_cardinality = std::min(op.estimated_cardinality, delim_upper_bound);
			return;
		}
		default:
			return;
	}
}

RelationStats
RelationStatisticsHelper::PropagateJoinStats(const LogicalOperator &op,
											 const RelationStats &left_stats,
											 const RelationStats &right_stats) const
{
	const size_t join_cardinality = op.estimated_cardinality > 0
		? op.estimated_cardinality
		: EstimateBinaryJoinCardinality(op, left_stats, right_stats);
	RelationStats stats =
		CombineReorderableStats(left_stats, right_stats, join_cardinality);
	if (op.type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
		op.type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
		op.type == LogicalOperatorType::LOGICAL_DELIM_JOIN)
	{
		const auto &join = static_cast<const LogicalComparisonJoin &>(op);
		std::vector<Expression *> cond_ptrs;
		cond_ptrs.reserve(join.conditions.size());
		for (const auto &c : join.conditions)
			cond_ptrs.push_back(c.get());
		ApplyJoinStatsPropagation(stats,
								  left_stats,
								  right_stats,
								  cond_ptrs,
								  join.dependent ? -1 : join.join_type);
	}
	return stats;
}

RelationStats
RelationStatisticsHelper::Extract(const LogicalOperator &op) const
{
	CteStatsMap cte_stats;
	return ExtractImpl(op, cte_stats);
}

RelationStats
RelationStatisticsHelper::ExtractImpl(const LogicalOperator &op, CteStatsMap &cte_stats) const
{
	switch (op.type)
	{
		case LogicalOperatorType::LOGICAL_GET:
		case LogicalOperatorType::LOGICAL_DUMMY:
		case LogicalOperatorType::LOGICAL_VALUES:
		case LogicalOperatorType::LOGICAL_DELIM_GET:
		case LogicalOperatorType::LOGICAL_CTE_REF:
			return ExtractLeafStats(op, &cte_stats);
		case LogicalOperatorType::LOGICAL_PROJECTION: {
			const auto &proj = static_cast<const LogicalProjection &>(op);
			RelationStats input = proj.children.empty() || !proj.children[0]
				? RelationStats{}
				: ExtractImpl(*proj.children[0], cte_stats);
			return PropagateProjectionStats(proj, input);
		}
		case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
			const auto &agg = static_cast<const LogicalAggregate &>(op);
			RelationStats input = agg.children.empty() || !agg.children[0]
				? RelationStats{}
				: ExtractImpl(*agg.children[0], cte_stats);
			const size_t delim_cap = input.min_delim_get_cardinality > 0
				? input.min_delim_get_cardinality
				: (agg.children.empty() ? 0 : FindMinDelimGetCardFallback(agg.children[0].get()));
			return PropagateAggregateStats(agg, input, delim_cap);
		}
		case LogicalOperatorType::LOGICAL_FILTER: {
			const auto &flt = static_cast<const LogicalFilter &>(op);
			RelationStats input = flt.children.empty() || !flt.children[0]
				? RelationStats{}
				: ExtractImpl(*flt.children[0], cte_stats);
			return PropagateFilterStats(flt, input);
		}
		case LogicalOperatorType::LOGICAL_DISTINCT: {
			const auto &dist = static_cast<const LogicalDistinct &>(op);
			RelationStats input = dist.children.empty() || !dist.children[0]
				? RelationStats{}
				: ExtractImpl(*dist.children[0], cte_stats);
			return PropagateDistinctStats(dist, input);
		}
		case LogicalOperatorType::LOGICAL_LIMIT: {
			const auto &lim = static_cast<const LogicalLimit &>(op);
			RelationStats input = lim.children.empty() || !lim.children[0]
				? RelationStats{}
				: ExtractImpl(*lim.children[0], cte_stats);
			return PropagateLimitStats(lim, input);
		}
		case LogicalOperatorType::LOGICAL_SET_OPERATION: {
			const auto &setop = static_cast<const LogicalSetOperation &>(op);
			RelationStats stats = op.children.empty() || !op.children[0]
				? RelationStats{}
				: ExtractImpl(*op.children[0], cte_stats);
			size_t total_card = stats.cardinality;
			for (size_t i = 1; i < op.children.size(); ++i)
			{
				if (op.children[i])
				{
					RelationStats branch_stats = ExtractImpl(*op.children[i], cte_stats);
					stats.min_delim_get_cardinality = stats_detail::MergeMinDelimCard(
						stats.min_delim_get_cardinality,
						branch_stats.min_delim_get_cardinality > 0
							? branch_stats.min_delim_get_cardinality
							: FindMinDelimGetCardFallback(op.children[i].get()));
					if (setop.setop_type == SetOperationType::UNION)
						total_card = SaturatingCardinalityAdd(total_card, branch_stats.cardinality);
				}
			}
			stats.cardinality = op.estimated_cardinality > 0
				? op.estimated_cardinality
				: total_card;
			stats.unique_keys.clear();
			return stats;
		}
		case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE: {
			if (op.children.size() == 2 && op.children[0] && op.children[1])
			{
				const auto &cte = static_cast<const LogicalMaterializedCTE &>(op);
				RelationStats producer_stats = ExtractImpl(*op.children[0], cte_stats);
				ScopedCteStatsEntry cte_guard(
					cte_stats, cte.table_index.index, std::move(producer_stats), cte.output_bindings);
				return ExtractImpl(*op.children[1], cte_stats);
			}
			if (op.children.size() == 2 && op.children[1])
				return ExtractImpl(*op.children[1], cte_stats);
			RelationStats stats;
			stats.cardinality = op.estimated_cardinality;
			return stats;
		}
		case LogicalOperatorType::LOGICAL_RECURSIVE_CTE: {
			if (op.children.size() == 3 && op.children[0] && op.children[2])
			{
				const auto &rec = static_cast<const LogicalRecursiveCTE &>(op);
				RelationStats producer_stats = ExtractImpl(*op.children[0], cte_stats);
				producer_stats.cardinality = std::max<size_t>(
					1,
					SaturatingCardinalityMul(std::max<size_t>(1, producer_stats.cardinality), 4));
				producer_stats.unique_keys.clear();
				ScopedCteStatsEntry cte_guard(
					cte_stats, rec.table_index.index, std::move(producer_stats), rec.output_bindings);
				return ExtractImpl(*op.children[2], cte_stats);
			}
			if (op.children.size() == 3 && op.children[2])
				return ExtractImpl(*op.children[2], cte_stats);
			RelationStats stats;
			stats.cardinality = op.estimated_cardinality;
			return stats;
		}
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
		case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
		case LogicalOperatorType::LOGICAL_DELIM_JOIN:
		case LogicalOperatorType::LOGICAL_CROSS_PRODUCT: {
			if (op.children.size() != 2 || !op.children[0] || !op.children[1])
			{
				RelationStats stats;
				stats.cardinality = op.estimated_cardinality;
				return stats;
			}
			auto left_stats = ExtractImpl(*op.children[0], cte_stats);
			auto right_stats = ExtractImpl(*op.children[1], cte_stats);
			return PropagateJoinStats(op, left_stats, right_stats);
		}
		default: {
			if (op.children.empty() || !op.children[0])
			{
				RelationStats stats;
				stats.cardinality = op.estimated_cardinality;
				return stats;
			}
			return PropagateUnaryStats(op, ExtractImpl(*op.children[0], cte_stats));
		}
	}
}

}  // namespace yaap
