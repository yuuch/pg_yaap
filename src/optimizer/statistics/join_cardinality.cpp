#include "optimizer/statistics/statistics_internal.hpp"

#include "optimizer/analysis/binding_analysis.hpp"
#include "optimizer/analysis/expression_identity.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <set>
#include <utility>

namespace yaap {

namespace {

using core::UnwrapStatsCastExpression;

void
MergeColumnStats(RelationStats &target, const RelationStats &source)
{
	target.column_distinct_count.insert(target.column_distinct_count.end(),
										source.column_distinct_count.begin(),
										source.column_distinct_count.end());
	target.column_names.insert(target.column_names.end(),
							   source.column_names.begin(),
							   source.column_names.end());
	for (const auto &entry : source.column_stats)
		target.column_stats[entry.first] = entry.second;
	for (const auto &entry : source.aggregate_output_stats)
		target.aggregate_output_stats[entry.first] = entry.second;
	for (const auto &entry : source.equiv_parent)
		::yaap::UnionEquiv(target.equiv_parent, entry.first, entry.second);
}

struct ExprAndColRootKey {
	const Expression *expr = nullptr;
	ColumnBindingKey col_root{};
};

struct ExprAndColRootHash {
	size_t operator()(const ExprAndColRootKey &k) const noexcept
	{
		size_t h = ExprPtrHash{}(k.expr);
		h ^= (k.col_root.table_index * 0x9e3779b97f4a7c15ULL) + (h << 6) + (h >> 2);
		h ^= (k.col_root.column_index * 0x517cc1b727220a95ULL) + (h << 6) + (h >> 2);
		return h;
	}
};

struct ExprAndColRootEqual {
	bool operator()(const ExprAndColRootKey &a, const ExprAndColRootKey &b) const
	{
		return a.col_root == b.col_root && ExpressionsSemanticallyEqual(a.expr, b.expr);
	}
};

}  // namespace

void
RelationStatisticsHelper::UnionEquiv(RelationStats &stats,
									 ColumnBindingKey a,
									 ColumnBindingKey b)
{
	::yaap::UnionEquiv(stats.equiv_parent, a, b);
}

double
RelationStatisticsHelper::EstimateKeyJoinDivisor(const ColumnStats &left_column,
												 const RelationStats &left_stats,
												 const ColumnStats &right_column,
												 const RelationStats &right_stats)
{
	const size_t base_div_sz = std::max(left_column.distinct.distinct_count,
										right_column.distinct.distinct_count);
	const double base_div = static_cast<double>(std::max<size_t>(1, base_div_sz));
	if (left_column.distinct.distinct_count == 0 ||
		right_column.distinct.distinct_count == 0 ||
		left_column.distinct.distinct_count == right_column.distinct.distinct_count)
	{
		return base_div;
	}

	const bool left_is_pk =
		left_column.distinct.distinct_count > right_column.distinct.distinct_count;
	const ColumnStats &pk_col = left_is_pk ? left_column : right_column;
	const ColumnStats &fk_col = left_is_pk ? right_column : left_column;
	const RelationStats &pk_stats = left_is_pk ? left_stats : right_stats;

	if (!pk_col.HasScalarBounds() || !fk_col.HasScalarBounds())
		return base_div;
	const double pk_span = pk_col.scalar_max - pk_col.scalar_min;
	if (pk_span <= 0.0)
		return base_div;
	const double overlap_min = std::max(pk_col.scalar_min, fk_col.scalar_min);
	const double overlap_max = std::min(pk_col.scalar_max, fk_col.scalar_max);
	if (overlap_max < overlap_min)
		return base_div;
	const double overlap_frac = (overlap_max - overlap_min) / pk_span;
	if (overlap_frac >= 0.5)
		return base_div;
	const double scaled_pk = static_cast<double>(pk_col.distinct.distinct_count) * overlap_frac;
	const double fk_ndv = static_cast<double>(fk_col.distinct.distinct_count);
	const double pk_card = static_cast<double>(pk_stats.cardinality);
	const double effective = std::max({scaled_pk, fk_ndv, pk_card});
	return std::max(1.0, std::min(base_div, effective));
}

double
RelationStatisticsHelper::EstimateCompositeJoinDivisor(const std::vector<JoinKeyStats> &keys,
													   size_t left_fallback_card,
													   size_t right_fallback_card)
{
	if (keys.empty())
		return 1.0;

	std::vector<double> key_ndvs;
	key_ndvs.reserve(keys.size());
	std::map<size_t, size_t> left_caps;
	std::map<size_t, size_t> right_caps;
	for (const auto &k : keys)
	{
		if (k.left_distinct == 0 || k.right_distinct == 0)
			continue;
		const double base_div = static_cast<double>(std::max(k.left_distinct, k.right_distinct));
		double div = k.effective_divisor > 0.0 ? k.effective_divisor : base_div;
		if (div >= base_div)
		{
			size_t eff_ndv = std::max(k.left_distinct, k.right_distinct);
			if (k.left_base_distinct > 0 && k.right_base_distinct > 0)
			{
				const bool left_is_min = (k.left_base_distinct <= k.right_base_distinct);
				const size_t min_base = left_is_min ? k.left_base_distinct : k.right_base_distinct;
				const size_t max_base = left_is_min ? k.right_base_distinct : k.left_base_distinct;
				const size_t min_sample_rows = left_is_min ? k.left_sample_rows : k.right_sample_rows;
				const bool min_saturated = (min_sample_rows > 0 && min_base > min_sample_rows);
				const size_t ref_base = min_saturated ? max_base : min_base;
				eff_ndv = std::max(eff_ndv, ref_base);
			}
			if (k.right_base_distinct > k.right_distinct && eff_ndv == k.right_distinct)
			{
				const size_t max_scaled = static_cast<size_t>(std::ceil(
					static_cast<double>(k.right_distinct) / DEFAULT_SELECTIVITY));
				eff_ndv = std::min(k.right_base_distinct, std::max(eff_ndv, max_scaled));
			}
			else if (k.left_base_distinct > k.left_distinct && eff_ndv == k.left_distinct)
			{
				const size_t max_scaled = static_cast<size_t>(std::ceil(
					static_cast<double>(k.left_distinct) / DEFAULT_SELECTIVITY));
				eff_ndv = std::min(k.left_base_distinct, std::max(eff_ndv, max_scaled));
			}
			div = std::max(div, static_cast<double>(eff_ndv));
		}
		key_ndvs.push_back(std::max(1.0, div));
		if (k.left_base_cardinality > 0)
		{
			auto &cur = left_caps[k.left_table_index];
			cur = std::max(cur, k.left_base_cardinality);
		}
		if (k.right_base_cardinality > 0)
		{
			auto &cur = right_caps[k.right_table_index];
			cur = std::max(cur, k.right_base_cardinality);
		}
	}

	if (key_ndvs.empty())
		return 1.0;
	if (key_ndvs.size() == 1)
		return std::max(1.0, key_ndvs[0]);

	std::sort(key_ndvs.begin(), key_ndvs.end(), std::greater<double>());
	double raw = std::max(1.0, key_ndvs[0]);
	double exponent = 0.5;
	for (size_t i = 1; i < key_ndvs.size(); ++i)
	{
		raw *= std::pow(std::max(1.0, key_ndvs[i]), exponent);
		exponent *= 0.5;
	}

	constexpr double kMaxCapProduct = 1e18;
	auto product_cap = [&](const std::map<size_t, size_t> &table_caps, size_t fallback) -> double {
		if (table_caps.empty())
			return static_cast<double>(fallback);
		double prod = 1.0;
		for (const auto &entry : table_caps)
		{
			if (entry.second == 0)
				continue;
			const double val = static_cast<double>(entry.second);
			if (prod > kMaxCapProduct / val)
				return kMaxCapProduct;
			prod *= val;
		}
		return prod;
	};

	const double left_cap = product_cap(left_caps, left_fallback_card);
	const double right_cap = product_cap(right_caps, right_fallback_card);
	double cap = 0.0;
	if (left_cap > 0.0 && right_cap > 0.0)
		cap = std::min(left_cap, right_cap);
	else
		cap = std::max(left_cap, right_cap);
	if (cap <= 0.0)
		return raw;
	return std::max(key_ndvs[0], std::min(raw, cap));
}

size_t
RelationStatisticsHelper::EstimatePreJoinGroupCount(
	size_t input_cardinality,
	const ColumnStats &agg_key_stats,
	const ColumnStats &joined_domain_key_stats) noexcept
{
	size_t est_groups = input_cardinality;
	if (agg_key_stats.HasStats() && agg_key_stats.distinct.distinct_count > 0)
		est_groups = std::min(input_cardinality, agg_key_stats.distinct.distinct_count);

	/* Sample-based catalog NDV estimators saturate when distinct counts exceed
	 * the sampled row count on large foreign-key tables. Estimate expected
	 * distinct groups via Cardenas occupancy D * (1 - exp(-m / D)) against the
	 * joined domain's NDV, scaled by any direct filter selectivity on the key. */
	if (agg_key_stats.HasStats() && joined_domain_key_stats.HasStats() &&
		agg_key_stats.distinct.distinct_count > 1 &&
		agg_key_stats.IsSampleNdvSaturated() &&
		joined_domain_key_stats.base_distinct_count > agg_key_stats.base_distinct_count)
	{
		double d_eff = static_cast<double>(joined_domain_key_stats.base_distinct_count);
		if (agg_key_stats.filtered_distinct_count > 0 &&
			agg_key_stats.filtered_distinct_count < agg_key_stats.base_distinct_count)
		{
			d_eff *= static_cast<double>(agg_key_stats.filtered_distinct_count) /
					 static_cast<double>(agg_key_stats.base_distinct_count);
		}
		d_eff = std::max(1.0, d_eff);
		const double m = static_cast<double>(input_cardinality);
		const double expected = d_eff * (-std::expm1(-m / d_eff));
		const size_t ref_groups = static_cast<size_t>(std::ceil(std::max(1.0, expected)));
		est_groups = std::min(input_cardinality, std::max(est_groups, ref_groups));
	}
	return est_groups;
}

size_t
RelationStatisticsHelper::EstimateJoinCardinality(
	const RelationStats &left_stats,
	const RelationStats &right_stats,
	const std::vector<Expression *> &join_conditions) const
{
	if (left_stats.cardinality == 0 || right_stats.cardinality == 0)
		return 0;

	std::vector<Expression *> flat_conditions;
	flat_conditions.reserve(join_conditions.size());
	for (auto *cond : join_conditions)
		stats_detail::FlattenAndConditions(cond, flat_conditions);

	auto refs_strictly_in_side = [&](Expression *expr,
									 const RelationStats &target_side,
									 const RelationStats &other_side,
									 std::vector<ColumnBinding> &out_refs) -> bool {
		out_refs.clear();
		CollectExpressionColumnRefs(expr, out_refs);
		if (out_refs.empty())
			return false;
		for (const auto &b : out_refs)
		{
			const ColumnBindingKey k = MakeColumnBindingKey(b);
			if (target_side.column_stats.find(k) == target_side.column_stats.end() ||
				other_side.column_stats.find(k) != other_side.column_stats.end())
			{
				return false;
			}
		}
		return true;
	};

	struct EqualityItem {
		JoinKeyStats key_stats{};
		double single_divisor = 1.0;
		bool has_left_root = false;
		ColumnBindingKey left_root{};
		ColumnBindingKey left_key{};
		bool has_right_root = false;
		ColumnBindingKey right_root{};
		ColumnBindingKey right_key{};
		bool is_col_col = false;
	};

	std::vector<EqualityItem> eq_items;
	std::vector<JoinKeyStats> join_key_stats;
	auto cut_equiv = left_stats.equiv_parent;
	for (const auto &kv : right_stats.equiv_parent)
		::yaap::UnionEquiv(cut_equiv, kv.first, kv.second);

	std::unordered_set<ExprAndColRootKey, ExprAndColRootHash, ExprAndColRootEqual>
		seen_left_expr_right_col;
	std::unordered_set<ExprAndColRootKey, ExprAndColRootHash, ExprAndColRootEqual>
		seen_right_expr_left_col;

	size_t non_equi_count = 0;
	size_t generic_equi_count = 0;

	for (auto *condition : flat_conditions)
	{
		if (!condition)
			continue;
		ColumnBinding left_binding{};
		ColumnBinding right_binding{};
		if (TryExtractEqualityColumns(condition, left_binding, right_binding))
		{
			auto actual_left_binding = left_binding;
			auto actual_right_binding = right_binding;
			auto left_column = LookupColumnStats(left_stats, actual_left_binding);
			auto right_column = LookupColumnStats(right_stats, actual_right_binding);
			if (!left_column.HasStats() || !right_column.HasStats())
			{
				std::swap(actual_left_binding, actual_right_binding);
				left_column = LookupColumnStats(left_stats, actual_left_binding);
				right_column = LookupColumnStats(right_stats, actual_right_binding);
			}

			const ColumnBindingKey l_key = MakeColumnBindingKey(actual_left_binding);
			const ColumnBindingKey r_key = MakeColumnBindingKey(actual_right_binding);
			if (!::yaap::UnionEquiv(cut_equiv, l_key, r_key))
				continue;

			if (left_column.HasStats() && right_column.HasStats() &&
				left_column.distinct.distinct_count > 0 && right_column.distinct.distinct_count > 0)
			{
				const double eff_div =
					EstimateKeyJoinDivisor(left_column, left_stats, right_column, right_stats);
				const size_t left_tid = left_column.base_table_index != SIZE_MAX
					? left_column.base_table_index
					: actual_left_binding.table_index.index;
				const size_t right_tid = right_column.base_table_index != SIZE_MAX
					? right_column.base_table_index
					: actual_right_binding.table_index.index;
				JoinKeyStats jks{
					left_column.distinct.distinct_count,
					right_column.distinct.distinct_count,
					left_column.base_cardinality,
					right_column.base_cardinality,
					left_tid,
					right_tid,
					eff_div,
					left_column.base_distinct_count,
					right_column.base_distinct_count,
					left_column.stats_sample_rows,
					right_column.stats_sample_rows};
				const double single_div = EstimateCompositeJoinDivisor(
					{jks}, left_stats.cardinality, right_stats.cardinality);
				join_key_stats.push_back(jks);

				EqualityItem item;
				item.key_stats = jks;
				item.single_divisor = std::max(1.0, single_div);
				item.has_left_root = true;
				item.left_root = FindEquivRep(left_stats.equiv_parent, l_key);
				item.left_key = l_key;
				item.has_right_root = true;
				item.right_root = FindEquivRep(right_stats.equiv_parent, r_key);
				item.right_key = r_key;
				item.is_col_col = true;
				eq_items.push_back(item);
			}
			else
			{
				generic_equi_count++;
			}
			continue;
		}

		if (condition->type == ExpressionType::BOUND_FUNCTION)
		{
			auto *fn = static_cast<BoundFunctionExpression *>(condition);
			if (fn->function_name == "=" && fn->children.size() == 2)
			{
				Expression *u0 = UnwrapStatsCastExpression(fn->children[0].get());
				Expression *u1 = UnwrapStatsCastExpression(fn->children[1].get());

				auto try_one_sided = [&](Expression *col_side,
										 Expression *expr_side,
										 bool col_on_right) -> bool {
					if (!col_side || !expr_side || col_side->type != ExpressionType::BOUND_COLUMN_REF)
						return false;
					const ColumnBinding col_binding =
						static_cast<BoundColumnRefExpression *>(col_side)->binding;
					const RelationStats &col_rel = col_on_right ? right_stats : left_stats;
					const RelationStats &expr_rel = col_on_right ? left_stats : right_stats;
					const ColumnStats col_stats = LookupColumnStats(col_rel, col_binding);
					if (!col_stats.HasStats())
						return false;
					std::vector<ColumnBinding> expr_refs;
					if (!refs_strictly_in_side(expr_side, expr_rel, col_rel, expr_refs))
						return false;
					const ColumnBindingKey col_key = MakeColumnBindingKey(col_binding);
					const ColumnBindingKey col_root = FindEquivRep(col_rel.equiv_parent, col_key);
					auto &seen_set =
						col_on_right ? seen_left_expr_right_col : seen_right_expr_left_col;
					if (!seen_set.insert(ExprAndColRootKey{expr_side, col_root}).second)
						return true;

					const size_t dom_ndv = std::max(
						{size_t{1}, col_stats.base_distinct_count, col_stats.distinct.distinct_count});
					const size_t col_tid = col_stats.base_table_index != SIZE_MAX
						? col_stats.base_table_index
						: col_binding.table_index.index;
					const size_t expr_first_tid = expr_refs.front().table_index.index;

					JoinKeyStats jks{};
					jks.left_distinct = dom_ndv;
					jks.right_distinct = dom_ndv;
					jks.left_base_cardinality =
						col_on_right ? left_stats.cardinality : col_stats.base_cardinality;
					jks.right_base_cardinality =
						col_on_right ? col_stats.base_cardinality : right_stats.cardinality;
					jks.left_table_index = col_on_right ? expr_first_tid : col_tid;
					jks.right_table_index = col_on_right ? col_tid : expr_first_tid;
					jks.effective_divisor = static_cast<double>(dom_ndv);
					jks.left_base_distinct = dom_ndv;
					jks.right_base_distinct = dom_ndv;
					join_key_stats.push_back(jks);

					EqualityItem item;
					item.key_stats = jks;
					item.single_divisor = static_cast<double>(dom_ndv);
					if (col_on_right)
					{
						item.has_right_root = true;
						item.right_root = col_root;
						item.right_key = col_key;
					}
					else
					{
						item.has_left_root = true;
						item.left_root = col_root;
						item.left_key = col_key;
					}
					item.is_col_col = false;
					eq_items.push_back(item);
					return true;
				};

				const bool handled_one_sided =
					try_one_sided(u1, u0, /*col_on_right=*/true) ||
					try_one_sided(u0, u1, /*col_on_right=*/true) ||
					try_one_sided(u0, u1, /*col_on_right=*/false) ||
					try_one_sided(u1, u0, /*col_on_right=*/false);
				if (handled_one_sided)
					continue;
			}
		}

		if (stats_detail::IsEqualityConditionExpr(condition))
			generic_equi_count++;
		else
			non_equi_count++;
	}

	auto evaluate_side_unique_keys = [&](const RelationStats &uk_side,
										 const RelationStats &other_side,
										 bool uk_on_right) -> double {
		double best_div = 0.0;
		if (uk_side.unique_keys.empty() || eq_items.empty())
			return 0.0;
		for (const auto &uk : uk_side.unique_keys)
		{
			if (uk.columns.empty())
				continue;
			std::set<size_t> used_items;
			bool covered = true;
			double mutual_filter_scale = 1.0;

			for (const auto &uk_col : uk.columns)
			{
				const ColumnBindingKey target_root = FindEquivRep(uk_side.equiv_parent, uk_col);
				size_t best_idx = SIZE_MAX;
				for (size_t idx = 0; idx < eq_items.size(); ++idx)
				{
					const auto &item = eq_items[idx];
					const bool matches = uk_on_right
						? (item.has_right_root && item.right_root == target_root)
						: (item.has_left_root && item.left_root == target_root);
					if (!matches)
						continue;
					best_idx = idx;
					if (item.is_col_col)
						break;
				}
				if (best_idx == SIZE_MAX)
				{
					covered = false;
					break;
				}
				used_items.insert(best_idx);

				const auto &item = eq_items[best_idx];
				if (item.is_col_col)
				{
					const ColumnBindingKey uk_bound_key =
						uk_on_right ? item.right_key : item.left_key;
					const ColumnBindingKey other_bound_key =
						uk_on_right ? item.left_key : item.right_key;
					auto uk_col_it = uk_side.column_stats.find(uk_bound_key);
					if (uk_col_it == uk_side.column_stats.end())
						uk_col_it = uk_side.column_stats.find(uk_col);
					auto other_col_it = other_side.column_stats.find(other_bound_key);
					if (uk_col_it != uk_side.column_stats.end() &&
						other_col_it != other_side.column_stats.end() &&
						uk_col_it->second.HasStats() && other_col_it->second.HasStats())
					{
						const size_t uk_base = uk_col_it->second.base_distinct_count;
						const size_t uk_filt = uk_col_it->second.filtered_distinct_count > 0
							? uk_col_it->second.filtered_distinct_count
							: uk_base;
						const size_t other_base = other_col_it->second.base_distinct_count > 0
							? other_col_it->second.base_distinct_count
							: uk_base;
						const size_t other_filt = other_col_it->second.filtered_distinct_count > 0
							? other_col_it->second.filtered_distinct_count
							: other_base;
						const size_t eff_filt = std::max(uk_filt, other_filt);
						if (uk_base > 0 && uk_filt < uk_base &&
							other_filt < other_base && eff_filt < uk_base)
						{
							mutual_filter_scale *=
								static_cast<double>(std::max<size_t>(1, eff_filt)) /
								static_cast<double>(uk_base);
						}
					}
				}
			}

			if (!covered)
				continue;

			double uk_div =
				static_cast<double>(std::max<size_t>(1, uk.domain_cardinality)) *
				mutual_filter_scale;
			uk_div = std::max(uk_div, static_cast<double>(std::max<size_t>(1, uk_side.cardinality)));

			std::vector<double> extra_divs;
			for (size_t idx = 0; idx < eq_items.size(); ++idx)
			{
				if (used_items.count(idx) == 0 && eq_items[idx].single_divisor > 1.0)
					extra_divs.push_back(eq_items[idx].single_divisor);
			}
			if (!extra_divs.empty())
			{
				std::sort(extra_divs.begin(), extra_divs.end(), std::greater<double>());
				double exponent = 0.5;
				for (double ed : extra_divs)
				{
					uk_div *= std::pow(std::max(1.0, ed), exponent);
					exponent *= 0.5;
				}
			}
			best_div = std::max(best_div, uk_div);
		}
		return best_div;
	};

	double cardinality =
		static_cast<double>(left_stats.cardinality) * static_cast<double>(right_stats.cardinality);

	if (!join_key_stats.empty())
	{
		const double base_div = EstimateCompositeJoinDivisor(
			join_key_stats, left_stats.cardinality, right_stats.cardinality);
		const double right_uk_div =
			evaluate_side_unique_keys(right_stats, left_stats, /*uk_on_right=*/true);
		const double left_uk_div =
			evaluate_side_unique_keys(left_stats, right_stats, /*uk_on_right=*/false);
		const double divisor = std::max({base_div, right_uk_div, left_uk_div});
		if (divisor > 1.0)
			cardinality /= divisor;
		for (size_t i = 0; i < generic_equi_count + non_equi_count; ++i)
			cardinality *= DEFAULT_SELECTIVITY;
	}
	else if (generic_equi_count + non_equi_count > 0)
	{
		for (size_t i = 0; i < generic_equi_count + non_equi_count; ++i)
			cardinality *= DEFAULT_SELECTIVITY;
	}
	else if (!flat_conditions.empty())
	{
		cardinality *= DEFAULT_SELECTIVITY;
	}

	return stats_detail::ClampCardinality(cardinality, 0);
}

void
RelationStatisticsHelper::ApplyJoinStatsPropagation(
	RelationStats &combined_stats,
	const RelationStats &left_stats,
	const RelationStats &right_stats,
	const std::vector<Expression *> &join_conditions,
	int join_type) const
{
	combined_stats.unique_keys.clear();

	if (IsSemiOrAntiJoinType(join_type) || join_type == JOIN_MARK)
	{
		combined_stats.unique_keys = left_stats.unique_keys;
		if (join_type == JOIN_SEMI)
		{
			std::vector<Expression *> flat;
			for (auto *c : join_conditions)
				stats_detail::FlattenAndConditions(c, flat);
			for (auto *cond : flat)
			{
				ColumnBinding lb{};
				ColumnBinding rb{};
				if (!TryExtractEqualityColumns(cond, lb, rb))
					continue;
				auto lc = LookupColumnStats(combined_stats, lb);
				auto rc = LookupColumnStats(right_stats, rb);
				if (!lc.HasStats() || !rc.HasStats())
				{
					std::swap(lb, rb);
					lc = LookupColumnStats(combined_stats, lb);
					rc = LookupColumnStats(right_stats, rb);
				}
				if (lc.HasStats() && rc.HasStats() &&
					lc.distinct.distinct_count > 0 && rc.distinct.distinct_count > 0)
				{
					lc.distinct.distinct_count = std::max<size_t>(
						1,
						std::min({lc.distinct.distinct_count,
								  rc.distinct.distinct_count,
								  std::max<size_t>(1, combined_stats.cardinality)}));
					combined_stats.column_stats[MakeColumnBindingKey(lb)] = lc;
				}
			}
		}
		return;
	}

	if (join_type != JOIN_INNER)
		return;

	std::vector<Expression *> flat_conditions;
	flat_conditions.reserve(join_conditions.size());
	for (auto *cond : join_conditions)
		stats_detail::FlattenAndConditions(cond, flat_conditions);

	auto refs_strictly_in_side = [&](Expression *expr,
									 const RelationStats &target_side,
									 const RelationStats &other_side) -> bool {
		std::vector<ColumnBinding> refs;
		CollectExpressionColumnRefs(expr, refs);
		if (refs.empty())
			return false;
		for (const auto &b : refs)
		{
			const ColumnBindingKey k = MakeColumnBindingKey(b);
			if (target_side.column_stats.find(k) == target_side.column_stats.end() ||
				other_side.column_stats.find(k) != other_side.column_stats.end())
			{
				return false;
			}
		}
		return true;
	};

	std::set<ColumnBindingKey> bound_left_roots;
	std::set<ColumnBindingKey> bound_right_roots;

	for (auto *condition : flat_conditions)
	{
		if (!condition)
			continue;
		ColumnBinding lb{};
		ColumnBinding rb{};
		if (TryExtractEqualityColumns(condition, lb, rb))
		{
			auto actual_left = lb;
			auto actual_right = rb;
			auto lc_orig = LookupColumnStats(left_stats, actual_left);
			auto rc_orig = LookupColumnStats(right_stats, actual_right);
			if (!lc_orig.HasStats() || !rc_orig.HasStats())
			{
				std::swap(actual_left, actual_right);
				lc_orig = LookupColumnStats(left_stats, actual_left);
				rc_orig = LookupColumnStats(right_stats, actual_right);
			}
			if (lc_orig.HasStats() && rc_orig.HasStats())
			{
				bound_left_roots.insert(
					FindEquivRep(left_stats.equiv_parent, MakeColumnBindingKey(actual_left)));
				bound_right_roots.insert(
					FindEquivRep(right_stats.equiv_parent, MakeColumnBindingKey(actual_right)));
			}

			const ColumnBindingKey lk = MakeColumnBindingKey(lb);
			const ColumnBindingKey rk = MakeColumnBindingKey(rb);
			::yaap::UnionEquiv(combined_stats.equiv_parent, lk, rk);

			auto lc = LookupColumnStats(combined_stats, lb);
			auto rc = LookupColumnStats(combined_stats, rb);
			if (!lc.HasStats() && !rc.HasStats())
				continue;
			if (!lc.HasStats())
			{
				lc = rc;
				lc.binding = lb;
			}
			else if (!rc.HasStats())
			{
				rc = lc;
				rc.binding = rb;
			}
			if (lc.distinct.distinct_count > 0 && rc.distinct.distinct_count > 0)
			{
				const size_t unified_distinct = std::max<size_t>(
					1,
					std::min({lc.distinct.distinct_count,
							  rc.distinct.distinct_count,
							  std::max<size_t>(1, combined_stats.cardinality)}));
				lc.distinct.distinct_count = unified_distinct;
				rc.distinct.distinct_count = unified_distinct;
			}
			const size_t lc_orig_base = lc.base_distinct_count;
			const size_t rc_orig_base = rc.base_distinct_count;
			if (lc_orig_base > 0 && rc_orig_base > 0)
			{
				const bool left_had_min_base = (lc_orig_base <= rc_orig_base);
				const ColumnStats &min_col = left_had_min_base ? lc : rc;
				const ColumnStats &max_col = left_had_min_base ? rc : lc;
				const ColumnStats &ref_col = min_col.IsSampleNdvSaturated() ? max_col : min_col;
				const size_t unified_base = ref_col.base_distinct_count;
				const size_t unified_sample = ref_col.stats_sample_rows;
				lc.base_distinct_count = unified_base;
				rc.base_distinct_count = unified_base;
				lc.stats_sample_rows = unified_sample;
				rc.stats_sample_rows = unified_sample;
			}
			if (lc.filtered_distinct_count > 0 && rc.filtered_distinct_count > 0)
			{
				auto scale_filt = [](size_t filt, size_t orig_base, size_t cur_base) noexcept -> size_t {
					if (cur_base == 0)
						return filt;
					if (orig_base == 0 || filt >= orig_base)
						return cur_base;
					if (cur_base > orig_base)
					{
						const double ratio = static_cast<double>(filt) / static_cast<double>(orig_base);
						return std::clamp<size_t>(
							static_cast<size_t>(std::ceil(static_cast<double>(cur_base) * ratio)),
							1, cur_base);
					}
					return std::min(filt, cur_base);
				};
				const size_t unified_filt = std::min(
					scale_filt(lc.filtered_distinct_count, lc_orig_base, lc.base_distinct_count),
					scale_filt(rc.filtered_distinct_count, rc_orig_base, rc.base_distinct_count));
				lc.filtered_distinct_count = unified_filt;
				rc.filtered_distinct_count = unified_filt;
			}
			combined_stats.column_stats[lk] = lc;
			combined_stats.column_stats[rk] = rc;
			continue;
		}

		if (condition->type == ExpressionType::BOUND_FUNCTION)
		{
			auto *fn = static_cast<BoundFunctionExpression *>(condition);
			if (fn->function_name == "=" && fn->children.size() == 2)
			{
				Expression *u0 = UnwrapStatsCastExpression(fn->children[0].get());
				Expression *u1 = UnwrapStatsCastExpression(fn->children[1].get());
				auto check_one_sided_bound = [&](Expression *col_side,
												 Expression *expr_side,
												 bool col_on_right) {
					if (!col_side || !expr_side || col_side->type != ExpressionType::BOUND_COLUMN_REF)
						return;
					const ColumnBinding cb = static_cast<BoundColumnRefExpression *>(col_side)->binding;
					const RelationStats &col_rel = col_on_right ? right_stats : left_stats;
					const RelationStats &expr_rel = col_on_right ? left_stats : right_stats;
					if (!LookupColumnStats(col_rel, cb).HasStats())
						return;
					if (!refs_strictly_in_side(expr_side, expr_rel, col_rel))
						return;
					const ColumnBindingKey root =
						FindEquivRep(col_rel.equiv_parent, MakeColumnBindingKey(cb));
					if (col_on_right)
						bound_right_roots.insert(root);
					else
						bound_left_roots.insert(root);
				};
				check_one_sided_bound(u1, u0, true);
				check_one_sided_bound(u0, u1, true);
				check_one_sided_bound(u0, u1, false);
				check_one_sided_bound(u1, u0, false);
			}
		}
	}

	auto has_covered_uk = [](const RelationStats &side_stats,
							 const std::set<ColumnBindingKey> &bound_roots) -> bool {
		for (const auto &uk : side_stats.unique_keys)
		{
			if (uk.columns.empty())
				continue;
			bool all_bound = true;
			for (const auto &col : uk.columns)
			{
				if (bound_roots.count(FindEquivRep(side_stats.equiv_parent, col)) == 0)
				{
					all_bound = false;
					break;
				}
			}
			if (all_bound)
				return true;
		}
		return false;
	};

	const bool right_at_most_one = has_covered_uk(right_stats, bound_right_roots);
	const bool left_at_most_one = has_covered_uk(left_stats, bound_left_roots);

	if (right_at_most_one)
	{
		for (auto uk : left_stats.unique_keys)
		{
			uk.domain_cardinality =
				std::max({size_t{1}, uk.domain_cardinality, combined_stats.cardinality});
			stats_detail::AppendUniqueKeyDedup(combined_stats.unique_keys, std::move(uk));
		}
	}
	if (left_at_most_one)
	{
		for (auto uk : right_stats.unique_keys)
		{
			uk.domain_cardinality =
				std::max({size_t{1}, uk.domain_cardinality, combined_stats.cardinality});
			stats_detail::AppendUniqueKeyDedup(combined_stats.unique_keys, std::move(uk));
		}
	}
}

size_t
RelationStatisticsHelper::EstimateSemiOrAntiJoinCardinality(
	const RelationStats &left_stats,
	const RelationStats &right_stats,
	const std::vector<Expression *> &join_conditions,
	bool anti) const
{
	if (left_stats.cardinality == 0)
		return 0;
	if (right_stats.cardinality == 0)
		return anti ? left_stats.cardinality : 0;

	std::vector<Expression *> flat_conditions;
	flat_conditions.reserve(join_conditions.size());
	for (auto *cond : join_conditions)
		stats_detail::FlattenAndConditions(cond, flat_conditions);

	double matched_fraction = -1.0;
	bool used_stats = false;
	size_t non_equi_count = 0;
	for (auto *condition : flat_conditions)
	{
		if (!condition)
			continue;
		ColumnBinding left_binding{};
		ColumnBinding right_binding{};
		if (!TryExtractEqualityColumns(condition, left_binding, right_binding))
		{
			if (!stats_detail::IsEqualityConditionExpr(condition))
				++non_equi_count;
			continue;
		}

		auto left_column = LookupColumnStats(left_stats, left_binding);
		auto right_column = LookupColumnStats(right_stats, right_binding);
		if (!left_column.HasStats() || !right_column.HasStats())
		{
			left_column = LookupColumnStats(left_stats, right_binding);
			right_column = LookupColumnStats(right_stats, left_binding);
		}
		if (!left_column.HasStats() || !right_column.HasStats() ||
			left_column.distinct.distinct_count == 0 || right_column.distinct.distinct_count == 0)
		{
			continue;
		}

		const size_t raw_right_ndv = right_column.base_distinct_count > 0
			? right_column.base_distinct_count
			: right_column.distinct.distinct_count;
		const double filtered_right_ndv = std::min(
			static_cast<double>(right_stats.cardinality),
			static_cast<double>(raw_right_ndv) *
				std::max(0.0, std::min(1.0, right_stats.filter_strength)));
		const double coverage = std::min(
			1.0,
			filtered_right_ndv /
				static_cast<double>(std::max<size_t>(1, left_column.distinct.distinct_count)));
		matched_fraction = used_stats ? matched_fraction * coverage : coverage;
		used_stats = true;
	}

	if (used_stats)
	{
		for (size_t i = 0; i < non_equi_count; ++i)
			matched_fraction *= DEFAULT_SELECTIVITY;
	}
	else
	{
		if (flat_conditions.empty())
		{
			matched_fraction = DEFAULT_SELECTIVITY;
		}
		else
		{
			const auto joined = EstimateJoinCardinality(left_stats, right_stats, flat_conditions);
			matched_fraction = std::min(
				1.0,
				static_cast<double>(joined) /
					static_cast<double>(std::max<size_t>(1, left_stats.cardinality)));
		}
	}

	matched_fraction = std::max(0.0, std::min(1.0, matched_fraction));
	const size_t matched_rows = stats_detail::ClampCardinality(
		matched_fraction * static_cast<double>(left_stats.cardinality),
		left_stats.cardinality);
	if (!anti)
		return matched_rows;
	return left_stats.cardinality > matched_rows ? left_stats.cardinality - matched_rows : 0;
}

RelationStats
RelationStatisticsHelper::CombineReorderableStats(const RelationStats &left_stats,
												  const RelationStats &right_stats,
												  size_t cardinality) const
{
	RelationStats stats;
	stats.cardinality = cardinality;
	stats.stats_initialized = left_stats.stats_initialized || right_stats.stats_initialized;
	stats.min_delim_get_cardinality = stats_detail::MergeMinDelimCard(
		left_stats.min_delim_get_cardinality, right_stats.min_delim_get_cardinality);
	MergeColumnStats(stats, left_stats);
	MergeColumnStats(stats, right_stats);
	for (const auto &kv : left_stats.equiv_parent)
		::yaap::UnionEquiv(stats.equiv_parent, kv.first, kv.second);
	for (const auto &kv : right_stats.equiv_parent)
		::yaap::UnionEquiv(stats.equiv_parent, kv.first, kv.second);
	if (cardinality > 0)
		stats_detail::CapColumnDistinctCounts(stats);
	return stats;
}

bool
RelationStatisticsHelper::TryExtractEqualityColumns(Expression *expression,
													ColumnBinding &left,
													ColumnBinding &right) const
{
	if (!expression || expression->type != ExpressionType::BOUND_FUNCTION)
		return false;
	auto *function = static_cast<BoundFunctionExpression *>(expression);
	if (function->function_name != "=" || function->children.size() != 2)
		return false;
	auto *left_expr = UnwrapStatsCastExpression(function->children[0].get());
	auto *right_expr = UnwrapStatsCastExpression(function->children[1].get());
	if (!left_expr || !right_expr ||
		left_expr->type != ExpressionType::BOUND_COLUMN_REF ||
		right_expr->type != ExpressionType::BOUND_COLUMN_REF)
	{
		return false;
	}
	left = static_cast<BoundColumnRefExpression *>(left_expr)->binding;
	right = static_cast<BoundColumnRefExpression *>(right_expr)->binding;
	return true;
}

}  // namespace yaap
