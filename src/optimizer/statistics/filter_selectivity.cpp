#include "optimizer/statistics/statistics_internal.hpp"

#include "optimizer/analysis/binding_analysis.hpp"
#include "optimizer/analysis/expression_identity.hpp"
#include "optimizer/analysis/expression_properties.hpp"

#include <algorithm>
#include <cmath>
#include <cmath>
#include <cstdlib>
#include <set>

namespace yaap {

namespace {

using core::UnwrapStatsCastExpression;

bool
IsDynamicComparison(Expression *expression)
{
	if (!expression || expression->type != ExpressionType::BOUND_FUNCTION)
		return false;

	auto *function = static_cast<BoundFunctionExpression *>(expression);
	if (!stats_detail::IsComparisonOperator(function->function_name) ||
		function->children.size() != 2)
	{
		return false;
	}

	auto *left = UnwrapStatsCastExpression(function->children[0].get());
	auto *right = UnwrapStatsCastExpression(function->children[1].get());
	return left && right &&
		   left->type != ExpressionType::BOUND_CONSTANT &&
		   right->type != ExpressionType::BOUND_CONSTANT;
}

bool
IsArrayMembershipPredicate(Expression *expression)
{
	if (!expression || expression->type != ExpressionType::BOUND_FUNCTION)
		return false;
	auto *function = static_cast<BoundFunctionExpression *>(expression);
	return (function->function_name == "any" || function->function_name == "all") &&
		   !function->children.empty();
}

bool
ParseNumericConstant(const BoundConstantExpression *constant, double &value)
{
	if (!constant || constant->IsNull())
		return false;
	if (constant->val.HasFloat64())
	{
		value = constant->val.GetFloat64();
		return true;
	}
	if (constant->val.HasInt64())
	{
		value = static_cast<double>(constant->val.GetInt64());
		return true;
	}

	char *end = nullptr;
	const char *text = constant->Text().c_str();
	value = std::strtod(text, &end);
	if (end == text || (end && *end != '\0'))
		return false;
	return true;
}

bool
ParseLimitValue(const BoundConstantExpression *constant, size_t &value)
{
	double parsed = 0.0;
	if (!ParseNumericConstant(constant, parsed))
		return false;
	if (parsed < 0.0)
	{
		value = 0;
		return true;
	}
	value = static_cast<size_t>(std::floor(parsed));
	return true;
}

bool
TryParseLimitExpression(Expression *expression, size_t &value)
{
	const auto *inner = core::UnwrapLimitCoercionExpr(expression);
	if (inner != nullptr && inner->type == ExpressionType::BOUND_CONSTANT)
		return ParseLimitValue(static_cast<const BoundConstantExpression *>(inner), value);
	return false;
}

bool
SameConstantValue(const BoundConstantExpression *a, const BoundConstantExpression *b)
{
	if (!a || !b || a->IsNull() || b->IsNull())
		return false;
	if (a->val.HasInt64() && b->val.HasInt64())
		return a->val.GetInt64() == b->val.GetInt64();
	return a->Text() == b->Text();
}

}  // namespace

void
RelationStatisticsHelper::ApplyFilterColumnStats(
	RelationStats &stats,
	const std::vector<std::unique_ptr<Expression>> &filters) const
{
	if (filters.empty() || stats.column_stats.empty())
		return;

	std::vector<Expression *> flat;
	for (const auto &f : filters)
		stats_detail::FlattenAndConditions(f.get(), flat);

	std::set<ColumnBindingKey> eq_cols;
	std::map<ColumnBindingKey, std::vector<ColumnFilterConstraint>> range_constraints;

	for (Expression *expr : flat)
	{
		if (!expr)
			continue;
		ColumnBinding binding{};
		BoundConstantExpression *constant = nullptr;
		std::string op_name;
		if (TryExtractColumnConstantComparison(expr, binding, constant, op_name) &&
			constant != nullptr && !constant->IsNull())
		{
			const ColumnBindingKey key = MakeColumnBindingKey(binding);
			auto it = stats.column_stats.find(key);
			if (it == stats.column_stats.end() || !it->second.HasStats())
				continue;
			if (op_name == "=")
			{
				it->second.distinct.distinct_count = 1;
				it->second.filtered_distinct_count = 1;
				eq_cols.insert(key);
			}
			else
			{
				range_constraints[key].push_back({constant, op_name, expr});
			}
			continue;
		}

		if (expr->type == ExpressionType::BOUND_CONJUNCTION)
		{
			const auto *conj = static_cast<const BoundConjunctionExpression *>(expr);
			if (conj->conjunction_kind == ConjunctionKind::OR && !conj->children.empty())
			{
				ColumnBinding common_binding{};
				bool has_common = false;
				bool all_same_col_eq = true;
				std::vector<const BoundConstantExpression *> unique_consts;
				for (const auto &ch : conj->children)
				{
					ColumnBinding b{};
					BoundConstantExpression *c = nullptr;
					std::string op;
					if (!TryExtractColumnConstantComparison(ch.get(), b, c, op) ||
						c == nullptr || c->IsNull() || op != "=")
					{
						all_same_col_eq = false;
						break;
					}
					if (!has_common)
					{
						common_binding = b;
						has_common = true;
					}
					else if (common_binding.table_index.index != b.table_index.index ||
							 common_binding.column_index.index != b.column_index.index)
					{
						all_same_col_eq = false;
						break;
					}
					bool dup = false;
					for (const auto *existing : unique_consts)
					{
						if (SameConstantValue(existing, c))
						{
							dup = true;
							break;
						}
					}
					if (!dup)
						unique_consts.push_back(c);
				}
				if (all_same_col_eq && has_common && !unique_consts.empty())
				{
					const ColumnBindingKey key = MakeColumnBindingKey(common_binding);
					auto it = stats.column_stats.find(key);
					if (it != stats.column_stats.end() && it->second.HasStats())
					{
						const size_t k = std::max<size_t>(1, unique_consts.size());
						if (it->second.distinct.distinct_count > 0)
						{
							it->second.distinct.distinct_count =
								std::max<size_t>(1, std::min(it->second.distinct.distinct_count, k));
						}
						const size_t cur_filt = it->second.filtered_distinct_count > 0
							? it->second.filtered_distinct_count
							: it->second.base_distinct_count;
						if (cur_filt > 0)
							it->second.filtered_distinct_count = std::max<size_t>(1, std::min(cur_filt, k));
					}
				}
			}
		}
	}

	if (provider_ != nullptr)
	{
		for (const auto &rc : range_constraints)
		{
			if (eq_cols.count(rc.first) != 0)
				continue;
			auto it = stats.column_stats.find(rc.first);
			if (it == stats.column_stats.end() || !it->second.HasCatalogStats())
				continue;
			double sel = -1.0;
			if (rc.second.size() >= 2)
				sel = provider_->EstimateCombinedSelectivity(it->second, rc.second);
			if (sel < 0.0)
			{
				sel = 1.0;
				bool any_valid = false;
				for (const auto &c : rc.second)
				{
					const double s = provider_->EstimateComparisonSelectivity(
						it->second, c.constant, c.op_name);
					if (s >= 0.0)
					{
						sel *= std::clamp(s, 0.0, 1.0);
						any_valid = true;
					}
				}
				if (!any_valid)
					sel = -1.0;
			}
			if (sel >= 0.0 && sel < 1.0)
			{
				const double clamped_sel = std::clamp(sel, 0.0, 1.0);
				if (it->second.distinct.distinct_count > 1)
				{
					it->second.distinct.distinct_count = stats_detail::ClampCardinality(
						static_cast<double>(it->second.distinct.distinct_count) * clamped_sel,
						it->second.distinct.distinct_count);
				}
				const size_t cur_filt = it->second.filtered_distinct_count > 0
					? it->second.filtered_distinct_count
					: it->second.base_distinct_count;
				if (cur_filt > 1)
				{
					it->second.filtered_distinct_count = stats_detail::ClampCardinality(
						static_cast<double>(cur_filt) * clamped_sel, cur_filt);
				}
			}
		}
	}
}

size_t
RelationStatisticsHelper::EstimateFilterCardinality(
	const RelationStats &input_stats,
	const std::vector<std::unique_ptr<Expression>> &filters) const
{
	size_t cardinality = input_stats.cardinality;
	std::map<ColumnBindingKey, std::vector<ColumnFilterConstraint>> grouped_constraints;
	for (const auto &filter : filters)
	{
		ColumnBinding binding{};
		BoundConstantExpression *constant = nullptr;
		std::string op_name;
		if (TryExtractColumnConstantComparison(filter.get(), binding, constant, op_name) &&
			constant != nullptr && !constant->IsNull())
		{
			grouped_constraints[MakeColumnBindingKey(binding)].push_back(
				{constant, op_name, filter.get()});
		}
	}

	std::set<Expression *> handled_filters;
	for (const auto &entry : grouped_constraints)
	{
		if (entry.second.size() < 2)
			continue;
		ColumnBinding binding{
			TableIndex{entry.first.table_index}, ProjectionIndex{entry.first.column_index}};
		auto column_stats = LookupColumnStats(input_stats, binding);
		if (!column_stats.HasStats())
			continue;
		double selectivity = (provider_ != nullptr && column_stats.HasCatalogStats())
			? provider_->EstimateCombinedSelectivity(column_stats, entry.second)
			: -1.0;
		if (selectivity < 0.0)
			continue;
		cardinality = stats_detail::ClampCardinality(
			static_cast<double>(cardinality) * selectivity, input_stats.cardinality);
		for (const auto &constraint : entry.second)
			handled_filters.insert(constraint.expression);
	}

	for (const auto &filter : filters)
	{
		if (handled_filters.find(filter.get()) != handled_filters.end())
			continue;
		if (filter && filter->type == ExpressionType::BOUND_CONJUNCTION)
		{
			const auto *conj = static_cast<const BoundConjunctionExpression *>(filter.get());
			if (conj->conjunction_kind == ConjunctionKind::OR && !conj->children.empty())
			{
				ColumnBinding common_binding{};
				bool has_common = false;
				bool all_same_col_eq = true;
				std::vector<BoundConstantExpression *> constants;
				constants.reserve(conj->children.size());
				for (const auto &ch : conj->children)
				{
					ColumnBinding b{};
					BoundConstantExpression *c = nullptr;
					std::string op;
					if (!TryExtractColumnConstantComparison(ch.get(), b, c, op) ||
						c == nullptr || c->IsNull() || op != "=")
					{
						all_same_col_eq = false;
						break;
					}
					if (!has_common)
					{
						common_binding = b;
						has_common = true;
					}
					else if (common_binding.table_index.index != b.table_index.index ||
							 common_binding.column_index.index != b.column_index.index)
					{
						all_same_col_eq = false;
						break;
					}
					constants.push_back(c);
				}
				if (all_same_col_eq && has_common)
				{
					const ColumnBindingKey key = MakeColumnBindingKey(common_binding);
					bool subsumed_by_eq = false;
					auto git = grouped_constraints.find(key);
					if (git != grouped_constraints.end())
					{
						for (const auto &existing : git->second)
						{
							if (existing.op_name != "=")
								continue;
							for (const auto *oc : constants)
							{
								if (SameConstantValue(existing.constant, oc))
								{
									subsumed_by_eq = true;
									break;
								}
							}
							if (subsumed_by_eq)
								break;
						}
					}
					if (subsumed_by_eq)
						continue;
					const auto column_stats = LookupColumnStats(input_stats, common_binding);
					double total_sel = 0.0;
					for (const auto *oc : constants)
					{
						double sel = -1.0;
						if (provider_ != nullptr && column_stats.HasCatalogStats())
							sel = provider_->EstimateComparisonSelectivity(column_stats, oc, "=");
						if (sel < 0.0)
						{
							const size_t ref_ndv = column_stats.base_distinct_count > 0
								? column_stats.base_distinct_count
								: column_stats.distinct.distinct_count;
							if (column_stats.HasStats() && ref_ndv > 0)
								sel = 1.0 / static_cast<double>(ref_ndv);
							else
								sel = DEFAULT_SELECTIVITY;
						}
						total_sel += std::clamp(sel, 1e-6, 1.0);
					}
					total_sel = std::clamp(total_sel, 1e-6, 1.0);
					cardinality = stats_detail::ClampCardinality(
						static_cast<double>(cardinality) * total_sel, input_stats.cardinality);
					continue;
				}
			}
		}
		cardinality = EstimateSingleFilter(cardinality, input_stats, filter.get());
	}
	return cardinality;
}

size_t
RelationStatisticsHelper::EstimateDistinctCardinality(
	const RelationStats &input_stats,
	const std::vector<std::unique_ptr<Expression>> &distincts) const
{
	if (input_stats.cardinality == 0)
		return 0;
	if (distincts.empty())
		return input_stats.cardinality;

	double cardinality = 1.0;
	bool used_stats = false;
	ExprIdentitySet seen_expressions;
	for (const auto &distinct : distincts)
	{
		if (!seen_expressions.insert(distinct.get()).second)
			continue;

		if (distinct && distinct->type == ExpressionType::BOUND_CONSTANT)
		{
			cardinality *= 1.0;
			used_stats = true;
			continue;
		}

		std::vector<ColumnBinding> bindings;
		CollectExpressionColumnRefs(distinct.get(), bindings);
		std::set<ColumnBindingKey> unique_bindings;
		for (const auto &binding : bindings)
			unique_bindings.insert(MakeColumnBindingKey(binding));

		if (!unique_bindings.empty())
		{
			double expr_cardinality = 1.0;
			bool expr_used_stats = false;
			for (const auto &binding_key : unique_bindings)
			{
				ColumnBinding binding{
					TableIndex{binding_key.table_index}, ProjectionIndex{binding_key.column_index}};
				auto column = LookupColumnStats(input_stats, binding);
				if (column.HasStats() && column.distinct.distinct_count > 0)
				{
					expr_cardinality *= static_cast<double>(column.distinct.distinct_count);
					expr_used_stats = true;
				}
				else
				{
					expr_cardinality *=
						std::max<double>(1.0, static_cast<double>(input_stats.cardinality) * 0.5);
				}
			}
			cardinality *= expr_cardinality;
			used_stats = used_stats || expr_used_stats;
			continue;
		}

		cardinality *= std::max<double>(1.0, static_cast<double>(input_stats.cardinality) * 0.5);
	}

	if (!used_stats)
		cardinality = static_cast<double>(input_stats.cardinality) * 0.5;

	return stats_detail::ClampCardinality(cardinality, input_stats.cardinality);
}

size_t
RelationStatisticsHelper::EstimateLimitCardinality(const RelationStats &input_stats,
												   Expression *limit_count,
												   Expression *limit_offset) const
{
	size_t count = input_stats.cardinality;
	size_t offset = 0;

	if (TryParseLimitExpression(limit_count, count))
		count = std::min(count, input_stats.cardinality);

	(void) TryParseLimitExpression(limit_offset, offset);

	if (offset >= input_stats.cardinality)
		return 0;

	const size_t remaining = input_stats.cardinality - offset;
	return std::min(count, remaining);
}

size_t
RelationStatisticsHelper::EstimateSingleFilter(size_t input_cardinality,
											   const RelationStats &input_stats,
											   Expression *filter) const
{
	if (input_cardinality == 0)
		return 0;
	if (filter == nullptr)
		return input_cardinality;
	if (filter->type == ExpressionType::BOUND_CONSTANT)
	{
		const auto *c = static_cast<const BoundConstantExpression *>(filter);
		{
			if (c->IsNull())
				return 0;
			bool bval = false;
			if (TryGetBoolConstantValue(c, bval))
				return bval ? input_cardinality : 0;
		}
	}

	ColumnBinding binding{};
	BoundConstantExpression *constant = nullptr;
	std::string op_name;
	if (TryExtractColumnConstantComparison(filter, binding, constant, op_name))
	{
		auto aggregate_output = input_stats.aggregate_output_stats.find(MakeColumnBindingKey(binding));
		if (aggregate_output != input_stats.aggregate_output_stats.end() &&
			aggregate_output->second.HasStats() &&
			aggregate_output->second.IsCountLike())
		{
			double constant_value = 0.0;
			if (ParseNumericConstant(constant, constant_value))
			{
				size_t estimated_cardinality = input_cardinality;
				if (EstimateCountFilter(
						aggregate_output->second, op_name, constant_value, estimated_cardinality))
				{
					return estimated_cardinality;
				}
			}
		}

		auto column_stats = LookupColumnStats(input_stats, binding);
		if (provider_ != nullptr && column_stats.HasCatalogStats())
		{
			double selectivity = provider_->EstimateComparisonSelectivity(column_stats, constant, op_name);
			if (selectivity >= 0.0)
			{
				return stats_detail::ClampCardinality(
					static_cast<double>(input_cardinality) * selectivity, input_cardinality);
			}
		}
		else if (op_name == "=" && constant != nullptr && !constant->IsNull() &&
				 column_stats.HasStats())
		{
			const size_t ref_ndv = column_stats.base_distinct_count > 0
				? column_stats.base_distinct_count
				: column_stats.distinct.distinct_count;
			if (ref_ndv > 0)
			{
				return stats_detail::ClampCardinality(
					static_cast<double>(input_cardinality) / static_cast<double>(ref_ndv),
					input_cardinality);
			}
		}
	}

	if (IsDynamicComparison(filter) || IsArrayMembershipPredicate(filter))
		return input_cardinality;

	return stats_detail::ClampCardinality(
		static_cast<double>(input_cardinality) * DEFAULT_SELECTIVITY, input_cardinality);
}

bool
RelationStatisticsHelper::TryExtractColumnConstantComparison(
	Expression *expression,
	ColumnBinding &binding,
	BoundConstantExpression *&constant,
	std::string &op_name) const
{
	if (!expression || expression->type != ExpressionType::BOUND_FUNCTION)
		return false;

	auto *function = static_cast<BoundFunctionExpression *>(expression);
	if (!stats_detail::IsComparisonOperator(function->function_name) ||
		function->children.size() != 2)
	{
		return false;
	}

	auto *left = UnwrapStatsCastExpression(function->children[0].get());
	auto *right = UnwrapStatsCastExpression(function->children[1].get());
	if (!left || !right)
		return false;
	if (left->type == ExpressionType::BOUND_COLUMN_REF &&
		right->type == ExpressionType::BOUND_CONSTANT)
	{
		binding = static_cast<BoundColumnRefExpression *>(left)->binding;
		constant = static_cast<BoundConstantExpression *>(right);
		op_name = function->function_name;
		return true;
	}
	if (left->type == ExpressionType::BOUND_CONSTANT &&
		right->type == ExpressionType::BOUND_COLUMN_REF)
	{
		binding = static_cast<BoundColumnRefExpression *>(right)->binding;
		constant = static_cast<BoundConstantExpression *>(left);
		op_name = function->function_name;
		return true;
	}
	return false;
}

bool
RelationStatisticsHelper::EstimateCountFilter(const AggregateOutputStats &aggregate_stats,
											  const std::string &op_name,
											  double constant_value,
											  size_t &estimated_cardinality) const
{
	if (aggregate_stats.effective_input_cardinality == 0 || aggregate_stats.group_cardinality == 0)
	{
		estimated_cardinality = 0;
		return true;
	}

	const double input = static_cast<double>(aggregate_stats.effective_input_cardinality);
	const double groups = static_cast<double>(aggregate_stats.group_cardinality);

	auto clamp_selectivity = [&](double selectivity) {
		selectivity = std::max(0.0, std::min(1.0, selectivity));
		estimated_cardinality =
			stats_detail::ClampCardinality(selectivity * groups, aggregate_stats.group_cardinality);
	};

	if (op_name == "=")
	{
		if (aggregate_stats.IsCountStar() && constant_value < 1.0)
		{
			estimated_cardinality = 0;
			return true;
		}
		clamp_selectivity(groups / input);
		return true;
	}

	if (op_name == ">" || op_name == ">=")
	{
		const double minimum_count = (op_name == ">")
			? std::floor(constant_value) + 1.0
			: std::ceil(constant_value);
		if (aggregate_stats.IsCountStar() && minimum_count <= 1.0)
		{
			estimated_cardinality = aggregate_stats.group_cardinality;
			return true;
		}
		if (minimum_count > input)
		{
			estimated_cardinality = 0;
			return true;
		}
		const double lambda = input / groups;
		double selectivity = 1.0 - ((minimum_count - 1.0) / lambda);
		if (selectivity <= 0.0)
		{
			/*
			 * The linear bound 1 - (k-1)/lambda collapses to 0 whenever the mean
			 * group size lambda <= k-1, even when skew or variance leaves many
			 * groups above k (e.g. TPC-DS Q23 HAVING count(*) > 4). Fall back to
			 * the Poisson tail P(X >= k) for moderate k, and keep a 1-row floor
			 * whenever input >= k so downstream join ordering is not poisoned.
			 */
			double tail = 0.0;
			if (minimum_count <= 64.0 && lambda > 0.0)
			{
				const int k = static_cast<int>(minimum_count);
				double term = std::exp(-lambda);
				double cdf = term;
				for (int i = 1; i < k && cdf < 1.0; ++i)
				{
					term *= lambda / static_cast<double>(i);
					cdf += term;
				}
				tail = std::max(0.0, 1.0 - cdf);
			}
			selectivity = std::max(tail, 1.0 / groups);
		}
		clamp_selectivity(selectivity);
		estimated_cardinality = std::max<size_t>(1, estimated_cardinality);
		return true;
	}

	if (op_name == "<" || op_name == "<=")
	{
		const double maximum_count = (op_name == "<")
			? std::ceil(constant_value) - 1.0
			: std::floor(constant_value);
		if (maximum_count < 1.0 && aggregate_stats.IsCountStar())
		{
			estimated_cardinality = 0;
			return true;
		}
		clamp_selectivity(maximum_count * groups / input);
		return true;
	}

	return false;
}

}  // namespace yaap
