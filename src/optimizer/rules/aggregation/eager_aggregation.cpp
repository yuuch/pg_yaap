#include "optimizer/rules/aggregation/eager_aggregation.hpp"

#include "functions/aggregate_function.hpp"
#include "functions/function_registry.hpp"
#include "optimizer/analysis/binding_analysis.hpp"
#include "optimizer/analysis/expression_properties.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/analysis/output_schema.hpp"
#include "optimizer/logical_operator.hpp"
#include "optimizer/statistics/relation_statistics.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <set>
#include <string>
#include <utility>

namespace yaap {

namespace {

std::string
LowercaseString(const std::string &input)
{
	std::string out = input;
	for (char &ch : out)
		ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
	return out;
}

bool
TablesIntersect(const std::set<size_t> &a, const std::set<size_t> &b)
{
	for (size_t id : a)
	{
		if (b.find(id) != b.end())
			return true;
	}
	return false;
}

bool
IsSupportedEagerAggFunction(const std::string &fn_lower)
{
	return fn_lower == "count" || fn_lower == "sum" ||
		   fn_lower == "min" || fn_lower == "max";
}

bool
TrySplitSimpleEquiCondition(Expression *cond,
							const std::set<size_t> &left_tables,
							const std::set<size_t> &right_tables,
							BoundColumnRefExpression *&left_col,
							BoundColumnRefExpression *&right_col)
{
	if (!cond || cond->type != ExpressionType::BOUND_FUNCTION)
		return false;
	auto *fn = static_cast<BoundFunctionExpression *>(cond);
	if (fn->function_name != "=" || fn->children.size() != 2 || !CanPropagateNativeEquality(fn))
		return false;
	if (!fn->children[0] || !fn->children[1] ||
		fn->children[0]->type != ExpressionType::BOUND_COLUMN_REF ||
		fn->children[1]->type != ExpressionType::BOUND_COLUMN_REF)
	{
		return false;
	}
	auto *c0 = static_cast<BoundColumnRefExpression *>(fn->children[0].get());
	auto *c1 = static_cast<BoundColumnRefExpression *>(fn->children[1].get());
	const size_t t0 = c0->binding.table_index.index;
	const size_t t1 = c1->binding.table_index.index;
	if (left_tables.count(t0) && right_tables.count(t1))
	{
		left_col = c0;
		right_col = c1;
		return true;
	}
	if (left_tables.count(t1) && right_tables.count(t0))
	{
		left_col = c1;
		right_col = c0;
		return true;
	}
	return false;
}

bool
TryPushAggregateBelowJoin(LogicalAggregate &agg,
						  size_t &next_table_index,
						  const RelationStatisticsHelper &stats_helper)
{
	if (agg.groups.empty() || agg.expressions.empty() ||
		agg.children.size() != 1 || !agg.children[0])
	{
		return false;
	}

	for (const auto &expr : agg.expressions)
	{
		if (!expr || expr->type != ExpressionType::BOUND_AGGREGATE)
			return false;
		auto *agg_expr = static_cast<BoundAggregateExpression *>(expr.get());
		if (agg_expr->is_distinct ||
			agg_expr->bound_agg.is_generic_callback ||
			agg_expr->filter_expr != nullptr ||
			!agg_expr->order_by.empty() ||
			agg_expr->is_ordered_set ||
			!agg_expr->direct_args.empty() ||
			!IsSupportedEagerAggFunction(LowercaseString(agg_expr->function_name)))
		{
			return false;
		}
	}

	std::set<size_t> group_ref_tables;
	for (const auto &g : agg.groups)
		CollectReferencedTables(g.get(), group_ref_tables);

	struct CandidateJoin {
		LogicalComparisonJoin *join = nullptr;
		size_t agg_side_idx = 1;
		size_t group_side_idx = 0;
		BoundColumnRefExpression *agg_join_col = nullptr;
		size_t estimated_inner_groups = 0;
	};

	auto try_candidate_side = [&](LogicalComparisonJoin *join,
								  size_t depth,
								  size_t agg_side_idx,
								  const std::set<size_t> &above_cond_tables,
								  CandidateJoin &out) -> bool {
		const size_t group_side_idx = agg_side_idx == 0 ? 1 : 0;
		if (join->join_type == JOIN_LEFT && (depth != 0 || agg_side_idx != 1))
			return false;
		if (join->join_type != JOIN_LEFT && join->join_type != JOIN_INNER)
			return false;
		LogicalOperator *agg_sub = join->children[agg_side_idx].get();
		LogicalOperator *group_sub = join->children[group_side_idx].get();
		if (!agg_sub || !group_sub ||
			agg_sub->type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY ||
			SubtreeContainsDelimGet(agg_sub))
		{
			return false;
		}

		std::set<size_t> agg_tables;
		std::set<size_t> group_tables;
		CollectOutputTables(agg_sub, agg_tables);
		CollectOutputTables(group_sub, group_tables);

		if (TablesIntersect(agg_tables, group_ref_tables) ||
			TablesIntersect(agg_tables, above_cond_tables))
		{
			return false;
		}

		for (const auto &expr : agg.expressions)
		{
			auto *agg_expr = static_cast<BoundAggregateExpression *>(expr.get());
			if (agg_expr->children.empty())
			{
				if (join->join_type == JOIN_LEFT)
					return false;
				continue;
			}
			if (agg_expr->bound_agg.is_generic_callback &&
				(agg_expr->children.size() != 1 ||
				 !agg_expr->children[0] ||
				 agg_expr->children[0]->return_type.StoragePhysicalType() !=
					 agg_expr->return_type.StoragePhysicalType()))
			{
				return false;
			}
			std::set<size_t> expr_tables;
			CollectReferencedTables(expr.get(), expr_tables);
			if (expr_tables.empty() || !IsSubset(expr_tables, agg_tables))
				return false;
		}

		BoundColumnRefExpression *left_col = nullptr;
		BoundColumnRefExpression *right_col = nullptr;
		std::set<size_t> child0_tables;
		std::set<size_t> child1_tables;
		CollectOutputTables(join->children[0].get(), child0_tables);
		CollectOutputTables(join->children[1].get(), child1_tables);
		if (!TrySplitSimpleEquiCondition(
				join->conditions[0].get(), child0_tables, child1_tables, left_col, right_col))
		{
			return false;
		}

		BoundColumnRefExpression *agg_join_col = (agg_side_idx == 0) ? left_col : right_col;
		BoundColumnRefExpression *group_join_col = (agg_side_idx == 0) ? right_col : left_col;
		if (!agg_join_col || !group_join_col || !agg_join_col->return_type.SupportsHashEq())
			return false;

		RelationStats agg_stats = stats_helper.Extract(*agg_sub);
		if (agg_stats.cardinality < 65536)
			return false;
		RelationStats group_stats = stats_helper.Extract(*group_sub);
		ColumnStats key_stats = stats_helper.LookupColumnStats(agg_stats, agg_join_col->binding);
		ColumnStats group_key_stats = stats_helper.LookupColumnStats(group_stats, group_join_col->binding);
		size_t est_groups = agg_stats.cardinality;
		if (key_stats.HasStats() && key_stats.distinct.distinct_count > 0)
			est_groups = std::min(agg_stats.cardinality, key_stats.distinct.distinct_count);

		/* PostgreSQL's 30k-row ANALYZE sample can severely underestimate n_distinct on
		 * large foreign-key tables (e.g. lineitem.l_orderkey = 392k vs orders.o_orderkey = 15M).
		 * Mirror join_cardinality.cpp's saturation guard using Cardenas occupancy
		 * D * (1 - exp(-m / D)) when the joined key domain is much larger, scaled by any
		 * direct filter selectivity already applied to agg_join_col. */
		static constexpr size_t kPgAnalyzeSampleRows = 30000;
		if (key_stats.HasStats() && group_key_stats.HasStats() &&
			key_stats.distinct.distinct_count > 1 &&
			key_stats.base_distinct_count > kPgAnalyzeSampleRows &&
			group_key_stats.base_distinct_count > key_stats.base_distinct_count)
		{
			double d_eff = static_cast<double>(group_key_stats.base_distinct_count);
			if (key_stats.filtered_distinct_count > 0 &&
				key_stats.filtered_distinct_count < key_stats.base_distinct_count)
			{
				d_eff *= static_cast<double>(key_stats.filtered_distinct_count) /
						 static_cast<double>(key_stats.base_distinct_count);
			}
			d_eff = std::max(1.0, d_eff);
			const double m = static_cast<double>(agg_stats.cardinality);
			const double expected = d_eff * (-std::expm1(-m / d_eff));
			const size_t ref_groups = static_cast<size_t>(std::ceil(std::max(1.0, expected)));
			est_groups = std::min(agg_stats.cardinality, std::max(est_groups, ref_groups));
		}

		const bool wide_inner_group_by =
			(agg.groups.size() >= 4 && join->join_type == JOIN_INNER);
		if (wide_inner_group_by ? (est_groups > agg_stats.cardinality)
								: (est_groups * 2 > agg_stats.cardinality))
		{
			return false;
		}
		if (join->join_type == JOIN_INNER)
		{
			if (group_stats.cardinality > 0 && est_groups > group_stats.cardinality * 2)
				return false;
			const RelationStats &left_stats = (agg_side_idx == 0) ? agg_stats : group_stats;
			const RelationStats &right_stats = (agg_side_idx == 0) ? group_stats : agg_stats;
			const std::vector<Expression *> join_conds{join->conditions[0].get()};
			const size_t est_join_out =
				stats_helper.EstimateJoinCardinality(left_stats, right_stats, join_conds);
			/* When a selective INNER JOIN (with runtime filter pushdown) already reduces
			 * agg_sub to a small fraction of its rows, aggregating after the join hashes
			 * far fewer rows than building an eager HashAggregate over all of agg_sub. */
			if (est_join_out < agg_stats.cardinality / 2 &&
				est_join_out <= SaturatingCardinalityMul(est_groups, 4))
			{
				return false;
			}
		}

		out.join = join;
		out.agg_side_idx = agg_side_idx;
		out.group_side_idx = group_side_idx;
		out.agg_join_col = agg_join_col;
		out.estimated_inner_groups = std::max<size_t>(1, est_groups);
		return true;
	};

	CandidateJoin best;
	std::set<size_t> above_cond_tables;
	LogicalOperator *cur = agg.children[0].get();
	for (size_t depth = 0; depth < 16 && cur != nullptr; ++depth)
	{
		if (cur->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN)
			break;
		auto *join = static_cast<LogicalComparisonJoin *>(cur);
		if (join->IsCorrelated() || join->null_keys_match ||
			join->children.size() != 2 || !join->children[0] || !join->children[1])
		{
			break;
		}

		if (join->conditions.size() == 1)
		{
			if (try_candidate_side(join, depth, 1, above_cond_tables, best) ||
				try_candidate_side(join, depth, 0, above_cond_tables, best))
			{
				break;
			}
		}

		if (join->join_type != JOIN_INNER)
			break;

		for (const auto &c : join->conditions)
			CollectReferencedTables(c.get(), above_cond_tables);
		std::set<size_t> agg_all_tables;
		for (const auto &expr : agg.expressions)
			CollectReferencedTables(expr.get(), agg_all_tables);
		if (agg_all_tables.empty())
			break;

		std::set<size_t> c0_tables;
		std::set<size_t> c1_tables;
		CollectOutputTables(join->children[0].get(), c0_tables);
		CollectOutputTables(join->children[1].get(), c1_tables);
		if (IsSubset(agg_all_tables, c0_tables))
			cur = join->children[0].get();
		else if (IsSubset(agg_all_tables, c1_tables))
			cur = join->children[1].get();
		else
			break;
	}

	if (!best.join || !best.agg_join_col)
		return false;

	const TableIndex inner_group_index{next_table_index++};
	const TableIndex inner_agg_index{next_table_index++};
	auto inner_agg = std::make_unique<LogicalAggregate>(inner_group_index, inner_agg_index);
	inner_agg->estimated_cardinality = best.estimated_inner_groups;

	std::string key_col_name = best.agg_join_col->column_name.empty()
		? "key"
		: best.agg_join_col->column_name;
	inner_agg->groups.push_back(best.agg_join_col->Copy());
	inner_agg->group_names.push_back(key_col_name);

	const bool is_left_join = (best.join->join_type == JOIN_LEFT);
	for (size_t i = 0; i < agg.expressions.size(); ++i)
	{
		auto *orig_agg = static_cast<BoundAggregateExpression *>(agg.expressions[i].get());
		const std::string fn_lower = LowercaseString(orig_agg->function_name);
		std::string agg_name = i < agg.aggregate_names.size()
			? agg.aggregate_names[i]
			: fn_lower;

		inner_agg->expressions.push_back(orig_agg->Copy());
		inner_agg->aggregate_names.push_back(agg_name);

		const core::LogicalType ret_type = orig_agg->return_type.IsValid()
			? orig_agg->return_type
			: core::LogicalType::Bigint();

		auto ref = std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{inner_agg_index, ProjectionIndex{i}},
			"agg",
			agg_name,
			ret_type);

		std::unique_ptr<BoundAggregateExpression> outer_agg;
		if (fn_lower == "count")
		{
			const core::BoundAggregateFunction sum_agg =
				core::AggregateRegistry::Instance().Resolve("sum", {ret_type}, false, ret_type);
			outer_agg =
				std::make_unique<BoundAggregateExpression>("sum", sum_agg, false, ret_type);
			if (is_left_join)
			{
				auto coalesce = std::make_unique<BoundFunctionExpression>(
					"coalesce",
					core::FunctionRegistry::Instance().MakeNativeBoundFunction(
						core::NativeKernelId::kCoalesce,
						"coalesce",
						{ret_type, ret_type},
						ret_type),
					ret_type);
				coalesce->children.push_back(std::move(ref));
				coalesce->children.push_back(
					std::make_unique<BoundConstantExpression>(core::Value::Zero(ret_type)));
				outer_agg->children.push_back(std::move(coalesce));
			}
			else
			{
				outer_agg->children.push_back(std::move(ref));
			}
		}
		else
		{
			const core::BoundAggregateFunction resolved_agg =
				core::AggregateRegistry::Instance().Resolve(fn_lower, {ret_type}, false, ret_type);
			outer_agg = std::make_unique<BoundAggregateExpression>(
				fn_lower,
				resolved_agg.IsValid() ? resolved_agg : orig_agg->bound_agg,
				false,
				ret_type);
			outer_agg->children.push_back(std::move(ref));
		}
		agg.expressions[i] = std::move(outer_agg);
	}

	best.agg_join_col->binding = ColumnBinding{inner_group_index, ProjectionIndex{0}};
	best.agg_join_col->table_name = "group";

	inner_agg->children.push_back(std::move(best.join->children[best.agg_side_idx]));
	best.join->children[best.agg_side_idx] = std::move(inner_agg);
	return true;
}

std::unique_ptr<LogicalOperator>
RewritePlan(std::unique_ptr<LogicalOperator> plan,
			size_t &next_table_index,
			const RelationStatisticsHelper &stats_helper)
{
	if (!plan)
		return nullptr;
	for (auto &child : plan->children)
		child = RewritePlan(std::move(child), next_table_index, stats_helper);
	if (plan->type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY)
		TryPushAggregateBelowJoin(static_cast<LogicalAggregate &>(*plan), next_table_index, stats_helper);
	return plan;
}

}  // namespace

OptimizerPass
EagerAggregation::Pass() const
{
	return OptimizerPass::EAGER_AGGREGATION;
}

std::unique_ptr<LogicalOperator>
EagerAggregation::Optimize(std::unique_ptr<LogicalOperator> plan)
{
	if (!plan)
		return nullptr;
	size_t local_next_table_index = 0;
	size_t &next_table_index = (shared_next_table_index_ != nullptr)
		? *shared_next_table_index_
		: (local_next_table_index = FindMaxTableIndex(plan.get()) + 1);
	RelationStatisticsHelper stats_helper(stats_provider_);
	return RewritePlan(std::move(plan), next_table_index, stats_helper);
}

}  // namespace yaap
