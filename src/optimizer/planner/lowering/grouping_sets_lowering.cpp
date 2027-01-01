#include "optimizer/planner/lowering/grouping_sets_lowering.hpp"
#include "functions/aggregate_function.hpp"
#include "functions/function_registry.hpp"
#include "optimizer/analysis/binding_analysis.hpp"
#include "optimizer/rewrite/binding_remapper.hpp"
#include "optimizer/rewrite/expression_rewriter.hpp"

#include <algorithm>
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <sys/types.h>
#include <utility>
#include <vector>

namespace yaap {

namespace {

std::unique_ptr<BoundConstantExpression>
MakeInt32Const(int32_t v)
{
	return std::make_unique<BoundConstantExpression>(core::Value::Integer(v));
}

std::unique_ptr<Expression>
MakeIntegralToDec38ZeroCast(std::unique_ptr<Expression> child)
{
	const core::LogicalType src = child->return_type;
	const core::LogicalType dst = core::LogicalType::Decimal(38, 0);
	auto bf = core::FunctionRegistry::Instance().MakeNativeBoundFunction(
		core::NativeKernelId::kCastIntToDec, "cast", {src}, dst);
	return std::make_unique<BoundCastExpression>(std::move(child), dst, std::move(bf), false);
}

std::unique_ptr<Expression>
MakeNumericToDoubleCast(std::unique_ptr<Expression> child)
{
	const core::LogicalType src = child->return_type;
	const core::LogicalType dst = core::LogicalType::Double();
	const core::NativeKernelId kid = (src.id == core::LogicalTypeId::DECIMAL)
		? core::NativeKernelId::kCastDecToFloat
		: core::NativeKernelId::kCastIntToFloat;
	auto bf = core::FunctionRegistry::Instance().MakeNativeBoundFunction(
		kid, "cast", {src}, dst);
	return std::make_unique<BoundCastExpression>(std::move(child), dst, std::move(bf), false);
}

void
CollectOrderedInputColRefs(const Expression *expr,
						   std::vector<const BoundColumnRefExpression *> &out,
						   std::set<BindingKey> &seen)
{
	if (!expr)
		return;
	switch (expr->type)
	{
		case ExpressionType::BOUND_COLUMN_REF: {
			const auto *col = static_cast<const BoundColumnRefExpression *>(expr);
			if (seen.insert(ToBindingKey(col->binding)).second)
				out.push_back(col);
			break;
		}
		case ExpressionType::BOUND_FUNCTION: {
			const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
			for (const auto &ch : fn->children)
				CollectOrderedInputColRefs(ch.get(), out, seen);
			CollectOrderedInputColRefs(fn->filter_expr.get(), out, seen);
			break;
		}
		case ExpressionType::BOUND_AGGREGATE: {
			const auto *agg = static_cast<const BoundAggregateExpression *>(expr);
			for (const auto &ch : agg->children)
				CollectOrderedInputColRefs(ch.get(), out, seen);
			CollectOrderedInputColRefs(agg->filter_expr.get(), out, seen);
			for (const auto &ok : agg->order_by)
				CollectOrderedInputColRefs(ok.expr.get(), out, seen);
			for (const auto &da : agg->direct_args)
				CollectOrderedInputColRefs(da.get(), out, seen);
			break;
		}
		case ExpressionType::BOUND_CONJUNCTION:
			for (const auto &ch : static_cast<const BoundConjunctionExpression *>(expr)->children)
				CollectOrderedInputColRefs(ch.get(), out, seen);
			break;
		case ExpressionType::BOUND_CASE: {
			const auto *c = static_cast<const BoundCaseExpression *>(expr);
			for (const auto &chk : c->case_checks)
			{
				CollectOrderedInputColRefs(chk.when_expr.get(), out, seen);
				CollectOrderedInputColRefs(chk.then_expr.get(), out, seen);
			}
			CollectOrderedInputColRefs(c->else_expr.get(), out, seen);
			break;
		}
		case ExpressionType::BOUND_CAST:
			CollectOrderedInputColRefs(
				static_cast<const BoundCastExpression *>(expr)->child.get(), out, seen);
			break;
		default:
			break;
	}
}

std::unique_ptr<LogicalOperator>
LowerSingleGroupingSetsAggregate(std::unique_ptr<LogicalOperator> agg_op_in,
								 size_t &next_table_index,
								 std::map<BindingKey, ColumnBinding> &out_replacements)
{
	auto *agg = static_cast<LogicalAggregate *>(agg_op_in.get());
	if (agg->children.size() != 1 || !agg->children[0])
		throw UnsupportedQueryException("Invalid GROUPING SETS LogicalAggregate child count");

	const TableIndex old_group_ti = agg->group_index;
	const TableIndex old_agg_ti = agg->aggregate_index;
	const TableIndex old_gfunc_ti = agg->grouping_func_index;

	std::vector<std::unique_ptr<Expression>> group_exprs = std::move(agg->groups);
	std::vector<std::string> group_names = std::move(agg->group_names);
	group_names.resize(group_exprs.size());
	std::vector<core::LogicalType> group_types;
	group_types.reserve(group_exprs.size());
	for (size_t g = 0; g < group_exprs.size(); ++g)
	{
		if (group_names[g].empty())
			group_names[g] = "grp" + std::to_string(g + 1);
		group_types.push_back(
			group_exprs[g] ? group_exprs[g]->return_type : core::LogicalType::Invalid());
	}

	std::vector<std::unique_ptr<Expression>> agg_exprs = std::move(agg->expressions);
	std::vector<std::string> agg_names = std::move(agg->aggregate_names);
	agg_names.resize(agg_exprs.size());
	for (size_t a = 0; a < agg_exprs.size(); ++a)
	{
		if (agg_names[a].empty())
			agg_names[a] = "agg" + std::to_string(a + 1);
	}

	std::vector<std::set<size_t>> gsets = std::move(agg->grouping_sets);
	if (gsets.empty())
	{
		std::set<size_t> all_groups;
		for (size_t g = 0; g < group_exprs.size(); ++g)
			all_groups.insert(g);
		gsets.push_back(std::move(all_groups));
	}
	const std::vector<std::vector<size_t>> gfuncs = std::move(agg->grouping_functions);
	std::unique_ptr<LogicalOperator> input = std::move(agg->children[0]);

	auto can_chain_rollup = [&]() -> bool {
		if (gsets.size() < 2)
			return false;
		for (const auto &ae : agg_exprs)
		{
			if (!ae || ae->type != ExpressionType::BOUND_AGGREGATE)
				return false;
			const auto *ba = static_cast<const BoundAggregateExpression *>(ae.get());
			if (ba->is_distinct ||
				ba->filter_expr != nullptr ||
				!ba->order_by.empty() ||
				ba->is_ordered_set ||
				!ba->direct_args.empty() ||
				ba->children.size() != 1 ||
				ba->children[0] == nullptr)
			{
				return false;
			}
			if (ba->bound_agg.IsAvg())
			{
				if (ba->return_type.id != core::LogicalTypeId::DECIMAL ||
					ba->return_type.scale < 0 ||
					ba->return_type.scale > 17)
				{
					return false;
				}
				const core::LogicalType &arg_lt = ba->children[0]->return_type;
				const bool ok_int = arg_lt.IsSignedIntegral();
				const bool ok_dec =
					(arg_lt.id == core::LogicalTypeId::DECIMAL &&
					 !arg_lt.IsUnconstrainedDecimal() &&
					 arg_lt.precision >= 1 &&
					 arg_lt.precision <= 18 &&
					 arg_lt.scale >= 0 &&
					 arg_lt.scale <= 12);
				if (!ok_int && !ok_dec)
					return false;
				continue;
			}
			if (!ba->bound_agg.IsSum() &&
				!ba->bound_agg.IsMin() &&
				!ba->bound_agg.IsMax())
			{
				return false;
			}
		}
		std::vector<size_t> ord(gsets.size());
		for (size_t i = 0; i < gsets.size(); ++i)
			ord[i] = i;
		std::stable_sort(ord.begin(), ord.end(), [&](size_t a, size_t b) {
			return gsets[a].size() > gsets[b].size();
		});
		for (size_t k = 1; k < ord.size(); ++k)
		{
			for (size_t g : gsets[ord[k]])
			{
				if (gsets[ord[k - 1]].find(g) == gsets[ord[k - 1]].end())
					return false;
			}
		}
		return true;
	};

	std::vector<std::string> unified_names;
	std::vector<core::LogicalType> unified_types;
	unified_names.reserve(group_exprs.size() + agg_exprs.size() + gfuncs.size());
	unified_types.reserve(group_exprs.size() + agg_exprs.size() + gfuncs.size());
	for (size_t g = 0; g < group_exprs.size(); ++g)
	{
		unified_names.push_back(group_names[g]);
		unified_types.push_back(group_types[g]);
	}
	for (size_t a = 0; a < agg_exprs.size(); ++a)
	{
		unified_names.push_back(agg_names[a]);
		unified_types.push_back(agg_exprs[a]->return_type);
	}
	for (size_t f = 0; f < gfuncs.size(); ++f)
	{
		unified_names.push_back("grouping" + std::to_string(f + 1));
		unified_types.push_back(core::LogicalType::Integer());
	}
	const bool need_dummy_col = unified_names.empty();
	if (need_dummy_col)
	{
		unified_names.push_back("__dummy");
		unified_types.push_back(core::LogicalType::Integer());
	}

	auto record_replacements = [&](TableIndex out_ti) {
		for (size_t g = 0; g < group_types.size(); ++g)
		{
			out_replacements[{old_group_ti.index, g}] =
				ColumnBinding{out_ti, ProjectionIndex{g}};
		}
		const size_t agg_base = group_types.size();
		for (size_t a = 0; a < agg_names.size(); ++a)
		{
			out_replacements[{old_agg_ti.index, a}] =
				ColumnBinding{out_ti, ProjectionIndex{agg_base + a}};
		}
		const size_t gf_base = agg_base + agg_names.size();
		for (size_t f = 0; f < gfuncs.size(); ++f)
		{
			out_replacements[{old_gfunc_ti.index, f}] =
				ColumnBinding{out_ti, ProjectionIndex{gf_base + f}};
		}
	};

	auto extract_union_table_index = [](const LogicalOperator *op) -> TableIndex {
		if (op->type == LogicalOperatorType::LOGICAL_SET_OPERATION)
			return static_cast<const LogicalSetOperation *>(op)->table_index;
		return static_cast<const LogicalProjection *>(op)->table_index;
	};

	const bool all_gsets_empty = std::all_of(
		gsets.begin(), gsets.end(), [](const std::set<size_t> &s) { return s.empty(); });
	if (agg_exprs.empty() && all_gsets_empty)
	{
		std::unique_ptr<LogicalOperator> union_tree;
		for (size_t s = 0; s < gsets.size(); ++s)
		{
			auto proj_s = std::make_unique<LogicalProjection>(TableIndex{next_table_index++});
			for (size_t g = 0; g < group_types.size(); ++g)
			{
				proj_s->expressions.push_back(
					std::make_unique<BoundConstantExpression>(core::Value::Null(group_types[g])));
			}
			for (size_t f = 0; f < gfuncs.size(); ++f)
			{
				int32_t mask_val = 0;
				for (size_t g_idx : gfuncs[f])
				{
					(void) g_idx;
					mask_val = (mask_val << 1) | 1;
				}
				proj_s->expressions.push_back(MakeInt32Const(mask_val));
			}
			if (need_dummy_col)
				proj_s->expressions.push_back(MakeInt32Const(1));
			proj_s->output_names = unified_names;
			proj_s->children.push_back(
				std::make_unique<LogicalDummyScan>(TableIndex{next_table_index++}));
			if (!union_tree)
			{
				union_tree = std::move(proj_s);
			}
			else
			{
				auto setop = std::make_unique<LogicalSetOperation>(
					TableIndex{next_table_index++}, SetOperationType::UNION, true);
				setop->output_names = unified_names;
				setop->output_types = unified_types;
				setop->children.push_back(std::move(union_tree));
				setop->children.push_back(std::move(proj_s));
				union_tree = std::move(setop);
			}
		}
		record_replacements(extract_union_table_index(union_tree.get()));
		return union_tree;
	}

	if (can_chain_rollup())
	{
		std::vector<size_t> ord(gsets.size());
		for (size_t i = 0; i < gsets.size(); ++i)
			ord[i] = i;
		std::stable_sort(ord.begin(), ord.end(), [&](size_t a, size_t b) {
			return gsets[a].size() > gsets[b].size();
		});

		struct RollupAggPlan {
			std::string combine_fn;
			core::BoundAggregateFunction combine_agg{};
			core::LogicalType sum_type = core::LogicalType::Invalid();
			core::LogicalType final_type = core::LogicalType::Invalid();
			bool is_avg = false;
			size_t sum_idx = 0;
			size_t cnt_idx = 0;
		};
		std::vector<RollupAggPlan> agg_plans(agg_exprs.size());
		size_t n_partial_aggs = 0;
		for (size_t a = 0; a < agg_exprs.size(); ++a)
		{
			const auto *ba = static_cast<const BoundAggregateExpression *>(agg_exprs[a].get());
			agg_plans[a].final_type = ba->return_type;
			if (ba->bound_agg.IsAvg())
			{
				agg_plans[a].combine_fn = "sum";
				agg_plans[a].is_avg = true;
				const core::LogicalType &arg_lt = ba->children[0]->return_type;
				if (arg_lt.id == core::LogicalTypeId::DECIMAL)
					agg_plans[a].sum_type = core::LogicalType::Decimal(38, arg_lt.scale);
				else if (arg_lt.IsIntegral())
					agg_plans[a].sum_type = core::LogicalType::Decimal(38, 0);
				else
					agg_plans[a].sum_type = core::LogicalType::Double();
				agg_plans[a].combine_agg = core::AggregateRegistry::Instance().Resolve(
					"sum", {agg_plans[a].sum_type}, false, agg_plans[a].sum_type);
				agg_plans[a].sum_idx = n_partial_aggs++;
				agg_plans[a].cnt_idx = n_partial_aggs++;
			}
			else
			{
				agg_plans[a].combine_fn = ba->function_name;
				agg_plans[a].sum_type = ba->return_type;
				auto resolved = core::AggregateRegistry::Instance().Resolve(
					ba->function_name, {agg_plans[a].sum_type}, false, agg_plans[a].sum_type);
				agg_plans[a].combine_agg = resolved.IsValid() ? std::move(resolved) : ba->bound_agg;
				agg_plans[a].sum_idx = n_partial_aggs++;
			}
		}

		const size_t n_levels = ord.size();
		std::vector<std::unique_ptr<LogicalMaterializedCTE>> ctes;
		ctes.reserve(n_levels - 1);
		std::vector<TableIndex> cte_tis(n_levels - 1);
		std::vector<std::string> cte_names(n_levels - 1);
		std::vector<std::vector<std::string>> cte_out_names(n_levels - 1);
		std::vector<std::vector<ColumnTypeInfo>> cte_out_types(n_levels - 1);
		std::vector<std::vector<ssize_t>> level_group_pos(
			n_levels, std::vector<ssize_t>(group_exprs.size(), -1));
		std::vector<size_t> level_ngroups(n_levels, 0);
		std::unique_ptr<LogicalAggregate> last_agg;

		const std::map<BindingKey, ColumnBinding> empty_bmap;
		for (size_t lvl = 0; lvl < n_levels; ++lvl)
		{
			const auto &gset = gsets[ord[lvl]];
			const TableIndex l_grp_ti{next_table_index++};
			const TableIndex l_agg_ti{next_table_index++};
			auto agg_l = std::make_unique<LogicalAggregate>(l_grp_ti, l_agg_ti);

			if (lvl == 0)
			{
				for (size_t g = 0; g < group_exprs.size(); ++g)
				{
					if (gset.find(g) != gset.end())
					{
						level_group_pos[lvl][g] = static_cast<ssize_t>(agg_l->groups.size());
						agg_l->groups.push_back(std::move(group_exprs[g]));
						agg_l->group_names.push_back(group_names[g]);
					}
				}
				for (size_t a = 0; a < agg_exprs.size(); ++a)
				{
					auto *orig = static_cast<BoundAggregateExpression *>(agg_exprs[a].get());
					if (agg_plans[a].is_avg)
					{
						auto partial_sum_agg = core::AggregateRegistry::Instance().Resolve(
							"sum", {orig->children[0]->return_type}, false, agg_plans[a].sum_type);
						auto partial_cnt_agg = core::AggregateRegistry::Instance().Resolve(
							"count", {orig->children[0]->return_type}, false, core::LogicalType::Bigint());
						auto sum_expr = std::make_unique<BoundAggregateExpression>(
							"sum", std::move(partial_sum_agg), false, agg_plans[a].sum_type);
						auto cnt_expr = std::make_unique<BoundAggregateExpression>(
							"count", std::move(partial_cnt_agg), false, core::LogicalType::Bigint());
						cnt_expr->children.push_back(
							CloneExpressionWithBindingReplacements(orig->children[0].get(), empty_bmap));
						sum_expr->children.push_back(std::move(orig->children[0]));
						agg_l->expressions.push_back(std::move(sum_expr));
						agg_l->aggregate_names.push_back(agg_names[a] + "__sum");
						agg_l->expressions.push_back(std::move(cnt_expr));
						agg_l->aggregate_names.push_back(agg_names[a] + "__cnt");
					}
					else
					{
						agg_l->expressions.push_back(std::move(agg_exprs[a]));
						agg_l->aggregate_names.push_back(agg_names[a]);
					}
				}
				agg_l->children.push_back(std::move(input));
			}
			else
			{
				const size_t prev = lvl - 1;
				const TableIndex scan_ti{next_table_index++};
				auto prev_ref = std::make_unique<LogicalCTERef>(
					scan_ti, cte_tis[prev], cte_names[prev]);
				prev_ref->output_names = cte_out_names[prev];
				prev_ref->output_types = cte_out_types[prev];

				for (size_t g = 0; g < group_types.size(); ++g)
				{
					if (gset.find(g) != gset.end())
					{
						const size_t prev_col = static_cast<size_t>(level_group_pos[prev][g]);
						level_group_pos[lvl][g] = static_cast<ssize_t>(agg_l->groups.size());
						agg_l->groups.push_back(std::make_unique<BoundColumnRefExpression>(
							ColumnBinding{scan_ti, ProjectionIndex{prev_col}},
							"rollup",
							group_names[g],
							group_types[g]));
						agg_l->group_names.push_back(group_names[g]);
					}
				}
				const size_t prev_agg_base = level_ngroups[prev];
				for (size_t a = 0; a < agg_plans.size(); ++a)
				{
					const auto &plan = agg_plans[a];
					auto comb = std::make_unique<BoundAggregateExpression>(
						plan.combine_fn, plan.combine_agg, false, plan.sum_type);
					comb->children.push_back(std::make_unique<BoundColumnRefExpression>(
						ColumnBinding{scan_ti, ProjectionIndex{prev_agg_base + plan.sum_idx}},
						"rollup",
						plan.is_avg ? (agg_names[a] + "__sum") : agg_names[a],
						plan.sum_type));
					agg_l->expressions.push_back(std::move(comb));
					agg_l->aggregate_names.push_back(
						plan.is_avg ? (agg_names[a] + "__sum") : agg_names[a]);
					if (plan.is_avg)
					{
						auto cnt_comb_agg = core::AggregateRegistry::Instance().Resolve(
							"sum", {core::LogicalType::Bigint()}, false, core::LogicalType::Bigint());
						auto cnt_comb = std::make_unique<BoundAggregateExpression>(
							"sum", std::move(cnt_comb_agg), false, core::LogicalType::Bigint());
						cnt_comb->children.push_back(std::make_unique<BoundColumnRefExpression>(
							ColumnBinding{scan_ti, ProjectionIndex{prev_agg_base + plan.cnt_idx}},
							"rollup",
							agg_names[a] + "__cnt",
							core::LogicalType::Bigint()));
						agg_l->expressions.push_back(std::move(cnt_comb));
						agg_l->aggregate_names.push_back(agg_names[a] + "__cnt");
					}
				}
				agg_l->children.push_back(std::move(prev_ref));
			}

			level_ngroups[lvl] = agg_l->groups.size();
			if (lvl + 1 < n_levels)
			{
				auto mat_proj = std::make_unique<LogicalProjection>(TableIndex{next_table_index++});
				std::vector<ColumnTypeInfo> out_types;
				for (size_t k = 0; k < agg_l->groups.size(); ++k)
				{
					const core::LogicalType gt = agg_l->groups[k]->return_type;
					mat_proj->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
						ColumnBinding{agg_l->group_index, ProjectionIndex{k}},
						"group",
						agg_l->group_names[k],
						gt));
					mat_proj->output_names.push_back(agg_l->group_names[k]);
					out_types.emplace_back(gt);
				}
				for (size_t k = 0; k < agg_l->expressions.size(); ++k)
				{
					const core::LogicalType at = agg_l->expressions[k]->return_type;
					mat_proj->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
						ColumnBinding{agg_l->aggregate_index, ProjectionIndex{k}},
						"agg",
						agg_l->aggregate_names[k],
						at));
					mat_proj->output_names.push_back(agg_l->aggregate_names[k]);
					out_types.emplace_back(at);
				}
				if (mat_proj->expressions.empty())
				{
					mat_proj->expressions.push_back(MakeInt32Const(1));
					mat_proj->output_names.push_back("__dummy");
					out_types.emplace_back(core::LogicalType::Integer());
				}
				mat_proj->children.push_back(std::move(agg_l));

				const TableIndex cte_ti{next_table_index++};
				std::string cte_name = "__yaap_rollup_" + std::to_string(cte_ti.index);
				auto cte_l = std::make_unique<LogicalMaterializedCTE>(cte_ti, cte_name);
				cte_l->output_names = mat_proj->output_names;
				for (size_t k = 0; k < mat_proj->expressions.size(); ++k)
					cte_l->output_bindings.push_back(ColumnBinding{mat_proj->table_index, ProjectionIndex{k}});
				cte_tis[lvl] = cte_ti;
				cte_names[lvl] = cte_name;
				cte_out_names[lvl] = cte_l->output_names;
				cte_out_types[lvl] = std::move(out_types);
				cte_l->children.push_back(std::move(mat_proj));
				ctes.push_back(std::move(cte_l));
			}
			else
			{
				last_agg = std::move(agg_l);
			}
		}

		std::unique_ptr<LogicalOperator> union_tree;
		for (size_t lvl = 0; lvl < n_levels; ++lvl)
		{
			const auto &gset = gsets[ord[lvl]];
			auto proj_s = std::make_unique<LogicalProjection>(TableIndex{next_table_index++});
			std::unique_ptr<LogicalOperator> branch_in;
			TableIndex grp_ti{};
			TableIndex agg_ti{};
			size_t agg_col_offset = 0;

			if (lvl + 1 < n_levels)
			{
				const TableIndex scan_ti{next_table_index++};
				auto cte_ref = std::make_unique<LogicalCTERef>(
					scan_ti, cte_tis[lvl], cte_names[lvl]);
				cte_ref->output_names = cte_out_names[lvl];
				cte_ref->output_types = cte_out_types[lvl];
				grp_ti = scan_ti;
				agg_ti = scan_ti;
				agg_col_offset = level_ngroups[lvl];
				branch_in = std::move(cte_ref);
			}
			else
			{
				grp_ti = last_agg->group_index;
				agg_ti = last_agg->aggregate_index;
				agg_col_offset = 0;
				branch_in = std::move(last_agg);
			}

			for (size_t g = 0; g < group_types.size(); ++g)
			{
				if (level_group_pos[lvl][g] >= 0)
				{
					proj_s->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
						ColumnBinding{grp_ti, ProjectionIndex{static_cast<size_t>(level_group_pos[lvl][g])}},
						"group",
						group_names[g],
						group_types[g]));
				}
				else
				{
					proj_s->expressions.push_back(
						std::make_unique<BoundConstantExpression>(core::Value::Null(group_types[g])));
				}
			}
			for (size_t a = 0; a < agg_plans.size(); ++a)
			{
				const auto &plan = agg_plans[a];
				if (plan.is_avg)
				{
					auto sum_ref = std::make_unique<BoundColumnRefExpression>(
						ColumnBinding{agg_ti, ProjectionIndex{agg_col_offset + plan.sum_idx}},
						"agg",
						agg_names[a] + "__sum",
						plan.sum_type);
					auto cnt_ref = std::make_unique<BoundColumnRefExpression>(
						ColumnBinding{agg_ti, ProjectionIndex{agg_col_offset + plan.cnt_idx}},
						"agg",
						agg_names[a] + "__cnt",
						core::LogicalType::Bigint());
					auto zero_i8 = std::make_unique<BoundConstantExpression>(core::Value::Bigint(0));
					auto nbf = core::FunctionRegistry::Instance().MakeNativeBoundFunction(
						core::NativeKernelId::kNullIf,
						"nullif",
						{core::LogicalType::Bigint(), core::LogicalType::Bigint()},
						core::LogicalType::Bigint());
					auto nullif_fn = std::make_unique<BoundFunctionExpression>(
						"nullif", std::move(nbf), core::LogicalType::Bigint());
					nullif_fn->children.push_back(std::move(cnt_ref));
					nullif_fn->children.push_back(std::move(zero_i8));
					std::unique_ptr<Expression> num_expr = std::move(sum_ref);
					std::unique_ptr<Expression> den_expr = std::move(nullif_fn);
					if (plan.final_type.id == core::LogicalTypeId::DECIMAL)
					{
						if (num_expr->return_type.IsIntegral())
							num_expr = MakeIntegralToDec38ZeroCast(std::move(num_expr));
						den_expr = MakeIntegralToDec38ZeroCast(std::move(den_expr));
						const int8_t div_scale = static_cast<int8_t>(plan.final_type.scale + 1);
						const core::LogicalType div_lt = core::LogicalType::Decimal(38, div_scale);
						auto div_bf = core::FunctionRegistry::Instance().MakeNativeBoundFunction(
							core::NativeKernelId::kDivDec,
							"/",
							{num_expr->return_type, den_expr->return_type},
							div_lt);
						auto div_fn = std::make_unique<BoundFunctionExpression>(
							"/", std::move(div_bf), div_lt);
						div_fn->children.push_back(std::move(num_expr));
						div_fn->children.push_back(std::move(den_expr));
						auto rnd_bf = core::FunctionRegistry::Instance().MakeNativeBoundFunction(
							core::NativeKernelId::kRoundDec,
							"round",
							{div_lt},
							plan.final_type,
							core::KernelBindData::RoundDigits(plan.final_type.scale));
						auto rnd_fn = std::make_unique<BoundFunctionExpression>(
							"round", std::move(rnd_bf), plan.final_type);
						rnd_fn->children.push_back(std::move(div_fn));
						proj_s->expressions.push_back(std::move(rnd_fn));
					}
					else
					{
						if (plan.final_type.IsFloatingPoint() &&
							!num_expr->return_type.IsFloatingPoint())
						{
							num_expr = MakeNumericToDoubleCast(std::move(num_expr));
						}
						proj_s->expressions.push_back(
							MakeBoundBinaryArith("/", std::move(num_expr), std::move(den_expr)));
					}
				}
				else
				{
					proj_s->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
						ColumnBinding{agg_ti, ProjectionIndex{agg_col_offset + plan.sum_idx}},
						"agg",
						agg_names[a],
						plan.final_type));
				}
			}
			for (size_t f = 0; f < gfuncs.size(); ++f)
			{
				int32_t mask_val = 0;
				for (size_t g_idx : gfuncs[f])
					mask_val = (mask_val << 1) | (gset.find(g_idx) != gset.end() ? 0 : 1);
				proj_s->expressions.push_back(MakeInt32Const(mask_val));
			}
			if (need_dummy_col)
				proj_s->expressions.push_back(MakeInt32Const(1));
			proj_s->output_names = unified_names;
			proj_s->children.push_back(std::move(branch_in));

			if (!union_tree)
			{
				union_tree = std::move(proj_s);
			}
			else
			{
				auto setop = std::make_unique<LogicalSetOperation>(
					TableIndex{next_table_index++}, SetOperationType::UNION, true);
				setop->output_names = unified_names;
				setop->output_types = unified_types;
				setop->children.push_back(std::move(union_tree));
				setop->children.push_back(std::move(proj_s));
				union_tree = std::move(setop);
			}
		}

		record_replacements(extract_union_table_index(union_tree.get()));
		std::unique_ptr<LogicalOperator> wrapped = std::move(union_tree);
		for (size_t i = ctes.size(); i > 0; --i)
		{
			auto &cte_node = ctes[i - 1];
			cte_node->children.push_back(std::move(wrapped));
			wrapped = std::move(cte_node);
		}
		return wrapped;
	}

	/* General GROUPING SETS fallback: materialize input once in a CTE. */
	std::vector<const BoundColumnRefExpression *> input_refs;
	std::set<BindingKey> seen_input_refs;
	for (const auto &ge : group_exprs)
		CollectOrderedInputColRefs(ge.get(), input_refs, seen_input_refs);
	for (const auto &ae : agg_exprs)
		CollectOrderedInputColRefs(ae.get(), input_refs, seen_input_refs);

	auto input_proj = std::make_unique<LogicalProjection>(TableIndex{next_table_index++});
	std::vector<ColumnTypeInfo> cte_types;
	if (input_refs.empty())
	{
		input_proj->expressions.push_back(MakeInt32Const(1));
		input_proj->output_names.push_back("__dummy");
		cte_types.emplace_back(core::LogicalType::Integer());
	}
	else
	{
		for (const auto *ref : input_refs)
		{
			input_proj->output_names.push_back(
				ref->column_name.empty()
					? "col" + std::to_string(input_proj->output_names.size() + 1)
					: ref->column_name);
			cte_types.emplace_back(ref->return_type);
			input_proj->expressions.push_back(ref->Clone());
		}
	}
	input_proj->children.push_back(std::move(input));

	const TableIndex cte_ti{next_table_index++};
	const std::string cte_name = "__yaap_gset_" + std::to_string(cte_ti.index);
	auto cte = std::make_unique<LogicalMaterializedCTE>(cte_ti, cte_name);
	cte->output_names = input_proj->output_names;
	for (size_t k = 0; k < input_proj->expressions.size(); ++k)
		cte->output_bindings.push_back(ColumnBinding{input_proj->table_index, ProjectionIndex{k}});
	cte->children.push_back(std::move(input_proj));

	std::unique_ptr<LogicalOperator> union_tree;
	for (size_t s = 0; s < gsets.size(); ++s)
	{
		const auto &gset = gsets[s];
		const TableIndex scan_ti{next_table_index++};
		auto cte_ref = std::make_unique<LogicalCTERef>(scan_ti, cte_ti, cte_name);
		cte_ref->output_names = cte->output_names;
		cte_ref->output_types = cte_types;

		std::map<BindingKey, ColumnBinding> bmap;
		for (size_t k = 0; k < input_refs.size(); ++k)
		{
			bmap[ToBindingKey(input_refs[k]->binding)] =
				ColumnBinding{scan_ti, ProjectionIndex{k}};
		}

		const TableIndex s_grp_ti{next_table_index++};
		const TableIndex s_agg_ti{next_table_index++};
		auto agg_s = std::make_unique<LogicalAggregate>(s_grp_ti, s_agg_ti);
		std::vector<ssize_t> group_pos(group_exprs.size(), -1);
		for (size_t g = 0; g < group_exprs.size(); ++g)
		{
			if (gset.find(g) != gset.end())
			{
				group_pos[g] = static_cast<ssize_t>(agg_s->groups.size());
				auto cloned_g = CloneExpressionWithBindingReplacements(group_exprs[g].get(), bmap);
				if (!cloned_g)
					throw UnsupportedQueryException("Unsupported expression inside GROUPING SETS");
				agg_s->groups.push_back(std::move(cloned_g));
				agg_s->group_names.push_back(group_names[g]);
			}
		}
		for (size_t a = 0; a < agg_exprs.size(); ++a)
		{
			auto cloned_a = CloneExpressionWithBindingReplacements(agg_exprs[a].get(), bmap);
			if (!cloned_a)
				throw UnsupportedQueryException("Unsupported aggregate expression inside GROUPING SETS");
			agg_s->expressions.push_back(std::move(cloned_a));
			agg_s->aggregate_names.push_back(agg_names[a]);
		}
		agg_s->children.push_back(std::move(cte_ref));

		auto proj_s = std::make_unique<LogicalProjection>(TableIndex{next_table_index++});
		for (size_t g = 0; g < group_exprs.size(); ++g)
		{
			if (group_pos[g] >= 0)
			{
				proj_s->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
					ColumnBinding{agg_s->group_index, ProjectionIndex{static_cast<size_t>(group_pos[g])}},
					"group",
					group_names[g],
					group_types[g]));
			}
			else
			{
				proj_s->expressions.push_back(
					std::make_unique<BoundConstantExpression>(core::Value::Null(group_types[g])));
			}
		}
		for (size_t a = 0; a < agg_exprs.size(); ++a)
		{
			proj_s->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{agg_s->aggregate_index, ProjectionIndex{a}},
				"agg",
				agg_names[a],
				agg_exprs[a]->return_type));
		}
		for (size_t f = 0; f < gfuncs.size(); ++f)
		{
			int32_t mask_val = 0;
			for (size_t g_idx : gfuncs[f])
				mask_val = (mask_val << 1) | (gset.find(g_idx) != gset.end() ? 0 : 1);
			proj_s->expressions.push_back(MakeInt32Const(mask_val));
		}
		if (need_dummy_col)
			proj_s->expressions.push_back(MakeInt32Const(1));
		proj_s->output_names = unified_names;
		proj_s->children.push_back(std::move(agg_s));

		if (!union_tree)
		{
			union_tree = std::move(proj_s);
		}
		else
		{
			auto setop = std::make_unique<LogicalSetOperation>(
				TableIndex{next_table_index++}, SetOperationType::UNION, true);
			setop->output_names = unified_names;
			setop->output_types = unified_types;
			setop->children.push_back(std::move(union_tree));
			setop->children.push_back(std::move(proj_s));
			union_tree = std::move(setop);
		}
	}

	record_replacements(extract_union_table_index(union_tree.get()));
	cte->children.push_back(std::move(union_tree));
	return cte;
}

void
LowerGroupingSetsNode(std::unique_ptr<LogicalOperator> &op,
					  LogicalOperator *plan_root,
					  size_t &next_table_index)
{
	if (!op)
		return;
	for (auto &ch : op->children)
		LowerGroupingSetsNode(ch, plan_root, next_table_index);

	if (op->type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY)
	{
		auto *agg = static_cast<LogicalAggregate *>(op.get());
		if (!agg->grouping_sets.empty() || !agg->grouping_functions.empty())
		{
			std::map<BindingKey, ColumnBinding> replacements;
			const bool was_root = (op.get() == plan_root);
			op = LowerSingleGroupingSetsAggregate(std::move(op), next_table_index, replacements);
			if (was_root)
				plan_root = op.get();
			if (!replacements.empty() && plan_root != nullptr)
				RemapPlanColumnBindings(plan_root, replacements, /*skip_subtree=*/op.get());
		}
	}
}

}  // namespace

void
LowerGroupingSetsInPlan(std::unique_ptr<LogicalOperator> &plan,
						size_t &next_table_index)
{
	if (!plan)
		return;
	LowerGroupingSetsNode(plan, plan.get(), next_table_index);
}

}  // namespace yaap
