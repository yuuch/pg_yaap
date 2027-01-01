#include "optimizer/planner/lowering/algebraic_plan_lowering.hpp"
#include "functions/aggregate_function.hpp"
#include "functions/function_registry.hpp"
#include "optimizer/analysis/binding_analysis.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/analysis/output_schema.hpp"
#include "optimizer/rewrite/binding_remapper.hpp"

#include <map>
#include <string>
#include <utility>
#include <vector>

namespace yaap {

namespace {

std::unique_ptr<Expression>
MakeIsNullExpr(std::unique_ptr<Expression> child)
{
	const core::LogicalType arg_lt = child ? child->return_type : core::LogicalType::Invalid();
	auto bf = core::FunctionRegistry::Instance().MakeNativeBoundFunction(
		core::NativeKernelId::kIsNull, "is_null", {arg_lt}, core::LogicalType::Boolean());
	auto fn = std::make_unique<BoundFunctionExpression>(
		"is_null", std::move(bf), core::LogicalType::Boolean());
	fn->children.push_back(std::move(child));
	return fn;
}

std::unique_ptr<Expression>
MakeSetOpEquality(std::unique_ptr<Expression> lhs,
				  std::unique_ptr<Expression> rhs,
				  const core::LogicalType &col_type,
				  const char *err_msg)
{
	auto eq = MakeBoundComparison("=", std::move(lhs), std::move(rhs));
	if (!eq->bound_fn.IsValid() && col_type.SupportsByteHashEq())
	{
		eq->bound_fn = core::FunctionRegistry::Instance().MakeNativeBoundFunction(
			core::NativeKernelId::kCmpBytesEqNe,
			"=",
			{col_type, col_type},
			core::LogicalType::Boolean(),
			core::KernelBindData::Cmp(core::CmpKind::EQ));
	}
	if (!eq->bound_fn.IsValid())
		throw UnsupportedQueryException(err_msg);
	return eq;
}

std::unique_ptr<LogicalOperator>
LowerSetOperationNode(std::unique_ptr<LogicalOperator> setop_in,
					  size_t &next_table_index)
{
	auto *setop = static_cast<LogicalSetOperation *>(setop_in.get());
	if (setop->setop_type == SetOperationType::UNION && setop->all)
		return setop_in;
	if (setop->children.size() != 2 || !setop->children[0] || !setop->children[1])
		throw UnsupportedQueryException("LogicalSetOperation requires 2 non-null children");

	const TableIndex preserved_ti = setop->table_index;
	const SetOperationType op_type = setop->setop_type;
	const bool is_all = setop->all;
	std::vector<std::string> out_names = std::move(setop->output_names);
	std::vector<core::LogicalType> common_types = std::move(setop->output_types);
	auto left = std::move(setop->children[0]);
	auto right = std::move(setop->children[1]);

	std::vector<LogicalOutputColumn> left_outputs;
	std::vector<LogicalOutputColumn> right_outputs;
	if (!TryCollectLogicalOutputs(left.get(), left_outputs, /*respect_projected_columns=*/true) ||
		!TryCollectLogicalOutputs(right.get(), right_outputs, /*respect_projected_columns=*/true) ||
		left_outputs.empty() ||
		left_outputs.size() != right_outputs.size())
	{
		throw UnsupportedQueryException("Set operation children must expose equal non-zero width");
	}
	const size_t col_count = left_outputs.size();
	out_names.resize(col_count);
	common_types.resize(col_count);
	for (size_t i = 0; i < col_count; ++i)
	{
		if (out_names[i].empty())
		{
			out_names[i] = !left_outputs[i].name.empty()
				? left_outputs[i].name
				: ("col" + std::to_string(i + 1));
		}
		if (!common_types[i].IsValid())
			common_types[i] = left_outputs[i].type;
	}

	if (op_type == SetOperationType::UNION)
	{
		/* UNION (distinct): inner UNION ALL -> LogicalDistinct -> outer projection
		 * preserving `preserved_ti` for all ancestor bindings. */
		const TableIndex inner_ti{next_table_index++};
		auto inner_union = std::make_unique<LogicalSetOperation>(
			inner_ti, SetOperationType::UNION, /*is_all=*/true);
		inner_union->output_names = out_names;
		inner_union->output_types = common_types;
		inner_union->children.push_back(std::move(left));
		inner_union->children.push_back(std::move(right));

		auto distinct = std::make_unique<LogicalDistinct>();
		distinct->expressions.reserve(col_count);
		for (size_t idx = 0; idx < col_count; ++idx)
		{
			if (!common_types[idx].SupportsHashEq())
				throw UnsupportedQueryException("Unsupported UNION DISTINCT column type");
			distinct->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{inner_ti, ProjectionIndex{idx}},
				"setop",
				out_names[idx],
				common_types[idx]));
		}
		distinct->children.push_back(std::move(inner_union));

		auto out_proj = std::make_unique<LogicalProjection>(preserved_ti);
		out_proj->output_names = out_names;
		out_proj->expressions.reserve(col_count);
		for (size_t idx = 0; idx < col_count; ++idx)
		{
			out_proj->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{inner_ti, ProjectionIndex{idx}},
				"setop",
				out_names[idx],
				common_types[idx]));
		}
		out_proj->children.push_back(std::move(distinct));
		return out_proj;
	}

	const bool is_intersect = (op_type == SetOperationType::INTERSECT);
	if (!is_all)
	{
		auto join_op = std::make_unique<LogicalComparisonJoin>(
			is_intersect ? JOIN_SEMI : JOIN_ANTI);
		join_op->null_keys_match = true;
		for (size_t idx = 0; idx < col_count; ++idx)
		{
			const core::LogicalType &ct = common_types[idx];
			auto lref = std::make_unique<BoundColumnRefExpression>(
				left_outputs[idx].binding, "setop_l", out_names[idx], ct);
			auto rref = std::make_unique<BoundColumnRefExpression>(
				right_outputs[idx].binding, "setop_r", out_names[idx], ct);
			join_op->conditions.push_back(MakeSetOpEquality(
				std::move(lref), std::move(rref), ct, "Unsupported INTERSECT/EXCEPT column type"));
		}
		join_op->children.push_back(std::move(left));
		join_op->children.push_back(std::move(right));

		auto distinct = std::make_unique<LogicalDistinct>();
		distinct->expressions.reserve(col_count);
		for (size_t idx = 0; idx < col_count; ++idx)
		{
			distinct->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
				left_outputs[idx].binding, "setop_l", out_names[idx], common_types[idx]));
		}
		distinct->children.push_back(std::move(join_op));

		auto out_proj = std::make_unique<LogicalProjection>(preserved_ti);
		out_proj->output_names = out_names;
		out_proj->expressions.reserve(col_count);
		for (size_t idx = 0; idx < col_count; ++idx)
		{
			out_proj->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
				left_outputs[idx].binding, "setop_l", out_names[idx], common_types[idx]));
		}
		out_proj->children.push_back(std::move(distinct));
		return out_proj;
	}

	/* INTERSECT ALL / EXCEPT ALL */
	auto make_branch_agg = [&](std::unique_ptr<LogicalOperator> branch,
							   const std::vector<LogicalOutputColumn> &outs,
							   const char *side_tag) -> std::unique_ptr<LogicalAggregate> {
		const TableIndex grp_ti{next_table_index++};
		const TableIndex agg_ti{next_table_index++};
		auto agg = std::make_unique<LogicalAggregate>(grp_ti, agg_ti);
		agg->groups.reserve(col_count);
		agg->group_names.reserve(col_count);
		for (size_t idx = 0; idx < col_count; ++idx)
		{
			agg->groups.push_back(std::make_unique<BoundColumnRefExpression>(
				outs[idx].binding, side_tag, out_names[idx], common_types[idx]));
			agg->group_names.push_back(out_names[idx]);
		}
		bool found_cnt = false;
		auto count_star = core::AggregateRegistry::Instance().Resolve(
			"count", {}, true, core::LogicalType::Bigint(), &found_cnt);
		if (!found_cnt || !count_star.IsValid())
			throw UnsupportedQueryException("count(*) aggregate not registered");
		agg->expressions.push_back(std::make_unique<BoundAggregateExpression>(
			"count", std::move(count_star), false, core::LogicalType::Bigint()));
		agg->aggregate_names.push_back("__setop_cnt");
		agg->children.push_back(std::move(branch));
		return agg;
	};

	auto agg_l = make_branch_agg(std::move(left), left_outputs, "setop_l");
	auto agg_r = make_branch_agg(std::move(right), right_outputs, "setop_r");
	const TableIndex l_grp_tbl = agg_l->group_index;
	const TableIndex l_agg_tbl = agg_l->aggregate_index;
	const TableIndex r_grp_tbl = agg_r->group_index;
	const TableIndex r_agg_tbl = agg_r->aggregate_index;

	auto join_op = std::make_unique<LogicalComparisonJoin>(
		is_intersect ? JOIN_INNER : JOIN_LEFT);
	join_op->null_keys_match = true;
	for (size_t idx = 0; idx < col_count; ++idx)
	{
		const core::LogicalType &ct = common_types[idx];
		auto lref = std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{l_grp_tbl, ProjectionIndex{idx}}, "setop_l", out_names[idx], ct);
		auto rref = std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{r_grp_tbl, ProjectionIndex{idx}}, "setop_r", out_names[idx], ct);
		join_op->conditions.push_back(MakeSetOpEquality(
			std::move(lref), std::move(rref), ct, "Unsupported INTERSECT ALL / EXCEPT ALL column type"));
	}
	join_op->children.push_back(std::move(agg_l));
	join_op->children.push_back(std::move(agg_r));

	auto pre_expand_proj = std::make_unique<LogicalProjection>(TableIndex{next_table_index++});
	pre_expand_proj->expressions.reserve(col_count + 1);
	pre_expand_proj->output_names.reserve(col_count + 1);
	for (size_t idx = 0; idx < col_count; ++idx)
	{
		pre_expand_proj->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{l_grp_tbl, ProjectionIndex{idx}},
			"setop_l",
			out_names[idx],
			common_types[idx]));
		pre_expand_proj->output_names.push_back(out_names[idx]);
	}
	auto make_l_cnt = [&]() {
		return std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{l_agg_tbl, ProjectionIndex{0}},
			"agg",
			"__setop_cnt",
			core::LogicalType::Bigint());
	};
	auto make_r_cnt = [&]() {
		return std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{r_agg_tbl, ProjectionIndex{0}},
			"agg",
			"__setop_cnt",
			core::LogicalType::Bigint());
	};
	auto emit_cnt = std::make_unique<BoundCaseExpression>(core::LogicalType::Bigint());
	if (is_intersect)
	{
		auto cmp_le = MakeBoundComparison("<=", make_l_cnt(), make_r_cnt());
		emit_cnt->case_checks.push_back(CaseCheck{std::move(cmp_le), make_l_cnt()});
		emit_cnt->else_expr = make_r_cnt();
	}
	else
	{
		auto r_is_null = MakeIsNullExpr(make_r_cnt());
		auto l_gt_r = MakeBoundComparison(">", make_l_cnt(), make_r_cnt());
		auto l_sub_r = MakeBoundBinaryArith("-", make_l_cnt(), make_r_cnt());
		auto zero_cnt = std::make_unique<BoundConstantExpression>(core::Value::Bigint(0));
		emit_cnt->case_checks.push_back(CaseCheck{std::move(r_is_null), make_l_cnt()});
		emit_cnt->case_checks.push_back(CaseCheck{std::move(l_gt_r), std::move(l_sub_r)});
		emit_cnt->else_expr = std::move(zero_cnt);
	}
	pre_expand_proj->expressions.push_back(std::move(emit_cnt));
	pre_expand_proj->output_names.push_back("__setop_repeat_cnt");
	pre_expand_proj->children.push_back(std::move(join_op));

	const TableIndex pre_expand_tbl = pre_expand_proj->table_index;
	auto expand = std::make_unique<LogicalExpandRows>();
	expand->repeat_count = std::make_unique<BoundColumnRefExpression>(
		ColumnBinding{pre_expand_tbl, ProjectionIndex{col_count}},
		"proj",
		"__setop_repeat_cnt",
		core::LogicalType::Bigint());
	expand->children.push_back(std::move(pre_expand_proj));

	auto out_proj = std::make_unique<LogicalProjection>(preserved_ti);
	out_proj->output_names = out_names;
	out_proj->expressions.reserve(col_count);
	for (size_t idx = 0; idx < col_count; ++idx)
	{
		out_proj->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{pre_expand_tbl, ProjectionIndex{idx}},
			"setop_l",
			out_names[idx],
			common_types[idx]));
	}
	out_proj->children.push_back(std::move(expand));
	return out_proj;
}

std::unique_ptr<LogicalOperator>
LowerDistinctOnNode(std::unique_ptr<LogicalOperator> dist_in,
					size_t &next_table_index,
					std::map<BindingKey, ColumnBinding> &out_replacements)
{
	auto *dist = static_cast<LogicalDistinct *>(dist_in.get());
	if (dist->children.size() != 1 || !dist->children[0])
		throw UnsupportedQueryException("DISTINCT ON LogicalDistinct requires 1 child");
	if (dist->expressions.empty())
		throw UnsupportedQueryException("DISTINCT ON has no partition keys");

	const LogicalOperator *output_spine = dist->children[0].get();
	while (output_spine != nullptr)
	{
		if (output_spine->type == LogicalOperatorType::LOGICAL_FILTER &&
			output_spine->children.size() == 1 && output_spine->children[0])
		{
			output_spine = output_spine->children[0].get();
			continue;
		}
		if (output_spine->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
			!output_spine->children.empty() && output_spine->children[0])
		{
			const auto *j = static_cast<const LogicalComparisonJoin *>(output_spine);
			if (j->join_type == JOIN_SINGLE || j->join_type == JOIN_MARK ||
				j->join_type == JOIN_SEMI || j->join_type == JOIN_ANTI)
			{
				output_spine = j->children[0].get();
				continue;
			}
		}
		break;
	}

	std::vector<LogicalOutputColumn> inner_outputs;
	if (!TryCollectLogicalOutputs(output_spine, inner_outputs, /*respect_projected_columns=*/true) ||
		inner_outputs.empty())
	{
		throw UnsupportedQueryException("DISTINCT ON requires non-empty input columns");
	}

	auto window = std::make_unique<LogicalWindow>(TableIndex{next_table_index++});
	window->rank_limit = 1;
	window->partitions = std::move(dist->expressions);
	window->orders = std::move(dist->distinct_on_orders);

	WindowExprNode wnode;
	wnode.function_name = "row_number";
	wnode.output_name = "row_number";
	wnode.kind = WindowFunctionKind::ROW_NUMBER;
	wnode.return_type = core::LogicalType::Bigint();
	wnode.frame_mode = WindowFrameMode::RANGE;
	wnode.frame_start = WindowFrameBound::UNBOUNDED_PRECEDING;
	wnode.frame_end = WindowFrameBound::CURRENT_ROW;
	window->window_exprs.push_back(std::move(wnode));
	window->function_names.push_back("row_number");
	window->output_names.push_back("row_number");
	window->children.push_back(std::move(dist->children[0]));

	const TableIndex win_table = window->table_index;
	auto rn_ref = std::make_unique<BoundColumnRefExpression>(
		ColumnBinding{win_table, ProjectionIndex{0}},
		"win",
		"row_number",
		core::LogicalType::Bigint());
	auto one_const = std::make_unique<BoundConstantExpression>(core::Value::Bigint(1));
	auto filter_op = std::make_unique<LogicalFilter>();
	filter_op->expressions.push_back(
		MakeBoundComparison("=", std::move(rn_ref), std::move(one_const)));
	filter_op->children.push_back(std::move(window));

	const TableIndex post_ti{next_table_index++};
	auto post_proj = std::make_unique<LogicalProjection>(post_ti);
	post_proj->expressions.reserve(inner_outputs.size());
	post_proj->output_names.reserve(inner_outputs.size());
	for (size_t i = 0; i < inner_outputs.size(); ++i)
	{
		const auto &col = inner_outputs[i];
		const std::string cname = col.name.empty() ? ("col" + std::to_string(i + 1)) : col.name;
		post_proj->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
			col.binding, "distinct_on", cname, col.type));
		post_proj->output_names.push_back(col.name);
		out_replacements[ToBindingKey(col.binding)] =
			ColumnBinding{post_ti, ProjectionIndex{i}};
	}
	post_proj->children.push_back(std::move(filter_op));
	return post_proj;
}

void
LowerAlgebraicNode(std::unique_ptr<LogicalOperator> &op,
				   LogicalOperator *plan_root,
				   size_t &next_table_index)
{
	if (!op)
		return;
	for (auto &ch : op->children)
		LowerAlgebraicNode(ch, plan_root, next_table_index);

	switch (op->type)
	{
		case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
			auto *agg = static_cast<LogicalAggregate *>(op.get());
			if (agg->groups.empty() &&
				agg->expressions.empty() &&
				agg->grouping_sets.empty() &&
				agg->grouping_functions.empty())
			{
				op = std::make_unique<LogicalDummyScan>(TableIndex{next_table_index++});
			}
			return;
		}
		case LogicalOperatorType::LOGICAL_SET_OPERATION: {
			auto *setop = static_cast<LogicalSetOperation *>(op.get());
			if (setop->setop_type != SetOperationType::UNION || !setop->all)
				op = LowerSetOperationNode(std::move(op), next_table_index);
			return;
		}
		case LogicalOperatorType::LOGICAL_DISTINCT: {
			auto *dist = static_cast<LogicalDistinct *>(op.get());
			if (dist->is_distinct_on)
			{
				std::map<BindingKey, ColumnBinding> replacements;
				const bool was_root = (op.get() == plan_root);
				op = LowerDistinctOnNode(std::move(op), next_table_index, replacements);
				if (was_root)
					plan_root = op.get();
				if (!replacements.empty() && plan_root != nullptr)
					RemapPlanColumnBindings(plan_root, replacements, /*skip_subtree=*/op.get());
			}
			return;
		}
		default:
			return;
	}
}

}  // namespace

void
LowerAlgebraicConstructsInPlan(std::unique_ptr<LogicalOperator> &plan,
							   size_t &next_table_index)
{
	if (!plan)
		return;
	LowerAlgebraicNode(plan, plan.get(), next_table_index);
}

}  // namespace yaap
