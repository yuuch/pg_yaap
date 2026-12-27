#include "compiler/pipeline_compiler_internal.hpp"
#include "compiler/topn_pipeline_opt.hpp"

#include <algorithm>

namespace pg_yaap::compiler_detail {

namespace {

bool
BuildSortKeysFromSpec(const std::vector<Expression *> &orders,
                      const std::vector<bool> &ascending,
                      const std::vector<bool> &nulls_first,
                      const std::vector<yaap::PhysicalOperator::OutputColumn> *outputs,
                      const std::vector<ColumnRef> &cols,
                      const std::vector<ColumnSchema> &schema,
                      std::vector<SortKeyDesc> &out)
{
	out.clear();
	for (size_t i = 0; i < orders.size(); ++i)
	{
		const auto *col_expr = dynamic_cast<const BoundColumnRefExpression *>(orders[i]);
		uint16_t output_col_idx = UINT16_MAX;
		if (col_expr == nullptr)
		{
			if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
				pg_yaap::host_ops::TraceLogf("pg_yaap: optimizer order rejected: order expr %zu is not a column ref", i);
			return false;
		}
		const ColumnSchema *col = nullptr;
		ColumnRef ref{};
		if ((LookupNamedExprInputColumn(col_expr, outputs, cols, schema, ref, col) && col != nullptr) ||
		    (LookupBindingColumn(col_expr->binding, cols, schema, ref, col) && col != nullptr))
		{
			for (size_t col_idx = 0; col_idx < cols.size() && col_idx < schema.size(); ++col_idx)
			{
				if (cols[col_idx] == ref)
				{
					output_col_idx = static_cast<uint16_t>(col_idx);
					break;
				}
			}
		}
		if (col == nullptr || output_col_idx == UINT16_MAX)
		{
			if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
			{
				pg_yaap::host_ops::TraceLogf("pg_yaap: optimizer order rejected: order expr %zu binding=(%zu,%zu) not found in output cols=%zu schema=%zu",
				     i,
				     col_expr->binding.table_index.index,
				     col_expr->binding.column_index.index,
				     cols.size(),
				     schema.size());
			}
			return false;
		}
		const bool asc = (i < ascending.size()) ? ascending[i] : true;
		const bool nf = (i < nulls_first.size()) ? nulls_first[i] : !asc;
		const uint32_t sort_coll = NormalizeSortCollationOid(col_expr->return_type, col->logical_type);
		out.push_back(SortKeyDesc{sort_coll, output_col_idx, asc, nf, 0});
	}
	return true;
}

bool
ResolveLimitClauseOperands(const Expression *limit_count_expr,
                           const Expression *limit_offset_expr,
                           LoweringContext &lctx,
                           bool &out_has_limit,
                           uint64_t &out_limit_count,
                           uint64_t &out_limit_offset,
                           uint16_t &out_limit_param_slot,
                           uint16_t &out_offset_param_slot)
{
	out_limit_param_slot = UINT16_MAX;
	out_offset_param_slot = UINT16_MAX;
	out_has_limit = false;
	out_limit_count = 0;
	out_limit_offset = 0;

	const auto *inner_cnt = yaap::core::UnwrapLimitCoercionExpr(limit_count_expr);
	if (inner_cnt != nullptr &&
	    inner_cnt->type == ExpressionType::BOUND_PARAM &&
	    inner_cnt->return_type.IsIntegral() &&
	    lctx.runtime_param_binder != nullptr &&
	    (*lctx.runtime_param_binder))
	{
		uint32_t slot = 0;
		yaap::core::LogicalType bound_lt{};
		if (!(*lctx.runtime_param_binder)(*inner_cnt, slot, bound_lt) || slot >= UINT16_MAX)
			return false;
		out_limit_param_slot = static_cast<uint16_t>(slot);
		out_has_limit = true;
	}
	else if (!TryParseLimitCountSpec(limit_count_expr, out_has_limit, out_limit_count, lctx.runtime_resolver))
	{
		return false;
	}

	const auto *inner_off = yaap::core::UnwrapLimitCoercionExpr(limit_offset_expr);
	if (inner_off != nullptr &&
	    inner_off->type == ExpressionType::BOUND_PARAM &&
	    inner_off->return_type.IsIntegral() &&
	    lctx.runtime_param_binder != nullptr &&
	    (*lctx.runtime_param_binder))
	{
		uint32_t slot = 0;
		yaap::core::LogicalType bound_lt{};
		if (!(*lctx.runtime_param_binder)(*inner_off, slot, bound_lt) || slot >= UINT16_MAX)
			return false;
		out_offset_param_slot = static_cast<uint16_t>(slot);
	}
	else if (!TryParseLimitOffsetSpec(limit_offset_expr, out_limit_offset, lctx.runtime_resolver))
	{
		return false;
	}
	return true;
}

}  // namespace

bool
CompileOrderByNode(const PhysicalOrderBy &order,
                   LoweringContext &lctx,
                   CompiledStream &out)
{
	if (order.children.size() != 1 || order.children[0] == nullptr)
		return false;

	bool has_limit = false;
	uint64_t limit_count = 0;
	uint64_t limit_offset = 0;
	uint16_t limit_param_slot = UINT16_MAX;
	uint16_t offset_param_slot = UINT16_MAX;
	if (order.HasLimitClause())
	{
		if (!ResolveLimitClauseOperands(
				order.limit_count, order.limit_offset, lctx,
				has_limit, limit_count, limit_offset,
				limit_param_slot, offset_param_slot))
			return false;
	}

	CompiledStream child;
	if (!CompileOptimizerNode(*order.children[0], lctx, child) || !child.valid())
	{
		if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
			pg_yaap::host_ops::TraceLogf("pg_yaap: optimizer order rejected: child compilation failed");
		return false;
	}

	std::vector<SortKeyDesc> sort_keys;
	if (!BuildSortKeysFromSpec(
			order.orders, order.ascending, order.nulls_first,
			&child.outputs, child.cols, child.schema, sort_keys))
		return false;

	TupleDataLayoutSpec payload_layout;
	if (!BuildColumnOnlyLayout(child.schema, payload_layout))
		return false;

	auto &arena = lctx.builder->arena();
	const yaap::core::RelOffset payload_layout_off = PackTupleDataLayout(arena, payload_layout);
	const auto sort_keys_slice = arena.AppendSlice(sort_keys.data(), sort_keys.size());
	if (payload_layout_off.empty())
		return false;

	const uint32_t max_rows = std::max<uint32_t>(256u,
		std::min<uint32_t>(16384u,
			std::max<uint32_t>(
				child.estimated_groups,
				static_cast<uint32_t>(std::min<size_t>(order.estimated_cardinality, 16384u)))));

	pipeline::OpDescriptor desc{};
	desc.kind = pipeline::OpKind::ORDER;
	desc.body.order.sort_keys = sort_keys_slice;
	desc.body.order.n_sort_keys = static_cast<uint16_t>(sort_keys.size());
	desc.body.order.key_layout = payload_layout_off;
	desc.body.order.payload_layout = payload_layout_off;
	desc.body.order.limit_count = limit_count;
	desc.body.order.limit_offset = limit_offset;
	desc.body.order.limit_param_slot = limit_param_slot;
	desc.body.order.offset_param_slot = offset_param_slot;
	if (!order.HasLimitClause() || (!has_limit && limit_param_slot == UINT16_MAX))
		desc.body.order.limit_mode = pipeline::OrderLimitMode::NONE;
	else
		desc.body.order.limit_mode = order.WithTies()
			? pipeline::OrderLimitMode::WITH_TIES
			: pipeline::OrderLimitMode::EXACT;
	desc.body.order.max_rows = max_rows;

	child.pipeline_id = lctx.builder->EmitPipelineBreaker(child.pipeline_id, desc);
	out = std::move(child);
	return true;
}

bool
CompileTopNNode(const PhysicalTopN &topn,
                LoweringContext &lctx,
                CompiledStream &out)
{
	if (topn.children.size() != 1 || topn.children[0] == nullptr || lctx.builder == nullptr)
		return false;
	if (topn.limit_count == 0 || topn.limit_offset > UINT64_MAX - topn.limit_count)
		return false;
	const uint64_t keep_rows_u64 = topn.limit_count + topn.limit_offset;
	if (keep_rows_u64 > UINT32_MAX)
		return false;
	const uint32_t keep_rows = static_cast<uint32_t>(keep_rows_u64);

	CompiledStream child;
	if (!CompileOptimizerNode(*topn.children[0], lctx, child) || !child.valid())
		return false;

	auto &arena = lctx.builder->arena();
	CompiledStream topn_stream = child;
	if (!topn.pre_projections.empty())
	{
		yaap::core::ExprProgram pre_prog;
		uint16_t next_slot = NextFreeSlot(child.schema);
		for (const auto &pp : topn.pre_projections)
		{
			ExprCompileResult comp_res{};
			ColumnSchema mapped{};
			if (!CompileOptimizerExpr(
					pp.expr, pre_prog, next_slot,
					&child.outputs, child.cols, child.schema, nullptr,
					comp_res, /*force_new_output_slot=*/true,
					lctx.runtime_resolver, lctx.runtime_param_binder) ||
			    !MapProjectedExprSchema(comp_res.type, lctx.type_registry, comp_res.slot, mapped))
				return false;
			mapped.src_attno = 0;
			topn_stream.cols.push_back(pp.binding);
			topn_stream.schema.push_back(mapped);
			topn_stream.outputs.push_back(yaap::PhysicalOperator::OutputColumn{
				pp.binding, "topn_pre", "ord", comp_res.type});
		}
		if (!pre_prog.exprs.empty())
		{
			pipeline::OpDescriptor pre_proj_desc{};
			pre_proj_desc.kind = pipeline::OpKind::PROJECTION;
			pre_proj_desc.body.project.program = arena.PackExprProgram(pre_prog);
			lctx.builder->AppendMidOp(topn_stream.pipeline_id, pre_proj_desc, false);
		}
	}

	std::vector<SortKeyDesc> sort_keys;
	if (!BuildSortKeysFromSpec(
			topn.orders, topn.ascending, topn.nulls_first,
			&topn_stream.outputs, topn_stream.cols, topn_stream.schema, sort_keys))
		return false;

	TupleDataLayoutSpec payload_layout;
	if (!BuildColumnOnlyLayout(topn_stream.schema, payload_layout))
		return false;
	const yaap::core::RelOffset payload_layout_off = PackTupleDataLayout(arena, payload_layout);
	const yaap::core::RelOffset input_schema_off = PackSchemaDescriptor(arena, topn_stream.schema);
	const auto sort_keys_slice = arena.AppendSlice(sort_keys.data(), sort_keys.size());
	if (payload_layout_off.empty() || input_schema_off.empty())
		return false;

	pipeline::OpDescriptor desc{};
	desc.kind = pipeline::OpKind::TOP_N;
	desc.body.top_n.input_schema = input_schema_off;
	desc.body.top_n.layout = payload_layout_off;
	desc.body.top_n.sort_keys = sort_keys_slice;
	desc.body.top_n.n_sort_keys = static_cast<uint16_t>(sort_keys.size());
	desc.body.top_n.with_ties = topn.with_ties ? 1 : 0;
	desc.body.top_n.max_rows = keep_rows;
	desc.body.top_n.offset_rows = static_cast<uint32_t>(topn.limit_offset);

	const uint32_t producer_pid = topn_stream.pipeline_id;
	topn_stream.pipeline_id = lctx.builder->EmitPipelineBreaker(producer_pid, desc);

	TryAttachSamePipelineTopNFilter(
		topn, topn_stream, sort_keys, payload_layout, producer_pid, lctx);
	TryAttachHashAggTopNPrefixPruning(
		topn, topn_stream, sort_keys, keep_rows, producer_pid, lctx);

	if (!topn.pre_projections.empty())
	{
		out.pipeline_id = topn_stream.pipeline_id;
		out.cols = std::move(child.cols);
		out.schema = std::move(child.schema);
		out.outputs = std::move(child.outputs);
		out.estimated_groups = topn_stream.estimated_groups;
	}
	else
	{
		out = std::move(topn_stream);
	}
	return true;
}

bool
CompileLimitNode(const PhysicalLimit &limit,
                 LoweringContext &lctx,
                 CompiledStream &out)
{
	if (limit.children.size() != 1 || limit.children[0] == nullptr)
		return false;
	if (limit.with_ties)
	{
		if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
			pg_yaap::host_ops::TraceLogf("pg_yaap: optimizer limit rejected: WITH TIES without ORDER BY");
		return false;
	}

	bool has_limit = false;
	uint64_t limit_count = 0;
	uint64_t limit_offset = 0;
	uint16_t limit_param_slot = UINT16_MAX;
	uint16_t offset_param_slot = UINT16_MAX;
	if (!ResolveLimitClauseOperands(
			limit.limit_count, limit.limit_offset, lctx,
			has_limit, limit_count, limit_offset,
			limit_param_slot, offset_param_slot))
		return false;

	std::vector<const PhysicalProjection *> peeled_projs;
	const PhysicalOperator *limit_input = limit.children[0].get();
	while (limit_input != nullptr &&
	       limit_input->type == PhysicalOperatorType::PROJECTION)
	{
		const auto &proj = static_cast<const PhysicalProjection &>(*limit_input);
		if (proj.guards.is_onetime_gate || proj.children.size() != 1 || proj.children[0] == nullptr)
			break;
		peeled_projs.push_back(&proj);
		limit_input = proj.children[0].get();
	}

	CompiledStream child;
	{
		ScopedBoolOverride streaming_guard(
			lctx.under_streaming_limit,
			lctx.under_streaming_limit || has_limit);
		if (!CompileOptimizerNode(*limit_input, lctx, child) || !child.valid())
			return false;
	}

	pipeline::OpDescriptor desc{};
	desc.kind = pipeline::OpKind::LIMIT;
	desc.body.limit.limit_count = limit_count;
	desc.body.limit.limit_offset = limit_offset;
	desc.body.limit.limit_param_slot = limit_param_slot;
	desc.body.limit.offset_param_slot = offset_param_slot;
	desc.body.limit.limit_mode = (limit_param_slot != UINT16_MAX)
		? pipeline::LimitMode::PARAM
		: (has_limit ? pipeline::LimitMode::STATIC : pipeline::LimitMode::NONE);
	lctx.builder->AppendMidOp(child.pipeline_id, desc, true);

	for (auto it = peeled_projs.rbegin(); it != peeled_projs.rend(); ++it)
	{
		CompiledStream proj_stream;
		if (!CompileProjectionFromStream(**it, lctx, child, proj_stream, 0) ||
		    !proj_stream.valid())
			return false;
		child = std::move(proj_stream);
	}
	out = std::move(child);
	return true;
}

bool
CompileExpandRowsNode(const PhysicalExpandRows &expand,
                      LoweringContext &lctx,
                      CompiledStream &out)
{
	if (expand.children.size() != 1 || expand.children[0] == nullptr ||
	    expand.repeat_count == nullptr)
		return false;

	CompiledStream child;
	if (!CompileOptimizerNode(*expand.children[0], lctx, child) ||
	    !child.valid())
		return false;

	const auto *cnt_expr = dynamic_cast<const BoundColumnRefExpression *>(expand.repeat_count);
	if (cnt_expr == nullptr)
		return false;
	ColumnRef cnt_ref{};
	const ColumnSchema *cnt_col = nullptr;
	if (!LookupNamedExprInputColumn(cnt_expr, &child.outputs, child.cols, child.schema, cnt_ref, cnt_col) ||
	    cnt_col == nullptr ||
	    yaap::core::CanonicalBankType(cnt_col->storage_phys) != yaap::core::PhysicalType::INT64)
		return false;

	const yaap::core::RelOffset schema_off = PackSchemaDescriptor(lctx.builder->arena(), child.schema);
	if (schema_off.empty())
		return false;

	pipeline::OpDescriptor desc{};
	desc.kind = pipeline::OpKind::EXPAND_ROWS;
	desc.body.expand_rows.schema = schema_off;
	desc.body.expand_rows.count_slot = cnt_col->chunk_slot;
	lctx.builder->AppendMidOp(child.pipeline_id, desc, false);
	out = std::move(child);
	return true;
}

}  // namespace pg_yaap::compiler_detail
