#include "compiler/pipeline_compiler_internal.hpp"
#include "compiler/topn_pipeline_opt.hpp"

#include <algorithm>

namespace pg_yaap::compiler_detail {

namespace {

bool
PhysicalOperatorDirectExprMayThrow(const PhysicalOperator &op) noexcept
{
	for (const auto &owned : op.expression_storage)
	{
		if (owned != nullptr && !yaap::core::IsGuaranteedNonThrowingExpr(owned.get()))
			return true;
	}
	return false;
}

bool
StreamingSubtreeUnderUnorderedLimitMayThrow(const PhysicalOperator *op) noexcept
{
	if (op == nullptr)
		return false;
	if (PhysicalOperatorDirectExprMayThrow(*op))
		return true;
	switch (op->type)
	{
		case PhysicalOperatorType::ORDER_BY:
		case PhysicalOperatorType::HASH_GROUP_BY:
		case PhysicalOperatorType::DISTINCT:
		case PhysicalOperatorType::WINDOW:
			return false;
		case PhysicalOperatorType::HASH_JOIN:
		{
			const auto &hj = static_cast<const PhysicalHashJoin &>(*op);
			if (op->children.size() != 2)
				return false;
			if (hj.join_type == yaap::JOIN_SINGLE)
				return StreamingSubtreeUnderUnorderedLimitMayThrow(op->children[0].get());
			const PhysicalOperator *probe_child =
				hj.build_left ? op->children[1].get() : op->children[0].get();
			if (StreamingSubtreeUnderUnorderedLimitMayThrow(probe_child))
				return true;
			if (hj.build_output)
			{
				const PhysicalOperator *build_child =
					hj.build_left ? op->children[0].get() : op->children[1].get();
				if (StreamingSubtreeUnderUnorderedLimitMayThrow(build_child))
					return true;
			}
			return false;
		}
		case PhysicalOperatorType::CROSS_PRODUCT:
			return (!op->children.empty() &&
			        StreamingSubtreeUnderUnorderedLimitMayThrow(op->children[0].get())) ||
			       (op->children.size() >= 2 &&
			        StreamingSubtreeUnderUnorderedLimitMayThrow(op->children[1].get()));
		case PhysicalOperatorType::MATERIALIZED_CTE:
			return op->children.size() >= 2 &&
			       StreamingSubtreeUnderUnorderedLimitMayThrow(op->children[1].get());
		case PhysicalOperatorType::RECURSIVE_CTE:
			return op->children.size() >= 3 &&
			       StreamingSubtreeUnderUnorderedLimitMayThrow(op->children[2].get());
		default:
			for (const auto &ch : op->children)
			{
				if (StreamingSubtreeUnderUnorderedLimitMayThrow(ch.get()))
					return true;
			}
			return false;
	}
}

bool
BuildFinalSortKeys(const PhysicalOrderBy &order,
                   const std::vector<yaap::PhysicalOperator::OutputColumn> *outputs,
                   const std::vector<ColumnRef> &cols,
                   const std::vector<ColumnSchema> &schema,
                   std::vector<SortKeyDesc> &out)
{
	out.clear();
	for (size_t i = 0; i < order.orders.size(); ++i)
	{
		const auto *col_expr = dynamic_cast<const BoundColumnRefExpression *>(order.orders[i]);
		uint16_t output_col_idx = UINT16_MAX;
		if (col_expr == nullptr)
		{
			if (pg_yaap_trace_hooks)
				elog(LOG, "pg_yaap: optimizer order rejected: order expr %zu is not a column ref", i);
			return false;
		}
		const ColumnSchema *col = nullptr;
		ColumnRef ref{};
		if (LookupNamedExprInputColumn(col_expr, outputs, cols, schema, ref, col) && col != nullptr)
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
			if (pg_yaap_trace_hooks)
			{
				elog(LOG,
				     "pg_yaap: optimizer order rejected: order expr %zu binding=(%zu,%zu) not found in output cols=%zu schema=%zu",
				     i,
				     col_expr->binding.table_index.index,
				     col_expr->binding.column_index.index,
				     cols.size(),
				     schema.size());
				if (outputs != nullptr)
				{
					for (size_t out_idx = 0; out_idx < outputs->size(); ++out_idx)
						elog(LOG,
						     "pg_yaap: optimizer order output[%zu]=%s.%s binding=(%zu,%zu)",
						     out_idx,
						     (*outputs)[out_idx].table_name.c_str(),
						     (*outputs)[out_idx].column_name.c_str(),
						     (*outputs)[out_idx].binding.table_index.index,
						     (*outputs)[out_idx].binding.column_index.index);
				}
			}
			return false;
		}
		const bool asc = (i < order.ascending.size()) ? order.ascending[i] : true;
		const bool nf = (i < order.nulls_first.size()) ? order.nulls_first[i] : false;
		const Oid sort_coll = NormalizeSortCollationOid(col_expr->return_type, col->logical_type);
		out.push_back(SortKeyDesc{sort_coll, output_col_idx, asc, nf, 0});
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
	CompiledStream child;
	{
		ScopedUnorderedLimitStreamGuard reset_guard(lctx, false);
		if (!CompileOptimizerNode(*order.children[0], lctx, child) || !child.valid())
		{
			if (pg_yaap_trace_hooks)
				elog(LOG, "pg_yaap: optimizer order rejected: child compilation failed");
			return false;
		}
	}
	std::vector<SortKeyDesc> sort_keys;
	if (!BuildFinalSortKeys(order, &child.outputs, child.cols, child.schema, sort_keys))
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
	desc.body.order.limit_count = 0;
	desc.body.order.limit_offset = 0;
	desc.body.order.limit_param_slot = UINT16_MAX;
	desc.body.order.offset_param_slot = UINT16_MAX;
	desc.body.order.limit_with_ties = false;
	desc.body.order.has_limit = false;
	desc.body.order.max_rows = max_rows;
	child.pipeline_id = lctx.builder->EmitPipelineBreaker(child.pipeline_id, desc);
	out = std::move(child);
	return true;
}

bool
CompileLimitNode(const PhysicalLimit &limit,
                 LoweringContext &lctx,
                 CompiledStream &out)
{
	if (limit.children.size() != 1 || limit.children[0] == nullptr)
		return false;
	uint16_t limit_param_slot = UINT16_MAX;
	uint16_t offset_param_slot = UINT16_MAX;
	bool has_limit = false;
	uint64_t limit_count = 0;
	const auto *inner_cnt = yaap::core::UnwrapLimitCoercionExpr(limit.limit_count);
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
		limit_param_slot = static_cast<uint16_t>(slot);
		has_limit = true;
		limit_count = 0;
	}
	else if (!TryParseLimitCountSpec(limit.limit_count, has_limit, limit_count, lctx.runtime_resolver))
	{
		return false;
	}
	uint64_t limit_offset = 0;
	const auto *inner_off = yaap::core::UnwrapLimitCoercionExpr(limit.limit_offset);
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
		offset_param_slot = static_cast<uint16_t>(slot);
		limit_offset = 0;
	}
	else if (!TryParseLimitOffsetSpec(limit.limit_offset, limit_offset, lctx.runtime_resolver))
	{
		return false;
	}
	const bool has_runtime_param =
		(limit_param_slot != UINT16_MAX || offset_param_slot != UINT16_MAX);

	if (IsTopNNode(limit))
	{
		const auto &order = static_cast<const PhysicalOrderBy &>(*limit.children[0]);
		if (!has_runtime_param && has_limit && limit_count == 0)
		{
			CompiledStream child;
			if (!CompileOptimizerNode(*order.children[0], lctx, child) || !child.valid())
				return false;
			pipeline::OpDescriptor desc{};
			desc.kind = pipeline::OpKind::LIMIT;
			desc.body.limit.limit_count = 0;
			desc.body.limit.limit_offset = limit_offset;
			desc.body.limit.limit_param_slot = UINT16_MAX;
			desc.body.limit.offset_param_slot = UINT16_MAX;
			desc.body.limit.has_limit = true;
			lctx.builder->AppendMidOp(child.pipeline_id, desc, true);
			out = std::move(child);
			return true;
		}
		auto &arena = lctx.builder->arena();
		const uint64_t keep_rows_u64 = has_limit
			? ((limit_offset <= UINT64_MAX - limit_count)
				? (limit_count + limit_offset)
				: UINT64_MAX)
			: UINT64_MAX;

		const PhysicalProjection *opt_proj =
			(order.children[0] != nullptr &&
			 order.children[0]->type == PhysicalOperatorType::PROJECTION)
				? static_cast<const PhysicalProjection *>(order.children[0].get())
				: nullptr;
		const bool peel_opt_proj = CanPeelProjectionForLateTopN(
			opt_proj, has_runtime_param, has_limit, limit_count, keep_rows_u64);

		CompiledStream child;
		{
			ScopedUnorderedLimitStreamGuard reset_guard(lctx, false);
			if (peel_opt_proj)
			{
				if (!CompileOptimizerNode(*opt_proj->children[0], lctx, child) || !child.valid())
					return false;
			}
			else
			{
				if (!CompileOptimizerNode(*order.children[0], lctx, child) || !child.valid())
					return false;
			}
		}

		std::vector<SortKeyDesc> sort_keys;
		if (!peel_opt_proj)
		{
			if (!BuildFinalSortKeys(order,
					&child.outputs,
					child.cols,
					child.schema,
					sort_keys))
				return false;
		}

		LateTopNPlan late_plan;
		if (!has_runtime_param && has_limit && limit_count > 0 && keep_rows_u64 <= 4096)
		{
			(void) TryAnalyzeLateMaterializedTopN(
				order, opt_proj, peel_opt_proj, child, sort_keys, lctx, late_plan);
		}

		if (!late_plan.enabled && peel_opt_proj)
		{
			CompiledStream proj_stream;
			if (!CompileProjectionFromStream(*opt_proj, lctx, child, proj_stream, 0) ||
			    !proj_stream.valid())
				return false;
			child = std::move(proj_stream);
			if (!BuildFinalSortKeys(order,
					&child.outputs,
					child.cols,
					child.schema,
					sort_keys))
				return false;
		}

		const std::vector<ColumnSchema> &effective_topn_schema =
			late_plan.enabled ? late_plan.topn_schema : child.schema;
		const std::vector<SortKeyDesc> &effective_sort_keys =
			late_plan.enabled ? late_plan.topn_sort_keys : sort_keys;

		TupleDataLayoutSpec payload_layout;
		if (!BuildColumnOnlyLayout(effective_topn_schema, payload_layout))
			return false;
		const yaap::core::RelOffset payload_layout_off = PackTupleDataLayout(arena, payload_layout);
		const auto sort_keys_slice = arena.AppendSlice(
			effective_sort_keys.data(), effective_sort_keys.size());
		if (payload_layout_off.empty())
			return false;
		const uint64_t topn_fixed_bytes = (keep_rows_u64 <= 65536)
			? (keep_rows_u64 * static_cast<uint64_t>(std::max<uint32_t>(1u, payload_layout.row_width)))
			: UINT64_MAX;
		if (!has_runtime_param && has_limit && limit_count > 0 &&
		    keep_rows_u64 <= 65536 && topn_fixed_bytes <= (8ULL * 1024ULL * 1024ULL))
		{
			const uint32_t keep_rows = static_cast<uint32_t>(keep_rows_u64);
			const yaap::core::RelOffset input_schema_off =
				PackSchemaDescriptor(arena, effective_topn_schema);
			if (input_schema_off.empty())
				return false;

			if (late_plan.enabled)
			{
				return LowerLateMaterializedTopNPipeline(
					limit, opt_proj, peel_opt_proj, late_plan, payload_layout,
					input_schema_off, payload_layout_off, sort_keys_slice,
					keep_rows, limit_offset, lctx, child, out);
			}

			pipeline::OpDescriptor desc{};
			desc.kind = pipeline::OpKind::TOP_N;
			desc.body.top_n.input_schema = input_schema_off;
			desc.body.top_n.layout = payload_layout_off;
			desc.body.top_n.sort_keys = sort_keys_slice;
			desc.body.top_n.n_sort_keys = static_cast<uint16_t>(sort_keys.size());
			desc.body.top_n.with_ties = limit.with_ties ? 1 : 0;
			desc.body.top_n.max_rows = keep_rows;
			desc.body.top_n.offset_rows = static_cast<uint32_t>(limit_offset);
			const uint32_t producer_pid = child.pipeline_id;
			child.pipeline_id = lctx.builder->EmitPipelineBreaker(producer_pid, desc);

			TryAttachSamePipelineTopNFilter(
				order, child, sort_keys, payload_layout, producer_pid, lctx);
			TryAttachHashAggTopNPrefixPruning(
				order, limit, child, sort_keys, keep_rows, producer_pid, lctx);

			out = std::move(child);
			return true;
		}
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
		desc.body.order.limit_with_ties = limit.with_ties;
		desc.body.order.has_limit = has_limit;
		desc.body.order.max_rows = max_rows;
		child.pipeline_id = lctx.builder->EmitPipelineBreaker(child.pipeline_id, desc);
		out = std::move(child);
		return true;
	}

	if (limit.with_ties)
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: optimizer limit rejected: WITH TIES without ORDER BY");
		return false;
	}
	std::vector<const PhysicalProjection *> peeled_projs;
	const PhysicalOperator *limit_input = limit.children[0].get();
	while (limit_input != nullptr &&
	       limit_input->type == PhysicalOperatorType::PROJECTION)
	{
		const auto &proj = static_cast<const PhysicalProjection &>(*limit_input);
		if (proj.is_onetime_gate || proj.children.size() != 1 || proj.children[0] == nullptr)
			break;
		peeled_projs.push_back(&proj);
		limit_input = proj.children[0].get();
	}
	const bool serialize_for_limit =
		PhysicalOperatorDirectExprMayThrow(limit) ||
		StreamingSubtreeUnderUnorderedLimitMayThrow(limit.children[0].get());
	CompiledStream child;
	{
		ScopedUnorderedLimitStreamGuard limit_guard(
			lctx, lctx.in_unordered_throwing_limit_stream || serialize_for_limit);
		if (!CompileOptimizerNode(*limit_input, lctx, child) || !child.valid())
			return false;
	}
	pipeline::OpDescriptor desc{};
	desc.kind = pipeline::OpKind::LIMIT;
	desc.body.limit.limit_count = limit_count;
	desc.body.limit.limit_offset = limit_offset;
	desc.body.limit.limit_param_slot = limit_param_slot;
	desc.body.limit.offset_param_slot = offset_param_slot;
	desc.body.limit.has_limit = has_limit;
	lctx.builder->AppendMidOp(child.pipeline_id, desc, true);
	if (serialize_for_limit)
	{
		lctx.builder->SetMetaPipelineConcurrencyCap(
			child.pipeline_id,
			1u,
			pipeline::kPipelineFlagExclusiveRun |
				pipeline::kPipelineFlagUnorderedLimit);
	}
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
