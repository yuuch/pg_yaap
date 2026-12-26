#include "compiler/topn_pipeline_opt.hpp"

#include <algorithm>

namespace pg_yaap::compiler_detail {

static bool
IsLeadingTopNKeySupported(const ColumnSchema &lead_col,
                          yaap::core::PhysicalType &out_bank) noexcept
{
	out_bank = yaap::core::CanonicalBankType(lead_col.storage_phys);
	return !pg_yaap::pipeline::ColumnSchemaIsDecimal(lead_col) &&
		!pg_yaap::pipeline::ColumnSchemaIsSingleByteChar(lead_col) &&
		(out_bank == yaap::core::PhysicalType::INT8 ||
		 out_bank == yaap::core::PhysicalType::INT16 ||
		 out_bank == yaap::core::PhysicalType::INT32 ||
		 out_bank == yaap::core::PhysicalType::UINT32 ||
		 out_bank == yaap::core::PhysicalType::INT64 ||
		 out_bank == yaap::core::PhysicalType::FLOAT32 ||
		 out_bank == yaap::core::PhysicalType::FLOAT64);
}

static bool
PipelineMidOpsSafeForTopNScanPushdown(const DraftPipeline &pipe) noexcept
{
	for (const pipeline::OpDescriptor &mid : pipe.ops)
	{
		if (mid.kind == pipeline::OpKind::FILTER ||
		    mid.kind == pipeline::OpKind::PROJECTION)
			continue;
		if ((mid.kind == pipeline::OpKind::HASH_JOIN ||
		     mid.kind == pipeline::OpKind::HASH_JOIN_PROBE) &&
		    (mid.body.hash_join.join_mode == pg_yaap::pipeline::HashJoinMatchMode::INNER ||
		     mid.body.hash_join.join_mode == pg_yaap::pipeline::HashJoinMatchMode::SEMI))
			continue;
		return false;
	}
	return true;
}

static bool
TraceColumnRefToTableScan(const PhysicalOperator *root,
                          ColumnRef key_ref,
                          Oid expected_relid,
                          uint16_t &out_attno) noexcept
{
	const PhysicalOperator *cur = root;
	while (cur != nullptr)
	{
		if (cur->type == PhysicalOperatorType::TABLE_SCAN)
		{
			const auto *opt_scan = static_cast<const PhysicalTableScan *>(cur);
			if (opt_scan->relid == expected_relid &&
			    key_ref.table_index == opt_scan->table_index &&
			    key_ref.IsValid())
			{
				out_attno = static_cast<uint16_t>(key_ref.column_index.index + 1);
				return true;
			}
			return false;
		}
		if (cur->type == PhysicalOperatorType::FILTER &&
		    cur->children.size() == 1)
		{
			cur = cur->children[0].get();
			continue;
		}
		if (cur->type == PhysicalOperatorType::PROJECTION &&
		    cur->children.size() == 1)
		{
			const auto *opt_proj = static_cast<const PhysicalProjection *>(cur);
			bool remapped = false;
			for (size_t pi = 0; pi < opt_proj->outputs.size() && pi < opt_proj->select_list.size(); ++pi)
			{
				if (opt_proj->outputs[pi].binding == key_ref)
				{
					const auto *cr = dynamic_cast<const BoundColumnRefExpression *>(opt_proj->select_list[pi]);
					if (cr == nullptr)
						return false;
					key_ref = cr->binding;
					remapped = true;
					break;
				}
			}
			if (key_ref.table_index == opt_proj->table_index && !remapped)
				return false;
			cur = opt_proj->children[0].get();
			continue;
		}
		if (cur->type == PhysicalOperatorType::HASH_JOIN &&
		    cur->children.size() == 2)
		{
			const auto *opt_join = static_cast<const PhysicalHashJoin *>(cur);
			if (opt_join->join_type != yaap::JOIN_INNER &&
			    opt_join->join_type != yaap::JOIN_SEMI)
				return false;
			cur = opt_join->build_left
				? opt_join->children[1].get()
				: opt_join->children[0].get();
			continue;
		}
		return false;
	}
	return false;
}

bool
ExprIsDeterministicForLateTopN(const Expression *root)
{
	if (root == nullptr)
		return false;
	switch (root->type)
	{
		case ExpressionType::BOUND_COLUMN_REF:
		case ExpressionType::BOUND_CONSTANT:
		case ExpressionType::BOUND_SQL_VALUE:
		case ExpressionType::BOUND_PARAM:
			return true;
		case ExpressionType::BOUND_FUNCTION:
		{
			const auto *fn = static_cast<const BoundFunctionExpression *>(root);
			if (fn->winref != 0 || fn->filter_expr != nullptr ||
			    !fn->bound_fn.properties.deterministic)
				return false;
			for (const auto &ch : fn->children)
			{
				if (!ExprIsDeterministicForLateTopN(ch.get()))
					return false;
			}
			return true;
		}
		case ExpressionType::BOUND_CAST:
		{
			const auto *cs = static_cast<const BoundCastExpression *>(root);
			if (!cs->bound_fn.properties.deterministic)
				return false;
			return ExprIsDeterministicForLateTopN(cs->child.get());
		}
		case ExpressionType::BOUND_CONJUNCTION:
		{
			const auto *cj = static_cast<const BoundConjunctionExpression *>(root);
			for (const auto &ch : cj->children)
			{
				if (!ExprIsDeterministicForLateTopN(ch.get()))
					return false;
			}
			return true;
		}
		case ExpressionType::BOUND_CASE:
		{
			const auto *ce = static_cast<const BoundCaseExpression *>(root);
			for (const auto &ck : ce->case_checks)
			{
				if (!ExprIsDeterministicForLateTopN(ck.when_expr.get()) ||
				    !ExprIsDeterministicForLateTopN(ck.then_expr.get()))
					return false;
			}
			return ce->else_expr == nullptr || ExprIsDeterministicForLateTopN(ce->else_expr.get());
		}
		default:
			return false;
	}
}

void
CollectExprColRefsForLateTopN(const Expression *root,
                              std::vector<const BoundColumnRefExpression *> &refs)
{
	if (root == nullptr)
		return;
	switch (root->type)
	{
		case ExpressionType::BOUND_COLUMN_REF:
			refs.push_back(static_cast<const BoundColumnRefExpression *>(root));
			return;
		case ExpressionType::BOUND_FUNCTION:
		{
			const auto *fn = static_cast<const BoundFunctionExpression *>(root);
			for (const auto &ch : fn->children)
				CollectExprColRefsForLateTopN(ch.get(), refs);
			return;
		}
		case ExpressionType::BOUND_CAST:
			CollectExprColRefsForLateTopN(static_cast<const BoundCastExpression *>(root)->child.get(), refs);
			return;
		case ExpressionType::BOUND_CONJUNCTION:
		{
			const auto *cj = static_cast<const BoundConjunctionExpression *>(root);
			for (const auto &ch : cj->children)
				CollectExprColRefsForLateTopN(ch.get(), refs);
			return;
		}
		case ExpressionType::BOUND_CASE:
		{
			const auto *ce = static_cast<const BoundCaseExpression *>(root);
			for (const auto &ck : ce->case_checks)
			{
				CollectExprColRefsForLateTopN(ck.when_expr.get(), refs);
				CollectExprColRefsForLateTopN(ck.then_expr.get(), refs);
			}
			CollectExprColRefsForLateTopN(ce->else_expr.get(), refs);
			return;
		}
		default:
			return;
	}
}



bool
CanPeelProjectionForLateTopN(const PhysicalProjection *opt_proj,
                             bool has_runtime_param,
                             bool has_limit,
                             uint64_t limit_count,
                             uint64_t keep_rows_u64)
{
	if (has_runtime_param || !has_limit || limit_count == 0 ||
	    keep_rows_u64 > 4096 || opt_proj == nullptr ||
	    opt_proj->children.size() != 1 || opt_proj->children[0] == nullptr ||
	    opt_proj->select_list.size() != opt_proj->outputs.size() ||
	    opt_proj->select_list.empty())
		return false;

	const PhysicalOperator *cur = opt_proj->children[0].get();
	while (cur != nullptr &&
	       cur->type == PhysicalOperatorType::FILTER &&
	       cur->children.size() == 1)
		cur = cur->children[0].get();
	if (cur == nullptr || cur->type != PhysicalOperatorType::TABLE_SCAN)
		return false;

	for (const Expression *pe : opt_proj->select_list)
	{
		if (!ExprIsDeterministicForLateTopN(pe))
			return false;
	}
	return true;
}

bool
LowerLateMaterializedTopNPipeline(
    const PhysicalLimit &limit,
    const PhysicalProjection *opt_proj,
    bool peel_opt_proj,
    const LateTopNPlan &late_plan,
    const TupleDataLayoutSpec &payload_layout,
    yaap::core::RelOffset input_schema_off,
    yaap::core::RelOffset payload_layout_off,
    yaap::core::RelSlice<SortKeyDesc> sort_keys_slice,
    uint32_t keep_rows,
    uint64_t limit_offset,
    LoweringContext &lctx,
    CompiledStream &child,
    CompiledStream &out)
{
	auto &arena = lctx.builder->arena();
	const auto &effective_sort_keys = late_plan.topn_sort_keys;
	const yaap::core::RelOffset eager_schema_off =
		PackSchemaDescriptor(arena, late_plan.eager_schema);
	const yaap::core::RelOffset fetch_schema_off =
		PackSchemaDescriptor(arena, late_plan.deferred_schema);
	if (eager_schema_off.empty() || fetch_schema_off.empty())
		return false;

	DraftPipeline &scan_pipe = lctx.builder->Pipeline(child.pipeline_id);
	scan_pipe.source.body.seq_scan.output_schema = eager_schema_off;
	scan_pipe.source.body.seq_scan.emit_rowref = 1;
	scan_pipe.source.body.seq_scan.rowref_chunk_slot = late_plan.rowref_slot;

	if (late_plan.has_pre_sort_proj)
	{
		pipeline::OpDescriptor pre_proj_desc{};
		pre_proj_desc.kind = pipeline::OpKind::PROJECTION;
		pre_proj_desc.body.project.program = arena.PackExprProgram(late_plan.pre_sort_prog);
		lctx.builder->AppendMidOp(child.pipeline_id, pre_proj_desc, false);
	}

	pipeline::OpDescriptor desc{};
	desc.kind = pipeline::OpKind::TOP_N;
	desc.body.top_n.input_schema = input_schema_off;
	desc.body.top_n.layout = payload_layout_off;
	desc.body.top_n.sort_keys = sort_keys_slice;
	desc.body.top_n.n_sort_keys = static_cast<uint16_t>(effective_sort_keys.size());
	desc.body.top_n.with_ties = limit.with_ties ? 1 : 0;
	desc.body.top_n.max_rows = keep_rows;
	desc.body.top_n.offset_rows = static_cast<uint32_t>(limit_offset);
	const uint32_t producer_pid = child.pipeline_id;
	child.pipeline_id = lctx.builder->EmitPipelineBreaker(producer_pid, desc);

	const DraftPipeline &src_scan_pipe = lctx.builder->Pipeline(producer_pid);
	pipeline::OpDescriptor fetch_desc{};
	fetch_desc.kind = pipeline::OpKind::HEAP_FETCH;
	fetch_desc.body.heap_fetch.relid = src_scan_pipe.source.body.seq_scan.relid;
	fetch_desc.body.heap_fetch.n_partitions = src_scan_pipe.source.body.seq_scan.n_partitions;
	fetch_desc.body.heap_fetch.fetch_schema = fetch_schema_off;
	fetch_desc.body.heap_fetch.partitions = src_scan_pipe.source.body.seq_scan.partitions;
	fetch_desc.body.heap_fetch.rowref_chunk_slot = late_plan.rowref_slot;
	fetch_desc.body.heap_fetch.is_partitioned = src_scan_pipe.source.body.seq_scan.is_partitioned;
	lctx.builder->AppendMidOp(child.pipeline_id, fetch_desc, false);

	if (!effective_sort_keys.empty() &&
	    effective_sort_keys[0].col_idx < late_plan.topn_schema.size())
	{
		const ColumnSchema &lead_col = late_plan.topn_schema[effective_sort_keys[0].col_idx];
		yaap::core::PhysicalType lead_bank{};
		DraftPipeline &src_pipe = lctx.builder->Pipeline(producer_pid);
		if (IsLeadingTopNKeySupported(lead_col, lead_bank) &&
		    lead_col.src_attno > 0 &&
		    src_pipe.sink.shared_channel_id != pipeline::kInvalidRuntimeId)
		{
			auto &tf = src_pipe.source.body.seq_scan.topn_filter;
			tf.topn_channel_id = src_pipe.sink.shared_channel_id;
			tf.attno = static_cast<uint16_t>(lead_col.src_attno);
			tf.storage_phys = lead_bank;
			tf.asc = effective_sort_keys[0].asc ? 1 : 0;
			tf.nulls_first = effective_sort_keys[0].nulls_first ? 1 : 0;
			tf.has_null = (payload_layout.validity_width > 0) ? 1 : 0;
			tf.enabled = 1;
			tf.is_hash_agg_channel = 0;
		}
	}

	if (peel_opt_proj)
	{
		CompiledStream proj_out;
		if (!CompileProjectionFromStream(
				*opt_proj, lctx, child, proj_out,
				static_cast<uint16_t>(late_plan.rowref_slot + 1u)) ||
		    !proj_out.valid())
			return false;
		out = std::move(proj_out);
	}
	else
	{
		out = std::move(child);
	}
	return true;
}

bool
TryAnalyzeLateMaterializedTopN(const PhysicalOrderBy &order,
                               const PhysicalProjection *opt_proj,
                               bool peel_opt_proj,
                               const CompiledStream &child,
                               const std::vector<SortKeyDesc> &sort_keys,
                               LoweringContext &lctx,
                               LateTopNPlan &plan)
{
	if (child.schema.empty() || order.orders.empty() ||
	    lctx.builder->MetaPipelineMembers(child.pipeline_id).size() != 1)
		return false;

	DraftPipeline &cand_pipe = lctx.builder->Pipeline(child.pipeline_id);
	if (!cand_pipe.has_source ||
	    cand_pipe.source.kind != pipeline::OpKind::SEQ_SCAN ||
	    cand_pipe.source.body.seq_scan.n_partitions > 65534u ||
	    child.cols.size() != child.schema.size())
		return false;

	for (const pipeline::OpDescriptor &mid : cand_pipe.ops)
	{
		if (mid.kind != pipeline::OpKind::FILTER)
			return false;
	}

	auto &arena = lctx.builder->arena();
	std::vector<uint8_t> slot_needed_early(kDataChunkMaxSlots, 0);
	const void *arena_base = arena.MutableHeader<pipeline::CompiledPlanHeader>();
	const uint32_t arena_bytes = static_cast<uint32_t>(arena.CurrentBytes());
	for (const pipeline::OpDescriptor &mid : cand_pipe.ops)
	{
		const auto fprog = yaap::core::CompiledPlanArenaBuilder::BindExprProgramView(
			arena_base, arena_bytes, mid.body.filter.program);
		const auto steps = fprog.StepsView();
		const auto extra_args = fprog.ExtraArgsView();
		for (const auto &st : steps)
		{
			const uint8_t n_in = std::min<uint8_t>(st.n_args, yaap::core::kExprStepInlineArgs);
			for (uint8_t k = 0; k < n_in; ++k)
			{
				const uint16_t s = st.inline_args[k].slot;
				if (!yaap::core::IsExprScratchSlot(s) && s < kDataChunkMaxSlots)
					slot_needed_early[s] = 1;
			}
			for (uint8_t k = yaap::core::kExprStepInlineArgs; k < st.n_args; ++k)
			{
				const size_t ea_idx = static_cast<size_t>(st.extra_args_offset) +
					(k - yaap::core::kExprStepInlineArgs);
				if (ea_idx < extra_args.size())
				{
					const uint16_t s = extra_args[ea_idx].slot;
					if (!yaap::core::IsExprScratchSlot(s) && s < kDataChunkMaxSlots)
						slot_needed_early[s] = 1;
				}
			}
		}
		for (const auto &ed : fprog.ExprsView())
		{
			if (ed.n_steps == 0 &&
			    !yaap::core::IsExprScratchSlot(ed.output_slot) &&
			    ed.output_slot < kDataChunkMaxSlots)
				slot_needed_early[ed.output_slot] = 1;
		}
	}

	auto lookup_scan_col_idx = [&](const BoundColumnRefExpression *cr) -> int32_t {
		ColumnRef ref{};
		const ColumnSchema *col = nullptr;
		if (!LookupNamedExprInputColumn(
				cr, &child.outputs, child.cols, child.schema, ref, col) ||
		    col == nullptr)
			return -1;
		for (size_t ci = 0; ci < child.cols.size(); ++ci)
		{
			if (child.cols[ci] == ref)
				return static_cast<int32_t>(ci);
		}
		return -1;
	};

	std::vector<uint8_t> col_needed_early(child.schema.size(), 0);
	std::vector<uint8_t> col_needed_by_output(child.schema.size(), peel_opt_proj ? 0 : 1);

	struct ResolvedOrderItem {
		bool     is_direct_scan_col = false;
		uint16_t scan_col_idx = UINT16_MAX;
		uint16_t pre_sort_idx = UINT16_MAX;
		bool     asc = true;
		bool     nulls_first = false;
		Oid      sort_coll = InvalidOid;
	};
	std::vector<ResolvedOrderItem> resolved_orders;
	std::vector<ColumnSchema> pre_sort_schemas;
	uint16_t next_slot = NextFreeSlot(child.schema);

	if (!peel_opt_proj)
	{
		for (const SortKeyDesc &sk : sort_keys)
		{
			if (sk.col_idx >= child.schema.size())
				return false;
			col_needed_early[sk.col_idx] = 1;
			if (child.schema[sk.col_idx].chunk_slot < kDataChunkMaxSlots)
				slot_needed_early[child.schema[sk.col_idx].chunk_slot] = 1;
			resolved_orders.push_back(ResolvedOrderItem{
				true, sk.col_idx, UINT16_MAX, sk.asc, sk.nulls_first, sk.collation_oid});
		}
	}
	else
	{
		for (Expression *pe : opt_proj->select_list)
		{
			std::vector<const BoundColumnRefExpression *> refs;
			CollectExprColRefsForLateTopN(pe, refs);
			for (const auto *cr : refs)
			{
				const int32_t cidx = lookup_scan_col_idx(cr);
				if (cidx < 0)
					return false;
				col_needed_by_output[static_cast<size_t>(cidx)] = 1;
			}
		}

		for (size_t oi = 0; oi < order.orders.size(); ++oi)
		{
			const auto *ord_ref = dynamic_cast<const BoundColumnRefExpression *>(order.orders[oi]);
			if (ord_ref == nullptr)
				return false;
			Expression *src_expr = nullptr;
			for (size_t pi = 0; pi < opt_proj->outputs.size(); ++pi)
			{
				if (opt_proj->outputs[pi].binding == ord_ref->binding)
				{
					src_expr = opt_proj->select_list[pi];
					break;
				}
			}
			const bool asc = (oi < order.ascending.size()) ? order.ascending[oi] : true;
			const bool nf = (oi < order.nulls_first.size()) ? order.nulls_first[oi] : false;

			const BoundColumnRefExpression *direct_cr = (src_expr == nullptr)
				? ord_ref
				: dynamic_cast<const BoundColumnRefExpression *>(src_expr);
			if (direct_cr != nullptr)
			{
				const int32_t cidx = lookup_scan_col_idx(direct_cr);
				if (cidx < 0)
					return false;
				const uint16_t sc_idx = static_cast<uint16_t>(cidx);
				col_needed_early[sc_idx] = 1;
				if (child.schema[sc_idx].chunk_slot < kDataChunkMaxSlots)
					slot_needed_early[child.schema[sc_idx].chunk_slot] = 1;
				resolved_orders.push_back(ResolvedOrderItem{
					true, sc_idx, UINT16_MAX, asc, nf,
					NormalizeSortCollationOid(ord_ref->return_type, child.schema[sc_idx].logical_type)});
			}
			else
			{
				std::vector<const BoundColumnRefExpression *> refs;
				CollectExprColRefsForLateTopN(src_expr, refs);
				for (const auto *cr : refs)
				{
					const int32_t cidx = lookup_scan_col_idx(cr);
					if (cidx < 0)
						return false;
					const uint16_t sc_idx = static_cast<uint16_t>(cidx);
					col_needed_early[sc_idx] = 1;
					if (child.schema[sc_idx].chunk_slot < kDataChunkMaxSlots)
						slot_needed_early[child.schema[sc_idx].chunk_slot] = 1;
				}

				ExprCompileResult comp_res{};
				ColumnSchema mapped{};
				if (!CompileOptimizerExpr(
						src_expr, plan.pre_sort_prog, next_slot,
						&child.outputs, child.cols, child.schema, nullptr,
						comp_res, true,
						lctx.runtime_resolver, lctx.runtime_param_binder) ||
				    !MapProjectedExprSchema(
						comp_res.type, lctx.type_registry, comp_res.slot, mapped))
					return false;
				mapped.src_attno = 0;
				const uint16_t ps_idx = static_cast<uint16_t>(pre_sort_schemas.size());
				pre_sort_schemas.push_back(mapped);
				plan.has_pre_sort_proj = true;

				resolved_orders.push_back(ResolvedOrderItem{
					false, UINT16_MAX, ps_idx, asc, nf,
					NormalizeSortCollationOid(ord_ref->return_type, mapped.logical_type)});
			}
		}
	}

	uint32_t deferred_bytes = 0;
	bool has_deferred_varlena = false;
	std::vector<uint16_t> orig_to_narrow(child.schema.size(), UINT16_MAX);
	for (size_t i = 0; i < child.schema.size(); ++i)
	{
		const ColumnSchema &cs = child.schema[i];
		if (cs.chunk_slot >= kDataChunkMaxSlots || cs.src_attno <= 0)
			return false;
		if (slot_needed_early[cs.chunk_slot] != 0)
			col_needed_early[i] = 1;
		if (col_needed_early[i] != 0)
		{
			orig_to_narrow[i] = static_cast<uint16_t>(plan.eager_schema.size());
			plan.eager_schema.push_back(cs);
		}
		else if (col_needed_by_output[i] != 0)
		{
			plan.deferred_schema.push_back(cs);
			if (cs.storage_phys == yaap::core::PhysicalType::STRING ||
			    pg_yaap::pipeline::ColumnSchemaIsDecimal(cs))
			{
				has_deferred_varlena = true;
				deferred_bytes += 24u;
			}
			else
			{
				deferred_bytes += static_cast<uint32_t>(std::max<int16_t>(1, cs.typlen));
			}
		}
	}

	if (plan.deferred_schema.empty() || (!has_deferred_varlena && deferred_bytes < 16u))
		return false;

	uint16_t rr_slot = next_slot;
	if (rr_slot >= kDataChunkMaxSlots)
		rr_slot = plan.deferred_schema[0].chunk_slot;
	ColumnSchema rr_cs{};
	if (rr_slot >= kDataChunkMaxSlots ||
	    !MapProjectedExprSchema(yaap::core::LogicalType::Bigint(), lctx.type_registry, rr_slot, rr_cs))
		return false;

	rr_cs.src_attno = 0;
	plan.rowref_slot = rr_slot;
	plan.topn_schema = plan.eager_schema;
	const uint16_t pre_sort_base = static_cast<uint16_t>(plan.topn_schema.size());
	for (const ColumnSchema &ps : pre_sort_schemas)
		plan.topn_schema.push_back(ps);
	plan.topn_schema.push_back(rr_cs);

	plan.topn_sort_keys.clear();
	for (const ResolvedOrderItem &roi : resolved_orders)
	{
		uint16_t target_idx = UINT16_MAX;
		if (roi.is_direct_scan_col)
		{
			if (roi.scan_col_idx >= orig_to_narrow.size() ||
			    orig_to_narrow[roi.scan_col_idx] == UINT16_MAX)
				return false;
			target_idx = orig_to_narrow[roi.scan_col_idx];
		}
		else
		{
			target_idx = static_cast<uint16_t>(pre_sort_base + roi.pre_sort_idx);
		}
		plan.topn_sort_keys.push_back(
			SortKeyDesc{roi.sort_coll, target_idx, roi.asc, roi.nulls_first, 0});
	}
	plan.enabled = true;
	return true;
}


void
TryAttachSamePipelineTopNFilter(const PhysicalOrderBy &order,
                                const CompiledStream &child,
                                const std::vector<SortKeyDesc> &sort_keys,
                                const TupleDataLayoutSpec &payload_layout,
                                uint32_t producer_pid,
                                LoweringContext &lctx)
{
	if (sort_keys.empty() || sort_keys[0].col_idx >= child.cols.size() ||
	    sort_keys[0].col_idx >= child.schema.size())
		return;
	yaap::core::PhysicalType lead_bank{};
	if (!IsLeadingTopNKeySupported(child.schema[sort_keys[0].col_idx], lead_bank))
		return;

	DraftPipeline &src_pipe = lctx.builder->Pipeline(producer_pid);
	if (!src_pipe.has_source ||
	    src_pipe.source.kind != pipeline::OpKind::SEQ_SCAN ||
	    !src_pipe.has_sink ||
	    src_pipe.sink.kind != pipeline::OpKind::TOP_N ||
	    src_pipe.sink.shared_channel_id == pipeline::kInvalidRuntimeId ||
	    !PipelineMidOpsSafeForTopNScanPushdown(src_pipe))
		return;

	uint16_t attno = 0;
	if (!TraceColumnRefToTableScan(
			order.children[0].get(),
			child.cols[sort_keys[0].col_idx],
			src_pipe.source.body.seq_scan.relid,
			attno))
		return;

	auto &tf = src_pipe.source.body.seq_scan.topn_filter;
	tf.topn_channel_id = src_pipe.sink.shared_channel_id;
	tf.attno = attno;
	tf.storage_phys = lead_bank;
	tf.asc = sort_keys[0].asc ? 1 : 0;
	tf.nulls_first = sort_keys[0].nulls_first ? 1 : 0;
	tf.has_null = (payload_layout.validity_width > 0) ? 1 : 0;
	tf.enabled = 1;
	if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
		pg_yaap::host_ops::TraceLogf("pg_yaap: attached TopN dynamic filter relid=%u attno=%u bank=%u asc=%u nf=%u ch=%u",
		     src_pipe.source.body.seq_scan.relid,
		     static_cast<unsigned>(tf.attno),
		     static_cast<unsigned>(tf.storage_phys),
		     static_cast<unsigned>(tf.asc),
		     static_cast<unsigned>(tf.nulls_first),
		     tf.topn_channel_id);
}

void
TryAttachHashAggTopNPrefixPruning(const PhysicalOrderBy &order,
                                  const PhysicalLimit &limit,
                                  const CompiledStream &child,
                                  const std::vector<SortKeyDesc> &sort_keys,
                                  uint32_t keep_rows,
                                  uint32_t producer_pid,
                                  LoweringContext &lctx)
{
	if (limit.with_ties || keep_rows > 4096u ||
	    sort_keys.empty() || sort_keys[0].col_idx >= child.cols.size() ||
	    sort_keys[0].col_idx >= child.schema.size())
		return;
	yaap::core::PhysicalType lead_bank{};
	if (!IsLeadingTopNKeySupported(child.schema[sort_keys[0].col_idx], lead_bank))
		return;

	DraftPipeline &src_pipe = lctx.builder->Pipeline(producer_pid);
	if (!src_pipe.has_source ||
	    src_pipe.source.kind != pipeline::OpKind::HASH_AGGREGATE ||
	    src_pipe.source.shared_channel_id == pipeline::kInvalidRuntimeId)
		return;
	for (const pipeline::OpDescriptor &mid : src_pipe.ops)
	{
		if (mid.kind != pipeline::OpKind::PROJECTION)
			return;
	}

	const PhysicalOperator *opt_cur = order.children[0].get();
	ColumnRef key_ref = child.cols[sort_keys[0].col_idx];
	while (opt_cur != nullptr &&
	       opt_cur->type == PhysicalOperatorType::PROJECTION &&
	       opt_cur->children.size() == 1)
	{
		const auto *opt_proj = static_cast<const PhysicalProjection *>(opt_cur);
		bool remapped = false;
		for (size_t pi = 0; pi < opt_proj->outputs.size() && pi < opt_proj->select_list.size(); ++pi)
		{
			if (opt_proj->outputs[pi].binding == key_ref)
			{
				const auto *cr = dynamic_cast<const BoundColumnRefExpression *>(opt_proj->select_list[pi]);
				if (cr == nullptr)
					return;
				key_ref = cr->binding;
				remapped = true;
				break;
			}
		}
		if (key_ref.table_index == opt_proj->table_index && !remapped)
			return;
		opt_cur = opt_cur->children[0].get();
	}

	if (opt_cur == nullptr || opt_cur->type != PhysicalOperatorType::HASH_GROUP_BY)
		return;
	const auto *opt_agg = static_cast<const PhysicalHashAggregate *>(opt_cur);
	if (key_ref.table_index != opt_agg->group_index ||
	    key_ref.column_index.index >= opt_agg->groups.size())
		return;

	const uint16_t group_col_idx = static_cast<uint16_t>(key_ref.column_index.index);
	auto &arena = lctx.builder->arena();
	const void *arena_base = arena.MutableHeader<pipeline::CompiledPlanHeader>();
	const uint32_t arena_bytes = static_cast<uint32_t>(arena.CurrentBytes());
	const auto *agg_layout = pipeline::ResolveArenaLayout(
		arena_base, arena_bytes, src_pipe.source.body.hash_agg.layout);
	if (agg_layout == nullptr || group_col_idx >= agg_layout->column_count)
		return;
	const auto *aggs = agg_layout->aggregates();
	for (uint16_t a = 0; a < agg_layout->aggregate_count; ++a)
	{
		if (aggs[a].kind == pg_yaap::pipeline::TdcAggKind::COUNT_DISTINCT_NONNULL ||
		    (aggs[a].agg_flags & pg_yaap::pipeline::kTdcAggFlagDistinct) != 0)
			return;
	}

	pipeline::HashAggTopNFilterSpec agg_tf{};
	agg_tf.keep_rows = keep_rows;
	agg_tf.group_col_idx = group_col_idx;
	agg_tf.storage_phys = lead_bank;
	agg_tf.asc = sort_keys[0].asc ? 1 : 0;
	agg_tf.nulls_first = sort_keys[0].nulls_first ? 1 : 0;
	agg_tf.has_null = (agg_layout->validity_width > 0) ? 1 : 0;
	agg_tf.enabled = 1;

	src_pipe.source.body.hash_agg.topn_filter = agg_tf;
	const auto agg_ch_id = src_pipe.source.shared_channel_id;
	const auto *grp_col_expr = dynamic_cast<const BoundColumnRefExpression *>(
		opt_agg->groups[group_col_idx]);

	for (uint32_t pid = 0; pid < lctx.builder->NumPipelines(); ++pid)
	{
		DraftPipeline &prod_pipe = lctx.builder->Pipeline(pid);
		if (!prod_pipe.has_sink ||
		    prod_pipe.sink.kind != pipeline::OpKind::HASH_AGGREGATE ||
		    prod_pipe.sink.shared_channel_id != agg_ch_id)
			continue;
		prod_pipe.sink.body.hash_agg.topn_filter = agg_tf;

		if (grp_col_expr == nullptr ||
		    !opt_agg->pre_projections.empty() ||
		    opt_agg->children.size() != 1 ||
		    !prod_pipe.has_source ||
		    prod_pipe.source.kind != pipeline::OpKind::SEQ_SCAN ||
		    prod_pipe.source.body.seq_scan.topn_filter.enabled != 0 ||
		    !PipelineMidOpsSafeForTopNScanPushdown(prod_pipe))
			continue;

		uint16_t attno = 0;
		if (TraceColumnRefToTableScan(
				opt_agg->children[0].get(),
				grp_col_expr->binding,
				prod_pipe.source.body.seq_scan.relid,
				attno))
		{
			auto &stf = prod_pipe.source.body.seq_scan.topn_filter;
			stf.topn_channel_id = agg_ch_id;
			stf.attno = attno;
			stf.storage_phys = lead_bank;
			stf.asc = agg_tf.asc;
			stf.nulls_first = agg_tf.nulls_first;
			stf.has_null = agg_tf.has_null;
			stf.enabled = 1;
			stf.is_hash_agg_channel = 1;
		}
	}
}


}  // namespace pg_yaap::compiler_detail
