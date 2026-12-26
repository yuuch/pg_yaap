#include "compiler/topn_pipeline_opt.hpp"

#include <algorithm>

namespace pg_yaap::compiler_detail {

namespace {

bool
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

bool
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
		if (mid.kind == pipeline::OpKind::RANGE_JOIN ||
		    mid.kind == pipeline::OpKind::CROSS_PRODUCT)
			continue;
		return false;
	}
	return true;
}

bool
TraceColumnRefToTableScan(const PhysicalOperator *root,
                          ColumnRef key_ref,
                          uint32_t expected_relid,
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
		if (cur->type == PhysicalOperatorType::RANGE_JOIN &&
		    cur->children.size() == 2)
		{
			const auto *rj = static_cast<const PhysicalRangeJoin *>(cur);
			cur = rj->build_left ? rj->children[1].get() : rj->children[0].get();
			continue;
		}
		if (cur->type == PhysicalOperatorType::CROSS_PRODUCT &&
		    cur->children.size() == 2)
		{
			const auto *cp = static_cast<const PhysicalCrossProduct *>(cur);
			cur = cp->build_left ? cp->children[1].get() : cp->children[0].get();
			continue;
		}
		return false;
	}
	return false;
}

}  // namespace

void
TryAttachSamePipelineTopNFilter(const PhysicalTopN &topn,
                                const CompiledStream &child,
                                const std::vector<SortKeyDesc> &sort_keys,
                                const TupleDataLayoutSpec &payload_layout,
                                uint32_t producer_pid,
                                LoweringContext &lctx)
{
	if (topn.children.size() != 1 || topn.children[0] == nullptr ||
	    sort_keys.empty() || sort_keys[0].col_idx >= child.cols.size() ||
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
			topn.children[0].get(),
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
	tf.is_hash_agg_channel = 0;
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
TryAttachHashAggTopNPrefixPruning(const PhysicalTopN &topn,
                                  const CompiledStream &child,
                                  const std::vector<SortKeyDesc> &sort_keys,
                                  uint32_t keep_rows,
                                  uint32_t producer_pid,
                                  LoweringContext &lctx)
{
	if (topn.children.size() != 1 || topn.children[0] == nullptr ||
	    topn.with_ties || keep_rows > 4096u ||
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

	const PhysicalOperator *opt_cur = topn.children[0].get();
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
