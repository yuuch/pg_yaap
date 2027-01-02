#include "compiler/topn_pipeline_opt.hpp"

#include <algorithm>
#include <limits>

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

}  // namespace

void
TryAttachSamePipelineTopNFilter(const PhysicalTopN &topn,
                                const CompiledStream &child,
                                const std::vector<SortKeyDesc> &sort_keys,
                                const TupleDataLayoutSpec &payload_layout,
                                uint32_t producer_pid,
                                LoweringContext &lctx)
{
	if (topn.dynamic_filter.kind != yaap::PhysicalTopNDynamicFilterKind::SCAN_BOUND ||
	    !topn.dynamic_filter.has_scan_pushdown ||
	    topn.dynamic_filter.target_scan_col_idx >= std::numeric_limits<uint16_t>::max() ||
	    sort_keys.empty() || sort_keys[0].col_idx >= child.cols.size() ||
	    sort_keys[0].col_idx >= child.schema.size())
		return;
	yaap::core::PhysicalType lead_bank{};
	if (!IsLeadingTopNKeySupported(child.schema[sort_keys[0].col_idx], lead_bank) ||
	    lead_bank != topn.dynamic_filter.lead_bank)
		return;

	DraftPipeline &src_pipe = lctx.builder->Pipeline(producer_pid);
	if (!src_pipe.has_source ||
	    !src_pipe.has_source_table ||
	    src_pipe.source.kind != pipeline::OpKind::SEQ_SCAN ||
	    src_pipe.source_table_index != topn.dynamic_filter.target_scan_table_index ||
	    !src_pipe.has_sink ||
	    src_pipe.sink.kind != pipeline::OpKind::TOP_N ||
	    src_pipe.sink.shared_channel_id == pipeline::kInvalidRuntimeId ||
	    !PipelineMidOpsSafeForTopNScanPushdown(src_pipe))
		return;

	auto &tf = src_pipe.source.body.seq_scan.topn_filter;
	tf.topn_channel_id = src_pipe.sink.shared_channel_id;
	tf.attno = static_cast<uint16_t>(topn.dynamic_filter.target_scan_col_idx + 1u);
	tf.storage_phys = lead_bank;
	tf.asc = sort_keys[0].asc ? 1 : 0;
	tf.nulls_first = sort_keys[0].nulls_first ? 1 : 0;
	tf.has_null = (payload_layout.validity_width > 0) ? 1 : 0;
	tf.enabled = 1;
	tf.is_hash_agg_channel = 0;
	if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
	{
		pg_yaap::host_ops::TraceLogf(
			"pg_yaap: attached TopN dynamic filter relid=%u attno=%u bank=%u asc=%u nf=%u ch=%u",
			src_pipe.source.body.seq_scan.relid,
			static_cast<unsigned>(tf.attno),
			static_cast<unsigned>(tf.storage_phys),
			static_cast<unsigned>(tf.asc),
			static_cast<unsigned>(tf.nulls_first),
			tf.topn_channel_id);
	}
}

void
TryAttachHashAggTopNPrefixPruning(const PhysicalTopN &topn,
                                  const CompiledStream &child,
                                  const std::vector<SortKeyDesc> &sort_keys,
                                  uint32_t keep_rows,
                                  uint32_t producer_pid,
                                  LoweringContext &lctx)
{
	if (topn.dynamic_filter.kind != yaap::PhysicalTopNDynamicFilterKind::HASH_AGG_PREFIX ||
	    topn.with_ties || keep_rows > 4096u ||
	    sort_keys.empty() || sort_keys[0].col_idx >= child.cols.size() ||
	    sort_keys[0].col_idx >= child.schema.size())
		return;
	yaap::core::PhysicalType lead_bank{};
	if (!IsLeadingTopNKeySupported(child.schema[sort_keys[0].col_idx], lead_bank) ||
	    lead_bank != topn.dynamic_filter.lead_bank)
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

	const uint16_t group_col_idx = topn.dynamic_filter.target_group_col_idx;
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

	for (uint32_t pid = 0; pid < lctx.builder->NumPipelines(); ++pid)
	{
		DraftPipeline &prod_pipe = lctx.builder->Pipeline(pid);
		if (!prod_pipe.has_sink ||
		    prod_pipe.sink.kind != pipeline::OpKind::HASH_AGGREGATE ||
		    prod_pipe.sink.shared_channel_id != agg_ch_id)
			continue;
		prod_pipe.sink.body.hash_agg.topn_filter = agg_tf;

		if (!topn.dynamic_filter.has_scan_pushdown ||
		    topn.dynamic_filter.target_scan_col_idx >= std::numeric_limits<uint16_t>::max() ||
		    !prod_pipe.has_source ||
		    !prod_pipe.has_source_table ||
		    prod_pipe.source.kind != pipeline::OpKind::SEQ_SCAN ||
		    prod_pipe.source_table_index != topn.dynamic_filter.target_scan_table_index ||
		    prod_pipe.source.body.seq_scan.topn_filter.enabled != 0 ||
		    !PipelineMidOpsSafeForTopNScanPushdown(prod_pipe))
			continue;

		auto &stf = prod_pipe.source.body.seq_scan.topn_filter;
		stf.topn_channel_id = agg_ch_id;
		stf.attno = static_cast<uint16_t>(topn.dynamic_filter.target_scan_col_idx + 1u);
		stf.storage_phys = lead_bank;
		stf.asc = agg_tf.asc;
		stf.nulls_first = agg_tf.nulls_first;
		stf.has_null = agg_tf.has_null;
		stf.enabled = 1;
		stf.is_hash_agg_channel = 1;
	}
}

}  // namespace pg_yaap::compiler_detail
