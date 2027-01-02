#include "compiler/compile_join_internal.hpp"

#include <limits>

namespace pg_yaap::compiler_detail {

void
AttachHashJoinRuntimeFilters(
	const PhysicalHashJoin &join,
	pg_yaap::pipeline::HashJoinMatchMode join_mode,
	uint32_t probe_pid,
	const std::vector<ColumnRef> &probe_keys,
	const std::vector<ColumnRef> &build_keys,
	const TupleDataLayoutSpec &probe_key_layout,
	const TupleDataLayoutSpec &build_key_layout,
	const std::vector<ColumnRef> &probe_cols,
	const std::vector<ColumnSchema> &probe_schema,
	const std::vector<ColumnRef> &build_cols,
	const std::vector<ColumnSchema> &build_schema,
	LoweringContext &lctx,
	pipeline::OpDescriptor &hj_desc)
{
	/* Wire optimizer-planned runtime Bloom + Min/Max filters from PhysicalHashJoin
	 * onto the compiled probe pipeline source stage without traversing
	 * PhysicalOperator subtrees. */
	if (join.runtime_filters.empty() ||
	    probe_keys.empty() || build_keys.empty() ||
	    probe_key_layout.columns.empty() || build_key_layout.columns.empty())
		return;

	DraftPipeline &probe_pipe = lctx.builder->Pipeline(probe_pid);
	bool probe_pipe_safe = probe_pipe.has_source &&
		probe_pipe.has_source_table &&
		(probe_pipe.source.kind == pipeline::OpKind::SEQ_SCAN ||
		 probe_pipe.source.kind == pipeline::OpKind::BITMAP_HEAP_SCAN ||
		 probe_pipe.source.kind == pipeline::OpKind::INDEX_SCAN);
	if (probe_pipe_safe)
	{
		for (const pipeline::OpDescriptor &mid : probe_pipe.ops)
		{
			if (mid.kind == pipeline::OpKind::FILTER ||
			    mid.kind == pipeline::OpKind::PROJECTION ||
			    mid.kind == pipeline::OpKind::CROSS_PRODUCT)
				continue;
			if ((mid.kind == pipeline::OpKind::HASH_JOIN ||
			     mid.kind == pipeline::OpKind::HASH_JOIN_PROBE) &&
			    (mid.body.hash_join.join_mode == pg_yaap::pipeline::HashJoinMatchMode::INNER ||
			     mid.body.hash_join.join_mode == pg_yaap::pipeline::HashJoinMatchMode::SEMI))
				continue;
			probe_pipe_safe = false;
			break;
		}
	}
	if (!probe_pipe_safe)
		return;

	const bool is_bmp_src = (probe_pipe.source.kind == pipeline::OpKind::BITMAP_HEAP_SCAN);
	const bool is_idx_src = (probe_pipe.source.kind == pipeline::OpKind::INDEX_SCAN);
	const uint32_t src_relid = is_bmp_src
		? probe_pipe.source.body.bitmap_scan.relid
		: (is_idx_src
			? probe_pipe.source.body.index_scan.relid
			: probe_pipe.source.body.seq_scan.relid);
	uint8_t &src_n_rfs = is_bmp_src
		? probe_pipe.source.body.bitmap_scan.n_runtime_filters
		: (is_idx_src
			? probe_pipe.source.body.index_scan.n_runtime_filters
			: probe_pipe.source.body.seq_scan.n_runtime_filters);
	auto *src_rfs = is_bmp_src
		? probe_pipe.source.body.bitmap_scan.runtime_filters
		: (is_idx_src
			? probe_pipe.source.body.index_scan.runtime_filters
			: probe_pipe.source.body.seq_scan.runtime_filters);

	for (const auto &planned_rf : join.runtime_filters)
	{
		if (hj_desc.body.hash_join.n_runtime_filters >= pg_yaap::pipeline::MAX_HASH_JOIN_RUNTIME_FILTERS ||
		    src_n_rfs >= pg_yaap::pipeline::MAX_SEQ_SCAN_RUNTIME_FILTERS)
			break;
		if (!planned_rf.has_target_scan ||
		    probe_pipe.source_table_index != planned_rf.target_scan_table_index ||
		    planned_rf.target_scan_col_idx >= std::numeric_limits<uint16_t>::max())
			continue;

		size_t matched_key_idx = std::numeric_limits<size_t>::max();
		for (size_t key_idx = 0;
		     key_idx < probe_keys.size() && key_idx < build_keys.size() &&
		     key_idx < probe_key_layout.columns.size() && key_idx < build_key_layout.columns.size();
		     ++key_idx)
		{
			if (probe_keys[key_idx] == planned_rf.probe_key_binding &&
			    build_keys[key_idx] == planned_rf.build_key_binding)
			{
				matched_key_idx = key_idx;
				break;
			}
		}
		if (matched_key_idx == std::numeric_limits<size_t>::max())
			continue;
		if (probe_key_layout.columns[matched_key_idx].kind !=
		    build_key_layout.columns[matched_key_idx].kind)
			continue;

		const ColumnSchema *probe_key_col = nullptr;
		const ColumnSchema *build_key_col = nullptr;
		if (!LookupRawColumn(probe_keys[matched_key_idx], probe_cols, probe_schema, probe_key_col) ||
		    !LookupRawColumn(build_keys[matched_key_idx], build_cols, build_schema, build_key_col) ||
		    probe_key_col == nullptr || build_key_col == nullptr ||
		    probe_key_col->storage_phys != planned_rf.storage_phys ||
		    probe_key_col->storage_phys != build_key_col->storage_phys ||
		    pg_yaap::pipeline::ColumnSchemaIsDecimal(*probe_key_col) ||
		    pg_yaap::pipeline::ColumnSchemaIsDecimal(*build_key_col) ||
		    pg_yaap::pipeline::ColumnSchemaIsSingleByteChar(*probe_key_col) ||
		    pg_yaap::pipeline::ColumnSchemaIsSingleByteChar(*build_key_col))
			continue;

		const uint16_t rf_id = lctx.builder->AddRuntimeFilter(
			planned_rf.storage_phys, planned_rf.estimated_build_rows);
		if (rf_id == std::numeric_limits<uint16_t>::max())
			continue;

		pg_yaap::pipeline::SeqScanRuntimeFilterSpec desc{};
		desc.filter_id = rf_id;
		desc.attno = static_cast<uint16_t>(planned_rf.target_scan_col_idx + 1u);
		desc.storage_phys = planned_rf.storage_phys;
		src_rfs[src_n_rfs++] = desc;
		const uint8_t hj_rf_idx = hj_desc.body.hash_join.n_runtime_filters++;
		hj_desc.body.hash_join.runtime_filter_ids[hj_rf_idx] = rf_id;
		hj_desc.body.hash_join.runtime_filter_key_idx[hj_rf_idx] =
			static_cast<uint8_t>(matched_key_idx);
		if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
		{
			pg_yaap::host_ops::TraceLogf(
				"pg_yaap: attached runtime filter relid=%u attno=%u key_idx=%zu est_rows=%llu mode=%d bmp=%d idx=%d",
				src_relid,
				static_cast<unsigned>(desc.attno),
				matched_key_idx,
				static_cast<unsigned long long>(planned_rf.estimated_build_rows),
				static_cast<int>(join_mode),
				is_bmp_src ? 1 : 0,
				is_idx_src ? 1 : 0);
		}
	}
}

}  // namespace pg_yaap::compiler_detail
