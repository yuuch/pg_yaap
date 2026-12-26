#include "compiler/compile_join_internal.hpp"

namespace pg_yaap::compiler_detail {

void
AttachHashJoinRuntimeFilters(
	const PhysicalHashJoin &join,
	pg_yaap::pipeline::HashJoinMatchMode join_mode,
	uint32_t probe_pid,
	const PhysicalOperator *probe_source_op,
	const std::vector<ColumnRef> &probe_keys,
	const std::vector<ColumnRef> &build_keys,
	const TupleDataLayoutSpec &probe_key_layout,
	const TupleDataLayoutSpec &build_key_layout,
	const std::vector<ColumnRef> &probe_cols,
	const std::vector<ColumnSchema> &probe_schema,
	const std::vector<ColumnRef> &build_cols,
	const std::vector<ColumnSchema> &build_schema,
	uint64_t build_estimated_rows,
	LoweringContext &lctx,
	pipeline::OpDescriptor &hj_desc)
{
	/* Push runtime Bloom + Min/Max filters from build keys to the probe-side
	 * SEQ_SCAN, BITMAP_HEAP_SCAN, or INDEX_SCAN whenever join semantics allow
	 * dropping unmatched probe rows. */
	const bool runtime_filter_safe_mode =
		!join.null_keys_match && (
		join_mode == pg_yaap::pipeline::HashJoinMatchMode::INNER ||
		join_mode == pg_yaap::pipeline::HashJoinMatchMode::RIGHT ||
		join_mode == pg_yaap::pipeline::HashJoinMatchMode::SEMI ||
		join_mode == pg_yaap::pipeline::HashJoinMatchMode::BUILD_SEMI ||
		join_mode == pg_yaap::pipeline::HashJoinMatchMode::BUILD_ANTI);
	DraftPipeline &probe_pipe = lctx.builder->Pipeline(probe_pid);
	bool probe_pipe_safe = probe_pipe.has_source &&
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
			if ((mid.kind == pipeline::OpKind::HASH_JOIN || mid.kind == pipeline::OpKind::HASH_JOIN_PROBE) &&
				(mid.body.hash_join.join_mode == pg_yaap::pipeline::HashJoinMatchMode::INNER ||
				 mid.body.hash_join.join_mode == pg_yaap::pipeline::HashJoinMatchMode::SEMI))
				continue;
			probe_pipe_safe = false;
			break;
		}
	}
	if (!runtime_filter_safe_mode || !probe_pipe_safe ||
		probe_keys.empty() || build_keys.empty() ||
		probe_key_layout.columns.empty() || build_key_layout.columns.empty())
	{
		return;
	}

	for (size_t key_idx = 0;
		 key_idx < probe_keys.size() && key_idx < build_keys.size() &&
		 key_idx < probe_key_layout.columns.size() && key_idx < build_key_layout.columns.size() &&
		 hj_desc.body.hash_join.n_runtime_filters < pg_yaap::pipeline::MAX_HASH_JOIN_RUNTIME_FILTERS;
		 ++key_idx)
	{
		if (probe_key_layout.columns[key_idx].kind != build_key_layout.columns[key_idx].kind)
			continue;
		const ColumnSchema *probe_key_col = nullptr;
		const ColumnSchema *build_key_col = nullptr;
		if (!LookupRawColumn(probe_keys[key_idx], probe_cols, probe_schema, probe_key_col) ||
			!LookupRawColumn(build_keys[key_idx], build_cols, build_schema, build_key_col) ||
			probe_key_col == nullptr || build_key_col == nullptr ||
			probe_key_col->storage_phys != build_key_col->storage_phys ||
			pg_yaap::pipeline::ColumnSchemaIsDecimal(*probe_key_col) ||
			pg_yaap::pipeline::ColumnSchemaIsDecimal(*build_key_col) ||
			pg_yaap::pipeline::ColumnSchemaIsSingleByteChar(*probe_key_col) ||
			pg_yaap::pipeline::ColumnSchemaIsSingleByteChar(*build_key_col) ||
			(probe_key_col->storage_phys != yaap::core::PhysicalType::INT8 &&
			 probe_key_col->storage_phys != yaap::core::PhysicalType::INT16 &&
			 probe_key_col->storage_phys != yaap::core::PhysicalType::INT32 &&
			 probe_key_col->storage_phys != yaap::core::PhysicalType::UINT32 &&
			 probe_key_col->storage_phys != yaap::core::PhysicalType::INT64))
			continue;
		const PhysicalOperator *opt_cur = probe_source_op;
		ColumnRef key_ref = probe_keys[key_idx];
		bool scan_path_may_throw = false;
		while (opt_cur != nullptr && !scan_path_may_throw)
		{
			if (opt_cur->type == PhysicalOperatorType::TABLE_SCAN)
			{
				const auto *opt_scan = static_cast<const PhysicalTableScan *>(opt_cur);
				for (const Expression *fe : opt_scan->filters)
				{
					if (!yaap::core::IsGuaranteedNonThrowingExpr(fe, true, false))
					{
						scan_path_may_throw = true;
						break;
					}
				}
				if (scan_path_may_throw)
					break;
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
				if (src_relid == opt_scan->relid &&
					key_ref.table_index == opt_scan->table_index &&
					key_ref.IsValid() &&
					src_n_rfs < pg_yaap::pipeline::MAX_SEQ_SCAN_RUNTIME_FILTERS)
				{
					const uint16_t rf_id = lctx.builder->AddRuntimeFilter(
						probe_key_col->storage_phys, build_estimated_rows);
					if (rf_id != std::numeric_limits<uint16_t>::max())
					{
						pg_yaap::pipeline::SeqScanRuntimeFilterSpec desc{};
						desc.filter_id = rf_id;
						desc.attno = static_cast<uint16_t>(key_ref.column_index.index + 1);
						desc.storage_phys = probe_key_col->storage_phys;
						src_rfs[src_n_rfs++] = desc;
						const uint8_t hj_rf_idx = hj_desc.body.hash_join.n_runtime_filters++;
						hj_desc.body.hash_join.runtime_filter_ids[hj_rf_idx] = rf_id;
						hj_desc.body.hash_join.runtime_filter_key_idx[hj_rf_idx] = static_cast<uint8_t>(key_idx);
						if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
							pg_yaap::host_ops::TraceLogf("pg_yaap: attached runtime filter relid=%u attno=%u key_idx=%zu est_rows=%llu mode=%d bmp=%d idx=%d",
								 src_relid,
								 static_cast<unsigned>(desc.attno),
								 key_idx,
								 static_cast<unsigned long long>(build_estimated_rows),
								 static_cast<int>(join_mode),
								 is_bmp_src ? 1 : 0,
								 is_idx_src ? 1 : 0);
					}
				}
				break;
			}
			if (opt_cur->type == PhysicalOperatorType::FILTER && opt_cur->children.size() == 1)
			{
				for (const Expression *fe : static_cast<const PhysicalFilter *>(opt_cur)->expressions)
				{
					if (!yaap::core::IsGuaranteedNonThrowingExpr(fe, true, false))
					{
						scan_path_may_throw = true;
						break;
					}
				}
				if (scan_path_may_throw)
					break;
				opt_cur = opt_cur->children[0].get();
				continue;
			}
			if (opt_cur->type == PhysicalOperatorType::PROJECTION && opt_cur->children.size() == 1)
			{
				const auto *opt_proj = static_cast<const PhysicalProjection *>(opt_cur);
				for (const Expression *pe : opt_proj->select_list)
				{
					if (!yaap::core::IsGuaranteedNonThrowingExpr(pe, true, false))
					{
						scan_path_may_throw = true;
						break;
					}
				}
				if (scan_path_may_throw)
					break;
				bool remapped = false;
				for (size_t pi = 0; pi < opt_proj->outputs.size() && pi < opt_proj->select_list.size(); ++pi)
				{
					if (opt_proj->outputs[pi].binding == key_ref)
					{
						const auto *cr = dynamic_cast<const BoundColumnRefExpression *>(opt_proj->select_list[pi]);
						if (cr == nullptr)
							break;
						key_ref = cr->binding;
						remapped = true;
						break;
					}
				}
				if (key_ref.table_index == opt_proj->table_index && !remapped)
					break;
				opt_cur = opt_cur->children[0].get();
				continue;
			}
			if (opt_cur->type == PhysicalOperatorType::HASH_JOIN && opt_cur->children.size() == 2)
			{
				const auto *inner_opt_join = static_cast<const PhysicalHashJoin *>(opt_cur);
				if (inner_opt_join->join_type != yaap::JOIN_INNER &&
					inner_opt_join->join_type != yaap::JOIN_SEMI)
					break;
				opt_cur = inner_opt_join->build_left
					? inner_opt_join->children[1].get()
					: inner_opt_join->children[0].get();
				continue;
			}
			if (opt_cur->type == PhysicalOperatorType::CROSS_PRODUCT && opt_cur->children.size() == 2 &&
				opt_cur->children[0] != nullptr && opt_cur->children[1] != nullptr)
			{
				const bool l_gate =
					IsPhysicalExplicitOnetimeGate(*opt_cur->children[0]) ||
					IsPhysicalDummyRootedGate(*opt_cur->children[0]);
				const bool r_gate =
					IsPhysicalExplicitOnetimeGate(*opt_cur->children[1]) ||
					IsPhysicalDummyRootedGate(*opt_cur->children[1]);
				bool cp_swap = false;
				if (r_gate && !l_gate)
					cp_swap = false;
				else if (l_gate && !r_gate)
					cp_swap = true;
				else
					cp_swap = (opt_cur->children[0]->estimated_cardinality <=
							   opt_cur->children[1]->estimated_cardinality);
				opt_cur = cp_swap ? opt_cur->children[1].get() : opt_cur->children[0].get();
				continue;
			}
			break;
		}
	}
}

}  // namespace pg_yaap::compiler_detail
