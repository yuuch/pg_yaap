/*-------------------------------------------------------------------------
 *
 * pipeline_descriptor.cpp
 *	  Cross-process pipeline & operator descriptor serialization and worker
 *	  reconstruction helpers.
 *
 *-------------------------------------------------------------------------
 */

extern "C" {
#include "postgres.h"
#include "storage/lmgr.h"
#include "utils/elog.h"
}

#include <algorithm>
#include <cstring>
#include <unordered_set>

#include "runtime/dsm_control.hpp"
#include "operators/sink/output_sink.hpp"
#include "operators/join/exec_cross_product.hpp"
#include "operators/join/exec_range_join.hpp"
#include "operators/scan/exec_delim_scan.hpp"
#include "operators/scan/exec_dummy_scan.hpp"
#include "operators/scan/exec_materialize.hpp"
#include "operators/filter_proj/exec_expand_rows.hpp"
#include "operators/filter_proj/exec_filter.hpp"
#include "operators/filter_proj/exec_limit.hpp"
#include "operators/aggregate/exec_hash_aggregate.hpp"
#include "operators/join/exec_hash_join.hpp"
#include "operators/join/exec_hash_join_probe.hpp"
#include "runtime/exec_operator.hpp"
#include "operators/sort_window/exec_order.hpp"
#include "operators/aggregate/exec_perfect_hash_aggregate.hpp"
#include "operators/filter_proj/exec_projection.hpp"
#include "operators/scan/exec_bitmap_heap_scan.hpp"
#include "operators/scan/exec_index_scan.hpp"
#include "operators/scan/exec_seq_scan.hpp"
#include "operators/sort_window/exec_top_n.hpp"
#include "operators/sort_window/exec_window.hpp"
#include "row_store/tuple_data_collection.hpp"
#include "runtime/pipeline.hpp"
#include "runtime/pipeline_descriptor.hpp"

namespace pg_yaap {
namespace pipeline {

namespace {

static dsa_pointer
LookupChannelPayload(const SharedChannelState *channels,
                     uint32_t num_channels,
                     SharedChannelId cid) noexcept
{
	if (channels == nullptr || cid >= num_channels)
		return InvalidDsaPointer;
	return static_cast<dsa_pointer>(
		pg_atomic_read_membarrier_u64(const_cast<pg_atomic_uint64 *>(&channels[cid].payload_dp)));
}

static std::unique_ptr<ExecOperator>
ReconstructOp(const OpDescriptor &op,
              const void *plan_image_base,
              uint32_t plan_image_bytes,
              dsa_pointer aligned_base_dp,
              const StageExecSlot *stage_slots,
              uint32_t num_stages,
              const SharedChannelState *channels,
              uint32_t num_channels,
              const dsa_pointer *runtime_filters,
              uint32_t num_runtime_filters,
              ExecCtx &ctx)
{
	const dsa_pointer primary_payload_dp =
		LookupChannelPayload(channels, num_channels, op.shared_channel_id);

	switch (op.kind)
	{
		case OpKind::SEQ_SCAN:
		{
			auto scan = std::make_unique<ExecSeqScan>(
				op.body.seq_scan.relid,
				ResolveArenaSchema(plan_image_base, plan_image_bytes, op.body.seq_scan.output_schema),
				op.body.seq_scan.filter_inputs.Resolve(plan_image_base, plan_image_bytes),
				op.body.seq_scan.n_filter_inputs,
				yaap::core::CompiledPlanArenaBuilder::BindExprProgramView(
					plan_image_base, plan_image_bytes, op.body.seq_scan.filter_program),
				primary_payload_dp,
				op.body.seq_scan.is_partitioned != 0,
				op.body.seq_scan.partitions.Resolve(plan_image_base, plan_image_bytes),
				op.body.seq_scan.n_partitions);
			for (uint8_t i = 0; i < op.body.seq_scan.n_runtime_filters && i < MAX_SEQ_SCAN_RUNTIME_FILTERS; ++i)
			{
				const SeqScanRuntimeFilterSpec &rf_spec = op.body.seq_scan.runtime_filters[i];
				SeqScanRuntimeFilterDesc rf_desc{};
				rf_desc.filter_dp = (runtime_filters != nullptr && rf_spec.filter_id < num_runtime_filters)
					? runtime_filters[rf_spec.filter_id]
					: InvalidDsaPointer;
				rf_desc.attno = rf_spec.attno;
				rf_desc.storage_phys = rf_spec.storage_phys;
				if (DsaPointerIsValid(rf_desc.filter_dp))
					scan->AttachRuntimeFilter(rf_desc);
			}
			if (op.body.seq_scan.topn_filter.enabled != 0 &&
			    channels != nullptr &&
			    op.body.seq_scan.topn_filter.topn_channel_id < num_channels)
			{
				const SeqScanTopNFilterSpec &tf_spec = op.body.seq_scan.topn_filter;
				ExecSeqScan::TopNFilterBinding tf_bind{};
				tf_bind.channel = &channels[tf_spec.topn_channel_id];
				tf_bind.attno = tf_spec.attno;
				tf_bind.storage_phys = tf_spec.storage_phys;
				tf_bind.asc = (tf_spec.asc != 0);
				tf_bind.nulls_first = (tf_spec.nulls_first != 0);
				tf_bind.has_null = (tf_spec.has_null != 0);
				tf_bind.enabled = true;
				scan->AttachTopNFilter(tf_bind);
			}
			scan->SetTableSample(
				static_cast<TableSampleModeDesc>(op.body.seq_scan.sample_mode),
				op.body.seq_scan.sample_cutoff,
				op.body.seq_scan.sample_has_seed != 0,
				op.body.seq_scan.sample_seed);
			return scan;
		}

		case OpKind::BITMAP_HEAP_SCAN:
		{
			const BitmapScanOpBody &b = op.body.bitmap_scan;
			auto scan = std::make_unique<ExecBitmapHeapScan>(
				b.relid,
				plan_image_base,
				plan_image_bytes,
				ResolveArenaSchema(plan_image_base, plan_image_bytes, b.output_schema),
				b.residual_filter_inputs.Resolve(plan_image_base, plan_image_bytes),
				b.n_residual_filter_inputs,
				yaap::core::CompiledPlanArenaBuilder::BindExprProgramView(
					plan_image_base, plan_image_bytes, b.residual_filter_program),
				b.recheck_filter_inputs.Resolve(plan_image_base, plan_image_bytes),
				b.n_recheck_filter_inputs,
				yaap::core::CompiledPlanArenaBuilder::BindExprProgramView(
					plan_image_base, plan_image_bytes, b.recheck_filter_program),
				b.bitmap_nodes.Resolve(plan_image_base, plan_image_bytes),
				b.bitmap_nodes.count,
				b.bitmap_root,
				b.estimated_heap_pages,
				primary_payload_dp,
				b.is_partitioned != 0,
				b.partitions.Resolve(plan_image_base, plan_image_bytes),
				b.n_partitions);
			for (uint8_t i = 0; i < b.n_runtime_filters && i < MAX_SEQ_SCAN_RUNTIME_FILTERS; ++i)
			{
				const SeqScanRuntimeFilterSpec &rf_spec = b.runtime_filters[i];
				SeqScanRuntimeFilterDesc rf_desc{};
				rf_desc.filter_dp = (runtime_filters != nullptr && rf_spec.filter_id < num_runtime_filters)
					? runtime_filters[rf_spec.filter_id]
					: InvalidDsaPointer;
				rf_desc.attno = rf_spec.attno;
				rf_desc.storage_phys = rf_spec.storage_phys;
				if (DsaPointerIsValid(rf_desc.filter_dp))
					scan->AttachRuntimeFilter(rf_desc);
			}
			return scan;
		}

		case OpKind::INDEX_SCAN:
		case OpKind::INDEX_ONLY_SCAN:
		{
			const IndexScanOpBody &b = op.body.index_scan;
			auto scan = std::make_unique<ExecIndexScan>(
				b.relid,
				b.index_oid,
				plan_image_base,
				plan_image_bytes,
				ResolveArenaSchema(plan_image_base, plan_image_bytes, b.output_schema),
				b.residual_filter_inputs.Resolve(plan_image_base, plan_image_bytes),
				b.n_residual_filter_inputs,
				yaap::core::CompiledPlanArenaBuilder::BindExprProgramView(
					plan_image_base, plan_image_bytes, b.residual_filter_program),
				b.recheck_filter_inputs.Resolve(plan_image_base, plan_image_bytes),
				b.n_recheck_filter_inputs,
				yaap::core::CompiledPlanArenaBuilder::BindExprProgramView(
					plan_image_base, plan_image_bytes, b.recheck_filter_program),
				b.index_keys.Resolve(plan_image_base, plan_image_bytes),
				b.index_keys.count,
				b.index_only_cols.Resolve(plan_image_base, plan_image_bytes),
				b.index_only_cols.count,
				b.estimated_heap_pages,
				b.estimated_index_rows,
				b.is_index_only != 0,
				b.is_backward != 0,
				b.preserves_order != 0,
				primary_payload_dp,
				b.is_partitioned != 0,
				b.partitions.Resolve(plan_image_base, plan_image_bytes),
				b.n_partitions);
			for (uint8_t i = 0; i < b.n_runtime_filters && i < MAX_SEQ_SCAN_RUNTIME_FILTERS; ++i)
			{
				const SeqScanRuntimeFilterSpec &rf_spec = b.runtime_filters[i];
				SeqScanRuntimeFilterDesc rf_desc{};
				rf_desc.filter_dp = (runtime_filters != nullptr && rf_spec.filter_id < num_runtime_filters)
					? runtime_filters[rf_spec.filter_id]
					: InvalidDsaPointer;
				rf_desc.attno = rf_spec.attno;
				rf_desc.storage_phys = rf_spec.storage_phys;
				if (DsaPointerIsValid(rf_desc.filter_dp))
					scan->AttachRuntimeFilter(rf_desc);
			}
			return scan;
		}

		case OpKind::MATERIALIZE:
		{
			const dsa_pointer scan_dp = (stage_slots != nullptr && op.stage_id < num_stages)
				? stage_slots[op.stage_id].aux_dp
				: InvalidDsaPointer;
			return std::make_unique<ExecMaterialize>(
				ResolveArenaLayout(plan_image_base, plan_image_bytes, op.body.materialize.layout),
				ResolveArenaDsaPointer(aligned_base_dp, op.body.materialize.layout),
				primary_payload_dp,
				scan_dp);
		}

		case OpKind::DELIM_SCAN:
			return std::make_unique<ExecDelimScan>(primary_payload_dp);

		case OpKind::DUMMY_SCAN:
			return std::make_unique<ExecDummyScan>(primary_payload_dp);

		case OpKind::VALUES_SCAN:
		{
			PgVector<yaap::core::ExprProgram> rows{
				PgMemoryContextAllocator<yaap::core::ExprProgram>(ctx.mcxt)};
			if (!op.body.values_scan.row_programs.empty())
			{
				const auto *descs = op.body.values_scan.row_programs.Resolve(
					plan_image_base, plan_image_bytes);
				rows.reserve(op.body.values_scan.row_programs.count);
				for (uint32_t i = 0; i < op.body.values_scan.row_programs.count; ++i)
				{
					rows.push_back(yaap::core::CompiledPlanArenaBuilder::BindExprProgramView(
						plan_image_base, plan_image_bytes, descs[i]));
				}
			}
			return std::make_unique<ExecValuesScan>(
				ResolveArenaSchema(plan_image_base, plan_image_bytes, op.body.values_scan.output_schema),
				std::move(rows),
				primary_payload_dp);
		}

		case OpKind::HASH_AGGREGATE:
		case OpKind::PERFECT_HASH_AGGREGATE:
		{
			const HashAggOpBody &body = op.kind == OpKind::PERFECT_HASH_AGGREGATE
				? op.body.perfect_hash_agg
				: op.body.hash_agg;
			const auto *layout = ResolveArenaLayout(plan_image_base, plan_image_bytes, body.layout);
			const dsa_pointer layout_dp = ResolveArenaDsaPointer(aligned_base_dp, body.layout);
			if (op.kind == OpKind::PERFECT_HASH_AGGREGATE)
				return std::make_unique<ExecPerfectHashAggregate>(
					layout,
					layout_dp,
					primary_payload_dp,
					body.max_groups,
					body.perfect_hash_capacity);

			return std::make_unique<ExecHashAggregate>(
				layout,
				layout_dp,
				primary_payload_dp,
				body.max_groups);
		}

		case OpKind::ORDER:
			return std::make_unique<ExecOrder>(
				op.body.order.sort_keys.Resolve(plan_image_base, plan_image_bytes),
				op.body.order.n_sort_keys,
				ResolveArenaLayout(plan_image_base, plan_image_bytes, op.body.order.key_layout),
				ResolveArenaLayout(plan_image_base, plan_image_bytes, op.body.order.payload_layout),
				ResolveArenaDsaPointer(aligned_base_dp, op.body.order.payload_layout),
				primary_payload_dp,
				op.body.order.max_rows,
				op.body.order.limit_count,
				op.body.order.limit_offset,
				op.body.order.limit_with_ties,
				op.body.order.has_limit,
				op.body.order.limit_param_slot,
				op.body.order.offset_param_slot);

		case OpKind::TOP_N:
			return std::make_unique<ExecTopN>(
				ResolveArenaSchema(plan_image_base, plan_image_bytes, op.body.top_n.input_schema),
				ResolveArenaLayout(plan_image_base, plan_image_bytes, op.body.top_n.layout),
				ResolveArenaDsaPointer(aligned_base_dp, op.body.top_n.layout),
				op.body.top_n.sort_keys.Resolve(plan_image_base, plan_image_bytes),
				op.body.top_n.n_sort_keys,
				primary_payload_dp,
				op.body.top_n.max_rows,
				op.body.top_n.offset_rows,
				op.body.top_n.with_ties != 0);

		case OpKind::WINDOW:
			return std::make_unique<ExecWindow>(
				ResolveArenaLayout(plan_image_base, plan_image_bytes, op.body.window.layout),
				ResolveArenaDsaPointer(aligned_base_dp, op.body.window.layout),
				op.body.window.partition_keys.Resolve(plan_image_base, plan_image_bytes),
				op.body.window.n_partition_keys,
				op.body.window.order_keys.Resolve(plan_image_base, plan_image_bytes),
				op.body.window.n_order_keys,
				op.body.window.window_funcs.Resolve(plan_image_base, plan_image_bytes),
				op.body.window.n_window_funcs,
				primary_payload_dp,
				op.body.window.rank_limit);

		case OpKind::STREAMING_WINDOW:
			return std::make_unique<ExecStreamingWindow>(
				ResolveArenaLayout(plan_image_base, plan_image_bytes, op.body.window.layout),
				op.body.window.order_keys.Resolve(plan_image_base, plan_image_bytes),
				op.body.window.n_order_keys,
				op.body.window.window_funcs.Resolve(plan_image_base, plan_image_bytes),
				op.body.window.n_window_funcs);

		case OpKind::OUTPUT:
			return std::make_unique<OutputSink>(
				ResolveArenaSchema(plan_image_base, plan_image_bytes, op.body.output.input_schema),
				ResolveArenaLayout(plan_image_base, plan_image_bytes, op.body.output.layout),
				ResolveArenaDsaPointer(aligned_base_dp, op.body.output.layout),
				primary_payload_dp);

		case OpKind::FILTER:
			return std::make_unique<ExecFilter>(
				yaap::core::CompiledPlanArenaBuilder::BindExprProgramView(
					plan_image_base, plan_image_bytes, op.body.filter.program));

		case OpKind::LIMIT:
			return std::make_unique<ExecLimit>(
				op.body.limit.limit_count,
				op.body.limit.limit_offset,
				primary_payload_dp,
				op.body.limit.has_limit,
				op.body.limit.limit_param_slot,
				op.body.limit.offset_param_slot);

		case OpKind::EXPAND_ROWS:
			return std::make_unique<ExecExpandRows>(
				ResolveArenaSchema(plan_image_base, plan_image_bytes, op.body.expand_rows.schema),
				op.body.expand_rows.count_slot);

		case OpKind::PROJECTION:
			return std::make_unique<ExecProjection>(
				yaap::core::CompiledPlanArenaBuilder::BindExprProgramView(
					plan_image_base, plan_image_bytes, op.body.project.program));

		case OpKind::HASH_JOIN:
		case OpKind::HASH_JOIN_PROBE:
		case OpKind::HASH_JOIN_SOURCE:
		{
			auto join = std::make_unique<ExecHashJoin>(
				ResolveArenaLayout(plan_image_base, plan_image_bytes, op.body.hash_join.left_key_layout),
				ResolveArenaDsaPointer(aligned_base_dp, op.body.hash_join.left_key_layout),
				ResolveArenaLayout(plan_image_base, plan_image_bytes, op.body.hash_join.right_key_layout),
				ResolveArenaDsaPointer(aligned_base_dp, op.body.hash_join.right_key_layout),
				ResolveArenaLayout(plan_image_base, plan_image_bytes, op.body.hash_join.left_payload_layout),
				ResolveArenaLayout(plan_image_base, plan_image_bytes, op.body.hash_join.right_payload_layout),
				ResolveArenaDsaPointer(aligned_base_dp, op.body.hash_join.right_payload_layout),
				op.body.hash_join.output_columns.Resolve(plan_image_base, plan_image_bytes),
				op.body.hash_join.output_column_count,
				op.body.hash_join.filter_inputs.Resolve(plan_image_base, plan_image_bytes),
				op.body.hash_join.n_filter_inputs,
				yaap::core::CompiledPlanArenaBuilder::BindExprProgramView(
					plan_image_base, plan_image_bytes, op.body.hash_join.filter_program),
				op.body.hash_join.join_mode,
				primary_payload_dp,
				op.body.hash_join.n_left_keys,
				op.body.hash_join.n_right_keys,
				op.body.hash_join.max_rows);
			for (uint8_t i = 0;
			     i < op.body.hash_join.n_runtime_filters && i < MAX_HASH_JOIN_RUNTIME_FILTERS;
			     ++i)
			{
				const uint16_t fid = op.body.hash_join.runtime_filter_ids[i];
				const dsa_pointer rf_dp = (runtime_filters != nullptr && fid < num_runtime_filters)
					? runtime_filters[fid]
					: InvalidDsaPointer;
				if (DsaPointerIsValid(rf_dp))
					join->AddRuntimeFilter(rf_dp, op.body.hash_join.runtime_filter_key_idx[i]);
			}
			join->set_null_keys_match(op.body.hash_join.null_keys_match != 0);
			join->set_null_aware_mark(op.body.hash_join.null_aware_mark != 0);
			join->set_has_partition_probe(op.body.hash_join.has_partition_probe != 0);
			if (op.kind == OpKind::HASH_JOIN_PROBE)
				return std::make_unique<ExecHashJoinProbe>(std::move(join));
			if (op.kind == OpKind::HASH_JOIN_SOURCE)
				return std::make_unique<ExecHashJoinSource>(std::move(join));
			return join;
		}

		case OpKind::CROSS_PRODUCT:
			return std::make_unique<ExecCrossProduct>(
				ResolveArenaLayout(plan_image_base, plan_image_bytes, op.body.cross_product.right_payload_layout),
				ResolveArenaDsaPointer(aligned_base_dp, op.body.cross_product.right_payload_layout),
				op.body.cross_product.output_columns.Resolve(plan_image_base, plan_image_bytes),
				op.body.cross_product.output_column_count,
				primary_payload_dp,
				op.body.cross_product.max_rows);

		case OpKind::RANGE_JOIN:
			return std::make_unique<ExecRangeJoin>(
				ResolveArenaLayout(plan_image_base, plan_image_bytes, op.body.range_join.right_payload_layout),
				ResolveArenaDsaPointer(aligned_base_dp, op.body.range_join.right_payload_layout),
				op.body.range_join.output_columns.Resolve(plan_image_base, plan_image_bytes),
				op.body.range_join.output_column_count,
				op.body.range_join.filter_inputs.Resolve(plan_image_base, plan_image_bytes),
				op.body.range_join.n_filter_inputs,
				yaap::core::CompiledPlanArenaBuilder::BindExprProgramView(
					plan_image_base, plan_image_bytes, op.body.range_join.filter_program),
				op.body.range_join.preds,
				op.body.range_join.n_preds,
				primary_payload_dp,
				op.body.range_join.max_rows);
	}

	elog(ERROR, "pg_yaap: unknown OpKind %u during reconstruction", (unsigned) op.kind);
	return nullptr;
}

static void
BindChannelsForReconstructedOp(ExecOperator &op,
                               const OpDescriptor &desc,
                               SharedChannelState *channels,
                               uint32_t num_channels)
{
	SharedChannelState *primary = (channels != nullptr && desc.shared_channel_id < num_channels)
		? &channels[desc.shared_channel_id]
		: nullptr;
	SharedChannelState *secondary = (channels != nullptr && desc.secondary_channel_id < num_channels)
		? &channels[desc.secondary_channel_id]
		: nullptr;
	op.BindSharedChannels(primary, secondary);
	if (desc.kind == OpKind::HASH_JOIN_PROBE)
		static_cast<ExecHashJoinProbe &>(op).join().BindSharedChannels(primary, secondary);
	if (desc.kind == OpKind::HASH_JOIN_SOURCE)
		static_cast<ExecHashJoinSource &>(op).join().BindSharedChannels(primary, secondary);
}

}  /* namespace */

dsa_pointer
SerializeTupleDataLayout(const TupleDataLayoutSpec &spec, dsa_area *dsa)
{
	const uint32_t bytes = TupleDataLayoutSerializedBytes(spec);
	dsa_pointer layout_dp = dsa_allocate0(dsa, bytes);
	TupleDataLayoutSerializeTo(spec, dsa_get_address(dsa, layout_dp), bytes);
	return layout_dp;
}

dsa_pointer
CloneTupleDataLayoutInDsa(const TupleDataLayout *src, dsa_area *dsa)
{
	if (src == nullptr || src->total_bytes < offsetof(TupleDataLayout, columns))
		elog(ERROR, "pg_yaap: CloneTupleDataLayoutInDsa invalid source layout");
	dsa_pointer layout_dp = dsa_allocate0(dsa, src->total_bytes);
	std::memcpy(dsa_get_address(dsa, layout_dp), src, src->total_bytes);
	return layout_dp;
}

void
AcquireCompiledPlanPartitionLocks(const yaap::core::FrozenCompiledPlan &plan)
{
	if (plan.empty())
		return;

	const auto *hdr = plan.Header<CompiledPlanHeader>();
	if (hdr == nullptr || hdr->magic != yaap::core::kCompiledPlanMagic ||
	    hdr->binary_abi_tag != kCompiledPlanBinaryAbiTag ||
	    hdr->total_bytes != plan.size())
		elog(ERROR, "pg_yaap: invalid CompiledPlanHeader in AcquireCompiledPlanPartitionLocks");

	const OpDescriptor *stages = hdr->stages.Resolve(plan.data(), plan.size());
	if (stages == nullptr)
		return;

	for (uint32_t s = 0; s < hdr->num_stages; ++s)
	{
		if (stages[s].kind == OpKind::SEQ_SCAN)
		{
			const SeqScanOpBody &scan = stages[s].body.seq_scan;
			if (OidIsValid(scan.relid))
				LockRelationOid(scan.relid, AccessShareLock);
			if (scan.is_partitioned != 0 && scan.n_partitions > 0 && !scan.partitions.empty())
			{
				const SeqScanPartitionDesc *parts = scan.partitions.Resolve(plan.data(), plan.size());
				if (parts != nullptr)
				{
					for (uint32_t i = 0; i < scan.n_partitions; ++i)
					{
						if (OidIsValid(parts[i].relid))
							LockRelationOid(parts[i].relid, AccessShareLock);
					}
				}
			}
		}
		else if (stages[s].kind == OpKind::BITMAP_HEAP_SCAN)
		{
			const BitmapScanOpBody &scan = stages[s].body.bitmap_scan;
			if (OidIsValid(scan.relid))
				LockRelationOid(scan.relid, AccessShareLock);
			if (scan.is_partitioned != 0 && scan.n_partitions > 0 && !scan.partitions.empty())
			{
				const SeqScanPartitionDesc *parts = scan.partitions.Resolve(plan.data(), plan.size());
				if (parts != nullptr)
				{
					for (uint32_t i = 0; i < scan.n_partitions; ++i)
					{
						if (OidIsValid(parts[i].relid))
							LockRelationOid(parts[i].relid, AccessShareLock);
					}
				}
			}
			if (!scan.bitmap_nodes.empty())
			{
				const BitmapNodeSpec *nodes = scan.bitmap_nodes.Resolve(plan.data(), plan.size());
				if (nodes != nullptr)
				{
					for (uint32_t n = 0; n < scan.bitmap_nodes.count; ++n)
					{
						if (OidIsValid(nodes[n].index_oid))
							LockRelationOid(nodes[n].index_oid, AccessShareLock);
						if (!nodes[n].partition_index_oids.empty())
						{
							const Oid *poids = nodes[n].partition_index_oids.Resolve(
								plan.data(), plan.size());
							if (poids != nullptr)
							{
								for (uint32_t p = 0; p < nodes[n].partition_index_oids.count; ++p)
								{
									if (OidIsValid(poids[p]))
										LockRelationOid(poids[p], AccessShareLock);
								}
							}
						}
					}
				}
			}
		}
		else if (stages[s].kind == OpKind::INDEX_SCAN ||
		         stages[s].kind == OpKind::INDEX_ONLY_SCAN)
		{
			const IndexScanOpBody &scan = stages[s].body.index_scan;
			if (OidIsValid(scan.relid))
				LockRelationOid(scan.relid, AccessShareLock);
			if (OidIsValid(scan.index_oid))
				LockRelationOid(scan.index_oid, AccessShareLock);
			if (scan.is_partitioned != 0 && scan.n_partitions > 0 && !scan.partitions.empty())
			{
				const IndexScanPartitionDesc *parts = scan.partitions.Resolve(plan.data(), plan.size());
				if (parts != nullptr)
				{
					for (uint32_t i = 0; i < scan.n_partitions; ++i)
					{
						if (OidIsValid(parts[i].relid))
							LockRelationOid(parts[i].relid, AccessShareLock);
						if (OidIsValid(parts[i].index_oid))
							LockRelationOid(parts[i].index_oid, AccessShareLock);
					}
				}
			}
		}
	}
}

const void *
PublishPlanImage(const yaap::core::FrozenCompiledPlan &plan,
                 dsa_area *dsa,
                 PipelineSharedControl *ctl,
                 const ExternalSpoolMap *external_spools)
{
	if (ctl == nullptr)
		return nullptr;
	ctl->plan_image_root = InvalidDsaPointer;
	ctl->plan_image_aligned_dp = InvalidDsaPointer;
	ctl->plan_image_bytes = 0;
	ctl->plan_image_align_pad = 0;
	ctl->num_pipelines = 0;
	ctl->stage_slots_root = InvalidDsaPointer;
	ctl->num_stages = 0;
	ctl->shared_channels_root = InvalidDsaPointer;
	ctl->num_shared_channels = 0;
	ctl->runtime_filters_root = InvalidDsaPointer;
	ctl->num_runtime_filters = 0;

	if (plan.empty() || dsa == nullptr)
		return nullptr;

	const auto *hdr = plan.Header<CompiledPlanHeader>();
	if (hdr == nullptr || hdr->magic != yaap::core::kCompiledPlanMagic ||
	    hdr->binary_abi_tag != kCompiledPlanBinaryAbiTag ||
	    hdr->total_bytes != plan.size())
		elog(ERROR, "pg_yaap: invalid CompiledPlanHeader during PublishPlanImage");

	/* Single 64B-aligned DSA allocation + memcpy so all RelOffset/RelSlice resolve uniformly. */
	const size_t alloc_bytes = static_cast<size_t>(plan.size()) + yaap::core::kCompiledPlanAlignment;
	const dsa_pointer raw_dp = dsa_allocate(dsa, alloc_bytes);
	auto *raw_ptr = static_cast<uint8_t *>(dsa_get_address(dsa, raw_dp));
	const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(raw_ptr);
	const uint32_t pad = static_cast<uint32_t>(
		(yaap::core::kCompiledPlanAlignment - (raw_addr % yaap::core::kCompiledPlanAlignment)) %
		yaap::core::kCompiledPlanAlignment);
	uint8_t *aligned_dst = raw_ptr + pad;
	std::memcpy(aligned_dst, plan.data(), plan.size());
	const dsa_pointer aligned_dp = static_cast<dsa_pointer>(raw_dp + pad);

	const PipelineSpec *pipelines = hdr->pipelines.Resolve(aligned_dst, plan.size());
	const OpDescriptor *stages = hdr->stages.Resolve(aligned_dst, plan.size());
	const SharedChannelSpec *ch_specs = hdr->channels.Resolve(aligned_dst, plan.size());
	const RuntimeFilterSpec *rf_specs = hdr->runtime_filters.Resolve(aligned_dst, plan.size());

	dsa_pointer stage_slots_dp = (hdr->num_stages > 0)
		? dsa_allocate0(dsa, sizeof(StageExecSlot) * hdr->num_stages)
		: InvalidDsaPointer;
	auto *stage_slots = DsaPointerIsValid(stage_slots_dp)
		? static_cast<StageExecSlot *>(dsa_get_address(dsa, stage_slots_dp))
		: nullptr;
	if (stage_slots != nullptr && pipelines != nullptr && stages != nullptr)
	{
		for (uint32_t p = 0; p < hdr->num_pipelines; ++p)
		{
			const PipelineSpec &ps = pipelines[p];
			for (uint32_t i = 0; i < ps.stage_count; ++i)
			{
				const StageId sid = ps.stage_offset + i;
				stage_slots[sid].operator_id = stages[sid].operator_id;
				stage_slots[sid].pipeline_id = ps.pipeline_id;
				stage_slots[sid].aux_dp = (i == 0 && stages[sid].kind == OpKind::MATERIALIZE)
					? CreateMaterializeScan(dsa)
					: InvalidDsaPointer;
				pg_atomic_init_u64(&stage_slots[sid].stats.rows_out, 0);
				pg_atomic_init_u64(&stage_slots[sid].stats.elapsed_ns, 0);
				pg_atomic_init_u64(&stage_slots[sid].stats.calls, 0);
			}
		}
	}

	dsa_pointer rf_root_dp = (hdr->num_runtime_filters > 0)
		? dsa_allocate0(dsa, sizeof(dsa_pointer) * hdr->num_runtime_filters)
		: InvalidDsaPointer;
	auto *rf_dps = DsaPointerIsValid(rf_root_dp)
		? static_cast<dsa_pointer *>(dsa_get_address(dsa, rf_root_dp))
		: nullptr;
	if (rf_dps != nullptr && rf_specs != nullptr)
	{
		for (uint32_t f = 0; f < hdr->num_runtime_filters; ++f)
		{
			const dsa_pointer rf_dp = dsa_allocate_extended(
				dsa, sizeof(HashJoinRuntimeFilter), DSA_ALLOC_ZERO | DSA_ALLOC_NO_OOM);
			if (DsaPointerIsValid(rf_dp))
			{
				auto *rf = static_cast<HashJoinRuntimeFilter *>(dsa_get_address(dsa, rf_dp));
				SpinLockInit(&rf->mutex);
				pg_atomic_init_u32(&rf->ready, 0);
				rf->key_phys = rf_specs[f].key_phys;
				rf->estimated_rows = rf_specs[f].estimated_rows;
				rf->min_val = INT64_MAX;
				rf->max_val = INT64_MIN;
				rf->words_dp = InvalidDsaPointer;
			}
			rf_dps[f] = rf_dp;
		}
	}

	dsa_pointer channels_dp = (hdr->num_shared_channels > 0)
		? dsa_allocate0(dsa, sizeof(SharedChannelState) * hdr->num_shared_channels)
		: InvalidDsaPointer;
	auto *channels = DsaPointerIsValid(channels_dp)
		? static_cast<SharedChannelState *>(dsa_get_address(dsa, channels_dp))
		: nullptr;
	if (channels != nullptr && ch_specs != nullptr)
	{
		for (uint32_t c = 0; c < hdr->num_shared_channels; ++c)
		{
			const SharedChannelSpec &spec = ch_specs[c];
			dsa_pointer payload_dp = InvalidDsaPointer;
			uint32_t borrowed = 0;

			switch (spec.payload_kind)
			{
				case SharedPayloadKind::NONE:
					break;

				case SharedPayloadKind::MATERIALIZE:
				{
					payload_dp = CreateMaterializeShared(dsa);
					auto *sh = static_cast<MaterializeShared *>(dsa_get_address(dsa, payload_dp));
					pg_atomic_write_u32(&sh->remaining_consumers, spec.consumer_count);
					break;
				}

				case SharedPayloadKind::EXTERNAL_MATERIALIZE:
				{
					if (external_spools == nullptr)
						elog(ERROR, "pg_yaap: external_spools map missing for EXTERNAL_MATERIALIZE channel");
					const auto it = external_spools->find(spec.external_key);
					if (it == external_spools->end() || !DsaPointerIsValid(it->second))
						elog(ERROR, "pg_yaap: missing external materialize spool for key %llu",
						     (unsigned long long) spec.external_key);
					payload_dp = it->second;
					borrowed = 1;
					if (spec.consumer_count > 0)
					{
						auto *sh = static_cast<MaterializeShared *>(dsa_get_address(dsa, payload_dp));
						pg_atomic_fetch_add_u32(&sh->remaining_consumers, spec.consumer_count);
					}
					break;
				}

				case SharedPayloadKind::OUTPUT:
				{
					payload_dp = dsa_allocate0(dsa, sizeof(OutputSharedPayload));
					auto *op = static_cast<OutputSharedPayload *>(dsa_get_address(dsa, payload_dp));
					LWLockInitialize(&op->mutex, LWTRANCHE_PARALLEL_QUERY_DSA);
					pg_atomic_init_u32(&op->ready_slots_approx, 0);
					pg_atomic_init_u32(&op->receiver_done, 0);
					break;
				}
			}

			channels[c].owner_operator_id = spec.owner_operator_id;
			channels[c].producer_stage_id = spec.producer_stage_id;
			channels[c].last_consumer_stage_id = spec.last_consumer_stage_id;
			channels[c].payload_borrowed = borrowed;
			pg_atomic_init_u32(&channels[c].remaining_consumers, spec.consumer_count);
			pg_atomic_init_u64(&channels[c].payload_dp, static_cast<uint64>(payload_dp));
		}
	}

	ctl->plan_image_root = raw_dp;
	ctl->plan_image_aligned_dp = aligned_dp;
	ctl->plan_image_bytes = plan.size();
	ctl->plan_image_align_pad = pad;
	ctl->num_pipelines = static_cast<int32>(hdr->num_pipelines);
	ctl->stage_slots_root = stage_slots_dp;
	ctl->num_stages = hdr->num_stages;
	ctl->shared_channels_root = channels_dp;
	ctl->num_shared_channels = hdr->num_shared_channels;
	ctl->runtime_filters_root = rf_root_dp;
	ctl->num_runtime_filters = hdr->num_runtime_filters;
	return aligned_dst;
}

bool
FindPublishedOutputSink(dsa_area *dsa,
                        const PipelineSharedControl *ctl,
                        uint32_t &out_meta_pipeline_id,
                        const SchemaDescriptor *&out_schema,
                        const TupleDataLayout *&out_layout,
                        dsa_pointer &out_layout_dp,
                        dsa_pointer &out_payload_dp)
{
	out_meta_pipeline_id = 0;
	out_schema = nullptr;
	out_layout = nullptr;
	out_layout_dp = InvalidDsaPointer;
	out_payload_dp = InvalidDsaPointer;
	if (dsa == nullptr || ctl == nullptr || !DsaPointerIsValid(ctl->plan_image_aligned_dp))
		return false;

	const void *plan_base = ResolvePlanImageBase(dsa, ctl);
	const uint32_t plan_bytes = ctl->plan_image_bytes;
	if (plan_base == nullptr || plan_bytes < sizeof(CompiledPlanHeader))
		return false;

	const auto *hdr = static_cast<const CompiledPlanHeader *>(plan_base);
	if (hdr->magic != yaap::core::kCompiledPlanMagic ||
	    hdr->binary_abi_tag != kCompiledPlanBinaryAbiTag ||
	    hdr->total_bytes != plan_bytes)
		return false;

	const PipelineSpec *pipelines = hdr->pipelines.Resolve(plan_base, plan_bytes);
	const OpDescriptor *stages = hdr->stages.Resolve(plan_base, plan_bytes);
	if (pipelines == nullptr || stages == nullptr)
		return false;

	const auto *channels = DsaPointerIsValid(ctl->shared_channels_root)
		? static_cast<const SharedChannelState *>(dsa_get_address(dsa, ctl->shared_channels_root))
		: nullptr;

	for (uint32_t i = 0; i < hdr->num_pipelines; ++i)
	{
		const PipelineSpec &ps = pipelines[i];
		if (ps.stage_count == 0 || ps.stage_offset + ps.stage_count > hdr->num_stages)
			continue;
		const OpDescriptor &sink = stages[ps.stage_offset + ps.stage_count - 1];
		if (sink.kind == OpKind::OUTPUT)
		{
			out_meta_pipeline_id = ps.meta_pipeline_id;
			out_schema = ResolveArenaSchema(plan_base, plan_bytes, sink.body.output.input_schema);
			out_layout = ResolveArenaLayout(plan_base, plan_bytes, sink.body.output.layout);
			out_layout_dp = ResolveArenaDsaPointer(ctl->plan_image_aligned_dp, sink.body.output.layout);
			out_payload_dp = LookupChannelPayload(channels, ctl->num_shared_channels, sink.shared_channel_id);
			return out_schema != nullptr &&
			       out_layout != nullptr &&
			       DsaPointerIsValid(out_layout_dp) &&
			       DsaPointerIsValid(out_payload_dp);
		}
	}
	return false;
}

const void *
ResolvePlanImageBase(dsa_area *dsa, const PipelineSharedControl *ctl)
{
	if (dsa == nullptr || ctl == nullptr || !DsaPointerIsValid(ctl->plan_image_root))
		return nullptr;
	const auto *raw_ptr = static_cast<const uint8_t *>(dsa_get_address(dsa, ctl->plan_image_root));
	return raw_ptr != nullptr ? (raw_ptr + ctl->plan_image_align_pad) : nullptr;
}

void
FreePublishedPlanImage(dsa_area *dsa, PipelineSharedControl *ctl)
{
	if (dsa == nullptr || ctl == nullptr)
		return;

	const void *img_base = ResolvePlanImageBase(dsa, ctl);
	const uint32_t img_bytes = ctl->plan_image_bytes;
	const dsa_pointer plan_image_root = ctl->plan_image_root;
	const dsa_pointer stage_slots_root = ctl->stage_slots_root;
	const uint32_t num_stages = ctl->num_stages;
	const dsa_pointer channels_root = ctl->shared_channels_root;
	const uint32_t num_channels = ctl->num_shared_channels;
	const dsa_pointer rf_root = ctl->runtime_filters_root;
	const uint32_t num_rfs = ctl->num_runtime_filters;

	ctl->plan_image_root = InvalidDsaPointer;
	ctl->plan_image_aligned_dp = InvalidDsaPointer;
	ctl->plan_image_bytes = 0;
	ctl->plan_image_align_pad = 0;
	ctl->num_pipelines = 0;
	ctl->stage_slots_root = InvalidDsaPointer;
	ctl->num_stages = 0;
	ctl->shared_channels_root = InvalidDsaPointer;
	ctl->num_shared_channels = 0;
	ctl->runtime_filters_root = InvalidDsaPointer;
	ctl->num_runtime_filters = 0;

	std::unordered_set<dsa_pointer> to_free;
	auto mark = [&](dsa_pointer dp) {
		if (DsaPointerIsValid(dp))
			to_free.insert(dp);
	};

	(void) img_base;
	(void) img_bytes;
	if (DsaPointerIsValid(stage_slots_root))
	{
		const auto *slots = static_cast<const StageExecSlot *>(dsa_get_address(dsa, stage_slots_root));
		if (slots != nullptr)
		{
			for (uint32_t s = 0; s < num_stages; ++s)
				mark(slots[s].aux_dp);
		}
		mark(stage_slots_root);
	}

	if (DsaPointerIsValid(channels_root))
	{
		auto *channels = static_cast<SharedChannelState *>(dsa_get_address(dsa, channels_root));
		if (channels != nullptr)
		{
			for (uint32_t c = 0; c < num_channels; ++c)
			{
				if (channels[c].payload_borrowed != 0)
					continue; /* borrowed external CTE spool owned by query driver */
				const dsa_pointer payload_dp = static_cast<dsa_pointer>(
					pg_atomic_read_u64(&channels[c].payload_dp));
				if (!DsaPointerIsValid(payload_dp))
					continue;
				mark(payload_dp);
			}
		}
		mark(channels_root);
	}

	if (DsaPointerIsValid(rf_root))
	{
		const auto *rf_dps = static_cast<const dsa_pointer *>(dsa_get_address(dsa, rf_root));
		if (rf_dps != nullptr)
		{
			for (uint32_t f = 0; f < num_rfs; ++f)
			{
				if (!DsaPointerIsValid(rf_dps[f]))
					continue;
				const auto *rf = static_cast<const HashJoinRuntimeFilter *>(
					dsa_get_address(dsa, rf_dps[f]));
				if (rf != nullptr)
					mark(rf->words_dp);
				mark(rf_dps[f]);
			}
		}
		mark(rf_root);
	}

	mark(plan_image_root);

	for (dsa_pointer dp : to_free)
		dsa_free(dsa, dp);
}

void
AttachOperatorKernels(const void *plan_image_base,
                      uint32_t plan_image_bytes,
                      PipelineSharedControl *ctl,
                      ExecCtx &exec_ctx,
                      PgVector<std::unique_ptr<Pipeline>> &out)
{
	if (plan_image_base == nullptr || plan_image_bytes < sizeof(CompiledPlanHeader) || ctl == nullptr)
		return;
	if (reinterpret_cast<uintptr_t>(plan_image_base) % yaap::core::kCompiledPlanAlignment != 0)
		elog(ERROR, "pg_yaap: CompiledPlanImage base is not 64-byte aligned");

	const auto *hdr = static_cast<const CompiledPlanHeader *>(plan_image_base);
	if (hdr->magic != yaap::core::kCompiledPlanMagic ||
	    hdr->binary_abi_tag != kCompiledPlanBinaryAbiTag ||
	    hdr->max_alignment != yaap::core::kCompiledPlanAlignment ||
	    hdr->total_bytes != plan_image_bytes)
		elog(ERROR, "pg_yaap: CompiledPlanImage header validation failed");
	if (hdr->num_pipelines == 0)
		return;

	const PipelineSpec *pipelines = hdr->pipelines.Resolve(plan_image_base, plan_image_bytes);
	const OpDescriptor *stages = hdr->stages.Resolve(plan_image_base, plan_image_bytes);
	if (pipelines == nullptr || stages == nullptr)
		elog(ERROR, "pg_yaap: CompiledPlanImage missing pipelines or stages slice");

	const auto *stage_slots = (exec_ctx.dsa != nullptr && DsaPointerIsValid(ctl->stage_slots_root))
		? static_cast<const StageExecSlot *>(dsa_get_address(exec_ctx.dsa, ctl->stage_slots_root))
		: nullptr;
	const uint32_t num_stages = ctl->num_stages;

	auto *channels = (exec_ctx.dsa != nullptr && DsaPointerIsValid(ctl->shared_channels_root))
		? static_cast<SharedChannelState *>(dsa_get_address(exec_ctx.dsa, ctl->shared_channels_root))
		: nullptr;
	const uint32_t num_channels = ctl->num_shared_channels;

	const auto *runtime_filters = (exec_ctx.dsa != nullptr && DsaPointerIsValid(ctl->runtime_filters_root))
		? static_cast<const dsa_pointer *>(dsa_get_address(exec_ctx.dsa, ctl->runtime_filters_root))
		: nullptr;
	const uint32_t num_runtime_filters = ctl->num_runtime_filters;

	const dsa_pointer aligned_base_dp = ctl->plan_image_aligned_dp;

	auto attach_stage = [&](Pipeline &pipe, const OpDescriptor &desc) -> ExecOperator * {
		auto op = ReconstructOp(desc, plan_image_base, plan_image_bytes, aligned_base_dp,
		                        stage_slots, num_stages, channels, num_channels,
		                        runtime_filters, num_runtime_filters, exec_ctx);
		op->BindStageIdentity(desc.operator_id, desc.stage_id);
		BindChannelsForReconstructedOp(*op, desc, channels, num_channels);
		return pipe.OwnStage(std::move(op));
	};

	for (uint32_t idx = 0; idx < hdr->num_pipelines; ++idx)
	{
		const PipelineSpec &ps = pipelines[idx];
		if (ps.stage_count < 2 || ps.stage_offset + ps.stage_count > hdr->num_stages)
			elog(ERROR, "pg_yaap: invalid PipelineSpec stage bounds");

		auto pipeline = std::make_unique<Pipeline>();
		pipeline->id = static_cast<PipelineId>(ps.pipeline_id);
		pipeline->meta_pipeline_id = ps.meta_pipeline_id;
		pipeline->source = attach_stage(*pipeline, stages[ps.stage_offset]);
		for (uint32_t i = 1; i + 1 < ps.stage_count; ++i)
			pipeline->ops.push_back(attach_stage(*pipeline, stages[ps.stage_offset + i]));
		pipeline->sink = attach_stage(*pipeline, stages[ps.stage_offset + ps.stage_count - 1]);
		out.push_back(std::move(pipeline));
	}
}

void
StoreSharedPayloadOnDescriptor(const ExecOperator *op, dsa_pointer payload_dp)
{
	if (op == nullptr)
		return;

	SharedChannelState *ch = op->payload_channel();
	if (ch != nullptr)
		pg_atomic_write_membarrier_u64(&ch->payload_dp, static_cast<uint64>(payload_dp));
}

void
ClearSharedPayloadOnDescriptor(const ExecOperator *op)
{
	StoreSharedPayloadOnDescriptor(op, InvalidDsaPointer);
}

dsa_pointer
LoadSharedPayloadFromDescriptor(const ExecOperator *op)
{
	if (op == nullptr)
		return InvalidDsaPointer;

	SharedChannelState *ch = op->payload_channel();
	if (ch == nullptr)
		return InvalidDsaPointer;
	return static_cast<dsa_pointer>(pg_atomic_read_membarrier_u64(&ch->payload_dp));
}

const char *
OpKindName(OpKind kind) noexcept
{
	switch (kind)
	{
		case OpKind::SEQ_SCAN: return "SEQ_SCAN";
		case OpKind::BITMAP_HEAP_SCAN: return "BITMAP_HEAP_SCAN";
		case OpKind::INDEX_SCAN: return "INDEX_SCAN";
		case OpKind::INDEX_ONLY_SCAN: return "INDEX_ONLY_SCAN";
		case OpKind::DELIM_SCAN: return "DELIM_SCAN";
		case OpKind::HASH_AGGREGATE: return "HASH_AGGREGATE";
		case OpKind::PERFECT_HASH_AGGREGATE: return "PERFECT_HASH_AGGREGATE";
		case OpKind::HASH_JOIN: return "HASH_JOIN";
		case OpKind::CROSS_PRODUCT: return "CROSS_PRODUCT";
		case OpKind::RANGE_JOIN: return "RANGE_JOIN";
		case OpKind::ORDER: return "ORDER";
		case OpKind::TOP_N: return "TOP_N";
		case OpKind::OUTPUT: return "OUTPUT";
		case OpKind::FILTER: return "FILTER";
		case OpKind::LIMIT: return "LIMIT";
		case OpKind::EXPAND_ROWS: return "EXPAND_ROWS";
		case OpKind::PROJECTION: return "PROJECTION";
		case OpKind::HASH_JOIN_PROBE: return "HASH_JOIN_PROBE";
		case OpKind::HASH_JOIN_SOURCE: return "HASH_JOIN_SOURCE";
		case OpKind::MATERIALIZE: return "MATERIALIZE";
		case OpKind::WINDOW: return "WINDOW";
		case OpKind::STREAMING_WINDOW: return "STREAMING_WINDOW";
		case OpKind::DUMMY_SCAN: return "DUMMY_SCAN";
		case OpKind::VALUES_SCAN: return "VALUES_SCAN";
	}
	return "UNKNOWN";
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
