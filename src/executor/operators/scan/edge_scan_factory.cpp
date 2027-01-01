#include "operators/scan/edge_scan_factory.hpp"

#include <cstdio>

#include "operators/scan/exec_bitmap_heap_scan.hpp"
#include "operators/scan/exec_heap_fetch.hpp"
#include "operators/scan/exec_index_scan.hpp"
#include "operators/scan/exec_seq_scan.hpp"
#include "runtime/dsm_control.hpp"
#include "runtime/plan/compiled_plan_header.hpp"

namespace pg_yaap::pipeline {

namespace {

std::unique_ptr<ExecOperator>
ReconstructPgScanOperator(const OpDescriptor &op,
                          const EdgeOperatorReconstructContext &rctx,
                          ExecCtx &ctx)
{
	const void *plan_image_base = rctx.plan_image_base;
	const uint32_t plan_image_bytes = rctx.plan_image_bytes;
	const dsa_pointer primary_payload_dp = static_cast<dsa_pointer>(rctx.primary_payload_dp);
	const SharedChannelState *channels = rctx.channels;
	const uint32_t num_channels = rctx.num_channels;
	const YaapShmemPtr *runtime_filters = rctx.runtime_filters;
	const uint32_t num_runtime_filters = rctx.num_runtime_filters;

	switch (op.kind)
	{
		case OpKind::SEQ_SCAN:
		{
			auto scan = MakePgUnique<ExecSeqScan>(
				ctx.mcxt,
				static_cast<Oid>(op.body.seq_scan.relid),
				ResolveArenaSchema(plan_image_base, plan_image_bytes, op.body.seq_scan.output_schema),
				op.body.seq_scan.filter_inputs.ResolveSpan(plan_image_base, plan_image_bytes),
				yaap::core::CompiledPlanArenaBuilder::BindExprProgramView(
					plan_image_base, plan_image_bytes, op.body.seq_scan.filter_program),
				primary_payload_dp,
				op.body.seq_scan.is_partitioned != 0,
				op.body.seq_scan.partitions.ResolveSpan(plan_image_base, plan_image_bytes));
			for (uint8_t i = 0; i < op.body.seq_scan.n_runtime_filters && i < MAX_SEQ_SCAN_RUNTIME_FILTERS; ++i)
			{
				const SeqScanRuntimeFilterSpec &rf_spec = op.body.seq_scan.runtime_filters[i];
				SeqScanRuntimeFilterDesc rf_desc{};
				rf_desc.filter_dp = (runtime_filters != nullptr && rf_spec.filter_id < num_runtime_filters)
					? runtime_filters[rf_spec.filter_id]
					: kInvalidShmemPtr;
				rf_desc.attno = rf_spec.attno;
				rf_desc.storage_phys = rf_spec.storage_phys;
				if (ShmemPtrIsValid(rf_desc.filter_dp))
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
				tf_bind.is_hash_agg_channel = (tf_spec.is_hash_agg_channel != 0);
				scan->AttachTopNFilter(tf_bind);
			}
			if (op.body.seq_scan.emit_rowref != 0)
				scan->SetRowRefOutput(true, op.body.seq_scan.rowref_chunk_slot);
			scan->SetTableSample(
				static_cast<TableSampleModeDesc>(op.body.seq_scan.sample_mode),
				op.body.seq_scan.sample_cutoff,
				op.body.seq_scan.sample_has_seed != 0,
				op.body.seq_scan.sample_seed);
			return scan;
		}

		case OpKind::HEAP_FETCH:
		{
			const HeapFetchOpBody &hf = op.body.heap_fetch;
			return MakePgUnique<ExecHeapFetch>(
				ctx.mcxt,
				static_cast<Oid>(hf.relid),
				ResolveArenaSchema(plan_image_base, plan_image_bytes, hf.fetch_schema),
				hf.rowref_chunk_slot,
				hf.is_partitioned != 0,
				hf.partitions.ResolveSpan(plan_image_base, plan_image_bytes));
		}

		case OpKind::BITMAP_HEAP_SCAN:
		{
			const BitmapScanOpBody &b = op.body.bitmap_scan;
			auto scan = MakePgUnique<ExecBitmapHeapScan>(
				ctx.mcxt,
				static_cast<Oid>(b.relid),
				plan_image_base,
				plan_image_bytes,
				ResolveArenaSchema(plan_image_base, plan_image_bytes, b.output_schema),
				b.residual_filter_inputs.ResolveSpan(plan_image_base, plan_image_bytes),
				yaap::core::CompiledPlanArenaBuilder::BindExprProgramView(
					plan_image_base, plan_image_bytes, b.residual_filter_program),
				b.recheck_filter_inputs.ResolveSpan(plan_image_base, plan_image_bytes),
				yaap::core::CompiledPlanArenaBuilder::BindExprProgramView(
					plan_image_base, plan_image_bytes, b.recheck_filter_program),
				b.bitmap_nodes.ResolveSpan(plan_image_base, plan_image_bytes),
				b.bitmap_root,
				b.estimated_heap_pages,
				primary_payload_dp,
				b.is_partitioned != 0,
				b.partitions.ResolveSpan(plan_image_base, plan_image_bytes));
			for (uint8_t i = 0; i < b.n_runtime_filters && i < MAX_SEQ_SCAN_RUNTIME_FILTERS; ++i)
			{
				const SeqScanRuntimeFilterSpec &rf_spec = b.runtime_filters[i];
				SeqScanRuntimeFilterDesc rf_desc{};
				rf_desc.filter_dp = (runtime_filters != nullptr && rf_spec.filter_id < num_runtime_filters)
					? runtime_filters[rf_spec.filter_id]
					: kInvalidShmemPtr;
				rf_desc.attno = rf_spec.attno;
				rf_desc.storage_phys = rf_spec.storage_phys;
				if (ShmemPtrIsValid(rf_desc.filter_dp))
					scan->AttachRuntimeFilter(rf_desc);
			}
			return scan;
		}

		case OpKind::INDEX_SCAN:
		case OpKind::INDEX_ONLY_SCAN:
		{
			const IndexScanOpBody &b = op.body.index_scan;
			auto scan = MakePgUnique<ExecIndexScan>(
				ctx.mcxt,
				static_cast<Oid>(b.relid),
				static_cast<Oid>(b.index_oid),
				plan_image_base,
				plan_image_bytes,
				ResolveArenaSchema(plan_image_base, plan_image_bytes, b.output_schema),
				b.residual_filter_inputs.ResolveSpan(plan_image_base, plan_image_bytes),
				yaap::core::CompiledPlanArenaBuilder::BindExprProgramView(
					plan_image_base, plan_image_bytes, b.residual_filter_program),
				b.recheck_filter_inputs.ResolveSpan(plan_image_base, plan_image_bytes),
				yaap::core::CompiledPlanArenaBuilder::BindExprProgramView(
					plan_image_base, plan_image_bytes, b.recheck_filter_program),
				b.index_keys.ResolveSpan(plan_image_base, plan_image_bytes),
				b.index_only_cols.ResolveSpan(plan_image_base, plan_image_bytes),
				b.estimated_heap_pages,
				b.estimated_index_rows,
				b.is_index_only != 0,
				b.is_backward != 0,
				b.preserves_order != 0,
				primary_payload_dp,
				b.is_partitioned != 0,
				b.partitions.ResolveSpan(plan_image_base, plan_image_bytes));
			for (uint8_t i = 0; i < b.n_runtime_filters && i < MAX_SEQ_SCAN_RUNTIME_FILTERS; ++i)
			{
				const SeqScanRuntimeFilterSpec &rf_spec = b.runtime_filters[i];
				SeqScanRuntimeFilterDesc rf_desc{};
				rf_desc.filter_dp = (runtime_filters != nullptr && rf_spec.filter_id < num_runtime_filters)
					? runtime_filters[rf_spec.filter_id]
					: kInvalidShmemPtr;
				rf_desc.attno = rf_spec.attno;
				rf_desc.storage_phys = rf_spec.storage_phys;
				if (ShmemPtrIsValid(rf_desc.filter_dp))
					scan->AttachRuntimeFilter(rf_desc);
			}
			return scan;
		}

		default:
			return nullptr;
	}
}

void
AppendPgScanCustomStats(OpKind kind,
                        YaapShmemArea *dsa,
                        YaapShmemPtr payload_dp,
                        PgString &out)
{
	if (dsa == nullptr || !ShmemPtrIsValid(payload_dp))
		return;
	char buf[96];
	if (kind == OpKind::BITMAP_HEAP_SCAN)
	{
		auto *bp = static_cast<BitmapScanSharedPayload *>(YaapShmemGetAddress(dsa, payload_dp));
		if (bp != nullptr)
		{
			std::snprintf(buf, sizeof(buf), ", exact_pages=%llu, lossy_pages=%llu",
			              static_cast<unsigned long long>(YaapAtomicRead(&bp->exact_pages)),
			              static_cast<unsigned long long>(YaapAtomicRead(&bp->lossy_pages)));
			out += buf;
		}
	}
	else if (kind == OpKind::INDEX_ONLY_SCAN)
	{
		auto *ip = static_cast<IndexScanSharedPayload *>(YaapShmemGetAddress(dsa, payload_dp));
		if (ip != nullptr)
		{
			std::snprintf(buf, sizeof(buf), ", heap_fetches=%llu",
			              static_cast<unsigned long long>(YaapAtomicRead(&ip->heap_fetches)));
			out += buf;
		}
	}
}

}  // namespace

void
PopulatePgEdgeScanFactoryOps(EdgeOperatorFactoryOps &ops) noexcept
{
	ops.reconstruct_scan_op = ReconstructPgScanOperator;
	ops.append_scan_custom_stats = AppendPgScanCustomStats;
}

}  // namespace pg_yaap::pipeline
