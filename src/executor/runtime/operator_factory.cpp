/*-------------------------------------------------------------------------
 *
 * operator_factory.cpp
 *	  Single explicit registration & reconstruction boundary connecting
 *	  runtime/ to concrete operators/. No other file in runtime/ is permitted
 *	  to include headers under operators/.
 *
 *-------------------------------------------------------------------------
 */

extern "C" {
#include "postgres.h"
#include "miscadmin.h"
#include "utils/elog.h"
}

#include <memory>
#include <string>

#include "postgres/compat/pg_cpp_guard.hpp"
#include "vector/chunk_pool.hpp"

#include "operators/aggregate/exec_hash_aggregate.hpp"
#include "operators/aggregate/exec_perfect_hash_aggregate.hpp"
#include "operators/filter_proj/exec_expand_rows.hpp"
#include "operators/filter_proj/exec_filter.hpp"
#include "operators/filter_proj/exec_limit.hpp"
#include "operators/filter_proj/exec_projection.hpp"
#include "operators/join/exec_cross_product.hpp"
#include "operators/join/exec_hash_join.hpp"
#include "operators/join/exec_hash_join_probe.hpp"
#include "operators/join/exec_range_join.hpp"
#include "operators/scan/exec_bitmap_heap_scan.hpp"
#include "operators/scan/exec_delim_scan.hpp"
#include "operators/scan/exec_dummy_scan.hpp"
#include "operators/scan/exec_heap_fetch.hpp"
#include "operators/scan/exec_index_scan.hpp"
#include "operators/scan/exec_materialize.hpp"
#include "operators/scan/exec_seq_scan.hpp"
#include "operators/sink/output_sink.hpp"
#include "operators/sort_window/exec_order.hpp"
#include "operators/sort_window/exec_streaming_window.hpp"
#include "operators/sort_window/exec_top_n.hpp"
#include "operators/sort_window/exec_window.hpp"
#include "runtime/dsm_control.hpp"
#include "runtime/exec_operator.hpp"
#include "runtime/operator_factory.hpp"
#include "runtime/pipeline.hpp"
#include "runtime/plan/compiled_plan_header.hpp"
#include "runtime/recursive/recursive_iteration.hpp"

namespace pg_yaap::pipeline {

namespace {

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
			return std::make_unique<ExecHeapFetch>(
				hf.relid,
				ResolveArenaSchema(plan_image_base, plan_image_bytes, hf.fetch_schema),
				hf.rowref_chunk_slot,
				hf.is_partitioned != 0,
				hf.partitions.Resolve(plan_image_base, plan_image_bytes),
				hf.n_partitions);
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

			auto agg_op = std::make_unique<ExecHashAggregate>(
				layout,
				layout_dp,
				primary_payload_dp,
				body.max_groups);
			if (body.topn_filter.enabled != 0)
				agg_op->AttachTopNFilter(body.topn_filter);
			return agg_op;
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
				op.body.window.n_partition_keys,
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

	YAAP_ERROR("pg_yaap: unknown OpKind %u during reconstruction", (unsigned) op.kind);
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

}  // namespace

std::unique_ptr<AbstractLeaderOutputSession>
CreateLeaderOutputSession()
{
	return std::make_unique<LeaderOutputSession>();
}

namespace {

class MaterializeSpoolWriter final : public recursive::AbstractSpoolWriter {
public:
	MaterializeSpoolWriter(ExecCtx &ctx,
	                       const TupleDataLayout &layout,
	                       dsa_pointer layout_dp,
	                       dsa_pointer payload_dp)
		: ctx_(ctx), layout_(layout), layout_dp_(layout_dp), payload_dp_(payload_dp) {}

	void WriteChunk(PipelineChunk &chunk) override
	{
		if (chunk.count == 0)
			return;
		EnsureInit();
		OperatorSinkInput in{*gs_, *ls_};
		(void) op_->SinkChunk(ctx_, chunk, in);
	}

	void Finish() override
	{
		if (!initialized_)
			return;
		OperatorSinkCombineInput comb{ls_.get(), *gs_, UINT32_MAX};
		(void) op_->FinishLocalSink(ctx_, comb);
		ls_.reset();
		gs_.reset();
		op_.reset();
		initialized_ = false;
	}

private:
	void EnsureInit()
	{
		if (initialized_)
			return;
		op_ = std::make_unique<ExecMaterialize>(
			&layout_, layout_dp_, payload_dp_, InvalidDsaPointer, /*sink_only=*/true);
		gs_ = op_->GetGlobalSinkState(ctx_);
		ls_ = op_->GetLocalSinkState(ctx_, *gs_);
		initialized_ = true;
	}

	ExecCtx &ctx_;
	const TupleDataLayout &layout_;
	dsa_pointer layout_dp_;
	dsa_pointer payload_dp_;
	std::unique_ptr<ExecMaterialize> op_;
	std::unique_ptr<GlobalSinkState> gs_;
	std::unique_ptr<LocalSinkState> ls_;
	bool initialized_ = false;
};

}  // namespace

recursive::RecursiveSpoolOps
CreateRecursiveMaterializeSpoolOps()
{
	recursive::RecursiveSpoolOps ops;
	ops.create_retained_spool = [](dsa_area *dsa) -> dsa_pointer {
		const dsa_pointer dp = yaap::postgres::InvokePgKernelCall([&]() {
			return CreateMaterializeShared(dsa);
		});
		if (!DsaPointerIsValid(dp))
			return InvalidDsaPointer;
		auto *shared = static_cast<MaterializeShared *>(dsa_get_address(dsa, dp));
		shared->retain_until_query_end = 1;
		return dp;
	};
	ops.get_total_rows = [](dsa_area *dsa, dsa_pointer spool_dp) -> uint64_t {
		const auto *ms = static_cast<const MaterializeShared *>(
			dsa_get_address(dsa, spool_dp));
		return ms != nullptr
			? pg_atomic_read_u64(const_cast<pg_atomic_uint64 *>(&ms->total_rows))
			: 0;
	};
	ops.append_chains_copy = [](dsa_area *dsa, dsa_pointer dst_dp, dsa_pointer src_dp) {
		yaap::postgres::InvokePgKernelCall([&]() {
			AppendMaterializeChainsCopy(dsa, dst_dp, src_dp);
		});
	};
	ops.retire_spool_segments = [](ExecCtx &ctx, dsa_pointer spool_dp) {
		RetireMaterializeShared(ctx, spool_dp);
	};
	ops.free_chain_nodes_only = [](dsa_area *dsa, dsa_pointer spool_dp) {
		yaap::postgres::InvokePgKernelCall([&]() {
			FreeMaterializeChainNodesOnly(dsa, spool_dp);
		});
	};
	ops.create_lazy_writer = [](ExecCtx &ctx,
	                            const TupleDataLayout &layout,
	                            dsa_pointer layout_dp,
	                            dsa_pointer spool_dp)
		-> std::unique_ptr<recursive::AbstractSpoolWriter> {
		return std::make_unique<MaterializeSpoolWriter>(ctx, layout, layout_dp, spool_dp);
	};
	ops.stream_spool_chunks = [](ExecCtx &ctx,
	                             dsa_area *dsa,
	                             const TupleDataLayout *layout,
	                             dsa_pointer layout_dp,
	                             dsa_pointer spool_dp,
	                             const std::function<void(PipelineChunk &)> &on_chunk) {
		LocalChunkPool chunk_pool;
		const dsa_pointer src_scan_dp = yaap::postgres::InvokePgKernelCall([&]() {
			return CreateMaterializeScan(dsa);
		});
		struct ScanDsaGuard {
			dsa_area *dsa = nullptr;
			dsa_pointer dp = InvalidDsaPointer;
			~ScanDsaGuard() noexcept
			{
				if (dsa != nullptr && DsaPointerIsValid(dp))
					dsa_free(dsa, dp);
			}
		} scan_guard{dsa, src_scan_dp};
		ExecMaterialize src_op(layout, layout_dp, spool_dp, src_scan_dp);
		auto gs = src_op.GetGlobalSourceState(ctx);
		auto ls = src_op.GetLocalSourceState(ctx, *gs);
		OperatorSourceInput src_in{*gs, *ls};
		ChunkLease lease = chunk_pool.Acquire();
		for (;;)
		{
			yaap::postgres::InvokePgKernelCall([]() { CHECK_FOR_INTERRUPTS(); });
			lease.chunk->reset();
			if (src_op.GetData(ctx, *lease.chunk, src_in) == SourceResultType::FINISHED)
				break;
			if (lease.chunk->count > 0)
				on_chunk(*lease.chunk);
		}
		chunk_pool.Release(&lease);
	};
	return ops;
}

dsa_pointer
AllocateStageAuxState(OpKind kind, bool is_source_stage, dsa_area *dsa)
{
	if (is_source_stage && kind == OpKind::MATERIALIZE)
	{
		return yaap::postgres::InvokePgKernelCall([&]() {
			return CreateMaterializeScan(dsa);
		});
	}
	return InvalidDsaPointer;
}

dsa_pointer
AllocateChannelSharedPayload(
	const SharedChannelSpec &spec,
	dsa_area *dsa,
	const ExternalSpoolMap *external_spools,
	uint32_t &out_borrowed)
{
	out_borrowed = 0;
	switch (spec.payload_kind)
	{
		case SharedPayloadKind::NONE:
			return InvalidDsaPointer;

		case SharedPayloadKind::MATERIALIZE:
		{
			const dsa_pointer payload_dp = yaap::postgres::InvokePgKernelCall([&]() {
				return CreateMaterializeShared(dsa);
			});
			auto *sh = static_cast<MaterializeShared *>(dsa_get_address(dsa, payload_dp));
			pg_atomic_write_u32(&sh->remaining_consumers, spec.consumer_count);
			return payload_dp;
		}

		case SharedPayloadKind::EXTERNAL_MATERIALIZE:
		{
			if (external_spools == nullptr)
				YAAP_ERROR("pg_yaap: external_spools map missing for EXTERNAL_MATERIALIZE channel");
			const auto it = external_spools->find(spec.external_key);
			if (it == external_spools->end() || !DsaPointerIsValid(it->second))
				YAAP_ERROR("pg_yaap: missing external materialize spool for key %llu",
				           (unsigned long long) spec.external_key);
			const dsa_pointer payload_dp = it->second;
			out_borrowed = 1;
			if (spec.consumer_count > 0)
			{
				auto *sh = static_cast<MaterializeShared *>(dsa_get_address(dsa, payload_dp));
				pg_atomic_fetch_add_u32(&sh->remaining_consumers, spec.consumer_count);
			}
			return payload_dp;
		}

		case SharedPayloadKind::OUTPUT:
		{
			const dsa_pointer payload_dp = yaap::postgres::InvokePgKernelCall([&]() {
				return dsa_allocate0(dsa, sizeof(OutputSharedPayload));
			});
			auto *op = static_cast<OutputSharedPayload *>(dsa_get_address(dsa, payload_dp));
			LWLockInitialize(&op->mutex, LWTRANCHE_PARALLEL_QUERY_DSA);
			pg_atomic_init_u32(&op->ready_slots_approx, 0);
			pg_atomic_init_u32(&op->receiver_done, 0);
			return payload_dp;
		}
	}
	return InvalidDsaPointer;
}

void
AppendOperatorCustomStats(OpKind kind,
                          dsa_area *dsa,
                          dsa_pointer payload_dp,
                          PgString &out)
{
	if (dsa == nullptr || !DsaPointerIsValid(payload_dp))
		return;
	char buf[96];
	if (kind == OpKind::BITMAP_HEAP_SCAN)
	{
		auto *bp = static_cast<BitmapScanSharedPayload *>(dsa_get_address(dsa, payload_dp));
		if (bp != nullptr)
		{
			std::snprintf(buf, sizeof(buf), ", exact_pages=%llu, lossy_pages=%llu",
			              static_cast<unsigned long long>(pg_atomic_read_u64(&bp->exact_pages)),
			              static_cast<unsigned long long>(pg_atomic_read_u64(&bp->lossy_pages)));
			out += buf;
		}
	}
	else if (kind == OpKind::INDEX_ONLY_SCAN)
	{
		auto *ip = static_cast<IndexScanSharedPayload *>(dsa_get_address(dsa, payload_dp));
		if (ip != nullptr)
		{
			std::snprintf(buf, sizeof(buf), ", heap_fetches=%llu",
			              static_cast<unsigned long long>(pg_atomic_read_u64(&ip->heap_fetches)));
			out += buf;
		}
	}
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
		YAAP_ERROR("pg_yaap: CompiledPlanImage base is not 64-byte aligned");

	const auto *hdr = static_cast<const CompiledPlanHeader *>(plan_image_base);
	if (hdr->magic != yaap::core::kCompiledPlanMagic ||
	    hdr->binary_abi_tag != kCompiledPlanBinaryAbiTag ||
	    hdr->max_alignment != yaap::core::kCompiledPlanAlignment ||
	    hdr->total_bytes != plan_image_bytes)
		YAAP_ERROR("pg_yaap: CompiledPlanImage header validation failed");
	if (hdr->num_pipelines == 0)
		return;

	const PipelineSpec *pipelines = hdr->pipelines.Resolve(plan_image_base, plan_image_bytes);
	const OpDescriptor *stages = hdr->stages.Resolve(plan_image_base, plan_image_bytes);
	if (pipelines == nullptr || stages == nullptr)
		YAAP_ERROR("pg_yaap: CompiledPlanImage missing pipelines or stages slice");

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
			YAAP_ERROR("pg_yaap: invalid PipelineSpec stage bounds");

		auto pipeline = std::make_unique<Pipeline>();
		pipeline->id = static_cast<PipelineId>(ps.pipeline_id);
		pipeline->meta_pipeline_id = ps.meta_pipeline_id;
		pipeline->max_workers = ps.max_workers;
		pipeline->exclusive_run = (ps.flags & kPipelineFlagExclusiveRun) != 0;
		if (!ps.gate_channels.empty() && channels != nullptr)
		{
			const uint32_t *gids = ps.gate_channels.Resolve(plan_image_base, plan_image_bytes);
			if (gids != nullptr)
			{
				pipeline->gate_channels.reserve(ps.gate_channels.count);
				for (uint32_t g = 0; g < ps.gate_channels.count; ++g)
				{
					if (gids[g] < num_channels)
						pipeline->gate_channels.push_back(&channels[gids[g]]);
				}
			}
		}
		pipeline->source = attach_stage(*pipeline, stages[ps.stage_offset]);
		for (uint32_t i = 1; i + 1 < ps.stage_count; ++i)
			pipeline->ops.push_back(attach_stage(*pipeline, stages[ps.stage_offset + i]));
		pipeline->sink = attach_stage(*pipeline, stages[ps.stage_offset + ps.stage_count - 1]);
		out.push_back(std::move(pipeline));
	}
}

}  // namespace pg_yaap::pipeline
