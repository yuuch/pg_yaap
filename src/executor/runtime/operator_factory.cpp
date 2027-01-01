/*-------------------------------------------------------------------------
 *
 * operator_factory.cpp
 *	  Single explicit registration & reconstruction boundary connecting
 *	  runtime/ to concrete non-leaf operators/, with leaf host scan/sink
 *	  operators dispatched via EdgeOperatorFactoryOps.
 *
 *-------------------------------------------------------------------------
 */

#include "runtime/operator_factory.hpp"

#include <memory>
#include <span>

#include "common/dsa_allocation.hpp"
#include "common/exec_error.hpp"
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
#include "operators/sort_window/exec_order.hpp"
#include "operators/sort_window/exec_streaming_window.hpp"
#include "operators/sort_window/exec_top_n.hpp"
#include "operators/sort_window/exec_window.hpp"
#include "operators/source/exec_delim_scan.hpp"
#include "operators/source/exec_dummy_scan.hpp"
#include "operators/source/exec_materialize.hpp"
#include "runtime/dsm_control.hpp"
#include "runtime/exec_operator.hpp"
#include "runtime/pipeline.hpp"
#include "runtime/plan/compiled_plan_header.hpp"
#include "runtime/recursive/recursive_iteration.hpp"
#include "vector/chunk_pool.hpp"

namespace pg_yaap::pipeline {

namespace {

EdgeOperatorFactoryOps &
MutableEdgeFactoryStorage() noexcept
{
	static EdgeOperatorFactoryOps s_ops{};
	return s_ops;
}

static std::unique_ptr<ExecOperator>
ReconstructOp(const OpDescriptor &op,
              const void *plan_image_base,
              uint32_t plan_image_bytes,
              YaapShmemPtr aligned_base_dp,
              const StageExecSlot *stage_slots,
              uint32_t num_stages,
              const SharedChannelState *channels,
              uint32_t num_channels,
              const YaapShmemPtr *runtime_filters,
              uint32_t num_runtime_filters,
              ExecCtx &ctx)
{
	const YaapShmemPtr primary_payload_dp =
		LookupChannelPayload(channels, num_channels, op.shared_channel_id);

	switch (op.kind)
	{
		case OpKind::SEQ_SCAN:
		case OpKind::HEAP_FETCH:
		case OpKind::BITMAP_HEAP_SCAN:
		case OpKind::INDEX_SCAN:
		case OpKind::INDEX_ONLY_SCAN:
		{
			const auto fn = GetEdgeOperatorFactoryOps().reconstruct_scan_op;
			if (fn == nullptr)
				YaapThrowInternalError(
					"pg_yaap: edge scan operator factory not registered for OpKind %u",
					static_cast<unsigned>(op.kind));
			EdgeOperatorReconstructContext rctx{};
			rctx.plan_image_base = static_cast<const uint8_t *>(plan_image_base);
			rctx.plan_image_bytes = plan_image_bytes;
			rctx.aligned_base_dp = aligned_base_dp;
			rctx.primary_payload_dp = primary_payload_dp;
			rctx.channels = channels;
			rctx.num_channels = num_channels;
			rctx.runtime_filters = runtime_filters;
			rctx.num_runtime_filters = num_runtime_filters;
			auto built = fn(op, rctx, ctx);
			if (!built)
				YaapThrowInternalError(
					"pg_yaap: edge scan factory returned null for OpKind %u",
					static_cast<unsigned>(op.kind));
			return built;
		}

		case OpKind::OUTPUT:
		{
			const auto fn = GetEdgeOperatorFactoryOps().reconstruct_sink_op;
			if (fn == nullptr)
				YaapThrowInternalError("pg_yaap: edge sink operator factory not registered for OUTPUT");
			EdgeOperatorReconstructContext rctx{};
			rctx.plan_image_base = static_cast<const uint8_t *>(plan_image_base);
			rctx.plan_image_bytes = plan_image_bytes;
			rctx.aligned_base_dp = aligned_base_dp;
			rctx.primary_payload_dp = primary_payload_dp;
			rctx.channels = channels;
			rctx.num_channels = num_channels;
			rctx.runtime_filters = runtime_filters;
			rctx.num_runtime_filters = num_runtime_filters;
			auto built = fn(op, rctx, ctx);
			if (!built)
				YaapThrowInternalError("pg_yaap: edge sink factory returned null for OUTPUT");
			return built;
		}

		case OpKind::MATERIALIZE:
		{
			const YaapShmemPtr scan_dp = (stage_slots != nullptr && op.stage_id < num_stages)
				? stage_slots[op.stage_id].aux_dp
				: kInvalidShmemPtr;
			return MakePgUnique<ExecMaterialize>(
				ctx.mcxt,
				ResolveArenaLayout(plan_image_base, plan_image_bytes, op.body.materialize.layout),
				ResolveArenaDsaPointer(aligned_base_dp, op.body.materialize.layout),
				primary_payload_dp,
				scan_dp);
		}

		case OpKind::DELIM_SCAN:
			return MakePgUnique<ExecDelimScan>(ctx.mcxt, primary_payload_dp);

		case OpKind::DUMMY_SCAN:
			return MakePgUnique<ExecDummyScan>(ctx.mcxt, primary_payload_dp);

		case OpKind::VALUES_SCAN:
		{
			PgVector<yaap::core::ExprProgram> rows{
				PgMemoryContextAllocator<yaap::core::ExprProgram>(ctx.mcxt)};
			const auto descs = op.body.values_scan.row_programs.ResolveSpan(
				plan_image_base, plan_image_bytes);
			rows.reserve(descs.size());
			for (const auto &desc : descs)
			{
				rows.push_back(yaap::core::CompiledPlanArenaBuilder::BindExprProgramView(
					plan_image_base, plan_image_bytes, desc));
			}
			return MakePgUnique<ExecValuesScan>(
				ctx.mcxt,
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
			const YaapShmemPtr layout_dp = ResolveArenaDsaPointer(aligned_base_dp, body.layout);
			if (op.kind == OpKind::PERFECT_HASH_AGGREGATE)
				return MakePgUnique<ExecPerfectHashAggregate>(
					ctx.mcxt,
					layout,
					layout_dp,
					primary_payload_dp,
					body.max_groups,
					body.perfect_hash_capacity);

			auto agg_op = MakePgUnique<ExecHashAggregate>(
				ctx.mcxt,
				layout,
				layout_dp,
				primary_payload_dp,
				body.max_groups);
			if (body.topn_filter.enabled != 0)
				agg_op->AttachTopNFilter(body.topn_filter);
			return agg_op;
		}

		case OpKind::ORDER:
			return MakePgUnique<ExecOrder>(
				ctx.mcxt,
				op.body.order.sort_keys.ResolveSpan(plan_image_base, plan_image_bytes),
				ResolveArenaLayout(plan_image_base, plan_image_bytes, op.body.order.key_layout),
				ResolveArenaLayout(plan_image_base, plan_image_bytes, op.body.order.payload_layout),
				ResolveArenaDsaPointer(aligned_base_dp, op.body.order.payload_layout),
				primary_payload_dp,
				op.body.order.max_rows,
				op.body.order.limit_count,
				op.body.order.limit_offset,
				op.body.order.limit_mode,
				op.body.order.limit_param_slot,
				op.body.order.offset_param_slot);

		case OpKind::TOP_N:
			return MakePgUnique<ExecTopN>(
				ctx.mcxt,
				ResolveArenaSchema(plan_image_base, plan_image_bytes, op.body.top_n.input_schema),
				ResolveArenaLayout(plan_image_base, plan_image_bytes, op.body.top_n.layout),
				ResolveArenaDsaPointer(aligned_base_dp, op.body.top_n.layout),
				op.body.top_n.sort_keys.ResolveSpan(plan_image_base, plan_image_bytes),
				primary_payload_dp,
				op.body.top_n.max_rows,
				op.body.top_n.offset_rows,
				op.body.top_n.with_ties != 0);

		case OpKind::WINDOW:
			return MakePgUnique<ExecWindow>(
				ctx.mcxt,
				ResolveArenaLayout(plan_image_base, plan_image_bytes, op.body.window.layout),
				ResolveArenaDsaPointer(aligned_base_dp, op.body.window.layout),
				op.body.window.partition_keys.ResolveSpan(plan_image_base, plan_image_bytes),
				op.body.window.order_keys.ResolveSpan(plan_image_base, plan_image_bytes),
				op.body.window.window_funcs.ResolveSpan(plan_image_base, plan_image_bytes),
				primary_payload_dp,
				op.body.window.rank_limit);

		case OpKind::STREAMING_WINDOW:
			return MakePgUnique<ExecStreamingWindow>(
				ctx.mcxt,
				ResolveArenaLayout(plan_image_base, plan_image_bytes, op.body.window.layout),
				op.body.window.n_partition_keys,
				op.body.window.order_keys.ResolveSpan(plan_image_base, plan_image_bytes),
				op.body.window.window_funcs.ResolveSpan(plan_image_base, plan_image_bytes));

		case OpKind::FILTER:
			return MakePgUnique<ExecFilter>(
				ctx.mcxt,
				yaap::core::CompiledPlanArenaBuilder::BindExprProgramView(
					plan_image_base, plan_image_bytes, op.body.filter.program));

		case OpKind::LIMIT:
			return MakePgUnique<ExecLimit>(
				ctx.mcxt,
				op.body.limit.limit_count,
				op.body.limit.limit_offset,
				primary_payload_dp,
				op.body.limit.limit_mode,
				op.body.limit.limit_param_slot,
				op.body.limit.offset_param_slot);

		case OpKind::EXPAND_ROWS:
			return MakePgUnique<ExecExpandRows>(
				ctx.mcxt,
				ResolveArenaSchema(plan_image_base, plan_image_bytes, op.body.expand_rows.schema),
				op.body.expand_rows.count_slot);

		case OpKind::PROJECTION:
			return MakePgUnique<ExecProjection>(
				ctx.mcxt,
				yaap::core::CompiledPlanArenaBuilder::BindExprProgramView(
					plan_image_base, plan_image_bytes, op.body.project.program));

		case OpKind::HASH_JOIN:
		case OpKind::HASH_JOIN_PROBE:
		case OpKind::HASH_JOIN_SOURCE:
		{
			auto join = MakePgUnique<ExecHashJoin>(
				ctx.mcxt,
				ResolveArenaLayout(plan_image_base, plan_image_bytes, op.body.hash_join.left_key_layout),
				ResolveArenaDsaPointer(aligned_base_dp, op.body.hash_join.left_key_layout),
				ResolveArenaLayout(plan_image_base, plan_image_bytes, op.body.hash_join.right_key_layout),
				ResolveArenaDsaPointer(aligned_base_dp, op.body.hash_join.right_key_layout),
				ResolveArenaLayout(plan_image_base, plan_image_bytes, op.body.hash_join.left_payload_layout),
				ResolveArenaLayout(plan_image_base, plan_image_bytes, op.body.hash_join.right_payload_layout),
				ResolveArenaDsaPointer(aligned_base_dp, op.body.hash_join.right_payload_layout),
				op.body.hash_join.output_columns.ResolveSpan(plan_image_base, plan_image_bytes),
				op.body.hash_join.filter_inputs.ResolveSpan(plan_image_base, plan_image_bytes),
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
				const YaapShmemPtr rf_dp = (runtime_filters != nullptr && fid < num_runtime_filters)
					? runtime_filters[fid]
					: kInvalidShmemPtr;
				if (ShmemPtrIsValid(rf_dp))
					join->AddRuntimeFilter(rf_dp, op.body.hash_join.runtime_filter_key_idx[i]);
			}
			join->set_null_keys_match(op.body.hash_join.null_keys_match != 0);
			join->set_null_aware_mark(op.body.hash_join.null_aware_mark != 0);
			join->set_has_partition_probe(op.body.hash_join.has_partition_probe != 0);
			if (op.kind == OpKind::HASH_JOIN_PROBE)
				return MakePgUnique<ExecHashJoinProbe>(ctx.mcxt, std::move(join));
			if (op.kind == OpKind::HASH_JOIN_SOURCE)
				return MakePgUnique<ExecHashJoinSource>(ctx.mcxt, std::move(join));
			return join;
		}

		case OpKind::CROSS_PRODUCT:
			return MakePgUnique<ExecCrossProduct>(
				ctx.mcxt,
				ResolveArenaLayout(plan_image_base, plan_image_bytes, op.body.cross_product.right_payload_layout),
				ResolveArenaDsaPointer(aligned_base_dp, op.body.cross_product.right_payload_layout),
				op.body.cross_product.output_columns.ResolveSpan(plan_image_base, plan_image_bytes),
				primary_payload_dp,
				op.body.cross_product.max_rows);

		case OpKind::RANGE_JOIN:
			return MakePgUnique<ExecRangeJoin>(
				ctx.mcxt,
				ResolveArenaLayout(plan_image_base, plan_image_bytes, op.body.range_join.right_payload_layout),
				ResolveArenaDsaPointer(aligned_base_dp, op.body.range_join.right_payload_layout),
				op.body.range_join.output_columns.ResolveSpan(plan_image_base, plan_image_bytes),
				op.body.range_join.filter_inputs.ResolveSpan(plan_image_base, plan_image_bytes),
				yaap::core::CompiledPlanArenaBuilder::BindExprProgramView(
					plan_image_base, plan_image_bytes, op.body.range_join.filter_program),
				std::span<const RangeJoinPredDesc>{op.body.range_join.preds, op.body.range_join.n_preds},
				primary_payload_dp,
				op.body.range_join.max_rows);
	}

	YaapThrowInternalError("pg_yaap: unknown OpKind %u during reconstruction",
	                       static_cast<unsigned>(op.kind));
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

class MaterializeSpoolWriter final : public recursive::AbstractSpoolWriter {
public:
	MaterializeSpoolWriter(ExecCtx &ctx,
	                       const TupleDataLayout &layout,
	                       YaapShmemPtr layout_dp,
	                       YaapShmemPtr payload_dp)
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
		op_ = MakePgUnique<ExecMaterialize>(
			ctx_.mcxt,
			&layout_, layout_dp_, payload_dp_, kInvalidShmemPtr, /*sink_only=*/true);
		gs_ = op_->GetGlobalSinkState(ctx_);
		ls_ = op_->GetLocalSinkState(ctx_, *gs_);
		initialized_ = true;
	}

	ExecCtx &ctx_;
	const TupleDataLayout &layout_;
	YaapShmemPtr layout_dp_;
	YaapShmemPtr payload_dp_;
	std::unique_ptr<ExecMaterialize> op_;
	std::unique_ptr<GlobalSinkState> gs_;
	std::unique_ptr<LocalSinkState> ls_;
	bool initialized_ = false;
};

}  // namespace

void
RegisterEdgeOperatorFactoryOps(const EdgeOperatorFactoryOps &ops) noexcept
{
	EdgeOperatorFactoryOps &dst = MutableEdgeFactoryStorage();
	if (ops.reconstruct_scan_op != nullptr)
		dst.reconstruct_scan_op = ops.reconstruct_scan_op;
	if (ops.reconstruct_sink_op != nullptr)
		dst.reconstruct_sink_op = ops.reconstruct_sink_op;
	if (ops.create_leader_output_session != nullptr)
		dst.create_leader_output_session = ops.create_leader_output_session;
	if (ops.allocate_output_channel_payload != nullptr)
		dst.allocate_output_channel_payload = ops.allocate_output_channel_payload;
	if (ops.append_scan_custom_stats != nullptr)
		dst.append_scan_custom_stats = ops.append_scan_custom_stats;
}

const EdgeOperatorFactoryOps &
GetEdgeOperatorFactoryOps() noexcept
{
	return MutableEdgeFactoryStorage();
}

std::unique_ptr<AbstractLeaderOutputSession>
CreateLeaderOutputSession(YaapMemoryContext mcxt)
{
	const auto fn = GetEdgeOperatorFactoryOps().create_leader_output_session;
	if (fn == nullptr)
		YaapThrowInternalError("pg_yaap: leader output session factory not registered");
	return fn(mcxt);
}

recursive::RecursiveSpoolOps
CreateRecursiveMaterializeSpoolOps()
{
	recursive::RecursiveSpoolOps ops;
	ops.create_retained_spool = [](YaapShmemArea *dsa) -> YaapShmemPtr {
		const YaapShmemPtr dp = CreateMaterializeShared(dsa);
		if (!ShmemPtrIsValid(dp))
			return kInvalidShmemPtr;
		auto *shared = static_cast<MaterializeShared *>(YaapShmemGetAddress(dsa, dp));
		shared->retain_until_query_end = 1;
		return dp;
	};
	ops.get_total_rows = [](YaapShmemArea *dsa, YaapShmemPtr spool_dp) -> uint64_t {
		const auto *ms = static_cast<const MaterializeShared *>(
			YaapShmemGetAddress(dsa, spool_dp));
		return ms != nullptr
			? YaapAtomicRead(&ms->total_rows)
			: 0;
	};
	ops.append_chains_copy = [](YaapShmemArea *dsa, YaapShmemPtr dst_dp, YaapShmemPtr src_dp) {
		AppendMaterializeChainsCopy(dsa, dst_dp, src_dp);
	};
	ops.retire_spool_segments = [](ExecCtx &ctx, YaapShmemPtr spool_dp) {
		RetireMaterializeShared(ctx, spool_dp);
	};
	ops.free_chain_nodes_only = [](YaapShmemArea *dsa, YaapShmemPtr spool_dp) {
		FreeMaterializeChainNodesOnly(dsa, spool_dp);
	};
	ops.create_lazy_writer = [](ExecCtx &ctx,
	                            const TupleDataLayout &layout,
	                            YaapShmemPtr layout_dp,
	                            YaapShmemPtr spool_dp)
		-> std::unique_ptr<recursive::AbstractSpoolWriter> {
		return MakePgUnique<MaterializeSpoolWriter>(ctx.mcxt, ctx, layout, layout_dp, spool_dp);
	};
	ops.stream_spool_chunks = +[](ExecCtx &ctx,
	                              YaapShmemArea *dsa,
	                              const TupleDataLayout *layout,
	                              YaapShmemPtr layout_dp,
	                              YaapShmemPtr spool_dp,
	                              CallableRef<void(PipelineChunk &)> on_chunk) {
		LocalChunkPool chunk_pool{ctx.mcxt};
		const YaapShmemPtr src_scan_dp = CreateMaterializeScan(dsa);
		struct ScanDsaGuard {
			YaapShmemArea *dsa = nullptr;
			YaapShmemPtr dp = kInvalidShmemPtr;
			~ScanDsaGuard() noexcept
			{
				if (dsa != nullptr && ShmemPtrIsValid(dp))
				{
					YaapShmemArea *a = dsa;
					YaapShmemPtr p = dp;
					dp = kInvalidShmemPtr;
					YaapShmemFree(a, p);
				}
			}
		} scan_guard{dsa, src_scan_dp};
		ExecMaterialize src_op(layout, layout_dp, spool_dp, src_scan_dp);
		auto gs = src_op.GetGlobalSourceState(ctx);
		auto ls = src_op.GetLocalSourceState(ctx, *gs);
		OperatorSourceInput src_in{*gs, *ls};
		ChunkLease lease = chunk_pool.Acquire();
		for (;;)
		{
			YaapCheckForInterrupts();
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

YaapShmemPtr
AllocateStageAuxState(OpKind kind, bool is_source_stage, YaapShmemArea *dsa)
{
	if (is_source_stage && kind == OpKind::MATERIALIZE)
		return CreateMaterializeScan(dsa);
	return kInvalidShmemPtr;
}

YaapShmemPtr
AllocateChannelSharedPayload(
	const SharedChannelSpec &spec,
	YaapShmemArea *dsa,
	const ExternalSpoolMap *external_spools,
	uint32_t &out_borrowed)
{
	out_borrowed = 0;
	switch (spec.payload_kind)
	{
		case SharedPayloadKind::NONE:
			return kInvalidShmemPtr;

		case SharedPayloadKind::MATERIALIZE:
		{
			const YaapShmemPtr payload_dp = CreateMaterializeShared(dsa);
			auto *sh = static_cast<MaterializeShared *>(YaapShmemGetAddress(dsa, payload_dp));
			YaapAtomicWrite(&sh->remaining_consumers, spec.consumer_count);
			return payload_dp;
		}

		case SharedPayloadKind::EXTERNAL_MATERIALIZE:
		{
			if (external_spools == nullptr)
				YaapThrowInternalError(
					"pg_yaap: external_spools map missing for EXTERNAL_MATERIALIZE channel");
			const auto it = external_spools->find(spec.external_key);
			if (it == external_spools->end() || !ShmemPtrIsValid(it->second))
				YaapThrowInternalError(
					"pg_yaap: missing external materialize spool for key %llu",
					static_cast<unsigned long long>(spec.external_key));
			const YaapShmemPtr payload_dp = it->second;
			out_borrowed = 1;
			if (spec.consumer_count > 0)
			{
				auto *sh = static_cast<MaterializeShared *>(YaapShmemGetAddress(dsa, payload_dp));
				YaapAtomicFetchAdd(&sh->remaining_consumers, spec.consumer_count);
			}
			return payload_dp;
		}

		case SharedPayloadKind::OUTPUT:
		{
			const auto fn = GetEdgeOperatorFactoryOps().allocate_output_channel_payload;
			if (fn == nullptr)
				YaapThrowInternalError("pg_yaap: output channel payload factory not registered");
			return fn(dsa);
		}
	}
	return kInvalidShmemPtr;
}

void
AppendOperatorCustomStats(OpKind kind,
                          YaapShmemArea *dsa,
                          YaapShmemPtr payload_dp,
                          PgString &out)
{
	if (dsa == nullptr || !ShmemPtrIsValid(payload_dp))
		return;
	const auto fn = GetEdgeOperatorFactoryOps().append_scan_custom_stats;
	if (fn != nullptr)
		fn(kind, dsa, payload_dp, out);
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
		YaapThrowInternalError("pg_yaap: CompiledPlanImage base is not 64-byte aligned");

	const auto *hdr = static_cast<const CompiledPlanHeader *>(plan_image_base);
	if (hdr->magic != yaap::core::kCompiledPlanMagic ||
	    hdr->binary_abi_tag != kCompiledPlanBinaryAbiTag ||
	    hdr->max_alignment != yaap::core::kCompiledPlanAlignment ||
	    hdr->total_bytes != plan_image_bytes)
		YaapThrowInternalError("pg_yaap: CompiledPlanImage header validation failed");
	if (hdr->num_pipelines == 0)
		return;

	const auto pipelines = hdr->pipelines.ResolveSpan(plan_image_base, plan_image_bytes);
	const auto stages = hdr->stages.ResolveSpan(plan_image_base, plan_image_bytes);
	if (pipelines.empty() || stages.empty())
		YaapThrowInternalError("pg_yaap: CompiledPlanImage missing pipelines or stages slice");

	const auto *stage_slots = (exec_ctx.dsa != nullptr && ShmemPtrIsValid(ctl->stage_slots_root))
		? static_cast<const StageExecSlot *>(YaapShmemGetAddress(exec_ctx.dsa, ctl->stage_slots_root))
		: nullptr;
	const uint32_t num_stages = ctl->num_stages;

	auto *channels = (exec_ctx.dsa != nullptr && ShmemPtrIsValid(ctl->shared_channels_root))
		? static_cast<SharedChannelState *>(YaapShmemGetAddress(exec_ctx.dsa, ctl->shared_channels_root))
		: nullptr;
	const uint32_t num_channels = ctl->num_shared_channels;

	const auto *runtime_filters = (exec_ctx.dsa != nullptr && ShmemPtrIsValid(ctl->runtime_filters_root))
		? static_cast<const YaapShmemPtr *>(YaapShmemGetAddress(exec_ctx.dsa, ctl->runtime_filters_root))
		: nullptr;
	const uint32_t num_runtime_filters = ctl->num_runtime_filters;

	const YaapShmemPtr aligned_base_dp = ctl->plan_image_aligned_dp;

	auto attach_stage = [&](Pipeline &pipe, const OpDescriptor &desc) -> ExecOperator * {
		auto op = ReconstructOp(desc, plan_image_base, plan_image_bytes, aligned_base_dp,
		                        stage_slots, num_stages, channels, num_channels,
		                        runtime_filters, num_runtime_filters, exec_ctx);
		op->BindStageIdentity(desc.operator_id, desc.stage_id);
		BindChannelsForReconstructedOp(*op, desc, channels, num_channels);
		return pipe.OwnStage(std::move(op));
	};

	for (const PipelineSpec &ps : pipelines)
	{
		if (ps.stage_count < 2 || ps.stage_offset + ps.stage_count > hdr->num_stages)
			YaapThrowInternalError("pg_yaap: invalid PipelineSpec stage bounds");

		auto pipeline = MakePgUnique<Pipeline>(exec_ctx.mcxt, exec_ctx.mcxt);
		pipeline->id = static_cast<PipelineId>(ps.pipeline_id);
		pipeline->meta_pipeline_id = ps.meta_pipeline_id;
		pipeline->max_workers = ps.max_workers;
		pipeline->exclusive_run = (ps.flags & kPipelineFlagExclusiveRun) != 0;
		if (!ps.gate_channels.empty() && channels != nullptr)
		{
			const auto gids = ps.gate_channels.ResolveSpan(plan_image_base, plan_image_bytes);
			if (!gids.empty())
			{
				pipeline->gate_channels.reserve(gids.size());
				for (const uint32_t gid : gids)
				{
					if (gid < num_channels)
						pipeline->gate_channels.push_back(&channels[gid]);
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
