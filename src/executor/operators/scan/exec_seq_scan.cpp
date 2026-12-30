#include "operators/scan/exec_seq_scan.hpp"

#include <algorithm>

extern "C" {
#include "access/heapam.h"
#include "access/htup_details.h"
#include "access/tableam.h"
#include "common/hashfn.h"
#include "common/pg_prng.h"
#include "common/exec_runtime_config.hpp"
#include "storage/bufmgr.h"
#include "storage/predicate.h"
#include "postgres/compat/pg_scan_compat.h"
#include "utils/elog.h"
#include "utils/snapmgr.h"
}

#include "operators/scan/exec_seq_scan_page_prepare.hpp"
#include "operators/scan/exec_seq_scan_read_stream.hpp"
#include "operators/scan/scan_deform_planner.hpp"
#include "operators/scan/scan_runtime_filter.hpp"
#include "operators/scan/scan_topn_filter.hpp"
#include "runtime/cancel.hpp"
#include "runtime/dsm_control.hpp"
#include "runtime/execution_slots.hpp"
#include "runtime/plan_publication.hpp"
#include "vector/llvmjit_deform_datachunk.h"
#include "postgres/compat/pg_cpp_guard.hpp"

namespace pg_yaap {
namespace pipeline {

using namespace seq_scan_detail;

namespace {

static SeqScanSharedPayload *
ResolveSeqScanPayload(ExecCtx &ctx, dsa_pointer dp)
{
	if (!DsaPointerIsValid(dp))
		return nullptr;
	return static_cast<SeqScanSharedPayload *>(dsa_get_address(ctx.dsa, dp));
}

static uint32
ComputeMaxThreadsFromPayload(const SeqScanSharedPayload *shared, const ExecCtx &ctx)
{
	if (shared == nullptr || shared->total_blocks == 0)
		return 1;

	uint32 want = (uint32) std::min<uint64>(shared->total_blocks, (uint64) UINT32_MAX);
	return (uint32) std::max(1, std::min(static_cast<int>(PipelineWorkerBudget(ctx)), (int) want));
}

static inline void
ReleaseSeqScanPage(SeqScanLocalState &local) noexcept
{
	if (local.scan_desc != nullptr && BufferIsValid(local.scan_desc->rs_cbuf))
	{
		const Buffer buf = local.scan_desc->rs_cbuf;
		local.scan_desc->rs_cbuf = InvalidBuffer;
		yaap::postgres::InvokePgCleanupNoThrow([buf]() { ReleaseBuffer(buf); });
	}
	if (local.scan_desc != nullptr)
	{
		local.scan_desc->rs_cblock = InvalidBlockNumber;
		local.scan_desc->rs_ntuples = 0;
	}
	local.page_visible_index = 0;
}

static bool
LoadNextSeqScanPage(SeqScanLocalState& local, ExecCtx& ctx)
{
	Assert(local.scan_desc != nullptr);
	Assert(pg_yaap_compat_seq_reader_is_active(&local.seq_reader));

	ReleaseSeqScanPage(local);
	if (PipelineCancelRequested(ctx))
		return false;
	pg_yaap_compat_heapscan_set_forward(local.scan_desc);

	local.scan_desc->rs_cbuf = yaap::postgres::InvokePgKernelCall([&]() {
		return pg_yaap_compat_seq_reader_next_buffer(&local.seq_reader);
	});

	if (!BufferIsValid(local.scan_desc->rs_cbuf))
	{
		local.scan_desc->rs_cblock = InvalidBlockNumber;
		local.scan_desc->rs_ntuples = 0;
		local.page_visible_index = 0;
		return false;
	}

	local.scan_desc->rs_cblock = BufferGetBlockNumber(local.scan_desc->rs_cbuf);

	{
		HeapScanDesc scan = local.scan_desc;
		Buffer buffer = scan->rs_cbuf;
		Snapshot snapshot = scan->rs_base.rs_snapshot;
		const bool check_serializable = local.check_serializable;

		/*
		 * pg_yaap AP/Q1 path only needs page-at-a-time visibility state
		 * (rs_vistuples/rs_ntuples). PostgreSQL's heap_prepare_pagescan() also
		 * does opportunistic heap_page_prune_opt(), which shows up as hot work in
		 * xctrace but is maintenance, not scan correctness. Keep the pagemode
		 * visible-tuple contract and skip the prune step.
		 */
		Assert(scan->rs_base.rs_flags & SO_ALLOW_PAGEMODE);
		volatile bool content_locked = false;
		yaap::postgres::InvokePgTryWithCleanup(
			[&]() {
				LockBuffer(buffer, BUFFER_LOCK_SHARE);
				content_locked = true;
				Page page = BufferGetPage(buffer);
				const int lines = PageGetMaxOffsetNumber(page);
				const bool all_visible =
					PageIsAllVisible(page) && !snapshot->takenDuringRecovery;
				if (likely(all_visible))
				{
					if (likely(!check_serializable))
						scan->rs_ntuples = PgYaapCollectPageTuples<true, false>(scan,
																			 snapshot,
																			 page,
																			 buffer,
																			 scan->rs_cblock,
																			 lines);
					else
						scan->rs_ntuples = PgYaapCollectPageTuples<true, true>(scan,
																			snapshot,
																			page,
																			buffer,
																			scan->rs_cblock,
																			lines);
				}
				else
				{
					if (likely(!check_serializable))
						scan->rs_ntuples = PgYaapCollectPageTuples<false, false>(scan,
																		  snapshot,
																		  page,
																		  buffer,
																		  scan->rs_cblock,
																		  lines);
					else
						scan->rs_ntuples = PgYaapCollectPageTuples<false, true>(scan,
																			snapshot,
																			page,
																			buffer,
																			scan->rs_cblock,
																			lines);
				}
				LockBuffer(buffer, BUFFER_LOCK_UNLOCK);
				content_locked = false;
			},
			[&]() {
				if (content_locked)
				{
					LockBuffer(buffer, BUFFER_LOCK_UNLOCK);
					content_locked = false;
				}
			});
		if (local.bernoulli_sample_active && scan->rs_ntuples > 0)
		{
			if (local.sample_cutoff == 0)
			{
				scan->rs_ntuples = 0;
			}
			else
			{
				uint32 hashinput[3];
				hashinput[0] = scan->rs_cblock;
				hashinput[2] = local.sample_seed;
				int kept = 0;
				for (uint32 idx = 0; idx < static_cast<uint32>(scan->rs_ntuples); ++idx)
				{
					const OffsetNumber offnum = scan->rs_vistuples[idx];
					hashinput[1] = offnum;
					const uint32 h = DatumGetUInt32(hash_any(
						reinterpret_cast<const unsigned char *>(hashinput),
						static_cast<int>(sizeof(hashinput))));
					if (static_cast<uint64_t>(h) < local.sample_cutoff)
						scan->rs_vistuples[kept++] = offnum;
				}
				scan->rs_ntuples = kept;
			}
		}
	}
	local.page_visible_index = 0;
	return true;
}

static bool
EnsureSeqScanPageLoaded(SeqScanLocalState &local, ExecCtx &ctx)
{
	while (true)
	{
		if (BufferIsValid(local.scan_desc->rs_cbuf) &&
			local.page_visible_index < static_cast<uint32>(local.scan_desc->rs_ntuples))
			return true;

		if (!LoadNextSeqScanPage(local, ctx))
			return false;
	}
}

}  // namespace

void
SeqScanLocalState::ResetPartitionState() noexcept
{
	ReleaseSeqScanPage(*this);
	if (proj_jit_context != nullptr)
	{
		pg_yaap_release_llvm_jit_context(proj_jit_context);
		proj_jit_context = nullptr;
		proj_jit_func = nullptr;
		proj_jit_batch_func = nullptr;
	}
	if (filter_jit_context != nullptr)
	{
		pg_yaap_release_llvm_jit_context(filter_jit_context);
		filter_jit_context = nullptr;
		filter_jit_func = nullptr;
		filter_jit_batch_func = nullptr;
	}
	if (single_pass_jit_context != nullptr)
	{
		pg_yaap_release_llvm_jit_context(single_pass_jit_context);
		single_pass_jit_context = nullptr;
		single_pass_jit_func = nullptr;
		single_pass_jit_batch_func = nullptr;
	}
	if (prewhere_jit_context != nullptr)
	{
		pg_yaap_release_llvm_jit_context(prewhere_jit_context);
		prewhere_jit_context = nullptr;
		prewhere_jit_func = nullptr;
		prewhere_jit_batch_func = nullptr;
	}
	if (late_filter_jit_context != nullptr)
	{
		pg_yaap_release_llvm_jit_context(late_filter_jit_context);
		late_filter_jit_context = nullptr;
		late_filter_jit_func = nullptr;
		late_filter_jit_batch_func = nullptr;
	}
	proj_deformer.reset();
	filter_deformer.reset();
	single_pass_deformer.reset();
	prewhere_deformer.reset();
	late_filter_deformer.reset();
	proj_deform_program.reset();
	filter_deform_program.reset();
	single_pass_deform_program.reset();
	prewhere_deform_program.reset();
	late_filter_deform_program.reset();
	prewhere_eval.Destroy();
	late_filter_eval.Destroy();
	prewhere_inputs.clear();
	late_filter_inputs.clear();
	proj_cols_data.clear();
	proj_cols_validity.clear();
	filter_cols_data.clear();
	filter_cols_validity.clear();
	single_pass_extra_bindings.clear();
	single_pass_cols_data.clear();
	single_pass_cols_validity.clear();
	adaptive_eval_rows = 0;
	adaptive_pass_rows = 0;
	prewhere_stage1_pass_rows = 0;
	adaptive_decision_made = false;
	use_single_pass_deform = false;
	use_prewhere_split = false;
	deform_programs_built = false;
	runtime_filters_ready = false;
	n_active_runtime_filters = 0;
	all_runtime_filters_disabled = false;
	runtime_filter_empty_shortcircuit = false;
	runtime_filter_reprobe_rows = 0;
	active_topn_filter = ActiveTopNFilter{};
	attno_map = nullptr;
	attno_map_len = 0;

	if (scan_desc != nullptr)
	{
		HeapScanDesc scan = scan_desc;
		PgYaapSeqReader reader = seq_reader;
		scan_desc = nullptr;
		seq_reader = PgYaapSeqReader{};
		yaap::postgres::InvokePgCleanupNoThrow([scan, reader]() mutable {
			pg_yaap_compat_seq_reader_end(&reader);
			heap_endscan((TableScanDesc) scan);
		});
	}
	read_stream_state = SeqScanReadStreamState{};
	if (rel != nullptr)
	{
		Relation r = rel;
		rel = nullptr;
		yaap::postgres::InvokePgCleanupNoThrow([r]() { relation_close(r, AccessShareLock); });
	}
	scan_tupdesc = nullptr;
}

void
ExecSeqScan::CloseCurrentPartition(SeqScanLocalState &local)
{
	local.ResetPartitionState();
}

bool
ExecSeqScan::OpenNextPartition(SeqScanLocalState &local,
                                   SeqScanGlobalState &global,
                                   ExecCtx &ctx) const
{
	if (PipelineCancelRequested(ctx) || global.shared == nullptr || n_partitions_ == 0 ||
	    partitions_ == nullptr ||
	    (sample_mode_ != TableSampleModeDesc::NONE && sample_cutoff_ == 0))
	{
		local.exhausted = true;
		return false;
	}

	const SeqScanPartitionDesc *parts = partitions_;
	SeqScanPartitionRuntimeState *states = SeqScanPartitionStates(global.shared);
	if (parts == nullptr || states == nullptr)
	{
		local.exhausted = true;
		return false;
	}

	while (local.next_partition_idx < n_partitions_)
	{
		const uint32_t idx = local.next_partition_idx++;
		if (states[idx].nblocks == 0)
			continue;

		local.current_partition_idx = idx;
		local.attno_map_len = parts[idx].n_attno_map;
		local.attno_map = (parts[idx].n_attno_map > 0 && parts[idx].attno_map_byte_delta > 0)
			? reinterpret_cast<const int16_t *>(
				reinterpret_cast<const uint8_t *>(&parts[idx]) + parts[idx].attno_map_byte_delta)
			: nullptr;
		local.read_stream_state = SeqScanReadStreamState{};
		const uint32_t eff_seed = (global.shared != nullptr) ? global.shared->sample_seed : sample_seed_;
		local.bernoulli_sample_active = (sample_mode_ == TableSampleModeDesc::BERNOULLI);
		local.sample_cutoff = sample_cutoff_;
		local.sample_seed = eff_seed;
		local.read_stream_state.system_sample_active = (sample_mode_ == TableSampleModeDesc::SYSTEM);
		local.read_stream_state.sample_cutoff = sample_cutoff_;
		local.read_stream_state.sample_seed = eff_seed;
		yaap::postgres::InvokePgKernelCall([&]() {
			local.rel = relation_open(parts[idx].relid, AccessShareLock);
			local.scan_tupdesc = RelationGetDescr(local.rel);
			local.scan_desc = (HeapScanDesc) heap_beginscan(local.rel,
				GetActiveSnapshot(),
				0,
				nullptr,
				(ParallelTableScanDesc) &states[idx].pbscan,
				SO_TYPE_SEQSCAN | SO_ALLOW_PAGEMODE | SO_ALLOW_STRAT);
			if (local.scan_desc->rs_base.rs_parallel != nullptr)
				InstallParallelSeqScanReadStream(local.seq_reader, local.scan_desc, local.rel,
					local.read_stream_state, ctx.worker_index,
					ExecutionWorkerCount(ctx), SeqScanTraceEnabled(ctx));
			else
				pg_yaap_compat_seq_reader_attach_default(&local.seq_reader, local.scan_desc, local.rel);
			local.check_serializable =
				CheckForSerializableConflictOutNeeded(local.rel, GetActiveSnapshot());
		});
		if (!pg_yaap_compat_seq_reader_is_active(&local.seq_reader))
			YAAP_ERROR("pg_yaap: SeqScan failed to initialize read stream for partition");
		local.page_visible_index = 0;
		local.deform_programs_built = false;
		local.runtime_filters_ready = false;
		local.exhausted = false;
		return true;
	}

	local.exhausted = true;
	return false;
}

void
ExecSeqScan::InitializeSharedSourceState(ExecCtx &ctx)
{
	dsa_pointer shared_payload_dp = DsaPointerIsValid(shared_payload_dp_) ? shared_payload_dp_ :
		LoadSharedPayloadFromDescriptor(this);
	if (DsaPointerIsValid(shared_payload_dp))
		return;

	if (is_partitioned_)
	{
		const size_t alloc_size = (n_partitions_ == 0)
			? sizeof(SeqScanSharedPayload)
			: SeqScanPartitionStatesOffset() +
			  static_cast<size_t>(n_partitions_) * sizeof(SeqScanPartitionRuntimeState);
		shared_payload_dp = yaap::postgres::InvokePgKernelCall([&]() {
			return dsa_allocate0(ctx.dsa, alloc_size);
		});
		auto *payload = static_cast<SeqScanSharedPayload *>(
			dsa_get_address(ctx.dsa, shared_payload_dp));
		payload->n_partitions = n_partitions_;
		payload->sample_seed = sample_has_seed_
			? sample_seed_
			: pg_prng_uint32(&pg_global_prng_state);
		uint64_t total_blocks_u64 = 0;
		if (n_partitions_ > 0 && partitions_ != nullptr)
		{
			const SeqScanPartitionDesc *parts = partitions_;
			SeqScanPartitionRuntimeState *states = SeqScanPartitionStates(payload);
			for (uint32_t i = 0; i < n_partitions_; ++i)
			{
				Relation leaf_rel = nullptr;
				BlockNumber nblocks = 0;
				yaap::postgres::InvokePgTryWithCleanup(
					[&]() {
						leaf_rel = relation_open(parts[i].relid, AccessShareLock);
						nblocks = RelationGetNumberOfBlocks(leaf_rel);
						states[i].nblocks = nblocks;
						table_block_parallelscan_initialize(
							leaf_rel, (ParallelTableScanDesc) &states[i].pbscan);
						relation_close(leaf_rel, NoLock);
						leaf_rel = nullptr;
					},
					[&]() {
						if (leaf_rel != nullptr)
						{
							relation_close(leaf_rel, NoLock);
							leaf_rel = nullptr;
						}
					});
				total_blocks_u64 += static_cast<uint64_t>(nblocks);
			}
		}
		payload->total_blocks = total_blocks_u64 > static_cast<uint64_t>(UINT32_MAX)
			? static_cast<BlockNumber>(UINT32_MAX)
			: static_cast<BlockNumber>(total_blocks_u64);
		StoreSharedPayloadOnDescriptor(this, shared_payload_dp);
		return;
	}

	Relation rel = nullptr;
	BlockNumber total = 0;
	char *unpopulated_relname = nullptr;
	yaap::postgres::InvokePgTryWithCleanup(
		[&]() {
			rel = relation_open(relid_, AccessShareLock);
			if (rel->rd_rel != nullptr && rel->rd_rel->relkind == RELKIND_MATVIEW &&
				!RelationIsPopulated(rel))
			{
				unpopulated_relname = pstrdup(RelationGetRelationName(rel));
				relation_close(rel, AccessShareLock);
				rel = nullptr;
				return;
			}
			total = RelationGetNumberOfBlocks(rel);

			shared_payload_dp = dsa_allocate0(ctx.dsa, sizeof(SeqScanSharedPayload));
			auto *payload = static_cast<SeqScanSharedPayload *>(
				dsa_get_address(ctx.dsa, shared_payload_dp));
			table_block_parallelscan_initialize(rel, (ParallelTableScanDesc) &payload->pbscan);
			payload->total_blocks = total;
			payload->sample_seed = sample_has_seed_
				? sample_seed_
				: pg_prng_uint32(&pg_global_prng_state);
			relation_close(rel, AccessShareLock);
			rel = nullptr;
		},
		[&]() {
			if (rel != nullptr)
			{
				relation_close(rel, AccessShareLock);
				rel = nullptr;
			}
		});
	if (unpopulated_relname != nullptr)
	{
		YAAP_ERROR_CODE_HINT(ERRCODE_OBJECT_NOT_IN_PREREQUISITE_STATE,
		                     "Use the REFRESH MATERIALIZED VIEW command.",
		                     "materialized view \"%s\" has not been populated", unpopulated_relname);
	}
	StoreSharedPayloadOnDescriptor(this, shared_payload_dp);
}

std::unique_ptr<GlobalSourceState>
ExecSeqScan::GetGlobalSourceState(ExecCtx &ctx)
{
	auto state = MakePgUnique<SeqScanGlobalState>(ctx.mcxt);
	state->dsa = ctx.dsa;

	/* Activation publishes the shared block cursor before any RUN task
	 * attaches its own scan and stream state. */
	state->shared_payload_dp = DsaPointerIsValid(shared_payload_dp_) ? shared_payload_dp_ :
		LoadSharedPayloadFromDescriptor(this);

	state->shared = ResolveSeqScanPayload(ctx, state->shared_payload_dp);
	if (state->shared == nullptr)
		YAAP_ERROR("pg_yaap: seq scan shared payload not initialized");
	state->max_threads = ComputeMaxThreadsFromPayload(state->shared, ctx);
	return state;
}

std::unique_ptr<LocalSourceState>
ExecSeqScan::GetLocalSourceState(ExecCtx &ctx, GlobalSourceState &gstate)
{
	auto &global = static_cast<SeqScanGlobalState &>(gstate);
	std::unique_ptr<SeqScanLocalState> local = MakePgUnique<SeqScanLocalState>(ctx.mcxt, ctx.mcxt);

	if (is_partitioned_)
	{
		if (global.shared == nullptr || global.shared->total_blocks == 0 || n_partitions_ == 0)
			local->exhausted = true;
		else
			OpenNextPartition(*local, global, ctx);
		return std::unique_ptr<LocalSourceState>(std::move(local));
	}

	if (sample_mode_ != TableSampleModeDesc::NONE && sample_cutoff_ == 0)
	{
		local->exhausted = true;
		return std::unique_ptr<LocalSourceState>(std::move(local));
	}
	const uint32_t eff_seed = (global.shared != nullptr) ? global.shared->sample_seed : sample_seed_;
	local->bernoulli_sample_active = (sample_mode_ == TableSampleModeDesc::BERNOULLI);
	local->sample_cutoff = sample_cutoff_;
	local->sample_seed = eff_seed;
	local->read_stream_state.system_sample_active = (sample_mode_ == TableSampleModeDesc::SYSTEM);
	local->read_stream_state.sample_cutoff = sample_cutoff_;
	local->read_stream_state.sample_seed = eff_seed;

	yaap::postgres::InvokePgKernelCall([&]() {
		local->rel = relation_open(relid_, AccessShareLock);
		local->scan_tupdesc = RelationGetDescr(local->rel);
		local->scan_desc = (HeapScanDesc) heap_beginscan(local->rel,
			GetActiveSnapshot(),
			0,
			nullptr,
			global.shared != nullptr ? (ParallelTableScanDesc) &global.shared->pbscan : nullptr,
			SO_TYPE_SEQSCAN | SO_ALLOW_PAGEMODE | SO_ALLOW_STRAT);
		if (local->scan_desc->rs_base.rs_parallel != nullptr)
			InstallParallelSeqScanReadStream(local->seq_reader, local->scan_desc, local->rel,
				local->read_stream_state, ctx.worker_index,
				ExecutionWorkerCount(ctx), SeqScanTraceEnabled(ctx));
		else
			pg_yaap_compat_seq_reader_attach_default(&local->seq_reader, local->scan_desc, local->rel);
		local->check_serializable =
			CheckForSerializableConflictOutNeeded(local->rel, GetActiveSnapshot());
	});
	if (!pg_yaap_compat_seq_reader_is_active(&local->seq_reader))
		YAAP_ERROR("pg_yaap: SeqScan failed to initialize read stream");
	local->exhausted = (global.shared == nullptr || global.shared->total_blocks == 0);

	return std::unique_ptr<LocalSourceState>(std::move(local));
}

SourceResultType
ExecSeqScan::GetData(ExecCtx &ctx, PipelineChunk &out, OperatorSourceInput &input)
{
	auto &global = static_cast<SeqScanGlobalState &>(input.global_state);
	auto &local = static_cast<SeqScanLocalState &>(input.local_state);
	const bool first_call = !local.diag_first_call_logged;

	if (first_call)
		local.diag_first_call_logged = true;

	out.reset_lightweight();

	for (;;)
	{
		if (local.exhausted || global.shared == nullptr)
			return SourceResultType::FINISHED;

		if (output_schema_ == nullptr)
			YAAP_ERROR("pg_yaap: ExecSeqScan output_schema not bound");
		if (n_filter_inputs_ > 0 && filter_inputs_ == nullptr)
			YAAP_ERROR("pg_yaap: ExecSeqScan filter_inputs not bound");

		if (!local.runtime_filters_ready)
		{
			InitSeqScanActiveRuntimeFilters(
				local, global.dsa, runtime_filters_, n_runtime_filters_);
			InitSeqScanActiveTopNFilter(local, topn_filter_);
			local.runtime_filters_ready = true;
		}
		if (local.runtime_filter_empty_shortcircuit)
		{
			if (is_partitioned_)
				CloseCurrentPartition(local);
			return SourceResultType::FINISHED;
		}

		const SchemaDescriptor *out_schema = output_schema_;
		const FilterInputDesc *filter_inputs = filter_inputs_;
		MemoryContext parent_mcxt = ctx.mcxt != nullptr ? ctx.mcxt : CurrentMemoryContext;

		/*
		 * First-call deformer build (and per-partition rebuild on partitioned scans).
		 * Builds BOTH projection and filter programs, lazily allocates the filter
		 * scratch chunk/program once, and JITs each independently.
		 */
		EnsureSeqScanDeformersBuilt(
			ctx, global, local, out_schema, filter_inputs, n_filter_inputs_,
			filter_program_, parent_mcxt);

		/* The numeric vectors of this chunk are written by the deformer alone: they
		 * hold no special NUMERIC value unless a decoder notes one (below). */
		if (out.count == 0)
			ResetDeformDecimalSpecial(out, local.proj_deform_program, local.single_pass_deform_program);

		/* Pre-build filter bindings once per GetData call (heads point at row 0 of
		 * the persistent filter_chunk; the deformer always writes there). */
		DeformBindings filter_bindings;
		const bool has_filter = (!filter_program_.Empty() &&
					      local.filter_eval.initialized &&
					      local.filter_chunk != nullptr &&
					      (n_filter_inputs_ == 0 || local.filter_deformer != nullptr));
		if (has_filter && n_filter_inputs_ > 0)
			BuildFilterDeformBindings(filter_inputs, n_filter_inputs_, local, *local.filter_chunk, filter_bindings);
		DeformBindings proj_bindings;
		BuildDeformBindings(out_schema, local, out, proj_bindings);

		uint32_t tuple_checks = 0;
		bool partition_eof = false;
		const uint16_t cur_part_idx = is_partitioned_
			? static_cast<uint16_t>(local.current_partition_idx)
			: 0u;
		auto write_rowrefs = [&](BlockNumber blk, const OffsetNumber *offs, uint16_t base_r, uint16_t cnt) {
			if (!emit_rowref_ || cnt == 0)
				return;
			int64_t *__restrict dst = out.int64_col(rowref_chunk_slot_);
			for (uint16_t i = 0; i < cnt; ++i)
				dst[base_r + i] = PackHeapRowRef(cur_part_idx, blk, offs[i]);
			out.validity(rowref_chunk_slot_).set_range_valid(base_r, cnt);
		};
		const bool zero_col_output = (out_schema->n_columns == 0 || local.proj_deformer == nullptr);
		if (zero_col_output && !emit_rowref_ && !has_filter && local.n_active_runtime_filters == 0 && local.active_topn_filter.state == SeqScanLocalState::TopNFilterState::OFF)
		{
			while (out.count < PIPELINE_DEFAULT_CHUNK_SIZE)
			{
				if (PipelineCancelRequestedEvery(ctx, tuple_checks++, 63u))
				{
					ReleaseSeqScanPage(local);
					break;
				}
				if (!EnsureSeqScanPageLoaded(local, ctx))
				{
					if (is_partitioned_)
						partition_eof = true;
					else
						local.exhausted = true;
					break;
				}
				const uint32_t avail = static_cast<uint32_t>(
					local.scan_desc->rs_ntuples - local.page_visible_index);
				const uint32_t room = static_cast<uint32_t>(
					PIPELINE_DEFAULT_CHUNK_SIZE - out.count);
				const uint32_t take = std::min(avail, room);
				local.page_visible_index += static_cast<int>(take);
				out.count = static_cast<uint16_t>(out.count + take);
			}
		}
		else if (local.use_single_pass_deform && has_filter && !zero_col_output &&
		         local.single_pass_deformer != nullptr && out.count == 0)
		{
			DeformBindings single_pass_bindings;
			BuildSinglePassDeformBindings(out_schema, local, out, single_pass_bindings);
			while (out.count == 0)
			{
				while (out.count < PIPELINE_DEFAULT_CHUNK_SIZE && !out.string_budget_reached())
				{
					if (PipelineCancelRequestedEvery(ctx, tuple_checks++, 15u))
					{
						ReleaseSeqScanPage(local);
						break;
					}
					if (!EnsureSeqScanPageLoaded(local, ctx))
					{
						if (is_partitioned_)
							partition_eof = true;
						else
							local.exhausted = true;
						break;
					}

					const uint32_t avail = static_cast<uint32_t>(
						local.scan_desc->rs_ntuples - local.page_visible_index);
					const uint32_t room = static_cast<uint32_t>(
						PIPELINE_DEFAULT_CHUNK_SIZE - out.count);
					const uint32_t take = std::min(avail, room);
					Page page = BufferGetPage(local.scan_desc->rs_cbuf);
					const Oid table_oid = RelationGetRelid(local.scan_desc->rs_base.rs_rd);
					const BlockNumber blkno = local.scan_desc->rs_cblock;
					HeapTupleHeader batch_hdrs[PIPELINE_DEFAULT_CHUNK_SIZE];
					OffsetNumber batch_offs[PIPELINE_DEFAULT_CHUNK_SIZE];
					uint16_t batch_n = 0;
					for (uint32_t b = 0; b < take; ++b)
					{
						OffsetNumber offnum = local.scan_desc->rs_vistuples[local.page_visible_index++];
						ItemId lpp = PageGetItemId(page, offnum);
						HeapTupleHeader hdr = (HeapTupleHeader) PageGetItem(page, lpp);
						if (hdr == nullptr)
							continue;
						if (__builtin_expect((hdr->t_infomask & HEAP_HASEXTERNAL) != 0, 0))
						{
							if (batch_n > 0)
							{
								--local.page_visible_index;
								break;
							}
							batch_hdrs[batch_n] = hdr;
							batch_offs[batch_n] = offnum;
							++batch_n;
							break;
						}
						batch_hdrs[batch_n] = hdr;
						batch_offs[batch_n] = offnum;
						++batch_n;
					}
					if (batch_n > 0 && local.n_active_runtime_filters > 0)
						batch_n = FilterPageHeadersByRuntimeFilters(
							batch_hdrs, batch_n, page, batch_offs, blkno, table_oid, local);
					if (batch_n > 0 && local.active_topn_filter.state != SeqScanLocalState::TopNFilterState::OFF)
						batch_n = FilterPageHeadersByTopNFilter(
							batch_hdrs, batch_n, page, batch_offs, blkno, table_oid, local, topn_filter_, global.dsa);
					if (batch_n > 0)
					{
						const uint16_t base_row = out.count;
						local.single_pass_deformer->deform_tuple_headers_batch(
							batch_hdrs, batch_n, base_row, single_pass_bindings);
						write_rowrefs(blkno, batch_offs, base_row, batch_n);
						out.count = static_cast<uint16_t>(base_row + batch_n);
					}
				}

				if (out.count == 0)
					break;

				uint16_t surviving_ids[PIPELINE_DEFAULT_CHUNK_SIZE];
				const uint16_t surviving_n = EvalExprProgramSelect(
					ctx, out, local.single_pass_filter_eval, surviving_ids);
				if (surviving_n == 0)
				{
					out.reset_lightweight();
					ResetDeformDecimalSpecial(out, local.proj_deform_program, local.single_pass_deform_program);
					if (local.exhausted || partition_eof)
						break;
					continue;
				}
				if (surviving_n < out.count)
				{
					out.set_selection(surviving_ids, surviving_n);
				}
				break;
			}
		}
		else
		{
			while (out.count < PIPELINE_DEFAULT_CHUNK_SIZE && !out.string_budget_reached())
			{
				if (PipelineCancelRequestedEvery(ctx, tuple_checks++, 15u))
				{
					ReleaseSeqScanPage(local);
					break;
				}
				if (!EnsureSeqScanPageLoaded(local, ctx))
				{
					if (is_partitioned_)
						partition_eof = true;
					else
						local.exhausted = true;
					break;
				}

				const uint32_t avail = static_cast<uint32_t>(
					local.scan_desc->rs_ntuples - local.page_visible_index);
				const uint32_t room = static_cast<uint32_t>(
					PIPELINE_DEFAULT_CHUNK_SIZE - out.count);
				const uint32_t take = std::min(avail, room);
				Page page = BufferGetPage(local.scan_desc->rs_cbuf);
				const Oid table_oid = RelationGetRelid(local.scan_desc->rs_base.rs_rd);
				const BlockNumber blkno = local.scan_desc->rs_cblock;

				if (!has_filter)
				{
					HeapTupleHeader batch_hdrs[PIPELINE_DEFAULT_CHUNK_SIZE];
					OffsetNumber batch_offs[PIPELINE_DEFAULT_CHUNK_SIZE];
					uint16_t batch_n = 0;
					for (uint32_t b = 0; b < take; ++b)
					{
						OffsetNumber offnum = local.scan_desc->rs_vistuples[local.page_visible_index++];
						ItemId lpp = PageGetItemId(page, offnum);
						HeapTupleHeader hdr = (HeapTupleHeader) PageGetItem(page, lpp);
						if (hdr == nullptr)
							continue;
						if (__builtin_expect(!zero_col_output && (hdr->t_infomask & HEAP_HASEXTERNAL) != 0, 0))
						{
							if (batch_n > 0)
							{
								--local.page_visible_index;
								break;
							}
							batch_hdrs[batch_n] = hdr;
							batch_offs[batch_n] = offnum;
							++batch_n;
							break;
						}
						batch_hdrs[batch_n] = hdr;
						batch_offs[batch_n] = offnum;
						++batch_n;
					}
					if (batch_n > 0 && local.n_active_runtime_filters > 0)
						batch_n = FilterPageHeadersByRuntimeFilters(
							batch_hdrs, batch_n, page, batch_offs, blkno, table_oid, local);
					if (batch_n > 0 && local.active_topn_filter.state != SeqScanLocalState::TopNFilterState::OFF)
						batch_n = FilterPageHeadersByTopNFilter(
							batch_hdrs, batch_n, page, batch_offs, blkno, table_oid, local, topn_filter_, global.dsa);
					if (batch_n > 0)
					{
						const uint16_t base_row = out.count;
						if (!zero_col_output)
						{
							if (base_row + batch_n > PIPELINE_DEFAULT_CHUNK_SIZE)
								YAAP_ERROR("pg_yaap: SeqScan output chunk overflow after batch deform");
							local.proj_deformer->deform_tuple_headers_batch(
								batch_hdrs, batch_n, base_row, proj_bindings);
						}
						write_rowrefs(blkno, batch_offs, base_row, batch_n);
						out.count = static_cast<uint16_t>(base_row + batch_n);
					}
				}
				else
				{
					HeapTupleHeader cand_hdrs[PIPELINE_DEFAULT_CHUNK_SIZE];
					OffsetNumber cand_offs[PIPELINE_DEFAULT_CHUNK_SIZE];
					uint16_t cand_n = 0;
					for (uint32_t b = 0; b < take; ++b)
					{
						OffsetNumber offnum = local.scan_desc->rs_vistuples[local.page_visible_index++];
						ItemId lpp = PageGetItemId(page, offnum);
						HeapTupleHeader hdr = (HeapTupleHeader) PageGetItem(page, lpp);
						if (hdr == nullptr)
							continue;
						if (__builtin_expect((hdr->t_infomask & HEAP_HASEXTERNAL) != 0, 0))
						{
							if (cand_n > 0)
							{
								--local.page_visible_index;
								break;
							}
							cand_hdrs[cand_n] = hdr;
							cand_offs[cand_n] = offnum;
							++cand_n;
							break;
						}
						cand_hdrs[cand_n] = hdr;
						cand_offs[cand_n] = offnum;
						++cand_n;
					}
					if (cand_n > 0 && local.n_active_runtime_filters > 0)
						cand_n = FilterPageHeadersByRuntimeFilters(
							cand_hdrs, cand_n, page, cand_offs, blkno, table_oid, local);
					if (cand_n > 0 && local.active_topn_filter.state != SeqScanLocalState::TopNFilterState::OFF)
						cand_n = FilterPageHeadersByTopNFilter(
							cand_hdrs, cand_n, page, cand_offs, blkno, table_oid, local, topn_filter_, global.dsa);
					if (cand_n == 0)
						continue;

					/* Vectorized page-batch filter evaluation:
					 * - Two-stage PREWHERE mode: deform & evaluate fixed-offset scalar prefix
					 *   predicates first, then deform varlena/NUMERIC filter attributes strictly
					 *   for stage-1 survivors.
					 * - Unified filter mode: deform all filter attributes in one pass and
					 *   evaluate conjunctive predicates with active-row narrowing.
					 * - Finally deform projected columns strictly for surviving tuples. */
					HeapTupleHeader surv_hdrs[PIPELINE_DEFAULT_CHUNK_SIZE];
					OffsetNumber surv_offs[PIPELINE_DEFAULT_CHUNK_SIZE];
					uint16_t surviving_n = 0;

					if (local.use_prewhere_split &&
					    local.prewhere_deformer != nullptr &&
					    local.late_filter_deformer != nullptr &&
					    local.prewhere_eval.initialized &&
					    local.late_filter_eval.initialized)
					{
						local.filter_chunk->reset_lightweight();
						DeformBindings pre_bindings;
						BuildFilterDeformBindings(local.prewhere_inputs.data(),
						                          static_cast<uint16_t>(local.prewhere_inputs.size()),
						                          local,
						                          *local.filter_chunk,
						                          pre_bindings);
						local.prewhere_deformer->deform_tuple_headers_batch(
							cand_hdrs, cand_n, 0, pre_bindings);
						local.filter_chunk->count = cand_n;

						uint16_t stage1_ids[PIPELINE_DEFAULT_CHUNK_SIZE];
						const uint16_t stage1_n = EvalExprProgramSelect(
							ctx, *local.filter_chunk, local.prewhere_eval, stage1_ids);
						local.prewhere_stage1_pass_rows += stage1_n;

						if (stage1_n > 0)
						{
							HeapTupleHeader stage1_hdrs[PIPELINE_DEFAULT_CHUNK_SIZE];
							OffsetNumber stage1_offs[PIPELINE_DEFAULT_CHUNK_SIZE];
							for (uint16_t k = 0; k < stage1_n; ++k)
							{
								stage1_hdrs[k] = cand_hdrs[stage1_ids[k]];
								if (emit_rowref_)
									stage1_offs[k] = cand_offs[stage1_ids[k]];
							}

							local.filter_chunk->reset_lightweight();
							ResetDeformDecimalSpecial(*local.filter_chunk,
							                          local.late_filter_deform_program,
							                          local.late_filter_deform_program);
							DeformBindings late_bindings;
							BuildFilterDeformBindings(local.late_filter_inputs.data(),
							                          static_cast<uint16_t>(local.late_filter_inputs.size()),
							                          local,
							                          *local.filter_chunk,
							                          late_bindings);
							local.late_filter_deformer->deform_tuple_headers_batch(
								stage1_hdrs, stage1_n, 0, late_bindings);
							local.filter_chunk->count = stage1_n;

							uint16_t stage2_ids[PIPELINE_DEFAULT_CHUNK_SIZE];
							surviving_n = EvalExprProgramSelect(
								ctx, *local.filter_chunk, local.late_filter_eval, stage2_ids);
							if (!zero_col_output)
							{
								for (uint16_t s = 0; s < surviving_n; ++s)
									surv_hdrs[s] = stage1_hdrs[stage2_ids[s]];
							}
							if (emit_rowref_)
							{
								for (uint16_t s = 0; s < surviving_n; ++s)
									surv_offs[s] = stage1_offs[stage2_ids[s]];
							}
						}
					}
					else
					{
						local.filter_chunk->reset_lightweight();
						ResetDeformDecimalSpecial(*local.filter_chunk, local.filter_deform_program,
						                          local.filter_deform_program);
						if (n_filter_inputs_ > 0)
						{
							BuildFilterDeformBindings(filter_inputs, n_filter_inputs_, local,
							                          *local.filter_chunk, filter_bindings);
							local.filter_deformer->deform_tuple_headers_batch(
								cand_hdrs, cand_n, 0, filter_bindings);
						}
						else
							local.filter_chunk->has_selection = false;
						local.filter_chunk->count = cand_n;

						uint16_t surviving_ids[PIPELINE_DEFAULT_CHUNK_SIZE];
						surviving_n = EvalExprProgramSelect(
							ctx, *local.filter_chunk, local.filter_eval, surviving_ids);
						if (!zero_col_output)
						{
							for (uint16_t s = 0; s < surviving_n; ++s)
								surv_hdrs[s] = cand_hdrs[surviving_ids[s]];
						}
						if (emit_rowref_)
						{
							for (uint16_t s = 0; s < surviving_n; ++s)
								surv_offs[s] = cand_offs[surviving_ids[s]];
						}
					}

					local.adaptive_eval_rows += cand_n;
					local.adaptive_pass_rows += surviving_n;
					MaybeAdaptSeqScanDeformMode(
						ctx, global, local, out_schema, filter_inputs, n_filter_inputs_,
						zero_col_output, emit_rowref_, rowref_chunk_slot_, parent_mcxt);

					if (surviving_n == 0)
						continue;

					const uint16_t base_row = out.count;
					if (!zero_col_output)
					{
						local.proj_deformer->deform_tuple_headers_batch(
							surv_hdrs, surviving_n, base_row, proj_bindings);
					}
					write_rowrefs(blkno, surv_offs, base_row, surviving_n);
					out.count = static_cast<uint16_t>(base_row + surviving_n);
				}
			}
		}

		if (partition_eof)
		{
			CloseCurrentPartition(local);
			OpenNextPartition(local, global, ctx);
			if (out.count > 0)
			{
				if (first_call && pg_yaap::GetExecRuntimeConfig().trace_execution_path)
					elog(DEBUG1,
					     "pg_yaap: SeqScan.GetData first_call part_eof out_count=%u exhausted=%d has_filter=%d total_blocks=%u",
					     out.count,
					     local.exhausted ? 1 : 0,
					     has_filter ? 1 : 0,
					     global.shared != nullptr ? global.shared->total_blocks : 0);
				return SourceResultType::HAVE_MORE_OUTPUT;
			}
			if (!local.exhausted)
			{
				out.reset_lightweight();
				continue;
			}
			return SourceResultType::FINISHED;
		}

		const bool has_unread_on_page =
			!local.exhausted &&
			local.scan_desc != nullptr &&
			BufferIsValid(local.scan_desc->rs_cbuf) &&
			local.page_visible_index < static_cast<uint32>(local.scan_desc->rs_ntuples);
		if (out.count >= PIPELINE_DEFAULT_CHUNK_SIZE || (out.count > 0 && has_unread_on_page))
		{
			if (first_call && pg_yaap::GetExecRuntimeConfig().trace_execution_path)
			{
				elog(DEBUG1,
				     "pg_yaap: SeqScan.GetData first_call full_chunk=%u exhausted=%d has_filter=%d total_blocks=%u",
				     out.count,
				     local.exhausted ? 1 : 0,
				     has_filter ? 1 : 0,
				     global.shared != nullptr ? global.shared->total_blocks : 0);
			}
			return SourceResultType::HAVE_MORE_OUTPUT;
		}

		ReleaseSeqScanPage(local);
		if (first_call && pg_yaap::GetExecRuntimeConfig().trace_execution_path)
			elog(DEBUG1,
			     "pg_yaap: SeqScan.GetData first_call out_count=%u exhausted=%d has_filter=%d total_blocks=%u",
			     out.count,
			     local.exhausted ? 1 : 0,
			     has_filter ? 1 : 0,
			     global.shared != nullptr ? global.shared->total_blocks : 0);
		return out.count > 0 ? SourceResultType::HAVE_MORE_OUTPUT
		                    : SourceResultType::FINISHED;
	}
}

int
ExecSeqScan::MaxThreads(ExecCtx &ctx) const
{
	/* Bug N: shared_payload_dp_ ctor field is InvalidDsaPointer until the
	 * leader self-allocates inside GetGlobalSourceState; reading it here
	 * collapsed RUN fan-out to 1 and serialized the entire scan onto
	 * worker 0 (loop_wait == active_w_task across w in {1,2,4,8}).
	 * Load-from-descriptor is the canonical cross-process channel
	 * (Bug H invariant). PipelineRunEvent::Schedule pre-invokes
	 * GetGlobalSourceState on the leader before EnqueueTasks calls
	 * MaxThreads, so the descriptor slot is populated by this point. */
	dsa_pointer dp = DsaPointerIsValid(shared_payload_dp_)
		? shared_payload_dp_
		: LoadSharedPayloadFromDescriptor(this);
	SeqScanSharedPayload *shared = ResolveSeqScanPayload(ctx, dp);
	return (int) ComputeMaxThreadsFromPayload(shared, ctx);
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
