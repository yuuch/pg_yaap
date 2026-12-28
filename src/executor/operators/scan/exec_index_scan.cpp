#include "operators/scan/exec_index_scan.hpp"

extern "C" {
#include "access/amapi.h"
#include "access/genam.h"
#include "access/heapam.h"
#include "access/htup_details.h"
#include "access/itup.h"
#include "access/tableam.h"
#include "access/visibilitymap.h"
#include "storage/bufmgr.h"
#include "storage/predicate.h"
#include "utils/elog.h"
#include "utils/memutils.h"
#include "utils/snapmgr.h"
}

#include <algorithm>
#include <cstring>

#include "operators/scan/exec_index_scan_common.hpp"
#include "runtime/cancel.hpp"
#include "runtime/dsm_control.hpp"
#include "runtime/execution_slots.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"

namespace pg_yaap::pipeline {

namespace {

static IndexScanSharedPayload *
ResolveIndexScanPayload(ExecCtx &ctx, dsa_pointer dp) noexcept
{
	if (ctx.dsa == nullptr || !DsaPointerIsValid(dp))
		return nullptr;
	return static_cast<IndexScanSharedPayload *>(dsa_get_address(ctx.dsa, dp));
}

}  // namespace

void
IndexScanLocalState::ReleaseCachedHeapBuffer() noexcept
{
	if (BufferIsValid(cached_heap_buf))
	{
		const Buffer buf = cached_heap_buf;
		cached_heap_buf = InvalidBuffer;
		yaap::postgres::InvokePgCleanupNoThrow([buf]() { ReleaseBuffer(buf); });
	}
	cached_heap_blk = InvalidBlockNumber;
}

void
IndexScanLocalState::ResetPartitionState() noexcept
{
	ReleaseCachedHeapBuffer();
	if (BufferIsValid(vmbuf))
	{
		const Buffer buf = vmbuf;
		vmbuf = InvalidBuffer;
		yaap::postgres::InvokePgCleanupNoThrow([buf]() { ReleaseBuffer(buf); });
	}
	if (proj_jit_context != nullptr)
	{
		pg_yaap_release_llvm_jit_context(proj_jit_context);
		proj_jit_context = nullptr;
		proj_jit_func = nullptr;
		proj_jit_batch_func = nullptr;
	}
	if (residual_jit_context != nullptr)
	{
		pg_yaap_release_llvm_jit_context(residual_jit_context);
		residual_jit_context = nullptr;
		residual_jit_func = nullptr;
		residual_jit_batch_func = nullptr;
	}

	heap_proj_deformer.reset();
	heap_residual_deformer.reset();
	heap_recheck_deformer.reset();
	idx_proj_deformer.reset();
	idx_residual_deformer.reset();
	idx_recheck_deformer.reset();

	heap_proj_program.reset();
	heap_residual_program.reset();
	heap_recheck_program.reset();
	idx_proj_program.reset();
	idx_residual_program.reset();
	idx_recheck_program.reset();

	proj_cols_data.clear();
	proj_cols_validity.clear();
	residual_cols_data.clear();
	residual_cols_validity.clear();
	recheck_cols_data.clear();
	recheck_cols_validity.clear();
	deform_programs_built = false;
	runtime_filters_ready = false;
	n_active_runtime_filters = 0;
	runtime_filter_empty_shortcircuit = false;
	attno_map = nullptr;
	attno_map_len = 0;

	if (iscan != nullptr)
	{
		IndexScanDesc s = iscan;
		iscan = nullptr;
		yaap::postgres::InvokePgCleanupNoThrow([s]() { index_endscan(s); });
	}
	if (index_rel != nullptr)
	{
		Relation ir = index_rel;
		index_rel = nullptr;
		yaap::postgres::InvokePgCleanupNoThrow([ir]() { index_close(ir, AccessShareLock); });
	}
	if (heap_rel != nullptr)
	{
		Relation hr = heap_rel;
		heap_rel = nullptr;
		yaap::postgres::InvokePgCleanupNoThrow([hr]() { relation_close(hr, AccessShareLock); });
	}
	scan_keys.clear();
	if (key_mcxt != nullptr)
	{
		MemoryContext mc = key_mcxt;
		key_mcxt = nullptr;
		yaap::postgres::InvokePgCleanupNoThrow([mc]() { MemoryContextDelete(mc); });
	}
	heap_tupdesc = nullptr;
	index_tupdesc = nullptr;
}

uint32_t
ExecIndexScan::ComputeDesiredWorkers(const ExecCtx &ctx, BlockNumber total_blocks) const noexcept
{
	if (preserves_order_ || total_blocks == 0)
		return 1;
	const uint32_t max_avail = std::max<uint32_t>(1u, PipelineWorkerBudget(ctx));
	if (max_avail == 1)
		return 1;
	/* Avoid parallel B-tree coordination overhead on selective OLTP/point lookups,
	 * except when many partitions can be claimed atomically across workers. */
	const uint64_t rows_gate = std::max<uint64_t>(
		estimated_index_rows_,
		static_cast<uint64_t>(estimated_heap_pages_) * 32ull);
	if (rows_gate < 2048ull)
	{
		if (is_partitioned_ && n_partitions_ >= 4 && estimated_index_rows_ >= 256ull)
			return std::max<uint32_t>(1u, std::min<uint32_t>(max_avail, n_partitions_ / 2u));
		return 1;
	}
	const uint32_t want = static_cast<uint32_t>(
		std::min<uint64_t>(max_avail, std::max<uint64_t>(1ull, (rows_gate + 2047ull) / 2048ull)));
	return std::max<uint32_t>(1u, want);
}

void
ExecIndexScan::InitializeSharedSourceState(ExecCtx &ctx)
{
	dsa_pointer shared_payload_dp = DsaPointerIsValid(shared_payload_dp_)
		? shared_payload_dp_
		: LoadSharedPayloadFromDescriptor(this);
	if (DsaPointerIsValid(shared_payload_dp))
		return;

	Snapshot snap = GetActiveSnapshot();

	if (is_partitioned_)
	{
		const size_t alloc_size = (n_partitions_ == 0)
			? sizeof(IndexScanSharedPayload)
			: IndexScanPartitionStatesOffset() +
			  static_cast<size_t>(n_partitions_) * sizeof(IndexScanPartitionRuntimeState);
		shared_payload_dp = yaap::postgres::InvokePgKernelCall([&]() {
			return dsa_allocate0(ctx.dsa, alloc_size);
		});
		auto *payload = static_cast<IndexScanSharedPayload *>(
			dsa_get_address(ctx.dsa, shared_payload_dp));
		payload->pscan_dp = InvalidDsaPointer;
		pg_atomic_init_u64(&payload->heap_fetches, 0);
		pg_atomic_init_u32(&payload->next_partition, 0);
		payload->n_partitions = n_partitions_;
		payload->claim_partitions_atomically = 0;

		uint64_t total_blocks_u64 = 0;
		uint32_t non_empty_parts = 0;
		IndexScanPartitionRuntimeState *states = IndexScanPartitionStates(payload);
		if (n_partitions_ > 0 && partitions_ != nullptr && states != nullptr)
		{
			for (uint32_t i = 0; i < n_partitions_; ++i)
			{
				Relation leaf_rel = nullptr;
				BlockNumber nblocks = 0;
				yaap::postgres::InvokePgTryWithCleanup(
					[&]() {
						leaf_rel = relation_open(partitions_[i].relid, AccessShareLock);
						nblocks = RelationGetNumberOfBlocks(leaf_rel);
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
				states[i].nblocks = nblocks;
				states[i].pscan_dp = InvalidDsaPointer;
				if (nblocks > 0)
					++non_empty_parts;
				total_blocks_u64 += static_cast<uint64_t>(nblocks);
			}
		}

		payload->total_blocks = total_blocks_u64 > static_cast<uint64_t>(UINT32_MAX)
			? static_cast<BlockNumber>(UINT32_MAX)
			: static_cast<BlockNumber>(total_blocks_u64);
		payload->max_workers = ComputeDesiredWorkers(ctx, payload->total_blocks);

		const uint64_t avg_rows_per_part = (non_empty_parts > 0)
			? (estimated_index_rows_ / non_empty_parts)
			: estimated_index_rows_;
		const bool atomic_part_claim =
			!preserves_order_ &&
			payload->max_workers > 1 &&
			non_empty_parts >= payload->max_workers &&
			avg_rows_per_part < 4096ull;
		payload->claim_partitions_atomically = atomic_part_claim ? 1 : 0;

		if (!atomic_part_claim && payload->max_workers > 1 && n_partitions_ > 0 &&
		    partitions_ != nullptr && states != nullptr)
		{
			for (uint32_t i = 0; i < n_partitions_; ++i)
			{
				if (states[i].nblocks == 0)
					continue;
				Relation leaf_rel = nullptr;
				Relation leaf_idx = nullptr;
				yaap::postgres::InvokePgTryWithCleanup(
					[&]() {
						leaf_rel = relation_open(partitions_[i].relid, AccessShareLock);
						leaf_idx = index_open(partitions_[i].index_oid, AccessShareLock);
						if (leaf_idx->rd_indam != nullptr && leaf_idx->rd_indam->amcanparallel)
						{
							const Size pscan_len = index_parallelscan_estimate(
								leaf_idx,
								static_cast<int>(n_index_keys_),
								0,
								snap,
								/*instrument=*/false,
								/*parallel_aware=*/true,
								static_cast<int>(payload->max_workers));
							const dsa_pointer p_dp = dsa_allocate0(ctx.dsa, pscan_len);
							auto *pscan = static_cast<ParallelIndexScanDesc>(dsa_get_address(ctx.dsa, p_dp));
							index_parallelscan_initialize(
								leaf_rel,
								leaf_idx,
								snap,
								/*instrument=*/false,
								/*parallel_aware=*/true,
								static_cast<int>(payload->max_workers),
								nullptr,
								pscan);
							states[i].pscan_dp = p_dp;
						}
						else
						{
							payload->max_workers = 1;
						}
						index_close(leaf_idx, NoLock);
						leaf_idx = nullptr;
						relation_close(leaf_rel, NoLock);
						leaf_rel = nullptr;
					},
					[&]() {
						if (leaf_idx != nullptr)
						{
							index_close(leaf_idx, NoLock);
							leaf_idx = nullptr;
						}
						if (leaf_rel != nullptr)
						{
							relation_close(leaf_rel, NoLock);
							leaf_rel = nullptr;
						}
					});
				if (payload->max_workers == 1)
					break;
			}
		}

		StoreSharedPayloadOnDescriptor(this, shared_payload_dp);
		return;
	}

	Relation heap_rel = nullptr;
	Relation idx_rel = nullptr;
	BlockNumber total_blocks = 0;
	uint32_t max_workers = 1;
	dsa_pointer pscan_dp = InvalidDsaPointer;
	char *unpopulated_relname = nullptr;
	yaap::postgres::InvokePgTryWithCleanup(
		[&]() {
			heap_rel = relation_open(relid_, AccessShareLock);
			if (heap_rel->rd_rel != nullptr && heap_rel->rd_rel->relkind == RELKIND_MATVIEW &&
			    !RelationIsPopulated(heap_rel))
			{
				unpopulated_relname = pstrdup(RelationGetRelationName(heap_rel));
				relation_close(heap_rel, AccessShareLock);
				heap_rel = nullptr;
				return;
			}
			total_blocks = RelationGetNumberOfBlocks(heap_rel);
			idx_rel = index_open(index_oid_, AccessShareLock);

			max_workers = ComputeDesiredWorkers(ctx, total_blocks);
			if (max_workers > 1 && (idx_rel->rd_indam == nullptr || !idx_rel->rd_indam->amcanparallel))
				max_workers = 1;

			if (max_workers > 1 && total_blocks > 0)
			{
				const Size pscan_len = index_parallelscan_estimate(
					idx_rel,
					static_cast<int>(n_index_keys_),
					0,
					snap,
					/*instrument=*/false,
					/*parallel_aware=*/true,
					static_cast<int>(max_workers));
				pscan_dp = dsa_allocate0(ctx.dsa, pscan_len);
				auto *pscan = static_cast<ParallelIndexScanDesc>(dsa_get_address(ctx.dsa, pscan_dp));
				index_parallelscan_initialize(
					heap_rel,
					idx_rel,
					snap,
					/*instrument=*/false,
					/*parallel_aware=*/true,
					static_cast<int>(max_workers),
					nullptr,
					pscan);
			}

			index_close(idx_rel, AccessShareLock);
			idx_rel = nullptr;
			relation_close(heap_rel, AccessShareLock);
			heap_rel = nullptr;
		},
		[&]() {
			if (idx_rel != nullptr)
			{
				index_close(idx_rel, AccessShareLock);
				idx_rel = nullptr;
			}
			if (heap_rel != nullptr)
			{
				relation_close(heap_rel, AccessShareLock);
				heap_rel = nullptr;
			}
		});
	if (unpopulated_relname != nullptr)
	{
		YAAP_ERROR_CODE_HINT(ERRCODE_OBJECT_NOT_IN_PREREQUISITE_STATE,
		                     "Use the REFRESH MATERIALIZED VIEW command.",
		                     "materialized view \"%s\" has not been populated", unpopulated_relname);
	}
	shared_payload_dp = yaap::postgres::InvokePgKernelCall([&]() {
		return dsa_allocate0(ctx.dsa, sizeof(IndexScanSharedPayload));
	});
	auto *payload = static_cast<IndexScanSharedPayload *>(
		dsa_get_address(ctx.dsa, shared_payload_dp));
	payload->pscan_dp = pscan_dp;
	pg_atomic_init_u64(&payload->heap_fetches, 0);
	pg_atomic_init_u32(&payload->next_partition, 0);
	payload->total_blocks = total_blocks;
	payload->n_partitions = 0;
	payload->max_workers = max_workers;
	payload->claim_partitions_atomically = 0;
	StoreSharedPayloadOnDescriptor(this, shared_payload_dp);
}

std::unique_ptr<GlobalSourceState>
ExecIndexScan::GetGlobalSourceState(ExecCtx &ctx)
{
	auto state = MakePgUnique<IndexScanGlobalState>(ctx.mcxt);
	state->dsa = ctx.dsa;
	state->shared_payload_dp = DsaPointerIsValid(shared_payload_dp_)
		? shared_payload_dp_
		: LoadSharedPayloadFromDescriptor(this);
	state->shared = ResolveIndexScanPayload(ctx, state->shared_payload_dp);
	if (state->shared == nullptr)
		YAAP_ERROR("pg_yaap: index scan shared payload not initialized");
	state->max_threads = std::max<uint32>(1u, state->shared->max_workers);
	return state;
}

void
ExecIndexScan::OpenScanRelationPair(IndexScanLocalState &local,
                                    IndexScanGlobalState &global,
                                    ExecCtx &ctx,
                                    Oid heap_oid,
                                    Oid idx_oid,
                                    dsa_pointer pscan_dp,
                                    const int16_t *attno_map,
                                    uint16_t attno_map_len) const
{
	MemoryContext parent_mcxt = ctx.mcxt != nullptr ? ctx.mcxt : CurrentMemoryContext;
	Snapshot snap = nullptr;
	yaap::postgres::InvokePgKernelCall([&]() {
		local.key_mcxt = AllocSetContextCreate(
			parent_mcxt,
			"pg_yaap index scan keys",
			ALLOCSET_DEFAULT_SIZES);

		snap = GetActiveSnapshot();
		local.heap_rel = relation_open(heap_oid, AccessShareLock);
		local.index_rel = index_open(idx_oid, AccessShareLock);
		local.heap_tupdesc = RelationGetDescr(local.heap_rel);
		local.index_tupdesc = RelationGetDescr(local.index_rel);
		local.attno_map = attno_map;
		local.attno_map_len = attno_map_len;
		local.check_serializable =
			CheckForSerializableConflictOutNeeded(local.heap_rel, snap);
	});

	scan_detail::MaterializeIndexScanKeys(
		plan_image_base_,
		plan_image_bytes_,
		index_keys_,
		n_index_keys_,
		ctx,
		local.key_mcxt,
		local.scan_keys);

	const int nkeys = static_cast<int>(local.scan_keys.size());
	yaap::postgres::InvokePgKernelCall([&]() {
		if (DsaPointerIsValid(pscan_dp) && global.dsa != nullptr)
		{
			auto *pscan = static_cast<ParallelIndexScanDesc>(
				dsa_get_address(global.dsa, pscan_dp));
			local.iscan = index_beginscan_parallel(
				local.heap_rel,
				local.index_rel,
				nullptr,
				nkeys,
				0,
				pscan);
		}
		else
		{
			local.iscan = index_beginscan(
				local.heap_rel,
				local.index_rel,
				snap,
				nullptr,
				nkeys,
				0);
		}

		if (is_index_only_)
			local.iscan->xs_want_itup = true;

		index_rescan(local.iscan,
		             nkeys > 0 ? local.scan_keys.data() : nullptr,
		             nkeys,
		             nullptr,
		             0);
	});

	local.deform_programs_built = false;
	local.exhausted = false;
}

bool
ExecIndexScan::OpenNextPartition(IndexScanLocalState &local,
                                 IndexScanGlobalState &global,
                                 ExecCtx &ctx) const
{
	if (PipelineCancelRequested(ctx) || global.shared == nullptr ||
	    n_partitions_ == 0 || partitions_ == nullptr)
	{
		local.exhausted = true;
		return false;
	}

	const IndexScanPartitionRuntimeState *states = IndexScanPartitionStates(global.shared);
	if (states == nullptr)
	{
		local.exhausted = true;
		return false;
	}

	for (;;)
	{
		const uint32_t idx = (global.shared->claim_partitions_atomically != 0)
			? pg_atomic_fetch_add_u32(&global.shared->next_partition, 1)
			: local.next_partition_idx++;
		if (idx >= n_partitions_)
			break;
		if (states[idx].nblocks == 0)
			continue;

		const int16_t *amap =
			(partitions_[idx].n_attno_map > 0 && partitions_[idx].attno_map_byte_delta > 0)
				? reinterpret_cast<const int16_t *>(
					reinterpret_cast<const uint8_t *>(&partitions_[idx]) +
					partitions_[idx].attno_map_byte_delta)
				: nullptr;
		OpenScanRelationPair(local,
		                     global,
		                     ctx,
		                     partitions_[idx].relid,
		                     partitions_[idx].index_oid,
		                     states[idx].pscan_dp,
		                     amap,
		                     partitions_[idx].n_attno_map);
		return true;
	}

	local.exhausted = true;
	return false;
}

std::unique_ptr<LocalSourceState>
ExecIndexScan::GetLocalSourceState(ExecCtx &ctx, GlobalSourceState &gstate)
{
	auto &global = static_cast<IndexScanGlobalState &>(gstate);
	auto local = MakePgUnique<IndexScanLocalState>(ctx.mcxt, ctx.mcxt);

	/* Fast-path short-circuit before opening relations/indexes if an upstream
	 * HashJoin Runtime Filter proved its build side is empty. */
	if (!is_index_only_ && global.dsa != nullptr)
	{
		for (uint8_t rfi = 0; rfi < n_runtime_filters_ && rfi < MAX_SEQ_SCAN_RUNTIME_FILTERS; ++rfi)
		{
			if (!DsaPointerIsValid(runtime_filters_[rfi].filter_dp))
				continue;
			const auto *rf = static_cast<const HashJoinRuntimeFilter *>(
				dsa_get_address(global.dsa, runtime_filters_[rfi].filter_dp));
			if (rf != nullptr &&
			    pg_atomic_read_u32(const_cast<pg_atomic_uint32 *>(&rf->ready)) != 0 &&
			    rf->empty_build != 0)
			{
				local->exhausted = true;
				return std::unique_ptr<LocalSourceState>(std::move(local));
			}
		}
	}

	if (is_partitioned_)
	{
		if (global.shared == nullptr || global.shared->total_blocks == 0 || n_partitions_ == 0)
			local->exhausted = true;
		else
			OpenNextPartition(*local, global, ctx);
		return std::unique_ptr<LocalSourceState>(std::move(local));
	}

	if (global.shared == nullptr || global.shared->total_blocks == 0)
	{
		local->exhausted = true;
		return std::unique_ptr<LocalSourceState>(std::move(local));
	}

	OpenScanRelationPair(*local,
	                     global,
	                     ctx,
	                     relid_,
	                     index_oid_,
	                     global.shared->pscan_dp,
	                     nullptr,
	                     0);
	return std::unique_ptr<LocalSourceState>(std::move(local));
}

SourceResultType
ExecIndexScan::GetDataHeapIndexScan(ExecCtx &ctx,
                                    PipelineChunk &out,
                                    IndexScanGlobalState &global,
                                    IndexScanLocalState &local) const
{
	const SchemaDescriptor *out_schema = output_schema_;
	MemoryContext parent_mcxt = ctx.mcxt != nullptr ? ctx.mcxt : CurrentMemoryContext;
	const ScanDirection scan_dir = is_backward_ ? BackwardScanDirection : ForwardScanDirection;

	for (;;)
	{
		if (local.exhausted || global.shared == nullptr)
			return SourceResultType::FINISHED;

		if (!local.runtime_filters_ready)
		{
			scan_detail::BindActiveRuntimeFilters(
				global.dsa,
				runtime_filters_,
				n_runtime_filters_,
				local.heap_tupdesc,
				local.attno_map,
				local.attno_map_len,
				local.active_runtime_filters,
				local.n_active_runtime_filters,
				local.runtime_filter_empty_shortcircuit);
			local.runtime_filters_ready = true;
		}
		if (local.runtime_filter_empty_shortcircuit)
		{
			local.ResetPartitionState();
			local.exhausted = true;
			return SourceResultType::FINISHED;
		}

		if (!local.deform_programs_built)
		{
			const bool has_residual_tape = !residual_filter_program_.Empty();
			const bool has_recheck_tape = !recheck_filter_program_.Empty();

			if (out_schema->n_columns > 0 &&
			    scan_detail::BuildHeapProjDeformProgram(
			        out_schema, local.attno_map, local.attno_map_len, local.heap_proj_program))
			{
				local.proj_cols_data.assign(out_schema->n_columns, nullptr);
				local.proj_cols_validity.assign(out_schema->n_columns, nullptr);
				local.heap_proj_deformer = MakePgUnique<DataChunkDeformer>(
					parent_mcxt, parent_mcxt, local.heap_tupdesc, &local.heap_proj_program);
				scan_detail::TryAttachScanJitDeformer(
					ctx,
					estimated_heap_pages_,
					local.heap_tupdesc,
					local.heap_proj_program,
					*local.heap_proj_deformer,
					local.proj_jit_func,
					local.proj_jit_batch_func,
					local.proj_jit_context,
					"IndexScan projection");
			}

			if (has_residual_tape || has_recheck_tape)
			{
				if (local.filter_chunk == nullptr)
				{
					local.filter_chunk = MakePgDataChunk<PIPELINE_DEFAULT_CHUNK_SIZE>(parent_mcxt);
				}
			}

			if (has_residual_tape)
			{
				if (!local.residual_eval.initialized)
					local.residual_eval.Init(parent_mcxt, residual_filter_program_);
				if (n_residual_filter_inputs_ > 0)
				{
					if (!scan_detail::BuildHeapFilterDeformProgram(
							residual_filter_inputs_,
							n_residual_filter_inputs_,
							local.heap_tupdesc,
							local.attno_map,
							local.attno_map_len,
							local.heap_residual_program))
						YAAP_ERROR("pg_yaap: failed to build IndexScan residual deformer");
					local.heap_residual_deformer = MakePgUnique<DataChunkDeformer>(
						parent_mcxt, parent_mcxt, local.heap_tupdesc, &local.heap_residual_program);
					scan_detail::TryAttachScanJitDeformer(
						ctx,
						estimated_heap_pages_,
						local.heap_tupdesc,
						local.heap_residual_program,
						*local.heap_residual_deformer,
						local.residual_jit_func,
						local.residual_jit_batch_func,
						local.residual_jit_context,
						"IndexScan residual");
				}
			}

			if (has_recheck_tape)
			{
				if (!local.recheck_eval.initialized)
					local.recheck_eval.Init(parent_mcxt, recheck_filter_program_);
				if (n_recheck_filter_inputs_ > 0)
				{
					if (!scan_detail::BuildHeapFilterDeformProgram(
							recheck_filter_inputs_,
							n_recheck_filter_inputs_,
							local.heap_tupdesc,
							local.attno_map,
							local.attno_map_len,
							local.heap_recheck_program))
						YAAP_ERROR("pg_yaap: failed to build IndexScan recheck deformer");
					local.heap_recheck_deformer = MakePgUnique<DataChunkDeformer>(
						parent_mcxt, parent_mcxt, local.heap_tupdesc, &local.heap_recheck_program);
				}
			}

			local.deform_programs_built = true;
		}

		if (out.count == 0)
			ResetDeformDecimalSpecial(out, local.heap_proj_program, local.heap_proj_program);

		const bool has_residual =
			!residual_filter_program_.Empty() &&
			local.residual_eval.initialized &&
			local.filter_chunk != nullptr &&
			(n_residual_filter_inputs_ == 0 || local.heap_residual_deformer != nullptr);
		const bool has_recheck =
			!recheck_filter_program_.Empty() &&
			local.recheck_eval.initialized &&
			local.filter_chunk != nullptr &&
			(n_recheck_filter_inputs_ == 0 || local.heap_recheck_deformer != nullptr);

		DeformBindings proj_bindings;
		scan_detail::BindProjDeformChunk(
			out_schema, local.proj_cols_data, local.proj_cols_validity, out, proj_bindings);

		const bool zero_col_output =
			(out_schema->n_columns == 0 || local.heap_proj_deformer == nullptr);

		/* Candidate headers residing on the currently pinned `local.cached_heap_buf`.
		 * Always flushed before unpinning or switching `cached_heap_buf`. */
		HeapTupleHeader cand_hdrs[PIPELINE_DEFAULT_CHUNK_SIZE];
		OffsetNumber cand_offs[PIPELINE_DEFAULT_CHUNK_SIZE];
		uint16_t cand_n = 0;
		bool cand_recheck = false;

		auto flush_candidates = [&]() {
			if (cand_n == 0)
				return;
			if (local.n_active_runtime_filters > 0)
			{
				Assert(BufferIsValid(local.cached_heap_buf));
				cand_n = scan_detail::FilterHeapCandidatesByRuntimeFilters(
					cand_hdrs,
					cand_offs,
					cand_n,
					BufferGetPage(local.cached_heap_buf),
					local.cached_heap_blk,
					RelationGetRelid(local.heap_rel),
					local.heap_tupdesc,
					local.active_runtime_filters,
					local.n_active_runtime_filters);
				if (cand_n == 0)
					return;
			}
			const bool batch_has_filter = cand_recheck ? has_recheck : has_residual;
			if (!batch_has_filter)
			{
				if (zero_col_output)
				{
					out.count = static_cast<uint16_t>(out.count + cand_n);
				}
				else
				{
					const uint16_t base_row = out.count;
					local.heap_proj_deformer->deform_tuple_headers_batch(
						cand_hdrs, cand_n, base_row, proj_bindings);
					out.count = static_cast<uint16_t>(base_row + cand_n);
				}
			}
			else
			{
				const DeformProgram &fprog = cand_recheck
					? local.heap_recheck_program
					: local.heap_residual_program;
				DataChunkDeformer *fdeformer = cand_recheck
					? local.heap_recheck_deformer.get()
					: local.heap_residual_deformer.get();
				const uint16_t n_finputs = cand_recheck
					? n_recheck_filter_inputs_
					: n_residual_filter_inputs_;
				ExprEvalScratchState &feval = cand_recheck
					? local.recheck_eval
					: local.residual_eval;

				local.filter_chunk->reset_lightweight();
				ResetDeformDecimalSpecial(*local.filter_chunk, fprog, fprog);
				if (n_finputs > 0 && fdeformer != nullptr)
				{
					DeformBindings live_fbindings;
					scan_detail::BindFilterDeformChunk(
						cand_recheck ? recheck_filter_inputs_ : residual_filter_inputs_,
						n_finputs,
						cand_recheck ? local.recheck_cols_data : local.residual_cols_data,
						cand_recheck ? local.recheck_cols_validity : local.residual_cols_validity,
						*local.filter_chunk,
						live_fbindings);
					fdeformer->deform_tuple_headers_batch(cand_hdrs, cand_n, 0, live_fbindings);
				}
				else
				{
					local.filter_chunk->has_selection = false;
				}
				local.filter_chunk->count = cand_n;

				uint16_t surviving_ids[PIPELINE_DEFAULT_CHUNK_SIZE];
				const uint16_t surviving_n = EvalExprProgramSelect(
					ctx, *local.filter_chunk, feval, surviving_ids);
				if (surviving_n > 0)
				{
					if (zero_col_output)
					{
						out.count = static_cast<uint16_t>(out.count + surviving_n);
					}
					else
					{
						HeapTupleHeader surv_hdrs[PIPELINE_DEFAULT_CHUNK_SIZE];
						for (uint16_t s = 0; s < surviving_n; ++s)
							surv_hdrs[s] = cand_hdrs[surviving_ids[s]];
						const uint16_t base_row = out.count;
						local.heap_proj_deformer->deform_tuple_headers_batch(
							surv_hdrs, surviving_n, base_row, proj_bindings);
						out.count = static_cast<uint16_t>(base_row + surviving_n);
					}
				}
			}
			cand_n = 0;
		};

		Snapshot snap = local.iscan->xs_snapshot;
		uint32_t tuple_checks = 0;
		bool partition_eof = false;

		while (out.count + cand_n < PIPELINE_DEFAULT_CHUNK_SIZE && !out.string_budget_reached())
		{
			if (PipelineCancelRequestedEvery(ctx, tuple_checks++, 31u))
				break;

			ItemPointer tid = yaap::postgres::InvokePgKernelCall([&]() {
				return index_getnext_tid(local.iscan, scan_dir);
			});
			if (tid == nullptr)
			{
				flush_candidates();
				if (is_partitioned_)
					partition_eof = true;
				else
					local.exhausted = true;
				break;
			}

			const BlockNumber blkno = ItemPointerGetBlockNumber(tid);
			const bool tup_recheck = local.iscan->xs_recheck;
			if (cand_n > 0 && (blkno != local.cached_heap_blk || tup_recheck != cand_recheck))
				flush_candidates();

			ItemPointerData hot_tid = *tid;
			HeapTupleData heap_tuple;
			bool all_dead = false;
			bool found = false;
			volatile bool content_locked = false;
			yaap::postgres::InvokePgTryWithCleanup(
				[&]() {
					if (!BufferIsValid(local.cached_heap_buf) || local.cached_heap_blk != blkno)
					{
						Buffer old_buf = local.cached_heap_buf;
						local.cached_heap_buf = InvalidBuffer;
						local.cached_heap_blk = InvalidBlockNumber;
						local.cached_heap_buf = ReleaseAndReadBuffer(
							old_buf, local.heap_rel, blkno);
						local.cached_heap_blk = blkno;
					}
					LockBuffer(local.cached_heap_buf, BUFFER_LOCK_SHARE);
					content_locked = true;
					found = heap_hot_search_buffer(
						&hot_tid, local.heap_rel, local.cached_heap_buf, snap, &heap_tuple, &all_dead, true);
					LockBuffer(local.cached_heap_buf, BUFFER_LOCK_UNLOCK);
					content_locked = false;
				},
				[&]() {
					if (content_locked && BufferIsValid(local.cached_heap_buf))
					{
						LockBuffer(local.cached_heap_buf, BUFFER_LOCK_UNLOCK);
						content_locked = false;
					}
				});

			if (!found)
			{
				if (all_dead)
					local.iscan->kill_prior_tuple = true;
				continue;
			}

			HeapTupleHeader hdr = heap_tuple.t_data;
			const OffsetNumber hot_off = ItemPointerGetOffsetNumber(&hot_tid);
			const bool has_ext = (hdr->t_infomask & HEAP_HASEXTERNAL) != 0;
			if (__builtin_expect(has_ext, 0))
			{
				flush_candidates();
				cand_recheck = tup_recheck;
				cand_hdrs[0] = hdr;
				cand_offs[0] = hot_off;
				cand_n = 1;
				flush_candidates();
				continue;
			}

			cand_recheck = tup_recheck;
			cand_hdrs[cand_n] = hdr;
			cand_offs[cand_n] = hot_off;
			++cand_n;
			if (out.count + cand_n >= PIPELINE_DEFAULT_CHUNK_SIZE)
				flush_candidates();
		}

		flush_candidates();
		/* Never hold a heap buffer pin across operator yield boundaries. */
		local.ReleaseCachedHeapBuffer();

		if (partition_eof)
		{
			local.ResetPartitionState();
			OpenNextPartition(local, global, ctx);
			if (out.count > 0)
				return SourceResultType::HAVE_MORE_OUTPUT;
			if (!local.exhausted)
			{
				out.reset_lightweight();
				continue;
			}
			return SourceResultType::FINISHED;
		}

		if (out.count > 0)
			return SourceResultType::HAVE_MORE_OUTPUT;
		if (local.exhausted || PipelineCancelRequested(ctx))
			return SourceResultType::FINISHED;
	}
}

SourceResultType
ExecIndexScan::GetDataIndexOnlyScan(ExecCtx &ctx,
                                    PipelineChunk &out,
                                    IndexScanGlobalState &global,
                                    IndexScanLocalState &local) const
{
	const SchemaDescriptor *out_schema = output_schema_;
	MemoryContext parent_mcxt = ctx.mcxt != nullptr ? ctx.mcxt : CurrentMemoryContext;
	const ScanDirection scan_dir = is_backward_ ? BackwardScanDirection : ForwardScanDirection;

	for (;;)
	{
		if (local.exhausted || global.shared == nullptr)
			return SourceResultType::FINISHED;

		if (!local.deform_programs_built)
		{
			const bool has_residual_tape = !residual_filter_program_.Empty();
			const bool has_recheck_tape = !recheck_filter_program_.Empty();

			if (out_schema->n_columns > 0)
			{
				if (!scan_detail::BuildIndexOnlyProjDeformProgram(
						out_schema, index_only_cols_, n_index_only_cols_, local.idx_proj_program))
					YAAP_ERROR("pg_yaap: failed to build IndexOnlyScan projection deformer");
				local.proj_cols_data.assign(out_schema->n_columns, nullptr);
				local.proj_cols_validity.assign(out_schema->n_columns, nullptr);
				local.idx_proj_deformer = MakePgUnique<DataChunkDeformer>(
					parent_mcxt, parent_mcxt, local.index_tupdesc, &local.idx_proj_program);
				if (ctx.control != nullptr)
					pg_atomic_fetch_add_u32(&ctx.control->generic_deform_count, 1);
			}

			if ((has_residual_tape || has_recheck_tape) && local.filter_chunk == nullptr)
				local.filter_chunk = MakePgDataChunk<PIPELINE_DEFAULT_CHUNK_SIZE>(parent_mcxt);

			if (has_residual_tape)
			{
				if (!local.residual_eval.initialized)
					local.residual_eval.Init(parent_mcxt, residual_filter_program_);
				if (n_residual_filter_inputs_ > 0)
				{
					if (!scan_detail::BuildIndexOnlyFilterDeformProgram(
							residual_filter_inputs_,
							n_residual_filter_inputs_,
							local.heap_tupdesc,
							local.attno_map,
							local.attno_map_len,
							index_only_cols_,
							n_index_only_cols_,
							local.idx_residual_program))
						YAAP_ERROR("pg_yaap: failed to build IndexOnlyScan residual deformer");
					local.idx_residual_deformer = MakePgUnique<DataChunkDeformer>(
						parent_mcxt, parent_mcxt, local.index_tupdesc, &local.idx_residual_program);
					if (ctx.control != nullptr)
						pg_atomic_fetch_add_u32(&ctx.control->generic_deform_count, 1);
				}
			}

			if (has_recheck_tape)
			{
				if (!local.recheck_eval.initialized)
					local.recheck_eval.Init(parent_mcxt, recheck_filter_program_);
				if (n_recheck_filter_inputs_ > 0)
				{
					if (scan_detail::BuildIndexOnlyFilterDeformProgram(
							recheck_filter_inputs_,
							n_recheck_filter_inputs_,
							local.heap_tupdesc,
							local.attno_map,
							local.attno_map_len,
							index_only_cols_,
							n_index_only_cols_,
							local.idx_recheck_program))
					{
						local.idx_recheck_deformer = MakePgUnique<DataChunkDeformer>(
							parent_mcxt, parent_mcxt, local.index_tupdesc, &local.idx_recheck_program);
					}
				}
			}

			local.deform_programs_built = true;
		}

		if (out.count == 0)
			ResetDeformDecimalSpecial(out, local.idx_proj_program, local.idx_proj_program);

		const bool has_residual =
			!residual_filter_program_.Empty() &&
			local.residual_eval.initialized &&
			local.filter_chunk != nullptr &&
			(n_residual_filter_inputs_ == 0 || local.idx_residual_deformer != nullptr);
		const bool has_recheck =
			!recheck_filter_program_.Empty() &&
			local.recheck_eval.initialized &&
			local.filter_chunk != nullptr &&
			(n_recheck_filter_inputs_ == 0 || local.idx_recheck_deformer != nullptr);

		DeformBindings proj_bindings;
		scan_detail::BindProjDeformChunk(
			out_schema, local.proj_cols_data, local.proj_cols_validity, out, proj_bindings);

		const bool zero_col_output =
			(out_schema->n_columns == 0 || local.idx_proj_deformer == nullptr);

		static constexpr size_t kStagingArenaBytes = 64u * 1024u;
		if ((has_residual || has_recheck) && local.itup_staging_buf.size() < kStagingArenaBytes)
			local.itup_staging_buf.resize(kStagingArenaBytes);

		const IndexTupleData *staged_itups[PIPELINE_DEFAULT_CHUNK_SIZE];
		uint16_t staged_n = 0;
		size_t staged_bytes_used = 0;
		bool staged_recheck = false;

		auto flush_staged_itups = [&]() {
			if (staged_n == 0)
				return;
			const bool use_recheck = staged_recheck && has_recheck;
			const DeformProgram &fprog = use_recheck
				? local.idx_recheck_program
				: local.idx_residual_program;
			DataChunkDeformer *fdeformer = use_recheck
				? local.idx_recheck_deformer.get()
				: local.idx_residual_deformer.get();
			const uint16_t n_finputs = use_recheck
				? n_recheck_filter_inputs_
				: n_residual_filter_inputs_;
			const FilterInputDesc *finputs = use_recheck
				? recheck_filter_inputs_
				: residual_filter_inputs_;
			auto &fcols_data = use_recheck ? local.recheck_cols_data : local.residual_cols_data;
			auto &fcols_val = use_recheck ? local.recheck_cols_validity : local.residual_cols_validity;
			ExprEvalScratchState &feval = use_recheck ? local.recheck_eval : local.residual_eval;

			local.filter_chunk->reset_lightweight();
			ResetDeformDecimalSpecial(*local.filter_chunk, fprog, fprog);
			if (n_finputs > 0 && fdeformer != nullptr)
			{
				DeformBindings live_fbindings;
				scan_detail::BindFilterDeformChunk(
					finputs,
					n_finputs,
					fcols_data,
					fcols_val,
					*local.filter_chunk,
					live_fbindings);
				fdeformer->deform_index_tuples_batch(
					staged_itups, staged_n, 0, live_fbindings);
			}
			else
			{
				local.filter_chunk->has_selection = false;
			}
			local.filter_chunk->count = staged_n;

			uint16_t surviving_ids[PIPELINE_DEFAULT_CHUNK_SIZE];
			const uint16_t surviving_n = EvalExprProgramSelect(
				ctx, *local.filter_chunk, feval, surviving_ids);
			if (surviving_n > 0)
			{
				if (zero_col_output)
				{
					out.count = static_cast<uint16_t>(out.count + surviving_n);
				}
				else
				{
					const IndexTupleData *surv_itups[PIPELINE_DEFAULT_CHUNK_SIZE];
					for (uint16_t s = 0; s < surviving_n; ++s)
						surv_itups[s] = staged_itups[surviving_ids[s]];
					const uint16_t base_row = out.count;
					local.idx_proj_deformer->deform_index_tuples_batch(
						surv_itups, surviving_n, base_row, proj_bindings);
					out.count = static_cast<uint16_t>(base_row + surviving_n);
				}
			}
			staged_n = 0;
			staged_bytes_used = 0;
		};

		Snapshot snap = local.iscan->xs_snapshot;
		uint32_t tuple_checks = 0;
		uint64_t local_heap_fetches = 0;
		bool partition_eof = false;

		while (out.count + staged_n < PIPELINE_DEFAULT_CHUNK_SIZE && !out.string_budget_reached())
		{
			if (PipelineCancelRequestedEvery(ctx, tuple_checks++, 31u))
				break;

			ItemPointer tid = yaap::postgres::InvokePgKernelCall([&]() {
				return index_getnext_tid(local.iscan, scan_dir);
			});
			if (tid == nullptr)
			{
				flush_staged_itups();
				if (is_partitioned_)
					partition_eof = true;
				else
					local.exhausted = true;
				break;
			}

			const BlockNumber blkno = ItemPointerGetBlockNumber(tid);
			bool tuple_from_heap = false;
			const bool vm_visible = yaap::postgres::InvokePgKernelCall([&]() {
				return VM_ALL_VISIBLE(local.heap_rel, blkno, &local.vmbuf);
			});
			if (!vm_visible)
			{
				++local_heap_fetches;
				ItemPointerData hot_tid = *tid;
				HeapTupleData heap_tuple;
				bool all_dead = false;
				bool found = false;
				volatile bool content_locked = false;
				yaap::postgres::InvokePgTryWithCleanup(
					[&]() {
						if (!BufferIsValid(local.cached_heap_buf) || local.cached_heap_blk != blkno)
						{
							Buffer old_buf = local.cached_heap_buf;
							local.cached_heap_buf = InvalidBuffer;
							local.cached_heap_blk = InvalidBlockNumber;
							local.cached_heap_buf = ReleaseAndReadBuffer(
								old_buf, local.heap_rel, blkno);
							local.cached_heap_blk = blkno;
						}
						LockBuffer(local.cached_heap_buf, BUFFER_LOCK_SHARE);
						content_locked = true;
						found = heap_hot_search_buffer(
							&hot_tid, local.heap_rel, local.cached_heap_buf, snap, &heap_tuple, &all_dead, true);
						LockBuffer(local.cached_heap_buf, BUFFER_LOCK_UNLOCK);
						content_locked = false;
					},
					[&]() {
						if (content_locked && BufferIsValid(local.cached_heap_buf))
						{
							LockBuffer(local.cached_heap_buf, BUFFER_LOCK_UNLOCK);
							content_locked = false;
						}
					});
				if (!found)
				{
					if (all_dead)
						local.iscan->kill_prior_tuple = true;
					continue;
				}
				tuple_from_heap = true;
			}

			if (!tuple_from_heap && local.check_serializable)
			{
				yaap::postgres::InvokePgKernelCall([&]() {
					PredicateLockPage(local.heap_rel, blkno, snap);
				});
			}

			const IndexTupleData *itup = local.iscan->xs_itup;
			if (itup == nullptr)
				YAAP_ERROR("pg_yaap: index-only scan returned null xs_itup");

			const bool tup_recheck = local.iscan->xs_recheck;
			if (tup_recheck && !has_recheck)
				YAAP_ERROR("pg_yaap: index-only scan requested xs_recheck without a recheck filter");

			if (!has_residual && !tup_recheck)
			{
				if (staged_n > 0)
					flush_staged_itups();
				if (!zero_col_output)
					local.idx_proj_deformer->deform_index_tuple(itup, out.count, proj_bindings);
				++out.count;
			}
			else
			{
				if (staged_n > 0 && staged_recheck != tup_recheck)
					flush_staged_itups();
				if (staged_n == 0)
					staged_recheck = tup_recheck;
				const size_t tsize = IndexTupleSize(itup);
				const size_t aligned_off = (staged_bytes_used + 7u) & ~static_cast<size_t>(7u);
				if (aligned_off + tsize > local.itup_staging_buf.size())
				{
					flush_staged_itups();
					staged_recheck = tup_recheck;
					if (tsize > local.itup_staging_buf.size())
						local.itup_staging_buf.resize(std::max(tsize + 8u, kStagingArenaBytes));
				}
				const size_t write_off = (staged_bytes_used + 7u) & ~static_cast<size_t>(7u);
				uint8_t *dst = local.itup_staging_buf.data() + write_off;
				std::memcpy(dst, itup, tsize);
				staged_itups[staged_n++] = reinterpret_cast<const IndexTupleData *>(dst);
				staged_bytes_used = write_off + tsize;

				if (out.count + staged_n >= PIPELINE_DEFAULT_CHUNK_SIZE)
					flush_staged_itups();
			}
		}

		if (local_heap_fetches > 0)
			pg_atomic_fetch_add_u64(&global.shared->heap_fetches, local_heap_fetches);

		flush_staged_itups();
		local.ReleaseCachedHeapBuffer();

		if (partition_eof)
		{
			local.ResetPartitionState();
			OpenNextPartition(local, global, ctx);
			if (out.count > 0)
				return SourceResultType::HAVE_MORE_OUTPUT;
			if (!local.exhausted)
			{
				out.reset_lightweight();
				continue;
			}
			return SourceResultType::FINISHED;
		}

		if (out.count > 0)
			return SourceResultType::HAVE_MORE_OUTPUT;
		if (local.exhausted || PipelineCancelRequested(ctx))
			return SourceResultType::FINISHED;
	}
}

SourceResultType
ExecIndexScan::GetData(ExecCtx &ctx, PipelineChunk &out, OperatorSourceInput &input)
{
	auto &global = static_cast<IndexScanGlobalState &>(input.global_state);
	auto &local = static_cast<IndexScanLocalState &>(input.local_state);

	out.reset_lightweight();
	if (output_schema_ == nullptr)
		YAAP_ERROR("pg_yaap: ExecIndexScan output_schema not bound");

	if (is_index_only_)
		return GetDataIndexOnlyScan(ctx, out, global, local);
	return GetDataHeapIndexScan(ctx, out, global, local);
}

void
ExecIndexScan::ReleaseAtQueryEnd(ExecCtx &ctx)
{
	if (ctx.dsa == nullptr)
		return;
	const dsa_pointer dp = DsaPointerIsValid(shared_payload_dp_)
		? shared_payload_dp_
		: LoadSharedPayloadFromDescriptor(this);
	IndexScanSharedPayload *payload = ResolveIndexScanPayload(ctx, dp);
	if (payload == nullptr)
		return;

	if (is_partitioned_)
	{
		IndexScanPartitionRuntimeState *states = IndexScanPartitionStates(payload);
		if (states != nullptr)
		{
			for (uint32_t i = 0; i < payload->n_partitions; ++i)
			{
				if (DsaPointerIsValid(states[i].pscan_dp))
				{
					const dsa_pointer p_dp = states[i].pscan_dp;
					states[i].pscan_dp = InvalidDsaPointer;
					yaap::postgres::InvokePgCleanupNoThrow([&]() { dsa_free(ctx.dsa, p_dp); });
				}
			}
		}
	}
	else if (DsaPointerIsValid(payload->pscan_dp))
	{
		const dsa_pointer p_dp = payload->pscan_dp;
		payload->pscan_dp = InvalidDsaPointer;
		yaap::postgres::InvokePgCleanupNoThrow([&]() { dsa_free(ctx.dsa, p_dp); });
	}
}

int
ExecIndexScan::MaxThreads(ExecCtx &ctx) const
{
	if (preserves_order_)
		return 1;
	const dsa_pointer dp = DsaPointerIsValid(shared_payload_dp_)
		? shared_payload_dp_
		: LoadSharedPayloadFromDescriptor(this);
	const IndexScanSharedPayload *shared = ResolveIndexScanPayload(ctx, dp);
	if (shared != nullptr && shared->max_workers > 0)
		return static_cast<int>(shared->max_workers);
	return 1;
}

}  // namespace pg_yaap::pipeline
