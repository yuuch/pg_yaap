#include "operators/scan/exec_bitmap_heap_scan.hpp"

extern "C" {
#include "access/genam.h"
#include "access/heapam.h"
#include "access/htup_details.h"
#include "access/tableam.h"
#include "miscadmin.h"
#include "storage/bufmgr.h"
#include "storage/predicate.h"
#include "storage/read_stream.h"
#include "utils/elog.h"
#include "utils/memutils.h"
#include "utils/snapmgr.h"
}

#include <algorithm>

#include "operators/scan/exec_index_scan_common.hpp"
#include "runtime/cancel.hpp"
#include "runtime/dsm_control.hpp"
#include "runtime/execution_slots.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"

namespace pg_yaap::pipeline {

namespace {

static BitmapScanSharedPayload *
ResolveBitmapScanPayload(ExecCtx &ctx, dsa_pointer dp) noexcept
{
	if (ctx.dsa == nullptr || !DsaPointerIsValid(dp))
		return nullptr;
	return static_cast<BitmapScanSharedPayload *>(dsa_get_address(ctx.dsa, dp));
}

static uint32
ComputeBitmapEmitWorkers(const BitmapScanSharedPayload *shared, const ExecCtx &ctx) noexcept
{
	if (shared == nullptr || shared->total_blocks == 0)
		return 1;
	const uint32_t est_pages = std::max<uint32_t>(1u, shared->estimated_heap_pages);
	const uint32_t want = std::max<uint32_t>(1u, (est_pages + 15u) / 16u);
	return static_cast<uint32>(
		std::max<uint32_t>(1u, std::min<uint32_t>(PipelineWorkerBudget(ctx), want)));
}

static inline void
ReleaseBitmapScanPage(BitmapHeapScanLocalState &local) noexcept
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
	local.page_requires_recheck = false;
}

static bool
LoadNextBitmapScanPage(BitmapHeapScanLocalState &local,
                       BitmapScanSharedPayload *shared,
                       ExecCtx &ctx)
{
	Assert(local.scan_desc != nullptr);
	Assert(local.scan_desc->rs_read_stream != nullptr);

	ReleaseBitmapScanPage(local);
	if (PipelineCancelRequested(ctx))
		return false;

	void *per_buffer_data = nullptr;
	local.scan_desc->rs_cbuf = yaap::postgres::InvokePgKernelCall([&]() {
		return read_stream_next_buffer(
			local.scan_desc->rs_read_stream, &per_buffer_data);
	});
	if (!BufferIsValid(local.scan_desc->rs_cbuf))
		return false;

	Assert(per_buffer_data != nullptr);
	auto *tbmres = static_cast<TBMIterateResult *>(per_buffer_data);
	if (shared != nullptr)
	{
		if (tbmres->lossy)
			pg_atomic_fetch_add_u64(&shared->lossy_pages, 1);
		else
			pg_atomic_fetch_add_u64(&shared->exact_pages, 1);
	}

	OffsetNumber offsets[TBM_MAX_TUPLES_PER_PAGE];
	int noffsets = 0;
	if (!tbmres->lossy)
		noffsets = tbm_extract_page_tuple(tbmres, offsets, TBM_MAX_TUPLES_PER_PAGE);

	local.page_requires_recheck = tbmres->recheck;
	const BlockNumber block = local.scan_desc->rs_cblock = tbmres->blockno;
	const Buffer buffer = local.scan_desc->rs_cbuf;
	const Snapshot snapshot = local.scan_desc->rs_base.rs_snapshot;
	uint32 ntup = 0;

	volatile bool content_locked = false;
	yaap::postgres::InvokePgTryWithCleanup(
		[&]() {
			LockBuffer(buffer, BUFFER_LOCK_SHARE);
			content_locked = true;

			if (!tbmres->lossy)
			{
				for (int cur = 0; cur < noffsets; ++cur)
				{
					ItemPointerData tid;
					HeapTupleData heap_tuple;
					ItemPointerSet(&tid, block, offsets[cur]);
					if (heap_hot_search_buffer(&tid, local.rel, buffer, snapshot,
					                           &heap_tuple, nullptr, true))
					{
						local.scan_desc->rs_vistuples[ntup++] = ItemPointerGetOffsetNumber(&tid);
					}
				}
			}
			else
			{
				Page page = BufferGetPage(buffer);
				const OffsetNumber maxoff = PageGetMaxOffsetNumber(page);
				const Oid rel_oid = RelationGetRelid(local.rel);
				for (OffsetNumber offnum = FirstOffsetNumber;
				     offnum <= maxoff;
				     offnum = OffsetNumberNext(offnum))
				{
					ItemId lp = PageGetItemId(page, offnum);
					if (!ItemIdIsNormal(lp))
						continue;
					HeapTupleData loctup;
					loctup.t_data = reinterpret_cast<HeapTupleHeader>(PageGetItem(page, lp));
					loctup.t_len = ItemIdGetLength(lp);
					loctup.t_tableOid = rel_oid;
					ItemPointerSet(&loctup.t_self, block, offnum);
					const bool valid = HeapTupleSatisfiesVisibility(&loctup, snapshot, buffer);
					if (valid)
					{
						local.scan_desc->rs_vistuples[ntup++] = offnum;
						if (local.check_serializable)
						{
							PredicateLockTID(local.rel, &loctup.t_self, snapshot,
							                 HeapTupleHeaderGetXmin(loctup.t_data));
						}
					}
					if (local.check_serializable)
					{
						HeapCheckForSerializableConflictOut(
							valid, local.rel, &loctup, buffer, snapshot);
					}
				}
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

	Assert(ntup <= MaxHeapTuplesPerPage);
	local.scan_desc->rs_ntuples = ntup;
	local.page_visible_index = 0;
	return true;
}

static bool
EnsureBitmapScanPageLoaded(BitmapHeapScanLocalState &local,
                           BitmapScanSharedPayload *shared,
                           ExecCtx &ctx)
{
	for (;;)
	{
		if (local.scan_desc != nullptr &&
		    BufferIsValid(local.scan_desc->rs_cbuf) &&
		    local.page_visible_index < local.scan_desc->rs_ntuples)
			return true;

		if (!LoadNextBitmapScanPage(local, shared, ctx))
			return false;
	}
}

}  // namespace

void
BitmapHeapScanLocalState::ResetPartitionState() noexcept
{
	ReleaseBitmapScanPage(*this);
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
	proj_deformer.reset();
	residual_deformer.reset();
	recheck_deformer.reset();
	proj_deform_program.reset();
	residual_deform_program.reset();
	recheck_deform_program.reset();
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

	if (scan_desc != nullptr)
	{
		HeapScanDescData *scan = scan_desc;
		scan_desc = nullptr;
		yaap::postgres::InvokePgCleanupNoThrow([scan]() {
			if (!tbm_exhausted(&scan->rs_base.st.rs_tbmiterator))
				tbm_end_iterate(&scan->rs_base.st.rs_tbmiterator);
			table_endscan(reinterpret_cast<TableScanDesc>(scan));
		});
	}
	if (rel != nullptr)
	{
		Relation r = rel;
		rel = nullptr;
		yaap::postgres::InvokePgCleanupNoThrow([r]() { relation_close(r, AccessShareLock); });
	}
	scan_tupdesc = nullptr;
}

void
ExecBitmapHeapScan::CloseCurrentPartition(BitmapHeapScanLocalState &local)
{
	local.ResetPartitionState();
}

bool
ExecBitmapHeapScan::OpenNextPartition(BitmapHeapScanLocalState &local,
                                      BitmapHeapScanGlobalState &global,
                                      ExecCtx &ctx) const
{
	if (PipelineCancelRequested(ctx) || global.shared == nullptr ||
	    n_partitions_ == 0 || partitions_ == nullptr)
	{
		local.exhausted = true;
		return false;
	}

	BitmapScanPartitionRuntimeState *states = BitmapScanPartitionStates(global.shared);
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
		if (states[idx].nblocks == 0 ||
		    states[idx].tbm_empty != 0 ||
		    !DsaPointerIsValid(states[idx].shared_tbm_dp))
			continue;

		yaap::postgres::InvokePgKernelCall([&]() {
			Snapshot snap = GetActiveSnapshot();
			local.rel = relation_open(partitions_[idx].relid, AccessShareLock);
			local.scan_tupdesc = RelationGetDescr(local.rel);
			local.attno_map_len = partitions_[idx].n_attno_map;
			local.attno_map = (partitions_[idx].n_attno_map > 0 && partitions_[idx].attno_map_byte_delta > 0)
				? reinterpret_cast<const int16_t *>(
					reinterpret_cast<const uint8_t *>(&partitions_[idx]) +
					partitions_[idx].attno_map_byte_delta)
				: nullptr;
			local.scan_desc = reinterpret_cast<HeapScanDesc>(
				table_beginscan_bm(local.rel, snap, 0, nullptr));
			local.scan_desc->rs_base.st.rs_tbmiterator =
				tbm_begin_iterate(nullptr, global.dsa, states[idx].shared_tbm_dp);
			local.check_serializable =
				CheckForSerializableConflictOutNeeded(local.rel, snap);
		});
		local.page_visible_index = 0;
		local.page_requires_recheck = false;
		local.deform_programs_built = false;
		local.runtime_filters_ready = false;
		local.exhausted = false;
		return true;
	}

	local.exhausted = true;
	return false;
}

void
ExecBitmapHeapScan::InitializeSharedSourceState(ExecCtx &ctx)
{
	dsa_pointer shared_payload_dp = DsaPointerIsValid(shared_payload_dp_)
		? shared_payload_dp_
		: LoadSharedPayloadFromDescriptor(this);
	if (DsaPointerIsValid(shared_payload_dp))
		return;

	if (is_partitioned_)
	{
		const size_t alloc_size = (n_partitions_ == 0)
			? sizeof(BitmapScanSharedPayload)
			: BitmapScanPartitionStatesOffset() +
			  static_cast<size_t>(n_partitions_) * sizeof(BitmapScanPartitionRuntimeState);
		shared_payload_dp = yaap::postgres::InvokePgKernelCall([&]() {
			return dsa_allocate0(ctx.dsa, alloc_size);
		});
		auto *payload = static_cast<BitmapScanSharedPayload *>(
			dsa_get_address(ctx.dsa, shared_payload_dp));
		payload->shared_tbm_dp = InvalidDsaPointer;
		pg_atomic_init_u64(&payload->exact_pages, 0);
		pg_atomic_init_u64(&payload->lossy_pages, 0);
		pg_atomic_init_u32(&payload->next_partition, 0);
		payload->n_partitions = n_partitions_;
		payload->estimated_heap_pages = estimated_heap_pages_;
		payload->wave_phase = 0;
		payload->tbm_empty = 1;
		payload->claim_partitions_atomically = 0;

		uint64_t total_blocks_u64 = 0;
		if (n_partitions_ > 0 && partitions_ != nullptr)
		{
			BitmapScanPartitionRuntimeState *states = BitmapScanPartitionStates(payload);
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
				states[i].shared_tbm_dp = InvalidDsaPointer;
				states[i].nblocks = nblocks;
				states[i].tbm_empty = 1;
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

	shared_payload_dp = yaap::postgres::InvokePgKernelCall([&]() {
		return dsa_allocate0(ctx.dsa, sizeof(BitmapScanSharedPayload));
	});
	auto *payload = static_cast<BitmapScanSharedPayload *>(
		dsa_get_address(ctx.dsa, shared_payload_dp));
	payload->shared_tbm_dp = InvalidDsaPointer;
	pg_atomic_init_u64(&payload->exact_pages, 0);
	pg_atomic_init_u64(&payload->lossy_pages, 0);
	pg_atomic_init_u32(&payload->next_partition, 0);
	payload->total_blocks = total;
	payload->n_partitions = 0;
	payload->estimated_heap_pages = estimated_heap_pages_;
	payload->wave_phase = 0;
	payload->tbm_empty = 1;
	payload->claim_partitions_atomically = 0;
	StoreSharedPayloadOnDescriptor(this, shared_payload_dp);
}

SourceWavePlan
ExecBitmapHeapScan::PlanNextSourceWave(ExecCtx &ctx,
                                       uint32_t max_prep_workers,
                                       uint32_t max_emit_workers,
                                       bool sink_saturated)
{
	const dsa_pointer dp = DsaPointerIsValid(shared_payload_dp_)
		? shared_payload_dp_
		: LoadSharedPayloadFromDescriptor(this);
	BitmapScanSharedPayload *payload = ResolveBitmapScanPayload(ctx, dp);
	if (payload == nullptr)
		return {};

	/* Short-circuit before building or scanning bitmaps if an upstream HashJoin
	 * Runtime Filter proved its build side is completely empty. */
	for (uint8_t rfi = 0; rfi < n_runtime_filters_ && rfi < MAX_SEQ_SCAN_RUNTIME_FILTERS; ++rfi)
	{
		if (!DsaPointerIsValid(runtime_filters_[rfi].filter_dp))
			continue;
		const auto *rf = static_cast<const HashJoinRuntimeFilter *>(
			dsa_get_address(ctx.dsa, runtime_filters_[rfi].filter_dp));
		if (rf != nullptr &&
		    pg_atomic_read_u32(const_cast<pg_atomic_uint32 *>(&rf->ready)) != 0 &&
		    rf->empty_build != 0)
		{
			payload->wave_phase = 2;
			return {};
		}
	}

	if (payload->wave_phase == 0)
	{
		payload->wave_phase = 1;
		if (sink_saturated || payload->total_blocks == 0 ||
		    n_bitmap_nodes_ == 0 || bitmap_nodes_ == nullptr ||
		    bitmap_root_ >= n_bitmap_nodes_ ||
		    (is_partitioned_ && n_partitions_ == 0))
		{
			payload->wave_phase = 2;
			return {};
		}

		if (is_partitioned_)
		{
			const uint32_t conc = std::max<uint32_t>(
				1u, std::min<uint32_t>(n_partitions_, std::max<uint32_t>(1u, max_prep_workers)));
			return SourceWavePlan{
				/*task_count=*/n_partitions_,
				/*max_concurrency=*/conc,
				/*op_work_kind=*/1,
				/*is_stream_wave=*/false,
				/*partitioned=*/true};
		}

		return SourceWavePlan{
			/*task_count=*/1,
			/*max_concurrency=*/1,
			/*op_work_kind=*/1,
			/*is_stream_wave=*/false,
			/*partitioned=*/false};
	}

	if (payload->wave_phase == 1)
	{
		payload->wave_phase = 2;
		if (sink_saturated)
			return {};

		uint32_t non_empty_parts = 0;
		bool any_non_empty = false;
		if (!is_partitioned_)
		{
			any_non_empty = (payload->tbm_empty == 0 && DsaPointerIsValid(payload->shared_tbm_dp));
		}
		else
		{
			const BitmapScanPartitionRuntimeState *states = BitmapScanPartitionStates(payload);
			if (states != nullptr)
			{
				for (uint32_t i = 0; i < n_partitions_; ++i)
				{
					if (states[i].tbm_empty == 0 && DsaPointerIsValid(states[i].shared_tbm_dp))
						++non_empty_parts;
				}
			}
			any_non_empty = (non_empty_parts > 0);
		}

		if (!any_non_empty)
			return {};

		uint32_t want_workers = ComputeBitmapEmitWorkers(payload, ctx);
		if (is_partitioned_ && non_empty_parts > 1)
		{
			want_workers = std::max<uint32_t>(
				want_workers,
				std::min<uint32_t>(PipelineWorkerBudget(ctx), non_empty_parts));
		}
		const uint32_t workers = std::max<uint32_t>(
			1u,
			std::min<uint32_t>(std::max<uint32_t>(1u, max_emit_workers), want_workers));

		if (is_partitioned_ && workers > 1 && non_empty_parts >= workers)
		{
			const uint32_t avg_pages_per_part =
				payload->estimated_heap_pages / std::max<uint32_t>(1u, non_empty_parts);
			if (avg_pages_per_part < 64u)
			{
				payload->claim_partitions_atomically = 1;
				pg_atomic_write_u32(&payload->next_partition, 0);
			}
			else
			{
				payload->claim_partitions_atomically = 0;
			}
		}
		else
		{
			payload->claim_partitions_atomically = 0;
		}

		return SourceWavePlan{
			/*task_count=*/workers,
			/*max_concurrency=*/workers,
			/*op_work_kind=*/0,
			/*is_stream_wave=*/true,
			/*partitioned=*/false};
	}

	return {};
}

TIDBitmap *
ExecBitmapHeapScan::BuildBitmapSubtree(uint32_t node_idx,
                                       uint32_t partition_idx,
                                       dsa_area *target_dsa,
                                       TIDBitmap *or_target,
                                       MemoryContext build_mcxt,
                                       ExecCtx &ctx) const
{
	if (bitmap_nodes_ == nullptr || node_idx >= n_bitmap_nodes_)
		YAAP_ERROR("pg_yaap: BitmapNodeSpec index %u out of range", node_idx);

	const BitmapNodeSpec &node = bitmap_nodes_[node_idx];
	const Size tbm_max_bytes = static_cast<Size>(work_mem) * static_cast<Size>(1024);

	switch (node.kind)
	{
		case BitmapNodeKindDesc::INDEX_LEAF:
		{
			Oid idx_oid = node.index_oid;
			if (is_partitioned_)
			{
				const Oid *part_oids = node.partition_index_oids.Resolve(
					plan_image_base_, plan_image_bytes_);
				if (part_oids == nullptr || partition_idx >= node.partition_index_oids.count)
					YAAP_ERROR("pg_yaap: missing partition index OID for bitmap leaf");
				idx_oid = part_oids[partition_idx];
			}

			const IndexScanKeySpec *key_specs = node.keys.Resolve(
				plan_image_base_, plan_image_bytes_);
			PgVector<ScanKeyData> keys;
			scan_detail::MaterializeIndexScanKeys(
				plan_image_base_,
				plan_image_bytes_,
				key_specs,
				node.keys.count,
				ctx,
				build_mcxt,
				keys);

			struct ScopedTidBitmap {
				TIDBitmap *ptr = nullptr;
				bool owned = false;
				~ScopedTidBitmap() noexcept {
					if (owned && ptr != nullptr) {
						TIDBitmap *p = ptr;
						ptr = nullptr;
						yaap::postgres::InvokePgCleanupNoThrow([p]() { tbm_free(p); });
					}
				}
				TIDBitmap *release() noexcept {
					owned = false;
					TIDBitmap *p = ptr;
					ptr = nullptr;
					return p;
				}
			};
			struct ScopedBitmapIndexScan {
				Relation rel = nullptr;
				IndexScanDesc iscan = nullptr;
				~ScopedBitmapIndexScan() noexcept {
					if (iscan != nullptr) {
						IndexScanDesc s = iscan;
						iscan = nullptr;
						yaap::postgres::InvokePgCleanupNoThrow([s]() { index_endscan(s); });
					}
					if (rel != nullptr) {
						Relation r = rel;
						rel = nullptr;
						yaap::postgres::InvokePgCleanupNoThrow([r]() { index_close(r, AccessShareLock); });
					}
				}
			};

			ScopedTidBitmap tbm_guard;
			if (or_target != nullptr)
			{
				tbm_guard.ptr = or_target;
				tbm_guard.owned = false;
			}
			else
			{
				tbm_guard.ptr = yaap::postgres::InvokePgKernelCall([&]() {
					return tbm_create(tbm_max_bytes, target_dsa);
				});
				tbm_guard.owned = true;
			}

			ScopedBitmapIndexScan scan_guard;
			yaap::postgres::InvokePgKernelCall([&]() {
				scan_guard.rel = index_open(idx_oid, AccessShareLock);
				scan_guard.iscan = index_beginscan_bitmap(
					scan_guard.rel,
					GetActiveSnapshot(),
					nullptr,
					static_cast<int>(keys.size()));
				index_rescan(scan_guard.iscan,
				             keys.empty() ? nullptr : keys.data(),
				             static_cast<int>(keys.size()),
				             nullptr,
				             0);
				(void) index_getbitmap(scan_guard.iscan, tbm_guard.ptr);
			});
			return tbm_guard.release();
		}

		case BitmapNodeKindDesc::BITMAP_AND:
		{
			const uint32_t *children = node.children.Resolve(
				plan_image_base_, plan_image_bytes_);
			if (children == nullptr || node.children.count == 0)
				YAAP_ERROR("pg_yaap: empty BITMAP_AND node");

			struct ScopedTidBitmap {
				TIDBitmap *ptr = nullptr;
				~ScopedTidBitmap() noexcept {
					if (ptr != nullptr) {
						TIDBitmap *p = ptr;
						ptr = nullptr;
						yaap::postgres::InvokePgCleanupNoThrow([p]() { tbm_free(p); });
					}
				}
				TIDBitmap *release() noexcept {
					TIDBitmap *p = ptr;
					ptr = nullptr;
					return p;
				}
			};

			/* First arm allocates in target_dsa (if root/shared); secondary arms
			 * allocate in private memory and free immediately after tbm_intersect
			 * so temporary bitmaps never leak DSA pages. */
			ScopedTidBitmap result{BuildBitmapSubtree(
				children[0],
				partition_idx,
				(or_target == nullptr) ? target_dsa : nullptr,
				nullptr,
				build_mcxt,
				ctx)};

			for (uint32_t i = 1; i < node.children.count; ++i)
			{
				if (tbm_is_empty(result.ptr) || PipelineCancelRequested(ctx))
					break;
				ScopedTidBitmap sub{BuildBitmapSubtree(
					children[i],
					partition_idx,
					nullptr,
					nullptr,
					build_mcxt,
					ctx)};
				yaap::postgres::InvokePgKernelCall([&]() {
					tbm_intersect(result.ptr, sub.ptr);
				});
			}

			if (or_target != nullptr)
			{
				yaap::postgres::InvokePgKernelCall([&]() {
					tbm_union(or_target, result.ptr);
				});
				return or_target;
			}
			return result.release();
		}

		case BitmapNodeKindDesc::BITMAP_OR:
		{
			const uint32_t *children = node.children.Resolve(
				plan_image_base_, plan_image_bytes_);
			if (children == nullptr || node.children.count == 0)
				YAAP_ERROR("pg_yaap: empty BITMAP_OR node");

			struct ScopedTidBitmap {
				TIDBitmap *ptr = nullptr;
				bool owned = false;
				~ScopedTidBitmap() noexcept {
					if (owned && ptr != nullptr) {
						TIDBitmap *p = ptr;
						ptr = nullptr;
						yaap::postgres::InvokePgCleanupNoThrow([p]() { tbm_free(p); });
					}
				}
				TIDBitmap *release() noexcept {
					owned = false;
					TIDBitmap *p = ptr;
					ptr = nullptr;
					return p;
				}
			};

			ScopedTidBitmap result;
			if (or_target != nullptr)
			{
				result.ptr = or_target;
				result.owned = false;
			}
			else
			{
				result.ptr = yaap::postgres::InvokePgKernelCall([&]() {
					return tbm_create(tbm_max_bytes, target_dsa);
				});
				result.owned = true;
			}

			for (uint32_t i = 0; i < node.children.count; ++i)
			{
				if (PipelineCancelRequested(ctx))
					break;
				const uint32_t ch_idx = children[i];
				if (ch_idx < n_bitmap_nodes_ &&
				    bitmap_nodes_[ch_idx].kind == BitmapNodeKindDesc::INDEX_LEAF)
				{
					/* OR leaf index entries directly into `result` in-place (zero tbm_union copy). */
					(void) BuildBitmapSubtree(
						ch_idx, partition_idx, nullptr, result.ptr, build_mcxt, ctx);
				}
				else
				{
					ScopedTidBitmap sub;
					sub.ptr = BuildBitmapSubtree(
						ch_idx, partition_idx, nullptr, nullptr, build_mcxt, ctx);
					sub.owned = true;
					yaap::postgres::InvokePgKernelCall([&]() {
						tbm_union(result.ptr, sub.ptr);
					});
				}
			}
			return result.release();
		}
	}

	YAAP_ERROR("pg_yaap: unknown BitmapNodeKindDesc %u", static_cast<unsigned>(node.kind));
	return nullptr;
}

void
ExecBitmapHeapScan::ExecuteOperatorWorkTask(ExecCtx &ctx,
                                            uint8_t op_work_kind,
                                            uint16_t generation,
                                            uint32_t task_index,
                                            uint32_t partition_id)
{
	(void) generation;
	if (op_work_kind != 1 || PipelineCancelRequested(ctx))
		return;

	const dsa_pointer dp = DsaPointerIsValid(shared_payload_dp_)
		? shared_payload_dp_
		: LoadSharedPayloadFromDescriptor(this);
	BitmapScanSharedPayload *payload = ResolveBitmapScanPayload(ctx, dp);
	if (payload == nullptr)
		return;

	const uint32_t part_idx = is_partitioned_
		? ((partition_id != UINT32_MAX) ? partition_id : task_index)
		: 0u;
	if (is_partitioned_)
	{
		BitmapScanPartitionRuntimeState *states = BitmapScanPartitionStates(payload);
		if (states == nullptr || part_idx >= n_partitions_ || states[part_idx].nblocks == 0)
			return;
	}
	else if (payload->total_blocks == 0)
	{
		return;
	}

	MemoryContext parent_mcxt = ctx.mcxt != nullptr ? ctx.mcxt : CurrentMemoryContext;
	MemoryContext build_mcxt = yaap::postgres::InvokePgKernelCall([&]() {
		return AllocSetContextCreate(
			parent_mcxt,
			"pg_yaap bitmap build",
			ALLOCSET_DEFAULT_SIZES);
	});
	MemoryContext old_mcxt = MemoryContextSwitchTo(build_mcxt);
	struct BuildMcxtGuard {
		MemoryContext prev;
		MemoryContext temp;
		~BuildMcxtGuard() noexcept
		{
			MemoryContextSwitchTo(prev);
			yaap::postgres::InvokePgCleanupNoThrow([mc = temp]() { MemoryContextDelete(mc); });
		}
	} guard{old_mcxt, build_mcxt};

	TIDBitmap *tbm = BuildBitmapSubtree(
		bitmap_root_, part_idx, ctx.dsa, nullptr, build_mcxt, ctx);
	if (tbm == nullptr)
		return;

	const bool is_empty = tbm_is_empty(tbm);
	dsa_pointer shared_iter_dp = InvalidDsaPointer;
	if (!is_empty)
		shared_iter_dp = tbm_prepare_shared_iterate(tbm);
	tbm_free(tbm);

	if (is_partitioned_)
	{
		BitmapScanPartitionRuntimeState *states = BitmapScanPartitionStates(payload);
		states[part_idx].shared_tbm_dp = shared_iter_dp;
		states[part_idx].tbm_empty = (is_empty || !DsaPointerIsValid(shared_iter_dp)) ? 1 : 0;
	}
	else
	{
		payload->shared_tbm_dp = shared_iter_dp;
		payload->tbm_empty = (is_empty || !DsaPointerIsValid(shared_iter_dp)) ? 1 : 0;
	}
	pg_write_barrier();
}

std::unique_ptr<GlobalSourceState>
ExecBitmapHeapScan::GetGlobalSourceState(ExecCtx &ctx)
{
	auto state = MakePgUnique<BitmapHeapScanGlobalState>(ctx.mcxt);
	state->dsa = ctx.dsa;
	state->shared_payload_dp = DsaPointerIsValid(shared_payload_dp_)
		? shared_payload_dp_
		: LoadSharedPayloadFromDescriptor(this);
	state->shared = ResolveBitmapScanPayload(ctx, state->shared_payload_dp);
	if (state->shared == nullptr)
		YAAP_ERROR("pg_yaap: bitmap heap scan shared payload not initialized");
	state->max_threads = ComputeBitmapEmitWorkers(state->shared, ctx);
	return state;
}

std::unique_ptr<LocalSourceState>
ExecBitmapHeapScan::GetLocalSourceState(ExecCtx &ctx, GlobalSourceState &gstate)
{
	auto &global = static_cast<BitmapHeapScanGlobalState &>(gstate);
	auto local = MakePgUnique<BitmapHeapScanLocalState>(ctx.mcxt, ctx.mcxt);

	if (is_partitioned_)
	{
		if (global.shared == nullptr || global.shared->total_blocks == 0 || n_partitions_ == 0)
			local->exhausted = true;
		else
			OpenNextPartition(*local, global, ctx);
		return std::unique_ptr<LocalSourceState>(std::move(local));
	}

	if (global.shared == nullptr ||
	    global.shared->total_blocks == 0 ||
	    global.shared->tbm_empty != 0 ||
	    !DsaPointerIsValid(global.shared->shared_tbm_dp))
	{
		local->exhausted = true;
		return std::unique_ptr<LocalSourceState>(std::move(local));
	}

	yaap::postgres::InvokePgKernelCall([&]() {
		Snapshot snap = GetActiveSnapshot();
		local->rel = relation_open(relid_, AccessShareLock);
		local->scan_tupdesc = RelationGetDescr(local->rel);
		local->scan_desc = reinterpret_cast<HeapScanDesc>(
			table_beginscan_bm(local->rel, snap, 0, nullptr));
		local->scan_desc->rs_base.st.rs_tbmiterator =
			tbm_begin_iterate(nullptr, global.dsa, global.shared->shared_tbm_dp);
		local->check_serializable =
			CheckForSerializableConflictOutNeeded(local->rel, snap);
	});
	local->exhausted = false;
	return std::unique_ptr<LocalSourceState>(std::move(local));
}

SourceResultType
ExecBitmapHeapScan::GetData(ExecCtx &ctx, PipelineChunk &out, OperatorSourceInput &input)
{
	auto &global = static_cast<BitmapHeapScanGlobalState &>(input.global_state);
	auto &local = static_cast<BitmapHeapScanLocalState &>(input.local_state);

	out.reset_lightweight();

	for (;;)
	{
		if (local.exhausted || global.shared == nullptr)
			return SourceResultType::FINISHED;

		if (output_schema_ == nullptr)
			YAAP_ERROR("pg_yaap: ExecBitmapHeapScan output_schema not bound");

		if (!local.runtime_filters_ready)
		{
			scan_detail::BindActiveRuntimeFilters(
				global.dsa,
				runtime_filters_,
				n_runtime_filters_,
				local.scan_tupdesc,
				local.attno_map,
				local.attno_map_len,
				local.active_runtime_filters,
				local.n_active_runtime_filters,
				local.runtime_filter_empty_shortcircuit);
			local.runtime_filters_ready = true;
		}
		if (local.runtime_filter_empty_shortcircuit)
		{
			if (is_partitioned_)
				CloseCurrentPartition(local);
			local.exhausted = true;
			return SourceResultType::FINISHED;
		}

		const SchemaDescriptor *out_schema = output_schema_;
		MemoryContext parent_mcxt = ctx.mcxt != nullptr ? ctx.mcxt : CurrentMemoryContext;

		if (!local.deform_programs_built)
		{
			const bool has_residual_tape = !residual_filter_program_.Empty();
			const bool has_recheck_tape = !recheck_filter_program_.Empty();

			if (out_schema->n_columns > 0 &&
			    scan_detail::BuildHeapProjDeformProgram(
			        out_schema, local.attno_map, local.attno_map_len, local.proj_deform_program))
			{
				local.proj_cols_data.assign(out_schema->n_columns, nullptr);
				local.proj_cols_validity.assign(out_schema->n_columns, nullptr);
				local.proj_deformer = MakePgUnique<DataChunkDeformer>(
					parent_mcxt, parent_mcxt, local.scan_tupdesc, &local.proj_deform_program);
				scan_detail::TryAttachScanJitDeformer(
					ctx,
					estimated_heap_pages_,
					local.scan_tupdesc,
					local.proj_deform_program,
					*local.proj_deformer,
					local.proj_jit_func,
					local.proj_jit_batch_func,
					local.proj_jit_context,
					"BitmapHeapScan projection");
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
							local.scan_tupdesc,
							local.attno_map,
							local.attno_map_len,
							local.residual_deform_program))
						YAAP_ERROR("pg_yaap: failed to build BitmapHeapScan residual deformer");
					local.residual_deformer = MakePgUnique<DataChunkDeformer>(
						parent_mcxt, parent_mcxt, local.scan_tupdesc, &local.residual_deform_program);
					scan_detail::TryAttachScanJitDeformer(
						ctx,
						estimated_heap_pages_,
						local.scan_tupdesc,
						local.residual_deform_program,
						*local.residual_deformer,
						local.residual_jit_func,
						local.residual_jit_batch_func,
						local.residual_jit_context,
						"BitmapHeapScan residual");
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
							local.scan_tupdesc,
							local.attno_map,
							local.attno_map_len,
							local.recheck_deform_program))
						YAAP_ERROR("pg_yaap: failed to build BitmapHeapScan recheck deformer");
					local.recheck_deformer = MakePgUnique<DataChunkDeformer>(
						parent_mcxt, parent_mcxt, local.scan_tupdesc, &local.recheck_deform_program);
				}
			}

			local.deform_programs_built = true;
		}

		if (out.count == 0)
			ResetDeformDecimalSpecial(out, local.proj_deform_program, local.proj_deform_program);

		const bool has_residual =
			!residual_filter_program_.Empty() &&
			local.residual_eval.initialized &&
			local.filter_chunk != nullptr &&
			(n_residual_filter_inputs_ == 0 || local.residual_deformer != nullptr);
		const bool has_recheck =
			!recheck_filter_program_.Empty() &&
			local.recheck_eval.initialized &&
			local.filter_chunk != nullptr &&
			(n_recheck_filter_inputs_ == 0 || local.recheck_deformer != nullptr);

		DeformBindings proj_bindings;
		scan_detail::BindProjDeformChunk(
			out_schema, local.proj_cols_data, local.proj_cols_validity, out, proj_bindings);

		const bool zero_col_output = (out_schema->n_columns == 0 || local.proj_deformer == nullptr);
		uint32_t tuple_checks = 0;
		bool partition_eof = false;

		while (out.count < PIPELINE_DEFAULT_CHUNK_SIZE && !out.string_budget_reached())
		{
			if (PipelineCancelRequestedEvery(ctx, tuple_checks++, 15u))
			{
				ReleaseBitmapScanPage(local);
				break;
			}
			if (!EnsureBitmapScanPageLoaded(local, global.shared, ctx))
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
			const Oid table_oid = RelationGetRelid(local.rel);
			const BlockNumber blkno = local.scan_desc->rs_cblock;
			const bool need_recheck = local.page_requires_recheck;
			const bool page_has_filter = need_recheck ? has_recheck : has_residual;

			HeapTupleHeader cand_hdrs[PIPELINE_DEFAULT_CHUNK_SIZE];
			OffsetNumber cand_offs[PIPELINE_DEFAULT_CHUNK_SIZE];
			uint16_t cand_n = 0;
			const bool check_external = !zero_col_output || page_has_filter;

			for (uint32_t b = 0; b < take; ++b)
			{
				const OffsetNumber offnum =
					local.scan_desc->rs_vistuples[local.page_visible_index++];
				ItemId lpp = PageGetItemId(page, offnum);
				HeapTupleHeader hdr = reinterpret_cast<HeapTupleHeader>(PageGetItem(page, lpp));
				if (hdr == nullptr)
					continue;
				if (__builtin_expect(check_external && (hdr->t_infomask & HEAP_HASEXTERNAL) != 0, 0))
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
			{
				cand_n = scan_detail::FilterHeapCandidatesByRuntimeFilters(
					cand_hdrs,
					cand_offs,
					cand_n,
					page,
					blkno,
					table_oid,
					local.scan_tupdesc,
					local.active_runtime_filters,
					local.n_active_runtime_filters);
			}
			if (cand_n == 0)
				continue;

			if (!page_has_filter)
			{
				if (zero_col_output)
				{
					out.count = static_cast<uint16_t>(out.count + cand_n);
				}
				else
				{
					const uint16_t base_row = out.count;
					local.proj_deformer->deform_tuple_headers_batch(
						cand_hdrs, cand_n, base_row, proj_bindings);
					out.count = static_cast<uint16_t>(base_row + cand_n);
				}
			}
			else
			{
				const DeformProgram &fprog = need_recheck
					? local.recheck_deform_program
					: local.residual_deform_program;
				DataChunkDeformer *fdeformer = need_recheck
					? local.recheck_deformer.get()
					: local.residual_deformer.get();
				const uint16_t n_finputs = need_recheck
					? n_recheck_filter_inputs_
					: n_residual_filter_inputs_;
				ExprEvalScratchState &feval = need_recheck
					? local.recheck_eval
					: local.residual_eval;

				local.filter_chunk->reset_lightweight();
				ResetDeformDecimalSpecial(*local.filter_chunk, fprog, fprog);
				if (n_finputs > 0 && fdeformer != nullptr)
				{
					DeformBindings live_fbindings;
					scan_detail::BindFilterDeformChunk(
						need_recheck ? recheck_filter_inputs_ : residual_filter_inputs_,
						n_finputs,
						need_recheck ? local.recheck_cols_data : local.residual_cols_data,
						need_recheck ? local.recheck_cols_validity : local.residual_cols_validity,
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
				if (surviving_n == 0)
					continue;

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
					local.proj_deformer->deform_tuple_headers_batch(
						surv_hdrs, surviving_n, base_row, proj_bindings);
					out.count = static_cast<uint16_t>(base_row + surviving_n);
				}
			}
		}

		if (partition_eof)
		{
			CloseCurrentPartition(local);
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

		const bool has_unread_on_page =
			!local.exhausted &&
			local.scan_desc != nullptr &&
			BufferIsValid(local.scan_desc->rs_cbuf) &&
			local.page_visible_index < local.scan_desc->rs_ntuples;
		if (out.count >= PIPELINE_DEFAULT_CHUNK_SIZE || (out.count > 0 && has_unread_on_page))
			return SourceResultType::HAVE_MORE_OUTPUT;

		ReleaseBitmapScanPage(local);
		return out.count > 0
			? SourceResultType::HAVE_MORE_OUTPUT
			: SourceResultType::FINISHED;
	}
}

void
ExecBitmapHeapScan::ReleaseAtQueryEnd(ExecCtx &ctx)
{
	if (ctx.dsa == nullptr)
		return;
	const dsa_pointer dp = DsaPointerIsValid(shared_payload_dp_)
		? shared_payload_dp_
		: LoadSharedPayloadFromDescriptor(this);
	BitmapScanSharedPayload *payload = ResolveBitmapScanPayload(ctx, dp);
	if (payload == nullptr)
		return;

	if (is_partitioned_)
	{
		BitmapScanPartitionRuntimeState *states = BitmapScanPartitionStates(payload);
		if (states != nullptr)
		{
			for (uint32_t i = 0; i < payload->n_partitions; ++i)
			{
				if (DsaPointerIsValid(states[i].shared_tbm_dp))
				{
					tbm_free_shared_area(ctx.dsa, states[i].shared_tbm_dp);
					states[i].shared_tbm_dp = InvalidDsaPointer;
				}
			}
		}
	}
	else if (DsaPointerIsValid(payload->shared_tbm_dp))
	{
		tbm_free_shared_area(ctx.dsa, payload->shared_tbm_dp);
		payload->shared_tbm_dp = InvalidDsaPointer;
	}
}

int
ExecBitmapHeapScan::MaxThreads(ExecCtx &ctx) const
{
	const dsa_pointer dp = DsaPointerIsValid(shared_payload_dp_)
		? shared_payload_dp_
		: LoadSharedPayloadFromDescriptor(this);
	const BitmapScanSharedPayload *shared = ResolveBitmapScanPayload(ctx, dp);
	if (shared != nullptr)
	{
		const uint32_t emit = ComputeBitmapEmitWorkers(shared, ctx);
		if (is_partitioned_ && n_partitions_ > emit)
			return static_cast<int>(std::min<uint32_t>(PipelineWorkerBudget(ctx), n_partitions_));
		return static_cast<int>(emit);
	}
	return static_cast<int>(PipelineWorkerBudget(ctx));
}

}  // namespace pg_yaap::pipeline
