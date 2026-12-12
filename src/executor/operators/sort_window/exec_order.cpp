#include "operators/sort_window/exec_order.hpp"

extern "C" {
#include "postgres.h"
#include "miscadmin.h"
#include "utils/elog.h"
#include "utils/memutils.h"
}

#include <algorithm>
#include <cstdio>
#include <cstring>

#include "buffer_manager/yaap_shared_segment_arena.hpp"
#include "buffer_manager/yaap_spill_store.hpp"
#include "common/pipeline_types.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"
#include "row_store/prefix_sort.hpp"
#include "row_store/tuple_data_jit.hpp"
#include "row_store/tuple_data_ops.hpp"
#include "runtime/cancel.hpp"
#include "runtime/dsm_control.hpp"
#include "runtime/execution_slots.hpp"
#include "runtime/pipeline_descriptor.hpp"
#include "runtime/runtime_dsm.hpp"
#include "vector/pg_data_chunk.hpp"

namespace pg_yaap {
namespace pipeline {

namespace {

static constexpr uint32_t kMaxMergeFanIn = 32;
static constexpr uint8_t  kOrderWorkMergeGroups = 1;
static constexpr uint8_t  kOrderWorkMergePath = 2;
static constexpr uint64_t kMergePathMinRows = 32768;
static constexpr uint64_t kMergePathMinLimit = 16384;
static constexpr uint32_t kLocalRunMaxRows = 262144;
static constexpr size_t   kLocalRunMinBytes = 2u * 1024u * 1024u;
static constexpr size_t   kLocalRunMaxBytes = 32u * 1024u * 1024u;

/* RAII cleanup guard for local YaapSegmentedTdc writers before run publication. */
struct ScopedOrderWriterGuard {
	dsa_area                      *dsa = nullptr;
	buffer::YaapBufferSharedState *budget = nullptr;
	buffer::YaapSegmentedTdc      *writer = nullptr;
	bool                           committed = false;

	~ScopedOrderWriterGuard() noexcept
	{
		if (!committed && writer != nullptr && dsa != nullptr && writer->first.IsValid())
		{
			buffer::YaapSegmentedTdcSealPublish(dsa, writer);
			buffer::YaapSegmentedTdcDestroy(dsa, budget, writer);
		}
	}
};

static buffer::YaapBufferSharedState *
ResolveBufferState(const ExecCtx &ctx)
{
	if (ctx.control == nullptr || !DsaPointerIsValid(ctx.control->buffer_state_root))
		return nullptr;
	return static_cast<buffer::YaapBufferSharedState *>(
		dsa_get_address(ctx.dsa, ctx.control->buffer_state_root));
}

static dsa_pointer
SelectOrderSegmentArena(const ExecCtx &ctx)
{
	if (ctx.control == nullptr)
		return InvalidDsaPointer;
	auto *budget = ResolveBufferState(ctx);
	if (budget != nullptr && DsaPointerIsValid(ctx.control->large_shared_segment_arena_root))
	{
		auto *large_arena = buffer::YaapSharedSegmentArenaResolve(
			ctx.dsa, ctx.control->large_shared_segment_arena_root);
		const uint64_t workers = std::max<uint64_t>(1u, ExecutionWorkerCount(ctx));
		const uint64_t worst_tail_bytes = workers *
			(large_arena != nullptr ? large_arena->segment_size : (1024u * 1024u));
		if (large_arena != nullptr && worst_tail_bytes <= budget->hard_limit / 8u)
			return ctx.control->large_shared_segment_arena_root;
	}
	return ctx.control->shared_segment_arena_root;
}

static void
ResolveEffectiveSortKeys(const TupleDataLayout *payload_layout,
                         const TupleDataLayout *key_layout,
                         const SortKeyDesc *sort_keys,
                         uint16_t n_sort_keys,
                         PgVector<SortKeyDesc> &synth_keys,
                         const SortKeyDesc *&out_keys,
                         uint16_t &out_n_keys)
{
	if (n_sort_keys > 0 && sort_keys != nullptr)
	{
		out_keys = sort_keys;
		out_n_keys = n_sort_keys;
		return;
	}
	const TupleDataLayout *kl = (key_layout != nullptr) ? key_layout : payload_layout;
	const uint16_t cnt = (kl != nullptr) ? kl->column_count : 0;
	synth_keys.clear();
	synth_keys.reserve(cnt);
	for (uint16_t k = 0; k < cnt; ++k)
		synth_keys.push_back(SortKeyDesc{InvalidOid, k, true, false, 0});
	out_keys = synth_keys.empty() ? nullptr : synth_keys.data();
	out_n_keys = cnt;
}

static void
SpillOrderRunSegments(ExecCtx &ctx, dsa_pointer arena_dp, dsa_pointer first_desc_dp, bool force)
{
	if (ctx.control == nullptr || !DsaPointerIsValid(arena_dp) || !DsaPointerIsValid(first_desc_dp))
		return;
	auto *budget = ResolveBufferState(ctx);
	if (budget == nullptr || (!force && !buffer::YaapBufferOverSoftLimit(budget)))
		return;
	for (dsa_pointer dp = first_desc_dp; DsaPointerIsValid(dp);)
	{
		auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(dsa_get_address(ctx.dsa, dp));
		if (segment == nullptr)
			return;
		const dsa_pointer next_dp = segment->chain_next_dp;
		if (pg_atomic_read_u32(&segment->state) ==
			static_cast<uint32_t>(buffer::YaapSharedSegmentState::PUBLISHED))
		{
			buffer::YaapSpillStore spill(ctx.mcxt);
			char prefix[96];
			std::snprintf(prefix, sizeof(prefix), "pg_yaap_ord_%u_%u",
				segment->segment_id, segment->generation);
			spill.AttachSharedFileSet(&ctx.control->spill_fileset, prefix);
			const buffer::YaapSegmentHandle handle{
				segment->arena_id, segment->segment_id, segment->generation};
			buffer::YaapSpillExtent extent{};
			if (!buffer::YaapSharedSegmentSpill(ctx.dsa, budget, handle, arena_dp, &spill, &extent))
				return;
			if (!force && !buffer::YaapBufferOverSoftLimit(budget))
				return;
		}
		dp = next_dp;
	}
}

static void
AcquireOrderSegmentRead(ExecCtx &ctx,
                        dsa_pointer arena_dp,
                        buffer::YaapSharedSegmentDesc *segment,
                        const buffer::YaapSegmentHandle &handle,
                        buffer::YaapSharedSegmentReadLease *lease)
{
	if (segment == nullptr || !DsaPointerIsValid(arena_dp) || !handle.IsValid() || lease == nullptr)
		YAAP_ERROR("pg_yaap: order segment descriptor missing");
	auto *budget = ResolveBufferState(ctx);
	for (uint32_t attempt = 0; attempt < 50000; ++attempt)
	{
		if (buffer::YaapSharedSegmentAcquireRead(ctx.dsa, arena_dp, handle, lease))
			return;
		if (segment->generation != handle.generation)
			YAAP_ERROR("pg_yaap: order segment generation mismatch (stale segment handle)");
		const uint32_t st = pg_atomic_read_u32(&segment->state);
		if (st == static_cast<uint32_t>(buffer::YaapSharedSegmentState::SPILLED))
		{
			if (ctx.control == nullptr)
				YAAP_ERROR("pg_yaap: order spill control missing");
			buffer::YaapSpillStore spill(ctx.mcxt);
			spill.AttachSharedFileSet(&ctx.control->spill_fileset, segment->spill_extent.file_name);
			if (buffer::YaapSharedSegmentReload(ctx.dsa, budget, handle, arena_dp, &spill,
				segment->spill_extent, lease))
				return;
			if (budget != nullptr && ctx.control != nullptr)
			{
				bool freed = false;
				if (DsaPointerIsValid(ctx.control->large_shared_segment_arena_root) &&
					buffer::YaapSharedSegmentArenaEvictPublished(ctx.dsa, budget,
						ctx.control->large_shared_segment_arena_root,
						&ctx.control->spill_fileset, ctx.mcxt, segment->capacity, handle) > 0)
					freed = true;
				if (!freed && DsaPointerIsValid(ctx.control->shared_segment_arena_root) &&
					buffer::YaapSharedSegmentArenaEvictPublished(ctx.dsa, budget,
						ctx.control->shared_segment_arena_root,
						&ctx.control->spill_fileset, ctx.mcxt, segment->capacity, handle) > 0)
					freed = true;
				if (freed)
					continue;
			}
		}
		else if (st == static_cast<uint32_t>(buffer::YaapSharedSegmentState::WRITABLE_LOCAL))
		{
			buffer::YaapSharedSegmentSeal(segment);
			buffer::YaapSharedSegmentPublish(segment);
			continue;
		}
		yaap::postgres::InvokePgKernelCall([]() { CHECK_FOR_INTERRUPTS(); });
		if (PipelineCancelRequested(ctx))
			YAAP_ERROR_CODE(ERRCODE_QUERY_CANCELED, "pg_yaap: order segment reload canceled");
		pg_usleep(200L);
	}
	YAAP_ERROR("pg_yaap: order segment reload timed out");
}

static void
InitOrderSegmentedWriter(ExecCtx &ctx,
                         dsa_pointer arena_dp,
                         const TupleDataLayout *layout,
                         dsa_pointer layout_dp,
                         buffer::YaapSegmentedTdc &writer)
{
	const auto *arena = buffer::YaapSharedSegmentArenaResolve(ctx.dsa, arena_dp);
	if (arena == nullptr)
		YAAP_ERROR("pg_yaap: order shared segment arena missing");
	const uint32_t row_w = std::max<uint32_t>(1u, layout->row_width);
	const size_t usable = arena->segment_size > offsetof(TupleDataCollection, rows)
		? arena->segment_size - offsetof(TupleDataCollection, rows) : 0;
	uint32_t rows = static_cast<uint32_t>(std::min<size_t>(65535u, std::max<size_t>(1u, usable / row_w)));
	while (rows > 1 && TupleDataCollectionAllocSize(rows, layout->row_width,
			TupleDataCollectionDefaultHeapCapacity(layout, rows)) > arena->segment_size)
		rows = std::max<uint32_t>(1u, rows / 2u);
	while (rows < 65535u)
	{
		const uint32_t next = std::min<uint32_t>(65535u, rows + std::max<uint32_t>(1u, rows / 4u));
		if (next == rows || TupleDataCollectionAllocSize(next, layout->row_width,
				TupleDataCollectionDefaultHeapCapacity(layout, next)) > arena->segment_size)
			break;
		rows = next;
	}
	uint32_t heap_cap = TupleDataCollectionDefaultHeapCapacity(layout, rows);
	if (heap_cap > 0)
	{
		const size_t fixed = offsetof(TupleDataCollection, rows) +
			static_cast<size_t>(rows) * layout->row_width;
		if (arena->segment_size > fixed)
			heap_cap = static_cast<uint32_t>(arena->segment_size - fixed);
	}
	buffer::YaapSegmentedTdcInit(&writer, arena_dp, layout_dp,
		ExecutionTaskSlot(ctx), layout->row_width, rows, heap_cap, 0, "order run");
}

static void
AcquireOrderTdcAppendSlot(ExecCtx &ctx,
                          buffer::YaapBufferSharedState *budget,
                          buffer::YaapSegmentedTdc &writer,
                          uint32_t req_heap,
                          TupleDataCollection **out_store,
                          uint8_t **out_row)
{
	if (writer.active.IsValid())
	{
		auto *active_store = buffer::YaapSegmentedTdcResolveStore(
			ctx.dsa, buffer::YaapSegmentedRowHandle{writer.active, 0}, writer.arena_dp);
		if (active_store != nullptr && !TupleDataCollectionHasSpaceForAppend(active_store, req_heap))
		{
			buffer::YaapSegmentedTdcSealPublish(ctx.dsa, &writer);
			auto *first_seg = buffer::YaapSharedSegmentResolve(ctx.dsa, writer.arena_dp, writer.first);
			if (first_seg != nullptr)
				SpillOrderRunSegments(ctx, writer.arena_dp, first_seg->self_dp, false);
		}
	}
	buffer::YaapSegmentedRowHandle handle{};
	if (!buffer::YaapSegmentedTdcAppendWithHeap(ctx.dsa, budget, &writer, req_heap, &handle, out_store, out_row))
	{
		buffer::YaapSegmentedTdcSealPublish(ctx.dsa, &writer);
		auto *first_seg = writer.first.IsValid()
			? buffer::YaapSharedSegmentResolve(ctx.dsa, writer.arena_dp, writer.first) : nullptr;
		if (first_seg != nullptr)
			SpillOrderRunSegments(ctx, writer.arena_dp, first_seg->self_dp, true);
		if (!buffer::YaapSegmentedTdcAppendWithHeap(ctx.dsa, budget, &writer, req_heap, &handle, out_store, out_row))
		{
			if (budget != nullptr && ctx.control != nullptr)
			{
				uint64_t freed = 0;
				if (DsaPointerIsValid(ctx.control->large_shared_segment_arena_root))
					freed += buffer::YaapSharedSegmentArenaEvictPublished(ctx.dsa, budget,
						ctx.control->large_shared_segment_arena_root,
						&ctx.control->spill_fileset, ctx.mcxt, 1024u * 1024u);
				if (freed == 0 && DsaPointerIsValid(ctx.control->shared_segment_arena_root))
					(void) buffer::YaapSharedSegmentArenaEvictPublished(ctx.dsa, budget,
						ctx.control->shared_segment_arena_root,
						&ctx.control->spill_fileset, ctx.mcxt, 1024u * 1024u);
			}
			if (!buffer::YaapSegmentedTdcAppendWithHeap(ctx.dsa, budget, &writer, req_heap, &handle, out_store, out_row))
				YAAP_ERROR("pg_yaap: order memory budget exhausted");
		}
	}
}

static void
CopyTdcRowToTdc(const TupleDataLayout *layout,
                const TupleDataCollection *src_tdc,
                const uint8_t *src_row,
                TupleDataCollection *dst_tdc,
                uint8_t *dst_row)
{
	std::memcpy(dst_row, src_row, layout->row_width);
	const char *src_heap = (src_tdc != nullptr)
		? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(src_tdc))
		: nullptr;
	for (uint16_t col_idx = 0; col_idx < layout->column_count; ++col_idx)
	{
		const TdcColumnDesc &col = layout->columns[col_idx];
		if (col.kind != TdcColumnKind::STRING_REF ||
		    TupleDataLayoutColumnIsNull(layout, src_row, col_idx))
			continue;
		TdcStringRef src_ref{};
		std::memcpy(&src_ref, src_row + col.offset, sizeof(src_ref));
		if (!TdcStringRefIsInline(src_ref))
		{
			const char *src_ptr = TdcStringRefDataPtr(src_ref, src_heap);
			TdcStringRef dst_ref{};
			if (!TupleDataCollectionStoreStringBytes(dst_tdc, src_ptr, src_ref.len, &dst_ref))
				YAAP_ERROR("pg_yaap: order TDC string copy ran out of heap");
			std::memcpy(dst_row + col.offset, &dst_ref, sizeof(dst_ref));
		}
	}
}

static void
CopyRawRowToTdc(const TupleDataLayout *layout,
                const uint8_t *src_row,
                const char *src_heap,
                TupleDataCollection *dst_tdc,
                uint8_t *dst_row)
{
	std::memcpy(dst_row, src_row, layout->row_width);
	for (uint16_t col_idx = 0; col_idx < layout->column_count; ++col_idx)
	{
		const TdcColumnDesc &col = layout->columns[col_idx];
		if (col.kind != TdcColumnKind::STRING_REF ||
		    TupleDataLayoutColumnIsNull(layout, src_row, col_idx))
			continue;
		TdcStringRef src_ref{};
		std::memcpy(&src_ref, src_row + col.offset, sizeof(src_ref));
		if (!TdcStringRefIsInline(src_ref))
		{
			const char *src_ptr = TdcStringRefDataPtr(src_ref, src_heap);
			TdcStringRef dst_ref{};
			if (!TupleDataCollectionStoreStringBytes(dst_tdc, src_ptr, src_ref.len, &dst_ref))
				YAAP_ERROR("pg_yaap: order run reorder string copy ran out of heap");
			std::memcpy(dst_row + col.offset, &dst_ref, sizeof(dst_ref));
		}
	}
}

static void
ScatterChunkRowToOrderLocal(const TupleDataLayout *layout,
                            const PipelineChunk &in,
                            uint16_t row_idx,
                            OrderLocalSinkState &local)
{
	const size_t row_w = layout->row_width;
	const size_t base = local.row_bytes.size();
	local.row_bytes.resize(base + row_w, 0);
	uint8_t *dst = local.row_bytes.data() + base;

	for (uint16_t c = 0; c < layout->column_count; ++c)
	{
		const TdcColumnDesc &col = layout->columns[c];
		const uint16_t slot = col.src_col_idx;
		if (in.is_null(slot, row_idx))
			continue;
		switch (col.kind)
		{
			case TdcColumnKind::UINT8:
			{
				const uint8_t v = in.get_uint8(slot, row_idx);
				std::memcpy(dst + col.offset, &v, sizeof(v));
				break;
			}
			case TdcColumnKind::INT16:
			{
				const int16_t v = in.get_int16(slot, row_idx);
				std::memcpy(dst + col.offset, &v, sizeof(v));
				break;
			}
			case TdcColumnKind::INT32:
			{
				const int32_t v = in.get_int32(slot, row_idx);
				std::memcpy(dst + col.offset, &v, sizeof(v));
				break;
			}
			case TdcColumnKind::UINT32:
			{
				const uint32_t v = in.get_uint32(slot, row_idx);
				std::memcpy(dst + col.offset, &v, sizeof(v));
				break;
			}
			case TdcColumnKind::INT64:
			{
				const int64_t v = in.get_int64(slot, row_idx);
				std::memcpy(dst + col.offset, &v, sizeof(v));
				break;
			}
			case TdcColumnKind::INT128:
			{
				const NumericWideInt v = in.get_int128(slot, row_idx);
				std::memcpy(dst + col.offset, &v, sizeof(v));
				break;
			}
			case TdcColumnKind::FLOAT32:
			{
				const float v = in.get_float32(slot, row_idx);
				std::memcpy(dst + col.offset, &v, sizeof(v));
				break;
			}
			case TdcColumnKind::FLOAT64:
			{
				const double v = in.get_double(slot, row_idx);
				std::memcpy(dst + col.offset, &v, sizeof(v));
				break;
			}
			case TdcColumnKind::STRING_REF:
			{
				const VecStringRef src = in.get_string_ref(slot, row_idx);
				const char *ptr = in.get_string_ptr(slot, row_idx);
				TdcStringRef ref{};
				if (src.len == 0)
				{
					ref = TdcStringRef::MakeEmpty();
				}
				else if (src.len <= TdcStringRef::kInlineLength)
				{
					ref = TdcStringRef::MakeInline(ptr, src.len);
				}
				else
				{
					const uint32_t off = static_cast<uint32_t>(local.str_heap.size());
					local.str_heap.insert(local.str_heap.end(), ptr, ptr + src.len);
					ref = TdcStringRef::MakeHeap(ptr, src.len, off);
				}
				std::memcpy(dst + col.offset, &ref, sizeof(ref));
				break;
			}
		}
	}
	if (layout->validity_width > 0)
	{
		uint8_t *bitmap = dst + TupleDataLayoutValidityOffset(layout);
		for (uint16_t c = 0; c < layout->column_count; ++c)
		{
			if (in.is_null(layout->columns[c].src_col_idx, row_idx))
				bitmap[c >> 3] |= static_cast<uint8_t>(1u << (c & 7u));
		}
	}
	++local.row_count;
}

struct OrderRunSegTracker {
	PgVector<uint32_t> seg_row_counts;
	uint32_t           last_seg_id = UINT32_MAX;
	uint32_t           last_seg_gen = 0;

	inline void RecordRow(const buffer::YaapSegmentedTdc &writer)
	{
		if (writer.active.segment_id != last_seg_id ||
		    writer.active.generation != last_seg_gen ||
		    seg_row_counts.empty())
		{
			last_seg_id = writer.active.segment_id;
			last_seg_gen = writer.active.generation;
			seg_row_counts.push_back(1);
		}
		else
		{
			++seg_row_counts.back();
		}
	}
};

static OrderRunDesc
BuildOrderRunDescFromWriter(ExecCtx &ctx,
                            buffer::YaapSegmentedTdc &writer,
                            const OrderRunSegTracker &tracker)
{
	OrderRunDesc run{};
	run.arena_dp = writer.arena_dp;
	run.row_count = writer.row_count;
	if (!writer.first.IsValid() || writer.row_count == 0)
		return run;

	auto *first_seg = buffer::YaapSharedSegmentResolve(ctx.dsa, writer.arena_dp, writer.first);
	if (first_seg == nullptr)
		return run;
	run.first_seg_dp = first_seg->self_dp;

	uint32_t seg_count = 0;
	for (dsa_pointer dp = run.first_seg_dp; DsaPointerIsValid(dp);)
	{
		auto *seg = static_cast<buffer::YaapSharedSegmentDesc *>(dsa_get_address(ctx.dsa, dp));
		if (seg == nullptr)
			break;
		++seg_count;
		dp = seg->chain_next_dp;
	}
	run.seg_count = seg_count;
	if (seg_count == 0)
		return run;

	run.seg_table_dp = yaap::postgres::InvokePgKernelCall([&]() {
		return dsa_allocate0(ctx.dsa, static_cast<size_t>(seg_count) * sizeof(OrderRunSegEntry));
	});
	auto *table = static_cast<OrderRunSegEntry *>(dsa_get_address(ctx.dsa, run.seg_table_dp));

	uint32_t idx = 0;
	uint64_t prefix_off = 0;
	for (dsa_pointer dp = run.first_seg_dp; DsaPointerIsValid(dp) && idx < seg_count;)
	{
		auto *seg = static_cast<buffer::YaapSharedSegmentDesc *>(dsa_get_address(ctx.dsa, dp));
		if (seg == nullptr)
			break;
		const dsa_pointer next_dp = seg->chain_next_dp;
		uint32_t st = pg_atomic_read_u32(&seg->state);
		if (st == static_cast<uint32_t>(buffer::YaapSharedSegmentState::WRITABLE_LOCAL))
		{
			buffer::YaapSharedSegmentSeal(seg);
			buffer::YaapSharedSegmentPublish(seg);
			st = pg_atomic_read_u32(&seg->state);
		}
		uint32_t rc = (idx < tracker.seg_row_counts.size()) ? tracker.seg_row_counts[idx] : 0;
		if (st == static_cast<uint32_t>(buffer::YaapSharedSegmentState::SPILLED))
		{
			run.has_spilled = 1;
		}
		else if (DsaPointerIsValid(seg->payload_dp))
		{
			const auto *store = static_cast<const TupleDataCollection *>(
				dsa_get_address(ctx.dsa, seg->payload_dp));
			rc = pg_atomic_read_u32(const_cast<pg_atomic_uint32 *>(&store->row_count));
		}
		table[idx].handle = buffer::YaapSegmentHandle{
			seg->arena_id, seg->segment_id, seg->generation};
		table[idx].seg_desc_dp = dp;
		table[idx].row_count = rc;
		table[idx].retired = 0;
		table[idx].prefix_row_offset = prefix_off;
		prefix_off += rc;
		++idx;
		dp = next_dp;
	}
	run.seg_count = idx;
	run.row_count = prefix_off;
	return run;
}

/*
 * Generation-safe, idempotent per-segment retirement.
 * Never reads seg->generation or seg->chain_next_dp from live segment headers,
 * preventing ABA double-retire if a downstream operator reallocates a segment.
 */
static inline void
RetireOrderSegEntry(dsa_area *dsa,
                    buffer::YaapBufferSharedState *budget,
                    dsa_pointer arena_dp,
                    OrderRunSegEntry &entry) noexcept
{
	if (entry.retired != 0)
		return;
	entry.retired = 1;
	if (dsa != nullptr && budget != nullptr &&
	    DsaPointerIsValid(arena_dp) && entry.handle.IsValid())
	{
		(void) buffer::YaapSharedSegmentRetire(dsa, budget, arena_dp, entry.handle, true);
	}
}

static void
RetireOrderRun(ExecCtx &ctx, buffer::YaapBufferSharedState *budget, OrderRunDesc &run)
{
	if (DsaPointerIsValid(run.seg_table_dp))
	{
		if (!run.retired && DsaPointerIsValid(run.arena_dp))
		{
			auto *table = static_cast<OrderRunSegEntry *>(
				dsa_get_address(ctx.dsa, run.seg_table_dp));
			if (table != nullptr)
			{
				for (uint32_t s = 0; s < run.seg_count; ++s)
					RetireOrderSegEntry(ctx.dsa, budget, run.arena_dp, table[s]);
			}
		}
		dsa_free(ctx.dsa, run.seg_table_dp);
		run.seg_table_dp = InvalidDsaPointer;
	}
	run.first_seg_dp = InvalidDsaPointer;
	run.seg_count = 0;
	run.retired = 1;
}

static void
RetireOrderRunArray(ExecCtx &ctx,
                    buffer::YaapBufferSharedState *budget,
                    dsa_pointer &runs_dp,
                    uint32_t &run_count)
{
	if (DsaPointerIsValid(runs_dp))
	{
		auto *arr = static_cast<OrderRunDesc *>(dsa_get_address(ctx.dsa, runs_dp));
		if (arr != nullptr)
		{
			for (uint32_t i = 0; i < run_count; ++i)
				RetireOrderRun(ctx, budget, arr[i]);
		}
		dsa_free(ctx.dsa, runs_dp);
		runs_dp = InvalidDsaPointer;
	}
	run_count = 0;
}

static void
FlushLocalRunToShared(ExecCtx &ctx, OrderGlobalState &global, OrderLocalSinkState &local)
{
	if (local.row_count == 0)
		return;
	const TupleDataLayout *layout = global.payload_layout;
	OrderSharedPayload *shared = global.shared_payload;
	if (layout == nullptr || shared == nullptr)
		YAAP_ERROR("pg_yaap: order sink state missing during run flush");

	PgVector<SortKeyDesc> synth_keys;
	const SortKeyDesc *eff_keys = nullptr;
	uint16_t eff_n_keys = 0;
	ResolveEffectiveSortKeys(layout, global.key_layout, global.sort_keys, global.n_sort_keys,
		synth_keys, eff_keys, eff_n_keys);

	PgVector<uint32_t> idx(local.row_count);
	for (uint32_t i = 0; i < local.row_count; ++i)
		idx[i] = i;

	if (eff_n_keys > 0)
	{
		PrefixSortRawRowIndices(layout, eff_keys, eff_n_keys,
			local.row_bytes.data(), local.str_heap.data(),
			idx.data(), local.row_count);
	}

	const dsa_pointer arena_dp = shared->arena_dp;
	if (!DsaPointerIsValid(arena_dp))
		YAAP_ERROR("pg_yaap: order requires shared segment arena");

	auto *budget = ResolveBufferState(ctx);
	buffer::YaapSegmentedTdc writer{};
	OrderRunSegTracker tracker;
	InitOrderSegmentedWriter(ctx, arena_dp, layout, global.payload_layout_dp, writer);
	ScopedOrderWriterGuard writer_guard{ctx.dsa, budget, &writer, false};

	const size_t row_w = layout->row_width;
	const uint8_t *rows_base = local.row_bytes.data();
	const char *heap_base = local.str_heap.data();

	/* Payload Reorder: write sorted rows sequentially into compact TDC segments. */
	for (uint32_t i = 0; i < local.row_count; ++i)
	{
		if (PipelineCancelRequestedEvery(ctx, i))
		{
			local.row_bytes.clear();
			local.str_heap.clear();
			local.row_count = 0;
			return;
		}
		const uint8_t *src = rows_base + static_cast<size_t>(idx[i]) * row_w;
		uint32_t req_heap = 0;
		for (uint16_t c = 0; c < layout->column_count; ++c)
		{
			if (layout->columns[c].kind != TdcColumnKind::STRING_REF ||
			    TupleDataLayoutColumnIsNull(layout, src, c))
				continue;
			TdcStringRef ref{};
			std::memcpy(&ref, src + layout->columns[c].offset, sizeof(ref));
			req_heap += TdcStringRefHeapBytes(ref.len);
		}
		TupleDataCollection *store = nullptr;
		uint8_t *dst = nullptr;
		AcquireOrderTdcAppendSlot(ctx, budget, writer, req_heap, &store, &dst);
		tracker.RecordRow(writer);
		CopyRawRowToTdc(layout, src, heap_base, store, dst);
	}

	buffer::YaapSegmentedTdcSealPublish(ctx.dsa, &writer);
	auto *first_seg = writer.first.IsValid()
		? buffer::YaapSharedSegmentResolve(ctx.dsa, writer.arena_dp, writer.first)
		: nullptr;
	if (first_seg != nullptr)
		SpillOrderRunSegments(ctx, writer.arena_dp, first_seg->self_dp, false);

	const OrderRunDesc run = BuildOrderRunDescFromWriter(ctx, writer, tracker);
	if (run.row_count > 0)
	{
		const dsa_pointer node_dp = yaap::postgres::InvokePgKernelCall([&]() {
			return dsa_allocate0(ctx.dsa, sizeof(OrderSortedRunNode));
		});
		auto *node = static_cast<OrderSortedRunNode *>(dsa_get_address(ctx.dsa, node_dp));
		node->run = run;
		uint64_t head = pg_atomic_read_u64(&shared->runs_head);
		do { node->next = static_cast<dsa_pointer>(head); }
		while (!pg_atomic_compare_exchange_u64(&shared->runs_head, &head, node_dp));
		writer_guard.committed = true;
	}

	local.row_bytes.clear();
	local.str_heap.clear();
	local.row_count = 0;
}

/* -------------------------------------------------------------------------
 * Streaming forward cursor over one OrderRunDesc (retires segments idempotently).
 * ------------------------------------------------------------------------- */
struct OrderStreamingRunCursor {
	dsa_area                          *dsa = nullptr;
	buffer::YaapBufferSharedState     *budget = nullptr;
	OrderRunDesc                      *run_ptr = nullptr;
	OrderRunSegEntry                  *seg_table = nullptr;
	uint32_t                           seg_idx = 0;
	uint32_t                           cur_leased_seg_idx = UINT32_MAX;
	uint32_t                           row_in_seg = 0;
	uint32_t                           cur_seg_rows = 0;
	const TupleDataCollection         *cur_tdc = nullptr;
	buffer::YaapSharedSegmentReadLease cur_lease{};
	bool                               has_lease = false;
	bool                               exhausted = true;
	bool                               retire_on_advance = true;

	~OrderStreamingRunCursor() noexcept
	{
		if (has_lease && dsa != nullptr && run_ptr != nullptr && DsaPointerIsValid(run_ptr->arena_dp))
		{
			buffer::YaapSharedSegmentReleaseRead(dsa, run_ptr->arena_dp, &cur_lease);
			has_lease = false;
		}
	}

	void ReleaseCurrentSegment() noexcept
	{
		if (has_lease && run_ptr != nullptr)
		{
			buffer::YaapSharedSegmentReleaseRead(dsa, run_ptr->arena_dp, &cur_lease);
			has_lease = false;
			if (retire_on_advance && seg_table != nullptr && cur_leased_seg_idx < run_ptr->seg_count)
				RetireOrderSegEntry(dsa, budget, run_ptr->arena_dp, seg_table[cur_leased_seg_idx]);
		}
		cur_leased_seg_idx = UINT32_MAX;
		cur_tdc = nullptr;
		cur_seg_rows = 0;
		row_in_seg = 0;
	}

	bool LoadSegment(ExecCtx &ctx, uint32_t next_seg_idx)
	{
		ReleaseCurrentSegment();
		seg_idx = next_seg_idx;
		if (run_ptr == nullptr || seg_table == nullptr)
		{
			exhausted = true;
			return false;
		}
		while (seg_idx < run_ptr->seg_count)
		{
			OrderRunSegEntry &entry = seg_table[seg_idx];
			if (entry.retired != 0 || !entry.handle.IsValid())
			{
				++seg_idx;
				continue;
			}
			auto *seg = static_cast<buffer::YaapSharedSegmentDesc *>(
				dsa_get_address(ctx.dsa, entry.seg_desc_dp));
			if (seg == nullptr)
			{
				++seg_idx;
				continue;
			}
			AcquireOrderSegmentRead(ctx, run_ptr->arena_dp, seg, entry.handle, &cur_lease);
			cur_leased_seg_idx = seg_idx;
			has_lease = true;
			cur_tdc = static_cast<const TupleDataCollection *>(cur_lease.data);
			cur_seg_rows = pg_atomic_read_u32(const_cast<pg_atomic_uint32 *>(&cur_tdc->row_count));
			row_in_seg = 0;
			if (cur_seg_rows > 0)
			{
				exhausted = false;
				return true;
			}
			ReleaseCurrentSegment();
			++seg_idx;
		}
		if (retire_on_advance)
			run_ptr->retired = 1;
		exhausted = true;
		return false;
	}

	void Open(ExecCtx &ctx, OrderRunDesc &r, bool retire)
	{
		Close();
		dsa = ctx.dsa;
		budget = ResolveBufferState(ctx);
		run_ptr = &r;
		retire_on_advance = retire;
		seg_table = DsaPointerIsValid(r.seg_table_dp)
			? static_cast<OrderRunSegEntry *>(dsa_get_address(ctx.dsa, r.seg_table_dp))
			: nullptr;
		seg_idx = 0;
		cur_leased_seg_idx = UINT32_MAX;
		row_in_seg = 0;
		cur_seg_rows = 0;
		cur_tdc = nullptr;
		has_lease = false;
		exhausted = true;
		if (seg_table != nullptr && r.seg_count > 0 && !r.retired)
			(void) LoadSegment(ctx, 0);
	}

	inline const uint8_t *CurrentRow() const noexcept
	{
		return TupleDataCollectionGetRowConst(cur_tdc, row_in_seg);
	}

	inline const TupleDataCollection *CurrentTdc() const noexcept
	{
		return cur_tdc;
	}

	bool Advance(ExecCtx &ctx)
	{
		if (exhausted)
			return false;
		++row_in_seg;
		if (row_in_seg < cur_seg_rows)
			return true;
		return LoadSegment(ctx, seg_idx + 1);
	}

	void Close() noexcept
	{
		ReleaseCurrentSegment();
		if (run_ptr != nullptr)
		{
			if (retire_on_advance && seg_table != nullptr && DsaPointerIsValid(run_ptr->arena_dp))
			{
				for (uint32_t s = 0; s < run_ptr->seg_count; ++s)
					RetireOrderSegEntry(dsa, budget, run_ptr->arena_dp, seg_table[s]);
				run_ptr->retired = 1;
			}
			seg_idx = run_ptr->seg_count;
		}
		exhausted = true;
	}
};

/* -------------------------------------------------------------------------
 * Pinned random-access view over a resident OrderRunDesc (for Merge Path).
 * ------------------------------------------------------------------------- */
struct OrderPinnedSeg {
	dsa_pointer                        arena_dp = InvalidDsaPointer;
	buffer::YaapSharedSegmentReadLease lease{};
	const TupleDataCollection         *tdc = nullptr;
	uint64_t                           prefix_row_offset = 0;
	uint32_t                           row_count = 0;
	bool                               leased = false;
};

struct OrderPinnedRunView {
	dsa_area                *dsa = nullptr;
	PgVector<OrderPinnedSeg> segs;
	uint64_t                 total_rows = 0;

	~OrderPinnedRunView() noexcept
	{
		Release();
	}

	void Pin(ExecCtx &ctx, const OrderRunDesc &run)
	{
		Release();
		dsa = ctx.dsa;
		if (!DsaPointerIsValid(run.seg_table_dp) || run.seg_count == 0)
			return;
		const auto *table = static_cast<const OrderRunSegEntry *>(
			dsa_get_address(ctx.dsa, run.seg_table_dp));
		segs.reserve(run.seg_count);
		uint64_t prefix = 0;
		for (uint32_t s = 0; s < run.seg_count; ++s)
		{
			if (table[s].retired != 0 || !table[s].handle.IsValid())
				continue;
			auto *seg = static_cast<buffer::YaapSharedSegmentDesc *>(
				dsa_get_address(ctx.dsa, table[s].seg_desc_dp));
			if (seg == nullptr)
				continue;
			OrderPinnedSeg ps{};
			ps.arena_dp = run.arena_dp;
			AcquireOrderSegmentRead(ctx, run.arena_dp, seg, table[s].handle, &ps.lease);
			ps.leased = true;
			ps.tdc = static_cast<const TupleDataCollection *>(ps.lease.data);
			ps.row_count = pg_atomic_read_u32(
				const_cast<pg_atomic_uint32 *>(&ps.tdc->row_count));
			ps.prefix_row_offset = prefix;
			if (ps.row_count > 0)
			{
				prefix += ps.row_count;
				segs.push_back(ps);
			}
			else
			{
				buffer::YaapSharedSegmentReleaseRead(ctx.dsa, ps.arena_dp, &ps.lease);
			}
		}
		total_rows = prefix;
	}

	void Release() noexcept
	{
		if (dsa != nullptr)
		{
			for (auto &ps : segs)
			{
				if (ps.leased)
				{
					buffer::YaapSharedSegmentReleaseRead(dsa, ps.arena_dp, &ps.lease);
					ps.leased = false;
				}
			}
		}
		segs.clear();
		total_rows = 0;
	}

	inline void GetRow(uint64_t idx,
	                   const TupleDataCollection *&out_tdc,
	                   const uint8_t *&out_row) const noexcept
	{
		if (segs.size() == 1)
		{
			out_tdc = segs[0].tdc;
			out_row = TupleDataCollectionGetRowConst(segs[0].tdc, static_cast<uint32_t>(idx));
			return;
		}
		size_t lo = 0;
		size_t hi = segs.size();
		while (lo + 1 < hi)
		{
			const size_t mid = lo + ((hi - lo) >> 1);
			if (segs[mid].prefix_row_offset <= idx)
				lo = mid;
			else
				hi = mid;
		}
		const OrderPinnedSeg &ps = segs[lo];
		out_tdc = ps.tdc;
		out_row = TupleDataCollectionGetRowConst(
			ps.tdc, static_cast<uint32_t>(idx - ps.prefix_row_offset));
	}
};

static inline uint64_t
EncodeTdcRowPrefix8(const PrefixSortPlan &plan8,
                    const TupleDataLayout *layout,
                    const TupleDataCollection *tdc,
                    const uint8_t *row) noexcept
{
	uint64_t w[1] = {0};
	const char *heap = (tdc != nullptr)
		? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(tdc))
		: nullptr;
	plan8.EncodeTdcRow<1>(layout, heap, row, w);
	return w[0];
}

/* -------------------------------------------------------------------------
 * OPERATOR_WORK Task 1: Multi-round K-way Merge Groups (fan-in <= 32).
 * ------------------------------------------------------------------------- */
static void
ExecuteMergeGroupTask(ExecCtx &ctx,
                      OrderSharedPayload *shared,
                      const TupleDataLayout *layout,
                      dsa_pointer layout_dp,
                      const SortKeyDesc *eff_keys,
                      uint16_t eff_n_keys,
                      uint32_t group_idx)
{
	auto *active_runs = static_cast<OrderRunDesc *>(dsa_get_address(ctx.dsa, shared->active_runs_dp));
	auto *next_runs = static_cast<OrderRunDesc *>(dsa_get_address(ctx.dsa, shared->next_runs_dp));
	const uint32_t start = group_idx * kMaxMergeFanIn;
	if (start >= shared->active_run_count)
		return;
	const uint32_t end = std::min<uint32_t>(start + kMaxMergeFanIn, shared->active_run_count);
	const uint32_t k = end - start;

	if (k == 1)
	{
		/* Zero-copy pass-through for singleton tail group. */
		next_runs[group_idx] = active_runs[start];
		active_runs[start].first_seg_dp = InvalidDsaPointer;
		active_runs[start].seg_table_dp = InvalidDsaPointer;
		active_runs[start].seg_count = 0;
		active_runs[start].retired = 1;
		return;
	}

	const PrefixSortPlan plan8 = PrefixSortPlan::Build(
		layout, eff_keys, eff_n_keys, nullptr, nullptr, nullptr, 1);

	OrderStreamingRunCursor cursors[kMaxMergeFanIn];
	PrefixLoserTree<kMaxMergeFanIn> tree;
	tree.Init(k, plan8.is_fully_normalized);

	for (uint32_t i = 0; i < k; ++i)
	{
		cursors[i].Open(ctx, active_runs[start + i], /*retire_on_advance=*/true);
		if (!cursors[i].exhausted)
		{
			const uint64_t w0 = EncodeTdcRowPrefix8(
				plan8, layout, cursors[i].CurrentTdc(), cursors[i].CurrentRow());
			tree.SetLeaf(i, w0, false);
		}
		else
		{
			tree.SetLeaf(i, 0, true);
		}
	}

	auto exact_cmp = [&](uint32_t a, uint32_t b) -> int {
		return CompareTdcRowsExact(
			layout, eff_keys, eff_n_keys, plan8.tiebreak_start_key,
			cursors[a].CurrentTdc(), cursors[a].CurrentRow(),
			cursors[b].CurrentTdc(), cursors[b].CurrentRow());
	};
	tree.Build(exact_cmp);

	auto *budget = ResolveBufferState(ctx);
	buffer::YaapSegmentedTdc writer{};
	OrderRunSegTracker tracker;
	InitOrderSegmentedWriter(ctx, shared->arena_dp, layout, layout_dp, writer);
	ScopedOrderWriterGuard writer_guard{ctx.dsa, budget, &writer, false};

	uint64_t copied = 0;
	while (!tree.IsExhausted())
	{
		if (PipelineCancelRequestedEvery(ctx, copied))
			return;
		const uint32_t w = tree.Winner();
		const TupleDataCollection *src_tdc = cursors[w].CurrentTdc();
		const uint8_t *src_row = cursors[w].CurrentRow();
		const uint32_t req_heap = TupleDataCollectionRequiredHeapBytesForRow(layout, src_tdc, src_row);

		TupleDataCollection *dst_tdc = nullptr;
		uint8_t *dst_row = nullptr;
		AcquireOrderTdcAppendSlot(ctx, budget, writer, req_heap, &dst_tdc, &dst_row);
		tracker.RecordRow(writer);
		CopyTdcRowToTdc(layout, src_tdc, src_row, dst_tdc, dst_row);
		++copied;

		if (cursors[w].Advance(ctx))
		{
			const uint64_t w0 = EncodeTdcRowPrefix8(
				plan8, layout, cursors[w].CurrentTdc(), cursors[w].CurrentRow());
			tree.SetLeaf(w, w0, false);
		}
		else
		{
			tree.SetLeaf(w, 0, true);
		}
		tree.Replay(w, exact_cmp);
	}

	for (uint32_t i = 0; i < k; ++i)
		cursors[i].Close();

	buffer::YaapSegmentedTdcSealPublish(ctx.dsa, &writer);
	auto *first_seg = writer.first.IsValid()
		? buffer::YaapSharedSegmentResolve(ctx.dsa, writer.arena_dp, writer.first)
		: nullptr;
	if (first_seg != nullptr)
		SpillOrderRunSegments(ctx, writer.arena_dp, first_seg->self_dp, false);

	next_runs[group_idx] = BuildOrderRunDescFromWriter(ctx, writer, tracker);
	writer_guard.committed = true;
}

/* -------------------------------------------------------------------------
 * OPERATOR_WORK Task 2: Parallel K-way Merge Path (K <= 32 resident runs).
 * ------------------------------------------------------------------------- */
static void
ExecuteMergePathTask(ExecCtx &ctx,
                     OrderSharedPayload *shared,
                     const TupleDataLayout *layout,
                     dsa_pointer layout_dp,
                     const SortKeyDesc *eff_keys,
                     uint16_t eff_n_keys,
                     uint32_t part_idx)
{
	const uint32_t k = shared->active_run_count;
	const uint32_t num_parts = shared->merged_part_count;
	if (part_idx >= num_parts || k == 0 || k > kMaxMergeFanIn)
		return;

	auto *active_runs = static_cast<OrderRunDesc *>(dsa_get_address(ctx.dsa, shared->active_runs_dp));
	auto *merged_parts = static_cast<OrderRunDesc *>(dsa_get_address(ctx.dsa, shared->merged_parts_dp));

	const uint64_t total_rows = shared->total_rows;
	const uint64_t rank_start = (total_rows * part_idx) / num_parts;
	const uint64_t rank_end = (total_rows * (part_idx + 1)) / num_parts;
	if (rank_start >= rank_end)
	{
		merged_parts[part_idx] = OrderRunDesc{};
		return;
	}

	const PrefixSortPlan plan8 = PrefixSortPlan::Build(
		layout, eff_keys, eff_n_keys, nullptr, nullptr, nullptr, 1);

	OrderPinnedRunView views[kMaxMergeFanIn];
	uint64_t lengths[kMaxMergeFanIn]{};
	for (uint32_t r = 0; r < k; ++r)
	{
		views[r].Pin(ctx, active_runs[r]);
		lengths[r] = views[r].total_rows;
	}

	auto row_cmp = [&](uint32_t ra, uint64_t ia, uint32_t rb, uint64_t ib) -> int {
		const TupleDataCollection *ta = nullptr;
		const TupleDataCollection *tb = nullptr;
		const uint8_t *row_a = nullptr;
		const uint8_t *row_b = nullptr;
		views[ra].GetRow(ia, ta, row_a);
		views[rb].GetRow(ib, tb, row_b);
		const uint64_t wa = EncodeTdcRowPrefix8(plan8, layout, ta, row_a);
		const uint64_t wb = EncodeTdcRowPrefix8(plan8, layout, tb, row_b);
		if (wa != wb)
			return wa < wb ? -1 : 1;
		if (plan8.is_fully_normalized)
			return 0;
		return CompareTdcRowsExact(
			layout, eff_keys, eff_n_keys, plan8.tiebreak_start_key,
			ta, row_a, tb, row_b);
	};

	uint64_t cuts_start[kMaxMergeFanIn]{};
	uint64_t cuts_end[kMaxMergeFanIn]{};
	ComputeKWayRankSplit<kMaxMergeFanIn>(k, lengths, rank_start, cuts_start, row_cmp);
	ComputeKWayRankSplit<kMaxMergeFanIn>(k, lengths, rank_end, cuts_end, row_cmp);

	uint64_t pos[kMaxMergeFanIn]{};
	const TupleDataCollection *cur_tdc[kMaxMergeFanIn]{};
	const uint8_t *cur_row[kMaxMergeFanIn]{};

	PrefixLoserTree<kMaxMergeFanIn> tree;
	tree.Init(k, plan8.is_fully_normalized);
	for (uint32_t r = 0; r < k; ++r)
	{
		pos[r] = cuts_start[r];
		if (pos[r] < cuts_end[r])
		{
			views[r].GetRow(pos[r], cur_tdc[r], cur_row[r]);
			const uint64_t w0 = EncodeTdcRowPrefix8(plan8, layout, cur_tdc[r], cur_row[r]);
			tree.SetLeaf(r, w0, false);
		}
		else
		{
			tree.SetLeaf(r, 0, true);
		}
	}

	auto exact_cmp = [&](uint32_t a, uint32_t b) -> int {
		return CompareTdcRowsExact(
			layout, eff_keys, eff_n_keys, plan8.tiebreak_start_key,
			cur_tdc[a], cur_row[a], cur_tdc[b], cur_row[b]);
	};
	tree.Build(exact_cmp);

	auto *budget = ResolveBufferState(ctx);
	buffer::YaapSegmentedTdc writer{};
	OrderRunSegTracker tracker;
	InitOrderSegmentedWriter(ctx, shared->arena_dp, layout, layout_dp, writer);
	ScopedOrderWriterGuard writer_guard{ctx.dsa, budget, &writer, false};

	uint64_t copied = 0;
	while (!tree.IsExhausted())
	{
		if (PipelineCancelRequestedEvery(ctx, copied))
			return;
		const uint32_t w = tree.Winner();
		const uint32_t req_heap = TupleDataCollectionRequiredHeapBytesForRow(
			layout, cur_tdc[w], cur_row[w]);
		TupleDataCollection *dst_tdc = nullptr;
		uint8_t *dst_row = nullptr;
		AcquireOrderTdcAppendSlot(ctx, budget, writer, req_heap, &dst_tdc, &dst_row);
		tracker.RecordRow(writer);
		CopyTdcRowToTdc(layout, cur_tdc[w], cur_row[w], dst_tdc, dst_row);
		++copied;

		++pos[w];
		if (pos[w] < cuts_end[w])
		{
			views[w].GetRow(pos[w], cur_tdc[w], cur_row[w]);
			const uint64_t w0 = EncodeTdcRowPrefix8(plan8, layout, cur_tdc[w], cur_row[w]);
			tree.SetLeaf(w, w0, false);
		}
		else
		{
			tree.SetLeaf(w, 0, true);
		}
		tree.Replay(w, exact_cmp);
	}

	for (uint32_t r = 0; r < k; ++r)
		views[r].Release();

	buffer::YaapSegmentedTdcSealPublish(ctx.dsa, &writer);
	auto *first_seg = writer.first.IsValid()
		? buffer::YaapSharedSegmentResolve(ctx.dsa, writer.arena_dp, writer.first)
		: nullptr;
	if (first_seg != nullptr)
		SpillOrderRunSegments(ctx, writer.arena_dp, first_seg->self_dp, false);

	merged_parts[part_idx] = BuildOrderRunDescFromWriter(ctx, writer, tracker);
	writer_guard.committed = true;
}

}  /* namespace */

/* -------------------------------------------------------------------------
 * OrderMergeStreamState (owned by OrderLocalSourceState during GetData)
 * ------------------------------------------------------------------------- */
struct OrderMergeStreamState {
	bool                            sequential_mode = true;
	PgVector<SortKeyDesc>           synth_keys;
	const SortKeyDesc              *eff_keys = nullptr;
	uint16_t                        eff_n_keys = 0;
	PrefixSortPlan                  plan8{};

	/* Sequential mode: scans runs[0..seq_run_count) in order */
	OrderRunDesc                   *seq_runs = nullptr;
	uint32_t                        seq_run_count = 0;
	uint32_t                        seq_run_idx = 0;
	OrderStreamingRunCursor         seq_cursor;

	/* K-way streaming merge mode: merges active_runs[0..k_count) */
	uint32_t                        k_count = 0;
	OrderStreamingRunCursor         k_cursors[kMaxMergeFanIn];
	PrefixLoserTree<kMaxMergeFanIn> k_tree;

	void CloseAll() noexcept
	{
		if (sequential_mode)
		{
			seq_cursor.Close();
			if (seq_runs != nullptr && seq_cursor.dsa != nullptr)
			{
				for (uint32_t r = seq_run_idx + 1; r < seq_run_count; ++r)
				{
					OrderRunDesc &rem = seq_runs[r];
					if (!rem.retired && DsaPointerIsValid(rem.seg_table_dp) &&
					    DsaPointerIsValid(rem.arena_dp))
					{
						auto *table = static_cast<OrderRunSegEntry *>(
							dsa_get_address(seq_cursor.dsa, rem.seg_table_dp));
						if (table != nullptr)
						{
							for (uint32_t s = 0; s < rem.seg_count; ++s)
								RetireOrderSegEntry(
									seq_cursor.dsa, seq_cursor.budget, rem.arena_dp, table[s]);
						}
					}
					rem.retired = 1;
				}
			}
			seq_run_idx = seq_run_count;
		}
		else
		{
			for (uint32_t i = 0; i < k_count; ++i)
				k_cursors[i].Close();
			k_count = 0;
		}
	}

	~OrderMergeStreamState() noexcept
	{
		CloseAll();
	}
};

OrderLocalSourceState::~OrderLocalSourceState()
{
	stream.reset();
	if (tie_anchor != nullptr)
	{
		pfree(tie_anchor);
		tie_anchor = nullptr;
	}
}

/* -------------------------------------------------------------------------
 * ExecOrder implementation
 * ------------------------------------------------------------------------- */
int
ExecOrder::MaxThreads(ExecCtx &ctx) const
{
	return static_cast<int>(ExecutionWorkerCount(ctx));
}

void
ExecOrder::InitializeSharedSinkState(ExecCtx &ctx)
{
	dsa_pointer shared_payload_dp = LoadSharedPayloadFromDescriptor(this);
	if (!DsaPointerIsValid(shared_payload_dp))
		shared_payload_dp = shared_payload_dp_;
	if (DsaPointerIsValid(shared_payload_dp))
		return;

	shared_payload_dp = yaap::postgres::InvokePgKernelCall([&]() {
		return dsa_allocate0(ctx.dsa, sizeof(OrderSharedPayload));
	});
	auto *shared = static_cast<OrderSharedPayload *>(
		dsa_get_address(ctx.dsa, shared_payload_dp));
	pg_atomic_init_u64(&shared->runs_head, InvalidDsaPointer);
	shared->arena_dp = SelectOrderSegmentArena(ctx);
	shared->active_runs_dp = InvalidDsaPointer;
	shared->next_runs_dp = InvalidDsaPointer;
	shared->merged_parts_dp = InvalidDsaPointer;
	shared->active_run_count = 0;
	shared->next_run_count = 0;
	shared->merged_part_count = 0;
	shared->total_rows = 0;
	shared->phase = OrderSourcePhase::INIT;
	shared->finalized = false;
	shared->use_merged_parts = false;

	shared_payload_dp_ = shared_payload_dp;
	StoreSharedPayloadOnDescriptor(this, shared_payload_dp);
}

std::unique_ptr<GlobalSinkState>
ExecOrder::GetGlobalSinkState(ExecCtx &ctx)
{
	auto state = std::make_unique<OrderGlobalState>();
	state->dsa = ctx.dsa;
	state->n_sort_keys = n_sort_keys_;
	state->payload_layout_dp = payload_layout_dp_;
	state->shared_payload_dp = LoadSharedPayloadFromDescriptor(this);
	if (!DsaPointerIsValid(state->shared_payload_dp))
		state->shared_payload_dp = shared_payload_dp_;
	state->max_rows = max_rows_;
	state->sort_keys = sort_keys_;
	state->key_layout = key_layout_;
	state->payload_layout = payload_layout_;
	if (DsaPointerIsValid(state->shared_payload_dp))
		state->shared_payload = static_cast<OrderSharedPayload *>(
			dsa_get_address(ctx.dsa, state->shared_payload_dp));
	return state;
}

std::unique_ptr<LocalSinkState>
ExecOrder::GetLocalSinkState(ExecCtx &ctx, GlobalSinkState &gstate)
{
	auto &global = static_cast<OrderGlobalState &>(gstate);
	if (global.shared_payload == nullptr)
		YAAP_ERROR("pg_yaap: order sink payload not initialized");

	auto local = std::make_unique<OrderLocalSinkState>();
	auto *budget = ResolveBufferState(ctx);
	const uint64_t workers = std::max<uint64_t>(1u, ExecutionWorkerCount(ctx));
	if (budget != nullptr && budget->soft_limit > 0)
	{
		const uint64_t share = budget->soft_limit / (workers * 4u);
		local->flush_bytes_threshold = static_cast<size_t>(
			std::clamp<uint64_t>(share, kLocalRunMinBytes, kLocalRunMaxBytes));
	}
	else
	{
		local->flush_bytes_threshold = 8u * 1024u * 1024u;
	}
	return local;
}

SinkResultType
ExecOrder::SinkChunk(ExecCtx &ctx, PipelineChunk &in, OperatorSinkInput &input)
{
	auto &global = static_cast<OrderGlobalState &>(input.global_state);
	auto &local = static_cast<OrderLocalSinkState &>(input.local_state);

	if (global.shared_payload == nullptr || global.payload_layout == nullptr)
		YAAP_ERROR("pg_yaap: order sink payload not initialized");
	if (in.count == 0)
		return SinkResultType::NEED_MORE_INPUT;
	if (PipelineCancelRequested(ctx))
		return SinkResultType::FINISHED;

	const TupleDataLayout *layout = global.payload_layout;
	const size_t row_w = layout->row_width;

	LocalTdcGroupJitSlot *jit_slot = (!in.has_selection && pg_yaap_jit_is_enabled())
		? ResolveTdcGroupJitSlot(layout, in.count)
		: nullptr;
	YaapColumnSliceABI in_slices[kMaxTdcGroupJitCols];
	const bool use_jit_scatter = (jit_slot != nullptr && jit_slot->scatter_init_fn != nullptr);
	if (use_jit_scatter)
	{
		for (uint16_t c = 0; c < jit_slot->num_in_cols; ++c)
			in_slices[c] = yaap::core::jit::BindReadColumnSlice(in, jit_slot->in_slots[c]);
		const size_t want_cap = local.row_bytes.size() + static_cast<size_t>(in.count) * row_w;
		if (local.row_bytes.capacity() < want_cap && want_cap <= local.flush_bytes_threshold + row_w * 64u)
			local.row_bytes.reserve(want_cap);
	}

	for (uint16_t row_idx = 0; row_idx < in.count; ++row_idx)
	{
		if (PipelineCancelRequestedEvery(ctx, row_idx))
			return SinkResultType::FINISHED;

		if (use_jit_scatter)
		{
			if (local.row_count > 0 &&
			    (local.row_count >= kLocalRunMaxRows ||
			     local.row_bytes.size() + local.str_heap.size() + row_w >= local.flush_bytes_threshold ||
			     (local.row_count >= 4096u && (row_idx & 63u) == 0u && RuntimeOverSoftMemoryLimit(ctx))))
			{
				FlushLocalRunToShared(ctx, global, local);
			}
			const size_t base = local.row_bytes.size();
			local.row_bytes.resize(base + row_w);
			if (jit_slot->scatter_init_fn(in_slices, row_idx, local.row_bytes.data() + base) > 0)
			{
				++local.row_count;
				continue;
			}
			local.row_bytes.resize(base);
		}

		const uint32_t row_str_bytes =
			TupleDataCollectionRequiredHeapBytesForChunkRow(layout, in, row_idx);
		if (local.row_count > 0 &&
		    (local.row_count >= kLocalRunMaxRows ||
		     local.row_bytes.size() + local.str_heap.size() + row_w + row_str_bytes >= local.flush_bytes_threshold ||
		     local.str_heap.size() + static_cast<size_t>(row_str_bytes) > UINT32_MAX - 1024ULL ||
		     (local.row_count >= 4096u && (row_idx & 63u) == 0u && RuntimeOverSoftMemoryLimit(ctx))))
		{
			FlushLocalRunToShared(ctx, global, local);
		}
		ScatterChunkRowToOrderLocal(layout, in, row_idx, local);
	}

	if (local.row_count >= kLocalRunMaxRows ||
	    local.row_bytes.size() + local.str_heap.size() >= local.flush_bytes_threshold)
	{
		FlushLocalRunToShared(ctx, global, local);
	}

	return SinkResultType::NEED_MORE_INPUT;
}

SinkCombineResultType
ExecOrder::FinishLocalSink(ExecCtx &ctx, OperatorSinkCombineInput &input)
{
	if (input.local_state == nullptr)
		return SinkCombineResultType::FINISHED;
	auto &global = static_cast<OrderGlobalState &>(input.global_state);
	auto &local = static_cast<OrderLocalSinkState &>(*input.local_state);
	if (local.row_count > 0 && !PipelineCancelRequested(ctx))
		FlushLocalRunToShared(ctx, global, local);
	return SinkCombineResultType::FINISHED;
}

SinkCombineResultType
ExecOrder::Combine(ExecCtx &ctx, OperatorSinkCombineInput &input)
{
	(void) ctx;
	(void) input;
	return SinkCombineResultType::FINISHED;
}

SinkFinalizeType
ExecOrder::Finalize(ExecCtx &ctx, GlobalSinkState &gstate)
{
	auto &global = static_cast<OrderGlobalState &>(gstate);
	OrderSharedPayload *shared = global.shared_payload;
	if (shared == nullptr)
		return SinkFinalizeType::READY;

	const dsa_pointer head = static_cast<dsa_pointer>(
		pg_atomic_exchange_u64(&shared->runs_head, InvalidDsaPointer));

	uint32_t run_count = 0;
	for (dsa_pointer dp = head; DsaPointerIsValid(dp);)
	{
		const auto *node = static_cast<const OrderSortedRunNode *>(dsa_get_address(ctx.dsa, dp));
		if (node == nullptr)
			break;
		++run_count;
		dp = node->next;
	}

	uint64_t total_rows = 0;
	if (run_count > 0)
	{
		shared->active_runs_dp = yaap::postgres::InvokePgKernelCall([&]() {
			return dsa_allocate0(ctx.dsa, static_cast<size_t>(run_count) * sizeof(OrderRunDesc));
		});
		auto *arr = static_cast<OrderRunDesc *>(dsa_get_address(ctx.dsa, shared->active_runs_dp));
		uint32_t idx = 0;
		for (dsa_pointer dp = head; DsaPointerIsValid(dp);)
		{
			auto *node = static_cast<OrderSortedRunNode *>(dsa_get_address(ctx.dsa, dp));
			const dsa_pointer next_dp = node->next;
			arr[idx++] = node->run;
			total_rows += node->run.row_count;
			dsa_free(ctx.dsa, dp);
			dp = next_dp;
		}
		shared->active_run_count = idx;
	}
	else
	{
		shared->active_runs_dp = InvalidDsaPointer;
		shared->active_run_count = 0;
	}
	shared->total_rows = total_rows;
	shared->phase = OrderSourcePhase::INIT;
	shared->use_merged_parts = false;
	shared->finalized = true;
	return SinkFinalizeType::READY;
}

SourceWavePlan
ExecOrder::PlanNextSourceWave(ExecCtx &ctx,
                              uint32_t max_prep_workers,
                              uint32_t max_emit_workers,
                              bool sink_saturated)
{
	(void) max_emit_workers;
	dsa_pointer sp_dp = LoadSharedPayloadFromDescriptor(this);
	if (!DsaPointerIsValid(sp_dp))
		sp_dp = shared_payload_dp_;
	if (!DsaPointerIsValid(sp_dp))
		return {0, 0, 0, true, false};

	auto *shared = static_cast<OrderSharedPayload *>(dsa_get_address(ctx.dsa, sp_dp));
	if (shared == nullptr || !shared->finalized)
		return {0, 0, 0, true, false};

	auto *budget = ResolveBufferState(ctx);
	if (sink_saturated || shared->phase == OrderSourcePhase::COMPLETE ||
	    shared->phase == OrderSourcePhase::EMIT_STREAM)
	{
		RetireOrderRunArray(ctx, budget, shared->active_runs_dp, shared->active_run_count);
		RetireOrderRunArray(ctx, budget, shared->next_runs_dp, shared->next_run_count);
		RetireOrderRunArray(ctx, budget, shared->merged_parts_dp, shared->merged_part_count);
		shared->phase = OrderSourcePhase::COMPLETE;
		return {0, 0, 0, true, false};
	}

	/* Complete previous preparation wave transition */
	if (shared->phase == OrderSourcePhase::MERGE_GROUPS)
	{
		RetireOrderRunArray(ctx, budget, shared->active_runs_dp, shared->active_run_count);
		shared->active_runs_dp = shared->next_runs_dp;
		shared->active_run_count = shared->next_run_count;
		shared->next_runs_dp = InvalidDsaPointer;
		shared->next_run_count = 0;
	}
	else if (shared->phase == OrderSourcePhase::MERGE_PATH)
	{
		RetireOrderRunArray(ctx, budget, shared->active_runs_dp, shared->active_run_count);
		shared->use_merged_parts = true;
		shared->phase = OrderSourcePhase::EMIT_STREAM;
		return {1, 1, 0, true, false};
	}

	/* Resolve runtime LIMIT / OFFSET parameters to decide early exit or Merge Path eligibility */
	bool eff_has_limit = has_limit_;
	uint64_t eff_limit_count = has_limit_ ? limit_count_ : 0;
	uint64_t eff_limit_offset = limit_offset_;
	if (limit_param_slot_ != UINT16_MAX)
	{
		bool is_null = false;
		uint64_t val = 0;
		ResolveRuntimeLimitParam(ctx.runtime_params, limit_param_slot_, false, is_null, val);
		eff_has_limit = !is_null;
		eff_limit_count = is_null ? 0 : val;
	}
	if (offset_param_slot_ != UINT16_MAX)
	{
		bool is_null = false;
		uint64_t val = 0;
		ResolveRuntimeLimitParam(ctx.runtime_params, offset_param_slot_, true, is_null, val);
		eff_limit_offset = is_null ? 0 : val;
	}

	if (shared->total_rows == 0 || shared->active_run_count == 0 ||
	    (eff_has_limit && eff_limit_count == 0))
	{
		RetireOrderRunArray(ctx, budget, shared->active_runs_dp, shared->active_run_count);
		shared->phase = OrderSourcePhase::COMPLETE;
		return {0, 0, 0, true, false};
	}

	const auto *arena = DsaPointerIsValid(shared->arena_dp)
		? buffer::YaapSharedSegmentArenaResolve(ctx.dsa, shared->arena_dp)
		: nullptr;
	const uint64_t seg_size = (arena != nullptr && arena->segment_size > 0)
		? arena->segment_size
		: (1024ULL * 1024ULL);

	/* Wave 1: Multi-round parallel K-way Merge Groups when active_run_count > 32 */
	if (shared->active_run_count > kMaxMergeFanIn)
	{
		const uint32_t groups = (shared->active_run_count + kMaxMergeFanIn - 1u) / kMaxMergeFanIn;
		shared->next_runs_dp = yaap::postgres::InvokePgKernelCall([&]() {
			return dsa_allocate0(ctx.dsa, static_cast<size_t>(groups) * sizeof(OrderRunDesc));
		});
		shared->next_run_count = groups;
		shared->phase = OrderSourcePhase::MERGE_GROUPS;
		uint32_t conc = std::max<uint32_t>(1u, std::min<uint32_t>(groups, max_prep_workers));
		if (budget != nullptr && budget->soft_limit > 0)
		{
			const uint64_t per_worker_pin_bytes = (kMaxMergeFanIn + 2ULL) * seg_size;
			const uint32_t mem_cap_conc = static_cast<uint32_t>(std::min<uint64_t>(
				UINT32_MAX, std::max<uint64_t>(1ULL, budget->soft_limit / per_worker_pin_bytes)));
			conc = std::max<uint32_t>(1u, std::min<uint32_t>(conc, mem_cap_conc));
		}
		return {groups, conc, kOrderWorkMergeGroups, false, false};
	}

	/* Wave 2: Parallel K-way Merge Path when 2 <= K <= 32, all runs resident, large enough,
	 * no small LIMIT, and 2x dataset + active output segments fit comfortably within soft_limit */
	const bool small_limit = eff_has_limit && (eff_limit_offset + eff_limit_count < kMergePathMinLimit);
	bool all_resident = true;
	uint64_t total_run_bytes = 0;
	if (shared->active_run_count >= 2 && max_prep_workers > 1 &&
	    shared->total_rows >= kMergePathMinRows && !small_limit &&
	    DsaPointerIsValid(shared->active_runs_dp))
	{
		const auto *runs = static_cast<const OrderRunDesc *>(
			dsa_get_address(ctx.dsa, shared->active_runs_dp));
		for (uint32_t i = 0; i < shared->active_run_count; ++i)
		{
			if (runs[i].has_spilled != 0 || runs[i].retired != 0)
			{
				all_resident = false;
				break;
			}
			const auto *seg_table = DsaPointerIsValid(runs[i].seg_table_dp)
				? static_cast<const OrderRunSegEntry *>(dsa_get_address(ctx.dsa, runs[i].seg_table_dp))
				: nullptr;
			if (seg_table == nullptr)
			{
				all_resident = false;
				break;
			}
			for (uint32_t s = 0; s < runs[i].seg_count; ++s)
			{
				if (seg_table[s].retired != 0 || !seg_table[s].handle.IsValid())
				{
					all_resident = false;
					break;
				}
				const auto *seg = static_cast<const buffer::YaapSharedSegmentDesc *>(
					dsa_get_address(ctx.dsa, seg_table[s].seg_desc_dp));
				if (seg == nullptr ||
				    seg->generation != seg_table[s].handle.generation ||
				    pg_atomic_read_u32(const_cast<pg_atomic_uint32 *>(&seg->state)) !=
				    static_cast<uint32_t>(buffer::YaapSharedSegmentState::PUBLISHED))
				{
					all_resident = false;
					break;
				}
				total_run_bytes += seg->capacity;
			}
			if (!all_resident)
				break;
		}
	}
	else
	{
		all_resident = false;
	}

	if (all_resident)
	{
		const uint32_t parts = std::min<uint32_t>(
			max_prep_workers,
			static_cast<uint32_t>(std::max<uint64_t>(2u, shared->total_rows / 16384u)));
		const bool fits_budget = (budget == nullptr || budget->soft_limit == 0) ||
			(!buffer::YaapBufferOverSoftLimit(budget) &&
			 pg_atomic_read_u64(&budget->resident_bytes) + total_run_bytes +
			 static_cast<uint64_t>(parts) * seg_size <= budget->soft_limit);
		if (fits_budget)
		{
			shared->merged_parts_dp = yaap::postgres::InvokePgKernelCall([&]() {
				return dsa_allocate0(ctx.dsa, static_cast<size_t>(parts) * sizeof(OrderRunDesc));
			});
			shared->merged_part_count = parts;
			shared->phase = OrderSourcePhase::MERGE_PATH;
			return {parts, parts, kOrderWorkMergePath, false, false};
		}
	}

	/* Wave 3: Single-stream ordered emission directly from active_runs (pins at most K segments) */
	shared->use_merged_parts = false;
	shared->phase = OrderSourcePhase::EMIT_STREAM;
	return {1, 1, 0, true, false};
}

void
ExecOrder::ExecuteOperatorWorkTask(ExecCtx &ctx,
                                   uint8_t op_work_kind,
                                   uint16_t generation,
                                   uint32_t task_index,
                                   uint32_t partition_id)
{
	(void) generation;
	(void) partition_id;
	dsa_pointer sp_dp = LoadSharedPayloadFromDescriptor(this);
	if (!DsaPointerIsValid(sp_dp))
		sp_dp = shared_payload_dp_;
	if (!DsaPointerIsValid(sp_dp))
		return;

	auto *shared = static_cast<OrderSharedPayload *>(dsa_get_address(ctx.dsa, sp_dp));
	if (shared == nullptr || payload_layout_ == nullptr)
		return;

	PgVector<SortKeyDesc> synth_keys;
	const SortKeyDesc *eff_keys = nullptr;
	uint16_t eff_n_keys = 0;
	ResolveEffectiveSortKeys(payload_layout_, key_layout_, sort_keys_, n_sort_keys_,
		synth_keys, eff_keys, eff_n_keys);

	if (op_work_kind == kOrderWorkMergeGroups)
	{
		ExecuteMergeGroupTask(ctx, shared, payload_layout_, payload_layout_dp_,
			eff_keys, eff_n_keys, task_index);
	}
	else if (op_work_kind == kOrderWorkMergePath)
	{
		ExecuteMergePathTask(ctx, shared, payload_layout_, payload_layout_dp_,
			eff_keys, eff_n_keys, task_index);
	}
}

std::unique_ptr<GlobalSourceState>
ExecOrder::GetGlobalSourceState(ExecCtx &ctx)
{
	auto state = std::make_unique<OrderGlobalState>();
	state->dsa = ctx.dsa;
	state->n_sort_keys = n_sort_keys_;
	state->payload_layout_dp = payload_layout_dp_;
	state->shared_payload_dp = LoadSharedPayloadFromDescriptor(this);
	if (!DsaPointerIsValid(state->shared_payload_dp))
		state->shared_payload_dp = shared_payload_dp_;

	state->has_limit = has_limit_;
	state->limit_count = has_limit_ ? limit_count_ : 0;
	state->limit_offset = limit_offset_;
	state->limit_with_ties = limit_with_ties_;
	if (limit_param_slot_ != UINT16_MAX)
	{
		bool is_null = false;
		uint64_t val = 0;
		ResolveRuntimeLimitParam(ctx.runtime_params, limit_param_slot_, false, is_null, val);
		state->has_limit = !is_null;
		state->limit_count = is_null ? 0 : val;
	}
	if (offset_param_slot_ != UINT16_MAX)
	{
		bool is_null = false;
		uint64_t val = 0;
		ResolveRuntimeLimitParam(ctx.runtime_params, offset_param_slot_, true, is_null, val);
		state->limit_offset = is_null ? 0 : val;
	}
	state->sort_keys = sort_keys_;
	state->key_layout = key_layout_;
	state->payload_layout = payload_layout_;
	if (DsaPointerIsValid(state->shared_payload_dp))
		state->shared_payload = static_cast<OrderSharedPayload *>(
			dsa_get_address(ctx.dsa, state->shared_payload_dp));
	return state;
}

std::unique_ptr<LocalSourceState>
ExecOrder::GetLocalSourceState(ExecCtx &ctx, GlobalSourceState &gstate)
{
	(void) ctx;
	(void) gstate;
	return std::make_unique<OrderLocalSourceState>();
}

SourceResultType
ExecOrder::GetData(ExecCtx &ctx, PipelineChunk &out, OperatorSourceInput &input)
{
	auto &global = static_cast<OrderGlobalState &>(input.global_state);
	auto &local = static_cast<OrderLocalSourceState &>(input.local_state);
	out.reset();
	if (local.done || global.shared_payload == nullptr || !global.shared_payload->finalized)
		return SourceResultType::FINISHED;

	OrderSharedPayload *shared = global.shared_payload;
	const TupleDataLayout *layout = global.payload_layout;

	if (!local.initialized)
	{
		local.initialized = true;
		if (shared->total_rows == 0 || (global.has_limit && global.limit_count == 0))
		{
			local.done = true;
			return SourceResultType::FINISHED;
		}

		local.stream = std::make_unique<OrderMergeStreamState>();
		auto &st = *local.stream;
		ResolveEffectiveSortKeys(layout, global.key_layout, global.sort_keys, global.n_sort_keys,
			st.synth_keys, st.eff_keys, st.eff_n_keys);
		st.plan8 = PrefixSortPlan::Build(
			layout, st.eff_keys, st.eff_n_keys, nullptr, nullptr, nullptr, 1);

		if (shared->use_merged_parts || shared->active_run_count <= 1)
		{
			st.sequential_mode = true;
			if (shared->use_merged_parts)
			{
				st.seq_runs = DsaPointerIsValid(shared->merged_parts_dp)
					? static_cast<OrderRunDesc *>(dsa_get_address(ctx.dsa, shared->merged_parts_dp))
					: nullptr;
				st.seq_run_count = shared->merged_part_count;
			}
			else
			{
				st.seq_runs = DsaPointerIsValid(shared->active_runs_dp)
					? static_cast<OrderRunDesc *>(dsa_get_address(ctx.dsa, shared->active_runs_dp))
					: nullptr;
				st.seq_run_count = shared->active_run_count;
			}
			st.seq_run_idx = 0;

			/* Fast O(1) whole-run / whole-segment OFFSET skipping */
			auto *budget = ResolveBufferState(ctx);
			while (st.seq_run_idx < st.seq_run_count)
			{
				OrderRunDesc &r = st.seq_runs[st.seq_run_idx];
				if (r.row_count == 0)
				{
					RetireOrderRun(ctx, budget, r);
					++st.seq_run_idx;
					continue;
				}
				if (local.seen_rows + r.row_count <= global.limit_offset)
				{
					local.seen_rows += r.row_count;
					RetireOrderRun(ctx, budget, r);
					++st.seq_run_idx;
					continue;
				}
				/* Enter this run and skip whole segments if possible */
				st.seq_cursor.dsa = ctx.dsa;
				st.seq_cursor.budget = budget;
				st.seq_cursor.run_ptr = &r;
				st.seq_cursor.retire_on_advance = true;
				st.seq_cursor.seg_table = DsaPointerIsValid(r.seg_table_dp)
					? static_cast<OrderRunSegEntry *>(dsa_get_address(ctx.dsa, r.seg_table_dp))
					: nullptr;
				uint32_t start_seg = 0;
				while (start_seg < r.seg_count && st.seq_cursor.seg_table != nullptr)
				{
					const uint32_t seg_rc = st.seq_cursor.seg_table[start_seg].row_count;
					if (local.seen_rows + seg_rc <= global.limit_offset)
					{
						local.seen_rows += seg_rc;
						RetireOrderSegEntry(
							ctx.dsa, budget, r.arena_dp, st.seq_cursor.seg_table[start_seg]);
						++start_seg;
					}
					else
					{
						break;
					}
				}
				if (st.seq_cursor.LoadSegment(ctx, start_seg))
					break;
				r.retired = 1;
				++st.seq_run_idx;
			}

			if (st.seq_run_idx >= st.seq_run_count)
			{
				local.done = true;
				local.stream.reset();
				return SourceResultType::FINISHED;
			}
		}
		else
		{
			st.sequential_mode = false;
			auto *runs = static_cast<OrderRunDesc *>(dsa_get_address(ctx.dsa, shared->active_runs_dp));
			const uint32_t k = std::min<uint32_t>(shared->active_run_count, kMaxMergeFanIn);
			st.k_count = k;
			st.k_tree.Init(k, st.plan8.is_fully_normalized);
			for (uint32_t i = 0; i < k; ++i)
			{
				st.k_cursors[i].Open(ctx, runs[i], /*retire_on_advance=*/true);
				if (!st.k_cursors[i].exhausted)
				{
					const uint64_t w0 = EncodeTdcRowPrefix8(
						st.plan8, layout, st.k_cursors[i].CurrentTdc(), st.k_cursors[i].CurrentRow());
					st.k_tree.SetLeaf(i, w0, false);
				}
				else
				{
					st.k_tree.SetLeaf(i, 0, true);
				}
			}
			auto exact_cmp = [&](uint32_t a, uint32_t b) -> int {
				return CompareTdcRowsExact(
					layout, st.eff_keys, st.eff_n_keys, st.plan8.tiebreak_start_key,
					st.k_cursors[a].CurrentTdc(), st.k_cursors[a].CurrentRow(),
					st.k_cursors[b].CurrentTdc(), st.k_cursors[b].CurrentRow());
			};
			st.k_tree.Build(exact_cmp);
		}
	}

	auto &st = *local.stream;

	auto exact_k_cmp = [&](uint32_t a, uint32_t b) -> int {
		return CompareTdcRowsExact(
			layout, st.eff_keys, st.eff_n_keys, st.plan8.tiebreak_start_key,
			st.k_cursors[a].CurrentTdc(), st.k_cursors[a].CurrentRow(),
			st.k_cursors[b].CurrentTdc(), st.k_cursors[b].CurrentRow());
	};

	auto peek_next = [&](const TupleDataCollection *&out_tdc, const uint8_t *&out_row) -> bool {
		if (st.sequential_mode)
		{
			while (st.seq_cursor.exhausted)
			{
				if (st.seq_run_idx < st.seq_run_count)
					st.seq_runs[st.seq_run_idx].retired = 1;
				++st.seq_run_idx;
				if (st.seq_run_idx >= st.seq_run_count)
					return false;
				st.seq_cursor.Open(ctx, st.seq_runs[st.seq_run_idx], /*retire_on_advance=*/true);
			}
			out_tdc = st.seq_cursor.CurrentTdc();
			out_row = st.seq_cursor.CurrentRow();
			return true;
		}
		if (st.k_tree.IsExhausted())
			return false;
		const uint32_t w = st.k_tree.Winner();
		out_tdc = st.k_cursors[w].CurrentTdc();
		out_row = st.k_cursors[w].CurrentRow();
		return true;
	};

	auto advance_next = [&]() {
		if (st.sequential_mode)
		{
			(void) st.seq_cursor.Advance(ctx);
		}
		else
		{
			const uint32_t w = st.k_tree.Winner();
			if (st.k_cursors[w].Advance(ctx))
			{
				const uint64_t w0 = EncodeTdcRowPrefix8(
					st.plan8, layout, st.k_cursors[w].CurrentTdc(), st.k_cursors[w].CurrentRow());
				st.k_tree.SetLeaf(w, w0, false);
			}
			else
			{
				st.k_tree.SetLeaf(w, 0, true);
			}
			st.k_tree.Replay(w, exact_k_cmp);
		}
	};

	/* Skip remaining OFFSET rows */
	while (local.seen_rows < global.limit_offset)
	{
		yaap::postgres::InvokePgKernelCall([]() { CHECK_FOR_INTERRUPTS(); });
		const TupleDataCollection *tdc = nullptr;
		const uint8_t *row = nullptr;
		if (!peek_next(tdc, row))
		{
			local.done = true;
			local.stream.reset();
			return SourceResultType::FINISHED;
		}
		advance_next();
		++local.seen_rows;
	}

	/* Emit up to one chunk of ordered rows */
	while (out.count < PIPELINE_DEFAULT_CHUNK_SIZE && !out.string_budget_reached())
	{
		yaap::postgres::InvokePgKernelCall([]() { CHECK_FOR_INTERRUPTS(); });
		if (!global.limit_with_ties && global.has_limit &&
		    local.emitted_rows >= global.limit_count)
		{
			local.done = true;
			local.stream.reset();
			break;
		}
		const TupleDataCollection *tdc = nullptr;
		const uint8_t *row = nullptr;
		if (!peek_next(tdc, row))
		{
			local.done = true;
			local.stream.reset();
			if (local.tie_anchor != nullptr)
			{
				pfree(local.tie_anchor);
				local.tie_anchor = nullptr;
			}
			break;
		}
		if (local.tie_anchor != nullptr)
		{
			const int peer_cmp = CompareTdcRowsExact(
				layout, st.eff_keys, st.eff_n_keys, 0,
				local.tie_anchor, TupleDataCollectionGetRowConst(local.tie_anchor, 0),
				tdc, row);
			if (peer_cmp != 0)
			{
				local.done = true;
				local.stream.reset();
				pfree(local.tie_anchor);
				local.tie_anchor = nullptr;
				break;
			}
		}

		Gather(layout, tdc, row, out, out.count++);
		++local.emitted_rows;

		if (global.limit_with_ties && global.has_limit &&
		    local.emitted_rows == global.limit_count && local.tie_anchor == nullptr)
		{
			const uint32_t heap_bytes = TupleDataCollectionRequiredHeapBytesForRow(layout, tdc, row);
			const size_t alloc_bytes = yaap::postgres::InvokePgKernelCall([&]() {
				return TupleDataCollectionCheckedAllocSize(1, layout->row_width, heap_bytes);
			});
			local.tie_anchor = static_cast<TupleDataCollection *>(
				yaap::postgres::InvokePgKernelCall([&]() {
					return MemoryContextAllocZero(ctx.mcxt, alloc_bytes);
				}));
			TupleDataCollectionInit(local.tie_anchor, 1, layout->row_width,
				global.payload_layout_dp, heap_bytes);
			uint8_t *anchor_dst = nullptr;
			if (TupleDataCollectionAppendRow(local.tie_anchor, &anchor_dst) == TDC_INVALID_ROW_INDEX)
				YAAP_ERROR("pg_yaap: order WITH TIES anchor append failed");
			CopyTdcRowToTdc(layout, tdc, row, local.tie_anchor, anchor_dst);
		}

		advance_next();
	}

	return out.count > 0 ? SourceResultType::HAVE_MORE_OUTPUT : SourceResultType::FINISHED;
}

static void
ReleaseOrderSharedResources(ExecCtx &ctx, OrderSharedPayload *shared)
{
	if (shared == nullptr)
		return;
	auto *budget = ResolveBufferState(ctx);

	const dsa_pointer head = static_cast<dsa_pointer>(
		pg_atomic_exchange_u64(&shared->runs_head, InvalidDsaPointer));
	for (dsa_pointer dp = head; DsaPointerIsValid(dp);)
	{
		auto *node = static_cast<OrderSortedRunNode *>(dsa_get_address(ctx.dsa, dp));
		const dsa_pointer next_dp = (node != nullptr) ? node->next : InvalidDsaPointer;
		if (node != nullptr)
			RetireOrderRun(ctx, budget, node->run);
		dsa_free(ctx.dsa, dp);
		dp = next_dp;
	}

	RetireOrderRunArray(ctx, budget, shared->active_runs_dp, shared->active_run_count);
	RetireOrderRunArray(ctx, budget, shared->next_runs_dp, shared->next_run_count);
	RetireOrderRunArray(ctx, budget, shared->merged_parts_dp, shared->merged_part_count);
}

void
ExecOrder::ReleaseAfterConsumerRun(ExecCtx &ctx)
{
	if (ctx.dsa == nullptr)
		return;
	dsa_pointer sp_dp = shared_channel() != nullptr
		? LoadSharedPayloadFromDescriptor(this)
		: shared_payload_dp_;
	if (!DsaPointerIsValid(sp_dp))
		return;
	auto *shared = static_cast<OrderSharedPayload *>(dsa_get_address(ctx.dsa, sp_dp));
	ReleaseOrderSharedResources(ctx, shared);
}

void
ExecOrder::ReleaseAtQueryEnd(ExecCtx &ctx)
{
	if (ctx.dsa == nullptr)
		return;
	dsa_pointer sp_dp = shared_channel() != nullptr
		? LoadSharedPayloadFromDescriptor(this)
		: shared_payload_dp_;
	shared_payload_dp_ = InvalidDsaPointer;
	if (!DsaPointerIsValid(sp_dp))
		return;
	auto *shared = static_cast<OrderSharedPayload *>(dsa_get_address(ctx.dsa, sp_dp));
	ReleaseOrderSharedResources(ctx, shared);
	dsa_free(ctx.dsa, sp_dp);
	ClearSharedPayloadOnDescriptor(this);
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
