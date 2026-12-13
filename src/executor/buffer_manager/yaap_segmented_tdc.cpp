extern "C" {
#include "postgres.h"
#include "utils/elog.h"
}

#include "buffer_manager/yaap_segmented_tdc.hpp"

#include <cstring>

namespace pg_yaap {
namespace buffer {

using namespace pipeline;

namespace {

static constexpr uint32_t kTdcSpillMagic = 0x59415444; /* YATD */

static uint64_t
TdcChecksum(const void *data, size_t bytes)
{
	const auto *ptr = static_cast<const unsigned char *>(data);
	uint64_t hash = UINT64_C(1469598103934665603);
	for (size_t i = 0; i < bytes; ++i)
	{
		hash ^= ptr[i];
		hash *= UINT64_C(1099511628211);
	}
	return hash;
}

static YaapSharedSegmentDesc *
Resolve(dsa_area *dsa, dsa_pointer arena_dp, const YaapSegmentHandle &handle)
{
	return YaapSharedSegmentResolve(dsa, arena_dp, handle);
}

static TupleDataCollection *
ResolveStore(dsa_area *dsa, dsa_pointer arena_dp, const YaapSegmentHandle &handle)
{
	auto *segment = Resolve(dsa, arena_dp, handle);
	return segment == nullptr ? nullptr : static_cast<TupleDataCollection *>(
		dsa_get_address(dsa, segment->payload_dp));
}

static void
AllocateActiveWithGeometry(dsa_area *dsa,
						   YaapBufferSharedState *state,
						   YaapSegmentedTdc *tdc,
						   uint32_t row_cap,
						   uint32_t heap_cap,
						   uint32_t min_seg_capacity)
{
	const YaapSegmentHandle previous = tdc->active;
	const auto handle = YaapSharedSegmentArenaAllocate(dsa, state, tdc->arena_dp,
		tdc->owner_worker, tdc->owner_tag, tdc->zero_payload, min_seg_capacity);
	auto *segment = Resolve(dsa, tdc->arena_dp, handle);
	if (segment == nullptr)
		ereport(ERROR, (errmsg("pg_yaap: segmented TDC successor is missing")));
	const uint64_t required = offsetof(TupleDataCollection, rows) +
		static_cast<uint64_t>(row_cap) * tdc->row_width + heap_cap;
	if (required > segment->capacity)
		ereport(ERROR, (errmsg("pg_yaap: segmented TDC page layout exceeds segment capacity")));
	auto *store = static_cast<TupleDataCollection *>(dsa_get_address(dsa, segment->payload_dp));
	TupleDataCollectionInit(store, row_cap, tdc->row_width,
		tdc->layout_dp, heap_cap);
	if (!tdc->first.IsValid())
		tdc->first = handle;
	if (previous.IsValid())
	{
		auto *previous_segment = Resolve(dsa, tdc->arena_dp, previous);
		if (previous_segment == nullptr)
			ereport(ERROR, (errmsg("pg_yaap: segmented TDC predecessor is missing")));
		previous_segment->chain_next_dp = segment->self_dp;
	}
	tdc->active = handle;
	++tdc->segment_count;
}

static void
NormalizeStandardGeometryIfNeeded(dsa_area *dsa, YaapSegmentedTdc *tdc)
{
	const auto *arena = YaapSharedSegmentArenaResolve(dsa, tdc->arena_dp);
	if (arena == nullptr)
		return;
	const uint64_t fixed_hdr = offsetof(TupleDataCollection, rows);
	const uint64_t std_cap = arena->segment_size;
	if (std_cap <= fixed_hdr + tdc->row_width)
		return;
	const uint64_t cur_req = fixed_hdr +
		static_cast<uint64_t>(tdc->row_capacity) * tdc->row_width + tdc->heap_capacity;
	if (cur_req <= std_cap && tdc->row_capacity > 0)
		return;
	const uint32_t usable = static_cast<uint32_t>(std_cap - fixed_hdr);
	const uint32_t max_rows = usable / tdc->row_width;
	const uint32_t target_rows = std::max<uint32_t>(
		1u, std::min<uint32_t>(max_rows, std::max<uint32_t>(64u, (usable / 4u) / tdc->row_width)));
	tdc->row_capacity = target_rows;
	tdc->heap_capacity = usable - target_rows * tdc->row_width;
}

static void
AllocateActive(dsa_area *dsa, YaapBufferSharedState *state, YaapSegmentedTdc *tdc)
{
	NormalizeStandardGeometryIfNeeded(dsa, tdc);
	AllocateActiveWithGeometry(dsa, state, tdc, tdc->row_capacity, tdc->heap_capacity, 0);
}

static void
SealActive(dsa_area *dsa, YaapSegmentedTdc *tdc)
{
	if (tdc == nullptr || !tdc->active.IsValid())
		return;
	auto *segment = Resolve(dsa, tdc->arena_dp, tdc->active);
	if (segment == nullptr)
		ereport(ERROR, (errmsg("pg_yaap: segmented TDC active segment is missing")));
	/* Spill keeps the active handle as the chain predecessor so a later
	 * append can link a fresh successor.  Its payload is intentionally gone,
	 * so never dereference payload_dp for an already sealed/spilled segment. */
	if (pg_atomic_read_u32(&segment->state) !=
		static_cast<uint32_t>(YaapSharedSegmentState::WRITABLE_LOCAL))
		return;
	auto *store = static_cast<TupleDataCollection *>(dsa_get_address(dsa, segment->payload_dp));
	if (store == nullptr)
		ereport(ERROR, (errmsg("pg_yaap: segmented TDC active store is missing")));
	const uint32_t heap_used = pg_atomic_read_u32(&store->heap_used);
	/* The heap begins after the reserved row area, not after row_count.
	 * A partial tail with strings must retain that gap in its raw image. */
	const uint64_t used = offsetof(TupleDataCollection, rows) +
		static_cast<uint64_t>(heap_used > 0 ? store->row_capacity :
			pg_atomic_read_u32(&store->row_count)) * store->row_width + heap_used;
	if (used > segment->capacity)
		ereport(ERROR, (errmsg("pg_yaap: segmented TDC used bytes exceed segment capacity")));
	segment->used = static_cast<uint32_t>(used);
	const uint32_t state = pg_atomic_read_u32(&segment->state);
	if (state == static_cast<uint32_t>(YaapSharedSegmentState::WRITABLE_LOCAL))
	{
		YaapSharedSegmentSeal(segment);
		YaapSharedSegmentPublish(segment);
	}
}

}  /* namespace */

bool
YaapSegmentedTdcSpill(const TupleDataCollection *tdc, YaapSpillStore *store,
						  YaapSpillExtent *extent)
{
	if (tdc == nullptr || store == nullptr || extent == nullptr)
		return false;
	const uint32_t row_count = pg_atomic_read_u32(
		const_cast<pg_atomic_uint32 *>(&tdc->row_count));
	const uint32_t heap_used = pg_atomic_read_u32(
		const_cast<pg_atomic_uint32 *>(&tdc->heap_used));
	const size_t row_bytes = static_cast<size_t>(row_count) * tdc->row_width;
	const size_t payload_bytes = row_bytes + heap_used;
	unsigned char *payload = static_cast<unsigned char *>(
		MemoryContextAlloc(CurrentMemoryContext, payload_bytes > 0 ? payload_bytes : 1));
	if (row_bytes > 0)
		std::memcpy(payload, tdc->rows, row_bytes);
	if (heap_used > 0)
		std::memcpy(payload + row_bytes, TupleDataCollectionHeapConst(tdc), heap_used);
	YaapTdcSpillImageHeader header{
		kTdcSpillMagic, 1, 0, tdc->row_width, tdc->row_capacity,
		tdc->heap_capacity, row_count, heap_used,
		TdcChecksum(payload, payload_bytes)};
	store->WriteBlock(&header, sizeof(header), payload, payload_bytes, extent);
	pfree(payload);
	return true;
}

TupleDataCollection *
YaapSegmentedTdcReload(const YaapSpillExtent &extent, YaapSpillStore *store,
						   MemoryContext context, dsa_pointer layout_dp)
{
	if (store == nullptr || context == nullptr || extent.bytes < sizeof(YaapTdcSpillImageHeader))
		return nullptr;
	MemoryContext old_context = MemoryContextSwitchTo(context);
	YaapTdcSpillImageHeader header{};
	const size_t payload_bytes = extent.bytes - sizeof(header);
	void *payload = MemoryContextAlloc(context, payload_bytes > 0 ? payload_bytes : 1);
	store->ReadBlock(extent, &header, sizeof(header), payload, payload_bytes);
	if (header.magic != kTdcSpillMagic || header.version != 1 ||
		header.row_count > header.row_capacity || header.heap_used > header.heap_capacity ||
		payload_bytes != static_cast<size_t>(header.row_count) * header.row_width + header.heap_used ||
		header.checksum != TdcChecksum(payload, payload_bytes))
	{
		MemoryContextSwitchTo(old_context);
		ereport(ERROR, (errmsg("pg_yaap: invalid TDC spill image")));
	}
	const size_t alloc_size = TupleDataCollectionAllocSize(header.row_capacity,
		header.row_width, header.heap_capacity);
	auto *tdc = static_cast<TupleDataCollection *>(MemoryContextAllocZero(context, alloc_size));
	TupleDataCollectionInit(tdc, header.row_capacity, header.row_width, layout_dp,
		header.heap_capacity);
	const size_t row_bytes = static_cast<size_t>(header.row_count) * header.row_width;
	if (row_bytes > 0)
		std::memcpy(tdc->rows, payload, row_bytes);
	if (header.heap_used > 0)
		std::memcpy(TupleDataCollectionHeap(tdc), static_cast<unsigned char *>(payload) + row_bytes,
			header.heap_used);
	pg_atomic_write_u32(&tdc->row_count, header.row_count);
	pg_atomic_write_u32(&tdc->heap_used, header.heap_used);
	pfree(payload);
	MemoryContextSwitchTo(old_context);
	return tdc;
}

void
YaapSegmentedTdcInit(YaapSegmentedTdc *tdc, dsa_pointer arena_dp,
						dsa_pointer layout_dp, uint32_t owner_worker,
								 uint32_t row_width, uint32_t row_capacity,
								 uint32_t heap_capacity, uint64_t owner_tag,
								 const char *purpose, bool zero_payload)
{
	if (tdc == nullptr || !DsaPointerIsValid(arena_dp) || row_width == 0 || row_capacity == 0)
		ereport(ERROR, (errmsg("pg_yaap: invalid segmented TDC parameters for %s (arena=%llu row_width=%u row_capacity=%u owner=%u)",
			purpose != nullptr ? purpose : "unspecified",
			(unsigned long long) arena_dp, row_width, row_capacity, owner_worker)));
	*tdc = YaapSegmentedTdc{};
	tdc->arena_dp = arena_dp;
	tdc->layout_dp = layout_dp;
	tdc->owner_worker = owner_worker;
	tdc->owner_tag = owner_tag;
	tdc->row_width = row_width;
	tdc->row_capacity = row_capacity;
	tdc->heap_capacity = heap_capacity;
	tdc->zero_payload = zero_payload;
}

bool
YaapSegmentedTdcAppend(dsa_area *dsa, YaapBufferSharedState *state,
						  YaapSegmentedTdc *tdc, YaapSegmentedRowHandle *handle,
						  TupleDataCollection **row_store, uint8_t **row)

{
	return YaapSegmentedTdcAppendWithHeap(dsa, state, tdc, 0, handle, row_store, row);
}

bool
YaapSegmentedTdcAppendWithHeap(dsa_area *dsa, YaapBufferSharedState *state,
							   YaapSegmentedTdc *tdc, uint32_t required_heap_bytes,
							   YaapSegmentedRowHandle *handle,
							   TupleDataCollection **row_store, uint8_t **row)
{
	if (dsa == nullptr || state == nullptr || tdc == nullptr || handle == nullptr || row == nullptr)
		return false;
	if (!tdc->active.IsValid())
		AllocateActive(dsa, state, tdc);
	else
	{
		auto *active_segment = Resolve(dsa, tdc->arena_dp, tdc->active);
		if (active_segment == nullptr)
			return false;
		/* A reconstructed writer may point at the previously published tail.
		 * Never append into a segment visible to readers; continue the stable
		 * chain with a fresh writable successor instead. */
		if (pg_atomic_read_u32(&active_segment->state) !=
			static_cast<uint32_t>(YaapSharedSegmentState::WRITABLE_LOCAL))
			AllocateActive(dsa, state, tdc);
	}
	const auto *arena = YaapSharedSegmentArenaResolve(dsa, tdc->arena_dp);
	auto *active_segment = Resolve(dsa, tdc->arena_dp, tdc->active);
	auto *store = ResolveStore(dsa, tdc->arena_dp, tdc->active);
	if (arena == nullptr || active_segment == nullptr || store == nullptr)
		return false;
	const uint32_t std_cap = arena->segment_size;
	const uint32_t fixed_hdr = static_cast<uint32_t>(offsetof(TupleDataCollection, rows));
	const bool is_jumbo_row = (std_cap <= fixed_hdr + tdc->row_width) ||
		(required_heap_bytes > std_cap - fixed_hdr - tdc->row_width);
	if (is_jumbo_row)
	{
		const uint64_t jumbo_bytes =
			static_cast<uint64_t>(fixed_hdr) + tdc->row_width + required_heap_bytes;
		if (jumbo_bytes > UINT32_MAX)
			return false;
		SealActive(dsa, tdc);
		AllocateActiveWithGeometry(dsa, state, tdc, 1u, required_heap_bytes,
			static_cast<uint32_t>(jumbo_bytes));
		active_segment = Resolve(dsa, tdc->arena_dp, tdc->active);
		store = ResolveStore(dsa, tdc->arena_dp, tdc->active);
	}
	else if (required_heap_bytes > store->heap_capacity)
	{
		SealActive(dsa, tdc);
		NormalizeStandardGeometryIfNeeded(dsa, tdc);
		const uint32_t usable = std_cap - fixed_hdr;
		const uint32_t three_quarters = (usable * 3u) / 4u;
		uint32_t new_heap = std::min(
			tdc->heap_capacity > UINT32_MAX / 2 ? UINT32_MAX : tdc->heap_capacity * 2u,
			std::max(required_heap_bytes, three_quarters));
		if (new_heap > usable - tdc->row_width)
			new_heap = usable - tdc->row_width;
		if (new_heap < required_heap_bytes)
			new_heap = required_heap_bytes;
		tdc->heap_capacity = new_heap;
		const uint32_t max_rows = (usable - new_heap) / tdc->row_width;
		if (max_rows == 0)
			return false;
		if (tdc->row_capacity > max_rows)
			tdc->row_capacity = max_rows;
		AllocateActive(dsa, state, tdc);
		active_segment = Resolve(dsa, tdc->arena_dp, tdc->active);
		store = ResolveStore(dsa, tdc->arena_dp, tdc->active);
	}
	if (store == nullptr || required_heap_bytes > store->heap_capacity)
		return false;
	if (pg_atomic_read_u32(&store->row_count) >= store->row_capacity ||
		!TupleDataCollectionHasSpaceForAppend(store, required_heap_bytes))
	{
		const uint32_t rows_used = pg_atomic_read_u32(&store->row_count);
		const uint32_t heap_used = pg_atomic_read_u32(&store->heap_used);
		const uint32_t seg_cap = active_segment->capacity;
		SealActive(dsa, tdc);
		if (seg_cap > std_cap)
		{
			NormalizeStandardGeometryIfNeeded(dsa, tdc);
			if (required_heap_bytes > tdc->heap_capacity)
			{
				const uint32_t usable = std_cap - fixed_hdr;
				tdc->heap_capacity = std::min(usable - tdc->row_width,
					std::max(required_heap_bytes, (usable * 3u) / 4u));
				tdc->row_capacity = std::max<uint32_t>(1u,
					std::min(tdc->row_capacity, (usable - tdc->heap_capacity) / tdc->row_width));
			}
		}
		/* Rebalance fixed row slots vs string heap within the segment budget so
		 * sparse-string layouts (e.g. mostly-empty SearchPhrase) don't seal
		 * segments with hundreds of KiB of unused heap. */
		else if (seg_cap > fixed_hdr + tdc->row_width && store->heap_capacity > 0)
		{
			const uint32_t usable = seg_cap - fixed_hdr;
			if (rows_used >= store->row_capacity &&
				heap_used < (store->heap_capacity * 3u) / 4u)
			{
				uint32_t new_heap = std::max(heap_used + heap_used / 2u + 1024u, usable / 8u);
				new_heap = std::max(new_heap, required_heap_bytes * 2u);
				new_heap = std::min(new_heap, store->heap_capacity);
				if (usable > new_heap + tdc->row_width)
				{
					const uint32_t max_rows = (usable - new_heap) / tdc->row_width;
					const uint32_t doubled_rows = tdc->row_capacity > UINT32_MAX / 2
						? UINT32_MAX : tdc->row_capacity * 2u;
					tdc->row_capacity = std::min(doubled_rows, max_rows);
					tdc->heap_capacity = usable - tdc->row_capacity * tdc->row_width;
				}
			}
			else if (rows_used < store->row_capacity / 2u && store->row_capacity > 64u)
			{
				/* Keep at least 1/4 of segment usable bytes for row slots so one
				 * string-heavy burst does not starve subsequent sparse segments. */
				const uint32_t floor_rows = std::max<uint32_t>(64u, (usable / 4u) / tdc->row_width);
				uint32_t new_rows = std::max(rows_used * 2u, floor_rows);
				new_rows = std::min(new_rows, store->row_capacity);
				if (usable > new_rows * tdc->row_width + required_heap_bytes)
				{
					tdc->row_capacity = new_rows;
					tdc->heap_capacity = usable - new_rows * tdc->row_width;
				}
			}
		}
		AllocateActive(dsa, state, tdc);
		store = ResolveStore(dsa, tdc->arena_dp, tdc->active);
	}
	if (store == nullptr)
		return false;
	uint8_t *out = nullptr;
	const uint32_t row_index = TupleDataCollectionAppendRow(store, &out);
	if (row_index == TDC_INVALID_ROW_INDEX)
		return false;
	*handle = YaapSegmentedRowHandle{tdc->active, row_index};
	if (row_store != nullptr)
		*row_store = store;
	*row = out;
	++tdc->row_count;
	return true;
}

uint32_t
YaapSegmentedTdcReserveZeroHeapBatch(dsa_area *dsa,
									 YaapBufferSharedState *state,
									 YaapSegmentedTdc *tdc,
									 uint32_t want_rows,
									 YaapSegmentedRowHandle *out_first_handle,
									 TupleDataCollection **out_store,
									 uint8_t **out_first_row)
{
	if (want_rows == 0 || dsa == nullptr || state == nullptr || tdc == nullptr ||
		out_first_handle == nullptr || out_first_row == nullptr)
		return 0;

	if (tdc->active.IsValid())
	{
		auto *active_segment = Resolve(dsa, tdc->arena_dp, tdc->active);
		if (active_segment != nullptr &&
			pg_atomic_read_u32(&active_segment->state) ==
				static_cast<uint32_t>(YaapSharedSegmentState::WRITABLE_LOCAL))
		{
			auto *store = static_cast<TupleDataCollection *>(
				dsa_get_address(dsa, active_segment->payload_dp));
			if (store != nullptr)
			{
				const uint32_t cur = pg_atomic_read_u32(&store->row_count);
				if (cur < store->row_capacity)
				{
					const uint32_t take = std::min<uint32_t>(want_rows, store->row_capacity - cur);
					pg_atomic_write_u32(&store->row_count, cur + take);
					tdc->row_count += take;
					*out_first_handle = YaapSegmentedRowHandle{tdc->active, cur};
					if (out_store != nullptr)
						*out_store = store;
					*out_first_row = TupleDataCollectionGetRow(store, cur);
					return take;
				}
			}
		}
	}

	TupleDataCollection *store = nullptr;
	if (!YaapSegmentedTdcAppendWithHeap(dsa, state, tdc, 0, out_first_handle, &store, out_first_row) ||
		store == nullptr)
		return 0;

	uint32_t total = 1u;
	if (want_rows > 1u)
	{
		const uint32_t cur = pg_atomic_read_u32(&store->row_count);
		if (cur < store->row_capacity)
		{
			const uint32_t extra = std::min<uint32_t>(want_rows - 1u, store->row_capacity - cur);
			pg_atomic_write_u32(&store->row_count, cur + extra);
			tdc->row_count += extra;
			total += extra;
		}
	}
	if (out_store != nullptr)
		*out_store = store;
	return total;
}

void
YaapSegmentedTdcRollbackReservedTail(YaapSegmentedTdc *tdc,
									 TupleDataCollection *store,
									 uint32_t new_store_row_count,
									 uint32_t rollback_rows) noexcept
{
	if (rollback_rows == 0 || tdc == nullptr || store == nullptr)
		return;
	pg_atomic_write_u32(&store->row_count, new_store_row_count);
	tdc->row_count = (tdc->row_count >= rollback_rows) ? (tdc->row_count - rollback_rows) : 0;
}

TupleDataCollection *
YaapSegmentedTdcResolveStore(dsa_area *dsa, const YaapSegmentedRowHandle &handle,
							 dsa_pointer arena_dp)
{
	return handle.IsValid() ? ResolveStore(dsa, arena_dp, handle.segment) : nullptr;
}

const uint8_t *
YaapSegmentedTdcResolveRow(dsa_area *dsa, const YaapSegmentedRowHandle &handle,
							   dsa_pointer arena_dp)
{
	auto *store = YaapSegmentedTdcResolveStore(dsa, handle, arena_dp);
	if (store == nullptr || handle.row_index >=
		pg_atomic_read_u32(&store->row_count))
		return nullptr;
	return TupleDataCollectionGetRowConst(store, handle.row_index);
}

void
YaapSegmentedTdcSealPublish(dsa_area *dsa, YaapSegmentedTdc *tdc)
{
	if (tdc == nullptr || !tdc->active.IsValid())
		return;
	SealActive(dsa, tdc);
}

bool
YaapSegmentedTdcSealPublishAndAcquireRead(dsa_area *dsa,
										  YaapSegmentedTdc *tdc,
										  YaapSharedSegmentReadLease *lease)
{
	if (dsa == nullptr || tdc == nullptr || lease == nullptr || !tdc->active.IsValid())
		return false;
	auto *segment = Resolve(dsa, tdc->arena_dp, tdc->active);
	if (segment == nullptr)
		return false;
	if (pg_atomic_read_u32(&segment->state) !=
		static_cast<uint32_t>(YaapSharedSegmentState::WRITABLE_LOCAL))
		return YaapSharedSegmentAcquireRead(dsa, tdc->arena_dp, tdc->active, lease);
	auto *store = static_cast<TupleDataCollection *>(dsa_get_address(dsa, segment->payload_dp));
	if (store == nullptr)
		return false;
	const uint32_t heap_used = pg_atomic_read_u32(&store->heap_used);
	const uint64_t used = offsetof(TupleDataCollection, rows) +
		static_cast<uint64_t>(heap_used > 0 ? store->row_capacity :
			pg_atomic_read_u32(&store->row_count)) * store->row_width + heap_used;
	if (used > segment->capacity)
		ereport(ERROR, (errmsg("pg_yaap: segmented TDC used bytes exceed segment capacity")));
	segment->used = static_cast<uint32_t>(used);
	YaapSharedSegmentSeal(segment);
	return YaapSharedSegmentPublishAndAcquireRead(dsa, segment, lease);
}

void
YaapSegmentedTdcDestroy(dsa_area *dsa, YaapBufferSharedState *state,
							YaapSegmentedTdc *tdc)
{
	if (dsa == nullptr || state == nullptr || tdc == nullptr ||
		!DsaPointerIsValid(tdc->arena_dp))
		return;
	auto *segment = tdc->first.IsValid()
		? Resolve(dsa, tdc->arena_dp, tdc->first) : nullptr;
	while (segment != nullptr)
	{
		const dsa_pointer next_dp = segment->chain_next_dp;
		const YaapSegmentHandle handle{segment->arena_id, segment->segment_id,
			segment->generation};
		if (pg_atomic_read_u32(&segment->state) ==
			static_cast<uint32_t>(YaapSharedSegmentState::WRITABLE_LOCAL))
		{
			YaapSharedSegmentSeal(segment);
			YaapSharedSegmentPublish(segment);
		}
		if (!YaapSharedSegmentRetire(dsa, state, tdc->arena_dp, handle))
			ereport(ERROR, (errmsg("pg_yaap: segmented TDC destroy failed")));
		segment = DsaPointerIsValid(next_dp)
			? static_cast<YaapSharedSegmentDesc *>(dsa_get_address(dsa, next_dp)) : nullptr;
	}
	*tdc = YaapSegmentedTdc{};
}

dsa_pointer
YaapSegmentedTdcPublishDesc(dsa_area *dsa, const YaapSegmentedTdc &tdc)
{
	if (dsa == nullptr || !tdc.first.IsValid() || !DsaPointerIsValid(tdc.arena_dp))
		return InvalidDsaPointer;
	auto *first = Resolve(dsa, tdc.arena_dp, tdc.first);
	if (first == nullptr)
		return InvalidDsaPointer;
	dsa_pointer desc_dp = dsa_allocate0(dsa, sizeof(YaapSegmentedTdcSharedDesc));
	auto *desc = static_cast<YaapSegmentedTdcSharedDesc *>(dsa_get_address(dsa, desc_dp));
	desc->arena_dp = tdc.arena_dp;
	desc->first_desc_dp = first->self_dp;
	desc->layout_dp = tdc.layout_dp;
	desc->row_width = tdc.row_width;
	desc->row_capacity = tdc.row_capacity;
	desc->heap_capacity = tdc.heap_capacity;
	desc->row_count = tdc.row_count;
	return desc_dp;
}

const YaapSegmentedTdcSharedDesc *
YaapSegmentedTdcResolveDesc(dsa_area *dsa, dsa_pointer desc_dp)
{
	return dsa == nullptr || !DsaPointerIsValid(desc_dp) ? nullptr :
		static_cast<const YaapSegmentedTdcSharedDesc *>(dsa_get_address(dsa, desc_dp));
}

void
YaapSegmentedTdcReaderInitShared(YaapSegmentedTdcReader *reader, dsa_area *dsa,
								 const YaapSegmentedTdcSharedDesc *desc)
{
	if (reader == nullptr)
		return;
	*reader = YaapSegmentedTdcReader{};
	if (desc == nullptr || dsa == nullptr)
		return;
	reader->arena_dp = desc->arena_dp;
	auto *first = static_cast<YaapSharedSegmentDesc *>(
		dsa_get_address(dsa, desc->first_desc_dp));
	if (first == nullptr)
		return;
	reader->current_desc_dp = desc->first_desc_dp;
	reader->current_segment = YaapSegmentHandle{first->arena_id, first->segment_id,
		first->generation};
	if (!YaapSharedSegmentAcquireRead(dsa, reader->arena_dp,
		reader->current_segment, &reader->lease))
		*reader = YaapSegmentedTdcReader{};
}

void
YaapSegmentedTdcReaderInit(YaapSegmentedTdcReader *reader,
						   dsa_area *dsa, dsa_pointer arena_dp, const YaapSegmentedTdc &tdc)
{
	if (reader == nullptr)
		return;
	*reader = YaapSegmentedTdcReader{};
	reader->arena_dp = arena_dp;
	reader->current_segment = tdc.first;
	if (tdc.first.IsValid())
	{
		auto *segment = YaapSharedSegmentResolve(dsa, arena_dp, tdc.first);
		reader->current_desc_dp = segment != nullptr ? segment->self_dp : InvalidDsaPointer;
		if (segment != nullptr && !YaapSharedSegmentAcquireRead(dsa, arena_dp,
			tdc.first, &reader->lease))
			reader->current_desc_dp = InvalidDsaPointer;
	}
}

bool
YaapSegmentedTdcReaderNext(dsa_area *dsa, YaapSegmentedTdcReader *reader,
							YaapSegmentedRowHandle *handle,
							TupleDataCollection **store, const uint8_t **row)
{
	if (reader == nullptr || handle == nullptr || store == nullptr || row == nullptr ||
		!reader->current_segment.IsValid())
		return false;
	auto *segment = reader->current_desc_dp != InvalidDsaPointer
		? static_cast<YaapSharedSegmentDesc *>(dsa_get_address(dsa, reader->current_desc_dp))
		: nullptr;
	if (segment == nullptr)
		return false;
	if (segment->arena_id != reader->current_segment.arena_id ||
		segment->segment_id != reader->current_segment.segment_id ||
		segment->generation != reader->current_segment.generation)
		return false;
	auto *tdc = static_cast<TupleDataCollection *>(dsa_get_address(dsa, segment->payload_dp));
	while (tdc != nullptr && reader->row_index >= pg_atomic_read_u32(&tdc->row_count))
	{
		YaapSharedSegmentReleaseRead(dsa, reader->arena_dp, &reader->lease);
		if (!DsaPointerIsValid(segment->chain_next_dp))
			return false;
		segment = static_cast<YaapSharedSegmentDesc *>(dsa_get_address(dsa,
			segment->chain_next_dp));
		if (segment == nullptr)
			return false;
		reader->current_segment = YaapSegmentHandle{segment->arena_id,
			segment->segment_id, segment->generation};
		reader->current_desc_dp = segment->self_dp;
		if (!YaapSharedSegmentAcquireRead(dsa, reader->arena_dp,
			reader->current_segment, &reader->lease))
			return false;
		reader->row_index = 0;
		tdc = static_cast<TupleDataCollection *>(dsa_get_address(dsa, segment->payload_dp));
	}
	if (tdc == nullptr || reader->row_index >= pg_atomic_read_u32(&tdc->row_count))
		return false;
	*handle = YaapSegmentedRowHandle{reader->current_segment, reader->row_index};
	*store = tdc;
	*row = TupleDataCollectionGetRowConst(tdc, reader->row_index++);
	return true;
}

void
YaapSegmentedTdcReaderClose(dsa_area *dsa, YaapSegmentedTdcReader *reader)
{
	if (reader == nullptr)
		return;
	YaapSharedSegmentReleaseRead(dsa, reader->arena_dp, &reader->lease);
	*reader = YaapSegmentedTdcReader{};
}

}  /* namespace buffer */
}  /* namespace pg_yaap */
