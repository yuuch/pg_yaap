extern "C" {
#include "postgres.h"
#include "utils/elog.h"
}

#include "row_store/yaap_segmented_tdc.hpp"

#include <algorithm>
#include <cstring>

#include "buffer_manager/yaap_segment_lifecycle.hpp"
#include "common/dsa_allocation.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"
#include "row_store/tuple_data_layout.hpp"

namespace pg_yaap {
namespace buffer {

using namespace pipeline;

namespace {

static constexpr uint32_t kTdcSpillMagic = 0x59415444; /* YATD */

static uint64_t
TdcChecksum(const void *data, size_t bytes) noexcept
{
	const auto *p = static_cast<const unsigned char *>(data);
	constexpr uint64_t kP1 = UINT64_C(0x9E3779B185EBCA87);
	constexpr uint64_t kP2 = UINT64_C(0xC2B2AE3D27D4EB4F);
	constexpr uint64_t kP3 = UINT64_C(0x165667B19E3779F9);
	constexpr uint64_t kP4 = UINT64_C(0x85EBCA77C2B2AE63);
	uint64_t h0 = UINT64_C(0x517CC1B727220A95) ^ bytes;
	uint64_t h1 = UINT64_C(0x94D049BB133111EB) ^ (static_cast<uint64_t>(bytes) * kP1);
	uint64_t h2 = UINT64_C(0xBF58476D1CE4E5B9);
	uint64_t h3 = UINT64_C(0x369DEA0F31A53F85);
	size_t i = 0;
	for (; i + 32u <= bytes; i += 32u)
	{
		uint64_t v0, v1, v2, v3;
		std::memcpy(&v0, p + i, sizeof(v0));
		std::memcpy(&v1, p + i + 8, sizeof(v1));
		std::memcpy(&v2, p + i + 16, sizeof(v2));
		std::memcpy(&v3, p + i + 24, sizeof(v3));
		h0 = (h0 ^ (v0 * kP2)) * kP1;
		h1 = (h1 ^ (v1 * kP3)) * kP2;
		h2 = (h2 ^ (v2 * kP4)) * kP3;
		h3 = (h3 ^ (v3 * kP1)) * kP4;
	}
	uint64_t h = (h0 ^ (h1 >> 13) ^ (h2 << 7) ^ (h3 >> 17)) * kP1;
	for (; i + 8u <= bytes; i += 8u)
	{
		uint64_t v;
		std::memcpy(&v, p + i, sizeof(v));
		h = (h ^ (v * kP2)) * kP1;
	}
	for (; i < bytes; ++i)
		h = (h ^ p[i]) * UINT64_C(1099511628211);
	h ^= h >> 33;
	h *= UINT64_C(0xFF51AFD7ED558CCD);
	h ^= h >> 33;
	h *= UINT64_C(0xC4CEB9FE1A85EC53);
	h ^= h >> 33;
	return h;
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
		YAAP_ERROR("pg_yaap: segmented TDC successor is missing");
	const uint64_t required = offsetof(TupleDataCollection, rows) +
		static_cast<uint64_t>(row_cap) * tdc->row_width + heap_cap;
	if (required > segment->capacity)
		YAAP_ERROR("pg_yaap: segmented TDC page layout exceeds segment capacity");
	auto *store = static_cast<TupleDataCollection *>(dsa_get_address(dsa, segment->payload_dp));
	TupleDataCollectionInit(store, row_cap, tdc->row_width,
		tdc->layout_dp, heap_cap);
	if (!tdc->first.IsValid())
		tdc->first = handle;
	if (previous.IsValid())
	{
		auto *previous_segment = Resolve(dsa, tdc->arena_dp, previous);
		if (previous_segment == nullptr)
			YAAP_ERROR("pg_yaap: segmented TDC predecessor is missing");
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
		YAAP_ERROR("pg_yaap: segmented TDC active segment is missing");
	/* Spill keeps the active handle as the chain predecessor so a later
	 * append can link a fresh successor.  Its payload is intentionally gone,
	 * so never dereference payload_dp for an already sealed/spilled segment. */
	if (pg_atomic_read_u32(&segment->state) !=
		static_cast<uint32_t>(YaapSharedSegmentState::WRITABLE_LOCAL))
		return;
	auto *store = static_cast<TupleDataCollection *>(dsa_get_address(dsa, segment->payload_dp));
	if (store == nullptr)
		YAAP_ERROR("pg_yaap: segmented TDC active store is missing");
	const uint32_t heap_used = pg_atomic_read_u32(&store->heap_used);
	/* The heap begins after the reserved row area, not after row_count.
	 * A partial tail with strings must retain that gap in its raw image. */
	const uint64_t used = offsetof(TupleDataCollection, rows) +
		static_cast<uint64_t>(heap_used > 0 ? store->row_capacity :
			pg_atomic_read_u32(&store->row_count)) * store->row_width + heap_used;
	if (used > segment->capacity)
		YAAP_ERROR("pg_yaap: segmented TDC used bytes exceed segment capacity");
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
	const size_t alloc_bytes = payload_bytes > 0 ? payload_bytes : 1;
	unsigned char *payload = yaap::postgres::InvokePgKernelCall([&]() {
		const int flags = (alloc_bytes > MaxAllocSize) ? MCXT_ALLOC_HUGE : 0;
		return static_cast<unsigned char *>(
			MemoryContextAllocExtended(CurrentMemoryContext, alloc_bytes, flags));
	});
	yaap::postgres::ScopedPallocPtr<unsigned char> payload_guard(payload);
	if (row_bytes > 0)
		std::memcpy(payload, tdc->rows, row_bytes);
	if (heap_used > 0)
		std::memcpy(payload + row_bytes, TupleDataCollectionHeapConst(tdc), heap_used);
	YaapTdcSpillImageHeader header{
		kTdcSpillMagic, 1, 0, tdc->row_width, tdc->row_capacity,
		tdc->heap_capacity, row_count, heap_used,
		TdcChecksum(payload, payload_bytes)};
	store->WriteBlock(&header, sizeof(header), payload, payload_bytes, extent);
	return true;
}

TupleDataCollection *
YaapSegmentedTdcReload(const YaapSpillExtent &extent, YaapSpillStore *store,
						   MemoryContext context, dsa_pointer layout_dp)
{
	if (store == nullptr || context == nullptr || extent.bytes < sizeof(YaapTdcSpillImageHeader))
		return nullptr;
	MemoryContext old_context = MemoryContextSwitchTo(context);
	struct RestoreMcxtGuard {
		MemoryContext old;
		~RestoreMcxtGuard() noexcept { MemoryContextSwitchTo(old); }
	} restore_guard{old_context};
	YaapTdcSpillImageHeader header{};
	const size_t payload_bytes = extent.bytes - sizeof(header);
	const size_t payload_alloc = payload_bytes > 0 ? payload_bytes : 1;
	void *payload = yaap::postgres::InvokePgKernelCall([&]() {
		const int flags = (payload_alloc > MaxAllocSize) ? MCXT_ALLOC_HUGE : 0;
		return MemoryContextAllocExtended(context, payload_alloc, flags);
	});
	yaap::postgres::ScopedPallocPtr<void> payload_guard(payload);
	store->ReadBlock(extent, &header, sizeof(header), payload, payload_bytes);
	if (header.magic != kTdcSpillMagic || header.version != 1 ||
		header.row_count > header.row_capacity || header.heap_used > header.heap_capacity ||
		payload_bytes != static_cast<size_t>(header.row_count) * header.row_width + header.heap_used ||
		header.checksum != TdcChecksum(payload, payload_bytes))
	{
		YAAP_ERROR("pg_yaap: invalid TDC spill image");
	}
	const size_t alloc_size = TupleDataCollectionAllocSize(header.row_capacity,
		header.row_width, header.heap_capacity);
	auto *tdc = yaap::postgres::InvokePgKernelCall([&]() {
		const int flags = MCXT_ALLOC_ZERO | ((alloc_size > MaxAllocSize) ? MCXT_ALLOC_HUGE : 0);
		return static_cast<TupleDataCollection *>(
			MemoryContextAllocExtended(context, alloc_size, flags));
	});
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
	return tdc;
}

void
YaapSegmentedTdcComputeAdaptiveGeometry(uint32_t segment_size,
										uint32_t row_width,
										uint32_t first_row_heap_bytes,
										uint32_t *out_row_capacity,
										uint32_t *out_heap_capacity) noexcept
{
	const uint32_t row_w = std::max<uint32_t>(1u, row_width);
	const size_t usable = segment_size > offsetof(TupleDataCollection, rows)
		? static_cast<size_t>(segment_size) - offsetof(TupleDataCollection, rows)
		: 0;
	uint32_t rows = 1u;
	uint32_t heap_cap = 0u;
	if (first_row_heap_bytes == 0u)
	{
		rows = static_cast<uint32_t>(
			std::min<size_t>(65535u, std::max<size_t>(1u, usable / row_w)));
	}
	else
	{
		const size_t est_row = static_cast<size_t>(row_w) + static_cast<size_t>(first_row_heap_bytes);
		const size_t base_rows = std::max<size_t>(1u, usable / std::max<size_t>(1u, est_row));
		const size_t mixed_cap = std::max<size_t>(1u, (usable / 8u) / row_w);
		rows = static_cast<uint32_t>(std::min<size_t>(
			65535u, std::max<size_t>(base_rows, std::min<size_t>(base_rows * 4u, mixed_cap))));
		const size_t fixed = offsetof(TupleDataCollection, rows) +
			static_cast<size_t>(rows) * row_width;
		if (segment_size > fixed)
			heap_cap = static_cast<uint32_t>(segment_size - fixed);
	}
	if (out_row_capacity != nullptr)
		*out_row_capacity = rows;
	if (out_heap_capacity != nullptr)
		*out_heap_capacity = heap_cap;
}

void
YaapSegmentedTdcComputeDefaultGeometry(const TupleDataLayout *layout,
									   uint32_t segment_size,
									   uint32_t max_rows,
									   bool fill_slack_heap,
									   uint32_t *out_row_capacity,
									   uint32_t *out_heap_capacity) noexcept
{
	const uint32_t row_width = layout != nullptr ? layout->row_width : 1u;
	const uint32_t row_w = std::max<uint32_t>(1u, row_width);
	const uint32_t cap_rows = std::max<uint32_t>(1u, max_rows);
	uint32_t rows = cap_rows;
	if (fill_slack_heap)
	{
		const size_t usable = segment_size > offsetof(TupleDataCollection, rows)
			? static_cast<size_t>(segment_size) - offsetof(TupleDataCollection, rows)
			: 0;
		rows = static_cast<uint32_t>(
			std::min<size_t>(cap_rows, std::max<size_t>(1u, usable / row_w)));
	}
	while (rows > 1u &&
	       TupleDataCollectionAllocSize(
			   rows, row_width, TupleDataCollectionDefaultHeapCapacity(layout, rows)) > segment_size)
	{
		rows = std::max<uint32_t>(1u, rows / 2u);
	}
	if (fill_slack_heap)
	{
		while (rows < cap_rows)
		{
			const uint32_t next = std::min<uint32_t>(
				cap_rows, rows + std::max<uint32_t>(1u, rows / 4u));
			if (next == rows ||
			    TupleDataCollectionAllocSize(
					next, row_width, TupleDataCollectionDefaultHeapCapacity(layout, next)) > segment_size)
			{
				break;
			}
			rows = next;
		}
	}
	uint32_t heap_cap = TupleDataCollectionDefaultHeapCapacity(layout, rows);
	if (fill_slack_heap && heap_cap > 0u)
	{
		const size_t fixed = offsetof(TupleDataCollection, rows) +
			static_cast<size_t>(rows) * row_width;
		if (segment_size > fixed)
			heap_cap = static_cast<uint32_t>(segment_size - fixed);
	}
	if (out_row_capacity != nullptr)
		*out_row_capacity = rows;
	if (out_heap_capacity != nullptr)
		*out_heap_capacity = heap_cap;
}

void
YaapSegmentedTdcInit(YaapSegmentedTdc *tdc, dsa_pointer arena_dp,
						dsa_pointer layout_dp, uint32_t owner_worker,
								 uint32_t row_width, uint32_t row_capacity,
								 uint32_t heap_capacity, uint64_t owner_tag,
								 const char *purpose, bool zero_payload)
{
	if (tdc == nullptr || !DsaPointerIsValid(arena_dp) || row_width == 0 || row_capacity == 0)
		YAAP_ERROR("pg_yaap: invalid segmented TDC parameters for %s (arena=%llu row_width=%u row_capacity=%u owner=%u)",
			purpose != nullptr ? purpose : "unspecified",
			(unsigned long long) arena_dp, row_width, row_capacity, owner_worker);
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

void
YaapSegmentedTdcReattachChain(dsa_area *dsa,
							  YaapSegmentedTdc *tdc,
							  dsa_pointer arena_dp,
							  dsa_pointer layout_dp,
							  uint32_t owner_worker,
							  dsa_pointer first_desc_dp,
							  dsa_pointer tail_desc_dp,
							  uint32_t fallback_row_width,
							  uint32_t fallback_row_capacity,
							  uint32_t fallback_heap_capacity,
							  uint64_t row_count,
							  uint64_t owner_tag,
							  const char *purpose)
{
	if (dsa == nullptr || tdc == nullptr ||
	    !DsaPointerIsValid(first_desc_dp) || !DsaPointerIsValid(tail_desc_dp))
	{
		YAAP_ERROR("pg_yaap: segmented TDC reattach chain missing for %s",
		           purpose != nullptr ? purpose : "reattached");
	}
	auto *first = static_cast<YaapSharedSegmentDesc *>(dsa_get_address(dsa, first_desc_dp));
	auto *tail = static_cast<YaapSharedSegmentDesc *>(dsa_get_address(dsa, tail_desc_dp));
	if (first == nullptr || tail == nullptr)
	{
		YAAP_ERROR("pg_yaap: segmented TDC reattach segment descriptors missing for %s",
		           purpose != nullptr ? purpose : "reattached");
	}
	uint32_t row_w = fallback_row_width;
	uint32_t row_cap = fallback_row_capacity;
	uint32_t heap_cap = fallback_heap_capacity;
	if (pg_atomic_read_u32(&tail->state) ==
	        static_cast<uint32_t>(YaapSharedSegmentState::WRITABLE_LOCAL) &&
	    DsaPointerIsValid(tail->payload_dp))
	{
		const auto *tail_store = static_cast<const TupleDataCollection *>(
			dsa_get_address(dsa, tail->payload_dp));
		if (tail_store != nullptr)
		{
			row_w = tail_store->row_width;
			row_cap = tail_store->row_capacity;
			heap_cap = tail_store->heap_capacity;
		}
	}
	YaapSegmentedTdcInit(tdc, arena_dp, layout_dp, owner_worker,
		row_w, row_cap, heap_cap, owner_tag, purpose);
	tdc->first = YaapSegmentHandle{first->arena_id, first->segment_id, first->generation};
	tdc->active = YaapSegmentHandle{tail->arena_id, tail->segment_id, tail->generation};
	tdc->segment_count = 1;
	tdc->row_count = row_count;
}

dsa_pointer
YaapSegmentedTdcFirstDescDp(dsa_area *dsa, const YaapSegmentedTdc &tdc) noexcept
{
	if (dsa == nullptr || !DsaPointerIsValid(tdc.arena_dp) || !tdc.first.IsValid())
		return InvalidDsaPointer;
	auto *first_seg = Resolve(dsa, tdc.arena_dp, tdc.first);
	return first_seg != nullptr ? first_seg->self_dp : InvalidDsaPointer;
}

bool
YaapSegmentedTdcHasWritableActive(dsa_area *dsa, const YaapSegmentedTdc &tdc) noexcept
{
	if (dsa == nullptr || !DsaPointerIsValid(tdc.arena_dp) || !tdc.active.IsValid())
		return false;
	auto *seg = Resolve(dsa, tdc.arena_dp, tdc.active);
	return seg != nullptr &&
		pg_atomic_read_u32(&seg->state) ==
			static_cast<uint32_t>(YaapSharedSegmentState::WRITABLE_LOCAL);
}

bool
YaapSegmentedTdcActiveHasSpace(dsa_area *dsa,
							   const YaapSegmentedTdc &tdc,
							   uint32_t required_heap_bytes) noexcept
{
	if (!YaapSegmentedTdcHasWritableActive(dsa, tdc))
		return false;
	const auto *store = ResolveStore(dsa, tdc.arena_dp, tdc.active);
	return store != nullptr && TupleDataCollectionHasSpaceForAppend(store, required_heap_bytes);
}

bool
YaapSegmentedTdcSealAndSpillActive(dsa_area *dsa,
								   YaapBufferSharedState *buffer_state,
								   YaapSegmentedTdc *tdc,
								   SharedFileSet *spill_fileset,
								   MemoryContext mcxt,
								   const char *file_prefix_tag,
								   bool force_spill,
								   YaapSpillStore *shared_spill,
								   bool strict_spill_error)
{
	if (dsa == nullptr || tdc == nullptr || !YaapSegmentedTdcHasWritableActive(dsa, *tdc))
		return false;
	const YaapSegmentHandle prev_active = tdc->active;
	SealActive(dsa, tdc);
	if (buffer_state != nullptr &&
	    (force_spill || YaapBufferOverSoftLimit(buffer_state)))
	{
		auto *prev_seg = Resolve(dsa, tdc->arena_dp, prev_active);
		if (prev_seg != nullptr)
		{
			const bool spilled = YaapSegmentSpillSingleIfPublished(
				dsa, buffer_state, tdc->arena_dp, prev_seg,
				spill_fileset, mcxt, file_prefix_tag, shared_spill);
			if (!spilled && strict_spill_error)
			{
				const uint32_t st = pg_atomic_read_u32(&prev_seg->state);
				if (st != static_cast<uint32_t>(YaapSharedSegmentState::SPILLING) &&
				    st != static_cast<uint32_t>(YaapSharedSegmentState::SPILLED) &&
				    st != static_cast<uint32_t>(YaapSharedSegmentState::RETIRED))
				{
					YAAP_ERROR("pg_yaap: %s spill failed",
					           file_prefix_tag != nullptr ? file_prefix_tag : "segment");
				}
			}
		}
	}
	return true;
}

uint32_t
YaapSegmentedTdcSpillChain(dsa_area *dsa,
						   YaapBufferSharedState *buffer_state,
						   YaapSegmentedTdc *tdc,
						   SharedFileSet *spill_fileset,
						   MemoryContext mcxt,
						   const char *file_prefix_tag,
						   bool force,
						   bool stop_when_under_soft_limit,
						   YaapSpillStore *shared_spill,
						   bool seal_active)
{
	if (dsa == nullptr || tdc == nullptr)
		return 0;
	if (seal_active)
		YaapSegmentedTdcSealPublish(dsa, tdc);
	const dsa_pointer first_dp = YaapSegmentedTdcFirstDescDp(dsa, *tdc);
	if (!DsaPointerIsValid(first_dp))
		return 0;
	return YaapSegmentSpillPublishedChain(
		dsa, buffer_state, tdc->arena_dp, first_dp,
		spill_fileset, mcxt, file_prefix_tag, force,
		stop_when_under_soft_limit, shared_spill);
}

void
YaapSegmentedTdcAppendWithSpillRetry(dsa_area *dsa,
									 YaapBufferSharedState *buffer_state,
									 YaapSegmentedTdc *tdc,
									 uint32_t required_heap_bytes,
									 const YaapSegmentedTdcSpillRetryOptions &opts,
									 YaapSegmentedRowHandle *out_handle,
									 TupleDataCollection **out_store,
									 uint8_t **out_row)
{
	if (dsa == nullptr || tdc == nullptr || out_row == nullptr)
		YAAP_ERROR("pg_yaap: invalid segmented TDC append parameters");

	if (YaapSegmentedTdcHasWritableActive(dsa, *tdc) &&
	    !YaapSegmentedTdcActiveHasSpace(dsa, *tdc, required_heap_bytes))
	{
		switch (opts.rotate_policy)
		{
			case YaapSegmentedTdcRotatePolicy::NONE:
				break;
			case YaapSegmentedTdcRotatePolicy::SINGLE_ON_SOFT_LIMIT:
				(void) YaapSegmentedTdcSealAndSpillActive(
					dsa, buffer_state, tdc, opts.spill_fileset, opts.mcxt,
					opts.file_prefix_tag, /*force_spill=*/false,
					opts.shared_spill, opts.strict_rotate_spill);
				break;
			case YaapSegmentedTdcRotatePolicy::SINGLE_FORCE:
				(void) YaapSegmentedTdcSealAndSpillActive(
					dsa, buffer_state, tdc, opts.spill_fileset, opts.mcxt,
					opts.file_prefix_tag, /*force_spill=*/true,
					opts.shared_spill, opts.strict_rotate_spill);
				break;
			case YaapSegmentedTdcRotatePolicy::CHAIN_UNTIL_SOFT_LIMIT:
				(void) YaapSegmentedTdcSpillChain(
					dsa, buffer_state, tdc, opts.spill_fileset, opts.mcxt,
					opts.file_prefix_tag, /*force=*/false,
					/*stop_when_under_soft_limit=*/true,
					opts.shared_spill, /*seal_active=*/true);
				break;
		}
	}

	if (opts.on_before_new_segment && !YaapSegmentedTdcHasWritableActive(dsa, *tdc))
		opts.on_before_new_segment();

	YaapSegmentedRowHandle local_handle{};
	YaapSegmentedRowHandle *handle_ptr = out_handle != nullptr ? out_handle : &local_handle;
	auto try_append_catch_oom = [&](bool allow_oom_retry) -> bool {
		try
		{
			return yaap::postgres::InvokePgKernelCall([&]() {
				return YaapSegmentedTdcAppendWithHeap(
					dsa, buffer_state, tdc, required_heap_bytes, handle_ptr, out_store, out_row);
			});
		}
		catch (const yaap::postgres::PgKernelErrorException &e)
		{
			if (allow_oom_retry && e.sqlerrcode() == ERRCODE_OUT_OF_MEMORY)
				return false;
			throw;
		}
	};

	const bool has_tier1 = (opts.spill_fileset != nullptr || static_cast<bool>(opts.on_oom_reclaim));
	const bool has_tier2 =
		(buffer_state != nullptr && opts.spill_fileset != nullptr &&
		 opts.arena_evict_bytes > 0 &&
		 (DsaPointerIsValid(opts.large_arena_dp) || DsaPointerIsValid(opts.std_arena_dp)));

	if (try_append_catch_oom(has_tier1 || has_tier2))
		return;

	/* Tier 1 OOM fallback: seal + spill own active tail, invoke caller victim
	 * reclaim, force-spill own published chain, then retry. */
	(void) YaapSegmentedTdcSealAndSpillActive(
		dsa, buffer_state, tdc, opts.spill_fileset, opts.mcxt,
		opts.file_prefix_tag, /*force_spill=*/true,
		opts.shared_spill, /*strict_spill_error=*/false);
	if (opts.on_oom_reclaim)
		opts.on_oom_reclaim();
	(void) YaapSegmentedTdcSpillChain(
		dsa, buffer_state, tdc, opts.spill_fileset, opts.mcxt,
		opts.file_prefix_tag, /*force=*/true,
		/*stop_when_under_soft_limit=*/false,
		opts.shared_spill, /*seal_active=*/false);

	if (try_append_catch_oom(has_tier2))
		return;

	/* Tier 2 OOM fallback: evict published segments from shared arenas. */
	if (has_tier2)
	{
		(void) YaapSegmentEvictFromArenas(
			dsa, buffer_state, opts.large_arena_dp, opts.std_arena_dp,
			opts.spill_fileset, opts.mcxt, opts.arena_evict_bytes);
		const bool retried_after_evict = yaap::postgres::InvokePgKernelCall([&]() {
			return YaapSegmentedTdcAppendWithHeap(
				dsa, buffer_state, tdc, required_heap_bytes, handle_ptr, out_store, out_row);
		});
		if (retried_after_evict)
			return;
	}

	YAAP_ERROR("pg_yaap: %s",
	           opts.oom_err_msg != nullptr ? opts.oom_err_msg : "segmented TDC memory budget exhausted");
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
		const uint32_t max_heap = usable - tdc->row_width;
		uint32_t new_heap = 0;
		if (tdc->heap_capacity == 0)
		{
			/* First non-inline string seen in a densely packed segment: size
			 * heap proportionally to (row_width vs required_heap_bytes) while
			 * keeping enough row slots for mixed inline + long-string batches
			 * (up to 1/8 of usable bytes for row slots). */
			const uint64_t est_row = static_cast<uint64_t>(tdc->row_width) + required_heap_bytes;
			const uint64_t base_rows = std::max<uint64_t>(1u, usable / std::max<uint64_t>(1u, est_row));
			const uint64_t mixed_cap = std::max<uint64_t>(1u, (usable / 8u) / std::max<uint64_t>(1u, tdc->row_width));
			const uint64_t ideal_rows = std::min<uint64_t>(
				65535u, std::max<uint64_t>(base_rows, std::min<uint64_t>(base_rows * 4u, mixed_cap)));
			const uint64_t ideal_heap = usable - ideal_rows * tdc->row_width;
			new_heap = static_cast<uint32_t>(std::min<uint64_t>(ideal_heap, max_heap));
		}
		else
		{
			const uint32_t three_quarters = (usable * 3u) / 4u;
			const uint64_t base_grow = static_cast<uint64_t>(tdc->heap_capacity) * 2u;
			const uint64_t cap_grow = std::max<uint64_t>(required_heap_bytes, three_quarters);
			new_heap = static_cast<uint32_t>(std::min<uint64_t>(base_grow, cap_grow));
		}
		if (new_heap > max_heap)
			new_heap = max_heap;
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
			YAAP_ERROR("pg_yaap: segmented TDC destroy failed");
		segment = DsaPointerIsValid(next_dp)
			? static_cast<YaapSharedSegmentDesc *>(dsa_get_address(dsa, next_dp)) : nullptr;
	}
	*tdc = YaapSegmentedTdc{};
}

void
YaapSegmentedTdcDestroyNoThrow(dsa_area *dsa, YaapBufferSharedState *state,
							   YaapSegmentedTdc *tdc) noexcept
{
	if (dsa == nullptr || state == nullptr || tdc == nullptr ||
		!DsaPointerIsValid(tdc->arena_dp))
		return;
	yaap::postgres::InvokePgCleanupNoThrow([&]() {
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
			(void) YaapSharedSegmentRetire(dsa, state, tdc->arena_dp, handle,
										   /*discard_payload=*/true);
			segment = DsaPointerIsValid(next_dp)
				? static_cast<YaapSharedSegmentDesc *>(dsa_get_address(dsa, next_dp)) : nullptr;
		}
	});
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
	dsa_pointer desc_dp = YaapDsaAllocateZero(dsa, sizeof(YaapSegmentedTdcSharedDesc));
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
