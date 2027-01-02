#pragma once

/*
 * row_store/tuple_data_collection.hpp
 *
 * Shared-memory-resident, append-only row buffer used by HashAggregate, Order,
 * TopN, Materialize, HashJoin, and Output sinks. Row layout is described by a
 * separately published TupleDataLayout (`layout_dp`), with optional trailing
 * validity bitmap and variable-length string heap plus atomic scan cursors.
 */

#include <cstddef>
#include <cstdint>

#include "common/exec_host_runtime.hpp"
#include "common/pipeline_types.hpp"
#include "common/yaap_atomics.hpp"
#include "vector/pipeline_chunk.hpp"

namespace pg_yaap {
namespace pipeline {

struct TupleDataLayout;

/*
 * Sentinel returned by AppendRow when the caller-side allocation policy
 * (bounded row_capacity) is exhausted.
 */
static constexpr uint32_t TDC_INVALID_ROW_INDEX = UINT32_MAX;

struct TupleDataCollection
{
	/* immutable after Init */
	uint32_t      row_width;       /* matches TupleDataLayout::row_width */
	uint32_t      row_capacity;    /* hard cap for this flat buffer */
	YaapShmemPtr  layout_dp;       /* -> TupleDataLayout driving Scatter/Gather */

	/* append-side state: spinlock + count */
	YaapSpinLock  mutex;           /* guards the bump allocator */
	YaapAtomicU32 row_count;       /* current row count; readers use atomic load */
	uint32_t      heap_capacity;   /* trailing heap bytes for STRING_REF payloads */
	YaapAtomicU32 heap_used;       /* bytes consumed in trailing heap */

	/* scan-side state: cooperative parallel scan cursor */
	YaapAtomicU32 scan_cursor;     /* next row index to hand out to a scanner */

	bool          finalized;       /* set by sink Finalize before source GetData */
	uint8_t       _pad[3];

	/*
	 * Trailing flat row buffer (row_capacity * row_width bytes). C++ has no
	 * portable FAM syntax; we declare a 1-byte stub and index past it. The
	 * total allocation size is computed by TupleDataCollectionAllocSize().
	 */
	uint8_t       rows[1];
};

inline size_t
TupleDataCollectionRowBytes(uint32_t row_capacity, uint32_t row_width)
{
	return static_cast<size_t>(row_capacity) * row_width;
}

inline size_t
TupleDataCollectionAllocSize(uint32_t row_capacity,
                             uint32_t row_width,
                             uint32_t heap_capacity = 0)
{
	const size_t total = offsetof(TupleDataCollection, rows) +
	                     TupleDataCollectionRowBytes(row_capacity, row_width) +
	                     heap_capacity;
	return total < sizeof(TupleDataCollection) ? sizeof(TupleDataCollection) : total;
}

void TupleDataCollectionCheckFlatAllocSize(uint32_t row_capacity,
                                           uint32_t row_width,
                                           uint32_t heap_capacity = 0);

size_t TupleDataCollectionCheckedAllocSize(uint32_t row_capacity,
                                           uint32_t row_width,
                                           uint32_t heap_capacity = 0);

YaapShmemPtr TupleDataCollectionAllocate(YaapShmemArea *dsa,
                                         uint32_t row_capacity,
                                         uint32_t row_width,
                                         uint32_t heap_capacity = 0);

inline uint8_t *
TupleDataCollectionHeap(TupleDataCollection *tdc)
{
	return &tdc->rows[0] + TupleDataCollectionRowBytes(tdc->row_capacity, tdc->row_width);
}

inline const uint8_t *
TupleDataCollectionHeapConst(const TupleDataCollection *tdc)
{
	return &tdc->rows[0] + TupleDataCollectionRowBytes(tdc->row_capacity, tdc->row_width);
}

void TupleDataCollectionInit(TupleDataCollection *tdc,
                             uint32_t row_capacity,
                             uint32_t row_width,
                             YaapShmemPtr layout_dp,
                             uint32_t heap_capacity = 0);

uint32_t TupleDataCollectionDefaultHeapCapacity(const TupleDataLayout *layout,
                                                uint32_t row_capacity);

uint32_t TupleDataCollectionGrowHeapCapacity(const TupleDataLayout *layout,
                                             const TupleDataCollection *old_tdc,
                                             uint32_t new_row_capacity,
                                             uint32_t required_heap_bytes);
static constexpr uint32_t kTdcMaxInitialOperatorRows = 16384u;

inline uint32_t
TupleDataCollectionInitialRowCapacity(uint32_t max_rows,
                                      uint32_t slot_count = 1u,
                                      uint32_t max_initial_rows = kTdcMaxInitialOperatorRows) noexcept
{
	const uint32_t slots = slot_count > 0 ? slot_count : 1u;
	const uint32_t cap = max_initial_rows >= 1024u ? max_initial_rows : 1024u;
	const uint64_t per_slot = (static_cast<uint64_t>(max_rows) + slots - 1u) / slots;
	const uint64_t bounded = per_slot < 1024u ? 1024u : (per_slot > cap ? cap : per_slot);
	return static_cast<uint32_t>(bounded);
}

uint32_t TupleDataCollectionClampRowCapacity(uint32_t proposed_row_capacity,
                                             uint32_t row_width,
                                             uint32_t required_heap_bytes,
                                             uint32_t minimum_row_capacity);

bool TupleDataCollectionStoreStringBytes(TupleDataCollection *tdc,
                                         const char *data,
                                         uint32_t len,
                                         TdcStringRef *out_ref);

uint32_t TupleDataCollectionRequiredHeapBytesForChunkRow(const TupleDataLayout *layout,
                                                         const PipelineChunk &chunk,
                                                         uint16_t row_idx);

uint32_t TupleDataCollectionRequiredHeapBytesForRow(const TupleDataLayout *layout,
                                                    const TupleDataCollection *tdc,
                                                    const uint8_t *row_ptr);

bool TupleDataCollectionHasSpaceForAppend(const TupleDataCollection *tdc,
                                          uint32_t required_heap_bytes);

uint32_t TupleDataCollectionAppendRow(TupleDataCollection *tdc,
                                      uint8_t **out_row);

inline uint8_t *
TupleDataCollectionGetRow(TupleDataCollection *tdc, uint32_t row_idx)
{
	YAAP_ASSERT(row_idx < tdc->row_capacity);
	return &tdc->rows[0] + static_cast<size_t>(row_idx) * tdc->row_width;
}

inline const uint8_t *
TupleDataCollectionGetRowConst(const TupleDataCollection *tdc, uint32_t row_idx)
{
	YAAP_ASSERT(row_idx < tdc->row_capacity);
	return &tdc->rows[0] + static_cast<size_t>(row_idx) * tdc->row_width;
}

void TupleDataCollectionResetScan(TupleDataCollection *tdc);

}  /* namespace pipeline */
}  /* namespace pg_yaap */
