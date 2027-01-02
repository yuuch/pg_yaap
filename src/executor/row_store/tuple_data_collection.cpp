/*
 * row_store/tuple_data_collection.cpp
 *
 * Implementation of the shared-memory-resident append-only row buffer and heap arena.
 */

#include "row_store/tuple_data_collection.hpp"

#include "common/dsa_allocation.hpp"
#include "common/exec_error.hpp"
#include "row_store/tuple_data_layout.hpp"

#include <algorithm>
#include <cstring>

namespace pg_yaap {
namespace pipeline {

namespace {

/*
 * Keep the single-allocation TDC safely below the 32-bit string offset space
 * used by VecStringRef while allowing string-heavy 10G queries like Q10 to
 * materialize large group/output buffers without tripping an overly small cap.
 */
static constexpr uint64_t kTupleDataCollectionMaxFlatAllocBytes = 3ull * 1024ull * 1024ull * 1024ull;

}  /* namespace */

void
TupleDataCollectionInit(TupleDataCollection *tdc,
                        uint32_t row_capacity,
                        uint32_t row_width,
                        YaapShmemPtr layout_dp,
                        uint32_t heap_capacity)
{
	if (tdc == nullptr)
		YaapThrowInternalError("pg_yaap: TupleDataCollectionInit called with null pointer");
	YAAP_ASSERT(row_capacity > 0);
	/* Zero-width layouts (row_width == 0) are legitimate for 0-key/0-payload
	 * joins (see TupleDataCollectionClampRowCapacity); still require 8-byte
	 * alignment from TupleDataLayoutSeal. */
	YAAP_ASSERT(row_width % 8 == 0);  /* TupleDataLayoutSeal post-condition */

	std::memset(static_cast<void *>(tdc), 0, offsetof(TupleDataCollection, rows));
	tdc->row_width    = row_width;
	tdc->row_capacity = row_capacity;
	tdc->layout_dp    = layout_dp;
	YaapSpinLockInit(&tdc->mutex);
	YaapAtomicInit(&tdc->row_count, 0);
	YaapAtomicInit(&tdc->scan_cursor, 0);
	tdc->heap_capacity = heap_capacity;
	YaapAtomicInit(&tdc->heap_used, 0);
	tdc->finalized = false;
	tdc->_pad[0] = 0;
	tdc->_pad[1] = 0;
	tdc->_pad[2] = 0;
	/* Do not memset row_capacity*row_width bytes here (could be many MB);
	 * unzeroed HashJoin segments zero rows on append. */
}

uint32_t
TupleDataCollectionDefaultHeapCapacity(const TupleDataLayout *layout,
                                       uint32_t row_capacity)
{
	if (layout == nullptr)
		return 0;

	uint32_t string_columns = 0;
	for (uint16_t i = 0; i < layout->column_count; ++i)
	{
		if (layout->columns[i].kind == TdcColumnKind::STRING_REF)
			string_columns++;
	}
	const TdcAggregateDesc *aggs = layout->aggregates();
	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
	{
		if (aggs[a].kind == TdcAggKind::MIN_STRING ||
		    aggs[a].kind == TdcAggKind::MAX_STRING)
			string_columns++;
	}
	if (string_columns == 0)
		return 0;

	const uint64_t bytes = static_cast<uint64_t>(row_capacity) *
		static_cast<uint64_t>(string_columns) * 96u;
	return bytes > UINT32_MAX ? UINT32_MAX : static_cast<uint32_t>(bytes);
}

void
TupleDataCollectionCheckFlatAllocSize(uint32_t row_capacity,
                                      uint32_t row_width,
                                      uint32_t heap_capacity)
{
	const uint64_t alloc_size = static_cast<uint64_t>(offsetof(TupleDataCollection, rows)) +
		static_cast<uint64_t>(row_capacity) * static_cast<uint64_t>(row_width) +
		static_cast<uint64_t>(heap_capacity);
	if (alloc_size >= kTupleDataCollectionMaxFlatAllocBytes)
		YaapThrowInternalError(
			"pg_yaap: TDC flat allocation exceeds limit (rows=%u row_width=%u heap=%u size=%llu limit=%llu)",
			row_capacity,
			row_width,
			heap_capacity,
			static_cast<unsigned long long>(alloc_size),
			static_cast<unsigned long long>(kTupleDataCollectionMaxFlatAllocBytes));
}

size_t
TupleDataCollectionCheckedAllocSize(uint32_t row_capacity,
                                    uint32_t row_width,
                                    uint32_t heap_capacity)
{
	TupleDataCollectionCheckFlatAllocSize(row_capacity, row_width, heap_capacity);
	return TupleDataCollectionAllocSize(row_capacity, row_width, heap_capacity);
}

YaapShmemPtr
TupleDataCollectionAllocate(YaapShmemArea *dsa,
                            uint32_t row_capacity,
                            uint32_t row_width,
                            uint32_t heap_capacity)
{
	const size_t alloc_size = TupleDataCollectionCheckedAllocSize(row_capacity,
		row_width,
		heap_capacity);
	return YaapDsaAllocateZero(dsa, alloc_size);
}

uint32_t
TupleDataCollectionGrowHeapCapacity(const TupleDataLayout *layout,
                                    const TupleDataCollection *old_tdc,
                                    uint32_t new_row_capacity,
                                    uint32_t required_heap_bytes)
{
	YAAP_ASSERT(old_tdc != nullptr);

	if (layout == nullptr || old_tdc->heap_capacity == 0)
	{
		const uint32_t heap_capacity = TupleDataCollectionDefaultHeapCapacity(layout, new_row_capacity);
		TupleDataCollectionCheckFlatAllocSize(new_row_capacity, old_tdc->row_width, heap_capacity);
		return heap_capacity;
	}

	const uint32_t heap_used = YaapAtomicRead(&old_tdc->heap_used);
	const uint64_t min_required = static_cast<uint64_t>(heap_used) +
		static_cast<uint64_t>(required_heap_bytes);
	uint64_t next_capacity = static_cast<uint64_t>(old_tdc->heap_capacity);
	if (min_required > (next_capacity * 3u) / 4u)
	{
		next_capacity += std::max<uint64_t>(next_capacity / 2u, 64u * 1024u);
		if (next_capacity < min_required)
			next_capacity = min_required + std::max<uint64_t>(min_required / 4u, 64u * 1024u);
	}

	const uint64_t row_bytes = TupleDataCollectionRowBytes(new_row_capacity,
		old_tdc->row_width);
	if (row_bytes + offsetof(TupleDataCollection, rows) >= kTupleDataCollectionMaxFlatAllocBytes)
		YaapThrowInternalError("pg_yaap: TDC row buffer exceeds flat allocation limit");
	const uint64_t max_heap_capacity = kTupleDataCollectionMaxFlatAllocBytes -
		row_bytes - offsetof(TupleDataCollection, rows);
	if (min_required > max_heap_capacity)
		YaapThrowInternalError("pg_yaap: TDC string heap exceeds flat allocation limit");
	if (next_capacity > max_heap_capacity)
		next_capacity = max_heap_capacity;
	return next_capacity > UINT32_MAX ? UINT32_MAX : static_cast<uint32_t>(next_capacity);
}

uint32_t
TupleDataCollectionClampRowCapacity(uint32_t proposed_row_capacity,
                                    uint32_t row_width,
                                    uint32_t required_heap_bytes,
                                    uint32_t minimum_row_capacity)
{
	/* A zero-width layout is legitimate: a join whose build side carries no
	 * columns (e.g. COUNT(*) over a non-equi join) still stores one row per
	 * build tuple.  Such a collection only needs the header, so size the limit
	 * as if a row were one byte wide instead of failing to grow. */
	const uint32_t limit_row_width = row_width == 0 ? 1u : row_width;
	if (required_heap_bytes >= kTupleDataCollectionMaxFlatAllocBytes)
		YaapThrowInternalError("pg_yaap: TDC required heap exceeds flat allocation limit");
	const uint64_t max_row_bytes = kTupleDataCollectionMaxFlatAllocBytes -
		offsetof(TupleDataCollection, rows) -
		static_cast<uint64_t>(required_heap_bytes);
	const uint64_t max_rows = max_row_bytes / static_cast<uint64_t>(limit_row_width);
	if (max_rows < minimum_row_capacity)
		YaapThrowInternalError(
			"pg_yaap: TDC row buffer exceeds flat allocation limit (min_rows=%u row_width=%u required_heap=%u max_rows=%llu)",
			minimum_row_capacity,
			row_width,
			required_heap_bytes,
			static_cast<unsigned long long>(max_rows));
	return proposed_row_capacity > max_rows ? static_cast<uint32_t>(max_rows) : proposed_row_capacity;
}

bool
TupleDataCollectionStoreStringBytes(TupleDataCollection *tdc,
                                    const char *data,
                                    uint32_t len,
                                    TdcStringRef *out_ref)
{
	YAAP_ASSERT(tdc != nullptr && out_ref != nullptr);

	if (len == 0 || data == nullptr)
	{
		*out_ref = TdcStringRef::MakeEmpty();
		return true;
	}

	if (len <= TdcStringRef::kInlineLength)
	{
		*out_ref = TdcStringRef::MakeInline(data, len);
		return true;
	}

	uint32_t heap_offset = 0;
	YaapSpinLockAcquire(&tdc->mutex);
	{
		const uint32_t heap_used = YaapAtomicRead(&tdc->heap_used);
		if (heap_used > tdc->heap_capacity || len > tdc->heap_capacity - heap_used)
		{
			YaapSpinLockRelease(&tdc->mutex);
			return false;
		}
		heap_offset = heap_used;
		YaapAtomicWrite(&tdc->heap_used, heap_used + len);
	}
	YaapSpinLockRelease(&tdc->mutex);

	uint8_t *heap = TupleDataCollectionHeap(tdc);
	std::memcpy(heap + heap_offset, data, len);
	*out_ref = TdcStringRef::MakeHeap(data, len, heap_offset);
	return true;
}

uint32_t
TupleDataCollectionRequiredHeapBytesForChunkRow(const TupleDataLayout *layout,
                                                const PipelineChunk &chunk,
                                                uint16_t row_idx)
{
	YAAP_ASSERT(layout != nullptr);
	YAAP_ASSERT(row_idx < chunk.count);

	uint64_t required = 0;
	for (uint16_t i = 0; i < layout->column_count; ++i)
	{
		const TdcColumnDesc &col = layout->columns[i];
		if (col.kind != TdcColumnKind::STRING_REF)
			continue;
		YAAP_ASSERT(col.src_col_idx < kDataChunkMaxSlots);
		if (chunk.is_null(col.src_col_idx, row_idx))
			continue;
		required += TdcStringRefHeapBytes(
			chunk.get_string_ref(col.src_col_idx, row_idx).len);
	}
	const TdcAggregateDesc *aggs = layout->aggregates();
	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
	{
		const TdcAggregateDesc &agg = aggs[a];
		if (agg.kind != TdcAggKind::MIN_STRING && agg.kind != TdcAggKind::MAX_STRING)
			continue;
		YAAP_ASSERT(agg.src_col_idx < kDataChunkMaxSlots);
		if (chunk.is_null(agg.src_col_idx, row_idx))
			continue;
		required += TdcStringRefHeapBytes(
			chunk.get_string_ref(agg.src_col_idx, row_idx).len);
	}

	return required > UINT32_MAX ? UINT32_MAX : static_cast<uint32_t>(required);
}

uint32_t
TupleDataCollectionRequiredHeapBytesForRow(const TupleDataLayout *layout,
                                           const TupleDataCollection *tdc,
                                           const uint8_t *row_ptr)
{
	YAAP_ASSERT(layout != nullptr);
	YAAP_ASSERT(row_ptr != nullptr);

	uint64_t required = 0;
	for (uint16_t i = 0; i < layout->column_count; ++i)
	{
		const TdcColumnDesc &col = layout->columns[i];
		if (col.kind != TdcColumnKind::STRING_REF)
			continue;
		if (TupleDataLayoutColumnIsNull(layout, row_ptr, i))
			continue;

		TdcStringRef ref;
		std::memcpy(&ref, row_ptr + col.offset, sizeof(ref));
		const char *ptr = TdcStringRefDataPtr(ref,
			tdc != nullptr ? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(tdc)) : nullptr);
		if (ref.len != 0 && ptr == nullptr)
			YaapThrowInternalError("pg_yaap: STRING_REF row-store copy missing heap backing");
		required += TdcStringRefHeapBytes(ref.len);
	}
	const TdcAggregateDesc *aggs = layout->aggregates();
	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
	{
		const TdcAggregateDesc &agg = aggs[a];
		if (agg.kind != TdcAggKind::MIN_STRING && agg.kind != TdcAggKind::MAX_STRING)
			continue;

		TdcStringRef ref;
		std::memcpy(&ref, row_ptr + agg.offset, sizeof(ref));
		if (IsUninitializedTdcStringAgg(ref))
			continue;
		const char *ptr = TdcStringRefDataPtr(ref,
			tdc != nullptr ? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(tdc)) : nullptr);
		if (ref.len != 0 && ptr == nullptr)
			YaapThrowInternalError("pg_yaap: MIN/MAX STRING_REF row-store copy missing heap backing");
		required += TdcStringRefHeapBytes(ref.len);
	}

	return required > UINT32_MAX ? UINT32_MAX : static_cast<uint32_t>(required);
}

bool
TupleDataCollectionHasSpaceForAppend(const TupleDataCollection *tdc,
                                     uint32_t required_heap_bytes)
{
	YAAP_ASSERT(tdc != nullptr);

	const uint32_t row_count = YaapAtomicRead(&tdc->row_count);
	if (row_count >= tdc->row_capacity)
		return false;

	if (required_heap_bytes == 0)
		return true;

	const uint32_t heap_used = YaapAtomicRead(&tdc->heap_used);
	return heap_used <= tdc->heap_capacity &&
		required_heap_bytes <= tdc->heap_capacity - heap_used;
}

uint32_t
TupleDataCollectionAppendRow(TupleDataCollection *tdc, uint8_t **out_row)
{
	YAAP_ASSERT(tdc != nullptr && out_row != nullptr);

	uint32_t my_idx;
	YaapSpinLockAcquire(&tdc->mutex);
	{
		const uint32_t cur = YaapAtomicRead(&tdc->row_count);
		if (cur >= tdc->row_capacity)
		{
			YaapSpinLockRelease(&tdc->mutex);
			*out_row = nullptr;
			return TDC_INVALID_ROW_INDEX;
		}
		my_idx = cur;
		YaapAtomicWrite(&tdc->row_count, my_idx + 1);
	}
	YaapSpinLockRelease(&tdc->mutex);

	*out_row = TupleDataCollectionGetRow(tdc, my_idx);
	return my_idx;
}

void
TupleDataCollectionResetScan(TupleDataCollection *tdc)
{
	YAAP_ASSERT(tdc != nullptr);
	YaapAtomicWrite(&tdc->scan_cursor, 0);
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
