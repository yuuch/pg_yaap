#pragma once

/*
 * row_store/row_copy.hpp
 *
 * Canonical row-to-row copy and string-heap relocation primitives for
 * TupleDataLayout-backed row buffers and TupleDataCollections.
 *
 * Separating explicit semantic primitives prevents each operator (HashJoin,
 * CrossProduct, RangeJoin, HashAggregate, PerfectHashAggregate, Order, TopN)
 * from maintaining ad-hoc row copy loops:
 *   - CopyFixedRow:        flat row_width memcpy when no heap relocation applies
 *   - RelocateStringRefs:  relocates non-null, non-inline STRING_REF columns
 *                          from `src_heap` into `dst_tdc`
 *   - CopyGroupColumns:    copies group/payload columns + validity bitmap only
 *                          (leaves aggregate state offsets untouched)
 *   - CopyAggregateState:  copies aggregate state slots, relocating non-inline
 *                          MIN_STRING/MAX_STRING refs and optionally transferring
 *                          LIST_AGG shared-memory block ownership
 *   - CopyRowWithHeap:     copies an entire TupleDataLayout row (columns,
 *                          validity bitmap, and any aggregate states) and
 *                          relocates all out-of-line string references into
 *                          `dst_tdc`
 */

#include <cstdint>
#include <cstring>

#include "common/exec_error.hpp"
#include "common/exec_host_runtime.hpp"
#include "common/yaap_atomics.hpp"
#include "row_store/tuple_data_collection.hpp"
#include "row_store/tuple_data_layout.hpp"

namespace pg_yaap {
namespace pipeline {

inline void
CopyFixedRow(const TupleDataLayout *layout,
             const uint8_t *src_row,
             uint8_t *dst_row) noexcept
{
	YAAP_ASSERT(layout != nullptr && src_row != nullptr && dst_row != nullptr);
	std::memcpy(dst_row, src_row, layout->row_width);
}

inline void
RelocateStringRefs(const TupleDataLayout *layout,
                   const char *src_heap,
                   TupleDataCollection *dst_tdc,
                   uint8_t *dst_row,
                   const char *err_ctx = "row copy")
{
	YAAP_ASSERT(layout != nullptr && dst_row != nullptr);
	for (uint16_t col_idx = 0; col_idx < layout->column_count; ++col_idx)
	{
		const TdcColumnDesc &col = layout->columns[col_idx];
		if (col.kind != TdcColumnKind::STRING_REF)
			continue;
		if (layout->validity_width > 0 &&
		    TupleDataLayoutColumnIsNull(layout, dst_row, col_idx))
			continue;
		TdcStringRef src_ref{};
		std::memcpy(&src_ref, dst_row + col.offset, sizeof(src_ref));
		if (TdcStringRefIsInline(src_ref))
			continue;
		const char *src_ptr = TdcStringRefDataPtr(src_ref, src_heap);
		TdcStringRef dst_ref{};
		if ((src_ptr == nullptr && src_ref.len != 0) ||
		    dst_tdc == nullptr ||
		    !TupleDataCollectionStoreStringBytes(dst_tdc, src_ptr, src_ref.len, &dst_ref))
			YaapThrowInternalError("pg_yaap: %s ran out of TDC string heap (len=%u)",
			                       err_ctx != nullptr ? err_ctx : "row copy",
			                       src_ref.len);
		std::memcpy(dst_row + col.offset, &dst_ref, sizeof(dst_ref));
	}
}

inline void
CopyGroupColumns(const TupleDataLayout *layout,
                 const char *src_heap,
                 const uint8_t *src_row,
                 TupleDataCollection *dst_tdc,
                 uint8_t *dst_row,
                 const char *err_ctx = "group column copy")
{
	YAAP_ASSERT(layout != nullptr && src_row != nullptr && dst_row != nullptr);
	for (uint16_t col_idx = 0; col_idx < layout->column_count; ++col_idx)
	{
		const TdcColumnDesc &col = layout->columns[col_idx];
		if (layout->validity_width > 0 &&
		    TupleDataLayoutColumnIsNull(layout, src_row, col_idx))
		{
			std::memset(dst_row + col.offset, 0, col.width);
			continue;
		}
		if (col.kind != TdcColumnKind::STRING_REF)
		{
			std::memcpy(dst_row + col.offset, src_row + col.offset, col.width);
			continue;
		}
		TdcStringRef src_ref{};
		std::memcpy(&src_ref, src_row + col.offset, sizeof(src_ref));
		if (TdcStringRefIsInline(src_ref))
		{
			std::memcpy(dst_row + col.offset, &src_ref, sizeof(src_ref));
			continue;
		}
		const char *src_ptr = TdcStringRefDataPtr(src_ref, src_heap);
		TdcStringRef dst_ref{};
		if ((src_ptr == nullptr && src_ref.len != 0) ||
		    dst_tdc == nullptr ||
		    !TupleDataCollectionStoreStringBytes(dst_tdc, src_ptr, src_ref.len, &dst_ref))
			YaapThrowInternalError("pg_yaap: %s ran out of TDC string heap (len=%u)",
			                       err_ctx != nullptr ? err_ctx : "group column copy",
			                       src_ref.len);
		std::memcpy(dst_row + col.offset, &dst_ref, sizeof(dst_ref));
	}
	if (layout->validity_width > 0)
	{
		const uint32_t val_off = TupleDataLayoutValidityOffset(layout);
		const uint32_t val_bytes = TupleDataLayoutValidityStorageWidth(layout);
		std::memcpy(dst_row + val_off, src_row + val_off, val_bytes);
	}
}

inline void
CopyGroupColumns(const TupleDataLayout *layout,
                 const TupleDataCollection *src_tdc,
                 const uint8_t *src_row,
                 TupleDataCollection *dst_tdc,
                 uint8_t *dst_row,
                 const char *err_ctx = "group column copy")
{
	const char *src_heap = (src_tdc != nullptr)
		? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(src_tdc))
		: nullptr;
	CopyGroupColumns(layout, src_heap, src_row, dst_tdc, dst_row, err_ctx);
}

inline void
CopyAggregateState(const TupleDataLayout *layout,
                   const char *src_heap,
                   const uint8_t *src_row,
                   TupleDataCollection *dst_tdc,
                   uint8_t *dst_row,
                   bool transfer_list_agg_ownership = false,
                   const char *err_ctx = "aggregate state copy")
{
	YAAP_ASSERT(layout != nullptr && src_row != nullptr && dst_row != nullptr);
	const TdcAggregateDesc *aggs = layout->aggregates();
	for (uint16_t agg_idx = 0; agg_idx < layout->aggregate_count; ++agg_idx)
	{
		const TdcAggregateDesc &agg = aggs[agg_idx];
		if (agg.kind == TdcAggKind::MIN_STRING || agg.kind == TdcAggKind::MAX_STRING)
		{
			TdcStringRef src_ref{};
			std::memcpy(&src_ref, src_row + agg.offset, sizeof(src_ref));
			if (IsUninitializedTdcStringAgg(src_ref) || TdcStringRefIsInline(src_ref))
			{
				std::memcpy(dst_row + agg.offset, &src_ref, sizeof(src_ref));
				continue;
			}
			const char *src_ptr = TdcStringRefDataPtr(src_ref, src_heap);
			TdcStringRef dst_ref{};
			if ((src_ptr == nullptr && src_ref.len != 0) ||
			    dst_tdc == nullptr ||
			    !TupleDataCollectionStoreStringBytes(dst_tdc, src_ptr, src_ref.len, &dst_ref))
				YaapThrowInternalError("pg_yaap: %s ran out of TDC string heap (string agg len=%u)",
				                       err_ctx != nullptr ? err_ctx : "aggregate state copy",
				                       src_ref.len);
			std::memcpy(dst_row + agg.offset, &dst_ref, sizeof(dst_ref));
			continue;
		}
		const uint16_t width = (agg.width > 0)
			? agg.width
			: TupleDataLayoutAggregateWidth(agg.kind);
		std::memcpy(dst_row + agg.offset, src_row + agg.offset, width);
		if (transfer_list_agg_ownership && agg.kind == TdcAggKind::LIST_AGG)
		{
			AggListState st{};
			std::memcpy(&st, src_row + agg.offset, sizeof(st));
			st.head_block_dp = kInvalidShmemPtr;
			st.tail_block_dp = kInvalidShmemPtr;
			st.count = 0;
			std::memcpy(const_cast<uint8_t *>(src_row) + agg.offset, &st, sizeof(st));
		}
	}
}

inline void
CopyAggregateState(const TupleDataLayout *layout,
                   const TupleDataCollection *src_tdc,
                   const uint8_t *src_row,
                   TupleDataCollection *dst_tdc,
                   uint8_t *dst_row,
                   bool transfer_list_agg_ownership = false,
                   const char *err_ctx = "aggregate state copy")
{
	const char *src_heap = (src_tdc != nullptr)
		? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(src_tdc))
		: nullptr;
	CopyAggregateState(layout, src_heap, src_row, dst_tdc, dst_row,
	                   transfer_list_agg_ownership, err_ctx);
}

inline void
CopyRowWithHeap(const TupleDataLayout *layout,
                const char *src_heap,
                const uint8_t *src_row,
                TupleDataCollection *dst_tdc,
                uint8_t *dst_row,
                const char *err_ctx = "row copy",
                bool transfer_list_agg_ownership = false)
{
	CopyFixedRow(layout, src_row, dst_row);
	if (layout->validity_width > 0)
	{
		for (uint16_t col_idx = 0; col_idx < layout->column_count; ++col_idx)
		{
			if (TupleDataLayoutColumnIsNull(layout, dst_row, col_idx))
			{
				const TdcColumnDesc &col = layout->columns[col_idx];
				std::memset(dst_row + col.offset, 0, col.width);
			}
		}
	}
	RelocateStringRefs(layout, src_heap, dst_tdc, dst_row, err_ctx);
	if (layout->aggregate_count > 0 &&
	    (TdcLayoutHasStringAgg(layout) ||
	     (transfer_list_agg_ownership && TdcLayoutHasListAgg(layout))))
	{
		CopyAggregateState(layout, src_heap, src_row, dst_tdc, dst_row,
		                   transfer_list_agg_ownership, err_ctx);
	}
}

inline void
CopyRowWithHeap(const TupleDataLayout *layout,
                const TupleDataCollection *src_tdc,
                const uint8_t *src_row,
                TupleDataCollection *dst_tdc,
                uint8_t *dst_row,
                const char *err_ctx = "row copy",
                bool transfer_list_agg_ownership = false)
{
	const char *src_heap = (src_tdc != nullptr)
		? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(src_tdc))
		: nullptr;
	CopyRowWithHeap(layout, src_heap, src_row, dst_tdc, dst_row,
	                err_ctx, transfer_list_agg_ownership);
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
