#include "runtime/execution_slots.hpp"
#include "operators/sort_window/exec_top_n.hpp"
#include "common/trace_probe.hpp"

extern "C" {
#include "postgres.h"
#include "storage/lwlock.h"
#include "utils/dsa.h"
#include "utils/elog.h"
#include "utils/palloc.h"
#include "utils/varlena.h"
}

#include "postgres/compat/pg_yaap_guc.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "common/dsa_allocation.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"
#include "functions/kernels/kernel_common.hpp"
#include "types/temporal_compare.hpp"
#include "runtime/cancel.hpp"
#include "runtime/pipeline_descriptor.hpp"
#include "row_store/tuple_data_ops.hpp"

namespace pg_yaap {
namespace pipeline {

namespace {

static TopNSharedPayload *
ResolvePayload(dsa_area *dsa, dsa_pointer payload_dp)
{
	return DsaPointerIsValid(payload_dp)
		? static_cast<TopNSharedPayload *>(dsa_get_address(dsa, payload_dp))
		: nullptr;
}



static inline int
CompareSortStrings(const char *lhs_ptr,
				   uint32_t lhs_len,
				   const char *rhs_ptr,
				   uint32_t rhs_len,
				   uint8_t col_flags,
				   Oid collation_oid)
{
	if ((col_flags & kTdcColFlagIsInterval) != 0)
		return yaap::core::CompareIntervalBytes(lhs_ptr, lhs_len, rhs_ptr, rhs_len);
	if ((col_flags & kTdcColFlagIsTimetz) != 0)
		return yaap::core::CompareTimetzBytes(lhs_ptr, lhs_len, rhs_ptr, rhs_len);
	const char *lptr = lhs_ptr != nullptr ? lhs_ptr : "";
	const char *rptr = rhs_ptr != nullptr ? rhs_ptr : "";
	if ((col_flags & kTdcColFlagTrimsTrailingSpaces) != 0)
	{
		while (lhs_len > 0 && lptr[lhs_len - 1] == ' ')
			--lhs_len;
		while (rhs_len > 0 && rptr[rhs_len - 1] == ' ')
			--rhs_len;
	}
	if (OidIsValid(collation_oid))
	{
		const int c = varstr_cmp(lptr, static_cast<int>(lhs_len),
								 rptr, static_cast<int>(rhs_len),
								 collation_oid);
		return (c < 0) ? -1 : (c > 0 ? 1 : 0);
	}
	const uint32_t cmp_len = lhs_len < rhs_len ? lhs_len : rhs_len;
	int cmp = cmp_len > 0 ? std::memcmp(lptr, rptr, cmp_len) : 0;
	if (cmp != 0)
		return cmp < 0 ? -1 : 1;
	return (lhs_len < rhs_len) ? -1 : (lhs_len > rhs_len ? 1 : 0);
}

static int
CompareStoredRows(const TupleDataLayout *layout,
                  const SortKeyDesc *sort_keys,
                  uint16_t n_sort_keys,
                  const TupleDataCollection *lhs_tdc,
                  const uint8_t *lhs_row,
                  const TupleDataCollection *rhs_tdc,
                  const uint8_t *rhs_row)
{
	for (uint16_t key_idx = 0; key_idx < n_sort_keys; ++key_idx)
	{
		const SortKeyDesc &key = sort_keys[key_idx];
		if (key.col_idx >= layout->column_count)
			continue;
		const bool lhs_null = TupleDataLayoutColumnIsNull(layout, lhs_row, key.col_idx);
		const bool rhs_null = TupleDataLayoutColumnIsNull(layout, rhs_row, key.col_idx);
		if (lhs_null != rhs_null)
			return lhs_null == key.nulls_first ? -1 : 1;
		if (lhs_null)
			continue;
		const TdcColumnDesc &col = layout->columns[key.col_idx];
		int cmp = 0;
		switch (col.kind)
		{
			case TdcColumnKind::UINT8:
			{
				uint8_t lhs = 0, rhs = 0;
				std::memcpy(&lhs, lhs_row + col.offset, sizeof(lhs));
				std::memcpy(&rhs, rhs_row + col.offset, sizeof(rhs));
				cmp = (lhs < rhs) ? -1 : (lhs > rhs) ? 1 : 0;
				break;
			}
			case TdcColumnKind::INT16:
			{
				int16_t lhs = 0, rhs = 0;
				std::memcpy(&lhs, lhs_row + col.offset, sizeof(lhs));
				std::memcpy(&rhs, rhs_row + col.offset, sizeof(rhs));
				cmp = (lhs < rhs) ? -1 : (lhs > rhs) ? 1 : 0;
				break;
			}
			case TdcColumnKind::INT32:
			{
				int32_t lhs = 0;
				int32_t rhs = 0;
				std::memcpy(&lhs, lhs_row + col.offset, sizeof(lhs));
				std::memcpy(&rhs, rhs_row + col.offset, sizeof(rhs));
				cmp = (lhs < rhs) ? -1 : (lhs > rhs) ? 1 : 0;
				break;
			}
			case TdcColumnKind::UINT32:
			{
				uint32_t lhs = 0, rhs = 0;
				std::memcpy(&lhs, lhs_row + col.offset, sizeof(lhs));
				std::memcpy(&rhs, rhs_row + col.offset, sizeof(rhs));
				cmp = (lhs < rhs) ? -1 : (lhs > rhs) ? 1 : 0;
				break;
			}
			case TdcColumnKind::INT64:
			{
				int64_t lhs = 0;
				int64_t rhs = 0;
				std::memcpy(&lhs, lhs_row + col.offset, sizeof(lhs));
				std::memcpy(&rhs, rhs_row + col.offset, sizeof(rhs));
				cmp = (lhs < rhs) ? -1 : (lhs > rhs) ? 1 : 0;
				break;
			}
			case TdcColumnKind::INT128:
			{
				NumericWideInt lhs = 0;
				NumericWideInt rhs = 0;
				std::memcpy(&lhs, lhs_row + col.offset, sizeof(lhs));
				std::memcpy(&rhs, rhs_row + col.offset, sizeof(rhs));
				cmp = (lhs < rhs) ? -1 : (lhs > rhs) ? 1 : 0;
				break;
			}
			case TdcColumnKind::FLOAT32:
			{
				float lhs = 0, rhs = 0;
				std::memcpy(&lhs, lhs_row + col.offset, sizeof(lhs));
				std::memcpy(&rhs, rhs_row + col.offset, sizeof(rhs));
				cmp = ::yaap::core::kernels::CompareFloatPg(lhs, rhs);
				break;
			}
			case TdcColumnKind::FLOAT64:
			{
				double lhs = 0;
				double rhs = 0;
				std::memcpy(&lhs, lhs_row + col.offset, sizeof(lhs));
				std::memcpy(&rhs, rhs_row + col.offset, sizeof(rhs));
				cmp = ::yaap::core::kernels::CompareDoublePg(lhs, rhs);
				break;
			}
			case TdcColumnKind::STRING_REF:
			{
				TdcStringRef lhs_ref;
				TdcStringRef rhs_ref;
				std::memcpy(&lhs_ref, lhs_row + col.offset, sizeof(lhs_ref));
				std::memcpy(&rhs_ref, rhs_row + col.offset, sizeof(rhs_ref));
				const char *lhs_ptr = TdcStringRefDataPtr(lhs_ref,
					reinterpret_cast<const char *>(TupleDataCollectionHeapConst(lhs_tdc)));
				const char *rhs_ptr = TdcStringRefDataPtr(rhs_ref,
					reinterpret_cast<const char *>(TupleDataCollectionHeapConst(rhs_tdc)));
				cmp = CompareSortStrings(lhs_ptr, lhs_ref.len, rhs_ptr, rhs_ref.len,
										 col.flags, key.collation_oid);
				break;
			}
		}
		if (cmp != 0)
			return key.asc ? cmp : -cmp;
	}
	return 0;
}

static int
CompareChunkRowToStoredRow(const SchemaDescriptor *input_schema,
                           const TupleDataLayout *layout,
                           const SortKeyDesc *sort_keys,
                           uint16_t n_sort_keys,
                           const PipelineChunk &chunk,
                           uint16_t row_idx,
                           const TupleDataCollection *stored_tdc,
                           const uint8_t *stored_row)
{
	for (uint16_t key_idx = 0; key_idx < n_sort_keys; ++key_idx)
	{
		const SortKeyDesc &key = sort_keys[key_idx];
		if (key.col_idx >= layout->column_count)
			continue;
		const ColumnSchema &schema_col = input_schema->columns[key.col_idx];
		const TdcColumnDesc &col = layout->columns[key.col_idx];
		if (layout->validity_width > 0)
		{
			const bool lhs_null = chunk.is_null(schema_col.chunk_slot, row_idx);
			const bool rhs_null = TupleDataLayoutColumnIsNull(layout, stored_row, key.col_idx);
			if (lhs_null != rhs_null)
				return lhs_null == key.nulls_first ? -1 : 1;
			if (lhs_null)
				continue;
		}
		int cmp = 0;
		switch (col.kind)
		{
			case TdcColumnKind::UINT8:
			{
				const uint8_t lhs = chunk.get_uint8(schema_col.chunk_slot, row_idx);
				uint8_t rhs = 0;
				std::memcpy(&rhs, stored_row + col.offset, sizeof(rhs));
				cmp = (lhs < rhs) ? -1 : (lhs > rhs) ? 1 : 0;
				break;
			}
			case TdcColumnKind::INT16:
			{
				const int16_t lhs = chunk.get_int16(schema_col.chunk_slot, row_idx);
				int16_t rhs = 0;
				std::memcpy(&rhs, stored_row + col.offset, sizeof(rhs));
				cmp = (lhs < rhs) ? -1 : (lhs > rhs) ? 1 : 0;
				break;
			}
			case TdcColumnKind::INT32:
			{
				const int32_t lhs = chunk.get_int32(schema_col.chunk_slot, row_idx);
				int32_t rhs = 0;
				std::memcpy(&rhs, stored_row + col.offset, sizeof(rhs));
				cmp = (lhs < rhs) ? -1 : (lhs > rhs) ? 1 : 0;
				break;
			}
			case TdcColumnKind::UINT32:
			{
				const uint32_t lhs = chunk.get_uint32(schema_col.chunk_slot, row_idx);
				uint32_t rhs = 0;
				std::memcpy(&rhs, stored_row + col.offset, sizeof(rhs));
				cmp = (lhs < rhs) ? -1 : (lhs > rhs) ? 1 : 0;
				break;
			}
			case TdcColumnKind::INT64:
			{
				const int64_t lhs = chunk.get_int64(schema_col.chunk_slot, row_idx);
				int64_t rhs = 0;
				std::memcpy(&rhs, stored_row + col.offset, sizeof(rhs));
				cmp = (lhs < rhs) ? -1 : (lhs > rhs) ? 1 : 0;
				break;
			}
			case TdcColumnKind::INT128:
			{
				const NumericWideInt lhs = chunk.get_int128(schema_col.chunk_slot, row_idx);
				NumericWideInt rhs = 0;
				std::memcpy(&rhs, stored_row + col.offset, sizeof(rhs));
				cmp = (lhs < rhs) ? -1 : (lhs > rhs) ? 1 : 0;
				break;
			}
			case TdcColumnKind::FLOAT32:
			{
				const float lhs = chunk.get_float32(schema_col.chunk_slot, row_idx);
				float rhs = 0;
				std::memcpy(&rhs, stored_row + col.offset, sizeof(rhs));
				cmp = ::yaap::core::kernels::CompareFloatPg(lhs, rhs);
				break;
			}
			case TdcColumnKind::FLOAT64:
			{
				const double lhs = chunk.get_double(schema_col.chunk_slot, row_idx);
				double rhs = 0;
				std::memcpy(&rhs, stored_row + col.offset, sizeof(rhs));
				cmp = ::yaap::core::kernels::CompareDoublePg(lhs, rhs);
				break;
			}
			case TdcColumnKind::STRING_REF:
			{
				const VecStringRef lhs_ref = chunk.get_string_ref(schema_col.chunk_slot, row_idx);
				TdcStringRef rhs_ref;
				std::memcpy(&rhs_ref, stored_row + col.offset, sizeof(rhs_ref));
				const char *lhs_ptr = chunk.get_string_ptr(schema_col.chunk_slot, row_idx);
				const char *rhs_ptr = TdcStringRefDataPtr(rhs_ref,
					reinterpret_cast<const char *>(TupleDataCollectionHeapConst(stored_tdc)));
				cmp = CompareSortStrings(lhs_ptr, lhs_ref.len, rhs_ptr, rhs_ref.len,
										 col.flags, key.collation_oid);
				break;
			}
		}
		if (cmp != 0)
			return key.asc ? cmp : -cmp;
	}
	return 0;
}

static void
CopyStoredRow(const TupleDataLayout *layout,
              const TupleDataCollection *src_tdc,
              const uint8_t *src_row,
              TupleDataCollection *dst_tdc,
              uint8_t *dst_row)
{
	if (layout->validity_width > 0)
	{
		const uint32_t validity_off = TupleDataLayoutValidityOffset(layout);
		const uint32_t validity_bytes = TupleDataLayoutValidityStorageWidth(layout);
		std::memcpy(dst_row + validity_off, src_row + validity_off, validity_bytes);
	}
	for (uint16_t col_idx = 0; col_idx < layout->column_count; ++col_idx)
	{
		const TdcColumnDesc &col = layout->columns[col_idx];
		if (TupleDataLayoutColumnIsNull(layout, src_row, col_idx))
		{
			std::memset(dst_row + col.offset, 0, col.width);
			continue;
		}
		if (col.kind != TdcColumnKind::STRING_REF)
		{
			std::memcpy(dst_row + col.offset, src_row + col.offset, col.width);
			continue;
		}

		TdcStringRef src_ref;
		std::memcpy(&src_ref, src_row + col.offset, sizeof(src_ref));
		const char *src_ptr = TdcStringRefDataPtr(src_ref,
			reinterpret_cast<const char *>(TupleDataCollectionHeapConst(src_tdc)));
		TdcStringRef dst_ref;
		if (!TupleDataCollectionStoreStringBytes(dst_tdc, src_ptr, src_ref.len, &dst_ref))
			elog(ERROR, "pg_yaap: top-N TDC ran out of heap");
		std::memcpy(dst_row + col.offset, &dst_ref, sizeof(dst_ref));
	}
}

static inline bool
TdcHasHeapSpace(const TupleDataCollection *tdc, uint32_t required_heap_bytes)
{
	if (required_heap_bytes == 0)
		return true;
	const uint32_t heap_used = pg_atomic_read_u32(
		const_cast<pg_atomic_uint32 *>(&tdc->heap_used));
	return heap_used <= tdc->heap_capacity &&
		required_heap_bytes <= tdc->heap_capacity - heap_used;
}

static uint32_t
AmortizedTopNHeapCapacity(const TupleDataLayout *layout, uint32_t max_rows, uint64_t heap_needed)
{
	const uint64_t default_cap = TupleDataCollectionDefaultHeapCapacity(layout, max_rows);
	const uint64_t amortized_cap = std::min<uint64_t>(
		UINT32_MAX,
		std::max<uint64_t>(default_cap, std::max<uint64_t>(heap_needed * 2ULL, heap_needed + 4096ULL)));
	return static_cast<uint32_t>(amortized_cap);
}

static TupleDataCollection *
AllocateLocalTdc(const TupleDataLayout *layout,
                 dsa_pointer layout_dp,
                 uint32_t max_rows)
{
	const uint32_t heap_capacity = TupleDataCollectionDefaultHeapCapacity(layout, max_rows);
	const size_t alloc_bytes = TupleDataCollectionCheckedAllocSize(max_rows, layout->row_width, heap_capacity);
	auto *tdc = static_cast<TupleDataCollection *>(palloc0(alloc_bytes));
	TupleDataCollectionInit(tdc, max_rows, layout->row_width, layout_dp, heap_capacity);
	return tdc;
}

static TupleDataCollection *
RebuildLocalTdc(const TupleDataLayout *layout,
                dsa_pointer layout_dp,
                uint32_t max_rows,
                const TupleDataCollection *old_tdc,
                const PipelineChunk *append_chunk,
                uint16_t append_row_idx,
                uint32_t replace_row_idx)
{
	uint64_t heap_needed = 0;
	const uint32_t row_count = old_tdc != nullptr ? pg_atomic_read_u32(
		const_cast<pg_atomic_uint32 *>(&old_tdc->row_count)) : 0;
	for (uint32_t row_idx = 0; row_idx < row_count; ++row_idx)
	{
		if (row_idx == replace_row_idx)
			continue;
		heap_needed += TupleDataCollectionRequiredHeapBytesForRow(layout,
			old_tdc,
			TupleDataCollectionGetRowConst(old_tdc, row_idx));
	}
	if (append_chunk != nullptr)
		heap_needed += TupleDataCollectionRequiredHeapBytesForChunkRow(layout, *append_chunk, append_row_idx);

	const uint32_t heap_capacity = AmortizedTopNHeapCapacity(layout, max_rows, heap_needed);

	const size_t alloc_bytes = TupleDataCollectionCheckedAllocSize(max_rows, layout->row_width, heap_capacity);
	auto *new_tdc = static_cast<TupleDataCollection *>(palloc0(alloc_bytes));
	TupleDataCollectionInit(new_tdc, max_rows, layout->row_width, layout_dp, heap_capacity);
	for (uint32_t row_idx = 0; row_idx < row_count; ++row_idx)
	{
		if (row_idx == replace_row_idx)
			continue;
		uint8_t *dst = nullptr;
		if (TupleDataCollectionAppendRow(new_tdc, &dst) == TDC_INVALID_ROW_INDEX)
			elog(ERROR, "pg_yaap: local top-N rebuild overflow");
		CopyStoredRow(layout, old_tdc, TupleDataCollectionGetRowConst(old_tdc, row_idx), new_tdc, dst);
	}
	uint8_t *dst = nullptr;
	if (TupleDataCollectionAppendRow(new_tdc, &dst) == TDC_INVALID_ROW_INDEX)
		elog(ERROR, "pg_yaap: local top-N append overflow");
	Scatter(layout, new_tdc, dst, *append_chunk, append_row_idx);
	return new_tdc;
}

static dsa_pointer
RebuildGlobalTdc(ExecCtx &ctx,
                 TopNGlobalState &global,
                 const PipelineChunk *append_chunk,
                 uint16_t append_row_idx,
                 uint32_t replace_row_idx,
                 const TupleDataCollection *append_tdc,
                 const uint8_t *append_row_ptr)
{
	TupleDataCollection *old_tdc = global.global_tdc;
	const uint32_t row_count = old_tdc != nullptr ? pg_atomic_read_u32(&old_tdc->row_count) : 0;
	uint64_t heap_needed = 0;
	for (uint32_t row_idx = 0; row_idx < row_count; ++row_idx)
	{
		if (row_idx == replace_row_idx)
			continue;
		heap_needed += TupleDataCollectionRequiredHeapBytesForRow(global.layout,
			old_tdc,
			TupleDataCollectionGetRowConst(old_tdc, row_idx));
	}
	if (append_chunk != nullptr)
		heap_needed += TupleDataCollectionRequiredHeapBytesForChunkRow(global.layout, *append_chunk, append_row_idx);
	else if (append_tdc != nullptr && append_row_ptr != nullptr)
		heap_needed += TupleDataCollectionRequiredHeapBytesForRow(global.layout, append_tdc, append_row_ptr);

	const uint32_t heap_capacity = AmortizedTopNHeapCapacity(global.layout, global.max_rows, heap_needed);

	dsa_pointer new_tdc_dp = TupleDataCollectionAllocate(ctx.dsa,
		global.max_rows,
		global.layout->row_width,
		heap_capacity);
	auto *new_tdc = static_cast<TupleDataCollection *>(dsa_get_address(ctx.dsa, new_tdc_dp));
	TupleDataCollectionInit(new_tdc,
		global.max_rows,
		global.layout->row_width,
		global.layout_dp,
		heap_capacity);
	for (uint32_t row_idx = 0; row_idx < row_count; ++row_idx)
	{
		if (row_idx == replace_row_idx)
			continue;
		uint8_t *dst = nullptr;
		if (TupleDataCollectionAppendRow(new_tdc, &dst) == TDC_INVALID_ROW_INDEX)
			elog(ERROR, "pg_yaap: global top-N rebuild overflow");
		CopyStoredRow(global.layout,
			old_tdc,
			TupleDataCollectionGetRowConst(old_tdc, row_idx),
			new_tdc,
			dst);
	}
	uint8_t *dst = nullptr;
	if (TupleDataCollectionAppendRow(new_tdc, &dst) == TDC_INVALID_ROW_INDEX)
		elog(ERROR, "pg_yaap: global top-N append overflow");
	if (append_chunk != nullptr)
		Scatter(global.layout, new_tdc, dst, *append_chunk, append_row_idx);
	else
		CopyStoredRow(global.layout, append_tdc, append_row_ptr, new_tdc, dst);

	global.payload->tdc_dp = new_tdc_dp;
	global.global_tdc = new_tdc;
	return new_tdc_dp;
}

static void
HeapSiftDown(PgVector<uint32_t> &heap,
             size_t start_pos,
             const TupleDataLayout *layout,
             const SortKeyDesc *sort_keys,
             uint16_t n_sort_keys,
             const TupleDataCollection *tdc)
{
	const size_t n = heap.size();
	size_t pos = start_pos;
	while (true)
	{
		const size_t left = 2 * pos + 1;
		if (left >= n)
			break;
		size_t worst = left;
		const size_t right = left + 1;
		if (right < n &&
			CompareStoredRows(layout,
				sort_keys,
				n_sort_keys,
				tdc,
				TupleDataCollectionGetRowConst(tdc, heap[right]),
				tdc,
				TupleDataCollectionGetRowConst(tdc, heap[left])) > 0)
		{
			worst = right;
		}
		if (CompareStoredRows(layout,
				sort_keys,
				n_sort_keys,
				tdc,
				TupleDataCollectionGetRowConst(tdc, heap[worst]),
				tdc,
				TupleDataCollectionGetRowConst(tdc, heap[pos])) <= 0)
		{
			break;
		}
		std::swap(heap[pos], heap[worst]);
		pos = worst;
	}
}

static void
BuildMaxHeap(PgVector<uint32_t> &heap,
             uint32_t row_count,
             const TupleDataLayout *layout,
             const SortKeyDesc *sort_keys,
             uint16_t n_sort_keys,
             const TupleDataCollection *tdc)
{
	heap.clear();
	if (row_count == 0)
		return;
	heap.reserve(row_count);
	for (uint32_t i = 0; i < row_count; ++i)
		heap.push_back(i);
	for (size_t pos = row_count / 2; pos > 0; --pos)
		HeapSiftDown(heap, pos - 1, layout, sort_keys, n_sort_keys, tdc);
}

static uint32_t
FindWorstStoredRowIndex(const TupleDataLayout *layout,
                        const SortKeyDesc *sort_keys,
                        uint16_t n_sort_keys,
                        const TupleDataCollection *tdc)
{
	const uint32_t row_count = pg_atomic_read_u32(const_cast<pg_atomic_uint32 *>(&tdc->row_count));
	uint32_t worst_idx = 0;
	for (uint32_t row_idx = 1; row_idx < row_count; ++row_idx)
	{
		if (CompareStoredRows(layout,
			sort_keys,
			n_sort_keys,
			tdc,
			TupleDataCollectionGetRowConst(tdc, row_idx),
			tdc,
			TupleDataCollectionGetRowConst(tdc, worst_idx)) > 0)
			worst_idx = row_idx;
	}
	return worst_idx;
}

}  // namespace

int
ExecTopN::MaxThreads(ExecCtx &ctx) const
{
	return static_cast<int>(ExecutionWorkerCount(ctx));
}

void
ExecTopN::InitializeSharedSinkState(ExecCtx &ctx)
{
	dsa_pointer payload_dp = DsaPointerIsValid(shared_payload_dp_)
		? shared_payload_dp_
		: LoadSharedPayloadFromDescriptor(this);
	if (DsaPointerIsValid(payload_dp))
		return;
	if (layout_ == nullptr)
		elog(ERROR, "pg_yaap: top-N initialize missing layout");

	payload_dp = dsa_allocate0(ctx.dsa, sizeof(TopNSharedPayload));
	auto *sp = static_cast<TopNSharedPayload *>(dsa_get_address(ctx.dsa, payload_dp));
	LWLockInitialize(&sp->mutex, LWTRANCHE_PARALLEL_QUERY_DSA);
	sp->sort_indices_dp = InvalidDsaPointer;
	sp->finalized = false;
	sp->offset_rows = offset_rows_;

	const uint32_t heap_cap = TupleDataCollectionDefaultHeapCapacity(layout_, max_rows_);
	sp->tdc_dp = TupleDataCollectionAllocate(ctx.dsa, max_rows_, layout_->row_width, heap_cap);
	auto *tdc = static_cast<TupleDataCollection *>(dsa_get_address(ctx.dsa, sp->tdc_dp));
	TupleDataCollectionInit(tdc, max_rows_, layout_->row_width, layout_dp_, heap_cap);

	shared_payload_dp_ = payload_dp;
	StoreSharedPayloadOnDescriptor(this, payload_dp);
}

std::unique_ptr<GlobalSinkState>
ExecTopN::GetGlobalSinkState(ExecCtx &ctx)
{
	auto state = std::make_unique<TopNGlobalState>();
	state->dsa = ctx.dsa;
	state->layout_dp = layout_dp_;
	state->n_sort_keys = n_sort_keys_;
	state->shared_payload_dp = DsaPointerIsValid(shared_payload_dp_) ?
		shared_payload_dp_ : LoadSharedPayloadFromDescriptor(this);
	state->input_schema = input_schema_;
	state->layout = layout_;
	state->sort_keys = sort_keys_;
	state->payload = ResolvePayload(ctx.dsa, state->shared_payload_dp);
	state->global_tdc = state->payload != nullptr && DsaPointerIsValid(state->payload->tdc_dp)
		? static_cast<TupleDataCollection *>(dsa_get_address(ctx.dsa, state->payload->tdc_dp))
		: nullptr;
	state->sort_indices_dp = state->payload != nullptr ? state->payload->sort_indices_dp : InvalidDsaPointer;
	state->max_rows = max_rows_;
	if (state->input_schema == nullptr || state->layout == nullptr || state->sort_keys == nullptr ||
		state->payload == nullptr || state->global_tdc == nullptr)
		elog(ERROR, "pg_yaap: top-N global state missing layout/sort keys/payload");
	return state;
}

std::unique_ptr<LocalSinkState>
ExecTopN::GetLocalSinkState(ExecCtx &ctx, GlobalSinkState &gstate)
{
	(void) ctx;
	auto &global = static_cast<TopNGlobalState &>(gstate);
	auto local = std::make_unique<TopNLocalSinkState>();
	local->use_local = (global.max_rows > 0 && global.max_rows <= 4096);
	return local;
}

SinkResultType
ExecTopN::SinkChunk(ExecCtx &ctx, PipelineChunk &in, OperatorSinkInput &input)
{
	auto &global = static_cast<TopNGlobalState &>(input.global_state);
	auto &local = static_cast<TopNLocalSinkState &>(input.local_state);
	if (local.use_local)
	{
		if (local.local_tdc == nullptr)
			local.local_tdc = AllocateLocalTdc(global.layout, global.layout_dp, global.max_rows);
		for (uint16_t row_idx = 0; row_idx < in.count; ++row_idx)
		{
			if (PipelineCancelRequestedEvery(ctx, row_idx))
				return SinkResultType::FINISHED;
			const uint32_t row_count = pg_atomic_read_u32(&local.local_tdc->row_count);
			if (row_count >= global.max_rows)
			{
				if (local.heap.size() != row_count)
					BuildMaxHeap(local.heap, row_count, global.layout,
						global.sort_keys, global.n_sort_keys, local.local_tdc);
				const uint32_t worst_idx = local.heap[0];
				const uint8_t *worst_row = TupleDataCollectionGetRowConst(local.local_tdc, worst_idx);
				if (CompareChunkRowToStoredRow(global.input_schema,
					global.layout,
					global.sort_keys,
					global.n_sort_keys,
					in,
					row_idx,
					local.local_tdc,
					worst_row) < 0)
				{
					const uint32_t req_heap = TupleDataCollectionRequiredHeapBytesForChunkRow(
						global.layout, in, row_idx);
					if (TdcHasHeapSpace(local.local_tdc, req_heap))
					{
						uint8_t *dst = TupleDataCollectionGetRow(local.local_tdc, worst_idx);
						std::memset(dst, 0, global.layout->row_width);
						Scatter(global.layout, local.local_tdc, dst, in, row_idx);
						HeapSiftDown(local.heap, 0, global.layout,
							global.sort_keys, global.n_sort_keys, local.local_tdc);
					}
					else
					{
						TupleDataCollection *old_tdc = local.local_tdc;
						local.local_tdc = RebuildLocalTdc(global.layout,
							global.layout_dp,
							global.max_rows,
							old_tdc,
							&in,
							row_idx,
							worst_idx);
						pfree(old_tdc);
						const uint32_t new_count = pg_atomic_read_u32(&local.local_tdc->row_count);
						BuildMaxHeap(local.heap, new_count, global.layout,
							global.sort_keys, global.n_sort_keys, local.local_tdc);
					}
				}
				continue;
			}
			if (!TupleDataCollectionHasSpaceForAppend(local.local_tdc,
				TupleDataCollectionRequiredHeapBytesForChunkRow(global.layout, in, row_idx)))
			{
				TupleDataCollection *old_tdc = local.local_tdc;
				local.local_tdc = RebuildLocalTdc(global.layout,
					global.layout_dp,
					global.max_rows,
					old_tdc,
					&in,
					row_idx,
					UINT32_MAX);
				pfree(old_tdc);
				local.heap.clear();
				continue;
			}
			uint8_t *dst = nullptr;
			const uint32_t appended_idx = TupleDataCollectionAppendRow(local.local_tdc, &dst);
			if (appended_idx == TDC_INVALID_ROW_INDEX)
				elog(ERROR, "pg_yaap: local top-N row capacity exceeded");
			Scatter(global.layout, local.local_tdc, dst, in, row_idx);
		}
		return SinkResultType::NEED_MORE_INPUT;
	}
	for (uint16_t row_idx = 0; row_idx < in.count; ++row_idx)
	{
		if (PipelineCancelRequestedEvery(ctx, row_idx))
			return SinkResultType::FINISHED;
		/* DSA allocation/free and ERROR are legal under LWLock, never under a
		 * spinlock. Release the lock on any PG error path via PG_CATCH. */
		::pg_yaap::pipeline::YaapLWLockAcquireTraced(&global.payload->mutex, LW_EXCLUSIVE, ::pg_yaap::pipeline::YaapTraceLockSite::TOP_N);
		PG_TRY();
		{
			yaap::postgres::InvokeWithCppToPgBridge([&]() {
			global.global_tdc = DsaPointerIsValid(global.payload->tdc_dp)
				? static_cast<TupleDataCollection *>(dsa_get_address(ctx.dsa, global.payload->tdc_dp))
				: nullptr;
			if (global.global_tdc == nullptr)
				elog(ERROR, "pg_yaap: top-N sink missing global TDC");
			const uint32_t row_count = pg_atomic_read_u32(&global.global_tdc->row_count);
			if (row_count >= global.max_rows)
			{
				const uint32_t worst_idx = FindWorstStoredRowIndex(global.layout,
					global.sort_keys,
					global.n_sort_keys,
					global.global_tdc);
				const uint8_t *worst_row = TupleDataCollectionGetRowConst(global.global_tdc, worst_idx);
				if (CompareChunkRowToStoredRow(global.input_schema,
					global.layout,
					global.sort_keys,
					global.n_sort_keys,
					in,
					row_idx,
					global.global_tdc,
					worst_row) < 0)
				{
					dsa_pointer old_tdc_dp = global.payload->tdc_dp;
					dsa_pointer new_tdc_dp = RebuildGlobalTdc(ctx,
						global,
						&in,
						row_idx,
						worst_idx,
						nullptr,
						nullptr);
					global.payload->tdc_dp = new_tdc_dp;
					global.global_tdc = static_cast<TupleDataCollection *>(dsa_get_address(ctx.dsa, new_tdc_dp));
					if (DsaPointerIsValid(old_tdc_dp))
						dsa_free(ctx.dsa, old_tdc_dp);
				}
			}
			else if (!TupleDataCollectionHasSpaceForAppend(global.global_tdc,
				TupleDataCollectionRequiredHeapBytesForChunkRow(global.layout, in, row_idx)))
			{
				dsa_pointer old_tdc_dp = global.payload->tdc_dp;
				dsa_pointer new_tdc_dp = RebuildGlobalTdc(ctx,
					global,
					&in,
					row_idx,
					UINT32_MAX,
					nullptr,
					nullptr);
				global.payload->tdc_dp = new_tdc_dp;
				global.global_tdc = static_cast<TupleDataCollection *>(dsa_get_address(ctx.dsa, new_tdc_dp));
				if (DsaPointerIsValid(old_tdc_dp))
					dsa_free(ctx.dsa, old_tdc_dp);
			}
			else
			{
				uint8_t *dst = nullptr;
				if (TupleDataCollectionAppendRow(global.global_tdc, &dst) == TDC_INVALID_ROW_INDEX)
					elog(ERROR, "pg_yaap: global top-N row capacity exceeded");
				Scatter(global.layout, global.global_tdc, dst, in, row_idx);
			}
			});
		}
		PG_CATCH();
		{
			LWLockRelease(&global.payload->mutex);
			PG_RE_THROW();
		}
		PG_END_TRY();
		LWLockRelease(&global.payload->mutex);
	}
	return SinkResultType::NEED_MORE_INPUT;
}

SinkCombineResultType
ExecTopN::FinishLocalSink(ExecCtx &ctx, OperatorSinkCombineInput &input)
{
	if (input.local_state == nullptr)
		return SinkCombineResultType::FINISHED;
	auto &global = static_cast<TopNGlobalState &>(input.global_state);
	auto &local = static_cast<TopNLocalSinkState &>(*input.local_state);
	if (!local.use_local || local.local_tdc == nullptr)
		return SinkCombineResultType::FINISHED;

	const uint32_t local_count = pg_atomic_read_u32(&local.local_tdc->row_count);
	if (local_count == 0)
	{
		pfree(local.local_tdc);
		local.local_tdc = nullptr;
		return SinkCombineResultType::FINISHED;
	}

	/* Merge at most max_rows local candidates into the shared TopN TDC once. */
	::pg_yaap::pipeline::YaapLWLockAcquireTraced(&global.payload->mutex, LW_EXCLUSIVE, ::pg_yaap::pipeline::YaapTraceLockSite::TOP_N);
	PG_TRY();
	{
		yaap::postgres::InvokeWithCppToPgBridge([&]() {
		PgVector<uint32_t> gheap;
		global.global_tdc = DsaPointerIsValid(global.payload->tdc_dp)
			? static_cast<TupleDataCollection *>(dsa_get_address(ctx.dsa, global.payload->tdc_dp))
			: nullptr;
		if (global.global_tdc == nullptr)
			elog(ERROR, "pg_yaap: top-N finish missing global TDC");
		for (uint32_t i = 0; i < local_count; ++i)
		{
			const uint8_t *src_row = TupleDataCollectionGetRowConst(local.local_tdc, i);
			const uint32_t row_count = pg_atomic_read_u32(&global.global_tdc->row_count);
			if (row_count >= global.max_rows)
			{
				if (gheap.size() != row_count)
					BuildMaxHeap(gheap, row_count, global.layout,
						global.sort_keys, global.n_sort_keys, global.global_tdc);
				const uint32_t worst_idx = gheap[0];
				const uint8_t *worst_row = TupleDataCollectionGetRowConst(global.global_tdc, worst_idx);
				if (CompareStoredRows(global.layout,
					global.sort_keys,
					global.n_sort_keys,
					local.local_tdc,
					src_row,
					global.global_tdc,
					worst_row) < 0)
				{
					const uint32_t req_heap = TupleDataCollectionRequiredHeapBytesForRow(
						global.layout, local.local_tdc, src_row);
					if (TdcHasHeapSpace(global.global_tdc, req_heap))
					{
						uint8_t *dst = TupleDataCollectionGetRow(global.global_tdc, worst_idx);
						std::memset(dst, 0, global.layout->row_width);
						CopyStoredRow(global.layout, local.local_tdc, src_row, global.global_tdc, dst);
						HeapSiftDown(gheap, 0, global.layout,
							global.sort_keys, global.n_sort_keys, global.global_tdc);
					}
					else
					{
						dsa_pointer old_tdc_dp = global.payload->tdc_dp;
						dsa_pointer new_tdc_dp = RebuildGlobalTdc(ctx,
							global,
							nullptr,
							0,
							worst_idx,
							local.local_tdc,
							src_row);
						global.payload->tdc_dp = new_tdc_dp;
						global.global_tdc = static_cast<TupleDataCollection *>(dsa_get_address(ctx.dsa, new_tdc_dp));
						if (DsaPointerIsValid(old_tdc_dp))
							dsa_free(ctx.dsa, old_tdc_dp);
						const uint32_t new_count = pg_atomic_read_u32(&global.global_tdc->row_count);
						BuildMaxHeap(gheap, new_count, global.layout,
							global.sort_keys, global.n_sort_keys, global.global_tdc);
					}
				}
			}
			else if (!TupleDataCollectionHasSpaceForAppend(global.global_tdc,
				TupleDataCollectionRequiredHeapBytesForRow(global.layout, local.local_tdc, src_row)))
			{
				dsa_pointer old_tdc_dp = global.payload->tdc_dp;
				dsa_pointer new_tdc_dp = RebuildGlobalTdc(ctx,
					global,
					nullptr,
					0,
					UINT32_MAX,
					local.local_tdc,
					src_row);
				global.payload->tdc_dp = new_tdc_dp;
				global.global_tdc = static_cast<TupleDataCollection *>(dsa_get_address(ctx.dsa, new_tdc_dp));
				if (DsaPointerIsValid(old_tdc_dp))
					dsa_free(ctx.dsa, old_tdc_dp);
				gheap.clear();
			}
			else
			{
				uint8_t *dst = nullptr;
				if (TupleDataCollectionAppendRow(global.global_tdc, &dst) == TDC_INVALID_ROW_INDEX)
					elog(ERROR, "pg_yaap: global top-N row capacity exceeded");
				CopyStoredRow(global.layout, local.local_tdc, src_row, global.global_tdc, dst);
			}
		}
		});
	}
	PG_CATCH();
	{
		LWLockRelease(&global.payload->mutex);
		PG_RE_THROW();
	}
	PG_END_TRY();
	LWLockRelease(&global.payload->mutex);

	local.heap.clear();
	pfree(local.local_tdc);
	local.local_tdc = nullptr;
	return SinkCombineResultType::FINISHED;
}

SinkCombineResultType
ExecTopN::Combine(ExecCtx &ctx, OperatorSinkCombineInput &input)
{
	(void) ctx;
	(void) input;
	return SinkCombineResultType::FINISHED;
}

SinkFinalizeType
ExecTopN::Finalize(ExecCtx &ctx, GlobalSinkState &gstate)
{
	auto &global = static_cast<TopNGlobalState &>(gstate);
	global.global_tdc = DsaPointerIsValid(global.payload->tdc_dp)
		? static_cast<TupleDataCollection *>(dsa_get_address(ctx.dsa, global.payload->tdc_dp))
		: nullptr;
	if (global.global_tdc == nullptr)
		elog(ERROR, "pg_yaap: top-N finalize missing global TDC");
	const uint32_t row_count = pg_atomic_read_u32(&global.global_tdc->row_count);
	const Size indices_bytes = sizeof(OrderSortIndices) + static_cast<Size>(row_count) * sizeof(uint32_t);
	global.sort_indices_dp = YaapDsaAllocateZero(ctx.dsa, indices_bytes);
	auto *indices_obj = static_cast<OrderSortIndices *>(dsa_get_address(ctx.dsa, global.sort_indices_dp));
	indices_obj->count = row_count;
	for (uint32_t i = 0; i < row_count; ++i)
		indices_obj->indices[i] = i;
	std::sort(indices_obj->indices,
		indices_obj->indices + row_count,
		[&global](uint32_t lhs, uint32_t rhs)
		{
			return CompareStoredRows(global.layout,
				global.sort_keys,
				global.n_sort_keys,
				global.global_tdc,
				TupleDataCollectionGetRowConst(global.global_tdc, lhs),
				global.global_tdc,
				TupleDataCollectionGetRowConst(global.global_tdc, rhs)) < 0;
		});
	global.payload->sort_indices_dp = global.sort_indices_dp;
	global.payload->finalized = true;
	global.global_tdc->finalized = true;
	return SinkFinalizeType::READY;
}

std::unique_ptr<GlobalSourceState>
ExecTopN::GetGlobalSourceState(ExecCtx &ctx)
{
	auto sink_state = GetGlobalSinkState(ctx);
	return std::unique_ptr<GlobalSourceState>(
		static_cast<TopNGlobalState *>(sink_state.release()));
}

std::unique_ptr<LocalSourceState>
ExecTopN::GetLocalSourceState(ExecCtx &ctx, GlobalSourceState &gstate)
{
	(void) ctx;
	(void) gstate;
	return std::make_unique<TopNLocalSourceState>();
}

SourceResultType
ExecTopN::GetData(ExecCtx &ctx, PipelineChunk &out, OperatorSourceInput &input)
{
	(void) ctx;
	auto &global = static_cast<TopNGlobalState &>(input.global_state);
	auto &local = static_cast<TopNLocalSourceState &>(input.local_state);
	out.reset();
	global.global_tdc = DsaPointerIsValid(global.payload->tdc_dp)
		? static_cast<TupleDataCollection *>(dsa_get_address(ctx.dsa, global.payload->tdc_dp))
		: nullptr;
	if (global.global_tdc == nullptr || !global.payload->finalized || !DsaPointerIsValid(global.payload->sort_indices_dp))
		return SourceResultType::FINISHED;
	auto *indices_obj = static_cast<const OrderSortIndices *>(dsa_get_address(ctx.dsa, global.payload->sort_indices_dp));
	if (!local.initialized)
	{
		local.source_cursor = std::min(indices_obj->count, global.payload->offset_rows);
		local.initialized = true;
	}
	while (local.source_cursor < indices_obj->count && out.count < PIPELINE_DEFAULT_CHUNK_SIZE)
	{
		const uint32_t row_idx = indices_obj->indices[local.source_cursor++];
		const uint8_t *row_ptr = TupleDataCollectionGetRowConst(global.global_tdc, row_idx);
		Gather(global.layout, global.global_tdc, row_ptr, out, out.count);
		++out.count;
	}
	return out.count > 0 ? SourceResultType::HAVE_MORE_OUTPUT : SourceResultType::FINISHED;
}

void
ExecTopN::ReleaseAtQueryEnd(ExecCtx &ctx)
{
	if (ctx.dsa == nullptr)
		return;
	const dsa_pointer payload_dp = DsaPointerIsValid(shared_payload_dp_)
		? shared_payload_dp_
		: LoadSharedPayloadFromDescriptor(this);
	if (!DsaPointerIsValid(payload_dp))
		return;
	auto *sp = static_cast<TopNSharedPayload *>(dsa_get_address(ctx.dsa, payload_dp));
	if (sp == nullptr)
		return;
	if (DsaPointerIsValid(sp->tdc_dp))
	{
		dsa_free(ctx.dsa, sp->tdc_dp);
		sp->tdc_dp = InvalidDsaPointer;
	}
	if (DsaPointerIsValid(sp->sort_indices_dp))
	{
		dsa_free(ctx.dsa, sp->sort_indices_dp);
		sp->sort_indices_dp = InvalidDsaPointer;
	}
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
