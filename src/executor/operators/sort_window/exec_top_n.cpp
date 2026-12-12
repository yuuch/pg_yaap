#include "runtime/execution_slots.hpp"
#include "operators/sort_window/exec_top_n.hpp"
#include "common/trace_probe.hpp"

extern "C" {
#include "postgres.h"
#include "storage/lwlock.h"
#include "utils/dsa.h"
#include "utils/elog.h"
#include "utils/palloc.h"
}

#include <algorithm>
#include <cstring>

#include "common/dsa_allocation.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"
#include "row_store/prefix_sort.hpp"
#include "row_store/tuple_data_ops.hpp"
#include "runtime/cancel.hpp"
#include "runtime/pipeline_descriptor.hpp"

namespace pg_yaap {
namespace pipeline {

namespace {

static constexpr uint32_t kTopNInitialRowCapacity = 1024u;

class ScopedLWLockGuard {
public:
	ScopedLWLockGuard(LWLock *lock, LWLockMode mode) : lock_(lock)
	{
		yaap::postgres::InvokePgKernelCall([&]() {
			::pg_yaap::pipeline::YaapLWLockAcquireTraced(
				lock_, mode, ::pg_yaap::pipeline::YaapTraceLockSite::TOP_N);
		});
		held_ = true;
	}

	~ScopedLWLockGuard() noexcept
	{
		if (held_ && lock_ != nullptr)
			LWLockRelease(lock_);
	}

	ScopedLWLockGuard(const ScopedLWLockGuard &) = delete;
	ScopedLWLockGuard &operator=(const ScopedLWLockGuard &) = delete;

private:
	LWLock *lock_ = nullptr;
	bool    held_ = false;
};

static inline uint32_t
ComputeInitialTopNCapacity(uint32_t max_rows) noexcept
{
	return std::max<uint32_t>(1u, std::min<uint32_t>(max_rows, kTopNInitialRowCapacity));
}

static inline uint32_t
ComputeGrownTopNCapacity(uint32_t max_rows, uint32_t cur_cap, uint32_t needed_rows) noexcept
{
	const uint32_t base_cap = std::max<uint32_t>(1u, cur_cap);
	if (needed_rows <= base_cap)
		return std::min<uint32_t>(max_rows, std::max<uint32_t>(1u, base_cap));
	const uint32_t doubled = (base_cap >= max_rows / 2u) ? max_rows : (base_cap * 2u);
	return std::min<uint32_t>(max_rows, std::max<uint32_t>(needed_rows, doubled));
}

static TopNSharedPayload *
ResolvePayload(dsa_area *dsa, dsa_pointer payload_dp)
{
	return DsaPointerIsValid(payload_dp)
		? static_cast<TopNSharedPayload *>(dsa_get_address(dsa, payload_dp))
		: nullptr;
}

static inline void
TightenGlobalWorstW0(pg_atomic_uint64 *global_bound, uint64_t new_w0, uint64_t &cached) noexcept
{
	if (new_w0 >= cached)
		return;
	uint64_t cur = pg_atomic_read_u64(global_bound);
	while (new_w0 < cur)
	{
		if (pg_atomic_compare_exchange_u64(global_bound, &cur, new_w0))
		{
			cached = new_w0;
			return;
		}
	}
	cached = cur;
}

static inline int
CompareHeapEntries(const TopNHeapEntry &a,
                   const TopNHeapEntry &b,
                   const PrefixSortPlan &plan,
                   const TupleDataLayout *layout,
                   const SortKeyDesc *sort_keys,
                   uint16_t n_sort_keys,
                   const TupleDataCollection *tdc)
{
	if (a.prefix_w0 != b.prefix_w0)
		return a.prefix_w0 < b.prefix_w0 ? -1 : 1;
	if (plan.is_fully_normalized)
		return 0;
	return CompareTdcRowsExact(
		layout, sort_keys, n_sort_keys, plan.tiebreak_start_key,
		tdc, TupleDataCollectionGetRowConst(tdc, a.slot_id),
		tdc, TupleDataCollectionGetRowConst(tdc, b.slot_id));
}

static inline int
CompareChunkRowToHeapEntry(uint64_t row_w0,
                           const TopNHeapEntry &entry,
                           const PrefixSortPlan &plan,
                           const TupleDataLayout *layout,
                           const SortKeyDesc *sort_keys,
                           uint16_t n_sort_keys,
                           const PipelineChunk &chunk,
                           uint16_t row_idx,
                           const TupleDataCollection *tdc,
                           const uint16_t *chunk_slots)
{
	if (row_w0 != entry.prefix_w0)
		return row_w0 < entry.prefix_w0 ? -1 : 1;
	if (plan.is_fully_normalized)
		return 0;
	return CompareChunkRowToTdcRowExact(
		layout, sort_keys, n_sort_keys, plan.tiebreak_start_key,
		chunk, row_idx,
		tdc, TupleDataCollectionGetRowConst(tdc, entry.slot_id),
		chunk_slots);
}

static inline int
CompareStoredRowToHeapEntry(uint64_t row_w0,
                            const TopNHeapEntry &entry,
                            const PrefixSortPlan &plan,
                            const TupleDataLayout *layout,
                            const SortKeyDesc *sort_keys,
                            uint16_t n_sort_keys,
                            const TupleDataCollection *src_tdc,
                            const uint8_t *src_row,
                            const TupleDataCollection *dst_tdc)
{
	if (row_w0 != entry.prefix_w0)
		return row_w0 < entry.prefix_w0 ? -1 : 1;
	if (plan.is_fully_normalized)
		return 0;
	return CompareTdcRowsExact(
		layout, sort_keys, n_sort_keys, plan.tiebreak_start_key,
		src_tdc, src_row,
		dst_tdc, TupleDataCollectionGetRowConst(dst_tdc, entry.slot_id));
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
			YAAP_ERROR("pg_yaap: top-N TDC ran out of heap");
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
AmortizedTopNHeapCapacity(const TupleDataLayout *layout, uint32_t target_rows, uint64_t heap_needed)
{
	const uint64_t default_cap = TupleDataCollectionDefaultHeapCapacity(layout, target_rows);
	const uint64_t amortized_cap = std::min<uint64_t>(
		UINT32_MAX,
		std::max<uint64_t>(default_cap, std::max<uint64_t>(heap_needed * 2ULL, heap_needed + 4096ULL)));
	return static_cast<uint32_t>(amortized_cap);
}

static TupleDataCollection *
AllocateLocalTdc(const TupleDataLayout *layout,
                 dsa_pointer layout_dp,
                 uint32_t capacity)
{
	const uint32_t heap_capacity = TupleDataCollectionDefaultHeapCapacity(layout, capacity);
	const size_t alloc_bytes = yaap::postgres::InvokePgKernelCall([&]() {
		return TupleDataCollectionCheckedAllocSize(capacity, layout->row_width, heap_capacity);
	});
	auto *tdc = static_cast<TupleDataCollection *>(
		yaap::postgres::InvokePgKernelCall([&]() { return palloc0(alloc_bytes); }));
	TupleDataCollectionInit(tdc, capacity, layout->row_width, layout_dp, heap_capacity);
	return tdc;
}

static inline uint64_t
EncodeStoredRowW0(const PrefixSortPlan &plan,
                  const TupleDataLayout *layout,
                  const TupleDataCollection *tdc,
                  const uint8_t *row) noexcept
{
	uint64_t w[1] = {0};
	const char *heap = reinterpret_cast<const char *>(TupleDataCollectionHeapConst(tdc));
	plan.EncodeTdcRow<1>(layout, heap, row, w);
	return w[0];
}

static void
HeapSiftDown(PgVector<TopNHeapEntry> &heap,
             size_t start_pos,
             const PrefixSortPlan &plan,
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
			CompareHeapEntries(heap[right], heap[left], plan, layout, sort_keys, n_sort_keys, tdc) > 0)
		{
			worst = right;
		}
		if (CompareHeapEntries(heap[worst], heap[pos], plan, layout, sort_keys, n_sort_keys, tdc) <= 0)
			break;
		std::swap(heap[pos], heap[worst]);
		pos = worst;
	}
}

static void
BuildMaxHeapFromTdc(PgVector<TopNHeapEntry> &heap,
                    uint32_t row_count,
                    const PrefixSortPlan &plan,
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
	{
		const uint8_t *row = TupleDataCollectionGetRowConst(tdc, i);
		heap.push_back(TopNHeapEntry{EncodeStoredRowW0(plan, layout, tdc, row), i, 0u});
	}
	for (size_t pos = row_count / 2; pos > 0; --pos)
		HeapSiftDown(heap, pos - 1, plan, layout, sort_keys, n_sort_keys, tdc);
}

static void
BuildMaxHeapInPlace(PgVector<TopNHeapEntry> &heap,
                    const PrefixSortPlan &plan,
                    const TupleDataLayout *layout,
                    const SortKeyDesc *sort_keys,
                    uint16_t n_sort_keys,
                    const TupleDataCollection *tdc)
{
	const size_t n = heap.size();
	for (size_t pos = n / 2; pos > 0; --pos)
		HeapSiftDown(heap, pos - 1, plan, layout, sort_keys, n_sort_keys, tdc);
}

/* Compact/grow local TDC (preserving exact slot_ids when replace_slot == UINT32_MAX,
 * or replacing replace_slot with append_chunk[append_row_idx]). */
static TupleDataCollection *
CompactLocalTdc(const TupleDataLayout *layout,
                dsa_pointer layout_dp,
                uint32_t max_rows,
                const TupleDataCollection *old_tdc,
                const PipelineChunk *append_chunk,
                uint16_t append_row_idx,
                uint32_t replace_slot,
                uint64_t &out_live_string_bytes)
{
	const uint32_t row_count = old_tdc != nullptr
		? pg_atomic_read_u32(const_cast<pg_atomic_uint32 *>(&old_tdc->row_count))
		: 0;
	const uint32_t needed_rows = row_count +
		((replace_slot == UINT32_MAX && append_chunk != nullptr) ? 1u : 0u);
	const uint32_t cur_cap = old_tdc != nullptr ? old_tdc->row_capacity : ComputeInitialTopNCapacity(max_rows);
	const uint32_t target_cap = ComputeGrownTopNCapacity(max_rows, cur_cap, needed_rows);

	uint64_t heap_needed = 0;
	for (uint32_t i = 0; i < row_count; ++i)
	{
		if (i == replace_slot)
			continue;
		heap_needed += TupleDataCollectionRequiredHeapBytesForRow(
			layout, old_tdc, TupleDataCollectionGetRowConst(old_tdc, i));
	}
	if (append_chunk != nullptr)
		heap_needed += TupleDataCollectionRequiredHeapBytesForChunkRow(layout, *append_chunk, append_row_idx);

	const uint32_t heap_capacity = AmortizedTopNHeapCapacity(layout, target_cap, heap_needed);
	const size_t alloc_bytes = yaap::postgres::InvokePgKernelCall([&]() {
		return TupleDataCollectionCheckedAllocSize(target_cap, layout->row_width, heap_capacity);
	});
	auto *new_tdc = static_cast<TupleDataCollection *>(
		yaap::postgres::InvokePgKernelCall([&]() { return palloc0(alloc_bytes); }));
	TupleDataCollectionInit(new_tdc, target_cap, layout->row_width, layout_dp, heap_capacity);

	for (uint32_t i = 0; i < row_count; ++i)
	{
		uint8_t *dst = nullptr;
		if (TupleDataCollectionAppendRow(new_tdc, &dst) == TDC_INVALID_ROW_INDEX)
			YAAP_ERROR("pg_yaap: local top-N compact overflow");
		if (i == replace_slot && append_chunk != nullptr)
			Scatter(layout, new_tdc, dst, *append_chunk, append_row_idx);
		else
			CopyStoredRow(layout, old_tdc, TupleDataCollectionGetRowConst(old_tdc, i), new_tdc, dst);
	}
	if (replace_slot == UINT32_MAX && append_chunk != nullptr)
	{
		uint8_t *dst = nullptr;
		if (TupleDataCollectionAppendRow(new_tdc, &dst) == TDC_INVALID_ROW_INDEX)
			YAAP_ERROR("pg_yaap: local top-N append overflow");
		Scatter(layout, new_tdc, dst, *append_chunk, append_row_idx);
	}
	out_live_string_bytes = heap_needed;
	return new_tdc;
}

/* Append a chunk row or stored row into a growable local tie TDC. */
static void
AppendLocalTieRow(TupleDataCollection *&tie_tdc,
                  const TupleDataLayout *layout,
                  dsa_pointer layout_dp,
                  const PipelineChunk *chunk,
                  uint16_t chunk_row_idx,
                  const TupleDataCollection *src_tdc,
                  const uint8_t *src_row)
{
	const uint32_t req_heap = (chunk != nullptr)
		? TupleDataCollectionRequiredHeapBytesForChunkRow(layout, *chunk, chunk_row_idx)
		: TupleDataCollectionRequiredHeapBytesForRow(layout, src_tdc, src_row);

	if (tie_tdc == nullptr)
	{
		const uint32_t init_cap = 64u;
		const uint32_t heap_cap = AmortizedTopNHeapCapacity(layout, init_cap, req_heap);
		const size_t alloc_bytes = yaap::postgres::InvokePgKernelCall([&]() {
			return TupleDataCollectionCheckedAllocSize(init_cap, layout->row_width, heap_cap);
		});
		tie_tdc = static_cast<TupleDataCollection *>(
			yaap::postgres::InvokePgKernelCall([&]() { return palloc0(alloc_bytes); }));
		TupleDataCollectionInit(tie_tdc, init_cap, layout->row_width, layout_dp, heap_cap);
	}
	else if (!TupleDataCollectionHasSpaceForAppend(tie_tdc, req_heap))
	{
		const uint32_t old_count = pg_atomic_read_u32(&tie_tdc->row_count);
		const uint32_t new_cap = (old_count >= tie_tdc->row_capacity)
			? std::max<uint32_t>(64u, tie_tdc->row_capacity * 2u)
			: tie_tdc->row_capacity;
		uint64_t heap_needed = req_heap;
		for (uint32_t i = 0; i < old_count; ++i)
			heap_needed += TupleDataCollectionRequiredHeapBytesForRow(
				layout, tie_tdc, TupleDataCollectionGetRowConst(tie_tdc, i));
		const uint32_t new_heap = AmortizedTopNHeapCapacity(layout, new_cap, heap_needed);
		const size_t alloc_bytes = yaap::postgres::InvokePgKernelCall([&]() {
			return TupleDataCollectionCheckedAllocSize(new_cap, layout->row_width, new_heap);
		});
		auto *grown = static_cast<TupleDataCollection *>(
			yaap::postgres::InvokePgKernelCall([&]() { return palloc0(alloc_bytes); }));
		TupleDataCollectionInit(grown, new_cap, layout->row_width, layout_dp, new_heap);
		for (uint32_t i = 0; i < old_count; ++i)
		{
			uint8_t *dst = nullptr;
			if (TupleDataCollectionAppendRow(grown, &dst) == TDC_INVALID_ROW_INDEX)
				YAAP_ERROR("pg_yaap: local top-N tie grow overflow");
			CopyStoredRow(layout, tie_tdc, TupleDataCollectionGetRowConst(tie_tdc, i), grown, dst);
		}
		pfree(tie_tdc);
		tie_tdc = grown;
	}

	uint8_t *dst = nullptr;
	if (TupleDataCollectionAppendRow(tie_tdc, &dst) == TDC_INVALID_ROW_INDEX)
		YAAP_ERROR("pg_yaap: local top-N tie append overflow");
	if (chunk != nullptr)
		Scatter(layout, tie_tdc, dst, *chunk, chunk_row_idx);
	else
		CopyStoredRow(layout, src_tdc, src_row, tie_tdc, dst);
}

static inline void
ResetTdcInPlace(TupleDataCollection *tdc) noexcept
{
	if (tdc == nullptr)
		return;
	pg_atomic_write_u32(&tdc->row_count, 0);
	pg_atomic_write_u32(&tdc->heap_used, 0);
}

static dsa_pointer
RebuildGlobalTdc(ExecCtx &ctx,
                 TopNGlobalState &global,
                 uint32_t replace_slot,
                 const TupleDataCollection *append_tdc,
                 const uint8_t *append_row_ptr)
{
	TupleDataCollection *old_tdc = global.global_tdc;
	const uint32_t row_count = old_tdc != nullptr ? pg_atomic_read_u32(&old_tdc->row_count) : 0;
	const uint32_t needed_rows = row_count +
		((replace_slot == UINT32_MAX && append_tdc != nullptr && append_row_ptr != nullptr) ? 1u : 0u);
	const uint32_t cur_cap = old_tdc != nullptr
		? old_tdc->row_capacity
		: ComputeInitialTopNCapacity(global.max_rows);
	const uint32_t target_cap = ComputeGrownTopNCapacity(global.max_rows, cur_cap, needed_rows);

	uint64_t heap_needed = 0;
	for (uint32_t row_idx = 0; row_idx < row_count; ++row_idx)
	{
		if (row_idx == replace_slot)
			continue;
		heap_needed += TupleDataCollectionRequiredHeapBytesForRow(
			global.layout, old_tdc, TupleDataCollectionGetRowConst(old_tdc, row_idx));
	}
	if (append_tdc != nullptr && append_row_ptr != nullptr)
		heap_needed += TupleDataCollectionRequiredHeapBytesForRow(global.layout, append_tdc, append_row_ptr);

	const uint32_t heap_capacity = AmortizedTopNHeapCapacity(global.layout, target_cap, heap_needed);
	dsa_pointer new_tdc_dp = yaap::postgres::InvokePgKernelCall([&]() {
		return TupleDataCollectionAllocate(ctx.dsa, target_cap, global.layout->row_width, heap_capacity);
	});
	auto *new_tdc = static_cast<TupleDataCollection *>(dsa_get_address(ctx.dsa, new_tdc_dp));
	TupleDataCollectionInit(new_tdc, target_cap, global.layout->row_width, global.layout_dp, heap_capacity);

	for (uint32_t row_idx = 0; row_idx < row_count; ++row_idx)
	{
		uint8_t *dst = nullptr;
		if (TupleDataCollectionAppendRow(new_tdc, &dst) == TDC_INVALID_ROW_INDEX)
			YAAP_ERROR("pg_yaap: global top-N rebuild overflow");
		if (row_idx == replace_slot && append_tdc != nullptr && append_row_ptr != nullptr)
			CopyStoredRow(global.layout, append_tdc, append_row_ptr, new_tdc, dst);
		else
			CopyStoredRow(global.layout, old_tdc, TupleDataCollectionGetRowConst(old_tdc, row_idx), new_tdc, dst);
	}
	if (replace_slot == UINT32_MAX && append_tdc != nullptr && append_row_ptr != nullptr)
	{
		uint8_t *dst = nullptr;
		if (TupleDataCollectionAppendRow(new_tdc, &dst) == TDC_INVALID_ROW_INDEX)
			YAAP_ERROR("pg_yaap: global top-N append overflow");
		CopyStoredRow(global.layout, append_tdc, append_row_ptr, new_tdc, dst);
	}

	global.payload->tdc_dp = new_tdc_dp;
	global.global_tdc = new_tdc;
	return new_tdc_dp;
}

static void
AppendGlobalTieRow(ExecCtx &ctx,
                   TopNGlobalState &global,
                   const TupleDataCollection *src_tdc,
                   const uint8_t *src_row)
{
	const uint32_t req_heap = TupleDataCollectionRequiredHeapBytesForRow(global.layout, src_tdc, src_row);
	TupleDataCollection *tie_tdc = DsaPointerIsValid(global.payload->tie_tdc_dp)
		? static_cast<TupleDataCollection *>(dsa_get_address(ctx.dsa, global.payload->tie_tdc_dp))
		: nullptr;

	if (tie_tdc == nullptr)
	{
		const uint32_t init_cap = 64u;
		const uint32_t heap_cap = AmortizedTopNHeapCapacity(global.layout, init_cap, req_heap);
		dsa_pointer dp = yaap::postgres::InvokePgKernelCall([&]() {
			return TupleDataCollectionAllocate(ctx.dsa, init_cap, global.layout->row_width, heap_cap);
		});
		tie_tdc = static_cast<TupleDataCollection *>(dsa_get_address(ctx.dsa, dp));
		TupleDataCollectionInit(tie_tdc, init_cap, global.layout->row_width, global.layout_dp, heap_cap);
		global.payload->tie_tdc_dp = dp;
	}
	else if (!TupleDataCollectionHasSpaceForAppend(tie_tdc, req_heap))
	{
		const uint32_t old_count = pg_atomic_read_u32(&tie_tdc->row_count);
		const uint32_t new_cap = (old_count >= tie_tdc->row_capacity)
			? std::max<uint32_t>(64u, tie_tdc->row_capacity * 2u)
			: tie_tdc->row_capacity;
		uint64_t heap_needed = req_heap;
		for (uint32_t i = 0; i < old_count; ++i)
			heap_needed += TupleDataCollectionRequiredHeapBytesForRow(
				global.layout, tie_tdc, TupleDataCollectionGetRowConst(tie_tdc, i));
		const uint32_t new_heap = AmortizedTopNHeapCapacity(global.layout, new_cap, heap_needed);
		dsa_pointer old_dp = global.payload->tie_tdc_dp;
		dsa_pointer new_dp = yaap::postgres::InvokePgKernelCall([&]() {
			return TupleDataCollectionAllocate(ctx.dsa, new_cap, global.layout->row_width, new_heap);
		});
		auto *grown = static_cast<TupleDataCollection *>(dsa_get_address(ctx.dsa, new_dp));
		TupleDataCollectionInit(grown, new_cap, global.layout->row_width, global.layout_dp, new_heap);
		for (uint32_t i = 0; i < old_count; ++i)
		{
			uint8_t *dst = nullptr;
			if (TupleDataCollectionAppendRow(grown, &dst) == TDC_INVALID_ROW_INDEX)
				YAAP_ERROR("pg_yaap: global top-N tie grow overflow");
			CopyStoredRow(global.layout, tie_tdc, TupleDataCollectionGetRowConst(tie_tdc, i), grown, dst);
		}
		global.payload->tie_tdc_dp = new_dp;
		tie_tdc = grown;
		if (DsaPointerIsValid(old_dp))
			dsa_free(ctx.dsa, old_dp);
	}

	uint8_t *dst = nullptr;
	if (TupleDataCollectionAppendRow(tie_tdc, &dst) == TDC_INVALID_ROW_INDEX)
		YAAP_ERROR("pg_yaap: global top-N tie append overflow");
	CopyStoredRow(global.layout, src_tdc, src_row, tie_tdc, dst);
}

static void
MergeStoredRowsIntoGlobal(ExecCtx &ctx,
                          TopNGlobalState &global,
                          PgVector<TopNHeapEntry> &gheap,
                          const TupleDataCollection *src_tdc)
{
	if (src_tdc == nullptr)
		return;
	const uint32_t src_count = pg_atomic_read_u32(const_cast<pg_atomic_uint32 *>(&src_tdc->row_count));
	for (uint32_t i = 0; i < src_count; ++i)
	{
		const uint8_t *src_row = TupleDataCollectionGetRowConst(src_tdc, i);
		const uint64_t w0 = EncodeStoredRowW0(global.prefix_plan, global.layout, src_tdc, src_row);
		const uint32_t row_count = pg_atomic_read_u32(&global.global_tdc->row_count);

		if (row_count >= global.max_rows)
		{
			if (gheap.size() != row_count)
			{
				BuildMaxHeapFromTdc(gheap, row_count, global.prefix_plan,
					global.layout, global.sort_keys, global.n_sort_keys, global.global_tdc);
			}
			const TopNHeapEntry &worst = gheap[0];
			const int cmp = CompareStoredRowToHeapEntry(
				w0, worst, global.prefix_plan,
				global.layout, global.sort_keys, global.n_sort_keys,
				src_tdc, src_row, global.global_tdc);
			if (cmp > 0)
				continue;
			if (cmp == 0)
			{
				if (global.with_ties)
					AppendGlobalTieRow(ctx, global, src_tdc, src_row);
				continue;
			}

			/* Strictly better than global worst: preserve evicted worst if with_ties. */
			const uint32_t worst_slot = worst.slot_id;
			const uint64_t old_worst_w0 = worst.prefix_w0;
			if (global.with_ties)
			{
				AppendGlobalTieRow(ctx, global, global.global_tdc,
					TupleDataCollectionGetRowConst(global.global_tdc, worst_slot));
			}

			const uint32_t req_heap = TupleDataCollectionRequiredHeapBytesForRow(
				global.layout, src_tdc, src_row);
			if (TdcHasHeapSpace(global.global_tdc, req_heap))
			{
				uint8_t *dst = TupleDataCollectionGetRow(global.global_tdc, worst_slot);
				std::memset(dst, 0, global.layout->row_width);
				CopyStoredRow(global.layout, src_tdc, src_row, global.global_tdc, dst);
			}
			else
			{
				dsa_pointer old_dp = global.payload->tdc_dp;
				dsa_pointer new_dp = RebuildGlobalTdc(ctx, global, worst_slot, src_tdc, src_row);
				global.payload->tdc_dp = new_dp;
				global.global_tdc = static_cast<TupleDataCollection *>(dsa_get_address(ctx.dsa, new_dp));
				if (DsaPointerIsValid(old_dp))
					dsa_free(ctx.dsa, old_dp);
			}

			gheap[0].prefix_w0 = w0;
			HeapSiftDown(gheap, 0, global.prefix_plan,
				global.layout, global.sort_keys, global.n_sort_keys, global.global_tdc);

			if (global.with_ties && DsaPointerIsValid(global.payload->tie_tdc_dp))
			{
				auto *tie_tdc = static_cast<TupleDataCollection *>(
					dsa_get_address(ctx.dsa, global.payload->tie_tdc_dp));
				const uint32_t tie_cnt = pg_atomic_read_u32(&tie_tdc->row_count);
				if (tie_cnt > 0)
				{
					const uint8_t *evicted_row = TupleDataCollectionGetRowConst(tie_tdc, tie_cnt - 1);
					const int bound_cmp = CompareStoredRowToHeapEntry(
						old_worst_w0, gheap[0], global.prefix_plan,
						global.layout, global.sort_keys, global.n_sort_keys,
						tie_tdc, evicted_row, global.global_tdc);
					/* If old_worst > new_worst, all saved ties are now strictly worse than new_worst. */
					if (bound_cmp > 0)
						ResetTdcInPlace(tie_tdc);
				}
			}
		}
		else
		{
			const uint32_t req_heap = TupleDataCollectionRequiredHeapBytesForRow(
				global.layout, src_tdc, src_row);
			if (!TupleDataCollectionHasSpaceForAppend(global.global_tdc, req_heap))
			{
				dsa_pointer old_dp = global.payload->tdc_dp;
				dsa_pointer new_dp = RebuildGlobalTdc(ctx, global, UINT32_MAX, src_tdc, src_row);
				global.payload->tdc_dp = new_dp;
				global.global_tdc = static_cast<TupleDataCollection *>(dsa_get_address(ctx.dsa, new_dp));
				if (DsaPointerIsValid(old_dp))
					dsa_free(ctx.dsa, old_dp);
				gheap.clear();
			}
			else
			{
				uint8_t *dst = nullptr;
				if (TupleDataCollectionAppendRow(global.global_tdc, &dst) == TDC_INVALID_ROW_INDEX)
					YAAP_ERROR("pg_yaap: global top-N row capacity exceeded");
				CopyStoredRow(global.layout, src_tdc, src_row, global.global_tdc, dst);
				gheap.clear();
			}
		}
	}
}

}  // namespace

TopNLocalSinkState::~TopNLocalSinkState()
{
	if (local_tdc != nullptr)
	{
		pfree(local_tdc);
		local_tdc = nullptr;
	}
	if (tie_tdc != nullptr)
	{
		pfree(tie_tdc);
		tie_tdc = nullptr;
	}
}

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
		YAAP_ERROR("pg_yaap: top-N initialize missing layout");

	payload_dp = yaap::postgres::InvokePgKernelCall([&]() {
		return dsa_allocate0(ctx.dsa, sizeof(TopNSharedPayload));
	});
	auto *sp = static_cast<TopNSharedPayload *>(dsa_get_address(ctx.dsa, payload_dp));
	LWLockInitialize(&sp->mutex, LWTRANCHE_PARALLEL_QUERY_DSA);
	pg_atomic_init_u64(&sp->global_worst_w0, UINT64_MAX);
	sp->tie_tdc_dp = InvalidDsaPointer;
	sp->sort_indices_dp = InvalidDsaPointer;
	sp->finalized = false;
	sp->with_ties = with_ties_;
	sp->offset_rows = offset_rows_;

	const uint32_t init_cap = ComputeInitialTopNCapacity(max_rows_);
	const uint32_t heap_cap = TupleDataCollectionDefaultHeapCapacity(layout_, init_cap);
	sp->tdc_dp = yaap::postgres::InvokePgKernelCall([&]() {
		return TupleDataCollectionAllocate(ctx.dsa, init_cap, layout_->row_width, heap_cap);
	});
	auto *tdc = static_cast<TupleDataCollection *>(dsa_get_address(ctx.dsa, sp->tdc_dp));
	TupleDataCollectionInit(tdc, init_cap, layout_->row_width, layout_dp_, heap_cap);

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
	state->shared_payload_dp = DsaPointerIsValid(shared_payload_dp_)
		? shared_payload_dp_
		: LoadSharedPayloadFromDescriptor(this);
	state->input_schema = input_schema_;
	state->layout = layout_;
	state->sort_keys = sort_keys_;
	state->payload = ResolvePayload(ctx.dsa, state->shared_payload_dp);
	state->global_tdc = state->payload != nullptr && DsaPointerIsValid(state->payload->tdc_dp)
		? static_cast<TupleDataCollection *>(dsa_get_address(ctx.dsa, state->payload->tdc_dp))
		: nullptr;
	state->sort_indices_dp = state->payload != nullptr ? state->payload->sort_indices_dp : InvalidDsaPointer;
	state->max_rows = max_rows_;
	state->with_ties = with_ties_;
	if (state->input_schema == nullptr || state->layout == nullptr || state->sort_keys == nullptr ||
		state->payload == nullptr || state->global_tdc == nullptr)
		YAAP_ERROR("pg_yaap: top-N global state missing layout/sort keys/payload");

	/* Build 1-word (8-byte) prefix plan for zero-copy heap screening. */
	state->prefix_plan = PrefixSortPlan::Build(
		state->layout, state->sort_keys, state->n_sort_keys,
		nullptr, nullptr, nullptr, 1);
	state->chunk_slots.resize(state->layout->column_count);
	for (uint16_t c = 0; c < state->layout->column_count; ++c)
	{
		state->chunk_slots[c] = (c < state->input_schema->n_columns)
			? state->input_schema->columns[c].chunk_slot
			: state->layout->columns[c].src_col_idx;
	}
	return state;
}

std::unique_ptr<LocalSinkState>
ExecTopN::GetLocalSinkState(ExecCtx &ctx, GlobalSinkState &gstate)
{
	(void) ctx;
	(void) gstate;
	return std::make_unique<TopNLocalSinkState>();
}

SinkResultType
ExecTopN::SinkChunk(ExecCtx &ctx, PipelineChunk &in, OperatorSinkInput &input)
{
	auto &global = static_cast<TopNGlobalState &>(input.global_state);
	auto &local = static_cast<TopNLocalSinkState &>(input.local_state);
	if (global.max_rows == 0 || in.count == 0)
		return SinkResultType::NEED_MORE_INPUT;

	if (local.local_tdc == nullptr)
	{
		const uint32_t init_cap = ComputeInitialTopNCapacity(global.max_rows);
		local.local_tdc = AllocateLocalTdc(global.layout, global.layout_dp, init_cap);
		local.heap.reserve(init_cap);
	}

	const PrefixSortPlan &plan = global.prefix_plan;
	const uint16_t *chunk_slots = global.chunk_slots.empty() ? nullptr : global.chunk_slots.data();
	uint64_t cached_global_bound = pg_atomic_read_u64(&global.payload->global_worst_w0);

	uint16_t jit_surviving_rows[PIPELINE_DEFAULT_CHUNK_SIZE];
	uint64_t jit_surviving_w0[PIPELINE_DEFAULT_CHUNK_SIZE];
	uint32_t jit_surviving_count = 0;
	const uint64_t eff_screen_bound = (local.heap_built && !local.heap.empty())
		? std::min<uint64_t>(cached_global_bound, local.heap[0].prefix_w0)
		: cached_global_bound;
	const bool used_jit_screen = !in.has_selection && TryJitTopNFilterEncode(
		plan, global.layout, in, chunk_slots, eff_screen_bound,
		jit_surviving_rows, jit_surviving_w0, &jit_surviving_count,
		local.jit_epoch, local.jit_observed_rows, local.jit_topn_fn, local.jit_topn_ineligible);
	if (used_jit_screen && jit_surviving_count == 0)
		return SinkResultType::NEED_MORE_INPUT;

	const uint32_t iter_limit = used_jit_screen
		? jit_surviving_count
		: static_cast<uint32_t>(in.count);

	for (uint32_t iter_idx = 0; iter_idx < iter_limit; ++iter_idx)
	{
		const uint16_t row_idx = used_jit_screen
			? jit_surviving_rows[iter_idx]
			: static_cast<uint16_t>(iter_idx);
		if (PipelineCancelRequestedEvery(ctx, iter_idx))
			return SinkResultType::FINISHED;

		/* Step 1: 8-byte zero-copy prefix encode + cross-process atomic bound prune. */
		const uint64_t w0 = used_jit_screen
			? jit_surviving_w0[iter_idx]
			: plan.EncodeChunkRowPrefix8(global.layout, in, row_idx, chunk_slots);
		if (w0 > cached_global_bound)
			continue;

		const uint32_t row_count = pg_atomic_read_u32(&local.local_tdc->row_count);
		if (row_count >= global.max_rows)
		{
			if (!local.heap_built)
			{
				BuildMaxHeapInPlace(local.heap, plan,
					global.layout, global.sort_keys, global.n_sort_keys, local.local_tdc);
				local.heap_built = true;
				TightenGlobalWorstW0(&global.payload->global_worst_w0,
					local.heap[0].prefix_w0, cached_global_bound);
			}

			const TopNHeapEntry &worst = local.heap[0];
			/* Fast register reject: strictly worse than local heap root. */
			if (w0 > worst.prefix_w0)
				continue;

			const int cmp = CompareChunkRowToHeapEntry(
				w0, worst, plan,
				global.layout, global.sort_keys, global.n_sort_keys,
				in, row_idx, local.local_tdc, chunk_slots);
			if (cmp > 0)
				continue;
			if (cmp == 0)
			{
				if (global.with_ties)
				{
					AppendLocalTieRow(local.tie_tdc, global.layout, global.layout_dp,
						&in, row_idx, nullptr, nullptr);
				}
				continue;
			}

			/* Step 2: Row qualifies! Preserve evicted worst if WITH TIES, then overwrite slot in-place. */
			const uint32_t worst_slot = worst.slot_id;
			const uint64_t old_worst_w0 = worst.prefix_w0;
			const uint8_t *old_worst_row = TupleDataCollectionGetRowConst(local.local_tdc, worst_slot);
			const uint32_t old_str_bytes = TupleDataCollectionRequiredHeapBytesForRow(
				global.layout, local.local_tdc, old_worst_row);
			if (global.with_ties)
			{
				AppendLocalTieRow(local.tie_tdc, global.layout, global.layout_dp,
					nullptr, 0, local.local_tdc, old_worst_row);
			}

			const uint32_t new_str_bytes = TupleDataCollectionRequiredHeapBytesForChunkRow(
				global.layout, in, row_idx);
			local.dead_string_bytes += old_str_bytes;
			const bool need_compact = !TdcHasHeapSpace(local.local_tdc, new_str_bytes) ||
				(local.dead_string_bytes > 65536ULL &&
				 local.dead_string_bytes > local.live_string_bytes * 2ULL);

			if (!need_compact)
			{
				uint8_t *dst = TupleDataCollectionGetRow(local.local_tdc, worst_slot);
				std::memset(dst, 0, global.layout->row_width);
				Scatter(global.layout, local.local_tdc, dst, in, row_idx);
				local.live_string_bytes = (local.live_string_bytes >= old_str_bytes)
					? (local.live_string_bytes - old_str_bytes + new_str_bytes)
					: new_str_bytes;
			}
			else
			{
				TupleDataCollection *old_tdc = local.local_tdc;
				local.local_tdc = CompactLocalTdc(
					global.layout, global.layout_dp, global.max_rows,
					old_tdc, &in, row_idx, worst_slot, local.live_string_bytes);
				pfree(old_tdc);
				local.dead_string_bytes = 0;
			}

			local.heap[0].prefix_w0 = w0;
			HeapSiftDown(local.heap, 0, plan,
				global.layout, global.sort_keys, global.n_sort_keys, local.local_tdc);

			/* Tighten shared atomic bound so peer workers prune faster. */
			TightenGlobalWorstW0(&global.payload->global_worst_w0,
				local.heap[0].prefix_w0, cached_global_bound);

			if (global.with_ties && local.tie_tdc != nullptr)
			{
				const uint32_t tie_cnt = pg_atomic_read_u32(&local.tie_tdc->row_count);
				if (tie_cnt > 0)
				{
					const uint8_t *evicted_row = TupleDataCollectionGetRowConst(local.tie_tdc, tie_cnt - 1);
					const int bound_cmp = CompareStoredRowToHeapEntry(
						old_worst_w0, local.heap[0], plan,
						global.layout, global.sort_keys, global.n_sort_keys,
						local.tie_tdc, evicted_row, local.local_tdc);
					if (bound_cmp > 0)
						ResetTdcInPlace(local.tie_tdc);
				}
			}
			continue;
		}

		/* Local heap not yet full: append directly (growing capacity up to max_rows as needed). */
		const uint32_t req_heap = TupleDataCollectionRequiredHeapBytesForChunkRow(
			global.layout, in, row_idx);
		uint32_t slot_id = row_count;
		if (!TupleDataCollectionHasSpaceForAppend(local.local_tdc, req_heap))
		{
			TupleDataCollection *old_tdc = local.local_tdc;
			local.local_tdc = CompactLocalTdc(
				global.layout, global.layout_dp, global.max_rows,
				old_tdc, &in, row_idx, UINT32_MAX, local.live_string_bytes);
			pfree(old_tdc);
			local.dead_string_bytes = 0;
			slot_id = pg_atomic_read_u32(&local.local_tdc->row_count) - 1;
		}
		else
		{
			uint8_t *dst = nullptr;
			slot_id = TupleDataCollectionAppendRow(local.local_tdc, &dst);
			if (slot_id == TDC_INVALID_ROW_INDEX)
				YAAP_ERROR("pg_yaap: local top-N row capacity exceeded");
			Scatter(global.layout, local.local_tdc, dst, in, row_idx);
			local.live_string_bytes += req_heap;
		}
		local.heap.push_back(TopNHeapEntry{w0, slot_id, 0u});

		if (local.heap.size() == global.max_rows)
		{
			BuildMaxHeapInPlace(local.heap, plan,
				global.layout, global.sort_keys, global.n_sort_keys, local.local_tdc);
			local.heap_built = true;
			TightenGlobalWorstW0(&global.payload->global_worst_w0,
				local.heap[0].prefix_w0, cached_global_bound);
		}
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
	if (local.local_tdc == nullptr)
		return SinkCombineResultType::FINISHED;

	const uint32_t local_count = pg_atomic_read_u32(&local.local_tdc->row_count);
	if (local_count == 0)
	{
		pfree(local.local_tdc);
		local.local_tdc = nullptr;
		if (local.tie_tdc != nullptr)
		{
			pfree(local.tie_tdc);
			local.tie_tdc = nullptr;
		}
		return SinkCombineResultType::FINISHED;
	}

	{
		ScopedLWLockGuard lock_guard(&global.payload->mutex, LW_EXCLUSIVE);
		PgVector<TopNHeapEntry> gheap;
		global.global_tdc = DsaPointerIsValid(global.payload->tdc_dp)
			? static_cast<TupleDataCollection *>(dsa_get_address(ctx.dsa, global.payload->tdc_dp))
			: nullptr;
		if (global.global_tdc == nullptr)
			YAAP_ERROR("pg_yaap: top-N finish missing global TDC");
		MergeStoredRowsIntoGlobal(ctx, global, gheap, local.local_tdc);
		if (global.with_ties && local.tie_tdc != nullptr)
			MergeStoredRowsIntoGlobal(ctx, global, gheap, local.tie_tdc);
	}

	local.heap.clear();
	pfree(local.local_tdc);
	local.local_tdc = nullptr;
	if (local.tie_tdc != nullptr)
	{
		pfree(local.tie_tdc);
		local.tie_tdc = nullptr;
	}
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
		YAAP_ERROR("pg_yaap: top-N finalize missing global TDC");

	/* If WITH TIES collected extra tie rows, append them into a single unified global_tdc. */
	if (global.with_ties && DsaPointerIsValid(global.payload->tie_tdc_dp))
	{
		auto *tie_tdc = static_cast<TupleDataCollection *>(
			dsa_get_address(ctx.dsa, global.payload->tie_tdc_dp));
		const uint32_t tie_count = pg_atomic_read_u32(&tie_tdc->row_count);
		if (tie_count > 0)
		{
			const uint32_t base_count = pg_atomic_read_u32(&global.global_tdc->row_count);
			const uint32_t total_count = base_count + tie_count;
			uint64_t heap_needed = 0;
			for (uint32_t i = 0; i < base_count; ++i)
				heap_needed += TupleDataCollectionRequiredHeapBytesForRow(
					global.layout, global.global_tdc, TupleDataCollectionGetRowConst(global.global_tdc, i));
			for (uint32_t i = 0; i < tie_count; ++i)
				heap_needed += TupleDataCollectionRequiredHeapBytesForRow(
					global.layout, tie_tdc, TupleDataCollectionGetRowConst(tie_tdc, i));

			const uint32_t heap_cap = AmortizedTopNHeapCapacity(global.layout, total_count, heap_needed);
			dsa_pointer old_dp = global.payload->tdc_dp;
			dsa_pointer merged_dp = yaap::postgres::InvokePgKernelCall([&]() {
				return TupleDataCollectionAllocate(ctx.dsa, total_count, global.layout->row_width, heap_cap);
			});
			auto *merged = static_cast<TupleDataCollection *>(dsa_get_address(ctx.dsa, merged_dp));
			TupleDataCollectionInit(merged, total_count, global.layout->row_width, global.layout_dp, heap_cap);

			for (uint32_t i = 0; i < base_count; ++i)
			{
				uint8_t *dst = nullptr;
				if (TupleDataCollectionAppendRow(merged, &dst) == TDC_INVALID_ROW_INDEX)
					YAAP_ERROR("pg_yaap: top-N finalize merge overflow");
				CopyStoredRow(global.layout, global.global_tdc,
					TupleDataCollectionGetRowConst(global.global_tdc, i), merged, dst);
			}
			for (uint32_t i = 0; i < tie_count; ++i)
			{
				uint8_t *dst = nullptr;
				if (TupleDataCollectionAppendRow(merged, &dst) == TDC_INVALID_ROW_INDEX)
					YAAP_ERROR("pg_yaap: top-N finalize tie merge overflow");
				CopyStoredRow(global.layout, tie_tdc,
					TupleDataCollectionGetRowConst(tie_tdc, i), merged, dst);
			}

			global.payload->tdc_dp = merged_dp;
			global.global_tdc = merged;
			if (DsaPointerIsValid(old_dp))
				dsa_free(ctx.dsa, old_dp);
		}
		dsa_free(ctx.dsa, global.payload->tie_tdc_dp);
		global.payload->tie_tdc_dp = InvalidDsaPointer;
	}

	const uint32_t row_count = pg_atomic_read_u32(&global.global_tdc->row_count);
	const Size indices_bytes = sizeof(OrderSortIndices) + static_cast<Size>(row_count) * sizeof(uint32_t);
	global.sort_indices_dp = yaap::postgres::InvokePgKernelCall([&]() {
		return YaapDsaAllocateZero(ctx.dsa, indices_bytes);
	});
	auto *indices_obj = static_cast<OrderSortIndices *>(dsa_get_address(ctx.dsa, global.sort_indices_dp));
	indices_obj->count = row_count;
	for (uint32_t i = 0; i < row_count; ++i)
		indices_obj->indices[i] = i;

	PrefixSortTdcIndices(global.layout, global.sort_keys, global.n_sort_keys,
		global.global_tdc, indices_obj->indices, row_count);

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
	if (DsaPointerIsValid(sp->tie_tdc_dp))
	{
		dsa_free(ctx.dsa, sp->tie_tdc_dp);
		sp->tie_tdc_dp = InvalidDsaPointer;
	}
	if (DsaPointerIsValid(sp->sort_indices_dp))
	{
		dsa_free(ctx.dsa, sp->sort_indices_dp);
		sp->sort_indices_dp = InvalidDsaPointer;
	}
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
