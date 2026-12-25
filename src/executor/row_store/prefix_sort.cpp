#include "row_store/prefix_sort.hpp"

extern "C" {
#include "postgres.h"
#include "utils/varlena.h"
}

#include <algorithm>
#include <cstring>

#include "common/memory.hpp"
#include "functions/kernels/kernel_common.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"
#include "types/temporal_compare.hpp"
#include "types/varnumeric_compare.hpp"

namespace pg_yaap {
namespace pipeline {

int
CompareSortStringsPg(const char *lhs_ptr,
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
	if ((col_flags & kTdcColFlagIsVarNumeric) != 0)
		return yaap::core::CompareVarNumericBytes(lhs_ptr, lhs_len, rhs_ptr, rhs_len);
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
		const int c = yaap::postgres::InvokePgKernelCall([&]() {
			return varstr_cmp(lptr, static_cast<int>(lhs_len),
			                  rptr, static_cast<int>(rhs_len),
			                  collation_oid);
		});
		return (c < 0) ? -1 : (c > 0 ? 1 : 0);
	}
	const uint32_t cmp_len = lhs_len < rhs_len ? lhs_len : rhs_len;
	const int cmp = cmp_len > 0 ? std::memcmp(lptr, rptr, cmp_len) : 0;
	if (cmp != 0)
		return cmp < 0 ? -1 : 1;
	return (lhs_len < rhs_len) ? -1 : (lhs_len > rhs_len ? 1 : 0);
}

static inline int
CompareRawRowsExact(const TupleDataLayout *layout,
                    const SortKeyDesc *sort_keys,
                    uint16_t n_sort_keys,
                    uint16_t start_key,
                    const uint8_t *lhs_row,
                    const char *lhs_heap,
                    const uint8_t *rhs_row,
                    const char *rhs_heap)
{
	for (uint16_t key_idx = start_key; key_idx < n_sort_keys; ++key_idx)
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
				int32_t lhs = 0, rhs = 0;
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
				int64_t lhs = 0, rhs = 0;
				std::memcpy(&lhs, lhs_row + col.offset, sizeof(lhs));
				std::memcpy(&rhs, rhs_row + col.offset, sizeof(rhs));
				cmp = (lhs < rhs) ? -1 : (lhs > rhs) ? 1 : 0;
				break;
			}
			case TdcColumnKind::INT128:
			{
				NumericWideInt lhs = WideIntFromInt64(0), rhs = WideIntFromInt64(0);
				std::memcpy(&lhs, lhs_row + col.offset, sizeof(lhs));
				std::memcpy(&rhs, rhs_row + col.offset, sizeof(rhs));
				cmp = (lhs < rhs) ? -1 : (lhs > rhs) ? 1 : 0;
				break;
			}
			case TdcColumnKind::FLOAT32:
			{
				float lhs = 0.0f, rhs = 0.0f;
				std::memcpy(&lhs, lhs_row + col.offset, sizeof(lhs));
				std::memcpy(&rhs, rhs_row + col.offset, sizeof(rhs));
				cmp = ::yaap::core::kernels::CompareFloatPg(lhs, rhs);
				break;
			}
			case TdcColumnKind::FLOAT64:
			{
				double lhs = 0.0, rhs = 0.0;
				std::memcpy(&lhs, lhs_row + col.offset, sizeof(lhs));
				std::memcpy(&rhs, rhs_row + col.offset, sizeof(rhs));
				cmp = ::yaap::core::kernels::CompareDoublePg(lhs, rhs);
				break;
			}
			case TdcColumnKind::STRING_REF:
			{
				TdcStringRef lhs_ref{};
				TdcStringRef rhs_ref{};
				std::memcpy(&lhs_ref, lhs_row + col.offset, sizeof(lhs_ref));
				std::memcpy(&rhs_ref, rhs_row + col.offset, sizeof(rhs_ref));
				const char *lhs_ptr = TdcStringRefDataPtr(lhs_ref, lhs_heap);
				const char *rhs_ptr = TdcStringRefDataPtr(rhs_ref, rhs_heap);
				cmp = CompareSortStringsPg(lhs_ptr, lhs_ref.len, rhs_ptr, rhs_ref.len,
				                           col.flags, key.collation_oid);
				break;
			}
		}
		if (cmp != 0)
			return key.asc ? cmp : -cmp;
	}
	return 0;
}

int
CompareTdcRowsExact(const TupleDataLayout *layout,
                    const SortKeyDesc *sort_keys,
                    uint16_t n_sort_keys,
                    uint16_t start_key,
                    const TupleDataCollection *lhs_tdc,
                    const uint8_t *lhs_row,
                    const TupleDataCollection *rhs_tdc,
                    const uint8_t *rhs_row)
{
	const char *lhs_heap = reinterpret_cast<const char *>(TupleDataCollectionHeapConst(lhs_tdc));
	const char *rhs_heap = reinterpret_cast<const char *>(TupleDataCollectionHeapConst(rhs_tdc));
	return CompareRawRowsExact(layout, sort_keys, n_sort_keys, start_key,
	                           lhs_row, lhs_heap, rhs_row, rhs_heap);
}

int
CompareChunkRowToTdcRowExact(const TupleDataLayout *layout,
                             const SortKeyDesc *sort_keys,
                             uint16_t n_sort_keys,
                             uint16_t start_key,
                             const PipelineChunk &chunk,
                             uint16_t row_idx,
                             const TupleDataCollection *stored_tdc,
                             const uint8_t *stored_row,
                             const uint16_t *chunk_slots)
{
	const char *stored_heap = reinterpret_cast<const char *>(TupleDataCollectionHeapConst(stored_tdc));
	for (uint16_t key_idx = start_key; key_idx < n_sort_keys; ++key_idx)
	{
		const SortKeyDesc &key = sort_keys[key_idx];
		if (key.col_idx >= layout->column_count)
			continue;
		const uint16_t slot = (chunk_slots != nullptr)
			? chunk_slots[key.col_idx]
			: layout->columns[key.col_idx].src_col_idx;
		const TdcColumnDesc &col = layout->columns[key.col_idx];
		if (layout->validity_width > 0)
		{
			const bool lhs_null = chunk.is_null(slot, row_idx);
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
				const uint8_t lhs = chunk.get_uint8(slot, row_idx);
				uint8_t rhs = 0;
				std::memcpy(&rhs, stored_row + col.offset, sizeof(rhs));
				cmp = (lhs < rhs) ? -1 : (lhs > rhs) ? 1 : 0;
				break;
			}
			case TdcColumnKind::INT16:
			{
				const int16_t lhs = chunk.get_int16(slot, row_idx);
				int16_t rhs = 0;
				std::memcpy(&rhs, stored_row + col.offset, sizeof(rhs));
				cmp = (lhs < rhs) ? -1 : (lhs > rhs) ? 1 : 0;
				break;
			}
			case TdcColumnKind::INT32:
			{
				const int32_t lhs = chunk.get_int32(slot, row_idx);
				int32_t rhs = 0;
				std::memcpy(&rhs, stored_row + col.offset, sizeof(rhs));
				cmp = (lhs < rhs) ? -1 : (lhs > rhs) ? 1 : 0;
				break;
			}
			case TdcColumnKind::UINT32:
			{
				const uint32_t lhs = chunk.get_uint32(slot, row_idx);
				uint32_t rhs = 0;
				std::memcpy(&rhs, stored_row + col.offset, sizeof(rhs));
				cmp = (lhs < rhs) ? -1 : (lhs > rhs) ? 1 : 0;
				break;
			}
			case TdcColumnKind::INT64:
			{
				const int64_t lhs = chunk.get_int64(slot, row_idx);
				int64_t rhs = 0;
				std::memcpy(&rhs, stored_row + col.offset, sizeof(rhs));
				cmp = (lhs < rhs) ? -1 : (lhs > rhs) ? 1 : 0;
				break;
			}
			case TdcColumnKind::INT128:
			{
				const NumericWideInt lhs = chunk.get_int128(slot, row_idx);
				NumericWideInt rhs = WideIntFromInt64(0);
				std::memcpy(&rhs, stored_row + col.offset, sizeof(rhs));
				cmp = (lhs < rhs) ? -1 : (lhs > rhs) ? 1 : 0;
				break;
			}
			case TdcColumnKind::FLOAT32:
			{
				const float lhs = chunk.get_float32(slot, row_idx);
				float rhs = 0.0f;
				std::memcpy(&rhs, stored_row + col.offset, sizeof(rhs));
				cmp = ::yaap::core::kernels::CompareFloatPg(lhs, rhs);
				break;
			}
			case TdcColumnKind::FLOAT64:
			{
				const double lhs = chunk.get_double(slot, row_idx);
				double rhs = 0.0;
				std::memcpy(&rhs, stored_row + col.offset, sizeof(rhs));
				cmp = ::yaap::core::kernels::CompareDoublePg(lhs, rhs);
				break;
			}
			case TdcColumnKind::STRING_REF:
			{
				const VecStringRef lhs_ref = chunk.get_string_ref(slot, row_idx);
				TdcStringRef rhs_ref{};
				std::memcpy(&rhs_ref, stored_row + col.offset, sizeof(rhs_ref));
				const char *lhs_ptr = chunk.get_string_ptr(slot, row_idx);
				const char *rhs_ptr = TdcStringRefDataPtr(rhs_ref, stored_heap);
				cmp = CompareSortStringsPg(lhs_ptr, lhs_ref.len, rhs_ptr, rhs_ref.len,
				                           col.flags, key.collation_oid);
				break;
			}
		}
		if (cmp != 0)
			return key.asc ? cmp : -cmp;
	}
	return 0;
}

namespace {

template <typename RowAccessor>
static PrefixSortPlan
BuildAdaptivePlanByScan(const TupleDataLayout *layout,
                        const SortKeyDesc *sort_keys,
                        uint16_t n_sort_keys,
                        size_t count,
                        RowAccessor &&get_row)
{
	const uint16_t scan_keys = std::min<uint16_t>(n_sort_keys, PrefixSortPlan::kMaxEncodedKeys);
	bool has_null[PrefixSortPlan::kMaxEncodedKeys];
	uint32_t max_str_len[PrefixSortPlan::kMaxEncodedKeys];
	bool has_nul_byte[PrefixSortPlan::kMaxEncodedKeys];

	for (uint16_t k = 0; k < scan_keys; ++k)
	{
		has_null[k] = false;
		max_str_len[k] = 0;
		has_nul_byte[k] = false;
	}

	const bool check_nulls = (layout->validity_width > 0);
	bool any_var_str = false;
	for (uint16_t k = 0; k < scan_keys; ++k)
	{
		const uint16_t cidx = sort_keys[k].col_idx;
		if (cidx >= layout->column_count)
			continue;
		const TdcColumnDesc &col = layout->columns[cidx];
		if (col.kind == TdcColumnKind::STRING_REF &&
		    (col.flags & (kTdcColFlagIsInterval | kTdcColFlagIsTimetz | kTdcColFlagIsVarNumeric)) == 0 &&
		    !OidIsValid(sort_keys[k].collation_oid))
		{
			any_var_str = true;
		}
	}

	if (check_nulls || any_var_str)
	{
		for (size_t i = 0; i < count; ++i)
		{
			const auto [row, heap] = get_row(i);
			for (uint16_t k = 0; k < scan_keys; ++k)
			{
				const uint16_t cidx = sort_keys[k].col_idx;
				if (cidx >= layout->column_count)
					continue;
				if (check_nulls && TupleDataLayoutColumnIsNull(layout, row, cidx))
				{
					has_null[k] = true;
					continue;
				}
				const TdcColumnDesc &col = layout->columns[cidx];
				if (col.kind == TdcColumnKind::STRING_REF &&
				    (col.flags & (kTdcColFlagIsInterval | kTdcColFlagIsTimetz | kTdcColFlagIsVarNumeric)) == 0 &&
				    !OidIsValid(sort_keys[k].collation_oid))
				{
					TdcStringRef ref{};
					std::memcpy(&ref, row + col.offset, sizeof(ref));
					const char *p = TdcStringRefDataPtr(ref, heap);
					uint32_t len = ref.len;
					if ((col.flags & kTdcColFlagTrimsTrailingSpaces) != 0 && p != nullptr)
					{
						while (len > 0 && p[len - 1] == ' ')
							--len;
					}
					if (len > max_str_len[k])
						max_str_len[k] = len;
					if (!has_nul_byte[k] && len > 0 && len <= 24 && p != nullptr)
					{
						if (std::memchr(p, '\0', len) != nullptr)
							has_nul_byte[k] = true;
					}
				}
			}
		}
	}

	return PrefixSortPlan::Build(layout, sort_keys, n_sort_keys,
	                             has_null, max_str_len, has_nul_byte, 3);
}

template <size_t NWords, typename RowAccessor, typename TiebreakLess>
static void
RunPrefixSortIndicesImpl(const PrefixSortPlan &plan,
                         const TupleDataLayout *layout,
                         uint32_t *indices,
                         uint32_t count,
                         RowAccessor &&get_row,
                         TiebreakLess &&tiebreak_less)
{
	PgVector<PrefixSortEntry<NWords>> entries;
	entries.resize(count);
	for (uint32_t i = 0; i < count; ++i)
	{
		const uint32_t idx = indices[i];
		const auto [row, heap] = get_row(idx);
		plan.EncodeTdcRow<NWords>(layout, heap, row, entries[i].words);
		entries[i].ref = SortRowRef{0u, idx};
	}

	PrefixSortKernel::Sort<NWords>(entries.data(), count, plan.is_fully_normalized, tiebreak_less);

	for (uint32_t i = 0; i < count; ++i)
		indices[i] = entries[i].ref.row_in_seg;
}

}  // namespace

void
PrefixSortTdcIndices(const TupleDataLayout *layout,
                     const SortKeyDesc *sort_keys,
                     uint16_t n_sort_keys,
                     const TupleDataCollection *tdc,
                     uint32_t *indices,
                     uint32_t count)
{
	if (count <= 1 || n_sort_keys == 0 || layout == nullptr || tdc == nullptr)
		return;

	const char *heap = reinterpret_cast<const char *>(TupleDataCollectionHeapConst(tdc));
	auto get_row_by_pos = [&](size_t pos) noexcept -> std::pair<const uint8_t *, const char *> {
		return {TupleDataCollectionGetRowConst(tdc, indices[pos]), heap};
	};
	auto get_row_by_idx = [&](uint32_t idx) noexcept -> std::pair<const uint8_t *, const char *> {
		return {TupleDataCollectionGetRowConst(tdc, idx), heap};
	};

	const PrefixSortPlan plan = BuildAdaptivePlanByScan(layout, sort_keys, n_sort_keys, count, get_row_by_pos);

	auto tiebreak = [&](const SortRowRef &a, const SortRowRef &b) {
		return CompareRawRowsExact(
			layout, sort_keys, n_sort_keys, plan.tiebreak_start_key,
			TupleDataCollectionGetRowConst(tdc, a.row_in_seg), heap,
			TupleDataCollectionGetRowConst(tdc, b.row_in_seg), heap) < 0;
	};

	if (plan.n_words == 1)
		RunPrefixSortIndicesImpl<1>(plan, layout, indices, count, get_row_by_idx, tiebreak);
	else if (plan.n_words == 2)
		RunPrefixSortIndicesImpl<2>(plan, layout, indices, count, get_row_by_idx, tiebreak);
	else
		RunPrefixSortIndicesImpl<3>(plan, layout, indices, count, get_row_by_idx, tiebreak);
}

void
PrefixSortRawRowIndices(const TupleDataLayout *layout,
                        const SortKeyDesc *sort_keys,
                        uint16_t n_sort_keys,
                        const uint8_t *rows_base,
                        const char *heap_base,
                        uint32_t *indices,
                        uint32_t count)
{
	if (count <= 1 || n_sort_keys == 0 || layout == nullptr || rows_base == nullptr)
		return;

	const size_t row_w = layout->row_width;
	auto get_row_by_pos = [&](size_t pos) noexcept -> std::pair<const uint8_t *, const char *> {
		return {rows_base + static_cast<size_t>(indices[pos]) * row_w, heap_base};
	};
	auto get_row_by_idx = [&](uint32_t idx) noexcept -> std::pair<const uint8_t *, const char *> {
		return {rows_base + static_cast<size_t>(idx) * row_w, heap_base};
	};

	const PrefixSortPlan plan = BuildAdaptivePlanByScan(layout, sort_keys, n_sort_keys, count, get_row_by_pos);

	auto tiebreak = [&](const SortRowRef &a, const SortRowRef &b) {
		const int c = CompareRawRowsExact(
			layout, sort_keys, n_sort_keys, plan.tiebreak_start_key,
			rows_base + static_cast<size_t>(a.row_in_seg) * row_w, heap_base,
			rows_base + static_cast<size_t>(b.row_in_seg) * row_w, heap_base);
		if (c != 0)
			return c < 0;
		return a.row_in_seg < b.row_in_seg;
	};

	if (plan.n_words == 1)
		RunPrefixSortIndicesImpl<1>(plan, layout, indices, count, get_row_by_idx, tiebreak);
	else if (plan.n_words == 2)
		RunPrefixSortIndicesImpl<2>(plan, layout, indices, count, get_row_by_idx, tiebreak);
	else
		RunPrefixSortIndicesImpl<3>(plan, layout, indices, count, get_row_by_idx, tiebreak);
}

void
PrefixSortRowSlices(const TupleDataLayout *layout,
                    const SortKeyDesc *sort_keys,
                    uint16_t n_sort_keys,
                    PrefixSortRowSlice *rows,
                    size_t count)
{
	if (count <= 1 || n_sort_keys == 0 || layout == nullptr || rows == nullptr)
		return;

	auto get_row = [&](size_t pos) noexcept -> std::pair<const uint8_t *, const char *> {
		return {
			rows[pos].row,
			reinterpret_cast<const char *>(TupleDataCollectionHeapConst(rows[pos].tdc))
		};
	};

	const PrefixSortPlan plan = BuildAdaptivePlanByScan(layout, sort_keys, n_sort_keys, count, get_row);

	auto run = [&](auto tag) {
		constexpr size_t NWords = decltype(tag)::value;
		PgVector<PrefixSortEntry<NWords>> entries;
		entries.resize(count);
		for (size_t i = 0; i < count; ++i)
		{
			const char *heap = reinterpret_cast<const char *>(TupleDataCollectionHeapConst(rows[i].tdc));
			plan.EncodeTdcRow<NWords>(layout, heap, rows[i].row, entries[i].words);
			entries[i].ref = SortRowRef{0u, static_cast<uint32_t>(i)};
		}

		auto tiebreak = [&](const SortRowRef &a, const SortRowRef &b) {
			const PrefixSortRowSlice &ra = rows[a.row_in_seg];
			const PrefixSortRowSlice &rb = rows[b.row_in_seg];
			const int c = CompareTdcRowsExact(
				layout, sort_keys, n_sort_keys, plan.tiebreak_start_key,
				ra.tdc, ra.row, rb.tdc, rb.row);
			if (c != 0)
				return c < 0;
			return ra.seq < rb.seq;
		};

		/* For window functions, always preserve deterministic input order on equal
		 * partition/order keys via ra.seq < rb.seq. */
		PrefixSortKernel::Sort<NWords>(entries.data(), count, /*is_fully_normalized=*/false, tiebreak);

		PgVector<PrefixSortRowSlice> sorted;
		sorted.resize(count);
		for (size_t i = 0; i < count; ++i)
			sorted[i] = rows[entries[i].ref.row_in_seg];
		std::memcpy(rows, sorted.data(), count * sizeof(PrefixSortRowSlice));
	};

	if (plan.n_words == 1)
		run(std::integral_constant<size_t, 1>{});
	else if (plan.n_words == 2)
		run(std::integral_constant<size_t, 2>{});
	else
		run(std::integral_constant<size_t, 3>{});
}

}  // namespace pipeline
}  // namespace pg_yaap
