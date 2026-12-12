#include "row_store/prefix_sort.hpp"

extern "C" {
#include "postgres.h"
#include "utils/varlena.h"
}

#include <algorithm>
#include <cstring>

#include "common/memory.hpp"
#include "functions/kernels/kernel_common.hpp"
#include "jit/yaap_jit_abi.h"
#include "jit/yaap_jit_abi_bridge.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"
#include "types/temporal_compare.hpp"
#include "vector/yaap_jit_kernel_host.hpp"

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

static constexpr uint16_t kMaxJitPrefixSortInCols = PrefixSortPlan::kMaxEncodedKeys;
static constexpr uint16_t kMaxJitSortCmpKeys = 16;

static bool
BuildJitPrefixKeys(const PrefixSortPlan &plan,
                   const TupleDataLayout *layout,
                   const uint16_t *chunk_slots,
                   bool for_topn_chunk,
                   YaapPrefixKeyABI *out_keys,
                   uint16_t &out_num_keys,
                   uint16_t *out_in_slots,
                   uint16_t &out_num_in_cols) noexcept
{
	out_num_keys = 0;
	out_num_in_cols = 0;
	if (layout == nullptr)
		return false;

	const uint8_t max_bytes = for_topn_chunk ? 8u : static_cast<uint8_t>(plan.n_words * 8u);
	for (uint16_t i = 0; i < plan.n_encoded_keys; ++i)
	{
		const PrefixSortKeyPlan &kp = plan.keys[i];
		if (kp.prefix_offset >= max_bytes)
			break;
		if (kp.col_idx >= layout->column_count || kp.non_c_collation)
			return false;
		if ((kp.col_flags & (kTdcColFlagIsInterval | kTdcColFlagIsTimetz)) != 0)
			return false;
		const TdcColumnDesc &col = layout->columns[kp.col_idx];
		if (static_cast<uint8_t>(col.kind) > YAAP_TDC_COL_STRING_REF)
			return false;

		uint16_t mapped_in = 0;
		if (for_topn_chunk)
		{
			const uint16_t slot = (chunk_slots != nullptr)
				? chunk_slots[kp.col_idx]
				: col.src_col_idx;
			if (slot >= kDataChunkMaxSlots)
				return false;
			mapped_in = UINT16_MAX;
			for (uint16_t c = 0; c < out_num_in_cols; ++c)
			{
				if (out_in_slots[c] == slot)
				{
					mapped_in = c;
					break;
				}
			}
			if (mapped_in == UINT16_MAX)
			{
				if (out_num_in_cols >= kMaxJitPrefixSortInCols)
					return false;
				mapped_in = out_num_in_cols++;
				out_in_slots[mapped_in] = slot;
			}
		}

		YaapPrefixKeyABI &jk = out_keys[out_num_keys++];
		jk.col_kind = static_cast<uint8_t>(col.kind);
		jk.col_flags = ((col.flags & kTdcColFlagTrimsTrailingSpaces) != 0)
			? YAAP_TDC_COL_FLAG_TRIM_SPACES : YAAP_TDC_COL_FLAG_NONE;
		jk.asc = kp.asc ? 1u : 0u;
		jk.nulls_first = kp.nulls_first ? 1u : 0u;
		jk.has_null = kp.has_null ? 1u : 0u;
		jk.prefix_offset = kp.prefix_offset;
		jk.value_bytes = kp.value_bytes;
		jk._pad = 0;
		jk.in_col_idx = mapped_in;
		jk.null_bit_idx = kp.col_idx;
		jk.row_offset = col.offset;
	}
	return out_num_keys > 0;
}

static bool
BuildJitSortCmpKeys(const PrefixSortPlan &plan,
                    const TupleDataLayout *layout,
                    const SortKeyDesc *sort_keys,
                    uint16_t n_sort_keys,
                    YaapSortCmpKeyABI *out_cmp_keys,
                    uint16_t &out_num_cmp_keys) noexcept
{
	out_num_cmp_keys = 0;
	if (plan.is_fully_normalized || plan.tiebreak_start_key >= n_sort_keys || layout == nullptr)
		return false;
	if (static_cast<uint32_t>(n_sort_keys - plan.tiebreak_start_key) > kMaxJitSortCmpKeys)
		return false;

	for (uint16_t k = plan.tiebreak_start_key; k < n_sort_keys; ++k)
	{
		const SortKeyDesc &sk = sort_keys[k];
		if (sk.col_idx >= layout->column_count)
			return false;
		const TdcColumnDesc &col = layout->columns[sk.col_idx];
		if (static_cast<uint8_t>(col.kind) > YAAP_TDC_COL_STRING_REF)
			return false;
		if ((col.flags & (kTdcColFlagIsInterval | kTdcColFlagIsTimetz)) != 0)
			return false;
		if (col.kind == TdcColumnKind::STRING_REF && OidIsValid(sk.collation_oid))
			return false;

		YaapSortCmpKeyABI &ck = out_cmp_keys[out_num_cmp_keys++];
		ck.col_kind = static_cast<uint8_t>(col.kind);
		ck.col_flags = ((col.flags & kTdcColFlagTrimsTrailingSpaces) != 0)
			? YAAP_TDC_COL_FLAG_TRIM_SPACES : YAAP_TDC_COL_FLAG_NONE;
		ck.asc = sk.asc ? 1u : 0u;
		ck.nulls_first = sk.nulls_first ? 1u : 0u;
		ck.has_null = (layout->validity_width > 0) ? 1u : 0u;
		ck._pad = 0;
		ck.null_bit_idx = sk.col_idx;
		ck.row_offset = col.offset;
	}
	return out_num_cmp_keys > 0;
}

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
		    (col.flags & (kTdcColFlagIsInterval | kTdcColFlagIsTimetz)) == 0 &&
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
				    (col.flags & (kTdcColFlagIsInterval | kTdcColFlagIsTimetz)) == 0 &&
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

template <size_t NWords>
static void
RunPrefixSortContiguousRows(const PrefixSortPlan &plan,
                            const TupleDataLayout *layout,
                            const SortKeyDesc *sort_keys,
                            uint16_t n_sort_keys,
                            const uint8_t *rows_base,
                            const char *heap_base,
                            uint32_t *indices,
                            uint32_t count,
                            bool stable_by_row_idx)
{
	PgVector<PrefixSortEntry<NWords>> entries;
	entries.resize(count);

	YaapCompiledPrefixEncodeRowsFn jit_encode_fn = nullptr;
	YaapCompiledSortRowCmpFn jit_cmp_fn = nullptr;
	if (pg_yaap_jit_is_enabled())
	{
		YaapPrefixKeyABI pkeys[PrefixSortPlan::kMaxEncodedKeys]{};
		uint16_t num_pkeys = 0;
		uint16_t unused_num_in = 0;
		const bool can_enc = BuildJitPrefixKeys(
			plan, layout, nullptr, /*for_topn_chunk=*/false,
			pkeys, num_pkeys, nullptr, unused_num_in);

		YaapSortCmpKeyABI ckeys[kMaxJitSortCmpKeys]{};
		uint16_t num_ckeys = 0;
		const bool can_cmp = BuildJitSortCmpKeys(
			plan, layout, sort_keys, n_sort_keys, ckeys, num_ckeys);

		if (can_enc || can_cmp)
		{
			const uint32_t equiv_chunks = (count >= 1024u) ? kAdaptiveJitChunkThreshold : 1u;
			const bool should_compile = pg_yaap_jit_should_compile_adaptive(equiv_chunks);

			YaapPrefixSortJitRequest req{};
			req.abi_version = YAAP_JIT_RUNTIME_ABI_VERSION;
			req.opt_tier = YAAP_JIT_OPT_LIGHT_O1;
			req.n_words = static_cast<uint8_t>(NWords);
			req.row_has_validity = (layout->validity_width > 0) ? 1u : 0u;
			req.emit_topn_filter = 0;
			req.emit_prefix_encode = can_enc ? 1u : 0u;
			req.emit_row_cmp = can_cmp ? 1u : 0u;
			req.num_in_cols = 0;
			req.row_width = layout->row_width;
			req.row_validity_offset = req.row_has_validity
				? TupleDataLayoutValidityOffset(layout) : 0u;
			req.num_prefix_keys = can_enc ? num_pkeys : 0u;
			req.num_cmp_keys = can_cmp ? num_ckeys : 0u;
			req.prefix_keys = (can_enc && num_pkeys > 0) ? pkeys : nullptr;
			req.cmp_keys = (can_cmp && num_ckeys > 0) ? ckeys : nullptr;

			(void) pg_yaap_get_or_compile_prefix_sort_kernel(
				&req, /*cache_only=*/!should_compile,
				nullptr, &jit_encode_fn, &jit_cmp_fn);
		}
	}

	const size_t row_w = layout->row_width;
	if (jit_encode_fn != nullptr)
	{
		jit_encode_fn(rows_base, heap_base, indices, count, entries.data());
	}
	else
	{
		for (uint32_t i = 0; i < count; ++i)
		{
			const uint32_t idx = indices[i];
			const uint8_t *row = rows_base + static_cast<size_t>(idx) * row_w;
			plan.EncodeTdcRow<NWords>(layout, heap_base, row, entries[i].words);
			entries[i].ref = SortRowRef{0u, idx};
		}
	}

	if (jit_cmp_fn != nullptr)
	{
		if (stable_by_row_idx)
		{
			auto jit_tiebreak_stable = [&](const SortRowRef &a, const SortRowRef &b) {
				const int32_t c = jit_cmp_fn(
					rows_base + static_cast<size_t>(a.row_in_seg) * row_w, heap_base,
					rows_base + static_cast<size_t>(b.row_in_seg) * row_w, heap_base);
				return (c != 0) ? (c < 0) : (a.row_in_seg < b.row_in_seg);
			};
			PrefixSortKernel::Sort<NWords>(entries.data(), count, plan.is_fully_normalized, jit_tiebreak_stable);
		}
		else
		{
			auto jit_tiebreak = [&](const SortRowRef &a, const SortRowRef &b) {
				return jit_cmp_fn(
					rows_base + static_cast<size_t>(a.row_in_seg) * row_w, heap_base,
					rows_base + static_cast<size_t>(b.row_in_seg) * row_w, heap_base) < 0;
			};
			PrefixSortKernel::Sort<NWords>(entries.data(), count, plan.is_fully_normalized, jit_tiebreak);
		}
	}
	else if (stable_by_row_idx)
	{
		auto cpp_tiebreak_stable = [&](const SortRowRef &a, const SortRowRef &b) {
			const int c = CompareRawRowsExact(
				layout, sort_keys, n_sort_keys, plan.tiebreak_start_key,
				rows_base + static_cast<size_t>(a.row_in_seg) * row_w, heap_base,
				rows_base + static_cast<size_t>(b.row_in_seg) * row_w, heap_base);
			return (c != 0) ? (c < 0) : (a.row_in_seg < b.row_in_seg);
		};
		PrefixSortKernel::Sort<NWords>(entries.data(), count, plan.is_fully_normalized, cpp_tiebreak_stable);
	}
	else
	{
		auto cpp_tiebreak = [&](const SortRowRef &a, const SortRowRef &b) {
			return CompareRawRowsExact(
				layout, sort_keys, n_sort_keys, plan.tiebreak_start_key,
				rows_base + static_cast<size_t>(a.row_in_seg) * row_w, heap_base,
				rows_base + static_cast<size_t>(b.row_in_seg) * row_w, heap_base) < 0;
		};
		PrefixSortKernel::Sort<NWords>(entries.data(), count, plan.is_fully_normalized, cpp_tiebreak);
	}

	for (uint32_t i = 0; i < count; ++i)
		indices[i] = entries[i].ref.row_in_seg;
}

}  // namespace

bool
TryJitTopNFilterEncode(const PrefixSortPlan &plan,
                       const TupleDataLayout *layout,
                       const PipelineChunk &in,
                       const uint16_t *chunk_slots,
                       uint64_t bound_w0,
                       uint16_t *out_row_indices,
                       uint64_t *out_w0,
                       uint32_t *out_surviving_count,
                       uint64_t &io_epoch,
                       uint64_t &io_observed_rows,
                       const void *&io_cached_fn,
                       bool &io_ineligible)
{
	if (!pg_yaap_jit_is_enabled() || io_ineligible || in.count == 0 || layout == nullptr)
		return false;

	const uint64_t cur_epoch = pg_yaap_jit_kernel_cache_epoch();
	if (io_epoch != cur_epoch)
	{
		io_epoch = cur_epoch;
		io_cached_fn = nullptr;
	}

	YaapPrefixKeyABI pkeys[PrefixSortPlan::kMaxEncodedKeys]{};
	uint16_t in_slots[kMaxJitPrefixSortInCols]{};
	uint16_t num_pkeys = 0;
	uint16_t num_in_cols = 0;
	if (!BuildJitPrefixKeys(plan, layout, chunk_slots, /*for_topn_chunk=*/true,
	                        pkeys, num_pkeys, in_slots, num_in_cols))
	{
		io_ineligible = true;
		return false;
	}

	auto fn = reinterpret_cast<YaapCompiledTopNFilterEncodeFn>(
		const_cast<void *>(io_cached_fn));
	if (fn == nullptr)
	{
		io_observed_rows += in.count;
		const uint32_t equiv_chunks = static_cast<uint32_t>(
			(io_observed_rows + PIPELINE_DEFAULT_CHUNK_SIZE - 1u) / PIPELINE_DEFAULT_CHUNK_SIZE);
		const bool should_compile = pg_yaap_jit_should_compile_adaptive(equiv_chunks);

		YaapPrefixSortJitRequest req{};
		req.abi_version = YAAP_JIT_RUNTIME_ABI_VERSION;
		req.opt_tier = YAAP_JIT_OPT_LIGHT_O1;
		req.n_words = 1u;
		req.row_has_validity = (layout->validity_width > 0) ? 1u : 0u;
		req.emit_topn_filter = 1u;
		req.emit_prefix_encode = 0u;
		req.emit_row_cmp = 0u;
		req.num_in_cols = num_in_cols;
		req.row_width = layout->row_width;
		req.row_validity_offset = req.row_has_validity
			? TupleDataLayoutValidityOffset(layout) : 0u;
		req.num_prefix_keys = num_pkeys;
		req.num_cmp_keys = 0;
		req.prefix_keys = pkeys;
		req.cmp_keys = nullptr;

		if (!pg_yaap_get_or_compile_prefix_sort_kernel(
				&req, /*cache_only=*/!should_compile, &fn, nullptr, nullptr) ||
			fn == nullptr)
		{
			if (should_compile)
				io_ineligible = true;
			return false;
		}
		io_cached_fn = reinterpret_cast<const void *>(fn);
	}

	YaapColumnSliceABI in_slices[kMaxJitPrefixSortInCols];
	for (uint16_t c = 0; c < num_in_cols; ++c)
		in_slices[c] = yaap::core::jit::BindReadColumnSlice(in, in_slots[c]);

	*out_surviving_count = fn(
		in_slices, nullptr, in.count, bound_w0, out_row_indices, out_w0);
	return true;
}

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

	const uint8_t *rows_base = &tdc->rows[0];
	const char *heap = reinterpret_cast<const char *>(TupleDataCollectionHeapConst(tdc));
	auto get_row_by_pos = [&](size_t pos) noexcept -> std::pair<const uint8_t *, const char *> {
		return {TupleDataCollectionGetRowConst(tdc, indices[pos]), heap};
	};

	const PrefixSortPlan plan = BuildAdaptivePlanByScan(layout, sort_keys, n_sort_keys, count, get_row_by_pos);

	if (plan.n_words == 1)
		RunPrefixSortContiguousRows<1>(plan, layout, sort_keys, n_sort_keys, rows_base, heap, indices, count, false);
	else if (plan.n_words == 2)
		RunPrefixSortContiguousRows<2>(plan, layout, sort_keys, n_sort_keys, rows_base, heap, indices, count, false);
	else
		RunPrefixSortContiguousRows<3>(plan, layout, sort_keys, n_sort_keys, rows_base, heap, indices, count, false);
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

	const PrefixSortPlan plan = BuildAdaptivePlanByScan(layout, sort_keys, n_sort_keys, count, get_row_by_pos);

	if (plan.n_words == 1)
		RunPrefixSortContiguousRows<1>(plan, layout, sort_keys, n_sort_keys, rows_base, heap_base, indices, count, true);
	else if (plan.n_words == 2)
		RunPrefixSortContiguousRows<2>(plan, layout, sort_keys, n_sort_keys, rows_base, heap_base, indices, count, true);
	else
		RunPrefixSortContiguousRows<3>(plan, layout, sort_keys, n_sort_keys, rows_base, heap_base, indices, count, true);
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

		/* For window functions, preserve deterministic order on equal keys via seq
		 * when tiebreak is invoked; if fully normalized, prefix order is already exact
		 * for partition/order semantics (non-deterministic tie order among equal peers
		 * is standard SQL unless specified). */
		PrefixSortKernel::Sort<NWords>(entries.data(), count, plan.is_fully_normalized, tiebreak);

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
