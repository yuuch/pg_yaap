#include "common/exec_error.hpp"
#include "common/exec_host_runtime.hpp"
#include "operators/sort_window/window_topk.hpp"
#include "operators/sort_window/window_partition.hpp"

#include "row_store/prefix_sort.hpp"
namespace pg_yaap::pipeline::window_detail {

static inline int
CompareLocalColumn(const TupleDataLayout *layout,
                   uint16_t col_idx,
                   const uint8_t *row_a,
                   const char *heap_a,
                   const uint8_t *row_b,
                   const char *heap_b,
                   bool asc,
                   bool nulls_first,
                   uint32_t collation_oid = 0)
{
	const bool null_a = TupleDataLayoutColumnIsNull(layout, row_a, col_idx);
	const bool null_b = TupleDataLayoutColumnIsNull(layout, row_b, col_idx);
	if (null_a || null_b)
	{
		if (null_a && null_b)
			return 0;
		const int null_cmp = null_a ? -1 : 1;
		return nulls_first ? null_cmp : -null_cmp;
	}
	const TdcColumnDesc &col = layout->columns[col_idx];
	int cmp = 0;
	switch (col.kind)
	{
		case TdcColumnKind::UINT8:
		{
			uint8_t va, vb;
			std::memcpy(&va, row_a + col.offset, sizeof(va));
			std::memcpy(&vb, row_b + col.offset, sizeof(vb));
			cmp = (va < vb) ? -1 : (va > vb ? 1 : 0);
			break;
		}
		case TdcColumnKind::INT16:
		{
			int16_t va, vb;
			std::memcpy(&va, row_a + col.offset, sizeof(va));
			std::memcpy(&vb, row_b + col.offset, sizeof(vb));
			cmp = (va < vb) ? -1 : (va > vb ? 1 : 0);
			break;
		}
		case TdcColumnKind::INT32:
		{
			int32_t va, vb;
			std::memcpy(&va, row_a + col.offset, sizeof(va));
			std::memcpy(&vb, row_b + col.offset, sizeof(vb));
			cmp = (va < vb) ? -1 : (va > vb ? 1 : 0);
			break;
		}
		case TdcColumnKind::UINT32:
		{
			uint32_t va, vb;
			std::memcpy(&va, row_a + col.offset, sizeof(va));
			std::memcpy(&vb, row_b + col.offset, sizeof(vb));
			cmp = (va < vb) ? -1 : (va > vb ? 1 : 0);
			break;
		}
		case TdcColumnKind::INT64:
		{
			int64_t va, vb;
			std::memcpy(&va, row_a + col.offset, sizeof(va));
			std::memcpy(&vb, row_b + col.offset, sizeof(vb));
			cmp = (va < vb) ? -1 : (va > vb ? 1 : 0);
			break;
		}
		case TdcColumnKind::INT128:
		{
			NumericWideInt va, vb;
			std::memcpy(&va, row_a + col.offset, sizeof(va));
			std::memcpy(&vb, row_b + col.offset, sizeof(vb));
			cmp = (va < vb) ? -1 : (va > vb ? 1 : 0);
			break;
		}
		case TdcColumnKind::FLOAT32:
		{
			float va, vb;
			std::memcpy(&va, row_a + col.offset, sizeof(va));
			std::memcpy(&vb, row_b + col.offset, sizeof(vb));
			cmp = ::yaap::core::kernels::CompareFloatPg(va, vb);
			break;
		}
		case TdcColumnKind::FLOAT64:
		{
			double va, vb;
			std::memcpy(&va, row_a + col.offset, sizeof(va));
			std::memcpy(&vb, row_b + col.offset, sizeof(vb));
			cmp = ::yaap::core::kernels::CompareDoublePg(va, vb);
			break;
		}
		case TdcColumnKind::STRING_REF:
		{
			TdcStringRef ra, rb;
			std::memcpy(&ra, row_a + col.offset, sizeof(ra));
			std::memcpy(&rb, row_b + col.offset, sizeof(rb));
			const char *pa = TdcStringRefDataPtr(ra, heap_a);
			const char *pb = TdcStringRefDataPtr(rb, heap_b);
			cmp = CompareSortStrings(pa, ra.len, pb, rb.len, col.flags, collation_oid);
			break;
		}
	}
	return asc ? cmp : -cmp;
}

void
ScatterChunkRowToLocalBuffer(const TupleDataLayout *layout,
                             const PipelineChunk &in,
                             uint16_t row_idx,
                             WindowLocalTopKBuffer &buf)
{
	const size_t row_w = layout->row_width;
	const size_t base = buf.row_bytes.size();
	buf.row_bytes.resize(base + row_w, 0);
	uint8_t *dst = buf.row_bytes.data() + base;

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
					const uint32_t off = static_cast<uint32_t>(buf.str_heap.size());
					buf.str_heap.insert(buf.str_heap.end(), ptr, ptr + src.len);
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
	buf.row_count++;
}

void
PruneLocalTopKBuffer(const TupleDataLayout *layout,
                     const uint16_t *part_keys,
                     uint16_t n_part_keys,
                     const SortKeyDesc *order_keys,
                     uint16_t n_order_keys,
                     WindowFuncKind kind,
                     uint64_t rank_limit,
                     WindowLocalTopKBuffer &buf)
{
	if (buf.row_count == 0 || rank_limit == 0)
		return;
	const size_t row_w = layout->row_width;
	const uint8_t *rows_base = buf.row_bytes.data();
	const char *heap_base = buf.str_heap.data();

	PgVector<uint32_t> idx(buf.row_count);
	for (uint32_t i = 0; i < buf.row_count; ++i)
		idx[i] = i;

	if (n_part_keys > 0 || n_order_keys > 0)
	{
		PgVector<SortKeyDesc> combined_keys;
		combined_keys.reserve(static_cast<size_t>(n_part_keys) + n_order_keys);
		for (uint16_t k = 0; k < n_part_keys; ++k)
			combined_keys.push_back(SortKeyDesc{0u, part_keys[k], true, false, 0});
		for (uint16_t k = 0; k < n_order_keys; ++k)
			combined_keys.push_back(order_keys[k]);
		PrefixSortRawRowIndices(layout,
		                        combined_keys.data(),
		                        static_cast<uint16_t>(combined_keys.size()),
		                        rows_base,
		                        heap_base,
		                        idx.data(),
		                        buf.row_count);
	}

	auto same_part = [&](uint32_t ia, uint32_t ib) -> bool {
		const uint8_t *ra = rows_base + static_cast<size_t>(ia) * row_w;
		const uint8_t *rb = rows_base + static_cast<size_t>(ib) * row_w;
		for (uint16_t k = 0; k < n_part_keys; ++k)
			if (CompareLocalColumn(layout, part_keys[k], ra, heap_base, rb, heap_base, true, false) != 0)
				return false;
		return true;
	};
	auto same_order = [&](uint32_t ia, uint32_t ib) -> bool {
		const uint8_t *ra = rows_base + static_cast<size_t>(ia) * row_w;
		const uint8_t *rb = rows_base + static_cast<size_t>(ib) * row_w;
		for (uint16_t k = 0; k < n_order_keys; ++k)
		{
			const SortKeyDesc &sk = order_keys[k];
			if (CompareLocalColumn(layout, sk.col_idx, ra, heap_base, rb, heap_base, sk.asc, sk.nulls_first, sk.collation_oid) != 0)
				return false;
		}
		return true;
	};

	PgVector<uint32_t> keep;
	keep.reserve(std::min<size_t>(buf.row_count, static_cast<size_t>(rank_limit) * 16));
	size_t run_start = 0;
	while (run_start < idx.size())
	{
		size_t run_end = idx.size();
		if (n_part_keys > 0)
		{
			run_end = run_start + 1;
			while (run_end < idx.size() && same_part(idx[run_start], idx[run_end]))
				++run_end;
		}
		if (kind == WindowFuncKind::ROW_NUMBER)
		{
			const size_t lim = std::min<size_t>(run_end - run_start, static_cast<size_t>(rank_limit));
			for (size_t j = 0; j < lim; ++j)
				keep.push_back(idx[run_start + j]);
		}
		else if (kind == WindowFuncKind::RANK)
		{
			size_t peer_start = run_start;
			for (size_t j = run_start; j < run_end; ++j)
			{
				if (j > run_start && !same_order(idx[j - 1], idx[j]))
					peer_start = j;
				const uint64_t rk = static_cast<uint64_t>(peer_start - run_start) + 1u;
				if (rk > rank_limit)
					break;
				keep.push_back(idx[j]);
			}
		}
		else /* DENSE_RANK */
		{
			uint64_t dr = 1;
			for (size_t j = run_start; j < run_end; ++j)
			{
				if (j > run_start && !same_order(idx[j - 1], idx[j]))
					++dr;
				if (dr > rank_limit)
					break;
				keep.push_back(idx[j]);
			}
		}
		run_start = run_end;
	}

	PgVector<uint8_t> new_rows(keep.size() * row_w);
	PgVector<char> new_heap;
	new_heap.reserve(std::min<size_t>(buf.str_heap.size(), keep.size() * 64));
	for (size_t k = 0; k < keep.size(); ++k)
	{
		const uint8_t *src = rows_base + static_cast<size_t>(keep[k]) * row_w;
		uint8_t *dst = new_rows.data() + k * row_w;
		std::memcpy(dst, src, row_w);
		for (uint16_t c = 0; c < layout->column_count; ++c)
		{
			if (layout->columns[c].kind != TdcColumnKind::STRING_REF ||
				TupleDataLayoutColumnIsNull(layout, dst, c))
				continue;
			TdcStringRef ref{};
			std::memcpy(&ref, dst + layout->columns[c].offset, sizeof(ref));
			if (!TdcStringRefIsInline(ref))
			{
				const char *p = heap_base + ref.heap_offset();
				ref.set_heap_offset(static_cast<uint32_t>(new_heap.size()));
				new_heap.insert(new_heap.end(), p, p + ref.len);
				std::memcpy(dst + layout->columns[c].offset, &ref, sizeof(ref));
			}
		}
	}
	buf.row_bytes.swap(new_rows);
	buf.str_heap.swap(new_heap);
	buf.row_count = static_cast<uint32_t>(keep.size());
	const size_t base_thresh = std::max<size_t>(4096u, static_cast<size_t>(std::min<uint64_t>(rank_limit, 4096u)) * 16u);
	buf.next_prune_at = std::max<size_t>(base_thresh, keep.size() * 2u);
}

void
FlushLocalTopKBufferToWriter(ExecCtx &ctx,
                             const WindowGlobalSinkState &global,
                             WindowLocalSinkState &local,
                             uint32_t part,
                             YaapShmemPtr arena_dp,
                             buffer::YaapBufferSharedState *budget)
{
	auto &buf = local.topk_bufs[part];
	if (buf.row_count == 0)
		return;
	const TupleDataLayout *layout = global.layout;
	EnsureWindowWriterInitialized(ctx, global, local, part, arena_dp);
	const size_t row_w = layout->row_width;
	const uint8_t *rows_base = buf.row_bytes.data();
	const char *heap_base = buf.str_heap.data();

	auto *local_spill = EnsureWindowSpillStore(ctx, local.spill_store);
	for (uint32_t r = 0; r < buf.row_count; ++r)
	{
		const uint8_t *src = rows_base + static_cast<size_t>(r) * row_w;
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
		AcquireWindowTdcAppendSlot(ctx, budget, local, part, req_heap, &store, &dst, local_spill);
		std::memcpy(dst, src, row_w);
		for (uint16_t c = 0; c < layout->column_count; ++c)
		{
			if (layout->columns[c].kind != TdcColumnKind::STRING_REF ||
				TupleDataLayoutColumnIsNull(layout, dst, c))
				continue;
			TdcStringRef ref{};
			std::memcpy(&ref, dst + layout->columns[c].offset, sizeof(ref));
			if (!TdcStringRefIsInline(ref))
			{
				const char *p = TdcStringRefDataPtr(ref, heap_base);
				TdcStringRef stored{};
				if (!TupleDataCollectionStoreStringBytes(store, p, ref.len, &stored))
					YaapThrowInternalError("pg_yaap: window top-k string flush failed (len=%u)", ref.len);
				std::memcpy(dst + layout->columns[c].offset, &stored, sizeof(stored));
			}
		}
	}
	if (buf.row_bytes.capacity() > 64u * 1024u)
		PgVector<uint8_t>(buf.row_bytes.get_allocator()).swap(buf.row_bytes);
	else
		buf.row_bytes.clear();
	if (buf.str_heap.capacity() > 64u * 1024u)
		PgVector<char>(buf.str_heap.get_allocator()).swap(buf.str_heap);
	else
		buf.str_heap.clear();
	buf.row_count = 0;
}

}  // namespace pg_yaap::pipeline::window_detail
