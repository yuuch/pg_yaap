#include "operators/sort_window/exec_window.hpp"

extern "C" {
#include "postgres.h"
#include "miscadmin.h"
#include "utils/elog.h"
#include "utils/varlena.h"
}

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>

#include "buffer_manager/yaap_spill_store.hpp"
#include "functions/kernels/kernel_common.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"
#include "postgres/types/pg_edge_codec.hpp"
#include "types/temporal_compare.hpp"
#include "runtime/cancel.hpp"
#include "runtime/dsm_control.hpp"
#include "runtime/execution_slots.hpp"
#include "runtime/pipeline.hpp"
#include "row_store/prefix_sort.hpp"
#include "row_store/tuple_data_ops.hpp"

namespace pg_yaap {
namespace pipeline {

namespace {

struct WindowChainNode {
	dsa_pointer data_desc;
	dsa_pointer next;
};

static buffer::YaapBufferSharedState *
ResolveBufferState(const ExecCtx &ctx)
{
	if (ctx.control == nullptr || !DsaPointerIsValid(ctx.control->buffer_state_root))
		return nullptr;
	return static_cast<buffer::YaapBufferSharedState *>(
		dsa_get_address(ctx.dsa, ctx.control->buffer_state_root));
}

static inline uint64_t
MixHash64(uint64_t h, uint64_t v)
{
	h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
	return h;
}

static uint64_t
HashChunkPartitionKeys(const TupleDataLayout *layout,
                       const uint16_t *part_keys,
                       uint16_t n_part_keys,
                       const PipelineChunk &in,
                       uint16_t row)
{
	uint64_t h = 0xcbf29ce484222325ULL;
	for (uint16_t k = 0; k < n_part_keys; ++k)
	{
		const uint16_t col_idx = part_keys[k];
		const TdcColumnDesc &col = layout->columns[col_idx];
		const uint16_t slot = col.src_col_idx;
		if (in.is_null(slot, row))
		{
			h = MixHash64(h, 0x55aa55aa55aa55aaULL ^ col_idx);
			continue;
		}
		switch (col.kind)
		{
			case TdcColumnKind::UINT8:
				h = MixHash64(h, static_cast<uint64_t>(in.get_uint8(slot, row)));
				break;
			case TdcColumnKind::INT16:
				h = MixHash64(h, static_cast<uint64_t>(static_cast<int64_t>(in.get_int16(slot, row))));
				break;
			case TdcColumnKind::INT32:
				h = MixHash64(h, static_cast<uint64_t>(static_cast<uint32_t>(in.get_int32(slot, row))));
				break;
			case TdcColumnKind::UINT32:
				h = MixHash64(h, static_cast<uint64_t>(in.get_uint32(slot, row)));
				break;
			case TdcColumnKind::INT64:
				h = MixHash64(h, static_cast<uint64_t>(in.get_int64(slot, row)));
				break;
			case TdcColumnKind::INT128:
			{
				const NumericWideInt v = in.get_int128(slot, row);
				h = MixHash64(h, static_cast<uint64_t>(v));
				h = MixHash64(h, static_cast<uint64_t>(v >> 64));
				break;
			}
			case TdcColumnKind::FLOAT32:
			{
				float f = in.get_float32(slot, row);
				if (f == 0.0f) f = 0.0f;
				uint32_t bits = 0;
				if (::yaap::core::kernels::FloatIsNanBits(f))
					bits = 0x7fc00000U;
				else
					std::memcpy(&bits, &f, sizeof(bits));
				h = MixHash64(h, static_cast<uint64_t>(bits));
				break;
			}
			case TdcColumnKind::FLOAT64:
			{
				double d = in.get_double(slot, row);
				if (d == 0.0) d = 0.0;
				uint64_t bits = 0;
				if (::yaap::core::kernels::DoubleIsNanBits(d))
					bits = 0x7ff8000000000000ULL;
				else
					std::memcpy(&bits, &d, sizeof(bits));
				h = MixHash64(h, bits);
				break;
			}
			case TdcColumnKind::STRING_REF:
			{
				const VecStringRef ref = in.get_string_ref(slot, row);
				const char *ptr = in.get_string_ptr(slot, row);
				if ((col.flags & kTdcColFlagIsInterval) != 0)
				{
					h = MixHash64(h, yaap::core::HashIntervalBytes(ptr, ref.len));
					break;
				}
				uint32_t len = ref.len;
				if ((col.flags & kTdcColFlagTrimsTrailingSpaces) != 0 && ptr != nullptr)
				{
					while (len > 0 && ptr[len - 1] == ' ')
						--len;
				}
				uint64_t sh = 14695981039346656037ULL;
				for (uint32_t j = 0; j < len; ++j)
				{
					sh ^= static_cast<uint8_t>(ptr[j]);
					sh *= 1099511628211ULL;
				}
				h = MixHash64(h, sh ^ len);
				break;
			}
		}
	}
	h ^= h >> 33;
	h *= 0xff51afd7ed558ccdULL;
	h ^= h >> 33;
	return h;
}

static void
SpillWindowSegments(ExecCtx &ctx, dsa_pointer arena_dp, dsa_pointer first_desc_dp, bool force)
{
	if (ctx.control == nullptr || !DsaPointerIsValid(arena_dp) || !DsaPointerIsValid(first_desc_dp))
		return;
	auto *budget = ResolveBufferState(ctx);
	if (budget == nullptr || (!force && !buffer::YaapBufferOverSoftLimit(budget)))
		return;
	for (dsa_pointer dp = first_desc_dp; DsaPointerIsValid(dp);)
	{
		auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(dsa_get_address(ctx.dsa, dp));
		if (segment == nullptr)
			return;
		const dsa_pointer next_dp = segment->chain_next_dp;
		if (pg_atomic_read_u32(&segment->state) ==
			static_cast<uint32_t>(buffer::YaapSharedSegmentState::PUBLISHED))
		{
			buffer::YaapSpillStore spill(ctx.mcxt);
			char prefix[96];
			std::snprintf(prefix, sizeof(prefix), "pg_yaap_win_%u_%u",
				segment->segment_id, segment->generation);
			spill.AttachSharedFileSet(&ctx.control->spill_fileset, prefix);
			const buffer::YaapSegmentHandle handle{segment->arena_id, segment->segment_id, segment->generation};
			buffer::YaapSpillExtent extent{};
			if (!buffer::YaapSharedSegmentSpill(ctx.dsa, budget, handle, arena_dp, &spill, &extent))
				return;
		}
		dp = next_dp;
	}
}

static void
AcquireWindowSegmentRead(ExecCtx &ctx, dsa_pointer arena_dp,
                         buffer::YaapSharedSegmentDesc *segment,
                         buffer::YaapSharedSegmentReadLease *lease)
{
	if (segment == nullptr || !DsaPointerIsValid(arena_dp) || lease == nullptr)
		YAAP_ERROR("pg_yaap: window segment descriptor missing");
	const buffer::YaapSegmentHandle handle{segment->arena_id, segment->segment_id, segment->generation};
	auto *budget = ResolveBufferState(ctx);
	for (uint32_t attempt = 0; attempt < 50000; ++attempt)
	{
		if (buffer::YaapSharedSegmentAcquireRead(ctx.dsa, arena_dp, handle, lease))
			return;
		const uint32_t st = pg_atomic_read_u32(&segment->state);
		if (st == static_cast<uint32_t>(buffer::YaapSharedSegmentState::SPILLED))
		{
			if (ctx.control == nullptr)
				YAAP_ERROR("pg_yaap: window spill control missing");
			buffer::YaapSpillStore spill(ctx.mcxt);
			spill.AttachSharedFileSet(&ctx.control->spill_fileset, segment->spill_extent.file_name);
			if (buffer::YaapSharedSegmentReload(ctx.dsa, budget, handle, arena_dp, &spill,
				segment->spill_extent, lease))
				return;
			if (budget != nullptr && ctx.control != nullptr)
			{
				bool freed = false;
				if (DsaPointerIsValid(ctx.control->large_shared_segment_arena_root) &&
					buffer::YaapSharedSegmentArenaEvictPublished(ctx.dsa, budget,
						ctx.control->large_shared_segment_arena_root,
						&ctx.control->spill_fileset, ctx.mcxt, segment->capacity, handle) > 0)
					freed = true;
				if (!freed && DsaPointerIsValid(ctx.control->shared_segment_arena_root) &&
					buffer::YaapSharedSegmentArenaEvictPublished(ctx.dsa, budget,
						ctx.control->shared_segment_arena_root,
						&ctx.control->spill_fileset, ctx.mcxt, segment->capacity, handle) > 0)
					freed = true;
				if (freed)
					continue;
			}
		}
		else if (st == static_cast<uint32_t>(buffer::YaapSharedSegmentState::WRITABLE_LOCAL))
		{
			buffer::YaapSharedSegmentSeal(segment);
			buffer::YaapSharedSegmentPublish(segment);
			continue;
		}
		yaap::postgres::InvokePgKernelCall([]() { CHECK_FOR_INTERRUPTS(); });
		if (PipelineCancelRequested(ctx))
			YAAP_ERROR_CODE(ERRCODE_QUERY_CANCELED, "pg_yaap: window segment reload canceled");
		pg_usleep(200L);
	}
	YAAP_ERROR("pg_yaap: window segment reload timed out");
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
		const int c = yaap::postgres::InvokePgKernelCall([&]() {
			return varstr_cmp(lptr, static_cast<int>(lhs_len),
							  rptr, static_cast<int>(rhs_len),
							  collation_oid);
		});
		return (c < 0) ? -1 : (c > 0 ? 1 : 0);
	}
	const uint32_t min_len = std::min(lhs_len, rhs_len);
	int cmp = min_len > 0 ? std::memcmp(lptr, rptr, min_len) : 0;
	if (cmp != 0)
		return cmp < 0 ? -1 : 1;
	return (lhs_len < rhs_len) ? -1 : (lhs_len > rhs_len ? 1 : 0);
}

static inline int
CompareTdcColumn(const TupleDataLayout *layout,
                 uint16_t col_idx,
                 const WindowRowPtr &a,
                 const WindowRowPtr &b,
                 bool asc,
                 bool nulls_first,
                 Oid collation_oid = InvalidOid)
{
	const bool null_a = TupleDataLayoutColumnIsNull(layout, a.row, col_idx);
	const bool null_b = TupleDataLayoutColumnIsNull(layout, b.row, col_idx);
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
			std::memcpy(&va, a.row + col.offset, sizeof(va));
			std::memcpy(&vb, b.row + col.offset, sizeof(vb));
			cmp = (va < vb) ? -1 : (va > vb ? 1 : 0);
			break;
		}
		case TdcColumnKind::INT16:
		{
			int16_t va, vb;
			std::memcpy(&va, a.row + col.offset, sizeof(va));
			std::memcpy(&vb, b.row + col.offset, sizeof(vb));
			cmp = (va < vb) ? -1 : (va > vb ? 1 : 0);
			break;
		}
		case TdcColumnKind::INT32:
		{
			int32_t va, vb;
			std::memcpy(&va, a.row + col.offset, sizeof(va));
			std::memcpy(&vb, b.row + col.offset, sizeof(vb));
			cmp = (va < vb) ? -1 : (va > vb ? 1 : 0);
			break;
		}
		case TdcColumnKind::UINT32:
		{
			uint32_t va, vb;
			std::memcpy(&va, a.row + col.offset, sizeof(va));
			std::memcpy(&vb, b.row + col.offset, sizeof(vb));
			cmp = (va < vb) ? -1 : (va > vb ? 1 : 0);
			break;
		}
		case TdcColumnKind::INT64:
		{
			int64_t va, vb;
			std::memcpy(&va, a.row + col.offset, sizeof(va));
			std::memcpy(&vb, b.row + col.offset, sizeof(vb));
			cmp = (va < vb) ? -1 : (va > vb ? 1 : 0);
			break;
		}
		case TdcColumnKind::INT128:
		{
			NumericWideInt va, vb;
			std::memcpy(&va, a.row + col.offset, sizeof(va));
			std::memcpy(&vb, b.row + col.offset, sizeof(vb));
			cmp = (va < vb) ? -1 : (va > vb ? 1 : 0);
			break;
		}
		case TdcColumnKind::FLOAT32:
		{
			float va, vb;
			std::memcpy(&va, a.row + col.offset, sizeof(va));
			std::memcpy(&vb, b.row + col.offset, sizeof(vb));
			cmp = ::yaap::core::kernels::CompareFloatPg(va, vb);
			break;
		}
		case TdcColumnKind::FLOAT64:
		{
			double va, vb;
			std::memcpy(&va, a.row + col.offset, sizeof(va));
			std::memcpy(&vb, b.row + col.offset, sizeof(vb));
			cmp = ::yaap::core::kernels::CompareDoublePg(va, vb);
			break;
		}
		case TdcColumnKind::STRING_REF:
		{
			TdcStringRef ra, rb;
			std::memcpy(&ra, a.row + col.offset, sizeof(ra));
			std::memcpy(&rb, b.row + col.offset, sizeof(rb));
			const char *pa = TdcStringRefDataPtr(ra, reinterpret_cast<const char *>(TupleDataCollectionHeapConst(a.tdc)));
			const char *pb = TdcStringRefDataPtr(rb, reinterpret_cast<const char *>(TupleDataCollectionHeapConst(b.tdc)));
			cmp = CompareSortStrings(pa, ra.len, pb, rb.len, col.flags, collation_oid);
			break;
		}
	}
	return asc ? cmp : -cmp;
}

static inline bool
SameKeyColumns(const TupleDataLayout *layout,
               const uint16_t *cols,
               uint16_t n_cols,
               const WindowRowPtr &a,
               const WindowRowPtr &b)
{
	for (uint16_t k = 0; k < n_cols; ++k)
	{
		if (CompareTdcColumn(layout, cols[k], a, b, true, false) != 0)
			return false;
	}
	return true;
}

static inline bool
SameOrderKeys(const TupleDataLayout *layout,
              const SortKeyDesc *order_keys,
              uint16_t n_order_keys,
              const WindowRowPtr &a,
              const WindowRowPtr &b)
{
	for (uint16_t k = 0; k < n_order_keys; ++k)
	{
		if (CompareTdcColumn(layout, order_keys[k].col_idx, a, b,
				order_keys[k].asc, order_keys[k].nulls_first,
				order_keys[k].collation_oid) != 0)
			return false;
	}
	return true;
}

static inline double
ReadRowAsDouble(const TupleDataLayout *layout, uint16_t col_idx, const WindowRowPtr &r, bool &is_null)
{
	if (TupleDataLayoutColumnIsNull(layout, r.row, col_idx))
	{
		is_null = true;
		return 0.0;
	}
	is_null = false;
	const TdcColumnDesc &col = layout->columns[col_idx];
	switch (col.kind)
	{
		case TdcColumnKind::UINT8:
		{
			uint8_t v;
			std::memcpy(&v, r.row + col.offset, sizeof(v));
			return static_cast<double>(v);
		}
		case TdcColumnKind::INT16:
		{
			int16_t v;
			std::memcpy(&v, r.row + col.offset, sizeof(v));
			return static_cast<double>(v);
		}
		case TdcColumnKind::INT32:
		{
			int32_t v;
			std::memcpy(&v, r.row + col.offset, sizeof(v));
			return static_cast<double>(v);
		}
		case TdcColumnKind::UINT32:
		{
			uint32_t v;
			std::memcpy(&v, r.row + col.offset, sizeof(v));
			return static_cast<double>(v);
		}
		case TdcColumnKind::INT64:
		{
			int64_t v;
			std::memcpy(&v, r.row + col.offset, sizeof(v));
			if ((col.flags & kTdcColFlagIsDecimal) != 0 && col.numeric_scale > 0)
				return static_cast<double>(v) / std::pow(10.0, static_cast<double>(col.numeric_scale));
			return static_cast<double>(v);
		}
		case TdcColumnKind::INT128:
		{
			NumericWideInt v;
			std::memcpy(&v, r.row + col.offset, sizeof(v));
			if ((col.flags & kTdcColFlagIsDecimal) != 0 && col.numeric_scale > 0)
				return static_cast<double>(v) / std::pow(10.0, static_cast<double>(col.numeric_scale));
			return static_cast<double>(v);
		}
		case TdcColumnKind::FLOAT32:
		{
			float v;
			std::memcpy(&v, r.row + col.offset, sizeof(v));
			return static_cast<double>(v);
		}
		case TdcColumnKind::FLOAT64:
		{
			double v;
			std::memcpy(&v, r.row + col.offset, sizeof(v));
			return v;
		}
		default:
			is_null = true;
			return 0.0;
	}
}

static inline NumericWideInt
ReadRowAsWideInt(const TupleDataLayout *layout, uint16_t col_idx, const WindowRowPtr &r, bool &is_null)
{
	if (TupleDataLayoutColumnIsNull(layout, r.row, col_idx))
	{
		is_null = true;
		return WideIntFromInt64(0);
	}
	is_null = false;
	const TdcColumnDesc &col = layout->columns[col_idx];
	switch (col.kind)
	{
		case TdcColumnKind::UINT8:
		{
			uint8_t v;
			std::memcpy(&v, r.row + col.offset, sizeof(v));
			return WideIntFromInt64(static_cast<int64_t>(v));
		}
		case TdcColumnKind::INT16:
		{
			int16_t v;
			std::memcpy(&v, r.row + col.offset, sizeof(v));
			return WideIntFromInt64(static_cast<int64_t>(v));
		}
		case TdcColumnKind::INT32:
		{
			int32_t v;
			std::memcpy(&v, r.row + col.offset, sizeof(v));
			return WideIntFromInt64(static_cast<int64_t>(v));
		}
		case TdcColumnKind::UINT32:
		{
			uint32_t v;
			std::memcpy(&v, r.row + col.offset, sizeof(v));
			return WideIntFromInt64(static_cast<int64_t>(v));
		}
		case TdcColumnKind::INT64:
		{
			int64_t v;
			std::memcpy(&v, r.row + col.offset, sizeof(v));
			/* A DECIMAL keeps -Infinity / Infinity / NaN (64-bit-bank codes). */
			if ((col.flags & kTdcColFlagIsDecimal) != 0)
				return yaap::core::DecimalWiden(v);
			return WideIntFromInt64(v);
		}
		case TdcColumnKind::INT128:
		{
			NumericWideInt v;
			std::memcpy(&v, r.row + col.offset, sizeof(v));
			return v;
		}
		case TdcColumnKind::FLOAT32:
		{
			float v;
			std::memcpy(&v, r.row + col.offset, sizeof(v));
			return static_cast<NumericWideInt>(v);
		}
		case TdcColumnKind::FLOAT64:
		{
			double v;
			std::memcpy(&v, r.row + col.offset, sizeof(v));
			return static_cast<NumericWideInt>(v);
		}
		default:
			is_null = true;
			return WideIntFromInt64(0);
	}
}

static inline int64_t
ReadRowAsInt64(const TupleDataLayout *layout, uint16_t col_idx, const WindowRowPtr &r, bool &is_null)
{
	if (TupleDataLayoutColumnIsNull(layout, r.row, col_idx))
	{
		is_null = true;
		return 0;
	}
	is_null = false;
	const TdcColumnDesc &col = layout->columns[col_idx];
	switch (col.kind)
	{
		case TdcColumnKind::UINT8:
		{
			uint8_t v;
			std::memcpy(&v, r.row + col.offset, sizeof(v));
			return static_cast<int64_t>(v);
		}
		case TdcColumnKind::INT16:
		{
			int16_t v;
			std::memcpy(&v, r.row + col.offset, sizeof(v));
			return static_cast<int64_t>(v);
		}
		case TdcColumnKind::INT32:
		{
			int32_t v;
			std::memcpy(&v, r.row + col.offset, sizeof(v));
			return static_cast<int64_t>(v);
		}
		case TdcColumnKind::UINT32:
		{
			uint32_t v;
			std::memcpy(&v, r.row + col.offset, sizeof(v));
			return static_cast<int64_t>(v);
		}
		case TdcColumnKind::INT64:
		{
			int64_t v;
			std::memcpy(&v, r.row + col.offset, sizeof(v));
			return v;
		}
		case TdcColumnKind::INT128:
		{
			NumericWideInt v;
			std::memcpy(&v, r.row + col.offset, sizeof(v));
			return static_cast<int64_t>(v);
		}
		case TdcColumnKind::FLOAT32:
		{
			float v;
			std::memcpy(&v, r.row + col.offset, sizeof(v));
			return static_cast<int64_t>(v);
		}
		case TdcColumnKind::FLOAT64:
		{
			double v;
			std::memcpy(&v, r.row + col.offset, sizeof(v));
			return static_cast<int64_t>(v);
		}
		default:
			is_null = true;
			return 0;
	}
}

static inline void
ReadRowAsString(const TupleDataLayout *layout, uint16_t col_idx, const WindowRowPtr &r,
                const char *&out_ptr, uint32_t &out_len, bool &is_null)
{
	if (TupleDataLayoutColumnIsNull(layout, r.row, col_idx))
	{
		is_null = true;
		out_ptr = nullptr;
		out_len = 0;
		return;
	}
	is_null = false;
	const TdcColumnDesc &col = layout->columns[col_idx];
	/*
	 * Resolve through the ref stored in the row, not through a copy of it: an
	 * inline string (up to 8 bytes) lives inside the VecStringRef itself, so a
	 * copy would hand out a pointer into this stack frame.  Callers keep the
	 * pointer around (LAG/LEAD/MIN/MAX store it and read it when the chunk is
	 * emitted), which turned every short string they produced into garbage of
	 * the right length.
	 */
	const TdcStringRef &ref = *reinterpret_cast<const TdcStringRef *>(r.row + col.offset);
	out_ptr = TdcStringRefDataPtr(ref, reinterpret_cast<const char *>(TupleDataCollectionHeapConst(r.tdc)));
	out_len = ref.len;
}

static void
CopyRowValueToOutput(const TupleDataLayout *layout,
                     uint16_t src_col_idx,
                     const WindowRowPtr &src_row,
                     yaap::core::PhysicalType out_phys,
                     bool out_is_decimal,
                     WindowFuncOutputCol &dst,
                     size_t dst_idx)
{
	using yaap::core::PhysicalType;
	const PhysicalType out_bank = yaap::core::CanonicalBankType(out_phys);
	bool is_null = false;
	if (out_bank == PhysicalType::STRING)
	{
		const char *p = nullptr;
		uint32_t len = 0;
		ReadRowAsString(layout, src_col_idx, src_row, p, len, is_null);
		dst.str_vals[dst_idx] = {p, len};
		dst.nulls[dst_idx] = is_null ? 1 : 0;
	}
	else if (out_bank == PhysicalType::FLOAT32 || out_bank == PhysicalType::FLOAT64)
	{
		const double v = ReadRowAsDouble(layout, src_col_idx, src_row, is_null);
		dst.double_vals[dst_idx] = v;
		dst.nulls[dst_idx] = is_null ? 1 : 0;
	}
	else if (out_bank == PhysicalType::INT128 ||
	         (out_bank == PhysicalType::INT64 && out_is_decimal))
	{
		const NumericWideInt v = ReadRowAsWideInt(layout, src_col_idx, src_row, is_null);
		dst.wide_vals[dst_idx] = v;
		dst.nulls[dst_idx] = is_null ? 1 : 0;
	}
	else
	{
		const int64_t v = ReadRowAsInt64(layout, src_col_idx, src_row, is_null);
		dst.int64_vals[dst_idx] = v;
		dst.nulls[dst_idx] = is_null ? 1 : 0;
	}
}

/*
 * SUM / AVG of a frame of DECIMAL values: exact 192-bit signed sum of finite
 * values and, apart from it like PostgreSQL's NumericAggState, how many NaN /
 * +Infinity / -Infinity the frame holds.
 */
struct DecimalFrameSum {
	yaap::core::agg_kernels::DecimalAccum192 sum{};
	int64_t finite = 0;
	int64_t nans = 0;
	int64_t pos_infs = 0;
	int64_t neg_infs = 0;

	bool Empty() const noexcept
	{
		return (finite | nans | pos_infs | neg_infs) == 0;
	}

	bool HasSpecial() const noexcept
	{
		return (nans | pos_infs | neg_infs) != 0;
	}

	void AddFinite(NumericWideInt v) noexcept
	{
		/* WindowFoldDecimalSum already incremented finite. */
		sum.AddWide(v);
	}

	void Combine(const DecimalFrameSum &other) noexcept
	{
		sum.Add(other.sum);
		finite += other.finite;
		nans += other.nans;
		pos_infs += other.pos_infs;
		neg_infs += other.neg_infs;
	}

	/* The PostgreSQL special result of the frame (AVG of a special input is
	 * the same special value). */
	NumericWideInt SumResult() const noexcept
	{
		using yaap::core::agg_kernels::DecimalSumStateOps;
		if ((nans | pos_infs | neg_infs) != 0)
			return DecimalSumStateOps::SpecialResult(
				finite | (nans != 0 ? DecimalSumStateOps::kFlagNaN : 0) |
				(pos_infs != 0 ? DecimalSumStateOps::kFlagPosInf : 0) |
				(neg_infs != 0 ? DecimalSumStateOps::kFlagNegInf : 0));
		NumericWideInt out = WideIntFromInt64(0);
		(void) sum.TryToBank128(out);
		return out;
	}
};

/* The SUM (or, rounded half away from zero at its extra decimals, the AVG) of
 * `cnt` finite DECIMAL values whose 192-bit sum is `acc`. Uses quotient-remainder
 * scaling so large values whose average fits do not overflow before dividing. */
inline NumericWideInt
DecimalFrameAverage(const WindowFuncDesc &wf,
                    const yaap::core::agg_kernels::DecimalAccum192 &acc,
                    int64_t cnt,
                    bool is_avg)
{
	NumericWideInt res = WideIntFromInt64(0);
	bool ok = false;
	if (!is_avg)
	{
		ok = acc.TryToBank128(res);
	}
	else
	{
		int64_t factor = 1;
		for (uint8_t s = 0; s < wf.avg_extra_scale; ++s)
			factor *= 10;
		ok = yaap::core::agg_kernels::DecimalSumStateOps::TryAverage192(
			acc, cnt, factor, true, res);
	}
	if (YAAP_UNLIKELY(!ok))
		YAAP_ERROR_CODE(ERRCODE_NUMERIC_VALUE_OUT_OF_RANGE,
		                "numeric value out of range for 128-bit decimal");
	return res;
}

inline NumericWideInt
DecimalFrameAverage(const WindowFuncDesc &wf, NumericWideInt acc, int64_t cnt, bool is_avg)
{
	return DecimalFrameAverage(
		wf, yaap::core::agg_kernels::DecimalAccum192::FromWide(acc), cnt, is_avg);
}

/* A DECIMAL value of the 128-bit bank stored in the 64-bit bank.  A finite
 * value that would take one of that bank's special codes (see
 * DecimalFitsBank64) is out of range. */
inline int64_t
WindowDecimalTo64(NumericWideInt v)
{
	if (yaap::core::IsDecimalSpecial(v))
	{
		switch (yaap::core::DecimalClassify(v))
		{
			case yaap::core::DecimalSpecial::kNegInf: return yaap::core::kDecimal64NegInfinity;
			case yaap::core::DecimalSpecial::kPosInf: return yaap::core::kDecimal64Infinity;
			default:                                   return yaap::core::kDecimal64NaN;
		}
	}
	if (YAAP_UNLIKELY(!yaap::core::DecimalFitsBank64(v)))
		YAAP_ERROR_CODE(ERRCODE_NUMERIC_VALUE_OUT_OF_RANGE,
		                "numeric value out of range for 64-bit decimal");
	return static_cast<int64_t>(v);
}

/* A DECIMAL result of a window function stored in the 128-bit bank (the same
 * check as above for that bank). */
inline NumericWideInt
WindowDecimal128(NumericWideInt v)
{
	if (YAAP_UNLIKELY(!yaap::core::IsDecimalSpecial(v) && !yaap::core::DecimalFitsBank128(v)))
		YAAP_ERROR_CODE(ERRCODE_NUMERIC_VALUE_OUT_OF_RANGE,
		                "numeric value out of range for 128-bit decimal");
	return v;
}

static inline bool
InRangeInt64(int64_t val,
             const yaap::core::WindowRangeOffset &off,
             int64_t base,
             bool sub,
             bool less) noexcept
{
	const NumericWideInt v = WideIntFromInt64(val);
	const NumericWideInt b = WideIntFromInt64(base);
	const NumericWideInt o = WideIntFromInt64(off.i64_val);
	const NumericWideInt bound = sub ? (b - o) : (b + o);
	return less ? (v <= bound) : (v >= bound);
}

static inline bool
InRangeFloat64(double val,
               const yaap::core::WindowRangeOffset &off,
               double base,
               bool sub,
               bool less) noexcept
{
	if (std::isnan(val))
		return std::isnan(base) ? true : !less;
	if (std::isnan(base))
		return less;
	const double offset = (off.kind == yaap::core::WindowRangeOffsetKind::FLOAT64)
		? off.f64_val
		: static_cast<double>(off.i64_val);
	if (std::isinf(offset) && std::isinf(base) && (sub ? base > 0.0 : base < 0.0))
		return true;
	const double bound = sub ? (base - offset) : (base + offset);
	return less ? (val <= bound) : (val >= bound);
}

static inline bool
InRangeDecimal(NumericWideInt val,
               int8_t val_scale,
               const yaap::core::WindowRangeOffset &off,
               NumericWideInt base,
               bool sub,
               bool less) noexcept
{
	const auto v_cls = yaap::core::DecimalClassify(val);
	const auto b_cls = yaap::core::DecimalClassify(base);
	if (v_cls == yaap::core::DecimalSpecial::kNaN)
		return (b_cls == yaap::core::DecimalSpecial::kNaN) ? true : !less;
	if (b_cls == yaap::core::DecimalSpecial::kNaN)
		return less;

	if (off.inf_sign > 0)
	{
		if (sub ? (b_cls == yaap::core::DecimalSpecial::kPosInf)
		        : (b_cls == yaap::core::DecimalSpecial::kNegInf))
			return true;
		if (sub)
			return less ? (v_cls == yaap::core::DecimalSpecial::kNegInf) : true;
		return less ? true : (v_cls == yaap::core::DecimalSpecial::kPosInf);
	}

	if (v_cls != yaap::core::DecimalSpecial::kNone ||
	    b_cls != yaap::core::DecimalSpecial::kNone)
	{
		return less ? (val <= base) : (val >= base);
	}

	const bool le_cmp = (val <= base);
	const bool ge_cmp = (val >= base);
	if (sub)
	{
		if (!less && ge_cmp)
			return true;
		if (less && !le_cmp)
			return false;
	}
	else
	{
		if (less && le_cmp)
			return true;
		if (!less && !ge_cmp)
			return false;
	}

	const NumericWideInt off_wide = (off.kind == yaap::core::WindowRangeOffsetKind::DECIMAL_WIDE)
		? off.wide_val
		: WideIntFromInt64(off.i64_val);
	const int off_scale = (off.kind == yaap::core::WindowRangeOffsetKind::DECIMAL_WIDE)
		? static_cast<int>(off.decimal_scale)
		: 0;
	const bool want_diff_le = (sub != less);

#if defined(__SIZEOF_INT128__)
	const __uint128_t diff = le_cmp
		? (static_cast<__uint128_t>(base) - static_cast<__uint128_t>(val))
		: (static_cast<__uint128_t>(val) - static_cast<__uint128_t>(base));
	__uint128_t u_off = static_cast<__uint128_t>(off_wide);
	const int vs = static_cast<int>(val_scale);
	if (off_scale == vs)
		return want_diff_le ? (diff <= u_off) : (diff >= u_off);
	if (off_scale < vs)
	{
		const int steps = vs - off_scale;
		const __uint128_t max_u128 = ~static_cast<__uint128_t>(0);
		for (int s = 0; s < steps; ++s)
		{
			if (u_off > max_u128 / 10u)
				return want_diff_le;
			u_off *= 10u;
		}
		return want_diff_le ? (diff <= u_off) : (diff >= u_off);
	}
	const int steps = off_scale - vs;
	__uint128_t pow10 = 1;
	for (int s = 0; s < steps; ++s)
	{
		if (pow10 > (~static_cast<__uint128_t>(0)) / 10u)
			return want_diff_le ? (diff == 0) : false;
		pow10 *= 10u;
	}
	const __uint128_t q = u_off / pow10;
	const __uint128_t r = u_off % pow10;
	if (r == 0)
		return want_diff_le ? (diff <= q) : (diff >= q);
	return want_diff_le ? (diff <= q) : (diff > q);
#else
	const NumericWideInt diff = le_cmp ? (base - val) : (val - base);
	NumericWideInt u_off = off_wide;
	const int vs = static_cast<int>(val_scale);
	if (off_scale == vs)
		return want_diff_le ? (diff <= u_off) : (diff >= u_off);
	if (off_scale < vs)
	{
		for (int s = 0; s < vs - off_scale; ++s)
			u_off *= WideIntFromInt64(10);
		return want_diff_le ? (diff <= u_off) : (diff >= u_off);
	}
	return want_diff_le ? (diff <= u_off) : (diff >= u_off);
#endif
}

static inline bool
WindowRowInRange(const TupleDataLayout *layout,
                 const WindowFuncDesc &wf,
                 uint16_t ord_col_idx,
                 const WindowRowPtr &val_row,
                 const WindowRowPtr &base_row,
                 const yaap::core::WindowRangeOffset &off,
                 bool sub,
                 bool less)
{
	bool val_null = false;
	bool base_null = false;
	switch (off.kind)
	{
		case yaap::core::WindowRangeOffsetKind::INT64:
		{
			if (wf.order_key_is_decimal != 0)
			{
				const NumericWideInt v = ReadRowAsWideInt(layout, ord_col_idx, val_row, val_null);
				const NumericWideInt b = ReadRowAsWideInt(layout, ord_col_idx, base_row, base_null);
				return InRangeDecimal(v, wf.order_key_scale, off, b, sub, less);
			}
			const int64_t v = ReadRowAsInt64(layout, ord_col_idx, val_row, val_null);
			const int64_t b = ReadRowAsInt64(layout, ord_col_idx, base_row, base_null);
			return InRangeInt64(v, off, b, sub, less);
		}
		case yaap::core::WindowRangeOffsetKind::DECIMAL_WIDE:
		{
			const NumericWideInt v = ReadRowAsWideInt(layout, ord_col_idx, val_row, val_null);
			const NumericWideInt b = ReadRowAsWideInt(layout, ord_col_idx, base_row, base_null);
			return InRangeDecimal(v, wf.order_key_scale, off, b, sub, less);
		}
		case yaap::core::WindowRangeOffsetKind::FLOAT64:
		{
			const double v = ReadRowAsDouble(layout, ord_col_idx, val_row, val_null);
			const double b = ReadRowAsDouble(layout, ord_col_idx, base_row, base_null);
			return InRangeFloat64(v, off, b, sub, less);
		}
		case yaap::core::WindowRangeOffsetKind::INTERVAL:
		{
			const int64_t v = ReadRowAsInt64(layout, ord_col_idx, val_row, val_null);
			const int64_t b = ReadRowAsInt64(layout, ord_col_idx, base_row, base_null);
			return yaap::postgres::PgEdgeCodec::WindowKeyInRangeInterval(
				wf.order_key_type_oid, v, b, off.interval_bytes, sub, less);
		}
		default:
			return false;
	}
}

/* One input row of a SUM / AVG over DECIMAL: false when it was a special value
 * (kept in `special`, not in the finite accumulator). */
inline bool
WindowFoldDecimalSum(DecimalFrameSum &special, NumericWideInt v) noexcept
{
	switch (yaap::core::DecimalClassify(v))
	{
		case yaap::core::DecimalSpecial::kNone:  ++special.finite; return true;
		case yaap::core::DecimalSpecial::kNaN:   ++special.nans; return false;
		case yaap::core::DecimalSpecial::kPosInf: ++special.pos_infs; return false;
		default:                                 ++special.neg_infs; return false;
	}
}

struct WindowPeerGroup {
	size_t start;
	size_t end;
};

struct WindowRunPeerInfo {
	PgVector<WindowPeerGroup> groups;
	PgVector<uint32_t>        row_to_group;
};

static void
BuildRunPeerInfo(const TupleDataLayout *layout,
                 const SortKeyDesc *order_keys,
                 uint16_t n_order_keys,
                 const PgVector<WindowRowPtr> &rows,
                 size_t run_start,
                 size_t run_end,
                 WindowRunPeerInfo &out)
{
	out.groups.clear();
	out.row_to_group.clear();
	const size_t run_len = run_end - run_start;
	if (run_len == 0)
		return;
	out.row_to_group.resize(run_len, 0);
	if (n_order_keys == 0)
	{
		out.groups.push_back(WindowPeerGroup{run_start, run_end});
		return;
	}
	size_t pg = run_start;
	while (pg < run_end)
	{
		size_t pg_end = pg + 1;
		while (pg_end < run_end &&
			   SameOrderKeys(layout, order_keys, n_order_keys, rows[pg], rows[pg_end]))
			++pg_end;
		const uint32_t gid = static_cast<uint32_t>(out.groups.size());
		out.groups.push_back(WindowPeerGroup{pg, pg_end});
		for (size_t k = pg; k < pg_end; ++k)
			out.row_to_group[k - run_start] = gid;
		pg = pg_end;
	}
}

struct FrameSlice {
	size_t lo;
	size_t hi;
};

static inline uint8_t
BuildFrameSlices(size_t f_lo,
                 size_t f_hi,
                 size_t cur_row,
                 WindowFrameExcludeDesc excl,
                 const WindowRunPeerInfo *peer_info,
                 size_t run_start,
                 FrameSlice slices[3]) noexcept
{
	if (f_lo >= f_hi)
		return 0;
	if (excl == WindowFrameExcludeDesc::NO_OTHERS)
	{
		slices[0] = FrameSlice{f_lo, f_hi};
		return 1;
	}
	uint8_t n = 0;
	auto push = [&](size_t a, size_t b) {
		if (a < b)
			slices[n++] = FrameSlice{a, b};
	};
	if (excl == WindowFrameExcludeDesc::CURRENT_ROW)
	{
		if (cur_row < f_lo || cur_row >= f_hi)
		{
			push(f_lo, f_hi);
			return n;
		}
		push(f_lo, cur_row);
		push(cur_row + 1, f_hi);
		return n;
	}
	Assert(peer_info != nullptr);
	const WindowPeerGroup &pg = peer_info->groups[peer_info->row_to_group[cur_row - run_start]];
	if (excl == WindowFrameExcludeDesc::GROUP)
	{
		push(f_lo, std::min(f_hi, pg.start));
		push(std::max(f_lo, pg.end), f_hi);
		return n;
	}
	/* EXCLUDE TIES: exclude [pg.start, cur_row) and (cur_row, pg.end), keeping cur_row if in frame. */
	push(f_lo, std::min(f_hi, pg.start));
	if (f_lo <= cur_row && cur_row < f_hi)
		push(cur_row, cur_row + 1);
	push(std::max(f_lo, pg.end), f_hi);
	return n;
}

/*
 * Sliding-window acceleration structures for EvaluateWindowFuncOnRun:
 *  - WindowPrefixCount: O(N) build, O(1) query per slice (COUNT with FILTER / NULLs).
 *  - WindowPrefixIntSum: O(N) build, O(1) query per slice (exact integer SUM / AVG).
 *  - WindowDecimalSumSegTree: O(N) build, O(log N) query per slice (exact 192-bit DECIMAL SUM / AVG + NaN/Inf).
 *  - WindowFloatSegTree: O(N) build, O(log N) query per slice (FLOAT32/FLOAT64 SUM / AVG with overflow tracking).
 *  - WindowMinMaxSegTree: O(N) build, O(log N) query per slice (MIN/MAX across EXCLUDE / arbitrary slices).
 *  - WindowMonotonicDeque: O(N) amortized sliding MIN/MAX for monotonic NO_OTHERS frames.
 * All structures use PgVector (CurrentMemoryContext) with zero raw new/malloc.
 */
struct WindowPrefixCount {
	size_t run_start = 0;
	PgVector<int64_t> prefix;

	void Reset() noexcept { prefix.clear(); }
	bool Ready() const noexcept { return !prefix.empty(); }

	template <typename FilterFn>
	void Build(const TupleDataLayout *layout,
	           const WindowFuncDesc &wf,
	           const PgVector<WindowRowPtr> &rows,
	           size_t start,
	           size_t end,
	           FilterFn &&row_passes_filter)
	{
		run_start = start;
		const size_t n = end - start;
		prefix.assign(n + 1, 0);
		int64_t acc = 0;
		for (size_t i = 0; i < n; ++i)
		{
			const uint8_t *row = rows[start + i].row;
			if (row_passes_filter(row) &&
			    (wf.arg_col_idx == UINT16_MAX ||
			     !TupleDataLayoutColumnIsNull(layout, row, wf.arg_col_idx)))
				++acc;
			prefix[i + 1] = acc;
		}
	}

	int64_t Query(size_t lo, size_t hi) const noexcept
	{
		if (lo >= hi)
			return 0;
		return prefix[hi - run_start] - prefix[lo - run_start];
	}
};

struct WindowPrefixIntSum {
	size_t run_start = 0;
	PgVector<NumericWideInt> prefix_sum;
	PgVector<int64_t> prefix_cnt;

	void Reset() noexcept
	{
		prefix_sum.clear();
		prefix_cnt.clear();
	}
	bool Ready() const noexcept { return !prefix_cnt.empty(); }

	template <typename FilterFn>
	void Build(const TupleDataLayout *layout,
	           const WindowFuncDesc &wf,
	           const PgVector<WindowRowPtr> &rows,
	           size_t start,
	           size_t end,
	           FilterFn &&row_passes_filter)
	{
		run_start = start;
		const size_t n = end - start;
		prefix_sum.assign(n + 1, WideIntFromInt64(0));
		prefix_cnt.assign(n + 1, 0);
		NumericWideInt sum = WideIntFromInt64(0);
		int64_t cnt = 0;
		for (size_t i = 0; i < n; ++i)
		{
			const WindowRowPtr &r = rows[start + i];
			if (row_passes_filter(r.row))
			{
				bool is_null = false;
				const NumericWideInt v = ReadRowAsWideInt(layout, wf.arg_col_idx, r, is_null);
				if (!is_null)
				{
					sum += v;
					++cnt;
				}
			}
			prefix_sum[i + 1] = sum;
			prefix_cnt[i + 1] = cnt;
		}
	}

	void QuerySlice(size_t lo, size_t hi, NumericWideInt &sum, int64_t &cnt) const noexcept
	{
		if (lo >= hi)
			return;
		const size_t l = lo - run_start;
		const size_t r = hi - run_start;
		sum += prefix_sum[r] - prefix_sum[l];
		cnt += prefix_cnt[r] - prefix_cnt[l];
	}
};

struct WindowDecimalSumSegTree {
	size_t run_start = 0;
	size_t n = 0;
	PgVector<DecimalFrameSum> tree;

	void Reset() noexcept { n = 0; }
	bool Ready() const noexcept { return n > 0; }

	template <typename FilterFn>
	void Build(const TupleDataLayout *layout,
	           const WindowFuncDesc &wf,
	           const PgVector<WindowRowPtr> &rows,
	           size_t start,
	           size_t end,
	           FilterFn &&row_passes_filter)
	{
		run_start = start;
		n = end - start;
		tree.assign(2 * n, DecimalFrameSum{});
		for (size_t i = 0; i < n; ++i)
		{
			const WindowRowPtr &r = rows[start + i];
			if (!row_passes_filter(r.row))
				continue;
			bool is_null = false;
			const NumericWideInt v = ReadRowAsWideInt(layout, wf.arg_col_idx, r, is_null);
			if (is_null)
				continue;
			DecimalFrameSum &leaf = tree[n + i];
			if (WindowFoldDecimalSum(leaf, v))
				leaf.AddFinite(v);
		}
		for (size_t i = n; --i > 0;)
		{
			tree[i] = tree[i << 1];
			tree[i].Combine(tree[(i << 1) | 1]);
		}
	}

	void QuerySlice(size_t lo, size_t hi, DecimalFrameSum &acc) const noexcept
	{
		if (lo >= hi)
			return;
		size_t a = (lo - run_start) + n;
		size_t b = (hi - run_start) + n;
		while (a < b)
		{
			if (a & 1)
				acc.Combine(tree[a++]);
			if (b & 1)
				acc.Combine(tree[--b]);
			a >>= 1;
			b >>= 1;
		}
	}
};

struct WindowFloatNode {
	int64_t cnt = 0;
	double sum = 0.0;
	double sxx = 0.0;
	float sum_f32 = 0.0f;
	bool overflow = false;
};

struct WindowFloatSegTree {
	size_t run_start = 0;
	size_t n = 0;
	bool is_f32_sum = false;
	bool is_avg = false;
	PgVector<WindowFloatNode> tree;

	void Reset() noexcept { n = 0; }
	bool Ready() const noexcept { return n > 0; }

	WindowFloatNode Combine(const WindowFloatNode &a, const WindowFloatNode &b) const noexcept
	{
		if (a.cnt == 0)
			return b;
		if (b.cnt == 0)
			return a;
		WindowFloatNode res{};
		res.cnt = a.cnt + b.cnt;
		res.overflow = a.overflow || b.overflow;
		if (is_f32_sum)
		{
			const float next = a.sum_f32 + b.sum_f32;
			if (YAAP_UNLIKELY(std::isinf(next) && !std::isinf(a.sum_f32) && !std::isinf(b.sum_f32)))
				res.overflow = true;
			res.sum_f32 = next;
			return res;
		}
		const double next = a.sum + b.sum;
		if (YAAP_UNLIKELY(std::isinf(next) && !std::isinf(a.sum) && !std::isinf(b.sum)))
			res.overflow = true;
		res.sum = next;
		if (is_avg)
		{
			const double na = static_cast<double>(a.cnt);
			const double nb = static_cast<double>(b.cnt);
			const double nt = static_cast<double>(res.cnt);
			if (std::isnan(a.sxx) || std::isnan(b.sxx) || std::isinf(a.sum) || std::isinf(b.sum))
			{
				res.sxx = static_cast<double>(NAN);
			}
			else
			{
				const double delta = (b.sum / nb) - (a.sum / na);
				const double sxx = a.sxx + b.sxx + (delta * delta) * ((na * nb) / nt);
				if (YAAP_UNLIKELY(std::isinf(next) || std::isinf(sxx)))
				{
					if (!std::isinf(a.sum) && !std::isinf(b.sum))
						res.overflow = true;
					res.sxx = static_cast<double>(NAN);
				}
				else
				{
					res.sxx = sxx;
				}
			}
		}
		return res;
	}

	template <typename FilterFn>
	void Build(const TupleDataLayout *layout,
	           const WindowFuncDesc &wf,
	           bool f32_sum,
	           bool avg,
	           const PgVector<WindowRowPtr> &rows,
	           size_t start,
	           size_t end,
	           FilterFn &&row_passes_filter)
	{
		run_start = start;
		n = end - start;
		is_f32_sum = f32_sum;
		is_avg = avg;
		tree.assign(2 * n, WindowFloatNode{});
		for (size_t i = 0; i < n; ++i)
		{
			const WindowRowPtr &r = rows[start + i];
			if (!row_passes_filter(r.row))
				continue;
			bool is_null = false;
			const double v = ReadRowAsDouble(layout, wf.arg_col_idx, r, is_null);
			if (is_null)
				continue;
			WindowFloatNode &leaf = tree[n + i];
			leaf.cnt = 1;
			if (is_f32_sum)
			{
				leaf.sum_f32 = static_cast<float>(v);
			}
			else
			{
				leaf.sum = v;
				if (is_avg)
					leaf.sxx = (std::isnan(v) || std::isinf(v)) ? static_cast<double>(NAN) : 0.0;
			}
		}
		for (size_t i = n; --i > 0;)
			tree[i] = Combine(tree[i << 1], tree[(i << 1) | 1]);
	}

	WindowFloatNode QuerySlice(size_t lo, size_t hi) const noexcept
	{
		WindowFloatNode res_l{};
		WindowFloatNode res_r{};
		if (lo >= hi)
			return res_l;
		size_t a = (lo - run_start) + n;
		size_t b = (hi - run_start) + n;
		while (a < b)
		{
			if (a & 1)
				res_l = Combine(res_l, tree[a++]);
			if (b & 1)
				res_r = Combine(tree[--b], res_r);
			a >>= 1;
			b >>= 1;
		}
		return Combine(res_l, res_r);
	}
};

struct WindowMinMaxSegTree {
	static constexpr size_t kEmpty = SIZE_MAX;

	size_t run_start = 0;
	size_t n = 0;
	PgVector<size_t> tree;

	void Reset() noexcept { n = 0; }
	bool Ready() const noexcept { return n > 0; }

	template <typename FilterFn, typename BetterFn>
	void Build(const TupleDataLayout *layout,
	           const WindowFuncDesc &wf,
	           const PgVector<WindowRowPtr> &rows,
	           size_t start,
	           size_t end,
	           FilterFn &&row_passes_filter,
	           BetterFn &&is_strictly_better)
	{
		run_start = start;
		n = end - start;
		tree.assign(2 * n, kEmpty);
		for (size_t i = 0; i < n; ++i)
		{
			const size_t k = start + i;
			if (!row_passes_filter(rows[k].row))
				continue;
			if (TupleDataLayoutColumnIsNull(layout, rows[k].row, wf.arg_col_idx))
				continue;
			tree[n + i] = k;
		}
		for (size_t i = n; --i > 0;)
		{
			const size_t l = tree[i << 1];
			const size_t r = tree[(i << 1) | 1];
			if (l == kEmpty)
				tree[i] = r;
			else if (r == kEmpty)
				tree[i] = l;
			else
				tree[i] = is_strictly_better(r, l) ? r : l;
		}
	}

	template <typename BetterFn>
	size_t QuerySlice(size_t lo, size_t hi, BetterFn &&is_strictly_better) const
	{
		if (lo >= hi)
			return kEmpty;
		size_t best = kEmpty;
		auto merge = [&](size_t cand) {
			if (cand == kEmpty)
				return;
			if (best == kEmpty || is_strictly_better(cand, best))
				best = cand;
		};
		size_t a = (lo - run_start) + n;
		size_t b = (hi - run_start) + n;
		while (a < b)
		{
			if (a & 1)
				merge(tree[a++]);
			if (b & 1)
				merge(tree[--b]);
			a >>= 1;
			b >>= 1;
		}
		return best;
	}
};

struct WindowMonotonicDeque {
	static constexpr size_t kEmpty = SIZE_MAX;

	bool enabled = false;
	size_t head = 0;
	size_t pushed_up_to = 0;
	size_t last_f_lo = 0;
	size_t last_f_hi = 0;
	PgVector<size_t> dq;

	void Reset() noexcept
	{
		enabled = false;
		head = 0;
		dq.clear();
	}

	void Init(size_t run_start) noexcept
	{
		enabled = true;
		head = 0;
		pushed_up_to = run_start;
		last_f_lo = run_start;
		last_f_hi = run_start;
		dq.clear();
	}

	template <typename FilterFn, typename BetterOrEqualFn>
	size_t Query(size_t f_lo,
	             size_t f_hi,
	             const TupleDataLayout *layout,
	             const WindowFuncDesc &wf,
	             const PgVector<WindowRowPtr> &rows,
	             FilterFn &&row_passes_filter,
	             BetterOrEqualFn &&is_better_or_equal)
	{
		if (f_lo >= f_hi)
			return kEmpty;
		if (f_lo < last_f_lo || f_hi < last_f_hi)
		{
			dq.clear();
			head = 0;
			pushed_up_to = f_lo;
		}
		last_f_lo = f_lo;
		last_f_hi = f_hi;

		if (pushed_up_to < f_lo)
		{
			dq.clear();
			head = 0;
			pushed_up_to = f_lo;
		}
		while (pushed_up_to < f_hi)
		{
			const size_t k = pushed_up_to++;
			if (!row_passes_filter(rows[k].row))
				continue;
			if (TupleDataLayoutColumnIsNull(layout, rows[k].row, wf.arg_col_idx))
				continue;
			while (dq.size() > head && is_better_or_equal(k, dq.back()))
				dq.pop_back();
			dq.push_back(k);
		}
		while (head < dq.size() && dq[head] < f_lo)
			++head;
		if (head >= 4096 && head * 2 >= dq.size())
		{
			const size_t rem = dq.size() - head;
			if (rem > 0)
				std::memmove(dq.data(), dq.data() + head, rem * sizeof(size_t));
			dq.resize(rem);
			head = 0;
		}
		return (head < dq.size()) ? dq[head] : kEmpty;
	}
};

/* Reusable per-partition scratch container so multi-group PARTITION BY runs
 * retain PgVector capacities across peer runs without per-run palloc/pfree. */
struct WindowAccelScratch {
	WindowPrefixCount       prefix_cnt;
	WindowPrefixIntSum      prefix_int;
	WindowDecimalSumSegTree dec_seg;
	WindowFloatSegTree      flt_seg;
	WindowMinMaxSegTree     minmax_seg;
	WindowMonotonicDeque    minmax_deque;

	void ResetForFuncRun() noexcept
	{
		prefix_cnt.Reset();
		prefix_int.Reset();
		dec_seg.Reset();
		flt_seg.Reset();
		minmax_seg.Reset();
		minmax_deque.Reset();
	}
};

static void
EvaluateWindowFuncOnRun(const TupleDataLayout *layout,
                        const SortKeyDesc *order_keys,
                        uint16_t n_order_keys,
                        const WindowFuncDesc &wf,
                        const PgVector<WindowRowPtr> &rows,
                        size_t run_start,
                        size_t run_end,
                        const WindowRunPeerInfo *peer_info,
                        WindowAccelScratch &accel,
                        WindowFuncOutputCol &out)
{
	const size_t run_len = run_end - run_start;
	if (run_len == 0)
		return;

	switch (wf.kind)
	{
		case WindowFuncKind::ROW_NUMBER:
		{
			for (size_t i = run_start; i < run_end; ++i)
			{
				out.int64_vals[i] = static_cast<int64_t>(i - run_start + 1);
				out.nulls[i] = 0;
			}
			return;
		}
		case WindowFuncKind::RANK:
		{
			size_t peer_start = run_start;
			for (size_t i = run_start; i < run_end; ++i)
			{
				if (i > run_start &&
					!SameOrderKeys(layout, order_keys, n_order_keys, rows[i - 1], rows[i]))
					peer_start = i;
				out.int64_vals[i] = static_cast<int64_t>(peer_start - run_start + 1);
				out.nulls[i] = 0;
			}
			return;
		}
		case WindowFuncKind::DENSE_RANK:
		{
			int64_t dr = 1;
			for (size_t i = run_start; i < run_end; ++i)
			{
				if (i > run_start &&
					!SameOrderKeys(layout, order_keys, n_order_keys, rows[i - 1], rows[i]))
					++dr;
				out.int64_vals[i] = dr;
				out.nulls[i] = 0;
			}
			return;
		}
		case WindowFuncKind::LAG:
		case WindowFuncKind::LEAD:
		{
			const int64_t step = (wf.kind == WindowFuncKind::LAG) ? -wf.lag_offset : wf.lag_offset;
			for (size_t i = run_start; i < run_end; ++i)
			{
				const int64_t target = static_cast<int64_t>(i) + step;
				if (target >= static_cast<int64_t>(run_start) && target < static_cast<int64_t>(run_end))
				{
					CopyRowValueToOutput(layout, wf.arg_col_idx, rows[static_cast<size_t>(target)],
						wf.out_storage_phys, wf.out_is_decimal != 0, out, i);
				}
				else if (wf.default_col_idx != UINT16_MAX)
				{
					CopyRowValueToOutput(layout, wf.default_col_idx, rows[i],
						wf.out_storage_phys, wf.out_is_decimal != 0, out, i);
				}
				else
				{
					out.nulls[i] = 1;
				}
			}
			return;
		}
		case WindowFuncKind::NTILE:
		{
			int64_t ntile = 0;
			int64_t rows_per_bucket = 0;
			int64_t boundary = 0;
			int64_t remainder = 0;
			const int64_t total = static_cast<int64_t>(run_len);
			for (size_t i = run_start; i < run_end; ++i)
			{
				if (ntile == 0)
				{
					bool is_null = false;
					const int64_t nbuckets = ReadRowAsInt64(layout, wf.arg_col_idx, rows[i], is_null);
					if (is_null)
					{
						out.nulls[i] = 1;
						continue;
					}
					if (nbuckets <= 0)
						YAAP_ERROR_CODE(ERRCODE_INVALID_ARGUMENT_FOR_NTILE,
						                "argument of ntile must be greater than zero");
					ntile = 1;
					rows_per_bucket = 0;
					boundary = total / nbuckets;
					if (boundary <= 0)
					{
						boundary = 1;
					}
					else
					{
						remainder = total % nbuckets;
						if (remainder != 0)
							boundary++;
					}
				}
				rows_per_bucket++;
				if (boundary < rows_per_bucket)
				{
					if (remainder != 0 && ntile == remainder)
					{
						remainder = 0;
						boundary -= 1;
					}
					ntile += 1;
					rows_per_bucket = 1;
				}
				out.int64_vals[i] = ntile;
				out.nulls[i] = 0;
			}
			return;
		}
		case WindowFuncKind::PERCENT_RANK:
		{
			if (run_len <= 1)
			{
				for (size_t i = run_start; i < run_end; ++i)
				{
					out.double_vals[i] = 0.0;
					out.nulls[i] = 0;
				}
				return;
			}
			Assert(peer_info != nullptr);
			const double denom = static_cast<double>(run_len - 1);
			for (const WindowPeerGroup &pg : peer_info->groups)
			{
				const double val = static_cast<double>(pg.start - run_start) / denom;
				for (size_t i = pg.start; i < pg.end; ++i)
				{
					out.double_vals[i] = val;
					out.nulls[i] = 0;
				}
			}
			return;
		}
		case WindowFuncKind::CUME_DIST:
		{
			Assert(peer_info != nullptr);
			const double denom = static_cast<double>(run_len);
			for (const WindowPeerGroup &pg : peer_info->groups)
			{
				const double val = static_cast<double>(pg.end - run_start) / denom;
				for (size_t i = pg.start; i < pg.end; ++i)
				{
					out.double_vals[i] = val;
					out.nulls[i] = 0;
				}
			}
			return;
		}
		default:
			break;
	}

	/* Frame-based window functions: SUM, COUNT, AVG, MIN, MAX, FIRST_VALUE, LAST_VALUE, NTH_VALUE */
	const bool is_value_func =
		(wf.kind == WindowFuncKind::FIRST_VALUE ||
		 wf.kind == WindowFuncKind::LAST_VALUE ||
		 wf.kind == WindowFuncKind::NTH_VALUE);
	const bool can_copy_peer =
		(wf.frame_exclude == WindowFrameExcludeDesc::NO_OTHERS &&
		 wf.kind != WindowFuncKind::NTH_VALUE);

	const auto out_bank = yaap::core::CanonicalBankType(wf.out_storage_phys);
	const bool is_double_out =
		(out_bank == yaap::core::PhysicalType::FLOAT32 || out_bank == yaap::core::PhysicalType::FLOAT64);
	const bool is_string_out = (out_bank == yaap::core::PhysicalType::STRING);
	const bool is_numeric_out =
		(out_bank == yaap::core::PhysicalType::INT128 ||
		 (out_bank == yaap::core::PhysicalType::INT64 && wf.out_is_decimal != 0));
	const bool is_decimal_sum = is_numeric_out &&
								(wf.kind == WindowFuncKind::SUM || wf.kind == WindowFuncKind::AVG);

	auto row_passes_filter = [&](const uint8_t *row) noexcept -> bool {
		if (wf.filter_col_idx == UINT16_MAX)
			return true;
		if (TupleDataLayoutColumnIsNull(layout, row, wf.filter_col_idx))
			return false;
		const TdcColumnDesc &fc = layout->columns[wf.filter_col_idx];
		uint8_t b = 0;
		std::memcpy(&b, row + fc.offset, sizeof(b));
		return b != 0;
	};

	auto compare_minmax_rows = [&](size_t a, size_t b) -> int {
		if (is_string_out)
			return CompareTdcColumn(layout, wf.arg_col_idx, rows[a], rows[b], true, false, wf.arg_collation_oid);
		if (is_double_out)
		{
			bool na = false;
			bool nb = false;
			const double va = ReadRowAsDouble(layout, wf.arg_col_idx, rows[a], na);
			const double vb = ReadRowAsDouble(layout, wf.arg_col_idx, rows[b], nb);
			return ::yaap::core::kernels::CompareDoublePg(va, vb);
		}
		bool na = false;
		bool nb = false;
		const NumericWideInt va = ReadRowAsWideInt(layout, wf.arg_col_idx, rows[a], na);
		const NumericWideInt vb = ReadRowAsWideInt(layout, wf.arg_col_idx, rows[b], nb);
		return (va < vb) ? -1 : (va > vb ? 1 : 0);
	};
	auto is_strictly_better = [&](size_t cand, size_t cur) -> bool {
		const int cmp = compare_minmax_rows(cand, cur);
		return (wf.kind == WindowFuncKind::MIN) ? (cmp < 0) : (cmp > 0);
	};
	auto is_better_or_equal = [&](size_t cand, size_t cur) -> bool {
		const int cmp = compare_minmax_rows(cand, cur);
		return (wf.kind == WindowFuncKind::MIN) ? (cmp <= 0) : (cmp >= 0);
	};

	/* Lazily built after Fast Path 1 & 2 return; reuse caller-owned PgVector buffers across runs. */
	accel.ResetForFuncRun();
	auto &prefix_cnt_accel   = accel.prefix_cnt;
	auto &prefix_int_accel   = accel.prefix_int;
	auto &dec_seg_accel      = accel.dec_seg;
	auto &flt_seg_accel      = accel.flt_seg;
	auto &minmax_seg_accel   = accel.minmax_seg;
	auto &minmax_deque_accel = accel.minmax_deque;

	auto eval_range = [&](size_t f_lo, size_t f_hi, size_t dst_idx) {
		if (wf.kind == WindowFuncKind::NTH_VALUE)
		{
			bool n_is_null = false;
			const int64_t nth = ReadRowAsInt64(layout, wf.arg2_col_idx, rows[dst_idx], n_is_null);
			if (n_is_null)
			{
				out.nulls[dst_idx] = 1;
				return;
			}
			if (nth <= 0)
				YAAP_ERROR_CODE(ERRCODE_INVALID_ARGUMENT_FOR_NTH_VALUE,
				                "argument of nth_value must be greater than zero");
			FrameSlice slices[3];
			const uint8_t ns = BuildFrameSlices(f_lo, f_hi, dst_idx, wf.frame_exclude, peer_info, run_start, slices);
			size_t rem = static_cast<size_t>(nth - 1);
			for (uint8_t s = 0; s < ns; ++s)
			{
				const size_t slen = slices[s].hi - slices[s].lo;
				if (rem < slen)
				{
					CopyRowValueToOutput(layout, wf.arg_col_idx, rows[slices[s].lo + rem],
						wf.out_storage_phys, wf.out_is_decimal != 0, out, dst_idx);
					return;
				}
				rem -= slen;
			}
			out.nulls[dst_idx] = 1;
			return;
		}
		FrameSlice slices[3];
		const uint8_t ns = BuildFrameSlices(f_lo, f_hi, dst_idx, wf.frame_exclude, peer_info, run_start, slices);
		if (wf.kind == WindowFuncKind::FIRST_VALUE)
		{
			if (ns == 0)
				out.nulls[dst_idx] = 1;
			else
				CopyRowValueToOutput(layout, wf.arg_col_idx, rows[slices[0].lo],
					wf.out_storage_phys, wf.out_is_decimal != 0, out, dst_idx);
			return;
		}
		if (wf.kind == WindowFuncKind::LAST_VALUE)
		{
			if (ns == 0)
				out.nulls[dst_idx] = 1;
			else
				CopyRowValueToOutput(layout, wf.arg_col_idx, rows[slices[ns - 1].hi - 1],
					wf.out_storage_phys, wf.out_is_decimal != 0, out, dst_idx);
			return;
		}
		if (ns == 0)
		{
			if (wf.kind == WindowFuncKind::COUNT)
			{
				out.int64_vals[dst_idx] = 0;
				out.nulls[dst_idx] = 0;
			}
			else
			{
				out.nulls[dst_idx] = 1;
			}
			return;
		}
		if (wf.kind == WindowFuncKind::COUNT)
		{
			int64_t cnt = 0;
			if (wf.arg_col_idx == UINT16_MAX && wf.filter_col_idx == UINT16_MAX)
			{
				for (uint8_t s = 0; s < ns; ++s)
					cnt += static_cast<int64_t>(slices[s].hi - slices[s].lo);
			}
			else if (prefix_cnt_accel.Ready())
			{
				for (uint8_t s = 0; s < ns; ++s)
					cnt += prefix_cnt_accel.Query(slices[s].lo, slices[s].hi);
			}
			else
			{
				for (uint8_t s = 0; s < ns; ++s)
				{
					for (size_t k = slices[s].lo; k < slices[s].hi; ++k)
					{
						if (!row_passes_filter(rows[k].row))
							continue;
						if (wf.arg_col_idx == UINT16_MAX ||
							!TupleDataLayoutColumnIsNull(layout, rows[k].row, wf.arg_col_idx))
							++cnt;
					}
				}
			}
			out.int64_vals[dst_idx] = cnt;
			out.nulls[dst_idx] = 0;
			return;
		}
		if (wf.kind == WindowFuncKind::MIN || wf.kind == WindowFuncKind::MAX)
		{
			if (minmax_deque_accel.enabled)
			{
				const size_t best_idx = minmax_deque_accel.Query(
					f_lo, f_hi, layout, wf, rows, row_passes_filter, is_better_or_equal);
				if (best_idx == WindowMonotonicDeque::kEmpty)
					out.nulls[dst_idx] = 1;
				else
					CopyRowValueToOutput(layout, wf.arg_col_idx, rows[best_idx],
						wf.out_storage_phys, wf.out_is_decimal != 0, out, dst_idx);
				return;
			}
			if (minmax_seg_accel.Ready())
			{
				size_t best_idx = WindowMinMaxSegTree::kEmpty;
				for (uint8_t s = 0; s < ns; ++s)
				{
					const size_t cand = minmax_seg_accel.QuerySlice(slices[s].lo, slices[s].hi, is_strictly_better);
					if (cand != WindowMinMaxSegTree::kEmpty &&
					    (best_idx == WindowMinMaxSegTree::kEmpty || is_strictly_better(cand, best_idx)))
						best_idx = cand;
				}
				if (best_idx == WindowMinMaxSegTree::kEmpty)
					out.nulls[dst_idx] = 1;
				else
					CopyRowValueToOutput(layout, wf.arg_col_idx, rows[best_idx],
						wf.out_storage_phys, wf.out_is_decimal != 0, out, dst_idx);
				return;
			}
		}
		if (is_string_out && (wf.kind == WindowFuncKind::MIN || wf.kind == WindowFuncKind::MAX))
		{
			bool found = false;
			size_t best_idx = 0;
			for (uint8_t s = 0; s < ns; ++s)
			{
				for (size_t k = slices[s].lo; k < slices[s].hi; ++k)
				{
					if (!row_passes_filter(rows[k].row))
						continue;
					if (TupleDataLayoutColumnIsNull(layout, rows[k].row, wf.arg_col_idx))
						continue;
					if (!found)
					{
						best_idx = k;
						found = true;
					}
					else
					{
						const int cmp = CompareTdcColumn(layout, wf.arg_col_idx, rows[k], rows[best_idx], true, false,
							wf.arg_collation_oid);
						if ((wf.kind == WindowFuncKind::MIN && cmp < 0) ||
							(wf.kind == WindowFuncKind::MAX && cmp > 0))
							best_idx = k;
					}
				}
			}
			if (!found)
			{
				out.nulls[dst_idx] = 1;
			}
			else
			{
				CopyRowValueToOutput(layout, wf.arg_col_idx, rows[best_idx],
					wf.out_storage_phys, wf.out_is_decimal != 0, out, dst_idx);
			}
			return;
		}
		if (is_double_out)
		{
			auto throw_float_ovf = []() {
				YAAP_ERROR_CODE(ERRCODE_NUMERIC_VALUE_OUT_OF_RANGE,
				                "value out of range: overflow");
			};
			const bool is_f32_sum =
				(wf.kind == WindowFuncKind::SUM &&
				 out_bank == yaap::core::PhysicalType::FLOAT32);
			if (flt_seg_accel.Ready())
			{
				size_t total_rows = 0;
				for (uint8_t s = 0; s < ns; ++s)
					total_rows += (slices[s].hi - slices[s].lo);
				if (total_rows >= 64)
				{
					WindowFloatNode acc{};
					for (uint8_t s = 0; s < ns; ++s)
						acc = flt_seg_accel.Combine(acc, flt_seg_accel.QuerySlice(slices[s].lo, slices[s].hi));
					if (YAAP_UNLIKELY(acc.overflow))
						throw_float_ovf();
					if (acc.cnt == 0)
						out.nulls[dst_idx] = 1;
					else
					{
						if (is_f32_sum)
							out.double_vals[dst_idx] = static_cast<double>(acc.sum_f32);
						else if (wf.kind == WindowFuncKind::AVG)
							out.double_vals[dst_idx] = acc.sum / static_cast<double>(acc.cnt);
						else
							out.double_vals[dst_idx] = acc.sum;
						out.nulls[dst_idx] = 0;
					}
					return;
				}
			}
			float acc_f32 = 0.0f;
			double acc = 0.0;
			double avg_n = 0.0;
			double avg_sxx = 0.0;
			int64_t cnt = 0;
			for (uint8_t s = 0; s < ns; ++s)
			{
				for (size_t k = slices[s].lo; k < slices[s].hi; ++k)
				{
					if (!row_passes_filter(rows[k].row))
						continue;
					bool is_null = false;
					const double v = ReadRowAsDouble(layout, wf.arg_col_idx, rows[k], is_null);
					if (is_null)
						continue;
					if (is_f32_sum)
					{
						const float fv = static_cast<float>(v);
						if (cnt == 0)
						{
							acc_f32 = fv;
						}
						else
						{
							const float next = acc_f32 + fv;
							if (YAAP_UNLIKELY(std::isinf(next) && !std::isinf(acc_f32) && !std::isinf(fv)))
								throw_float_ovf();
							acc_f32 = next;
						}
					}
					else if (wf.kind == WindowFuncKind::SUM)
					{
						if (cnt == 0)
						{
							acc = v;
						}
						else
						{
							const double next = acc + v;
							if (YAAP_UNLIKELY(std::isinf(next) && !std::isinf(acc) && !std::isinf(v)))
								throw_float_ovf();
							acc = next;
						}
					}
					else if (wf.kind == WindowFuncKind::AVG)
					{
						if (cnt == 0)
						{
							avg_n = 1.0;
							acc = v;
							avg_sxx = (std::isnan(v) || std::isinf(v)) ? static_cast<double>(NAN) : 0.0;
						}
						else
						{
							const double prev_n = avg_n;
							const double prev_sx = acc;
							avg_n = prev_n + 1.0;
							acc = prev_sx + v;
							const double tmp = v * avg_n - acc;
							avg_sxx += (tmp * tmp) / (avg_n * prev_n);
							if (YAAP_UNLIKELY(std::isinf(acc) || std::isinf(avg_sxx)))
							{
								if (!std::isinf(prev_sx) && !std::isinf(v))
									throw_float_ovf();
								avg_sxx = static_cast<double>(NAN);
							}
						}
					}
					else if (cnt == 0)
					{
						acc = v;
					}
					else if (wf.kind == WindowFuncKind::MIN)
					{
						if (::yaap::core::kernels::CompareDoublePg(v, acc) < 0)
							acc = v;
					}
					else if (wf.kind == WindowFuncKind::MAX)
					{
						if (::yaap::core::kernels::CompareDoublePg(v, acc) > 0)
							acc = v;
					}
					++cnt;
				}
			}
			if (cnt == 0)
				out.nulls[dst_idx] = 1;
			else
			{
				if (is_f32_sum)
					out.double_vals[dst_idx] = static_cast<double>(acc_f32);
				else if (wf.kind == WindowFuncKind::AVG)
					out.double_vals[dst_idx] = acc / avg_n;
				else
					out.double_vals[dst_idx] = acc;
				out.nulls[dst_idx] = 0;
			}
			return;
		}
		if (is_decimal_sum)
		{
			DecimalFrameSum special;
			if (dec_seg_accel.Ready())
			{
				for (uint8_t s = 0; s < ns; ++s)
					dec_seg_accel.QuerySlice(slices[s].lo, slices[s].hi, special);
			}
			else
			{
				for (uint8_t s = 0; s < ns; ++s)
				{
					for (size_t k = slices[s].lo; k < slices[s].hi; ++k)
					{
						if (!row_passes_filter(rows[k].row))
							continue;
						bool is_null = false;
						const NumericWideInt v = ReadRowAsWideInt(layout, wf.arg_col_idx, rows[k], is_null);
						if (is_null)
							continue;
						if (WindowFoldDecimalSum(special, v))
							special.AddFinite(v);
					}
				}
			}
			if (special.Empty())
			{
				out.nulls[dst_idx] = 1;
			}
			else if (special.HasSpecial())
			{
				out.wide_vals[dst_idx] = special.SumResult();
				out.nulls[dst_idx] = 0;
			}
			else
			{
				out.wide_vals[dst_idx] =
					DecimalFrameAverage(wf, special.sum, special.finite, wf.kind == WindowFuncKind::AVG);
				out.nulls[dst_idx] = 0;
			}
			return;
		}
		/* int64 / int32 / scaled numeric */
		if (prefix_int_accel.Ready())
		{
			NumericWideInt acc = WideIntFromInt64(0);
			int64_t cnt = 0;
			for (uint8_t s = 0; s < ns; ++s)
				prefix_int_accel.QuerySlice(slices[s].lo, slices[s].hi, acc, cnt);
			if (cnt == 0)
				out.nulls[dst_idx] = 1;
			else
			{
				const NumericWideInt res = (wf.kind == WindowFuncKind::AVG)
					? DecimalFrameAverage(wf, acc, cnt, true)
					: acc;
				if (is_numeric_out)
					out.wide_vals[dst_idx] = res;
				else
					out.int64_vals[dst_idx] = static_cast<int64_t>(res);
				out.nulls[dst_idx] = 0;
			}
			return;
		}
		NumericWideInt acc = 0;
		int64_t cnt = 0;
		for (uint8_t s = 0; s < ns; ++s)
		{
			for (size_t k = slices[s].lo; k < slices[s].hi; ++k)
			{
				if (!row_passes_filter(rows[k].row))
					continue;
				bool is_null = false;
				const NumericWideInt v = ReadRowAsWideInt(layout, wf.arg_col_idx, rows[k], is_null);
				if (is_null)
					continue;
				if (cnt == 0)
					acc = v;
				else if (wf.kind == WindowFuncKind::SUM || wf.kind == WindowFuncKind::AVG)
					acc += v;
				else if (wf.kind == WindowFuncKind::MIN)
					acc = (v < acc) ? v : acc;
				else if (wf.kind == WindowFuncKind::MAX)
					acc = (v > acc) ? v : acc;
				++cnt;
			}
		}
		if (cnt == 0)
			out.nulls[dst_idx] = 1;
		else
		{
			const NumericWideInt res = (wf.kind == WindowFuncKind::AVG)
				? DecimalFrameAverage(wf, acc, cnt, true)
				: acc;
			if (is_numeric_out)
				out.wide_vals[dst_idx] = res;
			else
				out.int64_vals[dst_idx] = static_cast<int64_t>(res);
			out.nulls[dst_idx] = 0;
		}
	};

	auto copy_output_value = [&](size_t src_idx, size_t dst_idx) noexcept {
		out.nulls[dst_idx] = out.nulls[src_idx];
		if (is_string_out)
			out.str_vals[dst_idx] = out.str_vals[src_idx];
		else if (is_double_out)
			out.double_vals[dst_idx] = out.double_vals[src_idx];
		else if (is_numeric_out)
			out.wide_vals[dst_idx] = out.wide_vals[src_idx];
		else
			out.int64_vals[dst_idx] = out.int64_vals[src_idx];
	};

	/* Fast path 1: Full partition frame (UNBOUNDED PRECEDING .. UNBOUNDED FOLLOWING, no EXCLUDE) */
	if (wf.frame_exclude == WindowFrameExcludeDesc::NO_OTHERS &&
		wf.kind != WindowFuncKind::NTH_VALUE &&
		wf.frame_start == WindowFrameBoundDesc::UNBOUNDED_PRECEDING &&
		wf.frame_end == WindowFrameBoundDesc::UNBOUNDED_FOLLOWING)
	{
		eval_range(run_start, run_end, run_start);
		for (size_t i = run_start + 1; i < run_end; ++i)
			copy_output_value(run_start, i);
		return;
	}

	/* Fast path 2: Running prefix (UNBOUNDED PRECEDING .. CURRENT ROW, aggregates without EXCLUDE) */
	if (!is_value_func &&
		wf.frame_exclude == WindowFrameExcludeDesc::NO_OTHERS &&
		wf.frame_start == WindowFrameBoundDesc::UNBOUNDED_PRECEDING &&
		wf.frame_end == WindowFrameBoundDesc::CURRENT_ROW)
	{
		auto throw_float_ovf = []() {
			YAAP_ERROR_CODE(ERRCODE_NUMERIC_VALUE_OUT_OF_RANGE,
			                "value out of range: overflow");
		};
		const bool is_f32_sum =
			(wf.kind == WindowFuncKind::SUM &&
			 out_bank == yaap::core::PhysicalType::FLOAT32);
		NumericWideInt acc_i = 0;
		float acc_f32 = 0.0f;
		double acc_d = 0.0;
		double avg_n = 0.0;
		double avg_sxx = 0.0;
		int64_t cnt = 0;
		DecimalFrameSum special_i;
		size_t best_str_idx = run_start;
		bool has_best_str = false;

		auto fold_one = [&](size_t k) {
			if (!row_passes_filter(rows[k].row))
				return;
			if (wf.kind == WindowFuncKind::COUNT)
			{
				if (wf.arg_col_idx == UINT16_MAX ||
					!TupleDataLayoutColumnIsNull(layout, rows[k].row, wf.arg_col_idx))
					++cnt;
				return;
			}
			if (is_string_out)
			{
				if (TupleDataLayoutColumnIsNull(layout, rows[k].row, wf.arg_col_idx))
					return;
				if (!has_best_str)
				{
					best_str_idx = k;
					has_best_str = true;
				}
				else
				{
					const int cmp = CompareTdcColumn(layout, wf.arg_col_idx, rows[k], rows[best_str_idx], true, false,
						wf.arg_collation_oid);
					if ((wf.kind == WindowFuncKind::MIN && cmp < 0) ||
						(wf.kind == WindowFuncKind::MAX && cmp > 0))
						best_str_idx = k;
				}
				++cnt;
				return;
			}
			if (is_double_out)
			{
				bool is_null = false;
				const double v = ReadRowAsDouble(layout, wf.arg_col_idx, rows[k], is_null);
				if (is_null) return;
				if (is_f32_sum)
				{
					const float fv = static_cast<float>(v);
					if (cnt == 0)
					{
						acc_f32 = fv;
					}
					else
					{
						const float next = acc_f32 + fv;
						if (YAAP_UNLIKELY(std::isinf(next) && !std::isinf(acc_f32) && !std::isinf(fv)))
							throw_float_ovf();
						acc_f32 = next;
					}
				}
				else if (wf.kind == WindowFuncKind::SUM)
				{
					if (cnt == 0)
					{
						acc_d = v;
					}
					else
					{
						const double next = acc_d + v;
						if (YAAP_UNLIKELY(std::isinf(next) && !std::isinf(acc_d) && !std::isinf(v)))
							throw_float_ovf();
						acc_d = next;
					}
				}
				else if (wf.kind == WindowFuncKind::AVG)
				{
					if (cnt == 0)
					{
						avg_n = 1.0;
						acc_d = v;
						avg_sxx = (std::isnan(v) || std::isinf(v)) ? static_cast<double>(NAN) : 0.0;
					}
					else
					{
						const double prev_n = avg_n;
						const double prev_sx = acc_d;
						avg_n = prev_n + 1.0;
						acc_d = prev_sx + v;
						const double tmp = v * avg_n - acc_d;
						avg_sxx += (tmp * tmp) / (avg_n * prev_n);
						if (YAAP_UNLIKELY(std::isinf(acc_d) || std::isinf(avg_sxx)))
						{
							if (!std::isinf(prev_sx) && !std::isinf(v))
								throw_float_ovf();
							avg_sxx = static_cast<double>(NAN);
						}
					}
				}
				else if (cnt == 0)
				{
					acc_d = v;
				}
				else if (wf.kind == WindowFuncKind::MIN)
				{
					if (::yaap::core::kernels::CompareDoublePg(v, acc_d) < 0)
						acc_d = v;
				}
				else if (wf.kind == WindowFuncKind::MAX)
				{
					if (::yaap::core::kernels::CompareDoublePg(v, acc_d) > 0)
						acc_d = v;
				}
				++cnt;
				return;
			}
			bool is_null = false;
			const NumericWideInt v = ReadRowAsWideInt(layout, wf.arg_col_idx, rows[k], is_null);
			if (is_null) return;
			if (is_decimal_sum)
			{
				if (WindowFoldDecimalSum(special_i, v))
					special_i.AddFinite(v);
				++cnt;
				return;
			}
			if (cnt == 0) acc_i = v;
			else if (wf.kind == WindowFuncKind::SUM || wf.kind == WindowFuncKind::AVG) acc_i += v;
			else if (wf.kind == WindowFuncKind::MIN) acc_i = (v < acc_i) ? v : acc_i;
			else if (wf.kind == WindowFuncKind::MAX) acc_i = (v > acc_i) ? v : acc_i;
			++cnt;
		};

		auto emit_acc = [&](size_t dst_idx) {
			if (wf.kind == WindowFuncKind::COUNT)
			{
				out.int64_vals[dst_idx] = cnt;
				out.nulls[dst_idx] = 0;
			}
			else if (cnt == 0 && !(is_decimal_sum && !special_i.Empty()))
			{
				out.nulls[dst_idx] = 1;
			}
			else if (is_string_out)
			{
				CopyRowValueToOutput(layout, wf.arg_col_idx, rows[best_str_idx],
					wf.out_storage_phys, wf.out_is_decimal != 0, out, dst_idx);
			}
			else if (is_double_out)
			{
				if (is_f32_sum)
					out.double_vals[dst_idx] = static_cast<double>(acc_f32);
				else if (wf.kind == WindowFuncKind::AVG)
					out.double_vals[dst_idx] = acc_d / avg_n;
				else
					out.double_vals[dst_idx] = acc_d;
				out.nulls[dst_idx] = 0;
			}
			else if (is_decimal_sum)
			{
				/* A special value seen by this prefix decides, as in PostgreSQL. */
				if (special_i.HasSpecial())
					out.wide_vals[dst_idx] = special_i.SumResult();
				else
					out.wide_vals[dst_idx] =
						DecimalFrameAverage(wf, special_i.sum, special_i.finite, wf.kind == WindowFuncKind::AVG);
				out.nulls[dst_idx] = 0;
			}
			else
			{
				const NumericWideInt res = (wf.kind == WindowFuncKind::AVG)
					? DecimalFrameAverage(wf, acc_i, cnt, true)
					: acc_i;
				if (is_numeric_out)
					out.wide_vals[dst_idx] = res;
				else
					out.int64_vals[dst_idx] = static_cast<int64_t>(res);
				out.nulls[dst_idx] = 0;
			}
		};

		if (wf.frame_mode == WindowFrameModeDesc::ROWS || n_order_keys == 0)
		{
			if (wf.frame_mode == WindowFrameModeDesc::RANGE && n_order_keys == 0)
			{
				for (size_t i = run_start; i < run_end; ++i) fold_one(i);
				for (size_t i = run_start; i < run_end; ++i) emit_acc(i);
			}
			else
			{
				for (size_t i = run_start; i < run_end; ++i)
				{
					fold_one(i);
					emit_acc(i);
				}
			}
		}
		else
		{
			/* RANGE mode: fold entire ORDER BY peer group together */
			size_t pg = run_start;
			while (pg < run_end)
			{
				size_t pg_end = pg + 1;
				while (pg_end < run_end &&
					   SameOrderKeys(layout, order_keys, n_order_keys, rows[pg], rows[pg_end]))
					++pg_end;
				for (size_t k = pg; k < pg_end; ++k)
					fold_one(k);
				for (size_t k = pg; k < pg_end; ++k)
					emit_acc(k);
				pg = pg_end;
			}
		}
		return;
	}

	/* Build O(N) prefix / monotonic-deque or O(N log N) segment-tree acceleration for general frames */
	if (!is_value_func)
	{
		if (wf.kind == WindowFuncKind::COUNT)
		{
			if (run_len >= 16 && (wf.arg_col_idx != UINT16_MAX || wf.filter_col_idx != UINT16_MAX))
				prefix_cnt_accel.Build(layout, wf, rows, run_start, run_end, row_passes_filter);
		}
		else if (wf.kind == WindowFuncKind::SUM || wf.kind == WindowFuncKind::AVG)
		{
			if (is_decimal_sum)
			{
				if (run_len >= 32)
					dec_seg_accel.Build(layout, wf, rows, run_start, run_end, row_passes_filter);
			}
			else if (is_double_out)
			{
				if (run_len >= 64)
				{
					const bool is_f32_sum =
						(wf.kind == WindowFuncKind::SUM &&
						 out_bank == yaap::core::PhysicalType::FLOAT32);
					flt_seg_accel.Build(layout, wf, is_f32_sum, wf.kind == WindowFuncKind::AVG,
					                    rows, run_start, run_end, row_passes_filter);
				}
			}
			else if (!is_string_out)
			{
				if (run_len >= 16)
					prefix_int_accel.Build(layout, wf, rows, run_start, run_end, row_passes_filter);
			}
		}
		else if (wf.kind == WindowFuncKind::MIN || wf.kind == WindowFuncKind::MAX)
		{
			if (wf.frame_exclude == WindowFrameExcludeDesc::NO_OTHERS)
			{
				if (run_len >= 16)
					minmax_deque_accel.Init(run_start);
			}
			else if (run_len >= 32)
			{
				minmax_seg_accel.Build(layout, wf, rows, run_start, run_end, row_passes_filter, is_strictly_better);
			}
		}
	}

	/* General RANGE frame (forward bounds, value/interval offsets, EXCLUDE, value funcs) */
	if (wf.frame_mode == WindowFrameModeDesc::RANGE)
	{
		const bool has_start_off =
			wf.frame_start == WindowFrameBoundDesc::OFFSET_PRECEDING ||
			wf.frame_start == WindowFrameBoundDesc::OFFSET_FOLLOWING;
		const bool has_end_off =
			wf.frame_end == WindowFrameBoundDesc::OFFSET_PRECEDING ||
			wf.frame_end == WindowFrameBoundDesc::OFFSET_FOLLOWING;

		if (n_order_keys == 0)
		{
			if (can_copy_peer)
			{
				eval_range(run_start, run_end, run_start);
				for (size_t i = run_start + 1; i < run_end; ++i)
					copy_output_value(run_start, i);
			}
			else
			{
				for (size_t i = run_start; i < run_end; ++i)
					eval_range(run_start, run_end, i);
			}
			return;
		}

		if (!has_start_off && !has_end_off)
		{
			size_t pg = run_start;
			while (pg < run_end)
			{
				size_t pg_end = pg + 1;
				while (pg_end < run_end &&
				       SameOrderKeys(layout, order_keys, n_order_keys, rows[pg], rows[pg_end]))
					++pg_end;
				size_t s = run_start;
				switch (wf.frame_start)
				{
					case WindowFrameBoundDesc::UNBOUNDED_PRECEDING: s = run_start; break;
					case WindowFrameBoundDesc::CURRENT_ROW:         s = pg; break;
					case WindowFrameBoundDesc::UNBOUNDED_FOLLOWING: s = run_end - 1; break;
					default:                                        s = run_start; break;
				}
				size_t e_excl = run_end;
				switch (wf.frame_end)
				{
					case WindowFrameBoundDesc::UNBOUNDED_PRECEDING: e_excl = run_start + 1; break;
					case WindowFrameBoundDesc::CURRENT_ROW:         e_excl = pg_end; break;
					case WindowFrameBoundDesc::UNBOUNDED_FOLLOWING: e_excl = run_end; break;
					default:                                        e_excl = run_end; break;
				}
				const size_t f_lo = (s < e_excl) ? s : run_start;
				const size_t f_hi = (s < e_excl) ? e_excl : run_start;
				if (can_copy_peer)
				{
					eval_range(f_lo, f_hi, pg);
					for (size_t k = pg + 1; k < pg_end; ++k)
						copy_output_value(pg, k);
				}
				else
				{
					for (size_t k = pg; k < pg_end; ++k)
						eval_range(f_lo, f_hi, k);
				}
				pg = pg_end;
			}
			return;
		}

		/* Single ORDER BY key with value/interval OFFSET_PRECEDING/OFFSET_FOLLOWING. */
		const uint16_t ord_col_idx = order_keys[0].col_idx;
		const bool asc = order_keys[0].asc;
		const bool start_sub = (wf.frame_start == WindowFrameBoundDesc::OFFSET_PRECEDING) ? asc : !asc;
		const bool start_less = !asc;
		const bool end_sub = (wf.frame_end == WindowFrameBoundDesc::OFFSET_PRECEDING) ? asc : !asc;
		const bool end_less = asc;

		size_t nn_start = run_start;
		while (nn_start < run_end && TupleDataLayoutColumnIsNull(layout, rows[nn_start].row, ord_col_idx))
			++nn_start;
		size_t nn_end = nn_start;
		while (nn_end < run_end && !TupleDataLayoutColumnIsNull(layout, rows[nn_end].row, ord_col_idx))
			++nn_end;

		if (nn_start > run_start)
		{
			const size_t e_excl = (wf.frame_end == WindowFrameBoundDesc::UNBOUNDED_FOLLOWING)
				? run_end
				: nn_start;
			if (can_copy_peer)
			{
				eval_range(run_start, e_excl, run_start);
				for (size_t i = run_start + 1; i < nn_start; ++i)
					copy_output_value(run_start, i);
			}
			else
			{
				for (size_t i = run_start; i < nn_start; ++i)
					eval_range(run_start, e_excl, i);
			}
		}

		size_t lo = nn_start;
		size_t hi = nn_start;
		size_t last_f_lo = run_start;
		size_t last_f_hi = run_start;
		for (size_t i = nn_start; i < nn_end; ++i)
		{
			if (i > nn_start && SameOrderKeys(layout, order_keys, 1, rows[i - 1], rows[i]))
			{
				if (can_copy_peer)
					copy_output_value(i - 1, i);
				else
					eval_range(last_f_lo, last_f_hi, i);
				continue;
			}
			size_t s = run_start;
			if (wf.frame_start == WindowFrameBoundDesc::UNBOUNDED_PRECEDING)
			{
				s = run_start;
			}
			else if (wf.frame_start == WindowFrameBoundDesc::CURRENT_ROW)
			{
				s = i;
			}
			else
			{
				while (lo < nn_end &&
				       !WindowRowInRange(layout, wf, ord_col_idx, rows[lo], rows[i],
				                         wf.start_range_offset, start_sub, start_less))
					++lo;
				s = lo;
			}

			size_t e_excl = run_end;
			if (wf.frame_end == WindowFrameBoundDesc::UNBOUNDED_FOLLOWING)
			{
				e_excl = run_end;
			}
			else if (wf.frame_end == WindowFrameBoundDesc::CURRENT_ROW)
			{
				if (hi <= i)
					hi = i + 1;
				while (hi < nn_end && SameOrderKeys(layout, order_keys, 1, rows[hi], rows[i]))
					++hi;
				e_excl = hi;
			}
			else
			{
				while (hi < nn_end &&
				       WindowRowInRange(layout, wf, ord_col_idx, rows[hi], rows[i],
				                        wf.end_range_offset, end_sub, end_less))
					++hi;
				e_excl = hi;
			}

			last_f_lo = (s < e_excl) ? s : run_start;
			last_f_hi = (s < e_excl) ? e_excl : run_start;
			eval_range(last_f_lo, last_f_hi, i);
		}

		if (nn_end < run_end)
		{
			const size_t s = (wf.frame_start == WindowFrameBoundDesc::UNBOUNDED_PRECEDING)
				? run_start
				: nn_end;
			if (can_copy_peer)
			{
				eval_range(s, run_end, nn_end);
				for (size_t i = nn_end + 1; i < run_end; ++i)
					copy_output_value(nn_end, i);
			}
			else
			{
				for (size_t i = nn_end; i < run_end; ++i)
					eval_range(s, run_end, i);
			}
		}
		return;
	}

	/* GROUPS frame mode */
	if (wf.frame_mode == WindowFrameModeDesc::GROUPS)
	{
		Assert(peer_info != nullptr);
		const size_t m = peer_info->groups.size();
		for (size_t g = 0; g < m; ++g)
		{
			size_t g_lo = 0;
			bool empty = false;
			switch (wf.frame_start)
			{
				case WindowFrameBoundDesc::UNBOUNDED_PRECEDING:
					g_lo = 0;
					break;
				case WindowFrameBoundDesc::OFFSET_PRECEDING:
					g_lo = (wf.start_offset > static_cast<int64_t>(g))
						? 0
						: (g - static_cast<size_t>(wf.start_offset));
					break;
				case WindowFrameBoundDesc::CURRENT_ROW:
					g_lo = g;
					break;
				case WindowFrameBoundDesc::OFFSET_FOLLOWING:
					if (wf.start_offset >= static_cast<int64_t>(m - g))
						empty = true;
					else
						g_lo = g + static_cast<size_t>(wf.start_offset);
					break;
				case WindowFrameBoundDesc::UNBOUNDED_FOLLOWING:
					g_lo = m - 1;
					break;
			}

			size_t g_hi = m - 1;
			switch (wf.frame_end)
			{
				case WindowFrameBoundDesc::UNBOUNDED_PRECEDING:
					g_hi = 0;
					break;
				case WindowFrameBoundDesc::OFFSET_PRECEDING:
					if (wf.end_offset > static_cast<int64_t>(g))
						empty = true;
					else
						g_hi = g - static_cast<size_t>(wf.end_offset);
					break;
				case WindowFrameBoundDesc::CURRENT_ROW:
					g_hi = g;
					break;
				case WindowFrameBoundDesc::OFFSET_FOLLOWING:
					g_hi = (wf.end_offset >= static_cast<int64_t>(m - 1 - g))
						? (m - 1)
						: (g + static_cast<size_t>(wf.end_offset));
					break;
				case WindowFrameBoundDesc::UNBOUNDED_FOLLOWING:
					g_hi = m - 1;
					break;
			}

			const size_t f_lo = (!empty && g_lo <= g_hi) ? peer_info->groups[g_lo].start : run_start;
			const size_t f_hi = (!empty && g_lo <= g_hi) ? peer_info->groups[g_hi].end : run_start;
			const WindowPeerGroup &cur_pg = peer_info->groups[g];
			if (can_copy_peer)
			{
				eval_range(f_lo, f_hi, cur_pg.start);
				for (size_t k = cur_pg.start + 1; k < cur_pg.end; ++k)
					copy_output_value(cur_pg.start, k);
			}
			else
			{
				for (size_t k = cur_pg.start; k < cur_pg.end; ++k)
					eval_range(f_lo, f_hi, k);
			}
		}
		return;
	}

	/* General sliding ROWS frame */
	for (size_t i = run_start; i < run_end; ++i)
	{
		const size_t rel_before = i - run_start;
		const size_t rel_after = (run_end - 1) - i;
		bool empty = false;
		size_t s = run_start;
		switch (wf.frame_start)
		{
			case WindowFrameBoundDesc::UNBOUNDED_PRECEDING:
				s = run_start;
				break;
			case WindowFrameBoundDesc::OFFSET_PRECEDING:
				s = (wf.start_offset > static_cast<int64_t>(rel_before))
					? run_start
					: (i - static_cast<size_t>(wf.start_offset));
				break;
			case WindowFrameBoundDesc::CURRENT_ROW:
				s = i;
				break;
			case WindowFrameBoundDesc::OFFSET_FOLLOWING:
				if (wf.start_offset > static_cast<int64_t>(rel_after))
					empty = true;
				else
					s = i + static_cast<size_t>(wf.start_offset);
				break;
			case WindowFrameBoundDesc::UNBOUNDED_FOLLOWING:
				s = run_end - 1;
				break;
		}
		size_t e_incl = run_end - 1;
		switch (wf.frame_end)
		{
			case WindowFrameBoundDesc::UNBOUNDED_PRECEDING:
				e_incl = run_start;
				break;
			case WindowFrameBoundDesc::OFFSET_PRECEDING:
				if (wf.end_offset > static_cast<int64_t>(rel_before))
					empty = true;
				else
					e_incl = i - static_cast<size_t>(wf.end_offset);
				break;
			case WindowFrameBoundDesc::CURRENT_ROW:
				e_incl = i;
				break;
			case WindowFrameBoundDesc::OFFSET_FOLLOWING:
				e_incl = (wf.end_offset > static_cast<int64_t>(rel_after))
					? (run_end - 1)
					: (i + static_cast<size_t>(wf.end_offset));
				break;
			case WindowFrameBoundDesc::UNBOUNDED_FOLLOWING:
				e_incl = run_end - 1;
				break;
		}
		/* PostgreSQL's WinGetFuncArgInFrame / update_frametailpos compute ROWS
		 * offsets in two's-complement int64: when currentpos + end_offset + 1
		 * wraps negative (e.g. INT64_MAX FOLLOWING), LAST_VALUE sees
		 * frametailpos <= 0 (NULL), and when currentpos + end_offset wraps
		 * negative (currentpos >= 1 with INT64_MAX FOLLOWING), FIRST_VALUE and
		 * NTH_VALUE reject abs_pos > currentpos + end_offset (NULL). */
		if (YAAP_UNLIKELY(is_value_func &&
		                  wf.frame_end == WindowFrameBoundDesc::OFFSET_FOLLOWING &&
		                  static_cast<uint64_t>(rel_before) >=
		                      static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) -
		                          static_cast<uint64_t>(wf.end_offset)))
		{
			const int64_t wrapped_end = static_cast<int64_t>(
				static_cast<uint64_t>(rel_before) + static_cast<uint64_t>(wf.end_offset));
			if (wf.kind == WindowFuncKind::LAST_VALUE || wrapped_end < 0)
				empty = true;
		}
		if (YAAP_UNLIKELY(is_value_func &&
		                  wf.frame_start == WindowFrameBoundDesc::OFFSET_FOLLOWING &&
		                  static_cast<uint64_t>(rel_before) >
		                      static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) -
		                          static_cast<uint64_t>(wf.start_offset)))
		{
			s = run_start;
			empty = false;
		}
		if (empty || s > e_incl)
			eval_range(run_start, run_start, i);
		else
			eval_range(s, e_incl + 1, i);
	}
}

static inline int
CompareLocalColumn(const TupleDataLayout *layout,
                   uint16_t col_idx,
                   const uint8_t *row_a,
                   const char *heap_a,
                   const uint8_t *row_b,
                   const char *heap_b,
                   bool asc,
                   bool nulls_first,
                   Oid collation_oid = InvalidOid)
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

static void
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

static void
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
			combined_keys.push_back(SortKeyDesc{InvalidOid, part_keys[k], true, false, 0});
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
				const char *p = heap_base + ref.tail.heap.offset;
				ref.tail.heap.offset = static_cast<uint32_t>(new_heap.size());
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

static void
EnsureWindowWriterInitialized(ExecCtx &ctx,
                              const WindowGlobalSinkState &global,
                              WindowLocalSinkState &local,
                              uint32_t part,
                              dsa_pointer arena_dp)
{
	if (local.initialized[part])
		return;
	const TupleDataLayout *layout = global.layout;
	const auto *arena = buffer::YaapSharedSegmentArenaResolve(ctx.dsa, arena_dp);
	const uint32_t row_w = std::max<uint32_t>(1u, layout->row_width);
	const size_t usable = arena->segment_size > offsetof(TupleDataCollection, rows)
		? arena->segment_size - offsetof(TupleDataCollection, rows) : 0;
	uint32_t rows = static_cast<uint32_t>(std::min<size_t>(65535u, std::max<size_t>(1u, usable / row_w)));
	while (rows > 1 && TupleDataCollectionAllocSize(rows, layout->row_width,
			TupleDataCollectionDefaultHeapCapacity(layout, rows)) > arena->segment_size)
		rows = std::max<uint32_t>(1u, rows / 2u);
	while (rows < 65535u)
	{
		const uint32_t next = std::min<uint32_t>(65535u, rows + std::max<uint32_t>(1u, rows / 4u));
		if (next == rows || TupleDataCollectionAllocSize(next, layout->row_width,
				TupleDataCollectionDefaultHeapCapacity(layout, next)) > arena->segment_size)
			break;
		rows = next;
	}
	uint32_t heap_cap = TupleDataCollectionDefaultHeapCapacity(layout, rows);
	if (heap_cap > 0)
	{
		const size_t fixed = offsetof(TupleDataCollection, rows) +
			static_cast<size_t>(rows) * layout->row_width;
		if (arena->segment_size > fixed)
			heap_cap = static_cast<uint32_t>(arena->segment_size - fixed);
	}
	buffer::YaapSegmentedTdcInit(&local.writers[part], arena_dp, global.layout_dp,
		ExecutionTaskSlot(ctx), layout->row_width, rows, heap_cap, 0, "window partition");
	local.initialized[part] = 1;
}

static void
AcquireWindowTdcAppendSlot(ExecCtx &ctx,
                           buffer::YaapBufferSharedState *budget,
                           buffer::YaapSegmentedTdc &writer,
                           uint32_t heap,
                           TupleDataCollection **out_store,
                           uint8_t **out_row)
{
	if (writer.active.IsValid())
	{
		auto *active_store = buffer::YaapSegmentedTdcResolveStore(ctx.dsa,
			buffer::YaapSegmentedRowHandle{writer.active, 0}, writer.arena_dp);
		if (active_store != nullptr && !TupleDataCollectionHasSpaceForAppend(active_store, heap))
		{
			buffer::YaapSegmentedTdcSealPublish(ctx.dsa, &writer);
			auto *first_seg = buffer::YaapSharedSegmentResolve(ctx.dsa, writer.arena_dp, writer.first);
			if (first_seg != nullptr)
				SpillWindowSegments(ctx, writer.arena_dp, first_seg->self_dp, false);
		}
	}
	buffer::YaapSegmentedRowHandle handle{};
	if (!buffer::YaapSegmentedTdcAppendWithHeap(ctx.dsa, budget, &writer, heap, &handle, out_store, out_row))
	{
		buffer::YaapSegmentedTdcSealPublish(ctx.dsa, &writer);
		auto *first_seg = writer.first.IsValid()
			? buffer::YaapSharedSegmentResolve(ctx.dsa, writer.arena_dp, writer.first) : nullptr;
		if (first_seg != nullptr)
			SpillWindowSegments(ctx, writer.arena_dp, first_seg->self_dp, true);
		if (!buffer::YaapSegmentedTdcAppendWithHeap(ctx.dsa, budget, &writer, heap, &handle, out_store, out_row))
		{
			if (budget != nullptr && ctx.control != nullptr)
			{
				uint64_t freed = 0;
				if (DsaPointerIsValid(ctx.control->large_shared_segment_arena_root))
					freed += buffer::YaapSharedSegmentArenaEvictPublished(ctx.dsa, budget,
						ctx.control->large_shared_segment_arena_root,
						&ctx.control->spill_fileset, ctx.mcxt, 1024u * 1024u);
				if (freed == 0 && DsaPointerIsValid(ctx.control->shared_segment_arena_root))
					(void) buffer::YaapSharedSegmentArenaEvictPublished(ctx.dsa, budget,
						ctx.control->shared_segment_arena_root,
						&ctx.control->spill_fileset, ctx.mcxt, 1024u * 1024u);
			}
			if (!buffer::YaapSegmentedTdcAppendWithHeap(ctx.dsa, budget, &writer, heap, &handle, out_store, out_row))
				YAAP_ERROR("pg_yaap: window memory budget exhausted");
		}
	}
}

static void
FlushLocalTopKBufferToWriter(ExecCtx &ctx,
                             const WindowGlobalSinkState &global,
                             WindowLocalSinkState &local,
                             uint32_t part,
                             dsa_pointer arena_dp,
                             buffer::YaapBufferSharedState *budget)
{
	auto &buf = local.topk_bufs[part];
	if (buf.row_count == 0)
		return;
	const TupleDataLayout *layout = global.layout;
	EnsureWindowWriterInitialized(ctx, global, local, part, arena_dp);
	auto &writer = local.writers[part];
	const size_t row_w = layout->row_width;
	const uint8_t *rows_base = buf.row_bytes.data();
	const char *heap_base = buf.str_heap.data();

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
		AcquireWindowTdcAppendSlot(ctx, budget, writer, req_heap, &store, &dst);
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
					YAAP_ERROR("pg_yaap: window top-k string flush failed (len=%u)", ref.len);
				std::memcpy(dst + layout->columns[c].offset, &stored, sizeof(stored));
			}
		}
	}
	buf.row_bytes.clear();
	buf.str_heap.clear();
	buf.row_count = 0;
}

}  // namespace

WindowLocalSinkState::~WindowLocalSinkState()
{
	if (dsa == nullptr)
		return;
	for (size_t p = 0; p < writers.size() && p < initialized.size(); ++p)
	{
		if (initialized[p] != 0)
		{
			buffer::YaapSegmentedTdcSealPublish(dsa, &writers[p]);
			buffer::YaapSegmentedTdcDestroy(dsa, budget, &writers[p]);
			initialized[p] = 0;
		}
	}
}

void
WindowLocalSourceState::ReleaseCurrentPartition(bool retire_segments, buffer::YaapBufferSharedState *budget)
{
	for (auto &seg : pinned_segs)
	{
		if (seg.leased)
		{
			buffer::YaapSharedSegmentReleaseRead(dsa_, seg.arena_dp, &seg.lease);
			seg.leased = false;
		}
		if (retire_segments && budget != nullptr && DsaPointerIsValid(seg.arena_dp))
		{
			(void) buffer::YaapSharedSegmentRetire(dsa_, budget, seg.arena_dp, seg.handle, true);
		}
	}
	pinned_segs.clear();
	rows.clear();
	func_outputs.clear();
	emit_cursor = 0;
	active = false;
	if (holding_pinner_ && payload_ != nullptr)
	{
		if (reserved_pin_bytes_ > 0)
		{
			pg_atomic_sub_fetch_u64(&payload_->pinned_bytes, reserved_pin_bytes_);
			reserved_pin_bytes_ = 0;
		}
		pg_atomic_sub_fetch_u32(&payload_->active_pinners, 1);
		holding_pinner_ = false;
	}
}

int
ExecWindow::MaxThreads(ExecCtx &ctx) const
{
	const dsa_pointer payload_dp = DsaPointerIsValid(shared_payload_dp_)
		? shared_payload_dp_
		: LoadSharedPayloadFromDescriptor(this);
	if (!DsaPointerIsValid(payload_dp))
		return n_partition_keys_ == 0 ? 1 : static_cast<int>(ExecutionWorkerCount(ctx));
	auto *payload = static_cast<WindowSharedPayload *>(dsa_get_address(ctx.dsa, payload_dp));
	if (payload == nullptr || payload->partition_count <= 1)
		return 1;
	return std::max(1, std::min(static_cast<int>(ExecutionWorkerCount(ctx)),
		static_cast<int>(payload->partition_count)));
}

static dsa_pointer
SelectWindowSegmentArena(const ExecCtx &ctx, uint32_t parts)
{
	if (ctx.control == nullptr)
		return InvalidDsaPointer;
	auto *budget = ResolveBufferState(ctx);
	if (budget != nullptr && DsaPointerIsValid(ctx.control->large_shared_segment_arena_root))
	{
		auto *large_arena = buffer::YaapSharedSegmentArenaResolve(ctx.dsa,
			ctx.control->large_shared_segment_arena_root);
		const uint64_t workers = std::max<uint64_t>(1u, ExecutionWorkerCount(ctx));
		const uint64_t worst_tail_bytes = workers * std::max<uint64_t>(1u, parts) *
			(large_arena != nullptr ? large_arena->segment_size : (1024u * 1024u));
		if (large_arena != nullptr && worst_tail_bytes <= budget->hard_limit / 8u)
			return ctx.control->large_shared_segment_arena_root;
	}
	return ctx.control->shared_segment_arena_root;
}

void
ExecWindow::InitializeSharedSinkState(ExecCtx &ctx)
{
	dsa_pointer payload_dp = DsaPointerIsValid(shared_payload_dp_)
		? shared_payload_dp_ : LoadSharedPayloadFromDescriptor(this);
	if (DsaPointerIsValid(payload_dp))
		return;

	const uint16_t n_part_keys = n_partition_keys_;
	uint32_t parts = 1;
	if (n_part_keys > 0)
	{
		const uint32_t workers = std::max<uint32_t>(1u, ExecutionWorkerCount(ctx));
		parts = 1;
		while (parts < workers * 2u && parts < 32u)
			parts <<= 1;
	}
	payload_dp = dsa_allocate0(ctx.dsa, sizeof(WindowSharedPayload));
	auto *payload = static_cast<WindowSharedPayload *>(dsa_get_address(ctx.dsa, payload_dp));
	payload->partition_count = parts;
	payload->partition_mask = parts - 1u;
	payload->finalized = false;
	pg_atomic_init_u32(&payload->next_partition, 0);
	pg_atomic_init_u32(&payload->active_pinners, 0);
	pg_atomic_init_u64(&payload->pinned_bytes, 0);
	payload->partitions_dp = dsa_allocate0(ctx.dsa, static_cast<size_t>(parts) * sizeof(WindowPartitionShared));
	payload->arena_dp = SelectWindowSegmentArena(ctx, parts);
	auto *part_arr = static_cast<WindowPartitionShared *>(dsa_get_address(ctx.dsa, payload->partitions_dp));
	for (uint32_t p = 0; p < parts; ++p)
		pg_atomic_init_u64(&part_arr[p].chains_head, InvalidDsaPointer);
	shared_payload_dp_ = payload_dp;
	StoreSharedPayloadOnDescriptor(this, payload_dp);
}

std::unique_ptr<GlobalSinkState>
ExecWindow::GetGlobalSinkState(ExecCtx &ctx)
{
	auto state = std::make_unique<WindowGlobalSinkState>();
	state->layout_dp = layout_dp_;
	state->layout = layout_;
	state->n_partition_keys = n_partition_keys_;
	state->partition_keys = state->n_partition_keys > 0 ? partition_keys_ : nullptr;

	state->n_order_keys = n_order_keys_;
	state->order_keys = state->n_order_keys > 0 ? order_keys_ : nullptr;

	state->n_window_funcs = n_window_funcs_;
	state->window_funcs = state->n_window_funcs > 0 ? window_funcs_ : nullptr;

	state->rank_limit = rank_limit_;
	state->use_local_topk = (state->rank_limit > 0 &&
		state->n_window_funcs == 1 &&
		state->window_funcs != nullptr &&
		state->n_order_keys > 0 &&
		(state->window_funcs[0].kind == WindowFuncKind::ROW_NUMBER ||
		 state->window_funcs[0].kind == WindowFuncKind::RANK ||
		 state->window_funcs[0].kind == WindowFuncKind::DENSE_RANK));

	dsa_pointer payload_dp = DsaPointerIsValid(shared_payload_dp_)
		? shared_payload_dp_ : LoadSharedPayloadFromDescriptor(this);
	if (!DsaPointerIsValid(payload_dp))
		YAAP_ERROR("pg_yaap: window shared payload not initialized");
	state->shared_payload_dp = payload_dp;
	state->payload = static_cast<WindowSharedPayload *>(dsa_get_address(ctx.dsa, payload_dp));
	state->partitions = static_cast<WindowPartitionShared *>(dsa_get_address(ctx.dsa, state->payload->partitions_dp));
	return state;
}

std::unique_ptr<LocalSinkState>
ExecWindow::GetLocalSinkState(ExecCtx &ctx, GlobalSinkState &gstate)
{
	auto &global = static_cast<WindowGlobalSinkState &>(gstate);
	auto local = std::make_unique<WindowLocalSinkState>();
	local->dsa = ctx.dsa;
	local->budget = ResolveBufferState(ctx);
	const uint32_t nparts = global.payload->partition_count;
	local->writers.resize(nparts);
	local->initialized.assign(nparts, 0);
	if (global.use_local_topk)
	{
		local->topk_bufs.resize(nparts);
		const size_t init_thresh = std::max<size_t>(
			4096u, static_cast<size_t>(std::min<uint64_t>(global.rank_limit, 4096u)) * 16u);
		for (auto &b : local->topk_bufs)
			b.next_prune_at = init_thresh;
	}
	return local;
}

SinkResultType
ExecWindow::SinkChunk(ExecCtx &ctx, PipelineChunk &in, OperatorSinkInput &input)
{
	auto &global = static_cast<WindowGlobalSinkState &>(input.global_state);
	auto &local = static_cast<WindowLocalSinkState &>(input.local_state);
	const TupleDataLayout *layout = global.layout;
	if (layout == nullptr)
		YAAP_ERROR("pg_yaap: window layout missing during sink");
	const dsa_pointer arena_dp =
		(global.payload != nullptr && DsaPointerIsValid(global.payload->arena_dp))
			? global.payload->arena_dp
			: (ctx.control != nullptr ? ctx.control->shared_segment_arena_root : InvalidDsaPointer);
	if (!DsaPointerIsValid(arena_dp))
		YAAP_ERROR("pg_yaap: window requires shared segment arena");
	auto *budget = ResolveBufferState(ctx);
	local.dsa = ctx.dsa;
	local.budget = budget;
	const uint32_t mask = global.payload->partition_mask;

	if (global.use_local_topk)
	{
		const WindowFuncKind wf_kind = global.window_funcs[0].kind;
		const size_t base_prune_thresh = std::max<size_t>(
			4096u, static_cast<size_t>(std::min<uint64_t>(global.rank_limit, 4096u)) * 16u);
		for (uint16_t i = 0; i < in.count; ++i)
		{
			if (PipelineCancelRequestedEvery(ctx, i))
				return SinkResultType::FINISHED;
			const uint32_t part = (global.n_partition_keys == 0)
				? 0u
				: static_cast<uint32_t>(HashChunkPartitionKeys(
					layout, global.partition_keys, global.n_partition_keys, in, i) & mask);
			auto &buf = local.topk_bufs[part];
			const uint32_t row_str_bytes = TupleDataCollectionRequiredHeapBytesForChunkRow(layout, in, i);
			if (buf.row_count > 0 &&
			    buf.str_heap.size() + static_cast<size_t>(row_str_bytes) > UINT32_MAX - 1024ULL)
			{
				PruneLocalTopKBuffer(layout, global.partition_keys, global.n_partition_keys,
					global.order_keys, global.n_order_keys, wf_kind, global.rank_limit, buf);
				if (buf.str_heap.size() + static_cast<size_t>(row_str_bytes) > UINT32_MAX - 1024ULL)
				{
					FlushLocalTopKBufferToWriter(ctx, global, local, part, arena_dp, budget);
					buf.next_prune_at = base_prune_thresh;
				}
			}
			ScatterChunkRowToLocalBuffer(layout, in, i, buf);
			if (buf.row_count >= buf.next_prune_at ||
			    buf.row_bytes.size() + buf.str_heap.size() >= (8u * 1024u * 1024u))
			{
				PruneLocalTopKBuffer(layout, global.partition_keys, global.n_partition_keys,
					global.order_keys, global.n_order_keys, wf_kind, global.rank_limit, buf);
				if (buf.row_bytes.size() + buf.str_heap.size() >= (8u * 1024u * 1024u))
				{
					FlushLocalTopKBufferToWriter(ctx, global, local, part, arena_dp, budget);
					buf.next_prune_at = base_prune_thresh;
				}
			}
		}
		return SinkResultType::NEED_MORE_INPUT;
	}

	for (uint16_t i = 0; i < in.count; ++i)
	{
		if (PipelineCancelRequestedEvery(ctx, i))
			return SinkResultType::FINISHED;
		const uint32_t part = (global.n_partition_keys == 0)
			? 0u
			: static_cast<uint32_t>(HashChunkPartitionKeys(
				layout, global.partition_keys, global.n_partition_keys, in, i) & mask);

		EnsureWindowWriterInitialized(ctx, global, local, part, arena_dp);
		auto &writer = local.writers[part];
		const uint32_t heap = TupleDataCollectionRequiredHeapBytesForChunkRow(layout, in, i);
		TupleDataCollection *store = nullptr;
		uint8_t *row = nullptr;
		AcquireWindowTdcAppendSlot(ctx, budget, writer, heap, &store, &row);
		Scatter(layout, store, row, in, i);
	}
	return SinkResultType::NEED_MORE_INPUT;
}

SinkCombineResultType
ExecWindow::FinishLocalSink(ExecCtx &ctx, OperatorSinkCombineInput &input)
{
	if (input.local_state == nullptr)
		return SinkCombineResultType::FINISHED;
	auto &global = static_cast<WindowGlobalSinkState &>(input.global_state);
	auto &local = static_cast<WindowLocalSinkState &>(*input.local_state);
	const uint32_t nparts = global.payload->partition_count;
	const dsa_pointer arena_dp =
		(global.payload != nullptr && DsaPointerIsValid(global.payload->arena_dp))
			? global.payload->arena_dp
			: (ctx.control != nullptr ? ctx.control->shared_segment_arena_root : InvalidDsaPointer);
	auto *budget = ResolveBufferState(ctx);
	for (uint32_t p = 0; p < nparts; ++p)
	{
		if (global.use_local_topk && p < local.topk_bufs.size() && local.topk_bufs[p].row_count > 0)
		{
			PruneLocalTopKBuffer(global.layout, global.partition_keys, global.n_partition_keys,
				global.order_keys, global.n_order_keys, global.window_funcs[0].kind,
				global.rank_limit, local.topk_bufs[p]);
			FlushLocalTopKBufferToWriter(ctx, global, local, p, arena_dp, budget);
		}
		if (!local.initialized[p])
			continue;
		auto &writer = local.writers[p];
		buffer::YaapSegmentedTdcSealPublish(ctx.dsa, &writer);
		auto *first_seg = writer.first.IsValid()
			? buffer::YaapSharedSegmentResolve(ctx.dsa, writer.arena_dp, writer.first) : nullptr;
		if (first_seg != nullptr)
			SpillWindowSegments(ctx, writer.arena_dp, first_seg->self_dp, false);
		const dsa_pointer node_dp = yaap::postgres::InvokePgKernelCall([&]() {
			return dsa_allocate0(ctx.dsa, sizeof(WindowChainNode));
		});
		auto *node = static_cast<WindowChainNode *>(dsa_get_address(ctx.dsa, node_dp));
		node->data_desc = yaap::postgres::InvokePgKernelCall([&]() {
			return buffer::YaapSegmentedTdcPublishDesc(ctx.dsa, writer);
		});
		uint64_t head = pg_atomic_read_u64(&global.partitions[p].chains_head);
		do { node->next = static_cast<dsa_pointer>(head); }
		while (!pg_atomic_compare_exchange_u64(&global.partitions[p].chains_head, &head, node_dp));
		local.initialized[p] = 0;
	}
	return SinkCombineResultType::FINISHED;
}

SinkFinalizeType
ExecWindow::Finalize(ExecCtx &ctx, GlobalSinkState &gstate)
{
	(void) ctx;
	auto &global = static_cast<WindowGlobalSinkState &>(gstate);
	if (global.payload != nullptr)
		global.payload->finalized = true;
	return SinkFinalizeType::READY;
}

std::unique_ptr<GlobalSourceState>
ExecWindow::GetGlobalSourceState(ExecCtx &ctx)
{
	auto state = std::make_unique<WindowGlobalSourceState>();
	state->layout = layout_;
	state->n_partition_keys = n_partition_keys_;
	state->partition_keys = state->n_partition_keys > 0 ? partition_keys_ : nullptr;

	state->n_order_keys = n_order_keys_;
	state->order_keys = state->n_order_keys > 0 ? order_keys_ : nullptr;

	state->n_window_funcs = n_window_funcs_;
	state->window_funcs = state->n_window_funcs > 0 ? window_funcs_ : nullptr;

	const dsa_pointer payload_dp = DsaPointerIsValid(shared_payload_dp_)
		? shared_payload_dp_ : LoadSharedPayloadFromDescriptor(this);
	state->payload = DsaPointerIsValid(payload_dp)
		? static_cast<WindowSharedPayload *>(dsa_get_address(ctx.dsa, payload_dp)) : nullptr;
	state->partitions = (state->payload != nullptr && DsaPointerIsValid(state->payload->partitions_dp))
		? static_cast<WindowPartitionShared *>(dsa_get_address(ctx.dsa, state->payload->partitions_dp)) : nullptr;

	if (state->layout == nullptr || state->payload == nullptr || state->partitions == nullptr)
		YAAP_ERROR("pg_yaap: window source state not initialized");
	return state;
}

std::unique_ptr<LocalSourceState>
ExecWindow::GetLocalSourceState(ExecCtx &ctx, GlobalSourceState &gstate)
{
	auto &global = static_cast<WindowGlobalSourceState &>(gstate);
	return std::make_unique<WindowLocalSourceState>(ctx.dsa, global.payload);
}

SourceResultType
ExecWindow::GetData(ExecCtx &ctx, PipelineChunk &out, OperatorSourceInput &input)
{
	auto &global = static_cast<WindowGlobalSourceState &>(input.global_state);
	auto &local = static_cast<WindowLocalSourceState &>(input.local_state);
	out.reset();
	if (local.finished || !global.payload->finalized)
		return SourceResultType::FINISHED;

	auto *budget = ResolveBufferState(ctx);
	const TupleDataLayout *layout = global.layout;

	while (out.count < PIPELINE_DEFAULT_CHUNK_SIZE)
	{
		if (PipelineCancelRequestedEvery(ctx, out.count))
			break;

		if (!local.active)
		{
			const uint32_t part = pg_atomic_fetch_add_u32(&global.payload->next_partition, 1);
			if (part >= global.payload->partition_count)
			{
				local.finished = true;
				break;
			}
			local.ReleaseCurrentPartition(false, nullptr);

			/* Pre-compute total segment bytes in this partition so concurrent
			 * workers admit partitions within half the soft limit and never
			 * deadlock holding half-pinned partitions. */
			uint64_t part_bytes = 0;
			for (dsa_pointer ndp = static_cast<dsa_pointer>(pg_atomic_read_u64(&global.partitions[part].chains_head));
				 DsaPointerIsValid(ndp);)
			{
				const auto *node = static_cast<const WindowChainNode *>(dsa_get_address(ctx.dsa, ndp));
				const auto *desc = buffer::YaapSegmentedTdcResolveDesc(ctx.dsa, node->data_desc);
				if (desc != nullptr && DsaPointerIsValid(desc->first_desc_dp))
				{
					for (dsa_pointer sdp = desc->first_desc_dp; DsaPointerIsValid(sdp);)
					{
						auto *seg = static_cast<buffer::YaapSharedSegmentDesc *>(dsa_get_address(ctx.dsa, sdp));
						part_bytes += seg->capacity;
						sdp = seg->chain_next_dp;
					}
				}
				ndp = node->next;
			}

			const uint64_t pin_cap = (budget != nullptr && budget->soft_limit > 0)
				? (budget->soft_limit / 2u) : UINT64_MAX;
			for (;;)
			{
				const uint32_t cur_pinners = pg_atomic_read_u32(&global.payload->active_pinners);
				const uint64_t cur_pinned = pg_atomic_read_u64(&global.payload->pinned_bytes);
				const bool under_pressure = budget != nullptr && buffer::YaapBufferOverSoftLimit(budget);
				const bool can_admit = (cur_pinners == 0) ||
					(!under_pressure && cur_pinned + part_bytes <= pin_cap);
				if (can_admit)
				{
					uint64_t expected_bytes = cur_pinned;
					if (pg_atomic_compare_exchange_u64(&global.payload->pinned_bytes,
						&expected_bytes, cur_pinned + part_bytes))
					{
						pg_atomic_add_fetch_u32(&global.payload->active_pinners, 1);
						local.holding_pinner_ = true;
						local.reserved_pin_bytes_ = part_bytes;
						break;
					}
					continue;
				}
				yaap::postgres::InvokePgKernelCall([]() { CHECK_FOR_INTERRUPTS(); });
				if (PipelineCancelRequested(ctx))
					return SourceResultType::FINISHED;
				pg_usleep(500L);
			}

			/* Pin all segments in this partition and collect row pointers in FIFO
			 * publication order (FinishLocalSink prepends onto chains_head in LIFO
			 * order, which otherwise reverses UNION ALL / scan chunk order when the
			 * window has no ORDER BY or equal sort keys). */
			PgVector<const WindowChainNode *> chain_nodes;
			for (dsa_pointer ndp = static_cast<dsa_pointer>(pg_atomic_read_u64(&global.partitions[part].chains_head));
				 DsaPointerIsValid(ndp);)
			{
				const auto *node = static_cast<const WindowChainNode *>(dsa_get_address(ctx.dsa, ndp));
				chain_nodes.push_back(node);
				ndp = node->next;
			}
			uint32_t seq = 0;
			for (auto it = chain_nodes.rbegin(); it != chain_nodes.rend(); ++it)
			{
				const WindowChainNode *node = *it;
				const auto *desc = buffer::YaapSegmentedTdcResolveDesc(ctx.dsa, node->data_desc);
				if (desc != nullptr && DsaPointerIsValid(desc->first_desc_dp))
				{
					for (dsa_pointer seg_dp = desc->first_desc_dp; DsaPointerIsValid(seg_dp);)
					{
						auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(
							dsa_get_address(ctx.dsa, seg_dp));
						const dsa_pointer next_seg = segment->chain_next_dp;
						WindowPinnedSeg ps{};
						ps.arena_dp = desc->arena_dp;
						ps.handle = buffer::YaapSegmentHandle{segment->arena_id, segment->segment_id, segment->generation};
						AcquireWindowSegmentRead(ctx, desc->arena_dp, segment, &ps.lease);
						ps.leased = true;
						const auto *store = static_cast<const TupleDataCollection *>(ps.lease.data);
						const uint32_t nrows = pg_atomic_read_u32(const_cast<pg_atomic_uint32 *>(&store->row_count));
						local.rows.reserve(local.rows.size() + nrows);
						for (uint32_t r = 0; r < nrows; ++r)
						{
							local.rows.push_back(WindowRowPtr{store, TupleDataCollectionGetRowConst(store, r), seq++});
						}
						local.pinned_segs.push_back(ps);
						seg_dp = next_seg;
					}
				}
			}

			if (local.rows.empty())
			{
				local.ReleaseCurrentPartition(true, budget);
				continue;
			}

			/* Sort partition by (partition_keys ASC, order_keys [asc/desc, nulls_first]) via PrefixSort */
			if (global.n_partition_keys > 0 || global.n_order_keys > 0)
			{
				static_assert(sizeof(WindowRowPtr) == sizeof(PrefixSortRowSlice),
				              "WindowRowPtr must match PrefixSortRowSlice size");
				static_assert(offsetof(WindowRowPtr, tdc) == offsetof(PrefixSortRowSlice, tdc) &&
				              offsetof(WindowRowPtr, row) == offsetof(PrefixSortRowSlice, row) &&
				              offsetof(WindowRowPtr, seq) == offsetof(PrefixSortRowSlice, seq),
				              "WindowRowPtr layout must match PrefixSortRowSlice");
				PgVector<SortKeyDesc> combined_keys;
				combined_keys.reserve(static_cast<size_t>(global.n_partition_keys) + global.n_order_keys);
				for (uint16_t k = 0; k < global.n_partition_keys; ++k)
					combined_keys.push_back(SortKeyDesc{InvalidOid, global.partition_keys[k], true, false, 0});
				for (uint16_t k = 0; k < global.n_order_keys; ++k)
					combined_keys.push_back(global.order_keys[k]);
				PrefixSortRowSlices(layout,
				                    combined_keys.data(),
				                    static_cast<uint16_t>(combined_keys.size()),
				                    reinterpret_cast<PrefixSortRowSlice *>(local.rows.data()),
				                    local.rows.size());
			}

			/* Allocate window function output arrays */
			const size_t nrows = local.rows.size();
			local.func_outputs.resize(global.n_window_funcs);
			for (uint16_t w = 0; w < global.n_window_funcs; ++w)
			{
				auto &fo = local.func_outputs[w];
				const auto bank = yaap::core::CanonicalBankType(global.window_funcs[w].out_storage_phys);
				const bool is_dec = (bank == yaap::core::PhysicalType::INT128 ||
									 (bank == yaap::core::PhysicalType::INT64 &&
									  global.window_funcs[w].out_is_decimal != 0));
				fo.nulls.assign(nrows, 0);
				if (bank == yaap::core::PhysicalType::STRING)
					fo.str_vals.resize(nrows);
				else if (bank == yaap::core::PhysicalType::FLOAT32 ||
				         bank == yaap::core::PhysicalType::FLOAT64)
					fo.double_vals.resize(nrows, 0.0);
				else if (is_dec)
					fo.wide_vals.resize(nrows, WideIntFromInt64(0));
				else
					fo.int64_vals.resize(nrows, 0);
			}

			/* Walk equal-partition-key runs and evaluate all window functions */
			bool need_peer_info = false;
			for (uint16_t w = 0; w < global.n_window_funcs; ++w)
			{
				const WindowFuncDesc &wf = global.window_funcs[w];
				if (wf.kind == WindowFuncKind::PERCENT_RANK ||
					wf.kind == WindowFuncKind::CUME_DIST ||
					wf.frame_mode == WindowFrameModeDesc::GROUPS ||
					wf.frame_exclude == WindowFrameExcludeDesc::GROUP ||
					wf.frame_exclude == WindowFrameExcludeDesc::TIES)
				{
					need_peer_info = true;
					break;
				}
			}
			WindowRunPeerInfo peer_info;
			WindowAccelScratch accel_scratch;
			size_t run_start = 0;
			while (run_start < nrows)
			{
				size_t run_end = nrows;
				if (global.n_partition_keys > 0)
				{
					run_end = run_start + 1;
					while (run_end < nrows &&
						   SameKeyColumns(layout, global.partition_keys, global.n_partition_keys,
								local.rows[run_start], local.rows[run_end]))
						++run_end;
				}
				if (need_peer_info)
					BuildRunPeerInfo(layout, global.order_keys, global.n_order_keys,
						local.rows, run_start, run_end, peer_info);
				for (uint16_t w = 0; w < global.n_window_funcs; ++w)
				{
					EvaluateWindowFuncOnRun(layout, global.order_keys, global.n_order_keys,
						global.window_funcs[w], local.rows, run_start, run_end,
						need_peer_info ? &peer_info : nullptr, accel_scratch, local.func_outputs[w]);
				}
				run_start = run_end;
			}

			local.emit_cursor = 0;
			local.active = true;
		}

		/* Stream pass-through columns + window output columns */
		while (out.count < PIPELINE_DEFAULT_CHUNK_SIZE && local.emit_cursor < local.rows.size())
		{
			const size_t idx = local.emit_cursor++;
			const uint16_t dst_row = out.count++;
			const WindowRowPtr &rp = local.rows[idx];
			Gather(layout, rp.tdc, rp.row, out, dst_row);
			for (uint16_t w = 0; w < global.n_window_funcs; ++w)
			{
				const WindowFuncDesc &wf = global.window_funcs[w];
				const auto &fo = local.func_outputs[w];
				const uint16_t slot = wf.out_chunk_slot;
				if (dst_row == 0)
				{
					out.ensure_column(slot, wf.out_storage_phys);
					/* A new output chunk: no special value until a row writes one. */
					if (wf.out_is_decimal != 0)
						out.clear_dec_special_bit(slot);
				}
				const uint8_t is_null = fo.nulls[idx];
				out.set_row_null(slot, dst_row, is_null != 0);
				const auto out_bank = yaap::core::CanonicalBankType(wf.out_storage_phys);
				if (is_null)
				{
					if (out_bank == yaap::core::PhysicalType::INT128)
						out.int128_col(slot)[dst_row] = WideIntFromInt64(0);
					else if (out_bank == yaap::core::PhysicalType::STRING)
						out.string_col(slot)[dst_row] = VecStringRef::MakeEmpty();
					continue;
				}
				if (wf.out_is_decimal != 0 &&
					(out_bank == yaap::core::PhysicalType::INT128 ||
					 out_bank == yaap::core::PhysicalType::INT64) &&
					yaap::core::IsDecimalSpecial(fo.wide_vals[idx]))
					out.set_dec_may_have_special(slot);
				switch (out_bank)
				{
					case yaap::core::PhysicalType::INT8:
						out.uint8_col(slot)[dst_row] = static_cast<uint8_t>(fo.int64_vals[idx]);
						break;
					case yaap::core::PhysicalType::INT16:
						out.int16_col(slot)[dst_row] = static_cast<int16_t>(fo.int64_vals[idx]);
						break;
					case yaap::core::PhysicalType::INT32:
						out.int32_col(slot)[dst_row] = static_cast<int32_t>(fo.int64_vals[idx]);
						break;
					case yaap::core::PhysicalType::UINT32:
						out.uint32_col(slot)[dst_row] = static_cast<uint32_t>(fo.int64_vals[idx]);
						break;
					case yaap::core::PhysicalType::INT64:
						out.int64_col(slot)[dst_row] = (wf.out_is_decimal != 0)
							? WindowDecimalTo64(fo.wide_vals[idx])
							: fo.int64_vals[idx];
						break;
					case yaap::core::PhysicalType::INT128:
						out.int128_col(slot)[dst_row] = (wf.out_is_decimal != 0)
							? WindowDecimal128(fo.wide_vals[idx])
							: fo.wide_vals[idx];
						break;
					case yaap::core::PhysicalType::FLOAT32:
						out.float32_col(slot)[dst_row] = static_cast<float>(fo.double_vals[idx]);
						break;
					case yaap::core::PhysicalType::FLOAT64:
						out.double_col(slot)[dst_row] = fo.double_vals[idx];
						break;
					case yaap::core::PhysicalType::STRING:
					{
						const auto &sv = fo.str_vals[idx];
						out.string_col(slot)[dst_row] = out.store_column_string_bytes(slot, sv.first, sv.second);
						break;
					}
					default:
						out.int64_col(slot)[dst_row] = fo.int64_vals[idx];
						break;
				}
			}
		}

		if (local.emit_cursor >= local.rows.size())
		{
			local.ReleaseCurrentPartition(true, budget);
		}
	}

	return out.count > 0 ? SourceResultType::HAVE_MORE_OUTPUT : SourceResultType::FINISHED;
}

void
ExecWindow::ReleaseAtQueryEnd(ExecCtx &ctx)
{
	if (ctx.dsa == nullptr)
		return;
	const dsa_pointer payload_dp = DsaPointerIsValid(shared_payload_dp_)
		? shared_payload_dp_
		: LoadSharedPayloadFromDescriptor(this);
	if (!DsaPointerIsValid(payload_dp))
		return;
	auto *wp = static_cast<WindowSharedPayload *>(dsa_get_address(ctx.dsa, payload_dp));
	if (wp == nullptr)
		return;
	if (DsaPointerIsValid(wp->partitions_dp))
	{
		auto *parts = static_cast<WindowPartitionShared *>(
			dsa_get_address(ctx.dsa, wp->partitions_dp));
		auto *budget = ResolveBufferState(ctx);
		if (parts != nullptr)
		{
			for (uint32_t p = 0; p < wp->partition_count; ++p)
			{
				const dsa_pointer head = static_cast<dsa_pointer>(
					pg_atomic_exchange_u64(&parts[p].chains_head, InvalidDsaPointer));
				for (dsa_pointer node_dp = head; DsaPointerIsValid(node_dp);)
				{
					auto *node = static_cast<const WindowChainNode *>(
						dsa_get_address(ctx.dsa, node_dp));
					const dsa_pointer next_node = node != nullptr ? node->next : InvalidDsaPointer;
					if (node != nullptr && DsaPointerIsValid(node->data_desc))
					{
						const auto *desc = buffer::YaapSegmentedTdcResolveDesc(ctx.dsa, node->data_desc);
						if (desc != nullptr && DsaPointerIsValid(desc->arena_dp) && budget != nullptr)
						{
							for (dsa_pointer seg_dp = desc->first_desc_dp; DsaPointerIsValid(seg_dp);)
							{
								auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(
									dsa_get_address(ctx.dsa, seg_dp));
								const dsa_pointer next_seg = segment != nullptr
									? segment->chain_next_dp
									: InvalidDsaPointer;
								if (segment != nullptr)
								{
									const buffer::YaapSegmentHandle handle{
										segment->arena_id, segment->segment_id, segment->generation};
									(void) buffer::YaapSharedSegmentRetire(
										ctx.dsa, budget, desc->arena_dp, handle, true);
								}
								seg_dp = next_seg;
							}
						}
						dsa_free(ctx.dsa, node->data_desc);
					}
					dsa_free(ctx.dsa, node_dp);
					node_dp = next_node;
				}
			}
		}
		dsa_free(ctx.dsa, wp->partitions_dp);
		wp->partitions_dp = InvalidDsaPointer;
	}
}

namespace {

struct StreamingSavedVal {
	bool           is_null = true;
	int64_t        i64 = 0;
	NumericWideInt wide = 0;
	double         f64 = 0.0;
	float          f32 = 0.0f;
	PgVector<char> str_bytes;
};

struct StreamingWinFuncState {
	int64_t                    cnt = 0;
	NumericWideInt             acc_i = 0;
	double                     acc_d = 0.0;
	DecimalFrameSum            decimal_sum{};
	bool                       has_str = false;
	PgVector<char>             best_str;
	bool                       first_captured = false;
	StreamingSavedVal          first_val;
	uint32_t                   lag_cap = 0;
	uint32_t                   lag_pos = 0;
	PgVector<StreamingSavedVal> lag_ring;
};

class StreamingWindowOperatorState final : public OperatorState {
public:
	uint64_t                        row_num = 0;
	uint64_t                        peer_start_row = 0;
	int64_t                         dense_rank = 0;
	bool                            need_order_key_cmp = false;
	bool                            has_prev_order_key = false;
	PgVector<StreamingSavedVal>     prev_order_keys;
	PgVector<StreamingWinFuncState> func_states;
};

static inline double
ReadChunkAsDouble(const TupleDataLayout *layout,
                  uint16_t col_idx,
                  const PipelineChunk &chunk,
                  uint16_t row,
                  bool &is_null)
{
	const TdcColumnDesc &col = layout->columns[col_idx];
	const uint16_t slot = col.src_col_idx;
	if (chunk.is_null(slot, row))
	{
		is_null = true;
		return 0.0;
	}
	is_null = false;
	switch (col.kind)
	{
		case TdcColumnKind::UINT8:   return static_cast<double>(chunk.get_uint8(slot, row));
		case TdcColumnKind::INT16:   return static_cast<double>(chunk.get_int16(slot, row));
		case TdcColumnKind::INT32:   return static_cast<double>(chunk.get_int32(slot, row));
		case TdcColumnKind::UINT32:  return static_cast<double>(chunk.get_uint32(slot, row));
		case TdcColumnKind::INT64:
		{
			const int64_t v = chunk.get_int64(slot, row);
			if ((col.flags & kTdcColFlagIsDecimal) != 0 && col.numeric_scale > 0)
				return static_cast<double>(v) / std::pow(10.0, static_cast<double>(col.numeric_scale));
			return static_cast<double>(v);
		}
		case TdcColumnKind::INT128:
		{
			const NumericWideInt v = chunk.get_int128(slot, row);
			if ((col.flags & kTdcColFlagIsDecimal) != 0 && col.numeric_scale > 0)
				return static_cast<double>(v) / std::pow(10.0, static_cast<double>(col.numeric_scale));
			return static_cast<double>(v);
		}
		case TdcColumnKind::FLOAT32: return static_cast<double>(chunk.get_float32(slot, row));
		case TdcColumnKind::FLOAT64: return chunk.get_double(slot, row);
		default:
			is_null = true;
			return 0.0;
	}
}

static inline NumericWideInt
ReadChunkAsWideInt(const TupleDataLayout *layout,
                   uint16_t col_idx,
                   const PipelineChunk &chunk,
                   uint16_t row,
                   bool &is_null)
{
	const TdcColumnDesc &col = layout->columns[col_idx];
	const uint16_t slot = col.src_col_idx;
	if (chunk.is_null(slot, row))
	{
		is_null = true;
		return WideIntFromInt64(0);
	}
	is_null = false;
	switch (col.kind)
	{
		case TdcColumnKind::UINT8:   return WideIntFromInt64(static_cast<int64_t>(chunk.get_uint8(slot, row)));
		case TdcColumnKind::INT16:   return WideIntFromInt64(static_cast<int64_t>(chunk.get_int16(slot, row)));
		case TdcColumnKind::INT32:   return WideIntFromInt64(static_cast<int64_t>(chunk.get_int32(slot, row)));
		case TdcColumnKind::UINT32:  return WideIntFromInt64(static_cast<int64_t>(chunk.get_uint32(slot, row)));
		case TdcColumnKind::INT64:
		{
			const int64_t v = chunk.get_int64(slot, row);
			if ((col.flags & kTdcColFlagIsDecimal) != 0)
				return yaap::core::DecimalWiden(v);
			return WideIntFromInt64(v);
		}
		case TdcColumnKind::INT128:  return chunk.get_int128(slot, row);
		case TdcColumnKind::FLOAT32: return static_cast<NumericWideInt>(chunk.get_float32(slot, row));
		case TdcColumnKind::FLOAT64: return static_cast<NumericWideInt>(chunk.get_double(slot, row));
		default:
			is_null = true;
			return WideIntFromInt64(0);
	}
}

static inline int64_t
ReadChunkAsInt64(const TupleDataLayout *layout,
                 uint16_t col_idx,
                 const PipelineChunk &chunk,
                 uint16_t row,
                 bool &is_null)
{
	const TdcColumnDesc &col = layout->columns[col_idx];
	const uint16_t slot = col.src_col_idx;
	if (chunk.is_null(slot, row))
	{
		is_null = true;
		return 0;
	}
	is_null = false;
	switch (col.kind)
	{
		case TdcColumnKind::UINT8:   return static_cast<int64_t>(chunk.get_uint8(slot, row));
		case TdcColumnKind::INT16:   return static_cast<int64_t>(chunk.get_int16(slot, row));
		case TdcColumnKind::INT32:   return static_cast<int64_t>(chunk.get_int32(slot, row));
		case TdcColumnKind::UINT32:  return static_cast<int64_t>(chunk.get_uint32(slot, row));
		case TdcColumnKind::INT64:   return chunk.get_int64(slot, row);
		case TdcColumnKind::INT128:  return static_cast<int64_t>(chunk.get_int128(slot, row));
		case TdcColumnKind::FLOAT32: return static_cast<int64_t>(chunk.get_float32(slot, row));
		case TdcColumnKind::FLOAT64: return static_cast<int64_t>(chunk.get_double(slot, row));
		default:
			is_null = true;
			return 0;
	}
}

static inline void
ReadChunkAsString(const TupleDataLayout *layout,
                  uint16_t col_idx,
                  const PipelineChunk &chunk,
                  uint16_t row,
                  const char *&out_ptr,
                  uint32_t &out_len,
                  bool &is_null)
{
	const TdcColumnDesc &col = layout->columns[col_idx];
	const uint16_t slot = col.src_col_idx;
	if (chunk.is_null(slot, row))
	{
		is_null = true;
		out_ptr = nullptr;
		out_len = 0;
		return;
	}
	is_null = false;
	const VecStringRef ref = chunk.get_string_ref(slot, row);
	out_ptr = chunk.get_string_ptr(slot, row);
	out_len = ref.len;
}

static inline void
SaveChunkColumnForOrderKey(const TupleDataLayout *layout,
                           uint16_t col_idx,
                           const PipelineChunk &chunk,
                           uint16_t row,
                           StreamingSavedVal &dst)
{
	const TdcColumnDesc &col = layout->columns[col_idx];
	const uint16_t slot = col.src_col_idx;
	if (chunk.is_null(slot, row))
	{
		dst.is_null = true;
		return;
	}
	dst.is_null = false;
	switch (col.kind)
	{
		case TdcColumnKind::UINT8:   dst.i64 = static_cast<int64_t>(chunk.get_uint8(slot, row)); break;
		case TdcColumnKind::INT16:   dst.i64 = static_cast<int64_t>(chunk.get_int16(slot, row)); break;
		case TdcColumnKind::INT32:   dst.i64 = static_cast<int64_t>(chunk.get_int32(slot, row)); break;
		case TdcColumnKind::UINT32:  dst.i64 = static_cast<int64_t>(chunk.get_uint32(slot, row)); break;
		case TdcColumnKind::INT64:   dst.i64 = chunk.get_int64(slot, row); break;
		case TdcColumnKind::INT128:  dst.wide = chunk.get_int128(slot, row); break;
		case TdcColumnKind::FLOAT32: dst.f32 = chunk.get_float32(slot, row); break;
		case TdcColumnKind::FLOAT64: dst.f64 = chunk.get_double(slot, row); break;
		case TdcColumnKind::STRING_REF:
		{
			const VecStringRef ref = chunk.get_string_ref(slot, row);
			const char *ptr = chunk.get_string_ptr(slot, row);
			dst.str_bytes.assign(ptr, ptr + ref.len);
			break;
		}
	}
}

static inline bool
SameOrderKeyAsSaved(const TupleDataLayout *layout,
                    const SortKeyDesc *order_keys,
                    uint16_t n_order_keys,
                    const PipelineChunk &chunk,
                    uint16_t row,
                    const PgVector<StreamingSavedVal> &prev)
{
	for (uint16_t k = 0; k < n_order_keys; ++k)
	{
		const SortKeyDesc &sk = order_keys[k];
		const TdcColumnDesc &col = layout->columns[sk.col_idx];
		const uint16_t slot = col.src_col_idx;
		const bool cur_null = chunk.is_null(slot, row);
		const bool prev_null = prev[k].is_null;
		if (cur_null || prev_null)
		{
			if (cur_null != prev_null)
				return false;
			continue;
		}
		switch (col.kind)
		{
			case TdcColumnKind::UINT8:
				if (static_cast<int64_t>(chunk.get_uint8(slot, row)) != prev[k].i64)
					return false;
				break;
			case TdcColumnKind::INT16:
				if (static_cast<int64_t>(chunk.get_int16(slot, row)) != prev[k].i64)
					return false;
				break;
			case TdcColumnKind::INT32:
				if (static_cast<int64_t>(chunk.get_int32(slot, row)) != prev[k].i64)
					return false;
				break;
			case TdcColumnKind::UINT32:
				if (static_cast<int64_t>(chunk.get_uint32(slot, row)) != prev[k].i64)
					return false;
				break;
			case TdcColumnKind::INT64:
				if (chunk.get_int64(slot, row) != prev[k].i64)
					return false;
				break;
			case TdcColumnKind::INT128:
				if (chunk.get_int128(slot, row) != prev[k].wide)
					return false;
				break;
			case TdcColumnKind::FLOAT32:
				if (::yaap::core::kernels::CompareFloatPg(chunk.get_float32(slot, row), prev[k].f32) != 0)
					return false;
				break;
			case TdcColumnKind::FLOAT64:
				if (::yaap::core::kernels::CompareDoublePg(chunk.get_double(slot, row), prev[k].f64) != 0)
					return false;
				break;
			case TdcColumnKind::STRING_REF:
			{
				const VecStringRef ref = chunk.get_string_ref(slot, row);
				const char *ptr = chunk.get_string_ptr(slot, row);
				if (CompareSortStrings(ptr, ref.len,
				                       prev[k].str_bytes.data(),
				                       static_cast<uint32_t>(prev[k].str_bytes.size()),
				                       col.flags, sk.collation_oid) != 0)
					return false;
				break;
			}
		}
	}
	return true;
}

static inline void
SaveChunkValueForFunc(const TupleDataLayout *layout,
                      uint16_t col_idx,
                      const WindowFuncDesc &wf,
                      const PipelineChunk &chunk,
                      uint16_t row,
                      StreamingSavedVal &dst)
{
	using yaap::core::PhysicalType;
	const PhysicalType out_bank = yaap::core::CanonicalBankType(wf.out_storage_phys);
	bool is_null = false;
	if (out_bank == PhysicalType::STRING)
	{
		const char *p = nullptr;
		uint32_t len = 0;
		ReadChunkAsString(layout, col_idx, chunk, row, p, len, is_null);
		dst.is_null = is_null;
		if (!is_null)
			dst.str_bytes.assign(p, p + len);
	}
	else if (out_bank == PhysicalType::FLOAT32 || out_bank == PhysicalType::FLOAT64)
	{
		dst.f64 = ReadChunkAsDouble(layout, col_idx, chunk, row, is_null);
		dst.is_null = is_null;
	}
	else if (out_bank == PhysicalType::INT128 ||
	         (out_bank == PhysicalType::INT64 && wf.out_is_decimal != 0))
	{
		dst.wide = ReadChunkAsWideInt(layout, col_idx, chunk, row, is_null);
		dst.is_null = is_null;
	}
	else
	{
		dst.i64 = ReadChunkAsInt64(layout, col_idx, chunk, row, is_null);
		dst.is_null = is_null;
	}
}

static inline void
WriteStreamingWindowOutput(PipelineChunk &chunk,
                           const WindowFuncDesc &wf,
                           uint16_t dst_row,
                           bool is_null,
                           int64_t i64_val,
                           NumericWideInt wide_val,
                           double f64_val,
                           const char *str_ptr,
                           uint32_t str_len)
{
	const uint16_t slot = wf.out_chunk_slot;
	chunk.set_row_null(slot, dst_row, is_null);
	const auto out_bank = yaap::core::CanonicalBankType(wf.out_storage_phys);
	if (is_null)
	{
		if (out_bank == yaap::core::PhysicalType::INT128)
			chunk.int128_col(slot)[dst_row] = WideIntFromInt64(0);
		else if (out_bank == yaap::core::PhysicalType::STRING)
			chunk.string_col(slot)[dst_row] = VecStringRef::MakeEmpty();
		return;
	}
	if (wf.out_is_decimal != 0 &&
	    (out_bank == yaap::core::PhysicalType::INT128 ||
	     out_bank == yaap::core::PhysicalType::INT64) &&
	    yaap::core::IsDecimalSpecial(wide_val))
		chunk.set_dec_may_have_special(slot);

	switch (out_bank)
	{
		case yaap::core::PhysicalType::INT8:
			chunk.uint8_col(slot)[dst_row] = static_cast<uint8_t>(i64_val);
			break;
		case yaap::core::PhysicalType::INT16:
			chunk.int16_col(slot)[dst_row] = static_cast<int16_t>(i64_val);
			break;
		case yaap::core::PhysicalType::INT32:
			chunk.int32_col(slot)[dst_row] = static_cast<int32_t>(i64_val);
			break;
		case yaap::core::PhysicalType::UINT32:
			chunk.uint32_col(slot)[dst_row] = static_cast<uint32_t>(i64_val);
			break;
		case yaap::core::PhysicalType::INT64:
			chunk.int64_col(slot)[dst_row] = (wf.out_is_decimal != 0)
				? WindowDecimalTo64(wide_val)
				: i64_val;
			break;
		case yaap::core::PhysicalType::INT128:
			chunk.int128_col(slot)[dst_row] = (wf.out_is_decimal != 0)
				? WindowDecimal128(wide_val)
				: wide_val;
			break;
		case yaap::core::PhysicalType::FLOAT32:
			chunk.float32_col(slot)[dst_row] = static_cast<float>(f64_val);
			break;
		case yaap::core::PhysicalType::FLOAT64:
			chunk.double_col(slot)[dst_row] = f64_val;
			break;
		case yaap::core::PhysicalType::STRING:
			chunk.string_col(slot)[dst_row] = chunk.store_column_string_bytes(slot, str_ptr, str_len);
			break;
		default:
			chunk.int64_col(slot)[dst_row] = i64_val;
			break;
	}
}

}  /* namespace */

std::unique_ptr<OperatorState>
ExecStreamingWindow::GetOperatorState(ExecCtx &ctx)
{
	(void) ctx;
	auto state = std::make_unique<StreamingWindowOperatorState>();
	state->func_states.resize(n_window_funcs_);
	for (uint16_t w = 0; w < n_window_funcs_; ++w)
	{
		const WindowFuncDesc &wf = window_funcs_[w];
		if (wf.kind == WindowFuncKind::RANK || wf.kind == WindowFuncKind::DENSE_RANK)
			state->need_order_key_cmp = true;
		if (wf.kind == WindowFuncKind::LAG && wf.lag_offset > 0)
		{
			state->func_states[w].lag_cap = static_cast<uint32_t>(wf.lag_offset);
			state->func_states[w].lag_ring.resize(state->func_states[w].lag_cap);
		}
	}
	if (state->need_order_key_cmp && n_order_keys_ > 0)
		state->prev_order_keys.resize(n_order_keys_);
	return state;
}

OperatorResultType
ExecStreamingWindow::ExecuteInPlace(ExecCtx &ctx, PipelineChunk &chunk, OperatorState &op_state)
{
	(void) ctx;
	if (chunk.count == 0)
		return OperatorResultType::NEED_MORE_INPUT;
	if (layout_ == nullptr)
		YAAP_ERROR("pg_yaap: streaming window layout missing");

	auto &st = static_cast<StreamingWindowOperatorState &>(op_state);
	for (uint16_t w = 0; w < n_window_funcs_; ++w)
	{
		const WindowFuncDesc &wf = window_funcs_[w];
		chunk.ensure_column(wf.out_chunk_slot, wf.out_storage_phys);
		if (wf.out_is_decimal != 0)
			chunk.clear_dec_special_bit(wf.out_chunk_slot);
	}

	for (uint16_t r = 0; r < chunk.count; ++r)
	{
		++st.row_num;
		if (st.need_order_key_cmp)
		{
			if (!st.has_prev_order_key ||
			    !SameOrderKeyAsSaved(layout_, order_keys_, n_order_keys_, chunk, r, st.prev_order_keys))
			{
				st.peer_start_row = st.row_num;
				++st.dense_rank;
				for (uint16_t k = 0; k < n_order_keys_; ++k)
					SaveChunkColumnForOrderKey(layout_, order_keys_[k].col_idx, chunk, r, st.prev_order_keys[k]);
				st.has_prev_order_key = true;
			}
		}

		for (uint16_t w = 0; w < n_window_funcs_; ++w)
		{
			const WindowFuncDesc &wf = window_funcs_[w];
			StreamingWinFuncState &fs = st.func_states[w];

			switch (wf.kind)
			{
				case WindowFuncKind::ROW_NUMBER:
					WriteStreamingWindowOutput(chunk, wf, r, false,
					                           static_cast<int64_t>(st.row_num), 0, 0.0, nullptr, 0);
					break;

				case WindowFuncKind::RANK:
					WriteStreamingWindowOutput(chunk, wf, r, false,
					                           static_cast<int64_t>(st.peer_start_row), 0, 0.0, nullptr, 0);
					break;

				case WindowFuncKind::DENSE_RANK:
					WriteStreamingWindowOutput(chunk, wf, r, false,
					                           st.dense_rank, 0, 0.0, nullptr, 0);
					break;

				case WindowFuncKind::FIRST_VALUE:
				{
					if (!fs.first_captured)
					{
						SaveChunkValueForFunc(layout_, wf.arg_col_idx, wf, chunk, r, fs.first_val);
						fs.first_captured = true;
					}
					WriteStreamingWindowOutput(
						chunk, wf, r, fs.first_val.is_null,
						fs.first_val.i64, fs.first_val.wide, fs.first_val.f64,
						fs.first_val.str_bytes.data(),
						static_cast<uint32_t>(fs.first_val.str_bytes.size()));
					break;
				}

				case WindowFuncKind::LAG:
				{
					if (wf.lag_offset == 0)
					{
						StreamingSavedVal cur{};
						SaveChunkValueForFunc(layout_, wf.arg_col_idx, wf, chunk, r, cur);
						WriteStreamingWindowOutput(
							chunk, wf, r, cur.is_null,
							cur.i64, cur.wide, cur.f64,
							cur.str_bytes.data(),
							static_cast<uint32_t>(cur.str_bytes.size()));
						break;
					}
					if (st.row_num <= static_cast<uint64_t>(wf.lag_offset))
					{
						if (wf.default_col_idx != UINT16_MAX)
						{
							StreamingSavedVal def{};
							SaveChunkValueForFunc(layout_, wf.default_col_idx, wf, chunk, r, def);
							WriteStreamingWindowOutput(
								chunk, wf, r, def.is_null,
								def.i64, def.wide, def.f64,
								def.str_bytes.data(),
								static_cast<uint32_t>(def.str_bytes.size()));
						}
						else
						{
							WriteStreamingWindowOutput(chunk, wf, r, true, 0, 0, 0.0, nullptr, 0);
						}
					}
					else
					{
						const StreamingSavedVal &lagged = fs.lag_ring[fs.lag_pos];
						WriteStreamingWindowOutput(
							chunk, wf, r, lagged.is_null,
							lagged.i64, lagged.wide, lagged.f64,
							lagged.str_bytes.data(),
							static_cast<uint32_t>(lagged.str_bytes.size()));
					}
					SaveChunkValueForFunc(layout_, wf.arg_col_idx, wf, chunk, r, fs.lag_ring[fs.lag_pos]);
					fs.lag_pos = (fs.lag_pos + 1u) % fs.lag_cap;
					break;
				}

				case WindowFuncKind::COUNT:
				case WindowFuncKind::SUM:
				case WindowFuncKind::AVG:
				case WindowFuncKind::MIN:
				case WindowFuncKind::MAX:
				{
					bool passes_filter = true;
					if (wf.filter_col_idx != UINT16_MAX)
					{
						const uint16_t fslot = layout_->columns[wf.filter_col_idx].src_col_idx;
						passes_filter = !chunk.is_null(fslot, r) && (chunk.get_uint8(fslot, r) != 0);
					}
					const auto out_bank = yaap::core::CanonicalBankType(wf.out_storage_phys);
					const bool is_double_out =
						(out_bank == yaap::core::PhysicalType::FLOAT32 ||
						 out_bank == yaap::core::PhysicalType::FLOAT64);
					const bool is_string_out = (out_bank == yaap::core::PhysicalType::STRING);
					const bool is_numeric_out =
						(out_bank == yaap::core::PhysicalType::INT128 ||
						 (out_bank == yaap::core::PhysicalType::INT64 && wf.out_is_decimal != 0));
					const bool is_decimal_sum =
						is_numeric_out && (wf.kind == WindowFuncKind::SUM || wf.kind == WindowFuncKind::AVG);

					if (passes_filter)
					{
						if (wf.kind == WindowFuncKind::COUNT)
						{
							if (wf.arg_col_idx == UINT16_MAX ||
							    !chunk.is_null(layout_->columns[wf.arg_col_idx].src_col_idx, r))
								++fs.cnt;
						}
						else if (is_string_out)
						{
							const char *p = nullptr;
							uint32_t len = 0;
							bool is_null = false;
							ReadChunkAsString(layout_, wf.arg_col_idx, chunk, r, p, len, is_null);
							if (!is_null)
							{
								if (!fs.has_str)
								{
									fs.best_str.assign(p, p + len);
									fs.has_str = true;
								}
								else
								{
									const uint8_t cflags = layout_->columns[wf.arg_col_idx].flags;
									const int cmp = CompareSortStrings(
										p, len,
										fs.best_str.data(),
										static_cast<uint32_t>(fs.best_str.size()),
										cflags, wf.arg_collation_oid);
									if ((wf.kind == WindowFuncKind::MIN && cmp < 0) ||
									    (wf.kind == WindowFuncKind::MAX && cmp > 0))
										fs.best_str.assign(p, p + len);
								}
								++fs.cnt;
							}
						}
						else if (is_double_out)
						{
							bool is_null = false;
							const double v = ReadChunkAsDouble(layout_, wf.arg_col_idx, chunk, r, is_null);
							if (!is_null)
							{
								if (fs.cnt == 0)
									fs.acc_d = v;
								else if (wf.kind == WindowFuncKind::SUM || wf.kind == WindowFuncKind::AVG)
									fs.acc_d += v;
								else if (wf.kind == WindowFuncKind::MIN)
								{
									if (::yaap::core::kernels::CompareDoublePg(v, fs.acc_d) < 0)
										fs.acc_d = v;
								}
								else if (wf.kind == WindowFuncKind::MAX)
								{
									if (::yaap::core::kernels::CompareDoublePg(v, fs.acc_d) > 0)
										fs.acc_d = v;
								}
								++fs.cnt;
							}
						}
						else
						{
							bool is_null = false;
							const NumericWideInt v = ReadChunkAsWideInt(layout_, wf.arg_col_idx, chunk, r, is_null);
							if (!is_null)
							{
								if (is_decimal_sum)
								{
									if (WindowFoldDecimalSum(fs.decimal_sum, v))
										fs.decimal_sum.AddFinite(v);
								}
								else
								{
									if (fs.cnt == 0)
										fs.acc_i = v;
									else if (wf.kind == WindowFuncKind::SUM || wf.kind == WindowFuncKind::AVG)
										fs.acc_i += v;
									else if (wf.kind == WindowFuncKind::MIN)
										fs.acc_i = (v < fs.acc_i) ? v : fs.acc_i;
									else if (wf.kind == WindowFuncKind::MAX)
										fs.acc_i = (v > fs.acc_i) ? v : fs.acc_i;
								}
								++fs.cnt;
							}
						}
					}

					if (wf.kind == WindowFuncKind::COUNT)
					{
						WriteStreamingWindowOutput(chunk, wf, r, false, fs.cnt, 0, 0.0, nullptr, 0);
					}
					else if (fs.cnt == 0 && !(is_decimal_sum && !fs.decimal_sum.Empty()))
					{
						WriteStreamingWindowOutput(chunk, wf, r, true, 0, 0, 0.0, nullptr, 0);
					}
					else if (is_string_out)
					{
						WriteStreamingWindowOutput(chunk, wf, r, false, 0, 0, 0.0,
						                           fs.best_str.data(),
						                           static_cast<uint32_t>(fs.best_str.size()));
					}
					else if (is_double_out)
					{
						const double res = (wf.kind == WindowFuncKind::AVG)
							? (fs.acc_d / static_cast<double>(fs.cnt))
							: fs.acc_d;
						WriteStreamingWindowOutput(chunk, wf, r, false, 0, 0, res, nullptr, 0);
					}
					else if (is_decimal_sum)
					{
						const NumericWideInt res = fs.decimal_sum.HasSpecial()
							? fs.decimal_sum.SumResult()
							: DecimalFrameAverage(wf, fs.decimal_sum.sum, fs.decimal_sum.finite,
							                      wf.kind == WindowFuncKind::AVG);
						WriteStreamingWindowOutput(chunk, wf, r, false, 0, res, 0.0, nullptr, 0);
					}
					else
					{
						const NumericWideInt res = (wf.kind == WindowFuncKind::AVG)
							? DecimalFrameAverage(wf, fs.acc_i, fs.cnt, true)
							: fs.acc_i;
						WriteStreamingWindowOutput(chunk, wf, r, false,
						                           static_cast<int64_t>(res), res, 0.0, nullptr, 0);
					}
					break;
				}

				default:
					YAAP_ERROR("pg_yaap: unsupported window function kind %u in ExecStreamingWindow",
					           static_cast<unsigned>(wf.kind));
			}
		}
	}

	return OperatorResultType::HAVE_MORE_OUTPUT;
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
