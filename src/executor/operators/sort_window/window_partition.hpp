#pragma once

/*
 * operators/sort_window/window_partition.hpp
 *
 * Partition key hashing, segmented TDC partition writer & reader helpers,
 * collation-aware row/column comparisons, and typed row accessors for Window
 * execution.
 */

extern "C" {
#include "postgres.h"
#include "utils/varlena.h"
}

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "functions/kernels/kernel_common.hpp"
#include "operators/sort_window/exec_window.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"
#include "runtime/dsm_control.hpp"
#include "types/temporal_compare.hpp"
#include "types/varnumeric_compare.hpp"

namespace pg_yaap::pipeline::window_detail {

struct WindowChainNode {
	dsa_pointer data_desc;
	dsa_pointer next;
};

inline buffer::YaapBufferSharedState *
ResolveWindowBufferState(const ExecCtx &ctx)
{
	if (ctx.control == nullptr || !DsaPointerIsValid(ctx.control->buffer_state_root))
		return nullptr;
	return static_cast<buffer::YaapBufferSharedState *>(
		dsa_get_address(ctx.dsa, ctx.control->buffer_state_root));
}

uint64_t HashChunkPartitionKeys(const TupleDataLayout *layout,
                                const uint16_t *part_keys,
                                uint16_t n_part_keys,
                                const PipelineChunk &in,
                                uint16_t row);

uint64_t HashTdcRowPartitionKeys(const TupleDataLayout *layout,
                                 const uint16_t *part_keys,
                                 uint16_t n_part_keys,
                                 const TupleDataCollection *tdc,
                                 const uint8_t *row,
                                 uint64_t seed);

void RepartitionOversizedWindowBucket(ExecCtx &ctx,
                                      const WindowGlobalSourceState &global,
                                      WindowLocalSourceState &local,
                                      const PgVector<std::pair<dsa_pointer, dsa_pointer>> &input_chains,
                                      uint32_t rehash_depth,
                                      PgVector<WindowPendingSubPart> &out_sub_parts);

buffer::YaapSpillStore *EnsureWindowSpillStore(ExecCtx &ctx,
                                               std::optional<buffer::YaapSpillStore> &slot);

void SpillWindowSegments(ExecCtx &ctx,
                         dsa_pointer arena_dp,
                         dsa_pointer first_desc_dp,
                         bool force,
                         buffer::YaapSpillStore *shared_spill = nullptr);

void AcquireWindowSegmentRead(ExecCtx &ctx,
                              dsa_pointer arena_dp,
                              buffer::YaapSharedSegmentDesc *segment,
                              buffer::YaapSharedSegmentReadLease *lease,
                              buffer::YaapSpillStore *shared_spill = nullptr);

void EnsureWindowWriterInitialized(ExecCtx &ctx,
                                   const WindowGlobalSinkState &global,
                                   WindowLocalSinkState &local,
                                   uint32_t part,
                                   dsa_pointer arena_dp,
                                   uint32_t first_row_heap = 0);

void AcquireWindowTdcAppendSlot(ExecCtx &ctx,
                                buffer::YaapBufferSharedState *budget,
                                WindowLocalSinkState &local,
                                uint32_t part,
                                uint32_t heap,
                                TupleDataCollection **out_store,
                                uint8_t **out_row,
                                buffer::YaapSpillStore *shared_spill = nullptr);

inline int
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
	const uint32_t min_len = std::min(lhs_len, rhs_len);
	int cmp = min_len > 0 ? std::memcmp(lptr, rptr, min_len) : 0;
	if (cmp != 0)
		return cmp < 0 ? -1 : 1;
	return (lhs_len < rhs_len) ? -1 : (lhs_len > rhs_len ? 1 : 0);
}

inline int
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

inline bool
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

inline bool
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

inline double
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

inline NumericWideInt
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

inline int64_t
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

inline void
ReadRowAsString(const TupleDataLayout *layout,
                uint16_t col_idx,
                const WindowRowPtr &r,
                const char *&out_ptr,
                uint32_t &out_len,
                bool &is_null)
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
	/* Resolve through the ref stored in the row so inline strings hand out a
	 * pointer into the live row rather than a stack temporary. */
	const TdcStringRef &ref = *reinterpret_cast<const TdcStringRef *>(r.row + col.offset);
	out_ptr = TdcStringRefDataPtr(ref, reinterpret_cast<const char *>(TupleDataCollectionHeapConst(r.tdc)));
	out_len = ref.len;
}

void CopyRowValueToOutput(const TupleDataLayout *layout,
                          uint16_t src_col_idx,
                          const WindowRowPtr &src_row,
                          yaap::core::PhysicalType out_phys,
                          bool out_is_decimal,
                          WindowFuncOutputCol &dst,
                          size_t dst_idx);

}  // namespace pg_yaap::pipeline::window_detail
