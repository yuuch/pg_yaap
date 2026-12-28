#include "buffer_manager/yaap_buffer_shared.hpp"
#include "common/dsa_allocation.hpp"
#include "common/memory.hpp"
#include "functions/kernels/kernel_common.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"
#include "row_store/prefix_sort.hpp"
#include "row_store/tuple_data_collection.hpp"
#include "row_store/tuple_data_ops_internal.hpp"
#include "types/temporal_compare.hpp"
#include "types/varnumeric_compare.hpp"

extern "C" {
#include "utils/errcodes.h"
}

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace pg_yaap {
namespace pipeline {

using namespace tuple_ops_detail;

namespace {

static inline bool
ListAggFilterPasses(const TdcAggregateDesc &agg, const PipelineChunk &chunk, uint16_t row_idx) noexcept
{
	if (agg.filter_col_idx == UINT16_MAX)
		return true;
	const uint16_t s = agg.filter_col_idx;
	if (chunk.is_null(s, row_idx))
		return false;
	return chunk.get_uint8(s, row_idx) != 0;
}

static inline uint32_t
TrimTrailingAsciiSpaces(const char *p, uint32_t len) noexcept
{
	if (p == nullptr)
		return len;
	while (len > 0 && p[len - 1] == ' ')
		--len;
	return len;
}

static inline uint32_t
SerializedSlotByteSize(TdcColumnKind kind,
                       const PipelineChunk &chunk,
                       uint16_t slot,
                       uint16_t row_idx,
                       bool is_null) noexcept
{
	if (is_null)
		return 0;
	switch (kind)
	{
		case TdcColumnKind::UINT8:      return 1;
		case TdcColumnKind::INT16:      return 2;
		case TdcColumnKind::INT32:      return 4;
		case TdcColumnKind::UINT32:     return 4;
		case TdcColumnKind::INT64:      return 8;
		case TdcColumnKind::INT128:     return sizeof(NumericWideInt);
		case TdcColumnKind::FLOAT32:    return 4;
		case TdcColumnKind::FLOAT64:    return 8;
		case TdcColumnKind::STRING_REF:
			return 4u + chunk.get_string_ref(slot, row_idx).len;
	}
	return 0;
}

static inline void
AppendSerializedSlot(uint8_t *&dst,
                     TdcColumnKind kind,
                     const PipelineChunk &chunk,
                     uint16_t slot,
                     uint16_t row_idx,
                     bool is_null) noexcept
{
	if (is_null)
		return;
	const uint16_t s = slot;
	switch (kind)
	{
		case TdcColumnKind::UINT8:
		{
			const uint8_t v = chunk.get_uint8(s, row_idx);
			std::memcpy(dst, &v, 1);
			dst += 1;
			return;
		}
		case TdcColumnKind::INT16:
		{
			const int16_t v = chunk.get_int16(s, row_idx);
			std::memcpy(dst, &v, 2);
			dst += 2;
			return;
		}
		case TdcColumnKind::INT32:
		{
			const int32_t v = chunk.get_int32(s, row_idx);
			std::memcpy(dst, &v, 4);
			dst += 4;
			return;
		}
		case TdcColumnKind::UINT32:
		{
			const uint32_t v = chunk.get_uint32(s, row_idx);
			std::memcpy(dst, &v, 4);
			dst += 4;
			return;
		}
		case TdcColumnKind::INT64:
		{
			const int64_t v = chunk.get_int64(s, row_idx);
			std::memcpy(dst, &v, 8);
			dst += 8;
			return;
		}
		case TdcColumnKind::INT128:
		{
			const NumericWideInt v = chunk.get_int128(s, row_idx);
			std::memcpy(dst, &v, sizeof(v));
			dst += sizeof(v);
			return;
		}
		case TdcColumnKind::FLOAT32:
		{
			const float v = chunk.get_float32(s, row_idx);
			std::memcpy(dst, &v, 4);
			dst += 4;
			return;
		}
		case TdcColumnKind::FLOAT64:
		{
			const double v = chunk.get_double(s, row_idx);
			std::memcpy(dst, &v, 8);
			dst += 8;
			return;
		}
		case TdcColumnKind::STRING_REF:
		{
			const VecStringRef ref = chunk.get_string_ref(s, row_idx);
			const char *ptr = chunk.get_string_ptr(s, row_idx);
			std::memcpy(dst, &ref.len, 4);
			dst += 4;
			if (ref.len > 0 && ptr != nullptr)
				std::memcpy(dst, ptr, ref.len);
			dst += ref.len;
			return;
		}
	}
}

struct SerializedValRef {
	bool          is_null = false;
	const uint8_t *raw = nullptr;
	uint32_t      len = 0;
};

static inline SerializedValRef
ReadSerializedSlot(const uint8_t *&cursor, TdcColumnKind kind, bool is_null) noexcept
{
	SerializedValRef out{};
	out.is_null = is_null;
	if (is_null)
		return out;
	switch (kind)
	{
		case TdcColumnKind::UINT8:   out.raw = cursor; out.len = 1; cursor += 1; break;
		case TdcColumnKind::INT16:   out.raw = cursor; out.len = 2; cursor += 2; break;
		case TdcColumnKind::INT32:   out.raw = cursor; out.len = 4; cursor += 4; break;
		case TdcColumnKind::UINT32:  out.raw = cursor; out.len = 4; cursor += 4; break;
		case TdcColumnKind::INT64:   out.raw = cursor; out.len = 8; cursor += 8; break;
		case TdcColumnKind::INT128:  out.raw = cursor; out.len = sizeof(NumericWideInt); cursor += sizeof(NumericWideInt); break;
		case TdcColumnKind::FLOAT32: out.raw = cursor; out.len = 4; cursor += 4; break;
		case TdcColumnKind::FLOAT64: out.raw = cursor; out.len = 8; cursor += 8; break;
		case TdcColumnKind::STRING_REF:
		{
			uint32_t len = 0;
			std::memcpy(&len, cursor, 4);
			cursor += 4;
			out.raw = cursor;
			out.len = len;
			cursor += len;
			break;
		}
	}
	return out;
}

static int
CompareSerializedOrderVal(const SerializedValRef &a,
                          const SerializedValRef &b,
                          const TdcAggOrderKeyDesc &ok)
{
	if (a.is_null || b.is_null)
	{
		if (a.is_null && b.is_null)
			return 0;
		if (a.is_null)
			return ok.nulls_first ? -1 : 1;
		return ok.nulls_first ? 1 : -1;
	}

	int cmp = 0;
	switch (ok.col_kind)
	{
		case TdcColumnKind::UINT8:
		{
			uint8_t va = 0, vb = 0;
			std::memcpy(&va, a.raw, 1);
			std::memcpy(&vb, b.raw, 1);
			cmp = (va < vb) ? -1 : (va > vb ? 1 : 0);
			break;
		}
		case TdcColumnKind::INT16:
		{
			int16_t va = 0, vb = 0;
			std::memcpy(&va, a.raw, 2);
			std::memcpy(&vb, b.raw, 2);
			cmp = (va < vb) ? -1 : (va > vb ? 1 : 0);
			break;
		}
		case TdcColumnKind::INT32:
		{
			int32_t va = 0, vb = 0;
			std::memcpy(&va, a.raw, 4);
			std::memcpy(&vb, b.raw, 4);
			cmp = (va < vb) ? -1 : (va > vb ? 1 : 0);
			break;
		}
		case TdcColumnKind::UINT32:
		{
			uint32_t va = 0, vb = 0;
			std::memcpy(&va, a.raw, 4);
			std::memcpy(&vb, b.raw, 4);
			cmp = (va < vb) ? -1 : (va > vb ? 1 : 0);
			break;
		}
		case TdcColumnKind::INT64:
		{
			int64_t va = 0, vb = 0;
			std::memcpy(&va, a.raw, 8);
			std::memcpy(&vb, b.raw, 8);
			cmp = (va < vb) ? -1 : (va > vb ? 1 : 0);
			break;
		}
		case TdcColumnKind::INT128:
		{
			NumericWideInt va = WideIntFromInt64(0), vb = WideIntFromInt64(0);
			std::memcpy(&va, a.raw, sizeof(va));
			std::memcpy(&vb, b.raw, sizeof(vb));
			cmp = (va < vb) ? -1 : (va > vb ? 1 : 0);
			break;
		}
		case TdcColumnKind::FLOAT32:
		{
			float va = 0.0f, vb = 0.0f;
			std::memcpy(&va, a.raw, 4);
			std::memcpy(&vb, b.raw, 4);
			cmp = yaap::core::kernels::CompareFloatPg(va, vb);
			break;
		}
		case TdcColumnKind::FLOAT64:
		{
			double va = 0.0, vb = 0.0;
			std::memcpy(&va, a.raw, 8);
			std::memcpy(&vb, b.raw, 8);
			cmp = yaap::core::kernels::CompareDoublePg(va, vb);
			break;
		}
		case TdcColumnKind::STRING_REF:
		{
			const char *pa = reinterpret_cast<const char *>(a.raw);
			const char *pb = reinterpret_cast<const char *>(b.raw);
			uint32_t la = a.len;
			uint32_t lb = b.len;
			if ((ok.flags & kTdcColFlagIsInterval) != 0)
			{
				cmp = yaap::core::CompareIntervalBytes(pa, la, pb, lb);
			}
			else if ((ok.flags & kTdcColFlagIsTimetz) != 0)
			{
				cmp = yaap::core::CompareTimetzBytes(pa, la, pb, lb);
			}
			else if ((ok.flags & kTdcColFlagIsVarNumeric) != 0)
			{
				cmp = yaap::core::CompareVarNumericBytes(pa, la, pb, lb);
			}
			else
			{
				const char *sa = pa != nullptr ? pa : "";
				const char *sb = pb != nullptr ? pb : "";
				if ((ok.flags & kTdcColFlagTrimsTrailingSpaces) != 0)
				{
					la = TrimTrailingAsciiSpaces(sa, la);
					lb = TrimTrailingAsciiSpaces(sb, lb);
				}
				if (ok.collation_oid != 0)
				{
					cmp = pg_yaap::host_ops::CompareTextCollation(
						sa, la, sb, lb, static_cast<uint32_t>(ok.collation_oid));
				}
				else
				{
					const uint32_t min_len = std::min(la, lb);
					const int mc = min_len > 0 ? std::memcmp(sa, sb, min_len) : 0;
					cmp = (mc != 0) ? (mc < 0 ? -1 : 1) : ((la < lb) ? -1 : (la > lb ? 1 : 0));
				}
			}
			break;
		}
	}
	return ok.ascending ? cmp : -cmp;
}

static inline void
WriteChunkZeroNull(PipelineChunk &chunk,
                   uint16_t out_col,
                   uint16_t row_idx,
                   yaap::core::PhysicalType out_phys)
{
	chunk.set_null(out_col, row_idx);
	switch (yaap::core::CanonicalBankType(out_phys))
	{
		case yaap::core::PhysicalType::INT8:    chunk.uint8_col(out_col)[row_idx] = 0; break;
		case yaap::core::PhysicalType::INT16:   chunk.int16_col(out_col)[row_idx] = 0; break;
		case yaap::core::PhysicalType::INT32:   chunk.int32_col(out_col)[row_idx] = 0; break;
		case yaap::core::PhysicalType::UINT32:  chunk.uint32_col(out_col)[row_idx] = 0; break;
		case yaap::core::PhysicalType::INT64:   chunk.int64_col(out_col)[row_idx] = 0; break;
		case yaap::core::PhysicalType::INT128:  chunk.int128_col(out_col)[row_idx] = WideIntFromInt64(0); break;
		case yaap::core::PhysicalType::FLOAT32: chunk.float32_col(out_col)[row_idx] = 0.0f; break;
		case yaap::core::PhysicalType::FLOAT64: chunk.double_col(out_col)[row_idx] = 0.0; break;
		case yaap::core::PhysicalType::STRING:
			chunk.string_col(out_col)[row_idx] = VecStringRef::MakeEmpty();
			break;
		default: break;
	}
}

static inline void
WriteSerializedValueToChunk(const TdcAggregateDesc &agg,
                            const SerializedValRef &val,
                            PipelineChunk &chunk,
                            uint16_t out_col,
                            uint16_t row_idx)
{
	if (val.is_null)
	{
		WriteChunkZeroNull(chunk, out_col, row_idx, agg.output_phys);
		return;
	}
	const yaap::core::PhysicalType in_bank = yaap::core::CanonicalBankType(agg.input_phys);
	const yaap::core::PhysicalType out_bank = yaap::core::CanonicalBankType(agg.output_phys);
	chunk.set_valid(out_col, row_idx);

	switch (in_bank)
	{
		case yaap::core::PhysicalType::INT8:
		{
			uint8_t v = 0;
			std::memcpy(&v, val.raw, 1);
			if (out_bank == yaap::core::PhysicalType::STRING)
			{
				const char ch = static_cast<char>(v);
				chunk.string_col(out_col)[row_idx] = chunk.store_column_string_bytes(out_col, &ch, 1);
			}
			else
			{
				chunk.uint8_col(out_col)[row_idx] = v;
			}
			break;
		}
		case yaap::core::PhysicalType::INT16:
		{
			int16_t v = 0;
			std::memcpy(&v, val.raw, 2);
			chunk.int16_col(out_col)[row_idx] = v;
			break;
		}
		case yaap::core::PhysicalType::INT32:
		{
			int32_t v = 0;
			std::memcpy(&v, val.raw, 4);
			chunk.int32_col(out_col)[row_idx] = v;
			break;
		}
		case yaap::core::PhysicalType::UINT32:
		{
			uint32_t v = 0;
			std::memcpy(&v, val.raw, 4);
			chunk.uint32_col(out_col)[row_idx] = v;
			break;
		}
		case yaap::core::PhysicalType::INT64:
		{
			int64_t v = 0;
			std::memcpy(&v, val.raw, 8);
			if (out_bank == yaap::core::PhysicalType::INT128 &&
				(agg.input_flags & kTdcColFlagIsDecimal) != 0)
			{
				const NumericWideInt w = yaap::core::DecimalWiden(v);
				chunk.int128_col(out_col)[row_idx] = w;
				if (yaap::core::IsDecimalSpecial(w))
					chunk.set_dec_may_have_special(out_col);
			}
			else
			{
				chunk.int64_col(out_col)[row_idx] = v;
				if ((agg.input_flags & kTdcColFlagIsDecimal) != 0 &&
					yaap::core::IsDecimalSpecial(v))
					chunk.set_dec_may_have_special(out_col);
			}
			break;
		}
		case yaap::core::PhysicalType::INT128:
		{
			NumericWideInt w = WideIntFromInt64(0);
			std::memcpy(&w, val.raw, sizeof(w));
			chunk.int128_col(out_col)[row_idx] = w;
			if ((agg.input_flags & kTdcColFlagIsDecimal) != 0 &&
				yaap::core::IsDecimalSpecial(w))
				chunk.set_dec_may_have_special(out_col);
			break;
		}
		case yaap::core::PhysicalType::FLOAT32:
		{
			float v = 0.0f;
			std::memcpy(&v, val.raw, 4);
			chunk.float32_col(out_col)[row_idx] = v;
			break;
		}
		case yaap::core::PhysicalType::FLOAT64:
		{
			double v = 0.0;
			std::memcpy(&v, val.raw, 8);
			chunk.double_col(out_col)[row_idx] = v;
			break;
		}
		case yaap::core::PhysicalType::STRING:
		{
			const char *ptr = reinterpret_cast<const char *>(val.raw);
			chunk.string_col(out_col)[row_idx] = chunk.store_column_string_bytes(out_col, ptr, val.len);
			break;
		}
		default:
			YAAP_ERROR("pg_yaap: unsupported LIST_AGG output bank %u",
			           static_cast<unsigned>(in_bank));
	}
}

struct ListUnpackedEntry {
	SerializedValRef val;
	SerializedValRef delim;
	uint32_t         key_offset = 0;
};

static inline bool
CanPrefixEncodeOrderKey(const TdcAggOrderKeyDesc &ok) noexcept
{
	if (ok.col_kind == TdcColumnKind::STRING_REF)
	{
		if ((ok.flags & kTdcColFlagIsVarNumeric) != 0)
			return false;
		if ((ok.flags & (kTdcColFlagIsInterval | kTdcColFlagIsTimetz)) == 0 &&
		    ok.collation_oid != 0)
			return false;
	}
	return true;
}

static inline uint64_t
EncodeSerializedOrderPrefix8(const SerializedValRef &v, const TdcAggOrderKeyDesc &ok) noexcept
{
	alignas(8) uint8_t buf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
	buf[0] = v.is_null
		? (ok.nulls_first ? 0x00u : 0x01u)
		: (ok.nulls_first ? 0x01u : 0x00u);
	if (v.is_null)
		return prefix_detail::LoadBE64(buf);

	uint8_t tmp[16];
	uint8_t nbytes = 7;
	uint8_t *dst = buf + 1;
	switch (ok.col_kind)
	{
		case TdcColumnKind::UINT8:
			dst[0] = *v.raw;
			nbytes = 1;
			break;
		case TdcColumnKind::INT16:
		{
			int16_t x = 0;
			std::memcpy(&x, v.raw, 2);
			prefix_detail::StoreBE16(dst, static_cast<uint16_t>(x) ^ 0x8000U);
			nbytes = 2;
			break;
		}
		case TdcColumnKind::INT32:
		{
			int32_t x = 0;
			std::memcpy(&x, v.raw, 4);
			prefix_detail::StoreBE32(dst, static_cast<uint32_t>(x) ^ 0x80000000U);
			nbytes = 4;
			break;
		}
		case TdcColumnKind::UINT32:
		{
			uint32_t x = 0;
			std::memcpy(&x, v.raw, 4);
			prefix_detail::StoreBE32(dst, x);
			nbytes = 4;
			break;
		}
		case TdcColumnKind::INT64:
		{
			int64_t x = 0;
			std::memcpy(&x, v.raw, 8);
			prefix_detail::StoreBE64(tmp, static_cast<uint64_t>(x) ^ (UINT64_C(1) << 63));
			std::memcpy(dst, tmp, 7);
			nbytes = 7;
			break;
		}
		case TdcColumnKind::INT128:
		{
			NumericWideInt x = WideIntFromInt64(0);
			std::memcpy(&x, v.raw, sizeof(x));
			prefix_detail::EncodeInt128BE(tmp, x);
			std::memcpy(dst, tmp, 7);
			nbytes = 7;
			break;
		}
		case TdcColumnKind::FLOAT32:
		{
			float x = 0.0f;
			std::memcpy(&x, v.raw, 4);
			prefix_detail::StoreBE32(dst, prefix_detail::EncodeFloat32Key(x));
			nbytes = 4;
			break;
		}
		case TdcColumnKind::FLOAT64:
		{
			double x = 0.0;
			std::memcpy(&x, v.raw, 8);
			prefix_detail::StoreBE64(tmp, prefix_detail::EncodeFloat64Key(x));
			std::memcpy(dst, tmp, 7);
			nbytes = 7;
			break;
		}
		case TdcColumnKind::STRING_REF:
		{
			const char *p = reinterpret_cast<const char *>(v.raw);
			uint32_t len = v.len;
			if ((ok.flags & kTdcColFlagIsInterval) != 0)
			{
				prefix_detail::EncodeIntervalBE(tmp, p, len);
				std::memcpy(dst, tmp, 7);
			}
			else if ((ok.flags & kTdcColFlagIsTimetz) != 0)
			{
				prefix_detail::EncodeTimetzBE(tmp, p, len);
				std::memcpy(dst, tmp, 7);
			}
			else
			{
				if ((ok.flags & kTdcColFlagTrimsTrailingSpaces) != 0)
					len = TrimTrailingAsciiSpaces(p, len);
				const uint32_t copy_n = std::min<uint32_t>(len, 7u);
				if (copy_n > 0 && p != nullptr)
					std::memcpy(dst, p, copy_n);
			}
			nbytes = 7;
			break;
		}
	}
	if (!ok.ascending)
		prefix_detail::InvertBytes(dst, nbytes);
	return prefix_detail::LoadBE64(buf);
}

}  /* namespace */

void
InitAggListState(uint8_t *state)
{
	AggListState st{};
	st.head_block_dp = InvalidDsaPointer;
	st.tail_block_dp = InvalidDsaPointer;
	st.count = 0;
	st.direct_f64 = 0.0;
	st.direct_seen = 0;
	std::memcpy(state, &st, sizeof(st));
}

void
UpdateAggListState(const TupleDataLayout *layout,
                   const TdcAggregateDesc &agg,
                   uint8_t *row_ptr,
                   const PipelineChunk &chunk,
                   uint16_t row_idx,
                   dsa_area *dsa,
                   buffer::YaapBufferSharedState *buffer_state)
{
	if (dsa == nullptr)
		YAAP_ERROR("pg_yaap: UpdateAggListState requires valid dsa_area");

	AggListState st{};
	std::memcpy(&st, row_ptr + agg.offset, sizeof(st));

	const bool is_pct = (agg.list_subkind == TdcListAggSubkind::PERCENTILE_CONT ||
						 agg.list_subkind == TdcListAggSubkind::PERCENTILE_DISC);
	if (is_pct &&
		(agg.agg_flags & kTdcAggFlagDirectIsConst) == 0 &&
		agg.direct_col_idx != UINT16_MAX &&
		st.direct_seen == 0)
	{
		const uint16_t dslot = agg.direct_col_idx;
		if (chunk.is_null(dslot, row_idx))
		{
			st.direct_seen = 2;
		}
		else
		{
			st.direct_seen = 1;
			st.direct_f64 = chunk.get_double(dslot, row_idx);
		}
		std::memcpy(row_ptr + agg.offset, &st, sizeof(st));
	}

	if (!ListAggFilterPasses(agg, chunk, row_idx))
		return;

	const bool val_null = chunk.is_null(agg.src_col_idx, row_idx);
	if (val_null && agg.list_subkind != TdcListAggSubkind::ARRAY_AGG)
		return;

	const TdcColumnKind val_kind = PhysicalTypeToTdcKind(agg.input_phys);
	const bool has_delim = (agg.list_subkind == TdcListAggSubkind::STRING_AGG &&
							agg.src_col2_idx != UINT16_MAX);
	const bool delim_null = has_delim ? chunk.is_null(agg.src_col2_idx, row_idx) : true;
	const TdcAggOrderKeyDesc *order_keys = layout->agg_order_keys();
	const bool ordered_set_self_key =
		((agg.agg_flags & kTdcAggFlagOrderedSet) != 0 &&
		 agg.order_key_count == 1 &&
		 order_keys[agg.order_key_offset].src_col_idx == agg.src_col_idx);
	const uint16_t n_stored_keys = ordered_set_self_key ? 0 : agg.order_key_count;

	uint32_t need = 2u + static_cast<uint32_t>(n_stored_keys);
	need += SerializedSlotByteSize(val_kind, chunk, agg.src_col_idx, row_idx, val_null);
	if (has_delim && !delim_null)
		need += SerializedSlotByteSize(TdcColumnKind::STRING_REF, chunk, agg.src_col2_idx, row_idx, false);
	for (uint16_t k = 0; k < n_stored_keys; ++k)
	{
		const TdcAggOrderKeyDesc &ok = order_keys[agg.order_key_offset + k];
		const bool ok_null = chunk.is_null(ok.src_col_idx, row_idx);
		need += SerializedSlotByteSize(ok.col_kind, chunk, ok.src_col_idx, row_idx, ok_null);
	}

	AggListBlock *tail_blk = nullptr;
	if (DsaPointerIsValid(st.tail_block_dp))
		tail_blk = static_cast<AggListBlock *>(dsa_get_address(dsa, st.tail_block_dp));

	/* O(1) in-block partial-sum compaction for unordered VARNUMERIC SUM/AVG over STRING_REF */
	if (tail_blk != nullptr && static_cast<uint64_t>(tail_blk->used) + need > tail_blk->capacity &&
	    tail_blk->entry_cnt >= 2 && n_stored_keys == 0 && !has_delim &&
	    val_kind == TdcColumnKind::STRING_REF &&
	    (agg.list_subkind == TdcListAggSubkind::VARNUMERIC_SUM ||
	     agg.list_subkind == TdcListAggSubkind::VARNUMERIC_AVG))
	{
		PgVector<const void *> c_ptrs;
		PgVector<uint32_t> c_lens;
		c_ptrs.reserve(tail_blk->entry_cnt);
		c_lens.reserve(tail_blk->entry_cnt);
		const uint8_t *cur = reinterpret_cast<const uint8_t *>(tail_blk) + sizeof(AggListBlock);
		for (uint32_t e = 0; e < tail_blk->entry_cnt; ++e)
		{
			const bool vn = (*cur++ != 0);
			(void) (*cur++);
			const SerializedValRef sv = ReadSerializedSlot(cur, val_kind, vn);
			if (!sv.is_null)
			{
				c_ptrs.push_back(sv.raw);
				c_lens.push_back(sv.len);
			}
		}
		yaap::core::CoreHostVector<char> sum_body;
		if (!c_ptrs.empty() &&
		    pg_yaap::host_ops::EvalVarNumericStatAgg(
		        pg_yaap::VarNumericAggOp::kSum,
		        agg.input_phys, agg.input_numeric_scale, agg.input_flags,
		        c_ptrs.data(), c_lens.data(), c_ptrs.size(), sum_body))
		{
			const uint32_t sum_len = static_cast<uint32_t>(sum_body.size());
			const uint32_t compacted_used =
				static_cast<uint32_t>(sizeof(AggListBlock)) + 2u + 4u + sum_len;
			if (compacted_used <= tail_blk->capacity)
			{
				uint8_t *cdst = reinterpret_cast<uint8_t *>(tail_blk) + sizeof(AggListBlock);
				*cdst++ = 0;
				*cdst++ = 0;
				std::memcpy(cdst, &sum_len, 4);
				cdst += 4;
				if (sum_len > 0)
					std::memcpy(cdst, sum_body.data(), sum_len);
				tail_blk->used = compacted_used;
				tail_blk->entry_cnt = 1;
			}
		}
	}

	if (tail_blk == nullptr || static_cast<uint64_t>(tail_blk->used) + need > tail_blk->capacity)
	{
		const uint64_t prev_cap = (tail_blk != nullptr) ? tail_blk->capacity : 0u;
		const uint64_t target_cap = (prev_cap > 0)
			? (prev_cap < 65536u ? std::min<uint64_t>(prev_cap * 2u, 65536u) : 65536u)
			: 512u;
		const uint64_t raw_alloc_sz = std::max<uint64_t>(
			sizeof(AggListBlock) + static_cast<uint64_t>(need), target_cap);
		const uint64_t charged_sz = YaapDsaSafeAllocBytes(raw_alloc_sz);
		if (buffer_state != nullptr)
			buffer::YaapBufferChargeExternalBytes(buffer_state, charged_sz, "agg_list_block");
		dsa_pointer new_dp = InvalidDsaPointer;
		try
		{
			new_dp = yaap::postgres::InvokePgKernelCall([&]() {
				return YaapDsaAllocateZero(dsa, charged_sz);
			});
		}
		catch (...)
		{
			if (buffer_state != nullptr)
				buffer::YaapBufferReleaseExternalBytes(buffer_state, charged_sz);
			throw;
		}
		auto *new_blk = static_cast<AggListBlock *>(dsa_get_address(dsa, new_dp));
		new_blk->next_dp = InvalidDsaPointer;
		new_blk->used = static_cast<uint32_t>(sizeof(AggListBlock));
		new_blk->capacity = charged_sz;
		new_blk->entry_cnt = 0;

		if (!DsaPointerIsValid(st.head_block_dp))
			st.head_block_dp = new_dp;
		else if (tail_blk != nullptr)
			tail_blk->next_dp = new_dp;
		st.tail_block_dp = new_dp;
		tail_blk = new_blk;
	}

	uint8_t *dst = reinterpret_cast<uint8_t *>(tail_blk) + tail_blk->used;
	uint8_t *const start_dst = dst;
	*dst++ = val_null ? 1 : 0;
	*dst++ = (has_delim && delim_null) ? 1 : 0;
	for (uint16_t k = 0; k < n_stored_keys; ++k)
	{
		const TdcAggOrderKeyDesc &ok = order_keys[agg.order_key_offset + k];
		*dst++ = chunk.is_null(ok.src_col_idx, row_idx) ? 1 : 0;
	}
	AppendSerializedSlot(dst, val_kind, chunk, agg.src_col_idx, row_idx, val_null);
	if (has_delim && !delim_null)
		AppendSerializedSlot(dst, TdcColumnKind::STRING_REF, chunk, agg.src_col2_idx, row_idx, false);
	for (uint16_t k = 0; k < n_stored_keys; ++k)
	{
		const TdcAggOrderKeyDesc &ok = order_keys[agg.order_key_offset + k];
		AppendSerializedSlot(dst, ok.col_kind, chunk, ok.src_col_idx, row_idx,
			chunk.is_null(ok.src_col_idx, row_idx));
	}
	Assert(static_cast<uint32_t>(dst - start_dst) == need);
	(void) start_dst;

	if (static_cast<uint64_t>(tail_blk->used) + need > UINT32_MAX)
		YAAP_ERROR_CODE(ERRCODE_PROGRAM_LIMIT_EXCEEDED,
			"pg_yaap: aggregate list block offset exceeds uint32 range");
	tail_blk->used += need;
	tail_blk->entry_cnt += 1;
	st.count += 1;
	std::memcpy(row_ptr + agg.offset, &st, sizeof(st));
}

void
CombineAggListState(uint8_t *dst_state, uint8_t *src_state, dsa_area *dsa)
{
	AggListState dst{};
	AggListState src{};
	std::memcpy(&dst, dst_state, sizeof(dst));
	std::memcpy(&src, src_state, sizeof(src));

	if (dst.direct_seen == 0 && src.direct_seen != 0)
	{
		dst.direct_seen = src.direct_seen;
		dst.direct_f64 = src.direct_f64;
	}

	if (DsaPointerIsValid(src.head_block_dp))
	{
		if (dsa == nullptr)
			YAAP_ERROR("pg_yaap: CombineAggListState requires valid dsa_area");
		if (!DsaPointerIsValid(dst.head_block_dp))
		{
			dst.head_block_dp = src.head_block_dp;
			dst.tail_block_dp = src.tail_block_dp;
		}
		else
		{
			auto *dst_tail = static_cast<AggListBlock *>(
				dsa_get_address(dsa, dst.tail_block_dp));
			dst_tail->next_dp = src.head_block_dp;
			dst.tail_block_dp = src.tail_block_dp;
		}
		dst.count += src.count;
		src.head_block_dp = InvalidDsaPointer;
		src.tail_block_dp = InvalidDsaPointer;
		src.count = 0;
		std::memcpy(src_state, &src, sizeof(src));
	}

	std::memcpy(dst_state, &dst, sizeof(dst));
}

void
GatherAggListState(const TupleDataLayout *layout,
                   const TdcAggregateDesc &agg,
                   const uint8_t *row_ptr,
                   PipelineChunk &chunk,
                   uint16_t out_col,
                   uint16_t row_idx,
                   dsa_area *dsa,
                   const yaap::core::RuntimeParamTableView *runtime_params)
{
	AggListState st{};
	std::memcpy(&st, row_ptr + agg.offset, sizeof(st));

	double resolved_p = 0.0;
	const bool is_percentile =
		(agg.list_subkind == TdcListAggSubkind::PERCENTILE_CONT ||
		 agg.list_subkind == TdcListAggSubkind::PERCENTILE_DISC);
	if (is_percentile)
	{
		bool p_is_null = false;
		if ((agg.agg_flags & kTdcAggFlagDirectIsConst) != 0)
		{
			p_is_null = (agg.agg_flags & kTdcAggFlagDirectIsNull) != 0;
			resolved_p = agg.const_direct_f64;
		}
		else if (agg.direct_param_slot != UINT16_MAX &&
		         runtime_params != nullptr &&
		         runtime_params->entries != nullptr &&
		         agg.direct_param_slot < runtime_params->count)
		{
			const auto &pent = runtime_params->entries[agg.direct_param_slot];
			p_is_null = (pent.is_null != 0);
			resolved_p = pent.val.f64;
		}
		else if (st.direct_seen == 1)
		{
			p_is_null = false;
			resolved_p = st.direct_f64;
		}
		else
		{
			p_is_null = true;
		}

		if (p_is_null)
		{
			WriteChunkZeroNull(chunk, out_col, row_idx, agg.output_phys);
			return;
		}
		if (std::isnan(resolved_p) || resolved_p < 0.0 || resolved_p > 1.0)
			YAAP_ERROR_CODE(ERRCODE_NUMERIC_VALUE_OUT_OF_RANGE,
			                "percentile value %g is not between 0 and 1", resolved_p);
	}

	if (st.count == 0 || !DsaPointerIsValid(st.head_block_dp))
	{
		WriteChunkZeroNull(chunk, out_col, row_idx, agg.output_phys);
		return;
	}
	if (dsa == nullptr)
		YAAP_ERROR("pg_yaap: GatherAggListState requires valid dsa_area");

	const TdcColumnKind val_kind = PhysicalTypeToTdcKind(agg.input_phys);
	const bool has_delim = (agg.list_subkind == TdcListAggSubkind::STRING_AGG &&
							agg.src_col2_idx != UINT16_MAX);
	const TdcAggOrderKeyDesc *order_keys = layout->agg_order_keys();
	const bool ordered_set_self_key =
		((agg.agg_flags & kTdcAggFlagOrderedSet) != 0 &&
		 agg.order_key_count == 1 &&
		 order_keys[agg.order_key_offset].src_col_idx == agg.src_col_idx);
	const uint16_t n_stored_keys = ordered_set_self_key ? 0 : agg.order_key_count;

	PgVector<ListUnpackedEntry> entries;
	entries.reserve(static_cast<size_t>(st.count));
	PgVector<SerializedValRef> stored_keys;
	if (n_stored_keys > 0)
		stored_keys.reserve(static_cast<size_t>(st.count) * n_stored_keys);

	dsa_pointer blk_dp = st.head_block_dp;
	while (DsaPointerIsValid(blk_dp))
	{
		const auto *blk = static_cast<const AggListBlock *>(dsa_get_address(dsa, blk_dp));
		const uint8_t *cursor = reinterpret_cast<const uint8_t *>(blk) + sizeof(AggListBlock);
		const uint8_t *const end_ptr = reinterpret_cast<const uint8_t *>(blk) + blk->used;
		for (uint32_t e = 0; e < blk->entry_cnt; ++e)
		{
			Assert(cursor + 2u + n_stored_keys <= end_ptr);
			(void) end_ptr;
			const bool val_null = (*cursor++ != 0);
			const bool delim_null = (*cursor++ != 0);
			const uint8_t *key_nulls = cursor;
			cursor += n_stored_keys;

			ListUnpackedEntry ent{};
			ent.val = ReadSerializedSlot(cursor, val_kind, val_null);
			if (has_delim)
				ent.delim = ReadSerializedSlot(cursor, TdcColumnKind::STRING_REF, delim_null);
			ent.key_offset = static_cast<uint32_t>(stored_keys.size());
			for (uint16_t k = 0; k < n_stored_keys; ++k)
			{
				const TdcAggOrderKeyDesc &ok = order_keys[agg.order_key_offset + k];
				stored_keys.push_back(ReadSerializedSlot(cursor, ok.col_kind, key_nulls[k] != 0));
			}
			entries.push_back(ent);
		}
		blk_dp = blk->next_dp;
	}

	auto entry_less = [&](const ListUnpackedEntry &lhs, const ListUnpackedEntry &rhs) -> bool {
		if (ordered_set_self_key)
		{
			const TdcAggOrderKeyDesc &ok = order_keys[agg.order_key_offset];
			return CompareSerializedOrderVal(lhs.val, rhs.val, ok) < 0;
		}
		for (uint16_t k = 0; k < agg.order_key_count; ++k)
		{
			const TdcAggOrderKeyDesc &ok = order_keys[agg.order_key_offset + k];
			const int c = CompareSerializedOrderVal(
				stored_keys[lhs.key_offset + k],
				stored_keys[rhs.key_offset + k],
				ok);
			if (c != 0)
				return c < 0;
		}
		return false;
	};

	/* PERCENTILE_CONT / PERCENTILE_DISC use O(N) nth_element selection below;
	 * STRING_AGG / ARRAY_AGG / MODE need full ordering (prefix-accelerated for >= 32 rows). */
	if (!is_percentile && agg.order_key_count > 0 && entries.size() > 1)
	{
		const TdcAggOrderKeyDesc &ok0 = order_keys[agg.order_key_offset];
		if (entries.size() >= 32 && CanPrefixEncodeOrderKey(ok0))
		{
			struct ListPrefixEntry {
				uint64_t w0;
				uint32_t idx;
			};
			const size_t n = entries.size();
			PgVector<ListPrefixEntry> pref(n);
			for (size_t i = 0; i < n; ++i)
			{
				const SerializedValRef &k0 = ordered_set_self_key
					? entries[i].val
					: stored_keys[entries[i].key_offset];
				pref[i] = ListPrefixEntry{
					EncodeSerializedOrderPrefix8(k0, ok0),
					static_cast<uint32_t>(i)
				};
			}
			std::sort(pref.begin(), pref.end(),
				[&](const ListPrefixEntry &a, const ListPrefixEntry &b) -> bool {
					if (a.w0 != b.w0)
						return a.w0 < b.w0;
					if (entry_less(entries[a.idx], entries[b.idx]))
						return true;
					if (entry_less(entries[b.idx], entries[a.idx]))
						return false;
					return a.idx < b.idx;
				});
			PgVector<ListUnpackedEntry> sorted_entries;
			sorted_entries.reserve(n);
			for (size_t i = 0; i < n; ++i)
				sorted_entries.push_back(entries[pref[i].idx]);
			entries.swap(sorted_entries);
		}
		else
		{
			std::stable_sort(entries.begin(), entries.end(), entry_less);
		}
	}

	switch (agg.list_subkind)
	{
		case TdcListAggSubkind::STRING_AGG:
		{
			PgVector<char> result;
			for (size_t i = 0; i < entries.size(); ++i)
			{
				if (i > 0 && !entries[i].delim.is_null && entries[i].delim.len > 0)
				{
					const auto *p = reinterpret_cast<const char *>(entries[i].delim.raw);
					result.insert(result.end(), p, p + entries[i].delim.len);
				}
				if (entries[i].val.len > 0)
				{
					const auto *p = reinterpret_cast<const char *>(entries[i].val.raw);
					result.insert(result.end(), p, p + entries[i].val.len);
				}
			}
			chunk.string_col(out_col)[row_idx] =
				chunk.store_column_string_bytes(out_col, result.data(), static_cast<uint32_t>(result.size()));
			chunk.set_valid(out_col, row_idx);
			return;
		}
		case TdcListAggSubkind::ARRAY_AGG:
		{
			const size_t n = entries.size();
			PgVector<const void *> ptrs(n, nullptr);
			PgVector<uint32_t> lens(n, 0);
			PgVector<uint8_t> nulls(n, 0);
			for (size_t i = 0; i < n; ++i)
			{
				nulls[i] = entries[i].val.is_null ? 1 : 0;
				if (!entries[i].val.is_null)
				{
					ptrs[i] = entries[i].val.raw;
					lens[i] = entries[i].val.len;
				}
			}
			yaap::core::CoreHostVector<char> body;
			const bool built = pg_yaap::host_ops::BuildArray1DBytes(
				static_cast<uint32_t>(agg.elem_type_oid),
				agg.elem_typmod,
				agg.input_phys,
				agg.input_numeric_scale,
				agg.input_flags,
				ptrs.data(),
				lens.data(),
				nulls.data(),
				n,
				body);
			if (!built)
				YAAP_ERROR("pg_yaap: ARRAY_AGG array encoding failed (elem_oid=%u)",
				           agg.elem_type_oid);
			chunk.string_col(out_col)[row_idx] =
				chunk.store_column_string_bytes(out_col, body.data(), static_cast<uint32_t>(body.size()));
			chunk.set_valid(out_col, row_idx);
			return;
		}
		case TdcListAggSubkind::PERCENTILE_CONT:
		{
			const size_t n = entries.size();
			const double pos = resolved_p * static_cast<double>(n - 1);
			const size_t lo = std::min(static_cast<size_t>(std::floor(pos)), n - 1);
			const size_t hi = std::min(static_cast<size_t>(std::ceil(pos)), n - 1);
			const double prop = pos - std::floor(pos);

			const ListUnpackedEntry *lo_ent = &entries[lo];
			const ListUnpackedEntry *hi_ent = &entries[hi];
			if (agg.order_key_count > 0 && n > 1)
			{
				std::nth_element(entries.begin(), entries.begin() + lo, entries.end(), entry_less);
				lo_ent = &entries[lo];
				if (hi > lo)
				{
					auto hi_it = std::min_element(entries.begin() + lo + 1, entries.end(), entry_less);
					hi_ent = &(*hi_it);
				}
				else
				{
					hi_ent = lo_ent;
				}
			}

			if (yaap::core::CanonicalBankType(agg.output_phys) == yaap::core::PhysicalType::FLOAT64)
			{
				double vlo = 0.0, vhi = 0.0;
				std::memcpy(&vlo, lo_ent->val.raw, 8);
				std::memcpy(&vhi, hi_ent->val.raw, 8);
				const double res = (lo == hi) ? vlo : (vlo + prop * (vhi - vlo));
				chunk.double_col(out_col)[row_idx] = res;
				chunk.set_valid(out_col, row_idx);
			}
			else
			{
				if (lo == hi)
				{
					chunk.string_col(out_col)[row_idx] =
						chunk.store_column_string_bytes(out_col, reinterpret_cast<const char *>(lo_ent->val.raw), 16);
				}
				else
				{
					char out16[16]{};
					pg_yaap::host_ops::LerpIntervalBytes(
						reinterpret_cast<const char *>(lo_ent->val.raw),
						reinterpret_cast<const char *>(hi_ent->val.raw),
						prop,
						out16);
					chunk.string_col(out_col)[row_idx] =
						chunk.store_column_string_bytes(out_col, out16, 16);
				}
				chunk.set_valid(out_col, row_idx);
			}
			return;
		}
		case TdcListAggSubkind::PERCENTILE_DISC:
		{
			const size_t n = entries.size();
			size_t k = static_cast<size_t>(std::ceil(resolved_p * static_cast<double>(n)));
			const size_t idx = (k > 0) ? std::min(k - 1, n - 1) : 0;
			if (agg.order_key_count > 0 && n > 1)
				std::nth_element(entries.begin(), entries.begin() + idx, entries.end(), entry_less);
			WriteSerializedValueToChunk(agg, entries[idx].val, chunk, out_col, row_idx);
			return;
		}
		case TdcListAggSubkind::MODE:
		{
			const TdcAggOrderKeyDesc &ok = order_keys[agg.order_key_offset];
			size_t best_start = 0;
			size_t best_len = 0;
			size_t cur_start = 0;
			for (size_t i = 1; i <= entries.size(); ++i)
			{
				const bool same = (i < entries.size()) &&
					(CompareSerializedOrderVal(entries[cur_start].val, entries[i].val, ok) == 0);
				if (!same)
				{
					const size_t len = i - cur_start;
					if (len > best_len)
					{
						best_len = len;
						best_start = cur_start;
					}
					cur_start = i;
				}
			}
			WriteSerializedValueToChunk(agg, entries[best_start].val, chunk, out_col, row_idx);
			return;
		}
		case TdcListAggSubkind::VARNUMERIC_SUM:
		case TdcListAggSubkind::VARNUMERIC_AVG:
		case TdcListAggSubkind::VARNUMERIC_STDDEV_SAMP:
		case TdcListAggSubkind::VARNUMERIC_STDDEV_POP:
		case TdcListAggSubkind::VARNUMERIC_VAR_SAMP:
		case TdcListAggSubkind::VARNUMERIC_VAR_POP:
		{
			PgVector<const void *> ptrs;
			PgVector<uint32_t> lens;
			ptrs.reserve(entries.size());
			lens.reserve(entries.size());
			for (const auto &ent : entries)
			{
				if (!ent.val.is_null)
				{
					ptrs.push_back(ent.val.raw);
					lens.push_back(ent.val.len);
				}
			}
			if (ptrs.empty())
			{
				WriteChunkZeroNull(chunk, out_col, row_idx, agg.output_phys);
				return;
			}
			yaap::core::CoreHostVector<char> body;
			bool has_val = false;
			if (agg.list_subkind == TdcListAggSubkind::VARNUMERIC_AVG &&
			    ptrs.size() != static_cast<size_t>(st.count))
			{
				yaap::core::CoreHostVector<char> sum_body;
				if (pg_yaap::host_ops::EvalVarNumericStatAgg(
				        pg_yaap::VarNumericAggOp::kSum,
				        agg.input_phys, agg.input_numeric_scale, agg.input_flags,
				        ptrs.data(), lens.data(), ptrs.size(), sum_body))
				{
					pg_yaap::host_ops::DivVarNumericPayloadByCount(
						sum_body.data(), static_cast<uint32_t>(sum_body.size()),
						static_cast<int64_t>(st.count), body);
					has_val = true;
				}
			}
			else
			{
				pg_yaap::VarNumericAggOp op = pg_yaap::VarNumericAggOp::kSum;
				switch (agg.list_subkind)
				{
					case TdcListAggSubkind::VARNUMERIC_SUM:         op = pg_yaap::VarNumericAggOp::kSum; break;
					case TdcListAggSubkind::VARNUMERIC_AVG:         op = pg_yaap::VarNumericAggOp::kAvg; break;
					case TdcListAggSubkind::VARNUMERIC_STDDEV_SAMP: op = pg_yaap::VarNumericAggOp::kStddevSamp; break;
					case TdcListAggSubkind::VARNUMERIC_STDDEV_POP:  op = pg_yaap::VarNumericAggOp::kStddevPop; break;
					case TdcListAggSubkind::VARNUMERIC_VAR_SAMP:    op = pg_yaap::VarNumericAggOp::kVarSamp; break;
					case TdcListAggSubkind::VARNUMERIC_VAR_POP:     op = pg_yaap::VarNumericAggOp::kVarPop; break;
					default: break;
				}
				has_val = pg_yaap::host_ops::EvalVarNumericStatAgg(
					op, agg.input_phys, agg.input_numeric_scale, agg.input_flags,
					ptrs.data(), lens.data(), ptrs.size(), body);
			}
			if (!has_val)
			{
				WriteChunkZeroNull(chunk, out_col, row_idx, agg.output_phys);
				return;
			}
			chunk.string_col(out_col)[row_idx] =
				chunk.store_column_string_bytes(out_col, body.data(), static_cast<uint32_t>(body.size()));
			chunk.set_valid(out_col, row_idx);
			return;
		}
		default:
			YAAP_ERROR("pg_yaap: unknown LIST_AGG subkind %u",
			           static_cast<unsigned>(agg.list_subkind));
	}
}

void
FreeAggListBlocksForTdc(dsa_area *dsa,
                        const TupleDataLayout *layout,
                        TupleDataCollection *tdc,
                        buffer::YaapBufferSharedState *buffer_state)
{
	if (dsa == nullptr || layout == nullptr || tdc == nullptr || !TdcLayoutHasListAgg(layout))
		return;
	const uint32_t n_rows = pg_atomic_read_u32(&tdc->row_count);
	for (uint32_t r = 0; r < n_rows; ++r)
	{
		uint8_t *row_ptr = TupleDataCollectionGetRow(tdc, r);
		const TdcAggregateDesc *aggs = layout->aggregates();
		for (uint16_t a = 0; a < layout->aggregate_count; ++a)
		{
			const TdcAggregateDesc &agg = aggs[a];
			if (agg.kind != TdcAggKind::LIST_AGG)
				continue;
			AggListState st{};
			std::memcpy(&st, row_ptr + agg.offset, sizeof(st));
			dsa_pointer dp = st.head_block_dp;
			while (DsaPointerIsValid(dp))
			{
				auto *blk = static_cast<AggListBlock *>(dsa_get_address(dsa, dp));
				dsa_pointer next = blk->next_dp;
				const uint64_t blk_cap = blk->capacity;
				yaap::postgres::InvokePgCleanupNoThrow([dsa, dp]() { dsa_free(dsa, dp); });
				if (buffer_state != nullptr)
					buffer::YaapBufferReleaseExternalBytes(buffer_state, blk_cap);
				dp = next;
			}
			st.head_block_dp = InvalidDsaPointer;
			st.tail_block_dp = InvalidDsaPointer;
			st.count = 0;
			std::memcpy(row_ptr + agg.offset, &st, sizeof(st));
		}
	}
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
