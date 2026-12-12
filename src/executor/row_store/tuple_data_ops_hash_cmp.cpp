#include "row_store/tuple_data_ops_internal.hpp"
#include "row_store/tuple_data_jit.hpp"
#include "types/temporal_compare.hpp"
#include "util/simd_dispatch.hpp"

namespace pg_yaap {
namespace pipeline {

using namespace tuple_ops_detail;

namespace {

static inline uint64_t
Mix64(uint64_t v)
{
	v ^= v >> 30;
	v *= UINT64CONST(0xbf58476d1ce4e5b9);
	v ^= v >> 27;
	v *= UINT64CONST(0x94d049bb133111eb);
	v ^= v >> 31;
	return v;
}

static inline uint64_t
HashStart()
{
	return UINT64CONST(0x9ae16a3b2f90404f);
}

static inline uint64_t
HashCombine(uint64_t hash, uint64_t value, uint16_t column_index)
{
	const uint64_t lane = value +
		(UINT64CONST(0x9e3779b97f4a7c15) * static_cast<uint64_t>(column_index + 1));
	return Mix64(hash ^ Mix64(lane));
}

static inline uint32_t
TrimTrailingSpacesLen(const char *ptr, uint32_t len) noexcept
{
	while (len > 0 && ptr[len - 1] == ' ')
		--len;
	return len;
}

template <typename StringRefT>
static inline uint64_t
HashStringBytes(const StringRefT &ref, const char *ptr, uint8_t col_flags = 0)
{
	if ((col_flags & kTdcColFlagIsInterval) != 0)
		return yaap::core::HashIntervalBytes(ptr, ref.len);
	const bool trim_spaces = (col_flags & kTdcColFlagTrimsTrailingSpaces) != 0;
	const uint32_t eff_len = (trim_spaces && ref.len > 0)
		? TrimTrailingSpacesLen(ptr, ref.len)
		: ref.len;
	const uint64_t len_tag = static_cast<uint64_t>(eff_len) * UINT64CONST(0x9e3779b97f4a7c15);
	if (eff_len == 0)
		return Mix64(0);
	if (eff_len <= 8)
	{
		uint64_t w = 0;
		std::memcpy(&w, ptr, eff_len);
		return Mix64(w ^ len_tag);
	}
	uint64_t h = HashStart() ^ len_tag;
	uint32_t pos = 0;
	while (pos + 8 <= eff_len)
	{
		uint64_t w;
		std::memcpy(&w, ptr + pos, sizeof(w));
		h = (h ^ w) * UINT64CONST(0xbf58476d1ce4e5b9);
		h ^= h >> 29;
		pos += 8;
	}
	if (pos < eff_len)
	{
		uint64_t tail = 0;
		std::memcpy(&tail, ptr + pos, eff_len - pos);
		h = (h ^ tail) * UINT64CONST(0xbf58476d1ce4e5b9);
		h ^= h >> 29;
	}
	return Mix64(h);
}

template <typename RefA, typename RefB>
static inline bool
MatchStringBytes(const RefA &ref_a,
                 const char *ptr_a,
                 uint8_t flags_a,
                 const RefB &ref_b,
                 const char *ptr_b,
                 uint8_t flags_b,
                 const char *err_msg)
{
	if (((flags_a | flags_b) & kTdcColFlagIsInterval) != 0)
	{
		if ((ref_a.len != 0 && ptr_a == nullptr) || (ref_b.len != 0 && ptr_b == nullptr))
			elog(ERROR, "%s", err_msg);
		return yaap::core::CompareIntervalBytes(ptr_a, ref_a.len, ptr_b, ref_b.len) == 0;
	}
	const bool trim_a = (flags_a & kTdcColFlagTrimsTrailingSpaces) != 0;
	const bool trim_b = (flags_b & kTdcColFlagTrimsTrailingSpaces) != 0;
	if (!trim_a && !trim_b)
	{
		if (ref_a.is_inline())
			return ref_a.word0() == ref_b.word0() && ref_a.word1() == ref_b.word1();
		if (ref_a.len != ref_b.len || ref_a.prefix_u32_le() != ref_b.prefix_u32_le())
			return false;
		if (ptr_a == nullptr || ptr_b == nullptr)
			elog(ERROR, "%s", err_msg);
		return std::memcmp(ptr_a + 4, ptr_b + 4, ref_a.len - 4) == 0;
	}
	if ((ref_a.len != 0 && ptr_a == nullptr) || (ref_b.len != 0 && ptr_b == nullptr))
		elog(ERROR, "%s", err_msg);
	const uint32_t eff_a = (trim_a && ref_a.len > 0) ? TrimTrailingSpacesLen(ptr_a, ref_a.len) : ref_a.len;
	const uint32_t eff_b = (trim_b && ref_b.len > 0) ? TrimTrailingSpacesLen(ptr_b, ref_b.len) : ref_b.len;
	if (eff_a != eff_b)
		return false;
	return eff_a == 0 || std::memcmp(ptr_a, ptr_b, eff_a) == 0;
}

static inline uint64_t
HashWideIntValue(NumericWideInt value)
{
	if (WideIntFitsInt64(value))
		return static_cast<uint64_t>(static_cast<int64_t>(WideIntLow64(value)));
	return Mix64(WideIntLow64(value) ^ Mix64(static_cast<uint64_t>(WideIntHigh64(value))));
}

static inline uint64_t
HashFloat32CanonicalBits(float f) noexcept
{
	if (std::isnan(f))
		return UINT64_C(0x7fc00000);
	uint32_t bits = 0;
	std::memcpy(&bits, &f, sizeof(bits));
	if ((bits & 0x7FFFFFFFu) == 0u)
		return 0u;
	return static_cast<uint64_t>(bits);
}

static inline uint64_t
HashFloat64CanonicalBits(double d) noexcept
{
	if (std::isnan(d))
		return UINT64_C(0x7ff8000000000000);
	uint64_t bits = 0;
	std::memcpy(&bits, &d, sizeof(bits));
	if ((bits & UINT64_C(0x7FFFFFFFFFFFFFFF)) == 0u)
		return 0u;
	return bits;
}

static inline bool
Float32EqualPg(float a, float b) noexcept
{
	return (std::isnan(a) && std::isnan(b)) || a == b;
}

static inline bool
Float64EqualPg(double a, double b) noexcept
{
	return (std::isnan(a) && std::isnan(b)) || a == b;
}

static inline bool
LayoutHasStringColumns(const TupleDataLayout *layout)
{
	for (uint16_t i = 0; i < layout->column_count; ++i)
	{
		if (layout->columns[i].kind == TdcColumnKind::STRING_REF)
			return true;
	}
	return false;
}

static inline bool
LayoutHasFloatColumns(const TupleDataLayout *layout)
{
	for (uint16_t i = 0; i < layout->column_count; ++i)
	{
		if (layout->columns[i].kind == TdcColumnKind::FLOAT32 ||
			layout->columns[i].kind == TdcColumnKind::FLOAT64)
			return true;
	}
	return false;
}

static inline uint32_t
LayoutGroupRegionWidth(const TupleDataLayout *layout)
{
	uint32_t width = 0;
	for (uint16_t i = 0; i < layout->column_count; ++i)
	{
		const TdcColumnDesc &col = layout->columns[i];
		width = std::max<uint32_t>(width, col.offset + col.width);
	}
	return width;
}


}  /* namespace */

uint64_t
HashGroup(const TupleDataLayout *layout,
          const PipelineChunk &chunk,
          uint16_t row_idx)
{
	Assert(layout != nullptr);
	Assert(row_idx < chunk.count);

	if (layout->column_count == 1 &&
		!(layout->validity_width > 0 && chunk.is_null(layout->columns[0].src_col_idx, row_idx)))
	{
		const TdcColumnDesc &col = layout->columns[0];
		Assert(col.src_col_idx < kDataChunkMaxSlots);
		switch (col.kind)
		{
			case TdcColumnKind::UINT8:
				return HashSingleGroupInt64Value(static_cast<int64_t>(chunk.get_uint8(col.src_col_idx, row_idx)));
			case TdcColumnKind::INT16:
				return HashSingleGroupInt32Value(static_cast<int32_t>(static_cast<uint16_t>(chunk.get_int16(col.src_col_idx, row_idx))));
			case TdcColumnKind::INT32:
				return HashSingleGroupInt32Value(chunk.get_int32(col.src_col_idx, row_idx));
			case TdcColumnKind::UINT32:
				return HashSingleGroupInt32Value(static_cast<int32_t>(chunk.get_uint32(col.src_col_idx, row_idx)));
			case TdcColumnKind::INT64:
				return HashSingleGroupInt64Value(chunk.get_int64(col.src_col_idx, row_idx));
			case TdcColumnKind::INT128:
				return HashSingleGroupInt64Value(static_cast<int64_t>(HashWideIntValue(chunk.get_int128(col.src_col_idx, row_idx))));
			default:
				break;
		}
	}

	uint64_t h = HashStart();

	for (uint16_t i = 0; i < layout->column_count; ++i)
	{
		const TdcColumnDesc &col = layout->columns[i];
		Assert(col.src_col_idx < kDataChunkMaxSlots);

		uint64_t value = 0;
		if (layout->validity_width > 0 && chunk.is_null(col.src_col_idx, row_idx))
		{
			value = UINT64CONST(0x9e3779b97f4a7c15);
		}
		else
		{
			switch (col.kind)
			{
				case TdcColumnKind::UINT8:
					value = static_cast<uint64_t>(chunk.get_uint8(col.src_col_idx, row_idx));
					break;
				case TdcColumnKind::INT16:
					value = static_cast<uint16_t>(chunk.get_int16(col.src_col_idx, row_idx));
					break;
				case TdcColumnKind::INT32:
					value = static_cast<uint32_t>(chunk.get_int32(col.src_col_idx, row_idx));
					break;
				case TdcColumnKind::UINT32:
					value = static_cast<uint64_t>(chunk.get_uint32(col.src_col_idx, row_idx));
					break;
				case TdcColumnKind::INT64:
					value = static_cast<uint64_t>(chunk.get_int64(col.src_col_idx, row_idx));
					break;
				case TdcColumnKind::INT128:
					value = HashWideIntValue(chunk.get_int128(col.src_col_idx, row_idx));
					break;
				case TdcColumnKind::FLOAT32:
					value = HashFloat32CanonicalBits(chunk.get_float32(col.src_col_idx, row_idx));
					break;
				case TdcColumnKind::FLOAT64:
					value = HashFloat64CanonicalBits(chunk.get_double(col.src_col_idx, row_idx));
					break;
				case TdcColumnKind::STRING_REF:
				{
					const VecStringRef ref = chunk.get_string_ref(col.src_col_idx, row_idx);
					const char *ptr = chunk.get_string_ptr(col.src_col_idx, row_idx);
					if (ptr == nullptr && ref.len != 0)
						elog(ERROR, "pg_yaap: STRING_REF chunk hashing missing arena backing");
					value = HashStringBytes(ref, ptr, col.flags);
					break;
				}
			}
		}
		h = HashCombine(h, value, i);
	}
	return Mix64(h ^ static_cast<uint64_t>(layout->column_count));
}

uint64_t
HashSingleGroupInt32Value(int32_t value)
{
	uint64_t h = HashStart();
	h = HashCombine(h, static_cast<uint32_t>(value), 0);
	return Mix64(h ^ 1u);
}

uint64_t
HashSingleGroupInt64Value(int64_t value)
{
	uint64_t h = HashStart();
	h = HashCombine(h, static_cast<uint64_t>(value), 0);
	return Mix64(h ^ 1u);
}

uint64_t
HashPairGroupInt32Values(int32_t v0, int32_t v1)
{
	uint64_t h = HashStart();
	h = HashCombine(h, static_cast<uint32_t>(v0), 0);
	h = HashCombine(h, static_cast<uint32_t>(v1), 1);
	return Mix64(h ^ 2u);
}

static inline uint64_t
HashSingleU64(uint64_t value) noexcept
{
	return Mix64(HashCombine(HashStart(), value, 0) ^ uint64_t{1});
}

static inline uint64_t
HashStringValue(const VecStringRef &ref, const char *arena_base, uint8_t col_flags)
{
	if (ref.len == 0)
		return HashStringBytes(ref, nullptr, col_flags);
	const char *ptr = VecStringRefDataPtr(ref, arena_base);
	if (ptr == nullptr)
		elog(ERROR, "pg_yaap: STRING_REF chunk hashing missing arena backing");
	return HashStringBytes(ref, ptr, col_flags);
}

template <typename T, typename ExtractFn>
static inline void
HashSingleFlatColLoop(const T *__restrict data,
					  uint16_t logical_n,
					  bool dense,
					  const uint16_t *__restrict sel,
					  uint64_t *__restrict out_hashes,
					  ExtractFn &&extract) noexcept
{
	if (dense)
	{
		for (uint16_t r = 0; r < logical_n; ++r)
			out_hashes[r] = HashSingleU64(extract(data[r]));
	}
	else
	{
		for (uint16_t s = 0; s < logical_n; ++s)
			out_hashes[s] = HashSingleU64(extract(data[sel[s]]));
	}
}

template <typename T0, typename T1, typename Ext0, typename Ext1>
static inline void
HashPairFlatColLoop(const T0 *__restrict d0,
					const T1 *__restrict d1,
					uint16_t logical_n,
					bool dense,
					const uint16_t *__restrict sel,
					uint64_t *__restrict out_hashes,
					Ext0 &&ext0,
					Ext1 &&ext1) noexcept
{
	if (dense)
	{
		for (uint16_t r = 0; r < logical_n; ++r)
		{
			uint64_t h = HashStart();
			h = HashCombine(h, ext0(d0[r]), 0);
			h = HashCombine(h, ext1(d1[r]), 1);
			out_hashes[r] = Mix64(h ^ uint64_t{2});
		}
	}
	else
	{
		for (uint16_t s = 0; s < logical_n; ++s)
		{
			const uint16_t r = sel[s];
			uint64_t h = HashStart();
			h = HashCombine(h, ext0(d0[r]), 0);
			h = HashCombine(h, ext1(d1[r]), 1);
			out_hashes[s] = Mix64(h ^ uint64_t{2});
		}
	}
}

YAAP_SIMD_HOT_FN void
HashSingleDenseI32Hot(const int32_t *__restrict d, uint16_t n, uint64_t *__restrict out) noexcept
{
	for (uint16_t r = 0; r < n; ++r)
		out[r] = HashSingleU64(static_cast<uint32_t>(d[r]));
}

YAAP_SIMD_HOT_FN void
HashSingleDenseI64Hot(const int64_t *__restrict d, uint16_t n, uint64_t *__restrict out) noexcept
{
	for (uint16_t r = 0; r < n; ++r)
		out[r] = HashSingleU64(static_cast<uint64_t>(d[r]));
}

YAAP_SIMD_HOT_FN void
HashPairDenseI32Hot(const int32_t *__restrict d0,
					const int32_t *__restrict d1,
					uint16_t n,
					uint64_t *__restrict out) noexcept
{
	for (uint16_t r = 0; r < n; ++r)
		out[r] = HashPairGroupInt32Values(d0[r], d1[r]);
}

YAAP_SIMD_HOT_FN void
HashPairDenseI64Hot(const int64_t *__restrict d0,
					const int64_t *__restrict d1,
					uint16_t n,
					uint64_t *__restrict out) noexcept
{
	for (uint16_t r = 0; r < n; ++r)
	{
		uint64_t h = HashStart();
		h = HashCombine(h, static_cast<uint64_t>(d0[r]), 0);
		h = HashCombine(h, static_cast<uint64_t>(d1[r]), 1);
		out[r] = Mix64(h ^ uint64_t{2});
	}
}

YAAP_SIMD_HOT_FN void
HashCombineDenseI32Hot(const int32_t *__restrict d,
					   uint16_t n,
					   uint64_t col_salt,
					   uint64_t *__restrict out) noexcept
{
	for (uint16_t r = 0; r < n; ++r)
		out[r] = Mix64(out[r] ^ Mix64(static_cast<uint32_t>(d[r]) + col_salt));
}

YAAP_SIMD_HOT_FN void
HashCombineDenseI64Hot(const int64_t *__restrict d,
					   uint16_t n,
					   uint64_t col_salt,
					   uint64_t *__restrict out) noexcept
{
	for (uint16_t r = 0; r < n; ++r)
		out[r] = Mix64(out[r] ^ Mix64(static_cast<uint64_t>(d[r]) + col_salt));
}

template <typename ExtFn>
static inline void
HashColumnWithNulls(uint16_t logical_n,
					bool dense,
					const uint16_t *__restrict sel,
					const ValidityMask<PIPELINE_DEFAULT_CHUNK_SIZE> *__restrict validity,
					uint64_t col_salt,
					uint64_t *__restrict out_hashes,
					ExtFn &&extract_val)
{
	static constexpr uint64_t kNullSentinel = UINT64CONST(0x9e3779b97f4a7c15);
	for (uint16_t s = 0; s < logical_n; ++s)
	{
		const uint16_t row = dense ? s : sel[s];
		const uint64_t val = validity->row_is_null(row) ? kNullSentinel : extract_val(row);
		out_hashes[s] = Mix64(out_hashes[s] ^ Mix64(val + col_salt));
	}
}

template <typename ExtFn>
static inline void
HashDictionaryColumnLoop(uint16_t logical_n,
						 bool dense,
						 const uint16_t *__restrict sel,
						 const uint16_t *__restrict dict_idx,
						 const ValidityMask<PIPELINE_DEFAULT_CHUNK_SIZE> *__restrict validity,
						 bool has_nulls,
						 uint64_t col_salt,
						 uint64_t *__restrict out_hashes,
						 ExtFn &&extract_src_val)
{
	static constexpr uint64_t kNullSentinel = UINT64CONST(0x9e3779b97f4a7c15);
	if (has_nulls)
	{
		for (uint16_t s = 0; s < logical_n; ++s)
		{
			const uint16_t row = dense ? s : sel[s];
			const uint16_t src_row = dict_idx[row];
			const uint64_t val = validity->row_is_null(src_row) ? kNullSentinel : extract_src_val(src_row);
			out_hashes[s] = Mix64(out_hashes[s] ^ Mix64(val + col_salt));
		}
		return;
	}
	for (uint16_t s = 0; s < logical_n; ++s)
	{
		const uint16_t row = dense ? s : sel[s];
		const uint64_t val = extract_src_val(dict_idx[row]);
		out_hashes[s] = Mix64(out_hashes[s] ^ Mix64(val + col_salt));
	}
}

void
HashGroupBatchLogical(const TupleDataLayout *layout,
                      const PipelineChunk &chunk,
                      uint64_t *__restrict out_hashes)
{
	Assert(layout != nullptr && out_hashes != nullptr);
	const uint16_t logical_n = chunk.logical_count();
	if (logical_n == 0)
		return;

	if (pg_yaap_jit_is_enabled())
	{
		if (LocalTdcGroupJitSlot *slot = ResolveTdcGroupJitSlot(layout, logical_n);
			slot != nullptr && slot->hash_batch_fn != nullptr)
		{
			YaapColumnSliceABI in_slices[kMaxTdcGroupJitCols];
			for (uint16_t c = 0; c < slot->num_in_cols; ++c)
				in_slices[c] = yaap::core::jit::BindReadColumnSlice(chunk, slot->in_slots[c]);
			const uint16_t *sel = chunk.has_selection ? chunk.sel_rows() : nullptr;
			slot->hash_batch_fn(in_slices, sel, logical_n, out_hashes,
								nullptr, nullptr, 0, 0, /*out_physical=*/0);
			return;
		}
	}

	const uint16_t ncols = layout->column_count;
	const bool check_nulls = (layout->validity_width > 0);
	const bool dense = !chunk.has_selection;
	const uint16_t *__restrict sel = chunk.sel_rows();

	/* Fast fused 1-column flat no-null paths across all 9 TdcColumnKinds. */
	if (ncols == 1)
	{
		const TdcColumnDesc &col0 = layout->columns[0];
		const uint16_t s0 = col0.src_col_idx;
		const ColumnVectorView v0 = chunk.vector_view(s0, TdcKindToPhysicalType(col0.kind));
		const bool has_nulls = check_nulls && v0.validity != nullptr && v0.validity->has_any_null(chunk.count);
		if (v0.encoding == VecEncodingKind::FLAT && v0.flat_data != nullptr && !has_nulls)
		{
			switch (col0.kind)
			{
				case TdcColumnKind::UINT8:
					HashSingleFlatColLoop(static_cast<const uint8_t *>(v0.flat_data), logical_n, dense, sel, out_hashes,
						[](uint8_t v) noexcept { return static_cast<uint64_t>(v); });
					return;
				case TdcColumnKind::INT16:
					HashSingleFlatColLoop(static_cast<const int16_t *>(v0.flat_data), logical_n, dense, sel, out_hashes,
						[](int16_t v) noexcept { return static_cast<uint64_t>(static_cast<uint16_t>(v)); });
					return;
				case TdcColumnKind::INT32:
					if (dense)
						HashSingleDenseI32Hot(static_cast<const int32_t *>(v0.flat_data), logical_n, out_hashes);
					else
						HashSingleFlatColLoop(static_cast<const int32_t *>(v0.flat_data), logical_n, false, sel, out_hashes,
							[](int32_t v) noexcept { return static_cast<uint64_t>(static_cast<uint32_t>(v)); });
					return;
				case TdcColumnKind::UINT32:
					HashSingleFlatColLoop(static_cast<const uint32_t *>(v0.flat_data), logical_n, dense, sel, out_hashes,
						[](uint32_t v) noexcept { return static_cast<uint64_t>(v); });
					return;
				case TdcColumnKind::INT64:
					if (dense)
						HashSingleDenseI64Hot(static_cast<const int64_t *>(v0.flat_data), logical_n, out_hashes);
					else
						HashSingleFlatColLoop(static_cast<const int64_t *>(v0.flat_data), logical_n, false, sel, out_hashes,
							[](int64_t v) noexcept { return static_cast<uint64_t>(v); });
					return;
				case TdcColumnKind::INT128:
					HashSingleFlatColLoop(static_cast<const NumericWideInt *>(v0.flat_data), logical_n, dense, sel, out_hashes,
						[](const NumericWideInt &v) noexcept { return HashWideIntValue(v); });
					return;
				case TdcColumnKind::FLOAT32:
					HashSingleFlatColLoop(static_cast<const float *>(v0.flat_data), logical_n, dense, sel, out_hashes,
						[](float v) noexcept { return HashFloat32CanonicalBits(v); });
					return;
				case TdcColumnKind::FLOAT64:
					HashSingleFlatColLoop(static_cast<const double *>(v0.flat_data), logical_n, dense, sel, out_hashes,
						[](double v) noexcept { return HashFloat64CanonicalBits(v); });
					return;
				case TdcColumnKind::STRING_REF:
				{
					const auto *__restrict data = static_cast<const VecStringRef *>(v0.flat_data);
					const uint8_t cflags = col0.flags;
					HashSingleFlatColLoop(data, logical_n, dense, sel, out_hashes,
						[cflags](const VecStringRef &v) { return HashStringValue(v, nullptr, cflags); });
					return;
				}
			}
		}
	}
	else if (ncols == 2)
	{
		const TdcColumnDesc &c0 = layout->columns[0];
		const TdcColumnDesc &c1 = layout->columns[1];
		const uint16_t s0 = c0.src_col_idx;
		const uint16_t s1 = c1.src_col_idx;
		const ColumnVectorView v0 = chunk.vector_view(s0, TdcKindToPhysicalType(c0.kind));
		const ColumnVectorView v1 = chunk.vector_view(s1, TdcKindToPhysicalType(c1.kind));
		const bool n0 = check_nulls && v0.validity != nullptr && v0.validity->has_any_null(chunk.count);
		const bool n1 = check_nulls && v1.validity != nullptr && v1.validity->has_any_null(chunk.count);
		if (v0.encoding == VecEncodingKind::FLAT && v1.encoding == VecEncodingKind::FLAT &&
			v0.flat_data != nullptr && v1.flat_data != nullptr && !n0 && !n1)
		{
			auto ext_u8  = [](uint8_t v) noexcept { return static_cast<uint64_t>(v); };
			auto ext_i16 = [](int16_t v) noexcept { return static_cast<uint64_t>(static_cast<uint16_t>(v)); };
			auto ext_i32 = [](int32_t v) noexcept { return static_cast<uint64_t>(static_cast<uint32_t>(v)); };
			auto ext_i64 = [](int64_t v) noexcept { return static_cast<uint64_t>(v); };

			if (c0.kind == TdcColumnKind::INT32 && c1.kind == TdcColumnKind::INT32)
			{
				if (dense)
					HashPairDenseI32Hot(static_cast<const int32_t *>(v0.flat_data),
										static_cast<const int32_t *>(v1.flat_data), logical_n, out_hashes);
				else
					HashPairFlatColLoop(static_cast<const int32_t *>(v0.flat_data),
										static_cast<const int32_t *>(v1.flat_data),
										logical_n, false, sel, out_hashes, ext_i32, ext_i32);
				return;
			}
			if (c0.kind == TdcColumnKind::INT64 && c1.kind == TdcColumnKind::INT64)
			{
				if (dense)
					HashPairDenseI64Hot(static_cast<const int64_t *>(v0.flat_data),
										static_cast<const int64_t *>(v1.flat_data), logical_n, out_hashes);
				else
					HashPairFlatColLoop(static_cast<const int64_t *>(v0.flat_data),
										static_cast<const int64_t *>(v1.flat_data),
										logical_n, false, sel, out_hashes, ext_i64, ext_i64);
				return;
			}
			if (c0.kind == TdcColumnKind::INT32 && c1.kind == TdcColumnKind::INT64)
			{
				HashPairFlatColLoop(static_cast<const int32_t *>(v0.flat_data),
									static_cast<const int64_t *>(v1.flat_data),
									logical_n, dense, sel, out_hashes, ext_i32, ext_i64);
				return;
			}
			if (c0.kind == TdcColumnKind::INT64 && c1.kind == TdcColumnKind::INT32)
			{
				HashPairFlatColLoop(static_cast<const int64_t *>(v0.flat_data),
									static_cast<const int32_t *>(v1.flat_data),
									logical_n, dense, sel, out_hashes, ext_i64, ext_i32);
				return;
			}
			if (c0.kind == TdcColumnKind::UINT8 && c1.kind == TdcColumnKind::UINT8)
			{
				HashPairFlatColLoop(static_cast<const uint8_t *>(v0.flat_data),
									static_cast<const uint8_t *>(v1.flat_data),
									logical_n, dense, sel, out_hashes, ext_u8, ext_u8);
				return;
			}
			if (c0.kind == TdcColumnKind::INT32 && c1.kind == TdcColumnKind::UINT8)
			{
				HashPairFlatColLoop(static_cast<const int32_t *>(v0.flat_data),
									static_cast<const uint8_t *>(v1.flat_data),
									logical_n, dense, sel, out_hashes, ext_i32, ext_u8);
				return;
			}
			if (c0.kind == TdcColumnKind::UINT8 && c1.kind == TdcColumnKind::INT32)
			{
				HashPairFlatColLoop(static_cast<const uint8_t *>(v0.flat_data),
									static_cast<const int32_t *>(v1.flat_data),
									logical_n, dense, sel, out_hashes, ext_u8, ext_i32);
				return;
			}
			if (c0.kind == TdcColumnKind::INT16 && c1.kind == TdcColumnKind::INT32)
			{
				HashPairFlatColLoop(static_cast<const int16_t *>(v0.flat_data),
									static_cast<const int32_t *>(v1.flat_data),
									logical_n, dense, sel, out_hashes, ext_i16, ext_i32);
				return;
			}
			if (c0.kind == TdcColumnKind::INT32 && c1.kind == TdcColumnKind::INT16)
			{
				HashPairFlatColLoop(static_cast<const int32_t *>(v0.flat_data),
									static_cast<const int16_t *>(v1.flat_data),
									logical_n, dense, sel, out_hashes, ext_i32, ext_i16);
				return;
			}
		}
	}

	/* General K-column column-at-a-time vectorized hashing. */
	std::fill_n(out_hashes, logical_n, HashStart());
	for (uint16_t i = 0; i < ncols; ++i)
	{
		const TdcColumnDesc &col = layout->columns[i];
		const uint16_t slot = col.src_col_idx;
		Assert(slot < kDataChunkMaxSlots);

		const ColumnVectorView view = chunk.vector_view(slot, TdcKindToPhysicalType(col.kind));
		const uint64_t col_salt = UINT64CONST(0x9e3779b97f4a7c15) * static_cast<uint64_t>(i + 1);

		if (view.encoding == VecEncodingKind::CONSTANT)
		{
			uint64_t cval = 0;
			if (check_nulls && view.constant->is_null)
			{
				cval = UINT64CONST(0x9e3779b97f4a7c15);
			}
			else
			{
				switch (col.kind)
				{
					case TdcColumnKind::UINT8:      cval = static_cast<uint64_t>(view.constant->val.u8); break;
					case TdcColumnKind::INT16:      cval = static_cast<uint16_t>(view.constant->val.i16); break;
					case TdcColumnKind::INT32:      cval = static_cast<uint32_t>(view.constant->val.i32); break;
					case TdcColumnKind::UINT32:     cval = static_cast<uint64_t>(view.constant->val.u32); break;
					case TdcColumnKind::INT64:      cval = static_cast<uint64_t>(view.constant->val.i64); break;
					case TdcColumnKind::INT128:     cval = HashWideIntValue(view.constant->val.i128); break;
					case TdcColumnKind::FLOAT32:    cval = HashFloat32CanonicalBits(view.constant->val.f32); break;
					case TdcColumnKind::FLOAT64:    cval = HashFloat64CanonicalBits(view.constant->val.f64); break;
					case TdcColumnKind::STRING_REF: cval = HashStringValue(view.constant->val.str, nullptr, col.flags); break;
				}
			}
			const uint64_t mixed_lane = Mix64(cval + col_salt);
			for (uint16_t s = 0; s < logical_n; ++s)
				out_hashes[s] = Mix64(out_hashes[s] ^ mixed_lane);
			continue;
		}

		if (view.encoding == VecEncodingKind::DICTIONARY &&
			view.dict_size > 0 &&
			view.dict_size <= PIPELINE_DEFAULT_CHUNK_SIZE &&
			view.dict_indices != nullptr &&
			view.flat_data != nullptr)
		{
			uint64_t dict_mixed[PIPELINE_DEFAULT_CHUNK_SIZE];
			const uint16_t dsize = view.dict_size;
			const auto *__restrict dvm = check_nulls ? view.validity : nullptr;
			const bool dict_has_nulls = (dvm != nullptr && dvm->has_any_null(dsize));
			const uint64_t null_mixed = Mix64(UINT64CONST(0x9e3779b97f4a7c15) + col_salt);
			switch (col.kind)
			{
				case TdcColumnKind::UINT8:
				{
					const auto *__restrict dvals = static_cast<const uint8_t *>(view.flat_data);
					for (uint16_t d = 0; d < dsize; ++d)
						dict_mixed[d] = (dict_has_nulls && dvm->row_is_null(d))
							? null_mixed
							: Mix64(static_cast<uint64_t>(dvals[d]) + col_salt);
					break;
				}
				case TdcColumnKind::INT16:
				{
					const auto *__restrict dvals = static_cast<const int16_t *>(view.flat_data);
					for (uint16_t d = 0; d < dsize; ++d)
						dict_mixed[d] = (dict_has_nulls && dvm->row_is_null(d))
							? null_mixed
							: Mix64(static_cast<uint64_t>(static_cast<uint16_t>(dvals[d])) + col_salt);
					break;
				}
				case TdcColumnKind::INT32:
				{
					const auto *__restrict dvals = static_cast<const int32_t *>(view.flat_data);
					for (uint16_t d = 0; d < dsize; ++d)
						dict_mixed[d] = (dict_has_nulls && dvm->row_is_null(d))
							? null_mixed
							: Mix64(static_cast<uint32_t>(dvals[d]) + col_salt);
					break;
				}
				case TdcColumnKind::UINT32:
				{
					const auto *__restrict dvals = static_cast<const uint32_t *>(view.flat_data);
					for (uint16_t d = 0; d < dsize; ++d)
						dict_mixed[d] = (dict_has_nulls && dvm->row_is_null(d))
							? null_mixed
							: Mix64(static_cast<uint64_t>(dvals[d]) + col_salt);
					break;
				}
				case TdcColumnKind::INT64:
				{
					const auto *__restrict dvals = static_cast<const int64_t *>(view.flat_data);
					for (uint16_t d = 0; d < dsize; ++d)
						dict_mixed[d] = (dict_has_nulls && dvm->row_is_null(d))
							? null_mixed
							: Mix64(static_cast<uint64_t>(dvals[d]) + col_salt);
					break;
				}
				case TdcColumnKind::INT128:
				{
					const auto *__restrict dvals = static_cast<const NumericWideInt *>(view.flat_data);
					for (uint16_t d = 0; d < dsize; ++d)
						dict_mixed[d] = (dict_has_nulls && dvm->row_is_null(d))
							? null_mixed
							: Mix64(HashWideIntValue(dvals[d]) + col_salt);
					break;
				}
				case TdcColumnKind::FLOAT32:
				{
					const auto *__restrict dvals = static_cast<const float *>(view.flat_data);
					for (uint16_t d = 0; d < dsize; ++d)
						dict_mixed[d] = (dict_has_nulls && dvm->row_is_null(d))
							? null_mixed
							: Mix64(HashFloat32CanonicalBits(dvals[d]) + col_salt);
					break;
				}
				case TdcColumnKind::FLOAT64:
				{
					const auto *__restrict dvals = static_cast<const double *>(view.flat_data);
					for (uint16_t d = 0; d < dsize; ++d)
						dict_mixed[d] = (dict_has_nulls && dvm->row_is_null(d))
							? null_mixed
							: Mix64(HashFloat64CanonicalBits(dvals[d]) + col_salt);
					break;
				}
				case TdcColumnKind::STRING_REF:
				{
					const auto *__restrict dvals = static_cast<const VecStringRef *>(view.flat_data);
					const uint8_t cflags = col.flags;
					for (uint16_t d = 0; d < dsize; ++d)
					{
						dict_mixed[d] = (dict_has_nulls && dvm->row_is_null(d))
							? null_mixed
							: Mix64(HashStringValue(dvals[d], nullptr, cflags) + col_salt);
					}
					break;
				}
			}
			const uint16_t *__restrict didx = view.dict_indices;
			if (dense)
			{
				for (uint16_t r = 0; r < logical_n; ++r)
					out_hashes[r] = Mix64(out_hashes[r] ^ dict_mixed[didx[r]]);
			}
			else
			{
				for (uint16_t s = 0; s < logical_n; ++s)
					out_hashes[s] = Mix64(out_hashes[s] ^ dict_mixed[didx[sel[s]]]);
			}
			continue;
		}

		const bool col_has_nulls = check_nulls &&
			view.validity != nullptr &&
			view.validity->has_any_null(chunk.count);
		if (view.encoding == VecEncodingKind::FLAT && view.flat_data != nullptr && !col_has_nulls)
		{
			switch (col.kind)
			{
				case TdcColumnKind::UINT8:
				{
					const auto *__restrict d = static_cast<const uint8_t *>(view.flat_data);
					if (dense)
						for (uint16_t r = 0; r < logical_n; ++r)
							out_hashes[r] = Mix64(out_hashes[r] ^ Mix64(static_cast<uint64_t>(d[r]) + col_salt));
					else
						for (uint16_t s = 0; s < logical_n; ++s)
							out_hashes[s] = Mix64(out_hashes[s] ^ Mix64(static_cast<uint64_t>(d[sel[s]]) + col_salt));
					continue;
				}
				case TdcColumnKind::INT16:
				{
					const auto *__restrict d = static_cast<const int16_t *>(view.flat_data);
					if (dense)
						for (uint16_t r = 0; r < logical_n; ++r)
							out_hashes[r] = Mix64(out_hashes[r] ^ Mix64(static_cast<uint16_t>(d[r]) + col_salt));
					else
						for (uint16_t s = 0; s < logical_n; ++s)
							out_hashes[s] = Mix64(out_hashes[s] ^ Mix64(static_cast<uint16_t>(d[sel[s]]) + col_salt));
					continue;
				}
				case TdcColumnKind::INT32:
				{
					const auto *__restrict d = static_cast<const int32_t *>(view.flat_data);
					if (dense)
						HashCombineDenseI32Hot(d, logical_n, col_salt, out_hashes);
					else
						for (uint16_t s = 0; s < logical_n; ++s)
							out_hashes[s] = Mix64(out_hashes[s] ^ Mix64(static_cast<uint32_t>(d[sel[s]]) + col_salt));
					continue;
				}
				case TdcColumnKind::UINT32:
				{
					const auto *__restrict d = static_cast<const uint32_t *>(view.flat_data);
					if (dense)
						for (uint16_t r = 0; r < logical_n; ++r)
							out_hashes[r] = Mix64(out_hashes[r] ^ Mix64(static_cast<uint64_t>(d[r]) + col_salt));
					else
						for (uint16_t s = 0; s < logical_n; ++s)
							out_hashes[s] = Mix64(out_hashes[s] ^ Mix64(static_cast<uint64_t>(d[sel[s]]) + col_salt));
					continue;
				}
				case TdcColumnKind::INT64:
				{
					const auto *__restrict d = static_cast<const int64_t *>(view.flat_data);
					if (dense)
						HashCombineDenseI64Hot(d, logical_n, col_salt, out_hashes);
					else
						for (uint16_t s = 0; s < logical_n; ++s)
							out_hashes[s] = Mix64(out_hashes[s] ^ Mix64(static_cast<uint64_t>(d[sel[s]]) + col_salt));
					continue;
				}
				case TdcColumnKind::INT128:
				{
					const auto *__restrict d = static_cast<const NumericWideInt *>(view.flat_data);
					if (dense)
						for (uint16_t r = 0; r < logical_n; ++r)
							out_hashes[r] = Mix64(out_hashes[r] ^ Mix64(HashWideIntValue(d[r]) + col_salt));
					else
						for (uint16_t s = 0; s < logical_n; ++s)
							out_hashes[s] = Mix64(out_hashes[s] ^ Mix64(HashWideIntValue(d[sel[s]]) + col_salt));
					continue;
				}
				case TdcColumnKind::FLOAT32:
				{
					const auto *__restrict d = static_cast<const float *>(view.flat_data);
					if (dense)
						for (uint16_t r = 0; r < logical_n; ++r)
							out_hashes[r] = Mix64(out_hashes[r] ^ Mix64(HashFloat32CanonicalBits(d[r]) + col_salt));
					else
						for (uint16_t s = 0; s < logical_n; ++s)
							out_hashes[s] = Mix64(out_hashes[s] ^ Mix64(HashFloat32CanonicalBits(d[sel[s]]) + col_salt));
					continue;
				}
				case TdcColumnKind::FLOAT64:
				{
					const auto *__restrict d = static_cast<const double *>(view.flat_data);
					if (dense)
						for (uint16_t r = 0; r < logical_n; ++r)
							out_hashes[r] = Mix64(out_hashes[r] ^ Mix64(HashFloat64CanonicalBits(d[r]) + col_salt));
					else
						for (uint16_t s = 0; s < logical_n; ++s)
							out_hashes[s] = Mix64(out_hashes[s] ^ Mix64(HashFloat64CanonicalBits(d[sel[s]]) + col_salt));
					continue;
				}
				case TdcColumnKind::STRING_REF:
				{
					const auto *__restrict d = static_cast<const VecStringRef *>(view.flat_data);
					const uint8_t cflags = col.flags;
					if (dense)
						for (uint16_t r = 0; r < logical_n; ++r)
							out_hashes[r] = Mix64(out_hashes[r] ^ Mix64(HashStringValue(d[r], nullptr, cflags) + col_salt));
					else
						for (uint16_t s = 0; s < logical_n; ++s)
							out_hashes[s] = Mix64(out_hashes[s] ^ Mix64(HashStringValue(d[sel[s]], nullptr, cflags) + col_salt));
					continue;
				}
			}
		}

		if (view.encoding == VecEncodingKind::FLAT && view.flat_data != nullptr && col_has_nulls)
		{
			const ValidityMask<PIPELINE_DEFAULT_CHUNK_SIZE> *__restrict vmask = view.validity;
			switch (col.kind)
			{
				case TdcColumnKind::UINT8:
				{
					const auto *__restrict d = static_cast<const uint8_t *>(view.flat_data);
					HashColumnWithNulls(logical_n, dense, sel, vmask, col_salt, out_hashes,
						[d](uint16_t row) noexcept { return static_cast<uint64_t>(d[row]); });
					continue;
				}
				case TdcColumnKind::INT16:
				{
					const auto *__restrict d = static_cast<const int16_t *>(view.flat_data);
					HashColumnWithNulls(logical_n, dense, sel, vmask, col_salt, out_hashes,
						[d](uint16_t row) noexcept { return static_cast<uint64_t>(static_cast<uint16_t>(d[row])); });
					continue;
				}
				case TdcColumnKind::INT32:
				{
					const auto *__restrict d = static_cast<const int32_t *>(view.flat_data);
					HashColumnWithNulls(logical_n, dense, sel, vmask, col_salt, out_hashes,
						[d](uint16_t row) noexcept { return static_cast<uint64_t>(static_cast<uint32_t>(d[row])); });
					continue;
				}
				case TdcColumnKind::UINT32:
				{
					const auto *__restrict d = static_cast<const uint32_t *>(view.flat_data);
					HashColumnWithNulls(logical_n, dense, sel, vmask, col_salt, out_hashes,
						[d](uint16_t row) noexcept { return static_cast<uint64_t>(d[row]); });
					continue;
				}
				case TdcColumnKind::INT64:
				{
					const auto *__restrict d = static_cast<const int64_t *>(view.flat_data);
					HashColumnWithNulls(logical_n, dense, sel, vmask, col_salt, out_hashes,
						[d](uint16_t row) noexcept { return static_cast<uint64_t>(d[row]); });
					continue;
				}
				case TdcColumnKind::INT128:
				{
					const auto *__restrict d = static_cast<const NumericWideInt *>(view.flat_data);
					HashColumnWithNulls(logical_n, dense, sel, vmask, col_salt, out_hashes,
						[d](uint16_t row) noexcept { return HashWideIntValue(d[row]); });
					continue;
				}
				case TdcColumnKind::FLOAT32:
				{
					const auto *__restrict d = static_cast<const float *>(view.flat_data);
					HashColumnWithNulls(logical_n, dense, sel, vmask, col_salt, out_hashes,
						[d](uint16_t row) noexcept { return HashFloat32CanonicalBits(d[row]); });
					continue;
				}
				case TdcColumnKind::FLOAT64:
				{
					const auto *__restrict d = static_cast<const double *>(view.flat_data);
					HashColumnWithNulls(logical_n, dense, sel, vmask, col_salt, out_hashes,
						[d](uint16_t row) noexcept { return HashFloat64CanonicalBits(d[row]); });
					continue;
				}
				case TdcColumnKind::STRING_REF:
				{
					const auto *__restrict d = static_cast<const VecStringRef *>(view.flat_data);
					const uint8_t cflags = col.flags;
					HashColumnWithNulls(logical_n, dense, sel, vmask, col_salt, out_hashes,
						[d, cflags](uint16_t row) { return HashStringValue(d[row], nullptr, cflags); });
					continue;
				}
			}
		}

		if (view.encoding == VecEncodingKind::DICTIONARY &&
			view.dict_indices != nullptr &&
			view.flat_data != nullptr)
		{
			const ValidityMask<PIPELINE_DEFAULT_CHUNK_SIZE> *__restrict vmask = view.validity;
			const bool dict_has_nulls = check_nulls && vmask != nullptr && !vmask->all_valid;
			const uint16_t *__restrict d_idx = view.dict_indices;
			switch (col.kind)
			{
				case TdcColumnKind::UINT8:
				{
					const auto *__restrict d = static_cast<const uint8_t *>(view.flat_data);
					HashDictionaryColumnLoop(logical_n, dense, sel, d_idx, vmask, dict_has_nulls, col_salt, out_hashes,
						[d](uint16_t sr) noexcept { return static_cast<uint64_t>(d[sr]); });
					continue;
				}
				case TdcColumnKind::INT16:
				{
					const auto *__restrict d = static_cast<const int16_t *>(view.flat_data);
					HashDictionaryColumnLoop(logical_n, dense, sel, d_idx, vmask, dict_has_nulls, col_salt, out_hashes,
						[d](uint16_t sr) noexcept { return static_cast<uint64_t>(static_cast<uint16_t>(d[sr])); });
					continue;
				}
				case TdcColumnKind::INT32:
				{
					const auto *__restrict d = static_cast<const int32_t *>(view.flat_data);
					HashDictionaryColumnLoop(logical_n, dense, sel, d_idx, vmask, dict_has_nulls, col_salt, out_hashes,
						[d](uint16_t sr) noexcept { return static_cast<uint64_t>(static_cast<uint32_t>(d[sr])); });
					continue;
				}
				case TdcColumnKind::UINT32:
				{
					const auto *__restrict d = static_cast<const uint32_t *>(view.flat_data);
					HashDictionaryColumnLoop(logical_n, dense, sel, d_idx, vmask, dict_has_nulls, col_salt, out_hashes,
						[d](uint16_t sr) noexcept { return static_cast<uint64_t>(d[sr]); });
					continue;
				}
				case TdcColumnKind::INT64:
				{
					const auto *__restrict d = static_cast<const int64_t *>(view.flat_data);
					HashDictionaryColumnLoop(logical_n, dense, sel, d_idx, vmask, dict_has_nulls, col_salt, out_hashes,
						[d](uint16_t sr) noexcept { return static_cast<uint64_t>(d[sr]); });
					continue;
				}
				case TdcColumnKind::INT128:
				{
					const auto *__restrict d = static_cast<const NumericWideInt *>(view.flat_data);
					HashDictionaryColumnLoop(logical_n, dense, sel, d_idx, vmask, dict_has_nulls, col_salt, out_hashes,
						[d](uint16_t sr) noexcept { return HashWideIntValue(d[sr]); });
					continue;
				}
				case TdcColumnKind::FLOAT32:
				{
					const auto *__restrict d = static_cast<const float *>(view.flat_data);
					HashDictionaryColumnLoop(logical_n, dense, sel, d_idx, vmask, dict_has_nulls, col_salt, out_hashes,
						[d](uint16_t sr) noexcept { return HashFloat32CanonicalBits(d[sr]); });
					continue;
				}
				case TdcColumnKind::FLOAT64:
				{
					const auto *__restrict d = static_cast<const double *>(view.flat_data);
					HashDictionaryColumnLoop(logical_n, dense, sel, d_idx, vmask, dict_has_nulls, col_salt, out_hashes,
						[d](uint16_t sr) noexcept { return HashFloat64CanonicalBits(d[sr]); });
					continue;
				}
				case TdcColumnKind::STRING_REF:
				{
					const auto *__restrict d = static_cast<const VecStringRef *>(view.flat_data);
					const uint8_t cflags = col.flags;
					HashDictionaryColumnLoop(logical_n, dense, sel, d_idx, vmask, dict_has_nulls, col_salt, out_hashes,
						[d, cflags](uint16_t sr) { return HashStringValue(d[sr], nullptr, cflags); });
					continue;
				}
			}
		}

		for (uint16_t s = 0; s < logical_n; ++s)
		{
			const uint16_t row_idx = dense ? s : sel[s];
			uint64_t value = 0;
			if (check_nulls && chunk.is_null(slot, row_idx))
			{
				value = UINT64CONST(0x9e3779b97f4a7c15);
			}
			else
			{
				switch (col.kind)
				{
					case TdcColumnKind::UINT8:   value = static_cast<uint64_t>(chunk.get_uint8(slot, row_idx)); break;
					case TdcColumnKind::INT16:   value = static_cast<uint16_t>(chunk.get_int16(slot, row_idx)); break;
					case TdcColumnKind::INT32:   value = static_cast<uint32_t>(chunk.get_int32(slot, row_idx)); break;
					case TdcColumnKind::UINT32:  value = static_cast<uint64_t>(chunk.get_uint32(slot, row_idx)); break;
					case TdcColumnKind::INT64:   value = static_cast<uint64_t>(chunk.get_int64(slot, row_idx)); break;
					case TdcColumnKind::INT128:  value = HashWideIntValue(chunk.get_int128(slot, row_idx)); break;
					case TdcColumnKind::FLOAT32: value = HashFloat32CanonicalBits(chunk.get_float32(slot, row_idx)); break;
					case TdcColumnKind::FLOAT64: value = HashFloat64CanonicalBits(chunk.get_double(slot, row_idx)); break;
					case TdcColumnKind::STRING_REF:
						value = HashStringValue(chunk.get_string_ref(slot, row_idx),
												nullptr,
												col.flags);
						break;
				}
			}
			out_hashes[s] = Mix64(out_hashes[s] ^ Mix64(value + col_salt));
		}
	}

	const uint64_t count_tag = static_cast<uint64_t>(ncols);
	for (uint16_t s = 0; s < logical_n; ++s)
		out_hashes[s] = Mix64(out_hashes[s] ^ count_tag);
}

static bool
BuildTdcGroupJitPlan(const TupleDataLayout *layout,
                     LocalTdcGroupJitSlot &slot) noexcept
{
	if (layout == nullptr || layout->column_count == 0 ||
		layout->column_count > kMaxTdcGroupJitCols)
		return false;

	if (layout->column_count == 1)
	{
		const TdcColumnKind k0 = layout->columns[0].kind;
		if (k0 != TdcColumnKind::STRING_REF &&
			k0 != TdcColumnKind::INT128 &&
			k0 != TdcColumnKind::FLOAT32 &&
			k0 != TdcColumnKind::FLOAT64)
			return false;
	}

	slot.num_in_cols = 0;
	for (uint16_t i = 0; i < layout->column_count; ++i)
	{
		const TdcColumnDesc &col = layout->columns[i];
		if (col.src_col_idx >= kDataChunkMaxSlots)
			return false;
		if ((col.flags & kTdcColFlagIsInterval) != 0)
			return false;
		if (static_cast<uint8_t>(col.kind) > YAAP_TDC_COL_STRING_REF)
			return false;

		uint16_t mapped = UINT16_MAX;
		for (uint16_t c = 0; c < slot.num_in_cols; ++c)
		{
			if (slot.in_slots[c] == col.src_col_idx)
			{
				mapped = c;
				break;
			}
		}
		if (mapped == UINT16_MAX)
		{
			mapped = slot.num_in_cols++;
			slot.in_slots[mapped] = col.src_col_idx;
		}

		YaapTdcGroupColABI &gc = slot.cols[i];
		gc.col_kind = static_cast<uint8_t>(col.kind);
		gc.col_flags = ((col.flags & kTdcColFlagTrimsTrailingSpaces) != 0)
			? YAAP_TDC_COL_FLAG_TRIM_SPACES : YAAP_TDC_COL_FLAG_NONE;
		gc.in_col_idx = mapped;
		gc.null_bit_idx = i;
		gc._pad2 = 0;
		gc.row_offset = col.offset;
	}

	slot.row_has_validity = (layout->validity_width > 0) ? 1u : 0u;
	slot.can_scatter_init = 1u;
	slot.num_agg_inits = 0;
	const TdcAggregateDesc *aggs = layout->aggregates();
	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
	{
		const TdcAggregateDesc &agg = aggs[a];
		if (agg.kind == TdcAggKind::GENERIC_CALLBACK ||
			agg.kind == TdcAggKind::LIST_AGG)
		{
			slot.can_scatter_init = 0u;
			slot.num_agg_inits = 0;
			break;
		}
		if (agg.kind == TdcAggKind::MIN_NUMERIC || agg.kind == TdcAggKind::MAX_NUMERIC)
		{
			if (slot.num_agg_inits >= kMaxTdcGroupJitAggInits)
			{
				slot.can_scatter_init = 0u;
				slot.num_agg_inits = 0;
				break;
			}
			YaapTdcAggInitABI &ai = slot.agg_inits[slot.num_agg_inits++];
			ai.byte_offset = agg.offset;
			ai._pad = 0;
			ai.init_u64 = (agg.kind == TdcAggKind::MAX_NUMERIC)
				? static_cast<uint64_t>(INT64_MIN)
				: static_cast<uint64_t>(INT64_MAX);
		}
		else if (agg.kind == TdcAggKind::MIN_STRING || agg.kind == TdcAggKind::MAX_STRING)
		{
			if (slot.num_agg_inits >= kMaxTdcGroupJitAggInits)
			{
				slot.can_scatter_init = 0u;
				slot.num_agg_inits = 0;
				break;
			}
			YaapTdcAggInitABI &ai = slot.agg_inits[slot.num_agg_inits++];
			ai.byte_offset = agg.offset + 8u;
			ai._pad = 0;
			ai.init_u64 = static_cast<uint64_t>(TdcStringRef::kUninitializedAggTag) << 32;
		}
	}
	return true;
}

static uint64_t
ComputeTdcGroupLayoutFastSig(const TupleDataLayout *layout) noexcept
{
	uint64_t h = 14695981039346656037ULL;
	h ^= layout->row_width;
	h *= 1099511628211ULL;
	h ^= (static_cast<uint64_t>(layout->column_count) << 16) |
		 (static_cast<uint64_t>(layout->aggregate_count) << 32) |
		 static_cast<uint64_t>(layout->validity_width);
	h *= 1099511628211ULL;
	for (uint16_t i = 0; i < layout->column_count; ++i)
	{
		const TdcColumnDesc &c = layout->columns[i];
		const uint64_t packed =
			static_cast<uint64_t>(c.kind) |
			(static_cast<uint64_t>(c.flags) << 8) |
			(static_cast<uint64_t>(c.src_col_idx) << 16) |
			(static_cast<uint64_t>(c.offset) << 32);
		h ^= packed;
		h *= 1099511628211ULL;
	}
	const TdcAggregateDesc *aggs = layout->aggregates();
	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
	{
		const uint64_t packed =
			static_cast<uint64_t>(aggs[a].kind) |
			(static_cast<uint64_t>(aggs[a].offset) << 16);
		h ^= packed;
		h *= 1099511628211ULL;
	}
	return h;
}

LocalTdcGroupJitSlot *
ResolveTdcGroupJitSlot(const TupleDataLayout *layout, uint16_t batch_rows) noexcept
{
	if (layout == nullptr || layout->column_count == 0 ||
		layout->column_count > kMaxTdcGroupJitCols)
		return nullptr;

	static constexpr uint32_t kCacheSlots = 32;
	static LocalTdcGroupJitSlot cache[kCacheSlots]{};

	const uint64_t cur_epoch = pg_yaap_jit_kernel_cache_epoch();
	const uintptr_t raw = reinterpret_cast<uintptr_t>(layout);
	const uint32_t idx0 = static_cast<uint32_t>((raw >> 5) ^ (raw >> 13)) & (kCacheSlots - 1u);
	const uint32_t idx1 = (idx0 + 1u) & (kCacheSlots - 1u);
	const uint64_t sig = ComputeTdcGroupLayoutFastSig(layout);

	auto matches = [&](const LocalTdcGroupJitSlot &s) noexcept {
		return s.epoch == cur_epoch &&
			   s.layout_ptr == layout &&
			   s.row_width == layout->row_width &&
			   s.col_count == layout->column_count &&
			   s.agg_count == layout->aggregate_count &&
			   s.sig_hash == sig;
	};

	LocalTdcGroupJitSlot *slot = nullptr;
	if (matches(cache[idx0]))
		slot = &cache[idx0];
	else if (matches(cache[idx1]))
		slot = &cache[idx1];
	else
	{
		slot = (cache[idx0].epoch != cur_epoch || cache[idx0].observed_rows <= cache[idx1].observed_rows)
			? &cache[idx0] : &cache[idx1];
		*slot = LocalTdcGroupJitSlot{};
		slot->epoch = cur_epoch;
		slot->layout_ptr = layout;
		slot->row_width = layout->row_width;
		slot->col_count = layout->column_count;
		slot->agg_count = layout->aggregate_count;
		slot->sig_hash = sig;
		slot->eligible = BuildTdcGroupJitPlan(layout, *slot);
	}

	if (!slot->eligible || slot->compile_failed)
		return nullptr;

	slot->observed_rows += batch_rows;
	if (slot->hash_batch_fn == nullptr || slot->match_fn == nullptr)
	{
		const uint32_t equiv_chunks = static_cast<uint32_t>(
			(slot->observed_rows + PIPELINE_DEFAULT_CHUNK_SIZE - 1u) / PIPELINE_DEFAULT_CHUNK_SIZE);
		const bool should_compile = pg_yaap_jit_should_compile_adaptive(equiv_chunks);

		YaapTdcGroupJitRequest req{};
		req.abi_version = YAAP_JIT_RUNTIME_ABI_VERSION;
		req.opt_tier = YAAP_JIT_OPT_LIGHT_O1;
		req.row_has_validity = slot->row_has_validity;
		req.can_scatter_init = slot->can_scatter_init;
		req.row_width = slot->row_width;
		req.row_validity_offset = slot->row_has_validity
			? TupleDataLayoutValidityOffset(layout) : 0u;
		req.num_cols = slot->col_count;
		req.num_in_cols = slot->num_in_cols;
		req.num_agg_inits = slot->num_agg_inits;
		req.cols = slot->cols;
		req.agg_inits = slot->num_agg_inits > 0 ? slot->agg_inits : nullptr;

		if (!pg_yaap_get_or_compile_tdc_group_kernel(
				&req, !should_compile,
				&slot->hash_batch_fn, &slot->match_fn, &slot->scatter_init_fn) ||
			slot->hash_batch_fn == nullptr || slot->match_fn == nullptr)
		{
			if (should_compile)
				slot->compile_failed = true;
			return nullptr;
		}
	}
	return slot;
}

void
HashGroupBatchPhysical(const TupleDataLayout *layout,
                       const PipelineChunk &chunk,
                       uint64_t *__restrict out_hashes)
{
	const uint16_t logical_n = chunk.logical_count();
	if (logical_n == 0)
		return;
	if (!chunk.has_selection)
	{
		HashGroupBatchLogical(layout, chunk, out_hashes);
		return;
	}
	if (pg_yaap_jit_is_enabled())
	{
		if (LocalTdcGroupJitSlot *slot = ResolveTdcGroupJitSlot(layout, logical_n);
			slot != nullptr && slot->hash_batch_fn != nullptr)
		{
			YaapColumnSliceABI in_slices[kMaxTdcGroupJitCols];
			for (uint16_t c = 0; c < slot->num_in_cols; ++c)
				in_slices[c] = yaap::core::jit::BindReadColumnSlice(chunk, slot->in_slots[c]);
			slot->hash_batch_fn(in_slices, chunk.sel_rows(), logical_n, out_hashes,
								nullptr, nullptr, 0, 0, /*out_physical=*/1);
			return;
		}
	}
	uint64_t logical_hashes[PIPELINE_DEFAULT_CHUNK_SIZE];
	HashGroupBatchLogical(layout, chunk, logical_hashes);
	const uint16_t *__restrict sel = chunk.sel_rows();
	for (uint16_t s = 0; s < logical_n; ++s)
		out_hashes[sel[s]] = logical_hashes[s];
}

void
HashGroupAndPartitionBatchPhysical(const TupleDataLayout *layout,
                                   const PipelineChunk &chunk,
                                   uint64_t *__restrict out_hashes,
                                   uint32_t *__restrict out_partitions,
                                   uint16_t *__restrict io_part_counts,
                                   uint8_t partition_shift,
                                   uint32_t partition_mask)
{
	const uint16_t logical_n = chunk.logical_count();
	if (logical_n == 0)
		return;

	if (pg_yaap_jit_is_enabled())
	{
		if (LocalTdcGroupJitSlot *slot = ResolveTdcGroupJitSlot(layout, logical_n);
			slot != nullptr && slot->hash_batch_fn != nullptr)
		{
			YaapColumnSliceABI in_slices[kMaxTdcGroupJitCols];
			for (uint16_t c = 0; c < slot->num_in_cols; ++c)
				in_slices[c] = yaap::core::jit::BindReadColumnSlice(chunk, slot->in_slots[c]);
			const uint16_t *sel = chunk.has_selection ? chunk.sel_rows() : nullptr;
			const bool emit_parts_inline = (out_partitions != nullptr && io_part_counts != nullptr);
			slot->hash_batch_fn(in_slices, sel, logical_n, out_hashes,
								emit_parts_inline ? out_partitions : nullptr,
								emit_parts_inline ? io_part_counts : nullptr,
								partition_shift, partition_mask, /*out_physical=*/1);
			if (out_partitions != nullptr && !emit_parts_inline)
			{
				for (uint16_t s = 0; s < logical_n; ++s)
				{
					const uint16_t row_idx = chunk.physical_row(s);
					out_partitions[row_idx] =
						static_cast<uint32_t>(out_hashes[row_idx] >> partition_shift) & partition_mask;
				}
			}
			return;
		}
	}

	HashGroupBatchPhysical(layout, chunk, out_hashes);
	if (out_partitions != nullptr)
	{
		for (uint16_t s = 0; s < logical_n; ++s)
		{
			const uint16_t row_idx = chunk.physical_row(s);
			const uint32_t p =
				static_cast<uint32_t>(out_hashes[row_idx] >> partition_shift) & partition_mask;
			out_partitions[row_idx] = p;
			if (io_part_counts != nullptr)
				++io_part_counts[p];
		}
	}
}

uint64_t
HashGroupRow(const TupleDataLayout *layout,
             const TupleDataCollection *tdc,
             const uint8_t *row_ptr)
{
	Assert(layout != nullptr && row_ptr != nullptr);

	if (layout->column_count == 1 &&
		!(layout->validity_width > 0 && TupleDataLayoutColumnIsNull(layout, row_ptr, 0)))
	{
		const TdcColumnDesc &col = layout->columns[0];
		switch (col.kind)
		{
			case TdcColumnKind::UINT8:
			{
				uint8_t v;
				std::memcpy(&v, row_ptr + col.offset, sizeof(v));
				return HashSingleGroupInt64Value(static_cast<int64_t>(v));
			}
			case TdcColumnKind::INT16:
			{
				int16_t v;
				std::memcpy(&v, row_ptr + col.offset, sizeof(v));
				return HashSingleGroupInt32Value(static_cast<int32_t>(static_cast<uint16_t>(v)));
			}
			case TdcColumnKind::INT32:
			{
				int32_t v;
				std::memcpy(&v, row_ptr + col.offset, sizeof(v));
				return HashSingleGroupInt32Value(v);
			}
			case TdcColumnKind::UINT32:
			{
				uint32_t v;
				std::memcpy(&v, row_ptr + col.offset, sizeof(v));
				return HashSingleGroupInt32Value(static_cast<int32_t>(v));
			}
			case TdcColumnKind::INT64:
			{
				int64_t v;
				std::memcpy(&v, row_ptr + col.offset, sizeof(v));
				return HashSingleGroupInt64Value(v);
			}
			case TdcColumnKind::INT128:
			{
				NumericWideInt v = ReadWide128At(row_ptr, col.offset);
				return HashSingleGroupInt64Value(static_cast<int64_t>(HashWideIntValue(v)));
			}
			default:
				break;
		}
	}

	uint64_t h = HashStart();
	for (uint16_t i = 0; i < layout->column_count; ++i)
	{
		const TdcColumnDesc &col = layout->columns[i];
		Assert(i < kDataChunkMaxSlots);

		uint64_t value = 0;
		if (layout->validity_width > 0 && TupleDataLayoutColumnIsNull(layout, row_ptr, i))
		{
			value = UINT64CONST(0x9e3779b97f4a7c15);
		}
		else
		{
			switch (col.kind)
			{
				case TdcColumnKind::UINT8:
				{
					uint8_t v;
					std::memcpy(&v, row_ptr + col.offset, sizeof(v));
					value = static_cast<uint64_t>(v);
					break;
				}
				case TdcColumnKind::INT16:
				{
					int16_t v;
					std::memcpy(&v, row_ptr + col.offset, sizeof(v));
					value = static_cast<uint16_t>(v);
					break;
				}
				case TdcColumnKind::INT32:
				{
					int32_t v;
					std::memcpy(&v, row_ptr + col.offset, sizeof(v));
					value = static_cast<uint32_t>(v);
					break;
				}
				case TdcColumnKind::UINT32:
				{
					uint32_t v;
					std::memcpy(&v, row_ptr + col.offset, sizeof(v));
					value = static_cast<uint64_t>(v);
					break;
				}
				case TdcColumnKind::INT64:
				{
					int64_t v;
					std::memcpy(&v, row_ptr + col.offset, sizeof(v));
					value = static_cast<uint64_t>(v);
					break;
				}
				case TdcColumnKind::INT128:
				{
					value = HashWideIntValue(ReadWide128At(row_ptr, col.offset));
					break;
				}
				case TdcColumnKind::FLOAT32:
				{
					float v;
					std::memcpy(&v, row_ptr + col.offset, sizeof(v));
					value = HashFloat32CanonicalBits(v);
					break;
				}
				case TdcColumnKind::FLOAT64:
				{
					double v;
					std::memcpy(&v, row_ptr + col.offset, sizeof(v));
					value = HashFloat64CanonicalBits(v);
					break;
				}
				case TdcColumnKind::STRING_REF:
				{
					TdcStringRef ref;
					std::memcpy(&ref, row_ptr + col.offset, sizeof(ref));
					const char *ptr = TdcStringRefDataPtr(ref,
						tdc != nullptr ? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(tdc)) : nullptr);
					if (ptr == nullptr && ref.len != 0)
						elog(ERROR, "pg_yaap: STRING_REF row-store hashing missing heap backing");
					value = HashStringBytes(ref, ptr, col.flags);
					break;
				}
			}
		}
		h = HashCombine(h, value, i);
	}
	return Mix64(h ^ static_cast<uint64_t>(layout->column_count));
}

bool
MatchGroup(const TupleDataLayout *layout,
           const TupleDataCollection *tdc,
           const uint8_t *row_ptr,
           const PipelineChunk &chunk,
           uint16_t row_idx)
{
	Assert(layout != nullptr && row_ptr != nullptr);
	Assert(row_idx < chunk.count);

	for (uint16_t i = 0; i < layout->column_count; ++i)
	{
		const TdcColumnDesc &col = layout->columns[i];
		Assert(col.src_col_idx < kDataChunkMaxSlots);
		if (layout->validity_width > 0)
		{
			const bool row_null = TupleDataLayoutColumnIsNull(layout, row_ptr, i);
			const bool chunk_null = chunk.is_null(col.src_col_idx, row_idx);
			if (row_null != chunk_null)
				return false;
			if (row_null)
				continue;
		}

		switch (col.kind)
		{
			case TdcColumnKind::UINT8:
			{
				uint8_t row_v;
				std::memcpy(&row_v, row_ptr + col.offset, sizeof(row_v));
				if (row_v != chunk.get_uint8(col.src_col_idx, row_idx))
					return false;
				break;
			}
			case TdcColumnKind::INT16:
			{
				int16_t row_v;
				std::memcpy(&row_v, row_ptr + col.offset, sizeof(row_v));
				if (row_v != chunk.get_int16(col.src_col_idx, row_idx))
					return false;
				break;
			}
			case TdcColumnKind::INT32:
			{
				int32_t row_v;
				std::memcpy(&row_v, row_ptr + col.offset, sizeof(row_v));
				if (row_v != chunk.get_int32(col.src_col_idx, row_idx))
					return false;
				break;
			}
			case TdcColumnKind::UINT32:
			{
				uint32_t row_v;
				std::memcpy(&row_v, row_ptr + col.offset, sizeof(row_v));
				if (row_v != chunk.get_uint32(col.src_col_idx, row_idx))
					return false;
				break;
			}
			case TdcColumnKind::INT64:
			{
				int64_t row_v;
				std::memcpy(&row_v, row_ptr + col.offset, sizeof(row_v));
				if (row_v != chunk.get_int64(col.src_col_idx, row_idx))
					return false;
				break;
			}
			case TdcColumnKind::INT128:
			{
				const NumericWideInt row_v = ReadWide128At(row_ptr, col.offset);
				if (row_v != chunk.get_int128(col.src_col_idx, row_idx))
					return false;
				break;
			}
			case TdcColumnKind::FLOAT32:
			{
				float row_v;
				std::memcpy(&row_v, row_ptr + col.offset, sizeof(row_v));
				if (!Float32EqualPg(row_v, chunk.get_float32(col.src_col_idx, row_idx)))
					return false;
				break;
			}
			case TdcColumnKind::FLOAT64:
			{
				double row_v;
				std::memcpy(&row_v, row_ptr + col.offset, sizeof(row_v));
				if (!Float64EqualPg(row_v, chunk.get_double(col.src_col_idx, row_idx)))
					return false;
				break;
			}
			case TdcColumnKind::STRING_REF:
			{
				TdcStringRef row_ref;
				std::memcpy(&row_ref, row_ptr + col.offset, sizeof(row_ref));
				const VecStringRef chunk_ref = chunk.get_string_ref(col.src_col_idx, row_idx);
				const char *row_ptr_data = TdcStringRefDataPtr(row_ref,
					tdc != nullptr ? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(tdc)) : nullptr);
				const char *chunk_ptr_data = chunk.get_string_ptr(col.src_col_idx, row_idx);
				if (!MatchStringBytes(row_ref, row_ptr_data, col.flags,
									  chunk_ref, chunk_ptr_data, col.flags,
									  "pg_yaap: STRING_REF row-store match missing backing storage"))
					return false;
				break;
			}
		}
	}
	return true;
}

bool
MatchGroupLayouts(const TupleDataLayout *row_layout,
                  const TupleDataCollection *tdc,
                  const uint8_t *row_ptr,
                  const TupleDataLayout *chunk_layout,
                  const PipelineChunk &chunk,
                  uint16_t row_idx)
{
	Assert(row_layout != nullptr && chunk_layout != nullptr && row_ptr != nullptr);
	Assert(row_idx < chunk.count);
	if (row_layout->column_count != chunk_layout->column_count)
		return false;

	if (row_layout->validity_width == 0 && !LayoutHasStringColumns(row_layout) && row_layout->column_count == 1)
	{
		const TdcColumnDesc &row_col = row_layout->columns[0];
		const TdcColumnDesc &chunk_col = chunk_layout->columns[0];
		if (row_col.kind != chunk_col.kind || row_col.width != chunk_col.width)
			return false;
		Assert(chunk_col.src_col_idx < kDataChunkMaxSlots);
		switch (row_col.kind)
		{
			case TdcColumnKind::UINT8:
			{
				uint8_t row_v;
				std::memcpy(&row_v, row_ptr + row_col.offset, sizeof(row_v));
				return row_v == chunk.get_uint8(chunk_col.src_col_idx, row_idx);
			}
			case TdcColumnKind::INT16:
			{
				int16_t row_v;
				std::memcpy(&row_v, row_ptr + row_col.offset, sizeof(row_v));
				return row_v == chunk.get_int16(chunk_col.src_col_idx, row_idx);
			}
			case TdcColumnKind::INT32:
			{
				int32_t row_v;
				std::memcpy(&row_v, row_ptr + row_col.offset, sizeof(row_v));
				return row_v == chunk.get_int32(chunk_col.src_col_idx, row_idx);
			}
			case TdcColumnKind::UINT32:
			{
				uint32_t row_v;
				std::memcpy(&row_v, row_ptr + row_col.offset, sizeof(row_v));
				return row_v == chunk.get_uint32(chunk_col.src_col_idx, row_idx);
			}
			case TdcColumnKind::INT64:
			{
				int64_t row_v;
				std::memcpy(&row_v, row_ptr + row_col.offset, sizeof(row_v));
				return row_v == chunk.get_int64(chunk_col.src_col_idx, row_idx);
			}
			case TdcColumnKind::INT128:
				return ReadWide128At(row_ptr, row_col.offset) ==
					chunk.get_int128(chunk_col.src_col_idx, row_idx);
			case TdcColumnKind::FLOAT32:
			{
				float row_v;
				std::memcpy(&row_v, row_ptr + row_col.offset, sizeof(row_v));
				return Float32EqualPg(row_v, chunk.get_float32(chunk_col.src_col_idx, row_idx));
			}
			case TdcColumnKind::FLOAT64:
			{
				double row_v;
				std::memcpy(&row_v, row_ptr + row_col.offset, sizeof(row_v));
				return Float64EqualPg(row_v, chunk.get_double(chunk_col.src_col_idx, row_idx));
			}
			case TdcColumnKind::STRING_REF:
				break;
		}
	}

	if (row_layout->validity_width == 0 && !LayoutHasStringColumns(row_layout) && row_layout->column_count == 2 &&
		row_layout->columns[0].kind == TdcColumnKind::INT32 &&
		row_layout->columns[1].kind == TdcColumnKind::INT32 &&
		chunk_layout->columns[0].kind == TdcColumnKind::INT32 &&
		chunk_layout->columns[1].kind == TdcColumnKind::INT32)
	{
		const TdcColumnDesc &row_col0 = row_layout->columns[0];
		const TdcColumnDesc &row_col1 = row_layout->columns[1];
		const TdcColumnDesc &chunk_col0 = chunk_layout->columns[0];
		const TdcColumnDesc &chunk_col1 = chunk_layout->columns[1];
		int32_t row_v0;
		int32_t row_v1;
		std::memcpy(&row_v0, row_ptr + row_col0.offset, sizeof(row_v0));
		std::memcpy(&row_v1, row_ptr + row_col1.offset, sizeof(row_v1));
		return row_v0 == chunk.get_int32(chunk_col0.src_col_idx, row_idx) &&
			row_v1 == chunk.get_int32(chunk_col1.src_col_idx, row_idx);
	}

	for (uint16_t i = 0; i < row_layout->column_count; ++i)
	{
		const TdcColumnDesc &row_col = row_layout->columns[i];
		const TdcColumnDesc &chunk_col = chunk_layout->columns[i];
		if (row_layout->validity_width > 0)
		{
			const bool row_null = TupleDataLayoutColumnIsNull(row_layout, row_ptr, i);
			const bool chunk_null = chunk.is_null(chunk_col.src_col_idx, row_idx);
			if (row_null != chunk_null)
				return false;
			if (row_null)
				continue;
		}
		if (row_col.kind != chunk_col.kind || row_col.width != chunk_col.width)
			return false;
		Assert(chunk_col.src_col_idx < kDataChunkMaxSlots);

		switch (row_col.kind)
		{
			case TdcColumnKind::UINT8:
			{
				uint8_t row_v;
				std::memcpy(&row_v, row_ptr + row_col.offset, sizeof(row_v));
				if (row_v != chunk.get_uint8(chunk_col.src_col_idx, row_idx))
					return false;
				break;
			}
			case TdcColumnKind::INT16:
			{
				int16_t row_v;
				std::memcpy(&row_v, row_ptr + row_col.offset, sizeof(row_v));
				if (row_v != chunk.get_int16(chunk_col.src_col_idx, row_idx))
					return false;
				break;
			}
			case TdcColumnKind::INT32:
			{
				int32_t row_v;
				std::memcpy(&row_v, row_ptr + row_col.offset, sizeof(row_v));
				if (row_v != chunk.get_int32(chunk_col.src_col_idx, row_idx))
					return false;
				break;
			}
			case TdcColumnKind::UINT32:
			{
				uint32_t row_v;
				std::memcpy(&row_v, row_ptr + row_col.offset, sizeof(row_v));
				if (row_v != chunk.get_uint32(chunk_col.src_col_idx, row_idx))
					return false;
				break;
			}
			case TdcColumnKind::INT64:
			{
				int64_t row_v;
				std::memcpy(&row_v, row_ptr + row_col.offset, sizeof(row_v));
				if (row_v != chunk.get_int64(chunk_col.src_col_idx, row_idx))
					return false;
				break;
			}
			case TdcColumnKind::INT128:
			{
				if (ReadWide128At(row_ptr, row_col.offset) != chunk.get_int128(chunk_col.src_col_idx, row_idx))
					return false;
				break;
			}
			case TdcColumnKind::FLOAT32:
			{
				float row_v;
				std::memcpy(&row_v, row_ptr + row_col.offset, sizeof(row_v));
				if (!Float32EqualPg(row_v, chunk.get_float32(chunk_col.src_col_idx, row_idx)))
					return false;
				break;
			}
			case TdcColumnKind::FLOAT64:
			{
				double row_v;
				std::memcpy(&row_v, row_ptr + row_col.offset, sizeof(row_v));
				if (!Float64EqualPg(row_v, chunk.get_double(chunk_col.src_col_idx, row_idx)))
					return false;
				break;
			}
			case TdcColumnKind::STRING_REF:
			{
				TdcStringRef row_ref;
				std::memcpy(&row_ref, row_ptr + row_col.offset, sizeof(row_ref));
				const VecStringRef chunk_ref = chunk.get_string_ref(chunk_col.src_col_idx, row_idx);
				const char *row_ptr_data = TdcStringRefDataPtr(row_ref,
					tdc != nullptr ? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(tdc)) : nullptr);
				const char *chunk_ptr_data = chunk.get_string_ptr(chunk_col.src_col_idx, row_idx);
				if (!MatchStringBytes(row_ref, row_ptr_data,
									  row_col.flags,
									  chunk_ref, chunk_ptr_data,
									  chunk_col.flags,
									  "pg_yaap: STRING_REF cross-layout match missing backing storage"))
					return false;
				break;
			}
		}
	}
	return true;
}

void
MatchGroupBatch(const TupleDataLayout *layout,
                const TupleDataCollection *tdc,
                const uint8_t *const *row_ptrs,
                const PipelineChunk &chunk,
                const uint16_t *row_indices,
                uint16_t count,
                bool *matches)
{
	Assert(layout != nullptr && row_ptrs != nullptr && row_indices != nullptr && matches != nullptr);
	Assert(count <= PIPELINE_DEFAULT_CHUNK_SIZE);

	if (layout->column_count == 1 &&
		!chunk.has_any_dictionary_on_slot(layout->columns[0].src_col_idx) &&
		!chunk.is_constant(layout->columns[0].src_col_idx))
	{
		const TdcColumnDesc &col = layout->columns[0];
		const auto *vm = layout->validity_width > 0
			? chunk.try_validity(col.src_col_idx)
			: nullptr;
		const bool has_nulls = (vm != nullptr && !vm->all_valid);
		if (col.kind == TdcColumnKind::INT32)
		{
			const int32_t *__restrict cvals = chunk.try_int32_col(col.src_col_idx);
			const uint32_t off = col.offset;
			if (!has_nulls)
			{
				const uint32_t val_off = TupleDataLayoutValidityOffset(layout);
				const bool check_row_null = (layout->validity_width > 0);
				for (uint16_t i = 0; i < count; ++i)
				{
					const uint8_t *rp = row_ptrs[i];
					if (rp == nullptr || (check_row_null && (rp[val_off] & 1u) != 0))
					{
						matches[i] = false;
						continue;
					}
					int32_t rv;
					std::memcpy(&rv, rp + off, sizeof(rv));
					matches[i] = (rv == cvals[row_indices[i]]);
				}
			}
			else
			{
				const uint32_t val_off = TupleDataLayoutValidityOffset(layout);
				for (uint16_t i = 0; i < count; ++i)
				{
					const uint8_t *rp = row_ptrs[i];
					if (rp == nullptr)
					{
						matches[i] = false;
						continue;
					}
					const uint16_t ridx = row_indices[i];
					const bool row_null = (rp[val_off] & 1u) != 0;
					const bool chunk_null = vm->row_is_null(ridx);
					if (row_null != chunk_null)
					{
						matches[i] = false;
						continue;
					}
					if (row_null)
					{
						matches[i] = true;
						continue;
					}
					int32_t rv;
					std::memcpy(&rv, rp + off, sizeof(rv));
					matches[i] = (rv == cvals[ridx]);
				}
			}
			return;
		}
		if (col.kind == TdcColumnKind::INT64)
		{
			const int64_t *__restrict cvals = chunk.try_int64_col(col.src_col_idx);
			const uint32_t off = col.offset;
			if (!has_nulls)
			{
				const uint32_t val_off = TupleDataLayoutValidityOffset(layout);
				const bool check_row_null = (layout->validity_width > 0);
				for (uint16_t i = 0; i < count; ++i)
				{
					const uint8_t *rp = row_ptrs[i];
					if (rp == nullptr || (check_row_null && (rp[val_off] & 1u) != 0))
					{
						matches[i] = false;
						continue;
					}
					int64_t rv;
					std::memcpy(&rv, rp + off, sizeof(rv));
					matches[i] = (rv == cvals[row_indices[i]]);
				}
			}
			else
			{
				const uint32_t val_off = TupleDataLayoutValidityOffset(layout);
				for (uint16_t i = 0; i < count; ++i)
				{
					const uint8_t *rp = row_ptrs[i];
					if (rp == nullptr)
					{
						matches[i] = false;
						continue;
					}
					const uint16_t ridx = row_indices[i];
					const bool row_null = (rp[val_off] & 1u) != 0;
					const bool chunk_null = vm->row_is_null(ridx);
					if (row_null != chunk_null)
					{
						matches[i] = false;
						continue;
					}
					if (row_null)
					{
						matches[i] = true;
						continue;
					}
					int64_t rv;
					std::memcpy(&rv, rp + off, sizeof(rv));
					matches[i] = (rv == cvals[ridx]);
				}
			}
			return;
		}
	}
	if (layout->validity_width == 0 && !LayoutHasStringColumns(layout) && layout->column_count == 1)
	{
		const TdcColumnDesc &col = layout->columns[0];
		const uint32_t off = col.offset;
		if (!chunk.is_constant(col.src_col_idx) && !chunk.has_dictionary(col.src_col_idx))
		{
			if (col.kind == TdcColumnKind::INT32)
			{
				if (const int32_t *__restrict col_data = chunk.try_int32_col(col.src_col_idx))
				{
					for (uint16_t i = 0; i < count; ++i)
					{
						if (row_ptrs[i] == nullptr) { matches[i] = false; continue; }
						int32_t row_v;
						std::memcpy(&row_v, row_ptrs[i] + off, sizeof(row_v));
						matches[i] = (row_v == col_data[row_indices[i]]);
					}
					return;
				}
			}
			if (col.kind == TdcColumnKind::INT64)
			{
				if (const int64_t *__restrict col_data = chunk.try_int64_col(col.src_col_idx))
				{
					for (uint16_t i = 0; i < count; ++i)
					{
						if (row_ptrs[i] == nullptr) { matches[i] = false; continue; }
						int64_t row_v;
						std::memcpy(&row_v, row_ptrs[i] + off, sizeof(row_v));
						matches[i] = (row_v == col_data[row_indices[i]]);
					}
					return;
				}
			}
			if (col.kind == TdcColumnKind::FLOAT64)
			{
				if (const double *__restrict col_data = chunk.try_double_col(col.src_col_idx))
				{
					for (uint16_t i = 0; i < count; ++i)
					{
						if (row_ptrs[i] == nullptr) { matches[i] = false; continue; }
						double row_v;
						std::memcpy(&row_v, row_ptrs[i] + off, sizeof(row_v));
						matches[i] = Float64EqualPg(row_v, col_data[row_indices[i]]);
					}
					return;
				}
			}
		}
	}

	if (layout->validity_width == 0 && !LayoutHasStringColumns(layout) && layout->column_count == 2 &&
		layout->columns[0].kind == TdcColumnKind::INT32 &&
		layout->columns[1].kind == TdcColumnKind::INT32)
	{
		const TdcColumnDesc &col0 = layout->columns[0];
		const TdcColumnDesc &col1 = layout->columns[1];
		const int32_t *__restrict col0_data = (!chunk.is_constant(col0.src_col_idx) && !chunk.has_dictionary(col0.src_col_idx))
			? chunk.try_int32_col(col0.src_col_idx) : nullptr;
		const int32_t *__restrict col1_data = (!chunk.is_constant(col1.src_col_idx) && !chunk.has_dictionary(col1.src_col_idx))
			? chunk.try_int32_col(col1.src_col_idx) : nullptr;
		if (col0_data != nullptr && col1_data != nullptr)
		{
			const uint32_t off0 = col0.offset;
			const uint32_t off1 = col1.offset;
			for (uint16_t i = 0; i < count; ++i)
			{
				if (row_ptrs[i] == nullptr)
				{
					matches[i] = false;
					continue;
				}
				int32_t row_v0;
				int32_t row_v1;
				std::memcpy(&row_v0, row_ptrs[i] + off0, sizeof(row_v0));
				std::memcpy(&row_v1, row_ptrs[i] + off1, sizeof(row_v1));
				const uint16_t r = row_indices[i];
				matches[i] = (row_v0 == col0_data[r]) && (row_v1 == col1_data[r]);
			}
			return;
		}
	}

	for (uint16_t i = 0; i < count; ++i)
		matches[i] = row_ptrs[i] != nullptr && MatchGroup(layout, tdc, row_ptrs[i], chunk, row_indices[i]);
}

bool
MatchGroupRow(const TupleDataLayout *layout,
              const TupleDataCollection *tdc_a,
              const uint8_t *row_a,
              const TupleDataCollection *tdc_b,
              const uint8_t *row_b)
{
	Assert(layout != nullptr && row_a != nullptr && row_b != nullptr);

	if (layout->column_count == 1)
	{
		const TdcColumnDesc &col = layout->columns[0];
		if (col.kind == TdcColumnKind::INT32)
		{
			if (layout->validity_width > 0)
			{
				const uint32_t val_off = TupleDataLayoutValidityOffset(layout);
				const bool null_a = (row_a[val_off] & 1u) != 0;
				const bool null_b = (row_b[val_off] & 1u) != 0;
				if (null_a != null_b)
					return false;
				if (null_a)
					return true;
			}
			int32_t va, vb;
			std::memcpy(&va, row_a + col.offset, sizeof(va));
			std::memcpy(&vb, row_b + col.offset, sizeof(vb));
			return va == vb;
		}
		if (col.kind == TdcColumnKind::INT64)
		{
			if (layout->validity_width > 0)
			{
				const uint32_t val_off = TupleDataLayoutValidityOffset(layout);
				const bool null_a = (row_a[val_off] & 1u) != 0;
				const bool null_b = (row_b[val_off] & 1u) != 0;
				if (null_a != null_b)
					return false;
				if (null_a)
					return true;
			}
			int64_t va, vb;
			std::memcpy(&va, row_a + col.offset, sizeof(va));
			std::memcpy(&vb, row_b + col.offset, sizeof(vb));
			return va == vb;
		}
	}

	if (!LayoutHasStringColumns(layout) && !LayoutHasFloatColumns(layout))
	{
		if (layout->validity_width > 0 &&
			std::memcmp(row_a + TupleDataLayoutValidityOffset(layout),
			            row_b + TupleDataLayoutValidityOffset(layout),
			            layout->validity_width) != 0)
			return false;
		return std::memcmp(row_a, row_b, LayoutGroupRegionWidth(layout)) == 0;
	}

	for (uint16_t i = 0; i < layout->column_count; ++i)
	{
		const TdcColumnDesc &col = layout->columns[i];
		Assert(i < kDataChunkMaxSlots);
		if (layout->validity_width > 0)
		{
			const bool null_a = TupleDataLayoutColumnIsNull(layout, row_a, i);
			const bool null_b = TupleDataLayoutColumnIsNull(layout, row_b, i);
			if (null_a != null_b)
				return false;
			if (null_a)
				continue;
		}

		switch (col.kind)
		{
			case TdcColumnKind::FLOAT32:
			{
				float a, b;
				std::memcpy(&a, row_a + col.offset, sizeof(a));
				std::memcpy(&b, row_b + col.offset, sizeof(b));
				if (!Float32EqualPg(a, b))
					return false;
				break;
			}
			case TdcColumnKind::FLOAT64:
			{
				double a, b;
				std::memcpy(&a, row_a + col.offset, sizeof(a));
				std::memcpy(&b, row_b + col.offset, sizeof(b));
				if (!Float64EqualPg(a, b))
					return false;
				break;
			}
			case TdcColumnKind::STRING_REF:
			{
				TdcStringRef ref_a;
				TdcStringRef ref_b;
				std::memcpy(&ref_a, row_a + col.offset, sizeof(ref_a));
				std::memcpy(&ref_b, row_b + col.offset, sizeof(ref_b));
				const char *ptr_a = TdcStringRefDataPtr(ref_a,
					tdc_a != nullptr ? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(tdc_a)) : nullptr);
				const char *ptr_b = TdcStringRefDataPtr(ref_b,
					tdc_b != nullptr ? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(tdc_b)) : nullptr);
				if (!MatchStringBytes(ref_a, ptr_a, col.flags,
									  ref_b, ptr_b, col.flags,
									  "pg_yaap: STRING_REF row-store match missing heap backing"))
					return false;
				break;
			}
			default:
				if (std::memcmp(row_a + col.offset,
				                row_b + col.offset,
				                col.width) != 0)
					return false;
				break;
		}
	}
	return true;
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
