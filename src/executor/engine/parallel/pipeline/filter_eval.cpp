#include "parallel/pipeline/filter_eval.hpp"

extern "C" {
#include "postgres.h"
#include "utils/elog.h"
}

#include <algorithm>
#include <cstring>

namespace pg_yaap {
namespace pipeline {

namespace {

static inline const char *
FindSubstringFast(const char *haystack, uint32_t hlen, const char *needle, uint32_t nlen)
{
	if (nlen == 0)
		return haystack;
	if (nlen > hlen)
		return nullptr;
	if (nlen == 1)
		return static_cast<const char *>(
			std::memchr(haystack, static_cast<unsigned char>(needle[0]), hlen));
	return static_cast<const char *>(::memmem(haystack, hlen, needle, nlen));
}

static inline const char *
ResolveFilterConstString(const FilterStep &step, const char *string_consts)
{
	if (step.const_len == 0)
		return "";
	if (step.const_offset == UINT32_MAX)
		return reinterpret_cast<const char *>(&step.const_value);
	if (string_consts == nullptr)
		return nullptr;
	return string_consts + step.const_offset;
}

static inline int64_t
Pow10ScaleFactor(uint8_t exp)
{
	int64_t factor = 1;
	for (uint8_t i = 0; i < exp; ++i)
		factor *= 10;
	return factor;
}

static inline uint64_t
TailWordMask(uint16_t n)
{
	const uint16_t rem = n & 63u;
	return rem == 0 ? ~uint64_t{0} : ((uint64_t{1} << rem) - 1u);
}

static inline bool
CompareValuesInt32(int32_t l, int32_t r, QualOp op)
{
	switch (op)
	{
		case QualOp::LE: return l <= r;
		case QualOp::LT: return l <  r;
		case QualOp::EQ: return l == r;
		case QualOp::GE: return l >= r;
		case QualOp::GT: return l >  r;
		case QualOp::NE: return l != r;
	}
	return false;
}

static inline bool
CompareValuesInt64(int64_t l, int64_t r, QualOp op)
{
	switch (op)
	{
		case QualOp::LE: return l <= r;
		case QualOp::LT: return l <  r;
		case QualOp::EQ: return l == r;
		case QualOp::GE: return l >= r;
		case QualOp::GT: return l >  r;
		case QualOp::NE: return l != r;
	}
	return false;
}

static inline bool
CompareValuesWide128(NumericWideInt l, NumericWideInt r, QualOp op)
{
	switch (op)
	{
		case QualOp::LE: return l <= r;
		case QualOp::LT: return l <  r;
		case QualOp::EQ: return l == r;
		case QualOp::GE: return l >= r;
		case QualOp::GT: return l >  r;
		case QualOp::NE: return l != r;
	}
	return false;
}

struct ResolvedInputBinding {
	uint8_t slot = 0;
	ColumnDecodeKind decode_kind = ColumnDecodeKind::NONE;
	ColumnDecodeKind source_decode_kind = ColumnDecodeKind::NONE;
	uint8_t numeric_scale = 0;
};

static inline ResolvedInputBinding
ResolveInputBinding(const FilterInputDesc *inputs,
                    uint16_t n_inputs,
                    FilterInputSlotMode slot_mode,
                    uint16_t input_idx)
{
	ResolvedInputBinding b{};
	if (inputs == nullptr || input_idx >= n_inputs)
	{
		b.slot = static_cast<uint8_t>(input_idx);
		return b;
	}
	const FilterInputDesc &in = inputs[input_idx];
	if (slot_mode == FilterInputSlotMode::SCRATCH_INPUT_INDEX)
		b.slot = in.dst_col;
	else
		b.slot = in.attno > 0 ? static_cast<uint8_t>(in.attno - 1) : in.dst_col;
	b.decode_kind = in.decode_kind;
	b.source_decode_kind = in.source_decode_kind;
	b.numeric_scale = in.numeric_scale;
	return b;
}

static inline bool
IsInt32Kind(ColumnDecodeKind k)
{
	return k == ColumnDecodeKind::INT32_INT4 ||
		k == ColumnDecodeKind::INT32_DATE ||
		k == ColumnDecodeKind::INT32_CHAR;
}

static inline NumericWideInt
ReadPromotedWide128(const PipelineChunk &chunk,
                    const ResolvedInputBinding &b,
                    uint16_t row)
{
	if (IsInt32Kind(b.source_decode_kind))
	{
		const int64_t v = static_cast<int64_t>(chunk.get_int32(b.slot, row));
		if (b.decode_kind == ColumnDecodeKind::INT64_NUMERIC_SCALED && b.numeric_scale > 0)
			return WideIntFromInt64(v) * WideIntFromInt64(Pow10ScaleFactor(b.numeric_scale));
		return WideIntFromInt64(v);
	}
	if (b.source_decode_kind == ColumnDecodeKind::INT64_INT8 &&
		b.decode_kind == ColumnDecodeKind::INT64_NUMERIC_SCALED &&
		b.numeric_scale > 0)
	{
		return WideIntFromInt64(chunk.get_int64(b.slot, row)) *
			WideIntFromInt64(Pow10ScaleFactor(b.numeric_scale));
	}
	return chunk.get_wide128(b.slot, row);
}

static constexpr uint16_t kFilterDictDomainLimit = 1024;

static inline void
ScatterDictBoolToWords(const PipelineChunk &chunk,
					   const uint16_t *__restrict dict_indices,
					   const uint8_t *__restrict d_valid,
					   const uint8_t *__restrict d_true,
					   uint16_t logical_n,
					   FilterBoolVec &out)
{
	const uint16_t nwords = (logical_n + 63u) / 64u;
	if (!chunk.has_selection)
	{
		for (uint16_t w = 0; w < nwords; ++w)
		{
			const uint16_t base = static_cast<uint16_t>(w * 64u);
			const uint16_t limit = std::min<uint16_t>(64u, static_cast<uint16_t>(logical_n - base));
			uint64_t t_word = 0;
			uint64_t v_word = 0;
			for (uint16_t bit = 0; bit < limit; ++bit)
			{
				const uint16_t code = dict_indices[base + bit];
				v_word |= (static_cast<uint64_t>(d_valid[code]) << bit);
				t_word |= (static_cast<uint64_t>(d_true[code]) << bit);
			}
			out.valid_words[w] = v_word;
			out.true_words[w] = t_word;
		}
	}
	else
	{
		const uint16_t *__restrict sel = chunk.sel.row_ids;
		for (uint16_t w = 0; w < nwords; ++w)
		{
			const uint16_t base = static_cast<uint16_t>(w * 64u);
			const uint16_t limit = std::min<uint16_t>(64u, static_cast<uint16_t>(logical_n - base));
			uint64_t t_word = 0;
			uint64_t v_word = 0;
			for (uint16_t bit = 0; bit < limit; ++bit)
			{
				const uint16_t code = dict_indices[sel[base + bit]];
				v_word |= (static_cast<uint64_t>(d_valid[code]) << bit);
				t_word |= (static_cast<uint64_t>(d_true[code]) << bit);
			}
			out.valid_words[w] = v_word;
			out.true_words[w] = t_word;
		}
	}
}

template <typename StringPred>
static inline bool
TryEvalStringDictStep(const PipelineChunk &chunk,
					  uint8_t slot,
					  uint16_t logical_n,
					  FilterBoolVec &out,
					  StringPred &&pred)
{
	if (!chunk.has_string_dictionary(slot))
		return false;
	const VecDictionaryDesc &desc = chunk.string_dict[slot];
	const uint16_t *dindices = chunk.string_dict_indices.try_get(slot);
	const VecStringRef *dvals = chunk.string_columns.try_get(desc.source_slot);
	if (dindices == nullptr || dvals == nullptr ||
		desc.dict_size == 0 || desc.dict_size > kFilterDictDomainLimit ||
		(desc.source_slot != slot && chunk.is_constant(desc.source_slot)))
		return false;

	const uint8_t *dnulls = chunk.nulls.try_get(desc.source_slot);
	uint8_t d_valid[kFilterDictDomainLimit];
	uint8_t d_true[kFilterDictDomainLimit];
	for (uint16_t d = 0; d < desc.dict_size; ++d)
	{
		if (dnulls != nullptr && dnulls[d] != 0)
		{
			d_valid[d] = 0;
			d_true[d] = 0;
		}
		else
		{
			d_valid[d] = 1;
			d_true[d] = pred(dvals[d]) ? 1 : 0;
		}
	}
	ScatterDictBoolToWords(chunk, dindices, d_valid, d_true, logical_n, out);
	return true;
}

static inline bool
InputIsDirectFlatInt64(const PipelineChunk &chunk, const ResolvedInputBinding &b)
{
	if (chunk.is_constant(b.slot) || chunk.has_int64_dictionary(b.slot) || chunk.has_wide128(b.slot))
		return false;
	if (IsInt32Kind(b.source_decode_kind))
		return false;
	if (b.source_decode_kind == ColumnDecodeKind::INT64_INT8 &&
		b.decode_kind == ColumnDecodeKind::INT64_NUMERIC_SCALED &&
		b.numeric_scale > 0)
		return false;
	return chunk.int64_columns.has_slot(b.slot);
}

static inline bool
InputIsDirectFlatInt32(const PipelineChunk &chunk, const ResolvedInputBinding &b)
{
	return !chunk.is_constant(b.slot) &&
		!chunk.has_int32_dictionary(b.slot) &&
		chunk.int32_columns.has_slot(b.slot);
}

template <QualOp Op, typename T>
static inline uint64_t
EvalSimdCmpConstWord(const T *__restrict data, T rhs, uint16_t limit)
{
#if defined(__aarch64__)
	if (limit == 64u)
	{
		alignas(16) static constexpr uint8_t kBitWeights[16] = {
			1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u,
			1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u,
		};
		const uint8x16_t weights = vld1q_u8(kBitWeights);
		auto pack16 = [&](uint8x16_t m) -> uint64_t {
			const uint8x16_t w = vandq_u8(m, weights);
			const uint8x16_t p1 = vpaddq_u8(w, w);
			const uint8x16_t p2 = vpaddq_u8(p1, p1);
			const uint8x16_t p3 = vpaddq_u8(p2, p2);
			return static_cast<uint64_t>(vgetq_lane_u16(vreinterpretq_u16_u8(p3), 0));
		};
		if constexpr (sizeof(T) == 4)
		{
			const int32x4_t vr = vdupq_n_s32(static_cast<int32_t>(rhs));
			auto cmp4 = [&](const int32_t *p) -> uint32x4_t {
				const int32x4_t vl = vld1q_s32(p);
				if constexpr (Op == QualOp::LE) return vcleq_s32(vl, vr);
				if constexpr (Op == QualOp::LT) return vcltq_s32(vl, vr);
				if constexpr (Op == QualOp::EQ) return vceqq_s32(vl, vr);
				if constexpr (Op == QualOp::GE) return vcgeq_s32(vl, vr);
				if constexpr (Op == QualOp::GT) return vcgtq_s32(vl, vr);
				return vmvnq_u32(vceqq_s32(vl, vr));
			};
			auto group16 = [&](const int32_t *p) -> uint64_t {
				const uint16x8_t n0 = vcombine_u16(vqmovn_u32(cmp4(p + 0)), vqmovn_u32(cmp4(p + 4)));
				const uint16x8_t n1 = vcombine_u16(vqmovn_u32(cmp4(p + 8)), vqmovn_u32(cmp4(p + 12)));
				const uint8x16_t b = vcombine_u8(vqmovn_u16(n0), vqmovn_u16(n1));
				return pack16(b);
			};
			return group16(reinterpret_cast<const int32_t *>(data + 0)) |
				(group16(reinterpret_cast<const int32_t *>(data + 16)) << 16) |
				(group16(reinterpret_cast<const int32_t *>(data + 32)) << 32) |
				(group16(reinterpret_cast<const int32_t *>(data + 48)) << 48);
		}
		else
		{
			const int64x2_t vr = vdupq_n_s64(static_cast<int64_t>(rhs));
			auto cmp2 = [&](const int64_t *p) -> uint64x2_t {
				const int64x2_t vl = vld1q_s64(p);
				if constexpr (Op == QualOp::LE) return vcleq_s64(vl, vr);
				if constexpr (Op == QualOp::LT) return vcltq_s64(vl, vr);
				if constexpr (Op == QualOp::EQ) return vceqq_s64(vl, vr);
				if constexpr (Op == QualOp::GE) return vcgeq_s64(vl, vr);
				if constexpr (Op == QualOp::GT) return vcgtq_s64(vl, vr);
				return vreinterpretq_u64_u32(vmvnq_u32(vreinterpretq_u32_u64(vceqq_s64(vl, vr))));
			};
			auto group16 = [&](const int64_t *p) -> uint64_t {
				const uint32x4_t q0 = vcombine_u32(vmovn_u64(cmp2(p + 0)), vmovn_u64(cmp2(p + 2)));
				const uint32x4_t q1 = vcombine_u32(vmovn_u64(cmp2(p + 4)), vmovn_u64(cmp2(p + 6)));
				const uint32x4_t q2 = vcombine_u32(vmovn_u64(cmp2(p + 8)), vmovn_u64(cmp2(p + 10)));
				const uint32x4_t q3 = vcombine_u32(vmovn_u64(cmp2(p + 12)), vmovn_u64(cmp2(p + 14)));
				const uint16x8_t h0 = vcombine_u16(vmovn_u32(q0), vmovn_u32(q1));
				const uint16x8_t h1 = vcombine_u16(vmovn_u32(q2), vmovn_u32(q3));
				return pack16(vcombine_u8(vmovn_u16(h0), vmovn_u16(h1)));
			};
			return group16(reinterpret_cast<const int64_t *>(data + 0)) |
				(group16(reinterpret_cast<const int64_t *>(data + 16)) << 16) |
				(group16(reinterpret_cast<const int64_t *>(data + 32)) << 32) |
				(group16(reinterpret_cast<const int64_t *>(data + 48)) << 48);
		}
	}
#endif
	uint8_t cmp_bytes[64];
	for (uint16_t bit = 0; bit < limit; ++bit)
	{
		if constexpr (sizeof(T) == 4)
			cmp_bytes[bit] = CompareValuesInt32(static_cast<int32_t>(data[bit]), static_cast<int32_t>(rhs), Op) ? 1u : 0u;
		else
			cmp_bytes[bit] = CompareValuesInt64(static_cast<int64_t>(data[bit]), static_cast<int64_t>(rhs), Op) ? 1u : 0u;
	}
	return ::pg_yaap::detail::PackNonZeroBytes64(cmp_bytes, limit);
}

template <QualOp Op, typename T>
static inline uint64_t
EvalSimdCmpVarWord(const T *__restrict lcol, const T *__restrict rcol, uint16_t limit)
{
#if defined(__aarch64__)
	if (limit == 64u)
	{
		alignas(16) static constexpr uint8_t kBitWeights[16] = {
			1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u,
			1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u,
		};
		const uint8x16_t weights = vld1q_u8(kBitWeights);
		auto pack16 = [&](uint8x16_t m) -> uint64_t {
			const uint8x16_t w = vandq_u8(m, weights);
			const uint8x16_t p1 = vpaddq_u8(w, w);
			const uint8x16_t p2 = vpaddq_u8(p1, p1);
			const uint8x16_t p3 = vpaddq_u8(p2, p2);
			return static_cast<uint64_t>(vgetq_lane_u16(vreinterpretq_u16_u8(p3), 0));
		};
		if constexpr (sizeof(T) == 4)
		{
			auto cmp4 = [&](const int32_t *lp, const int32_t *rp) -> uint32x4_t {
				const int32x4_t vl = vld1q_s32(lp);
				const int32x4_t vr = vld1q_s32(rp);
				if constexpr (Op == QualOp::LE) return vcleq_s32(vl, vr);
				if constexpr (Op == QualOp::LT) return vcltq_s32(vl, vr);
				if constexpr (Op == QualOp::EQ) return vceqq_s32(vl, vr);
				if constexpr (Op == QualOp::GE) return vcgeq_s32(vl, vr);
				if constexpr (Op == QualOp::GT) return vcgtq_s32(vl, vr);
				return vmvnq_u32(vceqq_s32(vl, vr));
			};
			auto group16 = [&](const int32_t *lp, const int32_t *rp) -> uint64_t {
				const uint16x8_t n0 = vcombine_u16(vqmovn_u32(cmp4(lp + 0, rp + 0)), vqmovn_u32(cmp4(lp + 4, rp + 4)));
				const uint16x8_t n1 = vcombine_u16(vqmovn_u32(cmp4(lp + 8, rp + 8)), vqmovn_u32(cmp4(lp + 12, rp + 12)));
				return pack16(vcombine_u8(vqmovn_u16(n0), vqmovn_u16(n1)));
			};
			const auto *lp = reinterpret_cast<const int32_t *>(lcol);
			const auto *rp = reinterpret_cast<const int32_t *>(rcol);
			return group16(lp + 0, rp + 0) |
				(group16(lp + 16, rp + 16) << 16) |
				(group16(lp + 32, rp + 32) << 32) |
				(group16(lp + 48, rp + 48) << 48);
		}
		else
		{
			auto cmp2 = [&](const int64_t *lp, const int64_t *rp) -> uint64x2_t {
				const int64x2_t vl = vld1q_s64(lp);
				const int64x2_t vr = vld1q_s64(rp);
				if constexpr (Op == QualOp::LE) return vcleq_s64(vl, vr);
				if constexpr (Op == QualOp::LT) return vcltq_s64(vl, vr);
				if constexpr (Op == QualOp::EQ) return vceqq_s64(vl, vr);
				if constexpr (Op == QualOp::GE) return vcgeq_s64(vl, vr);
				if constexpr (Op == QualOp::GT) return vcgtq_s64(vl, vr);
				return vreinterpretq_u64_u32(vmvnq_u32(vreinterpretq_u32_u64(vceqq_s64(vl, vr))));
			};
			auto group16 = [&](const int64_t *lp, const int64_t *rp) -> uint64_t {
				const uint32x4_t q0 = vcombine_u32(vmovn_u64(cmp2(lp + 0, rp + 0)), vmovn_u64(cmp2(lp + 2, rp + 2)));
				const uint32x4_t q1 = vcombine_u32(vmovn_u64(cmp2(lp + 4, rp + 4)), vmovn_u64(cmp2(lp + 6, rp + 6)));
				const uint32x4_t q2 = vcombine_u32(vmovn_u64(cmp2(lp + 8, rp + 8)), vmovn_u64(cmp2(lp + 10, rp + 10)));
				const uint32x4_t q3 = vcombine_u32(vmovn_u64(cmp2(lp + 12, rp + 12)), vmovn_u64(cmp2(lp + 14, rp + 14)));
				const uint16x8_t h0 = vcombine_u16(vmovn_u32(q0), vmovn_u32(q1));
				const uint16x8_t h1 = vcombine_u16(vmovn_u32(q2), vmovn_u32(q3));
				return pack16(vcombine_u8(vmovn_u16(h0), vmovn_u16(h1)));
			};
			const auto *lp = reinterpret_cast<const int64_t *>(lcol);
			const auto *rp = reinterpret_cast<const int64_t *>(rcol);
			return group16(lp + 0, rp + 0) |
				(group16(lp + 16, rp + 16) << 16) |
				(group16(lp + 32, rp + 32) << 32) |
				(group16(lp + 48, rp + 48) << 48);
		}
	}
#endif
	uint8_t cmp_bytes[64];
	for (uint16_t bit = 0; bit < limit; ++bit)
	{
		if constexpr (sizeof(T) == 4)
			cmp_bytes[bit] = CompareValuesInt32(static_cast<int32_t>(lcol[bit]), static_cast<int32_t>(rcol[bit]), Op) ? 1u : 0u;
		else
			cmp_bytes[bit] = CompareValuesInt64(static_cast<int64_t>(lcol[bit]), static_cast<int64_t>(rcol[bit]), Op) ? 1u : 0u;
	}
	return ::pg_yaap::detail::PackNonZeroBytes64(cmp_bytes, limit);
}

template <QualOp Op, typename T>
static void
EvalDenseFlatCmpConst(const T *__restrict data,
                      const uint8_t *__restrict null_bytes,
                      T rhs,
                      uint16_t logical_n,
                      FilterBoolVec &out)
{
	const uint16_t nwords = (logical_n + 63u) / 64u;
	for (uint16_t w = 0; w < nwords; ++w)
	{
		const uint16_t base = static_cast<uint16_t>(w * 64u);
		const uint16_t limit = std::min<uint16_t>(64u, static_cast<uint16_t>(logical_n - base));
		const uint64_t t_word = EvalSimdCmpConstWord<Op, T>(data + base, rhs, limit);
		const uint64_t tail = (w + 1 == nwords) ? TailWordMask(logical_n) : ~uint64_t{0};
		const uint64_t null_mask = (null_bytes != nullptr)
			? ::pg_yaap::detail::PackNonZeroBytes64(null_bytes + base, limit)
			: 0;
		const uint64_t v_word = (~null_mask) & tail;
		out.valid_words[w] = v_word;
		out.true_words[w] = t_word & v_word;
	}
}

template <QualOp Op, typename T>
static void
EvalDenseFlatCmpVar(const T *__restrict lcol,
                    const T *__restrict rcol,
                    const uint8_t *__restrict ln,
                    const uint8_t *__restrict rn,
                    uint16_t logical_n,
                    FilterBoolVec &out)
{
	const uint16_t nwords = (logical_n + 63u) / 64u;
	for (uint16_t w = 0; w < nwords; ++w)
	{
		const uint16_t base = static_cast<uint16_t>(w * 64u);
		const uint16_t limit = std::min<uint16_t>(64u, static_cast<uint16_t>(logical_n - base));
		const uint64_t t_word = EvalSimdCmpVarWord<Op, T>(lcol + base, rcol + base, limit);
		const uint64_t tail = (w + 1 == nwords) ? TailWordMask(logical_n) : ~uint64_t{0};
		uint64_t null_mask = 0;
		if (ln != nullptr)
			null_mask |= ::pg_yaap::detail::PackNonZeroBytes64(ln + base, limit);
		if (rn != nullptr)
			null_mask |= ::pg_yaap::detail::PackNonZeroBytes64(rn + base, limit);
		const uint64_t v_word = (~null_mask) & tail;
		out.valid_words[w] = v_word;
		out.true_words[w] = t_word & v_word;
	}
}

template <typename T>
static void
DispatchDenseFlatCmpVar(const T *lcol,
                        const T *rcol,
                        const uint8_t *ln,
                        const uint8_t *rn,
                        QualOp op,
                        uint16_t logical_n,
                        FilterBoolVec &out)
{
	switch (op)
	{
		case QualOp::LE: EvalDenseFlatCmpVar<QualOp::LE>(lcol, rcol, ln, rn, logical_n, out); break;
		case QualOp::LT: EvalDenseFlatCmpVar<QualOp::LT>(lcol, rcol, ln, rn, logical_n, out); break;
		case QualOp::EQ: EvalDenseFlatCmpVar<QualOp::EQ>(lcol, rcol, ln, rn, logical_n, out); break;
		case QualOp::GE: EvalDenseFlatCmpVar<QualOp::GE>(lcol, rcol, ln, rn, logical_n, out); break;
		case QualOp::GT: EvalDenseFlatCmpVar<QualOp::GT>(lcol, rcol, ln, rn, logical_n, out); break;
		case QualOp::NE: EvalDenseFlatCmpVar<QualOp::NE>(lcol, rcol, ln, rn, logical_n, out); break;
	}
}

template <typename T>
static void
DispatchDenseFlatCmpConst(const T *data,
                          const uint8_t *null_bytes,
                          T rhs,
                          QualOp op,
                          uint16_t logical_n,
                          FilterBoolVec &out)
{
	switch (op)
	{
		case QualOp::LE: EvalDenseFlatCmpConst<QualOp::LE>(data, null_bytes, rhs, logical_n, out); break;
		case QualOp::LT: EvalDenseFlatCmpConst<QualOp::LT>(data, null_bytes, rhs, logical_n, out); break;
		case QualOp::EQ: EvalDenseFlatCmpConst<QualOp::EQ>(data, null_bytes, rhs, logical_n, out); break;
		case QualOp::GE: EvalDenseFlatCmpConst<QualOp::GE>(data, null_bytes, rhs, logical_n, out); break;
		case QualOp::GT: EvalDenseFlatCmpConst<QualOp::GT>(data, null_bytes, rhs, logical_n, out); break;
		case QualOp::NE: EvalDenseFlatCmpConst<QualOp::NE>(data, null_bytes, rhs, logical_n, out); break;
	}
}

static void
EvalFilterStepVector(const FilterStep &step,
                     const FilterInputDesc *inputs,
                     uint16_t n_inputs,
                     FilterInputSlotMode slot_mode,
                     const PipelineChunk &chunk,
                     const char *string_consts,
                     uint16_t logical_n,
                     FilterEvalWorkspace &ws)
{
	const uint16_t nwords = (logical_n + 63u) / 64u;
	FilterBoolVec &out = ws.regs[step.out_bool_reg];
	const bool dense = !chunk.has_selection;

	switch (step.op)
	{
		case FilterStepOp::BOOL_AND:
		{
			const FilterBoolVec &l = ws.regs[step.left_idx];
			const FilterBoolVec &r = ws.regs[step.right_idx];
			for (uint16_t w = 0; w < nwords; ++w)
			{
				const uint64_t mask = (w + 1 == nwords) ? TailWordMask(logical_n) : ~uint64_t{0};
				const uint64_t l_false = (~l.true_words[w]) & l.valid_words[w];
				const uint64_t r_false = (~r.true_words[w]) & r.valid_words[w];
				const uint64_t both_true = l.true_words[w] & r.true_words[w];
				out.true_words[w] = both_true & mask;
				out.valid_words[w] = (both_true | l_false | r_false) & mask;
			}
			return;
		}
		case FilterStepOp::BOOL_OR:
		{
			const FilterBoolVec &l = ws.regs[step.left_idx];
			const FilterBoolVec &r = ws.regs[step.right_idx];
			for (uint16_t w = 0; w < nwords; ++w)
			{
				const uint64_t mask = (w + 1 == nwords) ? TailWordMask(logical_n) : ~uint64_t{0};
				const uint64_t l_false = (~l.true_words[w]) & l.valid_words[w];
				const uint64_t r_false = (~r.true_words[w]) & r.valid_words[w];
				const uint64_t any_true = l.true_words[w] | r.true_words[w];
				out.true_words[w] = any_true & mask;
				out.valid_words[w] = (any_true | (l_false & r_false)) & mask;
			}
			return;
		}
		case FilterStepOp::BOOL_NOT:
		{
			const FilterBoolVec &c = ws.regs[step.left_idx];
			for (uint16_t w = 0; w < nwords; ++w)
			{
				const uint64_t mask = (w + 1 == nwords) ? TailWordMask(logical_n) : ~uint64_t{0};
				out.valid_words[w] = c.valid_words[w] & mask;
				out.true_words[w] = (~c.true_words[w]) & out.valid_words[w];
			}
			return;
		}
		case FilterStepOp::INT32_CMP_CONST:
		{
			const ResolvedInputBinding lb = ResolveInputBinding(inputs, n_inputs, slot_mode, step.left_idx);
			const int32_t rhs = static_cast<int32_t>(step.const_value);
			if (chunk.is_constant(lb.slot))
			{
				const bool valid = !chunk.is_null(lb.slot, 0);
				const bool pass = valid && CompareValuesInt32(chunk.get_int32(lb.slot, 0), rhs, step.cmp_op);
				for (uint16_t w = 0; w < nwords; ++w)
				{
					const uint64_t mask = (w + 1 == nwords) ? TailWordMask(logical_n) : ~uint64_t{0};
					out.valid_words[w] = valid ? mask : 0;
					out.true_words[w] = pass ? mask : 0;
				}
				return;
			}
			if (chunk.has_int32_dictionary(lb.slot))
			{
				const VecDictionaryDesc &desc = chunk.int32_dict[lb.slot];
				const uint16_t *dindices = chunk.int32_dict_indices.try_get(lb.slot);
				const int32_t *dvals = chunk.int32_columns.try_get(desc.source_slot);
				if (dindices != nullptr && dvals != nullptr &&
					desc.dict_size > 0 && desc.dict_size <= kFilterDictDomainLimit &&
					!(desc.source_slot != lb.slot && chunk.is_constant(desc.source_slot)))
				{
					const uint8_t *dnulls = chunk.nulls.try_get(desc.source_slot);
					uint8_t d_valid[kFilterDictDomainLimit];
					uint8_t d_true[kFilterDictDomainLimit];
					for (uint16_t d = 0; d < desc.dict_size; ++d)
					{
						if (dnulls != nullptr && dnulls[d] != 0)
						{
							d_valid[d] = 0;
							d_true[d] = 0;
						}
						else
						{
							d_valid[d] = 1;
							d_true[d] = CompareValuesInt32(dvals[d], rhs, step.cmp_op) ? 1 : 0;
						}
					}
					ScatterDictBoolToWords(chunk, dindices, d_valid, d_true, logical_n, out);
					return;
				}
			}
			if (dense && InputIsDirectFlatInt32(chunk, lb))
			{
				DispatchDenseFlatCmpConst<int32_t>(
					chunk.int32_columns[lb.slot],
					chunk.nulls.try_get(lb.slot),
					rhs, step.cmp_op, logical_n, out);
				return;
			}
			for (uint16_t w = 0; w < nwords; ++w)
			{
				const uint16_t base = static_cast<uint16_t>(w * 64u);
				const uint16_t limit = std::min<uint16_t>(64u, static_cast<uint16_t>(logical_n - base));
				uint64_t t_word = 0, v_word = 0;
				for (uint16_t bit = 0; bit < limit; ++bit)
				{
					const uint16_t row = chunk.physical_row(base + bit);
					if (chunk.is_null(lb.slot, row))
						continue;
					v_word |= (uint64_t{1} << bit);
					if (CompareValuesInt32(chunk.get_int32(lb.slot, row), rhs, step.cmp_op))
						t_word |= (uint64_t{1} << bit);
				}
				out.valid_words[w] = v_word;
				out.true_words[w] = t_word;
			}
			return;
		}
		case FilterStepOp::INT64_CMP_CONST:
		{
			const ResolvedInputBinding lb = ResolveInputBinding(inputs, n_inputs, slot_mode, step.left_idx);
			const int64_t rhs64 = static_cast<int64_t>(step.const_value);
			if (chunk.is_constant(lb.slot))
			{
				const bool valid = !chunk.is_null(lb.slot, 0);
				const bool pass = valid && CompareValuesWide128(
					ReadPromotedWide128(chunk, lb, 0), WideIntFromInt64(rhs64), step.cmp_op);
				for (uint16_t w = 0; w < nwords; ++w)
				{
					const uint64_t mask = (w + 1 == nwords) ? TailWordMask(logical_n) : ~uint64_t{0};
					out.valid_words[w] = valid ? mask : 0;
					out.true_words[w] = pass ? mask : 0;
				}
				return;
			}
			if (chunk.has_int64_dictionary(lb.slot) &&
				!IsInt32Kind(lb.source_decode_kind) &&
				!(lb.source_decode_kind == ColumnDecodeKind::INT64_INT8 &&
				  lb.decode_kind == ColumnDecodeKind::INT64_NUMERIC_SCALED &&
				  lb.numeric_scale > 0))
			{
				const VecDictionaryDesc &desc = chunk.int64_dict[lb.slot];
				const uint16_t *dindices = chunk.int64_dict_indices.try_get(lb.slot);
				const int64_t *dvals = chunk.int64_columns.try_get(desc.source_slot);
				if (dindices != nullptr && dvals != nullptr &&
					desc.dict_size > 0 && desc.dict_size <= kFilterDictDomainLimit &&
					!chunk.has_wide128_bit(desc.source_slot) &&
					!(desc.source_slot != lb.slot && chunk.is_constant(desc.source_slot)))
				{
					const uint8_t *dnulls = chunk.nulls.try_get(desc.source_slot);
					uint8_t d_valid[kFilterDictDomainLimit];
					uint8_t d_true[kFilterDictDomainLimit];
					for (uint16_t d = 0; d < desc.dict_size; ++d)
					{
						if (dnulls != nullptr && dnulls[d] != 0)
						{
							d_valid[d] = 0;
							d_true[d] = 0;
						}
						else
						{
							d_valid[d] = 1;
							d_true[d] = CompareValuesInt64(dvals[d], rhs64, step.cmp_op) ? 1 : 0;
						}
					}
					ScatterDictBoolToWords(chunk, dindices, d_valid, d_true, logical_n, out);
					return;
				}
			}
			if (dense && InputIsDirectFlatInt64(chunk, lb))
			{
				DispatchDenseFlatCmpConst<int64_t>(
					chunk.int64_columns[lb.slot],
					chunk.nulls.try_get(lb.slot),
					rhs64, step.cmp_op, logical_n, out);
				return;
			}
			const NumericWideInt rhs = WideIntFromInt64(rhs64);
			for (uint16_t w = 0; w < nwords; ++w)
			{
				const uint16_t base = static_cast<uint16_t>(w * 64u);
				const uint16_t limit = std::min<uint16_t>(64u, static_cast<uint16_t>(logical_n - base));
				uint64_t t_word = 0, v_word = 0;
				for (uint16_t bit = 0; bit < limit; ++bit)
				{
					const uint16_t row = chunk.physical_row(base + bit);
					if (chunk.is_null(lb.slot, row))
						continue;
					v_word |= (uint64_t{1} << bit);
					if (CompareValuesWide128(ReadPromotedWide128(chunk, lb, row), rhs, step.cmp_op))
						t_word |= (uint64_t{1} << bit);
				}
				out.valid_words[w] = v_word;
				out.true_words[w] = t_word;
			}
			return;
		}
		case FilterStepOp::INT32_CMP_VAR:
		{
			const ResolvedInputBinding lb = ResolveInputBinding(inputs, n_inputs, slot_mode, step.left_idx);
			const ResolvedInputBinding rb = ResolveInputBinding(inputs, n_inputs, slot_mode, step.right_idx);
			if (dense && InputIsDirectFlatInt32(chunk, lb) && InputIsDirectFlatInt32(chunk, rb))
			{
				DispatchDenseFlatCmpVar<int32_t>(
					chunk.int32_columns[lb.slot],
					chunk.int32_columns[rb.slot],
					chunk.nulls.try_get(lb.slot),
					chunk.nulls.try_get(rb.slot),
					step.cmp_op,
					logical_n,
					out);
				return;
			}
			for (uint16_t w = 0; w < nwords; ++w)
			{
				const uint16_t base = static_cast<uint16_t>(w * 64u);
				const uint16_t limit = std::min<uint16_t>(64u, static_cast<uint16_t>(logical_n - base));
				uint64_t t_word = 0, v_word = 0;
				for (uint16_t bit = 0; bit < limit; ++bit)
				{
					const uint16_t row = chunk.physical_row(base + bit);
					if (chunk.is_null(lb.slot, row) || chunk.is_null(rb.slot, row))
						continue;
					v_word |= (uint64_t{1} << bit);
					if (CompareValuesInt32(chunk.get_int32(lb.slot, row),
										   chunk.get_int32(rb.slot, row), step.cmp_op))
						t_word |= (uint64_t{1} << bit);
				}
				out.valid_words[w] = v_word;
				out.true_words[w] = t_word;
			}
			return;
		}
		case FilterStepOp::INT64_CMP_VAR:
		{
			const ResolvedInputBinding lb = ResolveInputBinding(inputs, n_inputs, slot_mode, step.left_idx);
			const ResolvedInputBinding rb = ResolveInputBinding(inputs, n_inputs, slot_mode, step.right_idx);
			const bool numeric_pair =
				(lb.decode_kind == ColumnDecodeKind::INT64_NUMERIC_SCALED &&
				 rb.decode_kind == ColumnDecodeKind::INT64_NUMERIC_SCALED);
			const uint8_t target_scale = numeric_pair
				? std::max(lb.numeric_scale, rb.numeric_scale) : 0;
			const NumericWideInt l_mul = (numeric_pair && lb.numeric_scale < target_scale)
				? WideIntFromInt64(Pow10ScaleFactor(target_scale - lb.numeric_scale))
				: WideIntFromInt64(1);
			const NumericWideInt r_mul = (numeric_pair && rb.numeric_scale < target_scale)
				? WideIntFromInt64(Pow10ScaleFactor(target_scale - rb.numeric_scale))
				: WideIntFromInt64(1);

			if (dense && l_mul == WideIntFromInt64(1) && r_mul == WideIntFromInt64(1) &&
				InputIsDirectFlatInt64(chunk, lb) && InputIsDirectFlatInt64(chunk, rb))
			{
				DispatchDenseFlatCmpVar<int64_t>(
					chunk.int64_columns[lb.slot],
					chunk.int64_columns[rb.slot],
					chunk.nulls.try_get(lb.slot),
					chunk.nulls.try_get(rb.slot),
					step.cmp_op,
					logical_n,
					out);
				return;
			}

			for (uint16_t w = 0; w < nwords; ++w)
			{
				const uint16_t base = static_cast<uint16_t>(w * 64u);
				const uint16_t limit = std::min<uint16_t>(64u, static_cast<uint16_t>(logical_n - base));
				uint64_t t_word = 0, v_word = 0;
				for (uint16_t bit = 0; bit < limit; ++bit)
				{
					const uint16_t row = chunk.physical_row(base + bit);
					if (chunk.is_null(lb.slot, row) || chunk.is_null(rb.slot, row))
						continue;
					v_word |= (uint64_t{1} << bit);
					const NumericWideInt l = ReadPromotedWide128(chunk, lb, row) * l_mul;
					const NumericWideInt r = ReadPromotedWide128(chunk, rb, row) * r_mul;
					if (CompareValuesWide128(l, r, step.cmp_op))
						t_word |= (uint64_t{1} << bit);
				}
				out.valid_words[w] = v_word;
				out.true_words[w] = t_word;
			}
			return;
		}
		case FilterStepOp::STRING_EQ_CONST:
		case FilterStepOp::STRING_NE_CONST:
		{
			const ResolvedInputBinding lb = ResolveInputBinding(inputs, n_inputs, slot_mode, step.left_idx);
			const char *rhs = ResolveFilterConstString(step, string_consts);
			uint64_t rhs_prefix = 0;
			if (rhs != nullptr && step.const_len > 0)
				std::memcpy(&rhs_prefix, rhs, std::min<uint32_t>(8u, step.const_len));

			auto eval_str_eq = [&](const VecStringRef &ref) -> bool {
				bool eq = false;
				if (rhs != nullptr && ref.len == step.const_len)
				{
					if (step.const_len == 0)
						eq = true;
					else if (step.const_len <= 8u)
						eq = (ref.prefix == rhs_prefix);
					else if (ref.prefix == rhs_prefix)
					{
						const char *lhs = chunk.get_string_ptr(ref);
						eq = lhs != nullptr && std::memcmp(lhs + 8, rhs + 8, step.const_len - 8u) == 0;
					}
				}
				return (step.op == FilterStepOp::STRING_EQ_CONST) ? eq : !eq;
			};

			if (TryEvalStringDictStep(chunk, lb.slot, logical_n, out, eval_str_eq))
				return;

			for (uint16_t w = 0; w < nwords; ++w)
			{
				const uint16_t base = static_cast<uint16_t>(w * 64u);
				const uint16_t limit = std::min<uint16_t>(64u, static_cast<uint16_t>(logical_n - base));
				uint64_t t_word = 0, v_word = 0;
				for (uint16_t bit = 0; bit < limit; ++bit)
				{
					const uint16_t row = chunk.physical_row(base + bit);
					if (chunk.is_null(lb.slot, row))
						continue;
					v_word |= (uint64_t{1} << bit);
					if (eval_str_eq(chunk.get_string_ref(lb.slot, row)))
						t_word |= (uint64_t{1} << bit);
				}
				out.valid_words[w] = v_word;
				out.true_words[w] = t_word;
			}
			return;
		}
		case FilterStepOp::STRING_PREFIX_LIKE:
		{
			const ResolvedInputBinding lb = ResolveInputBinding(inputs, n_inputs, slot_mode, step.left_idx);
			const char *rhs = ResolveFilterConstString(step, string_consts);
			auto eval_str_prefix = [&](const VecStringRef &ref) -> bool {
				bool pass = rhs != nullptr && ref.len >= step.const_len;
				if (pass && step.const_len != 0)
				{
					if (step.const_len <= sizeof(ref.prefix))
						pass = std::memcmp(&ref.prefix, rhs, step.const_len) == 0;
					else
					{
						const char *lhs = chunk.get_string_ptr(ref);
						pass = lhs != nullptr && std::memcmp(lhs, rhs, step.const_len) == 0;
					}
				}
				return pass;
			};

			if (TryEvalStringDictStep(chunk, lb.slot, logical_n, out, eval_str_prefix))
				return;

			for (uint16_t w = 0; w < nwords; ++w)
			{
				const uint16_t base = static_cast<uint16_t>(w * 64u);
				const uint16_t limit = std::min<uint16_t>(64u, static_cast<uint16_t>(logical_n - base));
				uint64_t t_word = 0, v_word = 0;
				for (uint16_t bit = 0; bit < limit; ++bit)
				{
					const uint16_t row = chunk.physical_row(base + bit);
					if (chunk.is_null(lb.slot, row))
						continue;
					v_word |= (uint64_t{1} << bit);
					if (eval_str_prefix(chunk.get_string_ref(lb.slot, row)))
						t_word |= (uint64_t{1} << bit);
				}
				out.valid_words[w] = v_word;
				out.true_words[w] = t_word;
			}
			return;
		}
		case FilterStepOp::STRING_CONTAINS_LIKE:
		{
			const ResolvedInputBinding lb = ResolveInputBinding(inputs, n_inputs, slot_mode, step.left_idx);
			const char *rhs = ResolveFilterConstString(step, string_consts);
			auto eval_str_contains = [&](const VecStringRef &ref) -> bool {
				const char *lhs = chunk.get_string_ptr(ref);
				return rhs != nullptr && lhs != nullptr &&
					FindSubstringFast(lhs, ref.len, rhs, step.const_len) != nullptr;
			};

			if (TryEvalStringDictStep(chunk, lb.slot, logical_n, out, eval_str_contains))
				return;

			for (uint16_t w = 0; w < nwords; ++w)
			{
				const uint16_t base = static_cast<uint16_t>(w * 64u);
				const uint16_t limit = std::min<uint16_t>(64u, static_cast<uint16_t>(logical_n - base));
				uint64_t t_word = 0, v_word = 0;
				for (uint16_t bit = 0; bit < limit; ++bit)
				{
					const uint16_t row = chunk.physical_row(base + bit);
					if (chunk.is_null(lb.slot, row))
						continue;
					v_word |= (uint64_t{1} << bit);
					if (eval_str_contains(chunk.get_string_ref(lb.slot, row)))
						t_word |= (uint64_t{1} << bit);
				}
				out.valid_words[w] = v_word;
				out.true_words[w] = t_word;
			}
			return;
		}
		case FilterStepOp::STRING_SQL_LIKE:
		{
			const ResolvedInputBinding lb = ResolveInputBinding(inputs, n_inputs, slot_mode, step.left_idx);
			const char *rhs = ResolveFilterConstString(step, string_consts);
			struct SqlLikeToken {
				uint32_t off;
				uint32_t len;
			};
			SqlLikeToken tokens[16];
			uint16_t n_tokens = 0;
			bool can_fast_tokens = (rhs != nullptr && step.const_len > 0 &&
				std::memchr(rhs, '_', step.const_len) == nullptr &&
				std::memchr(rhs, '\\', step.const_len) == nullptr);
			const bool anchored_start = can_fast_tokens && rhs[0] != '%';
			const bool anchored_end = can_fast_tokens && rhs[step.const_len - 1] != '%';
			uint32_t min_len = 0;
			if (can_fast_tokens)
			{
				uint32_t tok_start = 0;
				for (uint32_t i = 0; i <= step.const_len; ++i)
				{
					if (i < step.const_len && rhs[i] != '%')
						continue;
					const uint32_t len = i - tok_start;
					if (len > 0)
					{
						if (n_tokens >= 16)
						{
							can_fast_tokens = false;
							break;
						}
						tokens[n_tokens++] = SqlLikeToken{tok_start, len};
						min_len += len;
					}
					tok_start = i + 1;
				}
			}

			auto eval_sql_like = [&](const VecStringRef &ref) -> bool {
				const char *lhs = chunk.get_string_ptr(ref);
				if (!can_fast_tokens)
					return MatchSqlPercentLike(lhs, ref.len, rhs, step.const_len);
				if (lhs == nullptr || ref.len < min_len)
					return false;
				if (n_tokens == 0)
					return true;
				if (anchored_end &&
					std::memcmp(lhs + ref.len - tokens[n_tokens - 1].len,
								rhs + tokens[n_tokens - 1].off,
								tokens[n_tokens - 1].len) != 0)
					return false;
				uint32_t pos = 0;
				uint16_t ti = 0;
				if (anchored_start)
				{
					const SqlLikeToken &t0 = tokens[0];
					if (std::memcmp(lhs, rhs + t0.off, t0.len) != 0)
						return false;
					pos = t0.len;
					ti = 1;
				}
				for (; ti < n_tokens; ++ti)
				{
					const SqlLikeToken &tk = tokens[ti];
					const char *hit = FindSubstringFast(
						lhs + pos, ref.len - pos, rhs + tk.off, tk.len);
					if (hit == nullptr)
						return false;
					pos = static_cast<uint32_t>((hit - lhs) + tk.len);
				}
				return true;
			};

			if (TryEvalStringDictStep(chunk, lb.slot, logical_n, out, eval_sql_like))
				return;

			for (uint16_t w = 0; w < nwords; ++w)
			{
				const uint16_t base = static_cast<uint16_t>(w * 64u);
				const uint16_t limit = std::min<uint16_t>(64u, static_cast<uint16_t>(logical_n - base));
				uint64_t t_word = 0, v_word = 0;
				for (uint16_t bit = 0; bit < limit; ++bit)
				{
					const uint16_t row = chunk.physical_row(base + bit);
					if (chunk.is_null(lb.slot, row))
						continue;
					v_word |= (uint64_t{1} << bit);
					if (eval_sql_like(chunk.get_string_ref(lb.slot, row)))
						t_word |= (uint64_t{1} << bit);
				}
				out.valid_words[w] = v_word;
				out.true_words[w] = t_word;
			}
			return;
		}
		case FilterStepOp::IS_NULL:
		case FilterStepOp::IS_NOT_NULL:
		{
			const ResolvedInputBinding lb = ResolveInputBinding(inputs, n_inputs, slot_mode, step.left_idx);
			const bool want_null = (step.op == FilterStepOp::IS_NULL);
			if (dense && !chunk.is_constant(lb.slot) && !chunk.has_any_dictionary_on_slot(lb.slot))
			{
				const uint8_t *nb = chunk.nulls.try_get(lb.slot);
				for (uint16_t w = 0; w < nwords; ++w)
				{
					const uint64_t mask = (w + 1 == nwords) ? TailWordMask(logical_n) : ~uint64_t{0};
					const uint16_t base = static_cast<uint16_t>(w * 64u);
					const uint16_t limit = std::min<uint16_t>(64u, static_cast<uint16_t>(logical_n - base));
					const uint64_t null_bits = (nb != nullptr)
						? ::pg_yaap::detail::PackNonZeroBytes64(nb + base, limit)
						: 0;
					out.valid_words[w] = mask;
					out.true_words[w] = (want_null ? null_bits : (~null_bits)) & mask;
				}
				return;
			}
			if (chunk.has_any_dictionary_on_slot(lb.slot))
			{
				const VecDictionaryDesc *ddesc = nullptr;
				const uint16_t *dindices = nullptr;
				if (chunk.int32_dict[lb.slot].active)
				{
					ddesc = &chunk.int32_dict[lb.slot];
					dindices = chunk.int32_dict_indices.try_get(lb.slot);
				}
				else if (chunk.int64_dict[lb.slot].active)
				{
					ddesc = &chunk.int64_dict[lb.slot];
					dindices = chunk.int64_dict_indices.try_get(lb.slot);
				}
				else if (chunk.double_dict[lb.slot].active)
				{
					ddesc = &chunk.double_dict[lb.slot];
					dindices = chunk.double_dict_indices.try_get(lb.slot);
				}
				else if (chunk.string_dict[lb.slot].active)
				{
					ddesc = &chunk.string_dict[lb.slot];
					dindices = chunk.string_dict_indices.try_get(lb.slot);
				}
				if (ddesc != nullptr && dindices != nullptr &&
					ddesc->dict_size > 0 && ddesc->dict_size <= kFilterDictDomainLimit &&
					!(ddesc->source_slot != lb.slot && chunk.is_constant(ddesc->source_slot)))
				{
					const uint8_t *nb = chunk.nulls.try_get(ddesc->source_slot);
					uint8_t d_valid[kFilterDictDomainLimit];
					uint8_t d_true[kFilterDictDomainLimit];
					std::memset(d_valid, 1, ddesc->dict_size);
					for (uint16_t d = 0; d < ddesc->dict_size; ++d)
					{
						const bool is_n = (nb != nullptr && nb[d] != 0);
						d_true[d] = (is_n == want_null) ? 1 : 0;
					}
					ScatterDictBoolToWords(chunk, dindices, d_valid, d_true, logical_n, out);
					return;
				}
			}
			for (uint16_t w = 0; w < nwords; ++w)
			{
				const uint64_t mask = (w + 1 == nwords) ? TailWordMask(logical_n) : ~uint64_t{0};
				const uint16_t base = static_cast<uint16_t>(w * 64u);
				const uint16_t limit = std::min<uint16_t>(64u, static_cast<uint16_t>(logical_n - base));
				uint64_t t_word = 0;
				for (uint16_t bit = 0; bit < limit; ++bit)
				{
					const uint16_t row = chunk.physical_row(base + bit);
					if (chunk.is_null(lb.slot, row) == want_null)
						t_word |= (uint64_t{1} << bit);
				}
				out.valid_words[w] = mask;
				out.true_words[w] = t_word;
			}
			return;
		}
	}

	elog(ERROR, "pg_yaap: unsupported filter step op %u", static_cast<unsigned>(step.op));
}

}  /* namespace */

uint16_t
RequiredFilterBoolRegCount(const FilterExprDesc *exprs, uint16_t n_exprs)
{
	uint16_t max_reg = 0;
	for (uint16_t i = 0; i < n_exprs; ++i)
		max_reg = std::max<uint16_t>(max_reg, static_cast<uint16_t>(exprs[i].output_bool_reg + 1));
	return max_reg;
}

bool
MatchSqlPercentLike(const char *lhs, uint32_t lhs_len,
                    const char *pattern, uint32_t pattern_len)
{
	if (lhs == nullptr || pattern == nullptr)
		return false;
	if (pattern_len == 0)
		return lhs_len == 0;
	if (pattern_len == 1 && pattern[0] == '%')
		return true;

	uint32_t token_start = 0;
	uint32_t match_pos = 0;
	const bool anchored_start = pattern[0] != '%';
	bool first_token = true;
	for (uint32_t i = 0; i <= pattern_len; ++i)
	{
		if (i < pattern_len && pattern[i] != '%')
			continue;
		const uint32_t token_len = i - token_start;
		if (token_len > 0)
		{
			if (first_token && anchored_start)
			{
				if (lhs_len < token_len || std::memcmp(lhs, pattern + token_start, token_len) != 0)
					return false;
				match_pos = token_len;
			}
			else
			{
				const char *hit = FindSubstringFast(
					lhs + match_pos, lhs_len - match_pos, pattern + token_start, token_len);
				if (hit == nullptr)
					return false;
				match_pos = static_cast<uint32_t>((hit - lhs) + token_len);
			}
			first_token = false;
		}
		token_start = i + 1;
	}

	if (pattern_len > 0 && pattern[pattern_len - 1] != '%')
	{
		/* Re-verify trailing literal anchor against the end of `lhs`. */
		uint32_t last_pct = pattern_len;
		while (last_pct > 0 && pattern[last_pct - 1] != '%')
			--last_pct;
		const uint32_t suffix_len = pattern_len - last_pct;
		if (suffix_len > lhs_len)
			return false;
		return std::memcmp(lhs + lhs_len - suffix_len, pattern + last_pct, suffix_len) == 0;
	}
	return true;
}

uint16_t
EvalFilterProgramVectorized(const FilterInputDesc *inputs,
                            uint16_t n_inputs,
                            FilterInputSlotMode slot_mode,
                            const FilterExprDesc *exprs,
                            uint16_t n_exprs,
                            const FilterStep *steps,
                            uint16_t n_steps,
                            const char *string_consts,
                            const PipelineChunk &chunk,
                            FilterEvalWorkspace &ws,
                            uint16_t *out_sel)
{
	const uint16_t logical_n = chunk.logical_count();
	if (logical_n == 0)
		return 0;
	if (n_exprs == 0 || exprs == nullptr)
	{
		for (uint16_t i = 0; i < logical_n; ++i)
			out_sel[i] = chunk.physical_row(i);
		return logical_n;
	}

	const uint16_t nwords = (logical_n + 63u) / 64u;
	uint64_t surviving[FilterBoolVec::kWords];
	for (uint16_t w = 0; w < nwords; ++w)
		surviving[w] = (w + 1 == nwords) ? TailWordMask(logical_n) : ~uint64_t{0};

	for (uint16_t expr_idx = 0; expr_idx < n_exprs; ++expr_idx)
	{
		const FilterExprDesc &expr = exprs[expr_idx];
		const uint16_t expr_end = static_cast<uint16_t>(expr.first_step_idx + expr.n_steps);
		if (expr_end > n_steps || expr.output_bool_reg >= FILTER_MAX_BOOL_REGS)
			elog(ERROR, "pg_yaap: filter expression step/register range overflow");

		for (uint16_t step_idx = expr.first_step_idx; step_idx < expr_end; ++step_idx)
		{
			const FilterStep &step = steps[step_idx];
			if (step.out_bool_reg >= FILTER_MAX_BOOL_REGS)
				elog(ERROR, "pg_yaap: filter step bool register overflow");
			EvalFilterStepVector(step, inputs, n_inputs, slot_mode,
				chunk, string_consts, logical_n, ws);
		}

		uint64_t any_alive = 0;
		const FilterBoolVec &res = ws.regs[expr.output_bool_reg];
		for (uint16_t w = 0; w < nwords; ++w)
		{
			surviving[w] &= res.true_words[w];
			any_alive |= surviving[w];
		}
		/* Conjunctive early-exit: if 0 rows survive, skip remaining clauses! */
		if (any_alive == 0)
			return 0;
	}

	uint16_t selected = 0;
	if (!chunk.has_selection)
	{
		for (uint16_t w = 0; w < nwords; ++w)
		{
			uint64_t bits = surviving[w];
			const uint16_t base = static_cast<uint16_t>(w * 64u);
			while (bits != 0)
			{
				const uint16_t tz = static_cast<uint16_t>(__builtin_ctzll(bits));
				out_sel[selected++] = static_cast<uint16_t>(base + tz);
				bits &= (bits - 1u);
			}
		}
	}
	else
	{
		const uint16_t *in_sel = chunk.sel.row_ids;
		for (uint16_t w = 0; w < nwords; ++w)
		{
			uint64_t bits = surviving[w];
			const uint16_t base = static_cast<uint16_t>(w * 64u);
			while (bits != 0)
			{
				const uint16_t tz = static_cast<uint16_t>(__builtin_ctzll(bits));
				out_sel[selected++] = in_sel[base + tz];
				bits &= (bits - 1u);
			}
		}
	}
	return selected;
}

bool
EvalJoinFilterProgramAtRow0(const HashJoinFilterInputDesc *inputs,
                            uint16_t n_inputs,
                            const FilterExprDesc *exprs,
                            uint16_t n_exprs,
                            const FilterStep *steps,
                            uint16_t n_steps,
                            const char *string_consts,
                            const PipelineChunk &filter_chunk)
{
	if (n_inputs == 0 || n_exprs == 0 || n_steps == 0)
		return true;

	/* Fast 1-row Kleene 3-valued evaluation using two 64-bit masks over reg IDs! */
	static_assert(FILTER_MAX_BOOL_REGS <= 64, "FILTER_MAX_BOOL_REGS fits in uint64_t");
	uint64_t true_regs = 0;
	uint64_t valid_regs = 0;

	for (uint16_t expr_idx = 0; expr_idx < n_exprs; ++expr_idx)
	{
		const FilterExprDesc &expr = exprs[expr_idx];
		const uint16_t end_step = static_cast<uint16_t>(expr.first_step_idx + expr.n_steps);
		if (end_step > n_steps || expr.output_bool_reg >= FILTER_MAX_BOOL_REGS)
			elog(ERROR, "pg_yaap: hash join filter expr step range out of bounds");

		for (uint16_t step_idx = expr.first_step_idx; step_idx < end_step; ++step_idx)
		{
			const FilterStep &step = steps[step_idx];
			const uint64_t out_bit = (uint64_t{1} << step.out_bool_reg);
			bool valid = false;
			bool pass = false;

			switch (step.op)
			{
				case FilterStepOp::BOOL_AND:
				{
					const bool lv = ((valid_regs >> step.left_idx) & 1u) != 0;
					const bool rv = ((valid_regs >> step.right_idx) & 1u) != 0;
					const bool lt = ((true_regs >> step.left_idx) & 1u) != 0;
					const bool rt = ((true_regs >> step.right_idx) & 1u) != 0;
					pass = lt && rt;
					valid = pass || (lv && !lt) || (rv && !rt);
					break;
				}
				case FilterStepOp::BOOL_OR:
				{
					const bool lv = ((valid_regs >> step.left_idx) & 1u) != 0;
					const bool rv = ((valid_regs >> step.right_idx) & 1u) != 0;
					const bool lt = ((true_regs >> step.left_idx) & 1u) != 0;
					const bool rt = ((true_regs >> step.right_idx) & 1u) != 0;
					pass = lt || rt;
					valid = pass || (lv && !lt && rv && !rt);
					break;
				}
				case FilterStepOp::BOOL_NOT:
				{
					valid = ((valid_regs >> step.left_idx) & 1u) != 0;
					pass = valid && (((true_regs >> step.left_idx) & 1u) == 0);
					break;
				}
				case FilterStepOp::INT32_CMP_CONST:
					valid = !filter_chunk.is_null(static_cast<uint8_t>(step.left_idx), 0);
					if (valid)
						pass = CompareValuesInt32(
							filter_chunk.get_int32(static_cast<uint8_t>(step.left_idx), 0),
							static_cast<int32_t>(step.const_value), step.cmp_op);
					break;
				case FilterStepOp::INT64_CMP_CONST:
					valid = !filter_chunk.is_null(static_cast<uint8_t>(step.left_idx), 0);
					if (valid)
						pass = CompareValuesWide128(
							filter_chunk.get_wide128(static_cast<uint8_t>(step.left_idx), 0),
							WideIntFromInt64(static_cast<int64_t>(step.const_value)), step.cmp_op);
					break;
				case FilterStepOp::INT32_CMP_VAR:
					valid = !filter_chunk.is_null(static_cast<uint8_t>(step.left_idx), 0) &&
						!filter_chunk.is_null(static_cast<uint8_t>(step.right_idx), 0);
					if (valid)
						pass = CompareValuesInt32(
							filter_chunk.get_int32(static_cast<uint8_t>(step.left_idx), 0),
							filter_chunk.get_int32(static_cast<uint8_t>(step.right_idx), 0),
							step.cmp_op);
					break;
				case FilterStepOp::INT64_CMP_VAR:
					valid = !filter_chunk.is_null(static_cast<uint8_t>(step.left_idx), 0) &&
						!filter_chunk.is_null(static_cast<uint8_t>(step.right_idx), 0);
					if (valid)
					{
						NumericWideInt l = filter_chunk.get_wide128(static_cast<uint8_t>(step.left_idx), 0);
						NumericWideInt r = filter_chunk.get_wide128(static_cast<uint8_t>(step.right_idx), 0);
						if (inputs != nullptr &&
							inputs[step.left_idx].decode_kind == ColumnDecodeKind::INT64_NUMERIC_SCALED &&
							inputs[step.right_idx].decode_kind == ColumnDecodeKind::INT64_NUMERIC_SCALED)
						{
							const uint8_t target_scale = std::max(
								inputs[step.left_idx].numeric_scale,
								inputs[step.right_idx].numeric_scale);
							if (inputs[step.left_idx].numeric_scale < target_scale)
								l *= WideIntFromInt64(Pow10ScaleFactor(target_scale - inputs[step.left_idx].numeric_scale));
							if (inputs[step.right_idx].numeric_scale < target_scale)
								r *= WideIntFromInt64(Pow10ScaleFactor(target_scale - inputs[step.right_idx].numeric_scale));
						}
						pass = CompareValuesWide128(l, r, step.cmp_op);
					}
					break;
				case FilterStepOp::STRING_EQ_CONST:
				case FilterStepOp::STRING_NE_CONST:
					valid = !filter_chunk.is_null(static_cast<uint8_t>(step.left_idx), 0);
					if (valid)
					{
						const VecStringRef ref = filter_chunk.get_string_ref(static_cast<uint8_t>(step.left_idx), 0);
						const char *lhs = filter_chunk.get_string_ptr(static_cast<uint8_t>(step.left_idx), 0);
						const char *rhs = ResolveFilterConstString(step, string_consts);
						const bool eq = (lhs != nullptr || ref.len == 0) && rhs != nullptr &&
							ref.len == step.const_len &&
							(step.const_len == 0 || std::memcmp(lhs, rhs, step.const_len) == 0);
						pass = (step.op == FilterStepOp::STRING_EQ_CONST) ? eq : !eq;
					}
					break;
				case FilterStepOp::STRING_PREFIX_LIKE:
					valid = !filter_chunk.is_null(static_cast<uint8_t>(step.left_idx), 0);
					if (valid)
					{
						const VecStringRef ref = filter_chunk.get_string_ref(static_cast<uint8_t>(step.left_idx), 0);
						const char *rhs = ResolveFilterConstString(step, string_consts);
						pass = rhs != nullptr && ref.len >= step.const_len;
						if (pass && step.const_len != 0)
						{
							if (step.const_len <= sizeof(ref.prefix))
								pass = std::memcmp(&ref.prefix, rhs, step.const_len) == 0;
							else
							{
								const char *lhs = filter_chunk.get_string_ptr(static_cast<uint8_t>(step.left_idx), 0);
								pass = lhs != nullptr && std::memcmp(lhs, rhs, step.const_len) == 0;
							}
						}
					}
					break;
				case FilterStepOp::STRING_CONTAINS_LIKE:
					valid = !filter_chunk.is_null(static_cast<uint8_t>(step.left_idx), 0);
					if (valid)
					{
						const VecStringRef ref = filter_chunk.get_string_ref(static_cast<uint8_t>(step.left_idx), 0);
						const char *rhs = ResolveFilterConstString(step, string_consts);
						const char *lhs = filter_chunk.get_string_ptr(static_cast<uint8_t>(step.left_idx), 0);
						pass = (rhs != nullptr && lhs != nullptr &&
						        FindSubstringFast(lhs, ref.len, rhs, step.const_len) != nullptr);
					}
					break;
				case FilterStepOp::STRING_SQL_LIKE:
					valid = !filter_chunk.is_null(static_cast<uint8_t>(step.left_idx), 0);
					if (valid)
					{
						const VecStringRef ref = filter_chunk.get_string_ref(static_cast<uint8_t>(step.left_idx), 0);
						const char *rhs = ResolveFilterConstString(step, string_consts);
						const char *lhs = filter_chunk.get_string_ptr(static_cast<uint8_t>(step.left_idx), 0);
						pass = MatchSqlPercentLike(lhs, ref.len, rhs, step.const_len);
					}
					break;
				case FilterStepOp::IS_NULL:
					valid = true;
					pass = filter_chunk.is_null(static_cast<uint8_t>(step.left_idx), 0);
					break;
				case FilterStepOp::IS_NOT_NULL:
					valid = true;
					pass = !filter_chunk.is_null(static_cast<uint8_t>(step.left_idx), 0);
					break;
			}

			if (valid)
				valid_regs |= out_bit;
			else
				valid_regs &= ~out_bit;
			if (pass)
				true_regs |= out_bit;
			else
				true_regs &= ~out_bit;
		}

		if (((true_regs >> expr.output_bool_reg) & 1u) == 0)
			return false;
	}
	return true;
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
