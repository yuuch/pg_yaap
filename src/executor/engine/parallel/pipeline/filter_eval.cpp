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
static void
EvalDenseFlatCmpConst(const T *__restrict data,
                      const uint8_t *__restrict null_bytes,
                      T rhs,
                      uint16_t logical_n,
                      FilterBoolVec &out)
{
	const uint16_t nwords = (logical_n + 63u) / 64u;
	uint8_t cmp_bytes[PIPELINE_DEFAULT_CHUNK_SIZE];
	/* Tight branchless comparison loop -> auto-vectorized by Clang/LLVM SIMD! */
	for (uint16_t r = 0; r < logical_n; ++r)
	{
		if constexpr (sizeof(T) == 4)
			cmp_bytes[r] = CompareValuesInt32(static_cast<int32_t>(data[r]), static_cast<int32_t>(rhs), Op) ? 1u : 0u;
		else
			cmp_bytes[r] = CompareValuesInt64(static_cast<int64_t>(data[r]), static_cast<int64_t>(rhs), Op) ? 1u : 0u;
	}

	const bool any_nulls = (null_bytes != nullptr && std::memchr(null_bytes, 1, logical_n) != nullptr);
	for (uint16_t w = 0; w < nwords; ++w)
	{
		const uint16_t base = static_cast<uint16_t>(w * 64u);
		const uint16_t limit = std::min<uint16_t>(64u, static_cast<uint16_t>(logical_n - base));
		uint64_t t_word = 0;
		for (uint16_t bit = 0; bit < limit; ++bit)
			t_word |= static_cast<uint64_t>(cmp_bytes[base + bit]) << bit;
		uint64_t v_word = (w + 1 == nwords) ? TailWordMask(logical_n) : ~uint64_t{0};
		if (any_nulls)
		{
			for (uint16_t bit = 0; bit < limit; ++bit)
			{
				if (null_bytes[base + bit] != 0)
					v_word &= ~(uint64_t{1} << bit);
			}
		}
		out.valid_words[w] = v_word;
		out.true_words[w] = t_word & v_word;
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
				const int32_t *__restrict lcol = chunk.int32_columns[lb.slot];
				const int32_t *__restrict rcol = chunk.int32_columns[rb.slot];
				const uint8_t *ln = chunk.nulls.try_get(lb.slot);
				const uint8_t *rn = chunk.nulls.try_get(rb.slot);
				uint8_t cmp_bytes[PIPELINE_DEFAULT_CHUNK_SIZE];
				for (uint16_t r = 0; r < logical_n; ++r)
					cmp_bytes[r] = CompareValuesInt32(lcol[r], rcol[r], step.cmp_op) ? 1u : 0u;
				for (uint16_t w = 0; w < nwords; ++w)
				{
					const uint16_t base = static_cast<uint16_t>(w * 64u);
					const uint16_t limit = std::min<uint16_t>(64u, static_cast<uint16_t>(logical_n - base));
					uint64_t t_word = 0;
					uint64_t v_word = (w + 1 == nwords) ? TailWordMask(logical_n) : ~uint64_t{0};
					for (uint16_t bit = 0; bit < limit; ++bit)
					{
						t_word |= static_cast<uint64_t>(cmp_bytes[base + bit]) << bit;
						if ((ln != nullptr && ln[base + bit] != 0) ||
							(rn != nullptr && rn[base + bit] != 0))
							v_word &= ~(uint64_t{1} << bit);
					}
					out.valid_words[w] = v_word;
					out.true_words[w] = t_word & v_word;
				}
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
				const int64_t *__restrict lcol = chunk.int64_columns[lb.slot];
				const int64_t *__restrict rcol = chunk.int64_columns[rb.slot];
				const uint8_t *ln = chunk.nulls.try_get(lb.slot);
				const uint8_t *rn = chunk.nulls.try_get(rb.slot);
				uint8_t cmp_bytes[PIPELINE_DEFAULT_CHUNK_SIZE];
				for (uint16_t r = 0; r < logical_n; ++r)
					cmp_bytes[r] = CompareValuesInt64(lcol[r], rcol[r], step.cmp_op) ? 1u : 0u;
				for (uint16_t w = 0; w < nwords; ++w)
				{
					const uint16_t base = static_cast<uint16_t>(w * 64u);
					const uint16_t limit = std::min<uint16_t>(64u, static_cast<uint16_t>(logical_n - base));
					uint64_t t_word = 0;
					uint64_t v_word = (w + 1 == nwords) ? TailWordMask(logical_n) : ~uint64_t{0};
					for (uint16_t bit = 0; bit < limit; ++bit)
					{
						t_word |= static_cast<uint64_t>(cmp_bytes[base + bit]) << bit;
						if ((ln != nullptr && ln[base + bit] != 0) ||
							(rn != nullptr && rn[base + bit] != 0))
							v_word &= ~(uint64_t{1} << bit);
					}
					out.valid_words[w] = v_word;
					out.true_words[w] = t_word & v_word;
				}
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
					const VecStringRef ref = chunk.get_string_ref(lb.slot, row);
					bool eq = false;
					if (rhs != nullptr && ref.len == step.const_len)
					{
						if (step.const_len == 0)
							eq = true;
						else if (step.const_len <= 8u)
							eq = (ref.prefix == rhs_prefix);
						else if (ref.prefix == rhs_prefix)
						{
							const char *lhs = chunk.get_string_ptr(lb.slot, row);
							eq = lhs != nullptr && std::memcmp(lhs + 8, rhs + 8, step.const_len - 8u) == 0;
						}
					}
					const bool pass = (step.op == FilterStepOp::STRING_EQ_CONST) ? eq : !eq;
					if (pass)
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
					const VecStringRef ref = chunk.get_string_ref(lb.slot, row);
					bool pass = rhs != nullptr && ref.len >= step.const_len;
					if (pass && step.const_len != 0)
					{
						if (step.const_len <= sizeof(ref.prefix))
							pass = std::memcmp(&ref.prefix, rhs, step.const_len) == 0;
						else
						{
							const char *lhs = chunk.get_string_ptr(lb.slot, row);
							pass = lhs != nullptr && std::memcmp(lhs, rhs, step.const_len) == 0;
						}
					}
					if (pass)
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
					const VecStringRef ref = chunk.get_string_ref(lb.slot, row);
					const char *lhs = chunk.get_string_ptr(lb.slot, row);
					if (rhs != nullptr && lhs != nullptr &&
					    FindSubstringFast(lhs, ref.len, rhs, step.const_len) != nullptr)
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
					const VecStringRef ref = chunk.get_string_ref(lb.slot, row);
					const char *lhs = chunk.get_string_ptr(lb.slot, row);
					bool pass = false;
					if (!can_fast_tokens)
					{
						pass = MatchSqlPercentLike(lhs, ref.len, rhs, step.const_len);
					}
					else if (lhs != nullptr && ref.len >= min_len)
					{
						if (n_tokens == 0)
						{
							pass = true;
						}
						else if (anchored_end &&
						         std::memcmp(lhs + ref.len - tokens[n_tokens - 1].len,
						                     rhs + tokens[n_tokens - 1].off,
						                     tokens[n_tokens - 1].len) != 0)
						{
							pass = false;
						}
						else
						{
							uint32_t pos = 0;
							pass = true;
							uint16_t ti = 0;
							if (anchored_start)
							{
								const SqlLikeToken &t0 = tokens[0];
								if (std::memcmp(lhs, rhs + t0.off, t0.len) != 0)
									pass = false;
								else
								{
									pos = t0.len;
									ti = 1;
								}
							}
							for (; pass && ti < n_tokens; ++ti)
							{
								const SqlLikeToken &tk = tokens[ti];
								const char *hit = FindSubstringFast(
									lhs + pos, ref.len - pos, rhs + tk.off, tk.len);
								if (hit == nullptr)
									pass = false;
								else
									pos = static_cast<uint32_t>((hit - lhs) + tk.len);
							}
						}
					}
					if (pass)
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
