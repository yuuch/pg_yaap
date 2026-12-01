#include "parallel/pipeline/physical_projection.hpp"

extern "C" {
#include "postgres.h"
#include "catalog/pg_collation_d.h"
#include "datatype/timestamp.h"
#include "fmgr.h"
#include "mb/pg_wchar.h"
#include "utils/builtins.h"
#include "utils/datetime.h"
#include "utils/elog.h"
#include "utils/formatting.h"
#include "utils/memutils.h"
}

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

namespace pg_yaap {
namespace pipeline {

namespace {

static inline bool
ColumnHasNulls(const uint8_t *nulls, uint16_t count)
{
	return count != 0 && nulls != nullptr && std::memchr(nulls, 1, count) != nullptr;
}

static inline void
PropagateUnaryNulls(uint8_t *out_nulls, const uint8_t *in_nulls, uint16_t count)
{
	if (count == 0)
		return;
	if (!ColumnHasNulls(in_nulls, count))
	{
		if (out_nulls != in_nulls)
			std::memset(out_nulls, 0, count);
		return;
	}
	if (out_nulls != in_nulls)
		std::memcpy(out_nulls, in_nulls, count);
}

static inline void
PropagateBinaryNulls(uint8_t *out_nulls,
                     const uint8_t *l_nulls,
                     const uint8_t *r_nulls,
                     uint16_t count,
                     bool &any_null_out)
{
	if (count == 0)
	{
		any_null_out = false;
		return;
	}
	const bool l_has = ColumnHasNulls(l_nulls, count);
	const bool r_has = ColumnHasNulls(r_nulls, count);
	if (!l_has && !r_has)
	{
		any_null_out = false;
		std::memset(out_nulls, 0, count);
		return;
	}
	any_null_out = true;
	if (!r_has)
	{
		if (out_nulls != l_nulls)
			std::memcpy(out_nulls, l_nulls, count);
		return;
	}
	if (!l_has)
	{
		if (out_nulls != r_nulls)
			std::memcpy(out_nulls, r_nulls, count);
		return;
	}
	for (uint16_t r = 0; r < count; ++r)
		out_nulls[r] = static_cast<uint8_t>(l_nulls[r] | r_nulls[r]);
}

template <typename Fn>
static inline void
ForEachActiveRow(const PipelineChunk &chunk, Fn &&fn)
{
	if (!chunk.has_selection)
	{
		const uint16_t n = chunk.count;
		for (uint16_t row = 0; row < n; ++row)
			fn(row);
	}
	else
	{
		const uint16_t n = chunk.sel.count;
		const uint16_t *__restrict sel = chunk.sel.row_ids;
		for (uint16_t s = 0; s < n; ++s)
			fn(sel[s]);
	}
}

static inline uint32_t
TrimBpcharLength(const char *data, uint32_t len)
{
	while (len > 0 && data[len - 1] == ' ')
		--len;
	return len;
}

static inline NumericWideInt
Pow10WideInt(int exp)
{
	NumericWideInt res = WideIntFromInt64(1);
	for (int i = 0; i < exp; ++i)
		res = res * WideIntFromInt64(10);
	return res;
}

/*
 * SIMD-vectorizable sign-magnitude bit fold:
 *   fold(v) = uint64_t(v) ^ uint64_t(v >> 63)
 * For all int64_t v: fold(v) < 2^B  <=>  -2^B <= v <= 2^B - 1 (so |v| <= 2^B).
 * Specifically:
 *   - ADD / SUB cannot overflow int64_t when (fold_a | fold_b) < (1ULL << 62).
 *   - MUL cannot overflow int64_t when bits(fold_a) + bits(fold_b) <= 62.
 */
static inline uint64_t
FoldInt64SignMagnitude(int64_t v)
{
	return static_cast<uint64_t>(v) ^ static_cast<uint64_t>(v >> 63);
}

static inline uint64_t
MaxSignMagnitudeFold(const int64_t *__restrict arr, uint16_t count)
{
	uint64_t acc = 0;
	for (uint16_t r = 0; r < count; ++r)
		acc |= FoldInt64SignMagnitude(arr[r]);
	return acc;
}

static inline uint8_t
SignMagnitudeBitsFromFold(uint64_t fold)
{
	return fold == 0 ? 0 : static_cast<uint8_t>(64 - __builtin_clzll(fold));
}

static inline void
StoreWideOrInt64(PipelineChunk &out, uint8_t slot, uint16_t row, NumericWideInt val)
{
	if (unlikely(!WideIntFitsInt64(val)))
		out.set_wide128(slot, row, val);
	else if (unlikely(out.has_wide128(slot)))
		out.set_wide128(slot, row, val);
	else
		out.int64_columns[slot][row] = static_cast<int64_t>(val);
}

static inline unsigned char
FoldAsciiLower(unsigned char c)
{
	return (c >= 'A' && c <= 'Z') ? static_cast<unsigned char>(c + ('a' - 'A')) : c;
}

static bool
MatchSqlLikePattern(const char *str, uint32_t str_len,
                    const char *pat, uint32_t pat_len,
                    bool case_insensitive)
{
	if (str == nullptr)
		str = "";
	if (pat == nullptr)
		pat = "";
	uint32_t si = 0;
	uint32_t pi = 0;
	uint32_t star_pi = UINT32_MAX;
	uint32_t star_si = 0;

	while (si < str_len)
	{
		if (pi < pat_len && pat[pi] == '%')
		{
			while (pi < pat_len && pat[pi] == '%')
				++pi;
			star_pi = pi;
			star_si = si;
			continue;
		}
		if (pi < pat_len && pat[pi] == '_')
		{
			++pi;
			/* Advance one UTF-8 character. */
			const unsigned char c = static_cast<unsigned char>(str[si]);
			uint32_t char_len = 1;
			if (c >= 0x80u)
			{
				if ((c & 0xE0u) == 0xC0u) char_len = 2;
				else if ((c & 0xF0u) == 0xE0u) char_len = 3;
				else if ((c & 0xF8u) == 0xF0u) char_len = 4;
			}
			si = std::min<uint32_t>(str_len, si + char_len);
			continue;
		}
		if (pi < pat_len)
		{
			uint32_t next_pi = pi;
			if (pat[next_pi] == '\\' && next_pi + 1 < pat_len)
				++next_pi;
			unsigned char sc = static_cast<unsigned char>(str[si]);
			unsigned char pc = static_cast<unsigned char>(pat[next_pi]);
			if (case_insensitive)
			{
				sc = FoldAsciiLower(sc);
				pc = FoldAsciiLower(pc);
			}
			if (sc == pc)
			{
				++si;
				pi = next_pi + 1;
				continue;
			}
		}
		if (star_pi != UINT32_MAX)
		{
			pi = star_pi;
			++star_si;
			si = star_si;
			continue;
		}
		return false;
	}
	while (pi < pat_len && pat[pi] == '%')
		++pi;
	return pi == pat_len;
}

static inline int64_t
ExtractDateField(int32_t pg_date, uint8_t field_code)
{
	const int jdate = static_cast<int>(pg_date) + POSTGRES_EPOCH_JDATE;
	int year = 0, month = 0, day = 0;
	j2date(jdate, &year, &month, &day);
	switch (field_code)
	{
		case 0: return year;
		case 1: return month;
		case 2: return day;
		case 6: return j2day(jdate);
		case 7: return static_cast<int64_t>(jdate - date2j(year, 1, 1) + 1);
		case 8: return (static_cast<int64_t>(pg_date) + (POSTGRES_EPOCH_JDATE - UNIX_EPOCH_JDATE)) * INT64CONST(86400);
		default: elog(ERROR, "pg_yaap: unsupported EXTRACT date field %u", static_cast<unsigned>(field_code));
	}
	return 0;
}

static inline int64_t
ExtractTimestampField(int64_t ts, uint8_t field_code)
{
	switch (field_code)
	{
		case 3: /* hour */
		{
			int64_t rem = ts % INT64CONST(86400000000);
			if (rem < 0) rem += INT64CONST(86400000000);
			return rem / INT64CONST(3600000000);
		}
		case 4: /* minute */
		{
			int64_t rem = ts % INT64CONST(3600000000);
			if (rem < 0) rem += INT64CONST(3600000000);
			return rem / INT64CONST(60000000);
		}
		case 5: /* second */
		{
			int64_t rem = ts % INT64CONST(60000000);
			if (rem < 0) rem += INT64CONST(60000000);
			return rem / INT64CONST(1000000);
		}
		case 8: /* epoch (seconds) */
			return (ts / INT64CONST(1000000)) +
				static_cast<int64_t>(POSTGRES_EPOCH_JDATE - UNIX_EPOCH_JDATE) * INT64CONST(86400);
		default:
		{
			int64_t days = ts / INT64CONST(86400000000);
			if (ts < 0 && (ts % INT64CONST(86400000000)) != 0)
				--days;
			return ExtractDateField(static_cast<int32_t>(days), field_code);
		}
	}
}

template <typename Fn>
static inline void
ForEachStepInputSlot(const ProjectStep &step, Fn &&fn)
{
	switch (step.op)
	{
		case ProjectOp::CONST_INT64:
		case ProjectOp::CONST_NULL_INT64:
		case ProjectOp::STRING_CONST:
			return;
		case ProjectOp::NUMERIC_SUB_CONST_VAR:
		case ProjectOp::NUMERIC_ADD_CONST_VAR:
			fn(step.in_b_chunk_slot);
			return;
		case ProjectOp::NUMERIC_MUL_VAR_VAR:
		case ProjectOp::NUMERIC_ADD_VAR_VAR:
		case ProjectOp::NUMERIC_SUB_VAR_VAR:
		case ProjectOp::NUMERIC_DIV_VAR_VAR:
		case ProjectOp::NUMERIC_MOD_VAR_VAR:
		case ProjectOp::NUMERIC_CASE_VAR_CONST:
		case ProjectOp::BOOL_AND_VAR_VAR:
		case ProjectOp::BOOL_OR_VAR_VAR:
		case ProjectOp::STRING_CASE_VAR_CONST:
		case ProjectOp::STRING_EQ_VAR_VAR:
		case ProjectOp::STRING_NE_VAR_VAR:
		case ProjectOp::INT64_LT_VAR_VAR:
		case ProjectOp::INT64_LE_VAR_VAR:
		case ProjectOp::INT64_EQ_VAR_VAR:
		case ProjectOp::INT64_GE_VAR_VAR:
		case ProjectOp::INT64_GT_VAR_VAR:
		case ProjectOp::INT64_NE_VAR_VAR:
		case ProjectOp::COALESCE_INT64:
		case ProjectOp::NULLIF_INT64:
		case ProjectOp::STRING_CONCAT:
		case ProjectOp::COALESCE_STRING:
			fn(step.in_a_chunk_slot);
			fn(step.in_b_chunk_slot);
			return;
		case ProjectOp::NUMERIC_CASE_ELSE_VAR:
		case ProjectOp::STRING_CASE_ELSE_VAR:
			fn(step.in_a_chunk_slot);
			fn(step.in_b_chunk_slot);
			fn(static_cast<uint8_t>(step.const_value));
			return;
		default:
			fn(step.in_a_chunk_slot);
			return;
	}
}

/* Materializes any remaining Constant Vector input slot on opcodes that read
 * flat storage arrays directly (only invoked after O(1) constant folding &
 * scalar-broadcast rewrites have already handled constant expressions). */
static inline void
MaterializeStepConstantInputs(const ProjectStep &step, PipelineChunk &out)
{
	if (!out.has_any_constant())
		return;
	const uint16_t n = out.count;
	ForEachStepInputSlot(step, [&](uint8_t s) {
		if (out.is_constant(s))
			out.materialize_constant_slot(s, n);
	});
}

/* Materializes dictionary input slots only when needed for the step, preserving
 * unreferenced dictionary payload columns (and inputs to dict-aware predicates). */
static inline void
MaterializeStepDictionaryInputs(const ProjectStep &step, PipelineChunk &out)
{
	if (!out.has_any_dictionary())
		return;
	const uint16_t n = out.count;
	ForEachStepInputSlot(step, [&](uint8_t s) {
		if (out.has_any_dictionary_on_slot(s))
			out.materialize_dictionary_slot(s, n);
	});
}

template <typename Pred>
static inline bool
TryExecStringDictPred(const ProjectStep &step, PipelineChunk &out, Pred &&pred)
{
	const uint8_t in_slot = step.in_a_chunk_slot;
	const uint8_t out_slot = step.out_chunk_slot;
	if (!out.has_string_dictionary(in_slot))
		return false;
	const VecDictionaryDesc desc = out.string_dict[in_slot];
	const uint16_t *dindices = out.string_dict_indices.try_get(in_slot);
	const VecStringRef *dvals = out.string_columns.try_get(desc.source_slot);
	if (dindices == nullptr || dvals == nullptr ||
		desc.dict_size == 0 || desc.dict_size > 1024 ||
		(desc.source_slot != in_slot && out.is_constant(desc.source_slot)))
		return false;

	const uint8_t *dnulls = out.nulls.try_get(desc.source_slot);
	uint8_t d_null[1024];
	int64_t d_val[1024];
	for (uint16_t d = 0; d < desc.dict_size; ++d)
	{
		if (dnulls != nullptr && dnulls[d] != 0)
		{
			d_null[d] = 1;
			d_val[d] = 0;
		}
		else
		{
			d_null[d] = 0;
			d_val[d] = pred(dvals[d]) ? 1 : 0;
		}
	}

	uint16_t idx_copy[PIPELINE_DEFAULT_CHUNK_SIZE];
	const uint16_t *idx_ptr = dindices;
	if (out_slot == in_slot)
	{
		std::memcpy(idx_copy, dindices, out.count * sizeof(uint16_t));
		idx_ptr = idx_copy;
	}
	if (out.has_any_dictionary())
	{
		out.materialize_dictionaries_referencing(out_slot, out.count);
		out.clear_dictionary_slot(out_slot);
	}
	out.clear_constant(out_slot);
	out.clear_wide128(out_slot);

	uint8_t *const out_nulls = out.nulls[out_slot];
	int64_t *const dst = out.int64_columns[out_slot];
	if (!out.has_selection)
	{
		const uint16_t n = out.count;
		for (uint16_t row = 0; row < n; ++row)
		{
			const uint16_t c = idx_ptr[row];
			out_nulls[row] = d_null[c];
			dst[row] = d_val[c];
		}
	}
	else
	{
		const uint16_t n = out.sel.count;
		const uint16_t *__restrict sel = out.sel.row_ids;
		for (uint16_t s = 0; s < n; ++s)
		{
			const uint16_t row = sel[s];
			const uint16_t c = idx_ptr[row];
			out_nulls[row] = d_null[c];
			dst[row] = d_val[c];
		}
	}
	return true;
}

static void
ExecuteStep(const ProjectStep &raw_step,
            PipelineChunk &out,
            const PgVector<char> &string_consts,
            ProjectionOperatorState &op_state)
{
	ProjectStep step = raw_step;
	auto prepare_out_slot_for_overwrite = [&]() {
		if (out.has_any_dictionary())
		{
			out.materialize_dictionaries_referencing(step.out_chunk_slot, out.count);
			out.clear_dictionary_slot(step.out_chunk_slot);
		}
	};

	/* ---------------------------------------------------------------------
	 * 1. First-class O(1) Constant Vector emission & constant propagation
	 * --------------------------------------------------------------------- */
	switch (step.op)
	{
		case ProjectOp::CONST_INT64:
			prepare_out_slot_for_overwrite();
			out.set_int64_constant(step.out_chunk_slot, step.const_value, false);
			return;

		case ProjectOp::CONST_NULL_INT64:
			prepare_out_slot_for_overwrite();
			out.set_int64_constant(step.out_chunk_slot, 0, true);
			return;

		case ProjectOp::STRING_CONST:
		{
			if (step.in_a_chunk_slot != 0)
			{
				prepare_out_slot_for_overwrite();
				out.set_string_constant(step.out_chunk_slot, "", 0, true);
				return;
			}
			const uint64_t packed = static_cast<uint64_t>(step.const_value);
			const uint32_t off = static_cast<uint32_t>(packed & 0xFFFFFFFFu);
			const uint32_t len = static_cast<uint32_t>(packed >> 32);
			if (len > 0 && off + len > string_consts.size())
				elog(ERROR, "pg_yaap: STRING_CONST string_consts out of bounds");
			const char *ptr = len > 0 ? (string_consts.data() + off) : "";
			prepare_out_slot_for_overwrite();
			out.set_string_constant(step.out_chunk_slot, ptr, len, false);
			return;
		}

		case ProjectOp::COPY_VAR:
			if (out.is_constant(step.in_a_chunk_slot))
			{
				prepare_out_slot_for_overwrite();
				out.copy_constant_slot(step.out_chunk_slot, step.in_a_chunk_slot);
				return;
			}
			break;

		case ProjectOp::IS_NULL_VAR:
		case ProjectOp::IS_NOT_NULL_VAR:
			if (out.is_constant(step.in_a_chunk_slot))
			{
				const bool want_null = (step.op == ProjectOp::IS_NULL_VAR);
				const bool is_n = out.is_null(step.in_a_chunk_slot, 0);
				prepare_out_slot_for_overwrite();
				out.set_int64_constant(step.out_chunk_slot, (is_n == want_null) ? 1 : 0, false);
				return;
			}
			break;

		case ProjectOp::INT32_TO_INT64_VAR:
			if (out.is_constant(step.in_a_chunk_slot))
			{
				if (out.is_null(step.in_a_chunk_slot, 0))
				{
					prepare_out_slot_for_overwrite();
					out.set_int64_constant(step.out_chunk_slot, 0, true);
				}
				else
				{
					const int64_t cv = static_cast<int64_t>(out.get_int32(step.in_a_chunk_slot, 0));
					prepare_out_slot_for_overwrite();
					out.set_int64_constant(step.out_chunk_slot, cv, false);
				}
				return;
			}
			break;

		case ProjectOp::NUMERIC_SCALE_VAR_CONST:
			if (out.is_constant(step.in_a_chunk_slot))
			{
				if (out.is_null(step.in_a_chunk_slot, 0))
				{
					prepare_out_slot_for_overwrite();
					out.set_int64_constant(step.out_chunk_slot, 0, true);
					return;
				}
				const NumericWideInt v = out.get_wide128(step.in_a_chunk_slot, 0);
				const NumericWideInt res = (step.const_value >= 0)
					? (v * WideIntFromInt64(step.const_value))
					: (v / WideIntFromInt64(-step.const_value));
				prepare_out_slot_for_overwrite();
				out.set_wide128_constant(step.out_chunk_slot, res, false);
				return;
			}
			break;

		case ProjectOp::NUMERIC_MUL_VAR_CONST:
		case ProjectOp::NUMERIC_ADD_VAR_CONST:
		case ProjectOp::NUMERIC_SUB_VAR_CONST:
			if (out.is_constant(step.in_a_chunk_slot))
			{
				if (out.is_null(step.in_a_chunk_slot, 0))
				{
					prepare_out_slot_for_overwrite();
					out.set_int64_constant(step.out_chunk_slot, 0, true);
					return;
				}
				const NumericWideInt v = out.get_wide128(step.in_a_chunk_slot, 0);
				const NumericWideInt c = WideIntFromInt64(step.const_value);
				NumericWideInt res = v;
				if (step.op == ProjectOp::NUMERIC_MUL_VAR_CONST) res = v * c;
				else if (step.op == ProjectOp::NUMERIC_ADD_VAR_CONST) res = v + c;
				else res = v - c;
				prepare_out_slot_for_overwrite();
				out.set_wide128_constant(step.out_chunk_slot, res, false);
				return;
			}
			break;

		case ProjectOp::NUMERIC_SUB_CONST_VAR:
		case ProjectOp::NUMERIC_ADD_CONST_VAR:
			if (out.is_constant(step.in_b_chunk_slot))
			{
				if (out.is_null(step.in_b_chunk_slot, 0))
				{
					prepare_out_slot_for_overwrite();
					out.set_int64_constant(step.out_chunk_slot, 0, true);
					return;
				}
				const NumericWideInt c = WideIntFromInt64(step.const_value);
				const NumericWideInt v = out.get_wide128(step.in_b_chunk_slot, 0);
				const NumericWideInt res = (step.op == ProjectOp::NUMERIC_SUB_CONST_VAR) ? (c - v) : (c + v);
				prepare_out_slot_for_overwrite();
				out.set_wide128_constant(step.out_chunk_slot, res, false);
				return;
			}
			break;

		case ProjectOp::NUMERIC_MUL_VAR_VAR:
		case ProjectOp::NUMERIC_ADD_VAR_VAR:
		case ProjectOp::NUMERIC_SUB_VAR_VAR:
		{
			const bool a_const = out.is_constant(step.in_a_chunk_slot);
			const bool b_const = out.is_constant(step.in_b_chunk_slot);
			if (a_const && b_const)
			{
				if (out.is_null(step.in_a_chunk_slot, 0) || out.is_null(step.in_b_chunk_slot, 0))
				{
					prepare_out_slot_for_overwrite();
					out.set_int64_constant(step.out_chunk_slot, 0, true);
					return;
				}
				const NumericWideInt l = out.get_wide128(step.in_a_chunk_slot, 0);
				const NumericWideInt r = out.get_wide128(step.in_b_chunk_slot, 0);
				NumericWideInt res = l;
				if (step.op == ProjectOp::NUMERIC_MUL_VAR_VAR) res = l * r;
				else if (step.op == ProjectOp::NUMERIC_ADD_VAR_VAR) res = l + r;
				else res = l - r;
				prepare_out_slot_for_overwrite();
				out.set_wide128_constant(step.out_chunk_slot, res, false);
				return;
			}
			if ((a_const && out.is_null(step.in_a_chunk_slot, 0)) ||
				(b_const && out.is_null(step.in_b_chunk_slot, 0)))
			{
				prepare_out_slot_for_overwrite();
				out.set_int64_constant(step.out_chunk_slot, 0, true);
				return;
			}
			/* Lower `flat op const_vec` directly to scalar-broadcast SIMD step! */
			if (b_const && !out.has_wide128(step.in_b_chunk_slot))
			{
				const int64_t cv = out.get_int64(step.in_b_chunk_slot, 0);
				if (step.op == ProjectOp::NUMERIC_MUL_VAR_VAR) step.op = ProjectOp::NUMERIC_MUL_VAR_CONST;
				else if (step.op == ProjectOp::NUMERIC_ADD_VAR_VAR) step.op = ProjectOp::NUMERIC_ADD_VAR_CONST;
				else step.op = ProjectOp::NUMERIC_SUB_VAR_CONST;
				step.const_value = cv;
				step.in_b_chunk_slot = 0;
			}
			else if (a_const && !out.has_wide128(step.in_a_chunk_slot))
			{
				const int64_t cv = out.get_int64(step.in_a_chunk_slot, 0);
				if (step.op == ProjectOp::NUMERIC_MUL_VAR_VAR)
				{
					step.op = ProjectOp::NUMERIC_MUL_VAR_CONST;
					step.in_a_chunk_slot = step.in_b_chunk_slot;
					step.in_b_chunk_slot = 0;
					step.const_value = cv;
				}
				else if (step.op == ProjectOp::NUMERIC_ADD_VAR_VAR)
				{
					step.op = ProjectOp::NUMERIC_ADD_CONST_VAR;
					step.in_a_chunk_slot = 0;
					step.const_value = cv;
				}
				else
				{
					step.op = ProjectOp::NUMERIC_SUB_CONST_VAR;
					step.in_a_chunk_slot = 0;
					step.const_value = cv;
				}
			}
			break;
		}

		case ProjectOp::INT64_LT_VAR_CONST:
		case ProjectOp::INT64_LE_VAR_CONST:
		case ProjectOp::INT64_EQ_VAR_CONST:
		case ProjectOp::INT64_GE_VAR_CONST:
		case ProjectOp::INT64_GT_VAR_CONST:
		case ProjectOp::INT64_NE_VAR_CONST:
			if (out.is_constant(step.in_a_chunk_slot))
			{
				if (out.is_null(step.in_a_chunk_slot, 0))
				{
					prepare_out_slot_for_overwrite();
					out.set_int64_constant(step.out_chunk_slot, 0, true);
					return;
				}
				const NumericWideInt l = out.get_wide128(step.in_a_chunk_slot, 0);
				const NumericWideInt r = WideIntFromInt64(step.const_value);
				bool cmp = false;
				switch (step.op)
				{
					case ProjectOp::INT64_LT_VAR_CONST: cmp = l < r; break;
					case ProjectOp::INT64_LE_VAR_CONST: cmp = l <= r; break;
					case ProjectOp::INT64_EQ_VAR_CONST: cmp = l == r; break;
					case ProjectOp::INT64_GE_VAR_CONST: cmp = l >= r; break;
					case ProjectOp::INT64_GT_VAR_CONST: cmp = l > r; break;
					case ProjectOp::INT64_NE_VAR_CONST: cmp = l != r; break;
					default: break;
				}
				prepare_out_slot_for_overwrite();
				out.set_int64_constant(step.out_chunk_slot, cmp ? 1 : 0, false);
				return;
			}
			break;

		default:
			break;
	}

	/* ---------------------------------------------------------------------
	 * 1b. Dictionary Vector O(dict_size) fast paths & O(1) COPY_VAR
	 * --------------------------------------------------------------------- */
	if (out.has_any_dictionary())
	{
		switch (step.op)
		{
			case ProjectOp::COPY_VAR:
				if (out.has_int64_dictionary(step.in_a_chunk_slot))
				{
					if (step.out_chunk_slot == step.in_a_chunk_slot)
						return;
					const VecDictionaryDesc desc = out.int64_dict[step.in_a_chunk_slot];
					if (desc.dict_size > 0 &&
						!out.has_wide128(desc.source_slot) &&
						!(desc.source_slot != step.in_a_chunk_slot && out.is_constant(desc.source_slot)))
					{
						prepare_out_slot_for_overwrite();
						out.clear_constant(step.out_chunk_slot);
						out.clear_wide128(step.out_chunk_slot);
						std::memcpy(out.int64_columns[step.out_chunk_slot],
									out.int64_columns[desc.source_slot],
									desc.dict_size * sizeof(int64_t));
						if (const uint8_t *snb = out.nulls.try_get(desc.source_slot))
							std::memcpy(out.nulls[step.out_chunk_slot], snb, desc.dict_size);
						else
							std::memset(out.nulls[step.out_chunk_slot], 0, desc.dict_size);
						out.set_int64_dictionary(step.out_chunk_slot, step.out_chunk_slot,
												 out.int64_dict_indices[step.in_a_chunk_slot],
												 out.count, desc.dict_size);
						return;
					}
				}
				break;

			case ProjectOp::STRING_PREFIX_LIKE:
			{
				const uint32_t prefix_len = step.in_b_chunk_slot;
				const char *const rhs = reinterpret_cast<const char *>(&step.const_value);
				const bool use_prefix_only = prefix_len <= sizeof(step.const_value);
				if (TryExecStringDictPred(step, out, [&](const VecStringRef &ref) -> bool {
					if (ref.len < prefix_len)
						return false;
					if (prefix_len == 0)
						return true;
					if (use_prefix_only)
						return std::memcmp(&ref.prefix, rhs, prefix_len) == 0;
					const char *const lhs = out.get_string_ptr(ref);
					return lhs != nullptr && std::memcmp(lhs, rhs, prefix_len) == 0;
				}))
					return;
				break;
			}

			case ProjectOp::STRING_EQ_VAR_CONST:
			case ProjectOp::STRING_NE_VAR_CONST:
			{
				const bool bpchar_semantics = (step.in_b_chunk_slot & 0x80) != 0;
				const uint32_t rhs_len = static_cast<uint32_t>(step.in_b_chunk_slot & 0x7f);
				const char *const rhs = reinterpret_cast<const char *>(&step.const_value);
				const uint32_t trimmed_rhs_len = bpchar_semantics ? TrimBpcharLength(rhs, rhs_len) : rhs_len;
				if (TryExecStringDictPred(step, out, [&](const VecStringRef &ref) -> bool {
					const char *lhs = out.get_string_ptr(ref);
					bool eq = false;
					if (lhs != nullptr)
					{
						if (bpchar_semantics)
						{
							const uint32_t lhs_len = TrimBpcharLength(lhs, ref.len);
							eq = lhs_len == trimmed_rhs_len &&
								(lhs_len == 0 || std::memcmp(lhs, rhs, lhs_len) == 0);
						}
						else
						{
							eq = ref.len == rhs_len && (rhs_len == 0 || std::memcmp(lhs, rhs, rhs_len) == 0);
						}
					}
					return (step.op == ProjectOp::STRING_EQ_VAR_CONST) ? eq : !eq;
				}))
					return;
				break;
			}

			case ProjectOp::STRING_EQ_VAR_POOL_CONST:
			case ProjectOp::STRING_NE_VAR_POOL_CONST:
			{
				const bool bpchar_semantics = (step.in_b_chunk_slot & 0x80) != 0;
				const uint64_t packed = static_cast<uint64_t>(step.const_value);
				const uint32_t off = static_cast<uint32_t>(packed & 0xFFFFFFFFu);
				const uint32_t rhs_len = static_cast<uint32_t>(packed >> 32);
				if (rhs_len > 0 && off + rhs_len > string_consts.size())
					elog(ERROR, "pg_yaap: STRING_EQ_VAR_POOL_CONST string_consts out of bounds");
				const char *const rhs = rhs_len > 0 ? (string_consts.data() + off) : "";
				const uint32_t cmp_rhs_len = bpchar_semantics ? TrimBpcharLength(rhs, rhs_len) : rhs_len;
				if (TryExecStringDictPred(step, out, [&](const VecStringRef &ref) -> bool {
					const char *lhs = out.get_string_ptr(ref);
					bool eq = false;
					if (lhs != nullptr || ref.len == 0)
					{
						const uint32_t lhs_len = bpchar_semantics
							? TrimBpcharLength(lhs != nullptr ? lhs : "", ref.len)
							: ref.len;
						eq = (lhs_len == cmp_rhs_len) && (lhs_len == 0 || std::memcmp(lhs, rhs, lhs_len) == 0);
					}
					return (step.op == ProjectOp::STRING_EQ_VAR_POOL_CONST) ? eq : !eq;
				}))
					return;
				break;
			}

			case ProjectOp::IS_NULL_VAR:
			case ProjectOp::IS_NOT_NULL_VAR:
				if (out.has_any_dictionary_on_slot(step.in_a_chunk_slot))
				{
					const uint8_t in_slot = step.in_a_chunk_slot;
					const VecDictionaryDesc *ddesc = nullptr;
					const uint16_t *dindices = nullptr;
					if (out.int32_dict[in_slot].active)
					{
						ddesc = &out.int32_dict[in_slot];
						dindices = out.int32_dict_indices.try_get(in_slot);
					}
					else if (out.int64_dict[in_slot].active)
					{
						ddesc = &out.int64_dict[in_slot];
						dindices = out.int64_dict_indices.try_get(in_slot);
					}
					else if (out.double_dict[in_slot].active)
					{
						ddesc = &out.double_dict[in_slot];
						dindices = out.double_dict_indices.try_get(in_slot);
					}
					else if (out.string_dict[in_slot].active)
					{
						ddesc = &out.string_dict[in_slot];
						dindices = out.string_dict_indices.try_get(in_slot);
					}
					if (ddesc != nullptr && dindices != nullptr &&
						ddesc->dict_size > 0 && ddesc->dict_size <= 1024 &&
						!(ddesc->source_slot != in_slot && out.is_constant(ddesc->source_slot)))
					{
						const bool want_null = (step.op == ProjectOp::IS_NULL_VAR);
						const uint8_t *dnulls = out.nulls.try_get(ddesc->source_slot);
						int64_t d_val[1024];
						for (uint16_t d = 0; d < ddesc->dict_size; ++d)
						{
							const bool is_n = (dnulls != nullptr && dnulls[d] != 0);
							d_val[d] = (is_n == want_null) ? 1 : 0;
						}
						uint16_t idx_copy[PIPELINE_DEFAULT_CHUNK_SIZE];
						const uint16_t *idx_ptr = dindices;
						if (step.out_chunk_slot == in_slot)
						{
							std::memcpy(idx_copy, dindices, out.count * sizeof(uint16_t));
							idx_ptr = idx_copy;
						}
						prepare_out_slot_for_overwrite();
						out.clear_constant(step.out_chunk_slot);
						out.clear_wide128(step.out_chunk_slot);
						uint8_t *const out_nulls = out.nulls[step.out_chunk_slot];
						int64_t *const output = out.int64_columns[step.out_chunk_slot];
						if (!out.has_selection)
						{
							std::memset(out_nulls, 0, out.count);
							for (uint16_t row = 0; row < out.count; ++row)
								output[row] = d_val[idx_ptr[row]];
						}
						else
						{
							const uint16_t n = out.sel.count;
							const uint16_t *__restrict sel = out.sel.row_ids;
							for (uint16_t s = 0; s < n; ++s)
							{
								const uint16_t row = sel[s];
								out_nulls[row] = 0;
								output[row] = d_val[idx_ptr[row]];
							}
						}
						return;
					}
				}
				break;

			default:
				break;
		}
	}

	MaterializeStepConstantInputs(step, out);
	MaterializeStepDictionaryInputs(step, out);
	prepare_out_slot_for_overwrite();
	out.clear_constant(step.out_chunk_slot);

	const uint16_t count = out.count;
	const bool dense = !out.has_selection;
	const bool dense_arith = dense ||
		(static_cast<uint32_t>(out.sel.count) * 4u >= static_cast<uint32_t>(count) * 3u);
	uint8_t *const out_nulls = out.nulls[step.out_chunk_slot];

	/* ---------------------------------------------------------------------
	 * 2. Vectorized execution (dense SIMD loops + SelectionVector-aware paths)
	 * --------------------------------------------------------------------- */
	switch (step.op)
	{
		case ProjectOp::NUMERIC_SCALE_VAR_CONST:
		{
			const uint8_t *const in_nulls = out.nulls[step.in_a_chunk_slot];
			if (out.has_wide128(step.in_a_chunk_slot))
			{
				ForEachActiveRow(out, [&](uint16_t row) {
					if (in_nulls[row] != 0)
					{
						out_nulls[row] = 1;
						return;
					}
					const NumericWideInt v = out.get_wide128(step.in_a_chunk_slot, row);
					const NumericWideInt res = (step.const_value >= 0)
						? v * WideIntFromInt64(step.const_value)
						: v / WideIntFromInt64(-step.const_value);
					out.set_wide128(step.out_chunk_slot, row, res);
					out_nulls[row] = 0;
				});
				return;
			}
			out.clear_wide128(step.out_chunk_slot);
			const int64_t *const input = out.int64_columns[step.in_a_chunk_slot];
			int64_t *const output = out.int64_columns[step.out_chunk_slot];
			const bool in_place = (step.out_chunk_slot == step.in_a_chunk_slot);
			if (dense_arith)
			{
				const int64_t c = step.const_value;
				if (c == 0)
				{
					PropagateUnaryNulls(out_nulls, in_nulls, count);
					std::memset(output, 0, count * sizeof(int64_t));
					return;
				}
				if (c > 0)
				{
					const uint8_t b_in = SignMagnitudeBitsFromFold(MaxSignMagnitudeFold(input, count));
					const uint8_t b_c = SignMagnitudeBitsFromFold(FoldInt64SignMagnitude(c));
					if (likely(b_in + b_c <= 62))
					{
						PropagateUnaryNulls(out_nulls, in_nulls, count);
						if (!in_place)
						{
							const int64_t *__restrict in_ptr = input;
							int64_t *__restrict out_ptr = output;
							for (uint16_t row = 0; row < count; ++row)
								out_ptr[row] = in_ptr[row] * c;
						}
						else
						{
							for (uint16_t row = 0; row < count; ++row)
								output[row] *= c;
						}
						return;
					}
				}
				else if (c != PG_INT64_MIN)
				{
					PropagateUnaryNulls(out_nulls, in_nulls, count);
					const int64_t div = -c;
					if (!in_place)
					{
						const int64_t *__restrict in_ptr = input;
						int64_t *__restrict out_ptr = output;
						for (uint16_t row = 0; row < count; ++row)
							out_ptr[row] = in_ptr[row] / div;
					}
					else
					{
						for (uint16_t row = 0; row < count; ++row)
							output[row] /= div;
					}
					return;
				}
			}
			if (dense_arith && !in_place)
			{
				PropagateUnaryNulls(out_nulls, in_nulls, count);
				const int64_t *__restrict in_ptr = input;
				int64_t *__restrict out_ptr = output;
				const int64_t c = step.const_value;
				if (c >= 0)
				{
					bool overflow = false;
					for (uint16_t row = 0; row < count; ++row)
						overflow |= __builtin_mul_overflow(in_ptr[row], c, &out_ptr[row]);
					if (unlikely(overflow))
					{
						bool active_overflow = dense;
						if (!active_overflow)
						{
							ForEachActiveRow(out, [&](uint16_t row) {
								if (out_nulls[row] == 0)
								{
									int64_t tmp = 0;
									if (__builtin_mul_overflow(in_ptr[row], c, &tmp))
										active_overflow = true;
								}
							});
						}
						if (active_overflow)
						{
							ForEachActiveRow(out, [&](uint16_t row) {
								if (out_nulls[row] == 0)
									StoreWideOrInt64(out, step.out_chunk_slot, row,
										WideIntFromInt64(in_ptr[row]) * WideIntFromInt64(c));
							});
						}
					}
				}
				else
				{
					const int64_t div = -c;
					for (uint16_t row = 0; row < count; ++row)
						out_ptr[row] = in_ptr[row] / div;
				}
				return;
			}
			ForEachActiveRow(out, [&](uint16_t row) {
				if (in_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					return;
				}
				const int64_t in_val = input[row];
				if (step.const_value >= 0)
				{
					int64_t res = 0;
					if (unlikely(__builtin_mul_overflow(in_val, step.const_value, &res)))
						out.set_wide128(step.out_chunk_slot, row,
							WideIntFromInt64(in_val) * WideIntFromInt64(step.const_value));
					else if (unlikely(out.has_wide128(step.out_chunk_slot)))
						out.set_wide128(step.out_chunk_slot, row, WideIntFromInt64(res));
					else
						output[row] = res;
				}
				else
				{
					output[row] = in_val / (-step.const_value);
				}
				out_nulls[row] = 0;
			});
			return;
		}

		case ProjectOp::NUMERIC_MUL_VAR_VAR:
		case ProjectOp::NUMERIC_ADD_VAR_VAR:
		case ProjectOp::NUMERIC_SUB_VAR_VAR:
		{
			const uint8_t *const left_nulls = out.nulls[step.in_a_chunk_slot];
			const uint8_t *const right_nulls = out.nulls[step.in_b_chunk_slot];
			if (out.has_wide128(step.in_a_chunk_slot) || out.has_wide128(step.in_b_chunk_slot))
			{
				ForEachActiveRow(out, [&](uint16_t row) {
					if (left_nulls[row] != 0 || right_nulls[row] != 0)
					{
						out_nulls[row] = 1;
						return;
					}
					const NumericWideInt l = out.get_wide128(step.in_a_chunk_slot, row);
					const NumericWideInt r = out.get_wide128(step.in_b_chunk_slot, row);
					NumericWideInt res = WideIntFromInt64(0);
					switch (step.op)
					{
						case ProjectOp::NUMERIC_MUL_VAR_VAR: res = l * r; break;
						case ProjectOp::NUMERIC_ADD_VAR_VAR: res = l + r; break;
						case ProjectOp::NUMERIC_SUB_VAR_VAR: res = l - r; break;
						default: break;
					}
					out.set_wide128(step.out_chunk_slot, row, res);
					out_nulls[row] = 0;
				});
				return;
			}
			out.clear_wide128(step.out_chunk_slot);
			const int64_t *const left = out.int64_columns[step.in_a_chunk_slot];
			const int64_t *const right = out.int64_columns[step.in_b_chunk_slot];
			int64_t *const output = out.int64_columns[step.out_chunk_slot];
			const bool in_place = (step.out_chunk_slot == step.in_a_chunk_slot ||
			                       step.out_chunk_slot == step.in_b_chunk_slot);
			if (dense_arith)
			{
				const uint64_t fold_l = MaxSignMagnitudeFold(left, count);
				const uint64_t fold_r = MaxSignMagnitudeFold(right, count);
				const bool safe = (step.op == ProjectOp::NUMERIC_MUL_VAR_VAR)
					? (SignMagnitudeBitsFromFold(fold_l) + SignMagnitudeBitsFromFold(fold_r) <= 62)
					: ((fold_l | fold_r) < (UINT64CONST(1) << 62));
				if (likely(safe))
				{
					bool any_null = false;
					PropagateBinaryNulls(out_nulls, left_nulls, right_nulls, count, any_null);
					if (!in_place)
					{
						const int64_t *__restrict l_ptr = left;
						const int64_t *__restrict r_ptr = right;
						int64_t *__restrict out_ptr = output;
						switch (step.op)
						{
							case ProjectOp::NUMERIC_MUL_VAR_VAR:
								for (uint16_t row = 0; row < count; ++row)
									out_ptr[row] = l_ptr[row] * r_ptr[row];
								break;
							case ProjectOp::NUMERIC_ADD_VAR_VAR:
								for (uint16_t row = 0; row < count; ++row)
									out_ptr[row] = l_ptr[row] + r_ptr[row];
								break;
							case ProjectOp::NUMERIC_SUB_VAR_VAR:
								for (uint16_t row = 0; row < count; ++row)
									out_ptr[row] = l_ptr[row] - r_ptr[row];
								break;
							default:
								break;
						}
					}
					else
					{
						switch (step.op)
						{
							case ProjectOp::NUMERIC_MUL_VAR_VAR:
								for (uint16_t row = 0; row < count; ++row)
									output[row] = left[row] * right[row];
								break;
							case ProjectOp::NUMERIC_ADD_VAR_VAR:
								for (uint16_t row = 0; row < count; ++row)
									output[row] = left[row] + right[row];
								break;
							case ProjectOp::NUMERIC_SUB_VAR_VAR:
								for (uint16_t row = 0; row < count; ++row)
									output[row] = left[row] - right[row];
								break;
							default:
								break;
						}
					}
					return;
				}
			}
			if (dense_arith && !in_place)
			{
				bool any_null = false;
				PropagateBinaryNulls(out_nulls, left_nulls, right_nulls, count, any_null);
				const int64_t *__restrict l_ptr = left;
				const int64_t *__restrict r_ptr = right;
				int64_t *__restrict out_ptr = output;
				bool overflow = false;
				switch (step.op)
				{
					case ProjectOp::NUMERIC_MUL_VAR_VAR:
						for (uint16_t row = 0; row < count; ++row)
							overflow |= __builtin_mul_overflow(l_ptr[row], r_ptr[row], &out_ptr[row]);
						break;
					case ProjectOp::NUMERIC_ADD_VAR_VAR:
						for (uint16_t row = 0; row < count; ++row)
							overflow |= __builtin_add_overflow(l_ptr[row], r_ptr[row], &out_ptr[row]);
						break;
					case ProjectOp::NUMERIC_SUB_VAR_VAR:
						for (uint16_t row = 0; row < count; ++row)
							overflow |= __builtin_sub_overflow(l_ptr[row], r_ptr[row], &out_ptr[row]);
						break;
					default:
						break;
				}
				if (unlikely(overflow))
				{
					bool active_overflow = dense;
					if (!active_overflow)
					{
						ForEachActiveRow(out, [&](uint16_t row) {
							if (!any_null || out_nulls[row] == 0)
							{
								int64_t tmp = 0;
								bool ov = false;
								switch (step.op)
								{
									case ProjectOp::NUMERIC_MUL_VAR_VAR: ov = __builtin_mul_overflow(l_ptr[row], r_ptr[row], &tmp); break;
									case ProjectOp::NUMERIC_ADD_VAR_VAR: ov = __builtin_add_overflow(l_ptr[row], r_ptr[row], &tmp); break;
									case ProjectOp::NUMERIC_SUB_VAR_VAR: ov = __builtin_sub_overflow(l_ptr[row], r_ptr[row], &tmp); break;
									default: break;
								}
								active_overflow |= ov;
							}
						});
					}
					if (active_overflow)
					{
						ForEachActiveRow(out, [&](uint16_t row) {
							if (!any_null || out_nulls[row] == 0)
							{
								NumericWideInt wres = WideIntFromInt64(0);
								switch (step.op)
								{
									case ProjectOp::NUMERIC_MUL_VAR_VAR: wres = WideIntFromInt64(l_ptr[row]) * WideIntFromInt64(r_ptr[row]); break;
									case ProjectOp::NUMERIC_ADD_VAR_VAR: wres = WideIntFromInt64(l_ptr[row]) + WideIntFromInt64(r_ptr[row]); break;
									case ProjectOp::NUMERIC_SUB_VAR_VAR: wres = WideIntFromInt64(l_ptr[row]) - WideIntFromInt64(r_ptr[row]); break;
									default: break;
								}
								StoreWideOrInt64(out, step.out_chunk_slot, row, wres);
							}
						});
					}
				}
				return;
			}
			ForEachActiveRow(out, [&](uint16_t row) {
				if (left_nulls[row] != 0 || right_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					return;
				}
				const int64_t l = left[row];
				const int64_t r = right[row];
				int64_t res = 0;
				bool ov = false;
				switch (step.op)
				{
					case ProjectOp::NUMERIC_MUL_VAR_VAR: ov = __builtin_mul_overflow(l, r, &res); break;
					case ProjectOp::NUMERIC_ADD_VAR_VAR: ov = __builtin_add_overflow(l, r, &res); break;
					case ProjectOp::NUMERIC_SUB_VAR_VAR: ov = __builtin_sub_overflow(l, r, &res); break;
					default: break;
				}
				if (unlikely(ov))
				{
					NumericWideInt wres = WideIntFromInt64(0);
					switch (step.op)
					{
						case ProjectOp::NUMERIC_MUL_VAR_VAR: wres = WideIntFromInt64(l) * WideIntFromInt64(r); break;
						case ProjectOp::NUMERIC_ADD_VAR_VAR: wres = WideIntFromInt64(l) + WideIntFromInt64(r); break;
						case ProjectOp::NUMERIC_SUB_VAR_VAR: wres = WideIntFromInt64(l) - WideIntFromInt64(r); break;
						default: break;
					}
					out.set_wide128(step.out_chunk_slot, row, wres);
				}
				else if (unlikely(out.has_wide128(step.out_chunk_slot)))
					out.set_wide128(step.out_chunk_slot, row, WideIntFromInt64(res));
				else
					output[row] = res;
				out_nulls[row] = 0;
			});
			return;
		}

		case ProjectOp::NUMERIC_MUL_VAR_CONST:
		case ProjectOp::NUMERIC_ADD_VAR_CONST:
		case ProjectOp::NUMERIC_SUB_VAR_CONST:
		case ProjectOp::COPY_VAR:
		{
			const uint8_t *const in_nulls = out.nulls[step.in_a_chunk_slot];
			if (out.has_wide128(step.in_a_chunk_slot))
			{
				ForEachActiveRow(out, [&](uint16_t row) {
					if (in_nulls[row] != 0)
					{
						out_nulls[row] = 1;
						return;
					}
					const NumericWideInt v = out.get_wide128(step.in_a_chunk_slot, row);
					NumericWideInt res = v;
					switch (step.op)
					{
						case ProjectOp::NUMERIC_MUL_VAR_CONST: res = v * WideIntFromInt64(step.const_value); break;
						case ProjectOp::NUMERIC_ADD_VAR_CONST: res = v + WideIntFromInt64(step.const_value); break;
						case ProjectOp::NUMERIC_SUB_VAR_CONST: res = v - WideIntFromInt64(step.const_value); break;
						case ProjectOp::COPY_VAR: break;
						default: break;
					}
					out.set_wide128(step.out_chunk_slot, row, res);
					out_nulls[row] = 0;
				});
				return;
			}
			out.clear_wide128(step.out_chunk_slot);
			const int64_t *const input = out.int64_columns[step.in_a_chunk_slot];
			int64_t *const output = out.int64_columns[step.out_chunk_slot];
			const bool in_place = (step.out_chunk_slot == step.in_a_chunk_slot);
			if (dense_arith)
			{
				if (step.op == ProjectOp::COPY_VAR)
				{
					PropagateUnaryNulls(out_nulls, in_nulls, count);
					if (!in_place)
						std::memcpy(output, input, count * sizeof(int64_t));
					return;
				}
				const int64_t c = step.const_value;
				const uint64_t fold_in = MaxSignMagnitudeFold(input, count);
				const uint64_t fold_c = FoldInt64SignMagnitude(c);
				const bool safe = (step.op == ProjectOp::NUMERIC_MUL_VAR_CONST)
					? (c == 0 || SignMagnitudeBitsFromFold(fold_in) + SignMagnitudeBitsFromFold(fold_c) <= 62)
					: ((fold_in | fold_c) < (UINT64CONST(1) << 62));
				if (likely(safe))
				{
					PropagateUnaryNulls(out_nulls, in_nulls, count);
					if (!in_place)
					{
						const int64_t *__restrict in_ptr = input;
						int64_t *__restrict out_ptr = output;
						switch (step.op)
						{
							case ProjectOp::NUMERIC_MUL_VAR_CONST:
								for (uint16_t row = 0; row < count; ++row)
									out_ptr[row] = in_ptr[row] * c;
								break;
							case ProjectOp::NUMERIC_ADD_VAR_CONST:
								for (uint16_t row = 0; row < count; ++row)
									out_ptr[row] = in_ptr[row] + c;
								break;
							case ProjectOp::NUMERIC_SUB_VAR_CONST:
								for (uint16_t row = 0; row < count; ++row)
									out_ptr[row] = in_ptr[row] - c;
								break;
							default:
								break;
						}
					}
					else
					{
						switch (step.op)
						{
							case ProjectOp::NUMERIC_MUL_VAR_CONST:
								for (uint16_t row = 0; row < count; ++row)
									output[row] *= c;
								break;
							case ProjectOp::NUMERIC_ADD_VAR_CONST:
								for (uint16_t row = 0; row < count; ++row)
									output[row] += c;
								break;
							case ProjectOp::NUMERIC_SUB_VAR_CONST:
								for (uint16_t row = 0; row < count; ++row)
									output[row] -= c;
								break;
							default:
								break;
						}
					}
					return;
				}
			}
			if (dense_arith && !in_place)
			{
				PropagateUnaryNulls(out_nulls, in_nulls, count);
				if (step.op == ProjectOp::COPY_VAR)
				{
					std::memcpy(output, input, count * sizeof(int64_t));
					return;
				}
				const int64_t *__restrict in_ptr = input;
				int64_t *__restrict out_ptr = output;
				const int64_t c = step.const_value;
				bool overflow = false;
				switch (step.op)
				{
					case ProjectOp::NUMERIC_MUL_VAR_CONST:
						for (uint16_t row = 0; row < count; ++row)
							overflow |= __builtin_mul_overflow(in_ptr[row], c, &out_ptr[row]);
						break;
					case ProjectOp::NUMERIC_ADD_VAR_CONST:
						for (uint16_t row = 0; row < count; ++row)
							overflow |= __builtin_add_overflow(in_ptr[row], c, &out_ptr[row]);
						break;
					case ProjectOp::NUMERIC_SUB_VAR_CONST:
						for (uint16_t row = 0; row < count; ++row)
							overflow |= __builtin_sub_overflow(in_ptr[row], c, &out_ptr[row]);
						break;
					default:
						break;
				}
				if (unlikely(overflow))
				{
					bool active_overflow = dense;
					if (!active_overflow)
					{
						ForEachActiveRow(out, [&](uint16_t row) {
							if (out_nulls[row] == 0)
							{
								int64_t tmp = 0;
								bool ov = false;
								switch (step.op)
								{
									case ProjectOp::NUMERIC_MUL_VAR_CONST: ov = __builtin_mul_overflow(in_ptr[row], c, &tmp); break;
									case ProjectOp::NUMERIC_ADD_VAR_CONST: ov = __builtin_add_overflow(in_ptr[row], c, &tmp); break;
									case ProjectOp::NUMERIC_SUB_VAR_CONST: ov = __builtin_sub_overflow(in_ptr[row], c, &tmp); break;
									default: break;
								}
								active_overflow |= ov;
							}
						});
					}
					if (active_overflow)
					{
						ForEachActiveRow(out, [&](uint16_t row) {
							if (out_nulls[row] == 0)
							{
								NumericWideInt wres = WideIntFromInt64(0);
								switch (step.op)
								{
									case ProjectOp::NUMERIC_MUL_VAR_CONST: wres = WideIntFromInt64(in_ptr[row]) * WideIntFromInt64(c); break;
									case ProjectOp::NUMERIC_ADD_VAR_CONST: wres = WideIntFromInt64(in_ptr[row]) + WideIntFromInt64(c); break;
									case ProjectOp::NUMERIC_SUB_VAR_CONST: wres = WideIntFromInt64(in_ptr[row]) - WideIntFromInt64(c); break;
									default: break;
								}
								StoreWideOrInt64(out, step.out_chunk_slot, row, wres);
							}
						});
					}
				}
				return;
			}
			ForEachActiveRow(out, [&](uint16_t row) {
				if (in_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					return;
				}
				const int64_t v = input[row];
				if (step.op == ProjectOp::COPY_VAR)
				{
					output[row] = v;
					out_nulls[row] = 0;
					return;
				}
				int64_t res = 0;
				bool ov = false;
				switch (step.op)
				{
					case ProjectOp::NUMERIC_MUL_VAR_CONST: ov = __builtin_mul_overflow(v, step.const_value, &res); break;
					case ProjectOp::NUMERIC_ADD_VAR_CONST: ov = __builtin_add_overflow(v, step.const_value, &res); break;
					case ProjectOp::NUMERIC_SUB_VAR_CONST: ov = __builtin_sub_overflow(v, step.const_value, &res); break;
					default: break;
				}
				if (unlikely(ov))
				{
					NumericWideInt wres = WideIntFromInt64(0);
					switch (step.op)
					{
						case ProjectOp::NUMERIC_MUL_VAR_CONST: wres = WideIntFromInt64(v) * WideIntFromInt64(step.const_value); break;
						case ProjectOp::NUMERIC_ADD_VAR_CONST: wres = WideIntFromInt64(v) + WideIntFromInt64(step.const_value); break;
						case ProjectOp::NUMERIC_SUB_VAR_CONST: wres = WideIntFromInt64(v) - WideIntFromInt64(step.const_value); break;
						default: break;
					}
					out.set_wide128(step.out_chunk_slot, row, wres);
				}
				else if (unlikely(out.has_wide128(step.out_chunk_slot)))
					out.set_wide128(step.out_chunk_slot, row, WideIntFromInt64(res));
				else
					output[row] = res;
				out_nulls[row] = 0;
			});
			return;
		}

		case ProjectOp::NUMERIC_SUB_CONST_VAR:
		case ProjectOp::NUMERIC_ADD_CONST_VAR:
		{
			const uint8_t *const in_nulls = out.nulls[step.in_b_chunk_slot];
			if (out.has_wide128(step.in_b_chunk_slot))
			{
				ForEachActiveRow(out, [&](uint16_t row) {
					if (in_nulls[row] != 0)
					{
						out_nulls[row] = 1;
						return;
					}
					const NumericWideInt v = out.get_wide128(step.in_b_chunk_slot, row);
					const NumericWideInt res = (step.op == ProjectOp::NUMERIC_SUB_CONST_VAR)
						? WideIntFromInt64(step.const_value) - v
						: WideIntFromInt64(step.const_value) + v;
					out.set_wide128(step.out_chunk_slot, row, res);
					out_nulls[row] = 0;
				});
				return;
			}
			out.clear_wide128(step.out_chunk_slot);
			const int64_t *const input = out.int64_columns[step.in_b_chunk_slot];
			int64_t *const output = out.int64_columns[step.out_chunk_slot];
			const bool in_place = (step.out_chunk_slot == step.in_b_chunk_slot);
			if (dense_arith)
			{
				const int64_t c = step.const_value;
				const uint64_t fold_in = MaxSignMagnitudeFold(input, count);
				const uint64_t fold_c = FoldInt64SignMagnitude(c);
				if (likely((fold_in | fold_c) < (UINT64CONST(1) << 62)))
				{
					PropagateUnaryNulls(out_nulls, in_nulls, count);
					if (!in_place)
					{
						const int64_t *__restrict in_ptr = input;
						int64_t *__restrict out_ptr = output;
						if (step.op == ProjectOp::NUMERIC_SUB_CONST_VAR)
						{
							for (uint16_t row = 0; row < count; ++row)
								out_ptr[row] = c - in_ptr[row];
						}
						else
						{
							for (uint16_t row = 0; row < count; ++row)
								out_ptr[row] = c + in_ptr[row];
						}
					}
					else if (step.op == ProjectOp::NUMERIC_SUB_CONST_VAR)
					{
						for (uint16_t row = 0; row < count; ++row)
							output[row] = c - output[row];
					}
					else
					{
						for (uint16_t row = 0; row < count; ++row)
							output[row] += c;
					}
					return;
				}
			}
			if (dense_arith && !in_place)
			{
				PropagateUnaryNulls(out_nulls, in_nulls, count);
				const int64_t *__restrict in_ptr = input;
				int64_t *__restrict out_ptr = output;
				const int64_t c = step.const_value;
				bool overflow = false;
				if (step.op == ProjectOp::NUMERIC_SUB_CONST_VAR)
				{
					for (uint16_t row = 0; row < count; ++row)
						overflow |= __builtin_sub_overflow(c, in_ptr[row], &out_ptr[row]);
				}
				else
				{
					for (uint16_t row = 0; row < count; ++row)
						overflow |= __builtin_add_overflow(c, in_ptr[row], &out_ptr[row]);
				}
				if (unlikely(overflow))
				{
					bool active_overflow = dense;
					if (!active_overflow)
					{
						ForEachActiveRow(out, [&](uint16_t row) {
							if (out_nulls[row] == 0)
							{
								int64_t tmp = 0;
								const bool ov = (step.op == ProjectOp::NUMERIC_SUB_CONST_VAR)
									? __builtin_sub_overflow(c, in_ptr[row], &tmp)
									: __builtin_add_overflow(c, in_ptr[row], &tmp);
								active_overflow |= ov;
							}
						});
					}
					if (active_overflow)
					{
						ForEachActiveRow(out, [&](uint16_t row) {
							if (out_nulls[row] == 0)
								StoreWideOrInt64(out, step.out_chunk_slot, row,
									(step.op == ProjectOp::NUMERIC_SUB_CONST_VAR)
										? (WideIntFromInt64(c) - WideIntFromInt64(in_ptr[row]))
										: (WideIntFromInt64(c) + WideIntFromInt64(in_ptr[row])));
						});
					}
				}
				return;
			}
			ForEachActiveRow(out, [&](uint16_t row) {
				if (in_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					return;
				}
				const int64_t v = input[row];
				int64_t res = 0;
				const bool ov = (step.op == ProjectOp::NUMERIC_SUB_CONST_VAR)
					? __builtin_sub_overflow(step.const_value, v, &res)
					: __builtin_add_overflow(step.const_value, v, &res);
				if (unlikely(ov))
					out.set_wide128(step.out_chunk_slot, row,
						(step.op == ProjectOp::NUMERIC_SUB_CONST_VAR)
							? WideIntFromInt64(step.const_value) - WideIntFromInt64(v)
							: WideIntFromInt64(step.const_value) + WideIntFromInt64(v));
				else if (unlikely(out.has_wide128(step.out_chunk_slot)))
					out.set_wide128(step.out_chunk_slot, row, WideIntFromInt64(res));
				else
					output[row] = res;
				out_nulls[row] = 0;
			});
			return;
		}

		case ProjectOp::NUMERIC_DIV_VAR_VAR:
		{
			const uint8_t *const left_nulls = out.nulls[step.in_a_chunk_slot];
			const uint8_t *const right_nulls = out.nulls[step.in_b_chunk_slot];
			if (out.has_wide128(step.in_a_chunk_slot) || out.has_wide128(step.in_b_chunk_slot))
			{
				ForEachActiveRow(out, [&](uint16_t row) {
					if ((left_nulls[row] != 0) || (right_nulls[row] != 0))
					{
						out_nulls[row] = 1;
						return;
					}
					const NumericWideInt denom = out.get_wide128(step.in_b_chunk_slot, row);
					if (denom == WideIntFromInt64(0))
					{
						out_nulls[row] = 1;
						return;
					}
					const NumericWideInt numerator =
						out.get_wide128(step.in_a_chunk_slot, row) * WideIntFromInt64(step.const_value);
					out.set_wide128(step.out_chunk_slot, row, numerator / denom);
					out_nulls[row] = 0;
				});
				return;
			}
			out.clear_wide128(step.out_chunk_slot);
			const int64_t *const left = out.int64_columns[step.in_a_chunk_slot];
			const int64_t *const right = out.int64_columns[step.in_b_chunk_slot];
			ForEachActiveRow(out, [&](uint16_t row) {
				if ((left_nulls[row] != 0) || (right_nulls[row] != 0))
				{
					out_nulls[row] = 1;
					return;
				}
				const int64_t denom = right[row];
				if (denom == 0)
				{
					out_nulls[row] = 1;
					return;
				}
				const NumericWideInt numerator =
					WideIntFromInt64(left[row]) * WideIntFromInt64(step.const_value);
				out.set_wide128(step.out_chunk_slot, row, numerator / WideIntFromInt64(denom));
				out_nulls[row] = 0;
			});
			return;
		}

		case ProjectOp::STRING_PREFIX_LIKE:
		{
			const uint8_t *const in_nulls = out.nulls[step.in_a_chunk_slot];
			const VecStringRef *const input = out.string_columns[step.in_a_chunk_slot];
			int64_t *const output = out.int64_columns[step.out_chunk_slot];
			const uint32_t prefix_len = step.in_b_chunk_slot;
			const char *const rhs = reinterpret_cast<const char *>(&step.const_value);
			const bool use_prefix_only = prefix_len <= sizeof(step.const_value);
			ForEachActiveRow(out, [&](uint16_t row) {
				if (in_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					return;
				}
				const VecStringRef &ref = input[row];
				bool match = ref.len >= prefix_len;
				if (match && prefix_len != 0)
				{
					if (use_prefix_only)
						match = std::memcmp(&ref.prefix, rhs, prefix_len) == 0;
					else
					{
						const char *const lhs = out.get_string_ptr(ref);
						match = lhs != nullptr && std::memcmp(lhs, rhs, prefix_len) == 0;
					}
				}
				output[row] = match ? 1 : 0;
				out_nulls[row] = 0;
			});
			return;
		}

		case ProjectOp::NUMERIC_CASE_VAR_CONST:
		{
			const uint8_t *const cond_nulls = out.nulls[step.in_a_chunk_slot];
			const uint8_t *const value_nulls = out.nulls[step.in_b_chunk_slot];
			const int64_t *const cond = out.int64_columns[step.in_a_chunk_slot];
			if (out.has_wide128(step.in_b_chunk_slot))
			{
				ForEachActiveRow(out, [&](uint16_t row) {
					if (cond_nulls[row] == 0 && cond[row] != 0)
					{
						if (value_nulls[row] != 0)
						{
							out_nulls[row] = 1;
							return;
						}
						out.set_wide128(step.out_chunk_slot, row, out.get_wide128(step.in_b_chunk_slot, row));
					}
					else
						out.set_wide128(step.out_chunk_slot, row, WideIntFromInt64(step.const_value));
					out_nulls[row] = 0;
				});
				return;
			}
			out.clear_wide128(step.out_chunk_slot);
			const int64_t *const value = out.int64_columns[step.in_b_chunk_slot];
			int64_t *const output = out.int64_columns[step.out_chunk_slot];
			if (dense && !ColumnHasNulls(cond_nulls, count) && !ColumnHasNulls(value_nulls, count))
			{
				std::memset(out_nulls, 0, count);
				for (uint16_t row = 0; row < count; ++row)
					output[row] = (cond[row] != 0) ? value[row] : step.const_value;
				return;
			}
			ForEachActiveRow(out, [&](uint16_t row) {
				if (cond_nulls[row] == 0 && cond[row] != 0)
				{
					if (value_nulls[row] != 0)
					{
						out_nulls[row] = 1;
						return;
					}
					output[row] = value[row];
				}
				else
					output[row] = step.const_value;
				out_nulls[row] = 0;
			});
			return;
		}

		case ProjectOp::EXTRACT_YEAR_FROM_DATE:
		{
			const uint8_t *const in_nulls = out.nulls[step.in_a_chunk_slot];
			const int32_t *const input = out.int32_columns[step.in_a_chunk_slot];
			int64_t *const output = out.int64_columns[step.out_chunk_slot];
			ForEachActiveRow(out, [&](uint16_t row) {
				if (in_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					return;
				}
				int year = 0, month = 0, day = 0;
				j2date(static_cast<int>(input[row]) + POSTGRES_EPOCH_JDATE, &year, &month, &day);
				output[row] = year;
				out_nulls[row] = 0;
			});
			return;
		}

		case ProjectOp::STRING_EQ_VAR_CONST:
		case ProjectOp::STRING_NE_VAR_CONST:
		{
			const uint8_t *const in_nulls = out.nulls[step.in_a_chunk_slot];
			const VecStringRef *const input = out.string_columns[step.in_a_chunk_slot];
			int64_t *const output = out.int64_columns[step.out_chunk_slot];
			const bool bpchar_semantics = (step.in_b_chunk_slot & 0x80) != 0;
			const uint32_t rhs_len = static_cast<uint32_t>(step.in_b_chunk_slot & 0x7f);
			const char *const rhs = reinterpret_cast<const char *>(&step.const_value);
			ForEachActiveRow(out, [&](uint16_t row) {
				if (in_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					return;
				}
				const VecStringRef &ref = input[row];
				const char *lhs = out.get_string_ptr(ref);
				bool eq = false;
				if (lhs != nullptr)
				{
					if (bpchar_semantics)
					{
						const uint32_t lhs_len = TrimBpcharLength(lhs, ref.len);
						const uint32_t trimmed_rhs_len = TrimBpcharLength(rhs, rhs_len);
						eq = lhs_len == trimmed_rhs_len &&
							(lhs_len == 0 || std::memcmp(lhs, rhs, lhs_len) == 0);
					}
					else
						eq = ref.len == rhs_len && (rhs_len == 0 || std::memcmp(lhs, rhs, rhs_len) == 0);
				}
				output[row] = (step.op == ProjectOp::STRING_EQ_VAR_CONST ? eq : !eq) ? 1 : 0;
				out_nulls[row] = 0;
			});
			return;
		}

		case ProjectOp::STRING_PREFIX_SLICE:
		{
			const uint8_t *const in_nulls = out.nulls[step.in_a_chunk_slot];
			const VecStringRef *const input = out.string_columns[step.in_a_chunk_slot];
			VecStringRef *const output = out.string_columns[step.out_chunk_slot];
			const uint32_t prefix_len = step.in_b_chunk_slot;
			ForEachActiveRow(out, [&](uint16_t row) {
				if (in_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					return;
				}
				const VecStringRef &ref = input[row];
				const char *ptr = out.get_string_ptr(ref);
				if (ptr == nullptr && ref.len != 0)
				{
					out_nulls[row] = 1;
					return;
				}
				output[row] = out.store_string_bytes(ptr, std::min<uint32_t>(ref.len, prefix_len));
				out_nulls[row] = 0;
			});
			return;
		}

		case ProjectOp::NUMERIC_CASE_ELSE_VAR:
		{
			const uint8_t else_slot = static_cast<uint8_t>(step.const_value);
			const uint8_t *const cond_nulls = out.nulls[step.in_a_chunk_slot];
			const uint8_t *const then_nulls = out.nulls[step.in_b_chunk_slot];
			const uint8_t *const else_nulls = out.nulls[else_slot];
			const int64_t *const cond = out.int64_columns[step.in_a_chunk_slot];
			if (out.has_wide128(step.in_b_chunk_slot) || out.has_wide128(else_slot))
			{
				ForEachActiveRow(out, [&](uint16_t row) {
					const bool take_then = cond_nulls[row] == 0 && cond[row] != 0;
					const uint8_t src_slot = take_then ? step.in_b_chunk_slot : else_slot;
					const uint8_t *src_nulls = take_then ? then_nulls : else_nulls;
					if (src_nulls[row] != 0)
					{
						out_nulls[row] = 1;
						return;
					}
					out.set_wide128(step.out_chunk_slot, row, out.get_wide128(src_slot, row));
					out_nulls[row] = 0;
				});
				return;
			}
			out.clear_wide128(step.out_chunk_slot);
			const int64_t *const then_vals = out.int64_columns[step.in_b_chunk_slot];
			const int64_t *const else_vals = out.int64_columns[else_slot];
			int64_t *const output = out.int64_columns[step.out_chunk_slot];
			ForEachActiveRow(out, [&](uint16_t row) {
				const bool take_then = cond_nulls[row] == 0 && cond[row] != 0;
				const uint8_t *src_nulls = take_then ? then_nulls : else_nulls;
				const int64_t *src_vals = take_then ? then_vals : else_vals;
				if (src_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					return;
				}
				output[row] = src_vals[row];
				out_nulls[row] = 0;
			});
			return;
		}

		case ProjectOp::BOOL_AND_VAR_VAR:
		case ProjectOp::BOOL_OR_VAR_VAR:
		{
			const uint8_t *const left_nulls = out.nulls[step.in_a_chunk_slot];
			const uint8_t *const right_nulls = out.nulls[step.in_b_chunk_slot];
			const int64_t *const left = out.int64_columns[step.in_a_chunk_slot];
			const int64_t *const right = out.int64_columns[step.in_b_chunk_slot];
			int64_t *const output = out.int64_columns[step.out_chunk_slot];
			out.clear_wide128(step.out_chunk_slot);
			const bool is_and = (step.op == ProjectOp::BOOL_AND_VAR_VAR);
			ForEachActiveRow(out, [&](uint16_t row) {
				const bool ln = (left_nulls[row] != 0);
				const bool rn = (right_nulls[row] != 0);
				if (is_and)
				{
					if ((!ln && left[row] == 0) || (!rn && right[row] == 0))
					{
						output[row] = 0;
						out_nulls[row] = 0;
					}
					else if (ln || rn)
						out_nulls[row] = 1;
					else
					{
						output[row] = 1;
						out_nulls[row] = 0;
					}
				}
				else
				{
					if ((!ln && left[row] != 0) || (!rn && right[row] != 0))
					{
						output[row] = 1;
						out_nulls[row] = 0;
					}
					else if (ln || rn)
						out_nulls[row] = 1;
					else
					{
						output[row] = 0;
						out_nulls[row] = 0;
					}
				}
			});
			return;
		}

		case ProjectOp::BOOL_NOT_VAR:
		{
			const uint8_t *const in_nulls = out.nulls[step.in_a_chunk_slot];
			const int64_t *const input = out.int64_columns[step.in_a_chunk_slot];
			int64_t *const output = out.int64_columns[step.out_chunk_slot];
			out.clear_wide128(step.out_chunk_slot);
			if (dense)
			{
				PropagateUnaryNulls(out_nulls, in_nulls, count);
				for (uint16_t row = 0; row < count; ++row)
					output[row] = (input[row] == 0) ? 1 : 0;
				return;
			}
			ForEachActiveRow(out, [&](uint16_t row) {
				if (in_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					return;
				}
				output[row] = (input[row] == 0) ? 1 : 0;
				out_nulls[row] = 0;
			});
			return;
		}

		case ProjectOp::INT32_TO_INT64_VAR:
		{
			const uint8_t *const in_nulls = out.nulls[step.in_a_chunk_slot];
			const int32_t *const input = out.int32_columns[step.in_a_chunk_slot];
			int64_t *const output = out.int64_columns[step.out_chunk_slot];
			out.clear_wide128(step.out_chunk_slot);
			if (dense)
			{
				PropagateUnaryNulls(out_nulls, in_nulls, count);
				const int32_t *__restrict in_ptr = input;
				int64_t *__restrict out_ptr = output;
				for (uint16_t row = 0; row < count; ++row)
					out_ptr[row] = static_cast<int64_t>(in_ptr[row]);
				return;
			}
			ForEachActiveRow(out, [&](uint16_t row) {
				if (in_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					return;
				}
				output[row] = input[row];
				out_nulls[row] = 0;
			});
			return;
		}

		case ProjectOp::INT64_LT_VAR_CONST:
		case ProjectOp::INT64_LE_VAR_CONST:
		case ProjectOp::INT64_EQ_VAR_CONST:
		case ProjectOp::INT64_GE_VAR_CONST:
		case ProjectOp::INT64_GT_VAR_CONST:
		case ProjectOp::INT64_NE_VAR_CONST:
		{
			const uint8_t *const in_nulls = out.nulls[step.in_a_chunk_slot];
			int64_t *const output = out.int64_columns[step.out_chunk_slot];
			const bool has_wide = out.has_wide128(step.in_a_chunk_slot);
			const int64_t *const input = out.int64_columns[step.in_a_chunk_slot];
			if (step.out_chunk_slot != step.in_a_chunk_slot)
				out.clear_wide128(step.out_chunk_slot);
			if (dense && !has_wide)
			{
				PropagateUnaryNulls(out_nulls, in_nulls, count);
				const int64_t rhs = step.const_value;
				switch (step.op)
				{
					case ProjectOp::INT64_LT_VAR_CONST:
						for (uint16_t r = 0; r < count; ++r) output[r] = (input[r] < rhs) ? 1 : 0;
						break;
					case ProjectOp::INT64_LE_VAR_CONST:
						for (uint16_t r = 0; r < count; ++r) output[r] = (input[r] <= rhs) ? 1 : 0;
						break;
					case ProjectOp::INT64_EQ_VAR_CONST:
						for (uint16_t r = 0; r < count; ++r) output[r] = (input[r] == rhs) ? 1 : 0;
						break;
					case ProjectOp::INT64_GE_VAR_CONST:
						for (uint16_t r = 0; r < count; ++r) output[r] = (input[r] >= rhs) ? 1 : 0;
						break;
					case ProjectOp::INT64_GT_VAR_CONST:
						for (uint16_t r = 0; r < count; ++r) output[r] = (input[r] > rhs) ? 1 : 0;
						break;
					case ProjectOp::INT64_NE_VAR_CONST:
						for (uint16_t r = 0; r < count; ++r) output[r] = (input[r] != rhs) ? 1 : 0;
						break;
					default:
						break;
				}
				return;
			}
			const NumericWideInt rhs_wide = WideIntFromInt64(step.const_value);
			ForEachActiveRow(out, [&](uint16_t row) {
				if (in_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					return;
				}
				if (has_wide)
				{
					const NumericWideInt value = out.get_wide128(step.in_a_chunk_slot, row);
					switch (step.op)
					{
						case ProjectOp::INT64_LT_VAR_CONST: output[row] = value < rhs_wide; break;
						case ProjectOp::INT64_LE_VAR_CONST: output[row] = value <= rhs_wide; break;
						case ProjectOp::INT64_EQ_VAR_CONST: output[row] = value == rhs_wide; break;
						case ProjectOp::INT64_GE_VAR_CONST: output[row] = value >= rhs_wide; break;
						case ProjectOp::INT64_GT_VAR_CONST: output[row] = value > rhs_wide; break;
						case ProjectOp::INT64_NE_VAR_CONST: output[row] = value != rhs_wide; break;
						default: break;
					}
				}
				else
				{
					const int64_t value = input[row];
					switch (step.op)
					{
						case ProjectOp::INT64_LT_VAR_CONST: output[row] = value < step.const_value; break;
						case ProjectOp::INT64_LE_VAR_CONST: output[row] = value <= step.const_value; break;
						case ProjectOp::INT64_EQ_VAR_CONST: output[row] = value == step.const_value; break;
						case ProjectOp::INT64_GE_VAR_CONST: output[row] = value >= step.const_value; break;
						case ProjectOp::INT64_GT_VAR_CONST: output[row] = value > step.const_value; break;
						case ProjectOp::INT64_NE_VAR_CONST: output[row] = value != step.const_value; break;
						default: break;
					}
				}
				out_nulls[row] = 0;
			});
			if (step.out_chunk_slot == step.in_a_chunk_slot)
				out.clear_wide128(step.out_chunk_slot);
			return;
		}

		case ProjectOp::EXTRACT_MINUTE_FROM_TIMESTAMP:
		{
			const uint8_t *const in_nulls = out.nulls[step.in_a_chunk_slot];
			const int64_t *const input = out.int64_columns[step.in_a_chunk_slot];
			int64_t *const output = out.int64_columns[step.out_chunk_slot];
			out.clear_wide128(step.out_chunk_slot);
			ForEachActiveRow(out, [&](uint16_t row) {
				if (in_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					return;
				}
				int64_t rem = input[row] % INT64CONST(3600000000);
				if (rem < 0)
					rem += INT64CONST(3600000000);
				output[row] = rem / INT64CONST(60000000);
				out_nulls[row] = 0;
			});
			return;
		}

		case ProjectOp::DATE_TRUNC_MINUTE_TIMESTAMP:
		{
			const uint8_t *const in_nulls = out.nulls[step.in_a_chunk_slot];
			const int64_t *const input = out.int64_columns[step.in_a_chunk_slot];
			int64_t *const output = out.int64_columns[step.out_chunk_slot];
			out.clear_wide128(step.out_chunk_slot);
			ForEachActiveRow(out, [&](uint16_t row) {
				if (in_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					return;
				}
				int64_t ts = input[row];
				int64_t rem = ts % INT64CONST(60000000);
				if (rem < 0)
					rem += INT64CONST(60000000);
				output[row] = ts - rem;
				out_nulls[row] = 0;
			});
			return;
		}

		case ProjectOp::STRING_LENGTH:
		{
			const uint8_t *const in_nulls = out.nulls[step.in_a_chunk_slot];
			const VecStringRef *const input = out.string_columns[step.in_a_chunk_slot];
			int64_t *const output = out.int64_columns[step.out_chunk_slot];
			out.clear_wide128(step.out_chunk_slot);
			ForEachActiveRow(out, [&](uint16_t row) {
				if (in_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					return;
				}
				const VecStringRef &ref = input[row];
				if (ref.len == 0)
				{
					output[row] = 0;
					out_nulls[row] = 0;
					return;
				}
				const char *ptr = out.get_string_ptr(ref);
				if (ptr == nullptr)
				{
					out_nulls[row] = 1;
					return;
				}
				bool ascii = true;
				for (uint32_t b = 0; b < ref.len; ++b)
				{
					if (static_cast<unsigned char>(ptr[b]) >= 0x80u)
					{
						ascii = false;
						break;
					}
				}
				output[row] = ascii ? static_cast<int64_t>(ref.len)
					: static_cast<int64_t>(pg_mbstrlen_with_len(ptr, static_cast<int>(ref.len)));
				out_nulls[row] = 0;
			});
			return;
		}

		case ProjectOp::STRING_REGEXP_REPLACE:
		{
			const uint8_t *const in_nulls = out.nulls[step.in_a_chunk_slot];
			const VecStringRef *const input = out.string_columns[step.in_a_chunk_slot];
			VecStringRef *const output = out.string_columns[step.out_chunk_slot];
			const uint64_t packed = static_cast<uint64_t>(step.const_value);
			const uint32_t pat_off = static_cast<uint32_t>(packed & 0xFFFFu);
			const uint32_t pat_len = static_cast<uint32_t>((packed >> 16) & 0xFFFFu);
			const uint32_t repl_off = static_cast<uint32_t>((packed >> 32) & 0xFFFFu);
			const uint32_t repl_len = static_cast<uint32_t>((packed >> 48) & 0xFFFFu);
			if (pat_off + pat_len > string_consts.size() || repl_off + repl_len > string_consts.size())
				elog(ERROR, "pg_yaap: STRING_REGEXP_REPLACE string_consts out of bounds");
			if (op_state.scratch_mcxt == nullptr)
				op_state.scratch_mcxt = AllocSetContextCreate(
					CurrentMemoryContext, "pg_yaap_proj_regex", ALLOCSET_SMALL_SIZES);
			MemoryContext old_mcxt = MemoryContextSwitchTo(op_state.scratch_mcxt);
			PG_TRY();
			{
				text *pat_text = cstring_to_text_with_len(string_consts.data() + pat_off, pat_len);
				text *repl_text = cstring_to_text_with_len(string_consts.data() + repl_off, repl_len);
				ForEachActiveRow(out, [&](uint16_t row) {
					if (in_nulls[row] != 0)
					{
						out_nulls[row] = 1;
						return;
					}
					const VecStringRef &ref = input[row];
					const char *ptr = out.get_string_ptr(ref);
					if (ptr == nullptr && ref.len != 0)
					{
						out_nulls[row] = 1;
						return;
					}
					text *src_text = cstring_to_text_with_len(ptr != nullptr ? ptr : "", ref.len);
					Datum res_datum = DirectFunctionCall3Coll(
						textregexreplace_noopt,
						DEFAULT_COLLATION_OID,
						PointerGetDatum(src_text),
						PointerGetDatum(pat_text),
						PointerGetDatum(repl_text));
					text *res_text = DatumGetTextPP(res_datum);
					const char *res_ptr = VARDATA_ANY(res_text);
					const uint32_t res_len = static_cast<uint32_t>(VARSIZE_ANY_EXHDR(res_text));
					MemoryContextSwitchTo(old_mcxt);
					output[row] = out.store_string_bytes(res_ptr, res_len);
					out_nulls[row] = 0;
					MemoryContextSwitchTo(op_state.scratch_mcxt);
				});
			}
			PG_CATCH();
			{
				MemoryContextSwitchTo(old_mcxt);
				MemoryContextReset(op_state.scratch_mcxt);
				PG_RE_THROW();
			}
			PG_END_TRY();
			MemoryContextSwitchTo(old_mcxt);
			MemoryContextReset(op_state.scratch_mcxt);
			return;
		}

		case ProjectOp::STRING_CASE_VAR_CONST:
		{
			const uint8_t *const cond_nulls = out.nulls[step.in_a_chunk_slot];
			const uint8_t *const then_nulls = out.nulls[step.in_b_chunk_slot];
			const int64_t *const cond = out.int64_columns[step.in_a_chunk_slot];
			const VecStringRef *const then_vals = out.string_columns[step.in_b_chunk_slot];
			VecStringRef *const output = out.string_columns[step.out_chunk_slot];
			const uint64_t packed = static_cast<uint64_t>(step.const_value);
			const uint32_t else_off = static_cast<uint32_t>(packed & 0xFFFFFFFFu);
			const uint32_t else_len = static_cast<uint32_t>(packed >> 32);
			if (else_len > 0 && else_off + else_len > string_consts.size())
				elog(ERROR, "pg_yaap: STRING_CASE_VAR_CONST string_consts out of bounds");
			const char *else_ptr = else_len > 0 ? (string_consts.data() + else_off) : "";
			/* Store constant ELSE string once per chunk instead of per-row! */
			const VecStringRef else_ref = (else_len == 0)
				? VecStringRef{0, 0, 0}
				: out.store_string_bytes(else_ptr, else_len);
			ForEachActiveRow(out, [&](uint16_t row) {
				if (cond_nulls[row] == 0 && cond[row] != 0)
				{
					if (then_nulls[row] != 0)
					{
						out_nulls[row] = 1;
						return;
					}
					output[row] = then_vals[row];
				}
				else
				{
					output[row] = else_ref;
				}
				out_nulls[row] = 0;
			});
			return;
		}

		case ProjectOp::STRING_CASE_ELSE_VAR:
		{
			const uint8_t *const cond_nulls = out.nulls[step.in_a_chunk_slot];
			const uint8_t *const then_nulls = out.nulls[step.in_b_chunk_slot];
			const uint8_t else_slot = static_cast<uint8_t>(step.const_value);
			const uint8_t *const else_nulls = out.nulls[else_slot];
			const int64_t *const cond = out.int64_columns[step.in_a_chunk_slot];
			const VecStringRef *const then_vals = out.string_columns[step.in_b_chunk_slot];
			const VecStringRef *const else_vals = out.string_columns[else_slot];
			VecStringRef *const output = out.string_columns[step.out_chunk_slot];
			ForEachActiveRow(out, [&](uint16_t row) {
				const bool take_then = cond_nulls[row] == 0 && cond[row] != 0;
				const uint8_t *src_nulls = take_then ? then_nulls : else_nulls;
				const VecStringRef *src_vals = take_then ? then_vals : else_vals;
				if (src_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					return;
				}
				output[row] = src_vals[row];
				out_nulls[row] = 0;
			});
			return;
		}

		case ProjectOp::STRING_LIKE_PATTERN:
		{
			const uint8_t *const in_nulls = out.nulls[step.in_a_chunk_slot];
			const VecStringRef *const input = out.string_columns[step.in_a_chunk_slot];
			int64_t *const output = out.int64_columns[step.out_chunk_slot];
			out.clear_wide128(step.out_chunk_slot);
			const bool negate = (step.in_b_chunk_slot & 0x01) != 0;
			const bool case_insensitive = (step.in_b_chunk_slot & 0x02) != 0;
			const uint64_t packed = static_cast<uint64_t>(step.const_value);
			const uint32_t pat_off = static_cast<uint32_t>(packed & 0xFFFFFFFFu);
			const uint32_t pat_len = static_cast<uint32_t>(packed >> 32);
			if (pat_len > 0 && pat_off + pat_len > string_consts.size())
				elog(ERROR, "pg_yaap: STRING_LIKE_PATTERN string_consts out of bounds");
			const char *const pat = pat_len > 0 ? (string_consts.data() + pat_off) : "";
			ForEachActiveRow(out, [&](uint16_t row) {
				if (in_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					return;
				}
				const VecStringRef &ref = input[row];
				const char *const lhs = out.get_string_ptr(ref);
				if (lhs == nullptr && ref.len != 0)
				{
					out_nulls[row] = 1;
					return;
				}
				const bool match = MatchSqlLikePattern(lhs != nullptr ? lhs : "", ref.len, pat, pat_len, case_insensitive);
				output[row] = (negate ? !match : match) ? 1 : 0;
				out_nulls[row] = 0;
			});
			return;
		}

		case ProjectOp::STRING_EQ_VAR_VAR:
		case ProjectOp::STRING_NE_VAR_VAR:
		{
			const uint8_t *const l_nulls = out.nulls[step.in_a_chunk_slot];
			const uint8_t *const r_nulls = out.nulls[step.in_b_chunk_slot];
			const VecStringRef *const lhs_col = out.string_columns[step.in_a_chunk_slot];
			const VecStringRef *const rhs_col = out.string_columns[step.in_b_chunk_slot];
			int64_t *const output = out.int64_columns[step.out_chunk_slot];
			out.clear_wide128(step.out_chunk_slot);
			const bool bpchar_semantics = (step.const_value & 1) != 0;
			ForEachActiveRow(out, [&](uint16_t row) {
				if (l_nulls[row] != 0 || r_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					return;
				}
				const VecStringRef &lref = lhs_col[row];
				const VecStringRef &rref = rhs_col[row];
				const char *lptr = out.get_string_ptr(lref);
				const char *rptr = out.get_string_ptr(rref);
				bool eq = false;
				if ((lptr != nullptr || lref.len == 0) && (rptr != nullptr || rref.len == 0))
				{
					const uint32_t llen = bpchar_semantics ? TrimBpcharLength(lptr != nullptr ? lptr : "", lref.len) : lref.len;
					const uint32_t rlen = bpchar_semantics ? TrimBpcharLength(rptr != nullptr ? rptr : "", rref.len) : rref.len;
					eq = (llen == rlen) && (llen == 0 || std::memcmp(lptr, rptr, llen) == 0);
				}
				output[row] = (step.op == ProjectOp::STRING_EQ_VAR_VAR ? eq : !eq) ? 1 : 0;
				out_nulls[row] = 0;
			});
			return;
		}

		case ProjectOp::STRING_EQ_VAR_POOL_CONST:
		case ProjectOp::STRING_NE_VAR_POOL_CONST:
		{
			const uint8_t *const in_nulls = out.nulls[step.in_a_chunk_slot];
			const VecStringRef *const input = out.string_columns[step.in_a_chunk_slot];
			int64_t *const output = out.int64_columns[step.out_chunk_slot];
			out.clear_wide128(step.out_chunk_slot);
			const bool bpchar_semantics = (step.in_b_chunk_slot & 0x80) != 0;
			const uint64_t packed = static_cast<uint64_t>(step.const_value);
			const uint32_t off = static_cast<uint32_t>(packed & 0xFFFFFFFFu);
			const uint32_t rhs_len = static_cast<uint32_t>(packed >> 32);
			if (rhs_len > 0 && off + rhs_len > string_consts.size())
				elog(ERROR, "pg_yaap: STRING_EQ_VAR_POOL_CONST string_consts out of bounds");
			const char *const rhs = rhs_len > 0 ? (string_consts.data() + off) : "";
			const uint32_t cmp_rhs_len = bpchar_semantics ? TrimBpcharLength(rhs, rhs_len) : rhs_len;
			ForEachActiveRow(out, [&](uint16_t row) {
				if (in_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					return;
				}
				const VecStringRef &ref = input[row];
				const char *lhs = out.get_string_ptr(ref);
				bool eq = false;
				if (lhs != nullptr || ref.len == 0)
				{
					const uint32_t lhs_len = bpchar_semantics ? TrimBpcharLength(lhs != nullptr ? lhs : "", ref.len) : ref.len;
					eq = (lhs_len == cmp_rhs_len) && (lhs_len == 0 || std::memcmp(lhs, rhs, lhs_len) == 0);
				}
				output[row] = (step.op == ProjectOp::STRING_EQ_VAR_POOL_CONST ? eq : !eq) ? 1 : 0;
				out_nulls[row] = 0;
			});
			return;
		}

		case ProjectOp::INT64_LT_VAR_VAR:
		case ProjectOp::INT64_LE_VAR_VAR:
		case ProjectOp::INT64_EQ_VAR_VAR:
		case ProjectOp::INT64_GE_VAR_VAR:
		case ProjectOp::INT64_GT_VAR_VAR:
		case ProjectOp::INT64_NE_VAR_VAR:
		{
			const uint8_t *const l_nulls = out.nulls[step.in_a_chunk_slot];
			const uint8_t *const r_nulls = out.nulls[step.in_b_chunk_slot];
			int64_t *const output = out.int64_columns[step.out_chunk_slot];
			const bool has_wide = out.has_wide128(step.in_a_chunk_slot) || out.has_wide128(step.in_b_chunk_slot);
			const int64_t *const lhs = out.int64_columns[step.in_a_chunk_slot];
			const int64_t *const rhs = out.int64_columns[step.in_b_chunk_slot];
			if (step.out_chunk_slot != step.in_a_chunk_slot && step.out_chunk_slot != step.in_b_chunk_slot)
				out.clear_wide128(step.out_chunk_slot);
			if (dense && !has_wide)
			{
				bool any_null = false;
				PropagateBinaryNulls(out_nulls, l_nulls, r_nulls, count, any_null);
				(void) any_null;
				switch (step.op)
				{
					case ProjectOp::INT64_LT_VAR_VAR:
						for (uint16_t r = 0; r < count; ++r) output[r] = (lhs[r] < rhs[r]) ? 1 : 0;
						break;
					case ProjectOp::INT64_LE_VAR_VAR:
						for (uint16_t r = 0; r < count; ++r) output[r] = (lhs[r] <= rhs[r]) ? 1 : 0;
						break;
					case ProjectOp::INT64_EQ_VAR_VAR:
						for (uint16_t r = 0; r < count; ++r) output[r] = (lhs[r] == rhs[r]) ? 1 : 0;
						break;
					case ProjectOp::INT64_GE_VAR_VAR:
						for (uint16_t r = 0; r < count; ++r) output[r] = (lhs[r] >= rhs[r]) ? 1 : 0;
						break;
					case ProjectOp::INT64_GT_VAR_VAR:
						for (uint16_t r = 0; r < count; ++r) output[r] = (lhs[r] > rhs[r]) ? 1 : 0;
						break;
					case ProjectOp::INT64_NE_VAR_VAR:
						for (uint16_t r = 0; r < count; ++r) output[r] = (lhs[r] != rhs[r]) ? 1 : 0;
						break;
					default:
						break;
				}
				return;
			}
			ForEachActiveRow(out, [&](uint16_t row) {
				if (l_nulls[row] != 0 || r_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					return;
				}
				if (has_wide)
				{
					const NumericWideInt l = out.get_wide128(step.in_a_chunk_slot, row);
					const NumericWideInt r = out.get_wide128(step.in_b_chunk_slot, row);
					switch (step.op)
					{
						case ProjectOp::INT64_LT_VAR_VAR: output[row] = l < r; break;
						case ProjectOp::INT64_LE_VAR_VAR: output[row] = l <= r; break;
						case ProjectOp::INT64_EQ_VAR_VAR: output[row] = l == r; break;
						case ProjectOp::INT64_GE_VAR_VAR: output[row] = l >= r; break;
						case ProjectOp::INT64_GT_VAR_VAR: output[row] = l > r; break;
						case ProjectOp::INT64_NE_VAR_VAR: output[row] = l != r; break;
						default: break;
					}
				}
				else
				{
					const int64_t l = lhs[row];
					const int64_t r = rhs[row];
					switch (step.op)
					{
						case ProjectOp::INT64_LT_VAR_VAR: output[row] = l < r; break;
						case ProjectOp::INT64_LE_VAR_VAR: output[row] = l <= r; break;
						case ProjectOp::INT64_EQ_VAR_VAR: output[row] = l == r; break;
						case ProjectOp::INT64_GE_VAR_VAR: output[row] = l >= r; break;
						case ProjectOp::INT64_GT_VAR_VAR: output[row] = l > r; break;
						case ProjectOp::INT64_NE_VAR_VAR: output[row] = l != r; break;
						default: break;
					}
				}
				out_nulls[row] = 0;
			});
			if (step.out_chunk_slot == step.in_a_chunk_slot || step.out_chunk_slot == step.in_b_chunk_slot)
				out.clear_wide128(step.out_chunk_slot);
			return;
		}

		case ProjectOp::EXTRACT_FIELD_FROM_TIMESTAMP:
		{
			const uint8_t *const in_nulls = out.nulls[step.in_a_chunk_slot];
			const int64_t *const input = out.int64_columns[step.in_a_chunk_slot];
			int64_t *const output = out.int64_columns[step.out_chunk_slot];
			out.clear_wide128(step.out_chunk_slot);
			const uint8_t field_code = step.in_b_chunk_slot;
			ForEachActiveRow(out, [&](uint16_t row) {
				if (in_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					return;
				}
				output[row] = ExtractTimestampField(input[row], field_code);
				out_nulls[row] = 0;
			});
			return;
		}

		case ProjectOp::EXTRACT_FIELD_FROM_DATE:
		{
			const uint8_t *const in_nulls = out.nulls[step.in_a_chunk_slot];
			const bool from_int64 = (step.const_value == 1);
			const int32_t *const input32 = from_int64 ? nullptr : out.int32_columns[step.in_a_chunk_slot];
			const int64_t *const input64 = from_int64 ? out.int64_columns[step.in_a_chunk_slot] : nullptr;
			int64_t *const output = out.int64_columns[step.out_chunk_slot];
			out.clear_wide128(step.out_chunk_slot);
			const uint8_t field_code = step.in_b_chunk_slot;
			ForEachActiveRow(out, [&](uint16_t row) {
				if (in_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					return;
				}
				const int32_t d = from_int64 ? static_cast<int32_t>(input64[row]) : input32[row];
				output[row] = ExtractDateField(d, field_code);
				out_nulls[row] = 0;
			});
			return;
		}

		case ProjectOp::DATE_TRUNC_TIMESTAMP:
		{
			const uint8_t *const in_nulls = out.nulls[step.in_a_chunk_slot];
			const int64_t *const input = out.int64_columns[step.in_a_chunk_slot];
			int64_t *const output = out.int64_columns[step.out_chunk_slot];
			out.clear_wide128(step.out_chunk_slot);
			const uint8_t unit_code = step.in_b_chunk_slot;
			int64_t unit_us = 0;
			switch (unit_code)
			{
				case 0: unit_us = INT64CONST(1000000); break;
				case 1: unit_us = INT64CONST(60000000); break;
				case 2: unit_us = INT64CONST(3600000000); break;
				case 3: unit_us = INT64CONST(86400000000); break;
				default: unit_us = 0; break;
			}
			ForEachActiveRow(out, [&](uint16_t row) {
				if (in_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					return;
				}
				const int64_t ts = input[row];
				if (unit_us > 0)
				{
					int64_t rem = ts % unit_us;
					if (rem < 0)
						rem += unit_us;
					output[row] = ts - rem;
				}
				else if (unit_code == 6)
				{
					/* ISO week: PostgreSQL epoch 2000-01-01 was Saturday (offset 5 from Monday). */
					int64_t days = ts / INT64CONST(86400000000);
					if (ts < 0 && (ts % INT64CONST(86400000000)) != 0)
						--days;
					int64_t dow = (days + 5) % 7;
					if (dow < 0)
						dow += 7;
					output[row] = (days - dow) * INT64CONST(86400000000);
				}
				else
				{
					int64_t days = ts / INT64CONST(86400000000);
					if (ts < 0 && (ts % INT64CONST(86400000000)) != 0)
						--days;
					int year = 0, month = 0, day = 0;
					j2date(static_cast<int>(days) + POSTGRES_EPOCH_JDATE, &year, &month, &day);
					const int trunc_month = (unit_code == 5) ? 1 : month;
					const int64_t trunc_days = static_cast<int64_t>(date2j(year, trunc_month, 1) - POSTGRES_EPOCH_JDATE);
					output[row] = trunc_days * INT64CONST(86400000000);
				}
				out_nulls[row] = 0;
			});
			return;
		}

		case ProjectOp::NUMERIC_ROUND:
		{
			const uint8_t *const in_nulls = out.nulls[step.in_a_chunk_slot];
			const int input_scale = static_cast<int>(step.in_b_chunk_slot);
			const int target_digits = static_cast<int>(step.const_value);
			out.clear_wide128(step.out_chunk_slot);
			ForEachActiveRow(out, [&](uint16_t row) {
				if (in_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					return;
				}
				const NumericWideInt v = out.get_wide128(step.in_a_chunk_slot, row);
				NumericWideInt res = v;
				if (target_digits >= input_scale)
				{
					res = v * Pow10WideInt(target_digits - input_scale);
				}
				else if (target_digits >= 0)
				{
					const NumericWideInt div = Pow10WideInt(input_scale - target_digits);
					const NumericWideInt half = div / WideIntFromInt64(2);
					res = (v >= WideIntFromInt64(0))
						? ((v + half) / div)
						: -((-v + half) / div);
				}
				else
				{
					const int neg_digits = -target_digits;
					const NumericWideInt div = Pow10WideInt(input_scale + neg_digits);
					const NumericWideInt half = div / WideIntFromInt64(2);
					const NumericWideInt q = (v >= WideIntFromInt64(0))
						? ((v + half) / div)
						: -((-v + half) / div);
					res = q * Pow10WideInt(neg_digits);
				}
				StoreWideOrInt64(out, step.out_chunk_slot, row, res);
				out_nulls[row] = 0;
			});
			return;
		}

		case ProjectOp::NUMERIC_FLOOR:
		case ProjectOp::NUMERIC_CEIL:
		{
			const uint8_t *const in_nulls = out.nulls[step.in_a_chunk_slot];
			const int input_scale = static_cast<int>(step.in_b_chunk_slot);
			const NumericWideInt div = Pow10WideInt(input_scale);
			const bool is_floor = (step.op == ProjectOp::NUMERIC_FLOOR);
			out.clear_wide128(step.out_chunk_slot);
			ForEachActiveRow(out, [&](uint16_t row) {
				if (in_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					return;
				}
				const NumericWideInt v = out.get_wide128(step.in_a_chunk_slot, row);
				NumericWideInt q = (input_scale == 0) ? v : (v / div);
				if (input_scale > 0)
				{
					const NumericWideInt r = v % div;
					if (is_floor && r < WideIntFromInt64(0))
						q = q - WideIntFromInt64(1);
					else if (!is_floor && r > WideIntFromInt64(0))
						q = q + WideIntFromInt64(1);
				}
				StoreWideOrInt64(out, step.out_chunk_slot, row, q);
				out_nulls[row] = 0;
			});
			return;
		}

		case ProjectOp::NUMERIC_ABS:
		{
			const uint8_t *const in_nulls = out.nulls[step.in_a_chunk_slot];
			out.clear_wide128(step.out_chunk_slot);
			ForEachActiveRow(out, [&](uint16_t row) {
				if (in_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					return;
				}
				const NumericWideInt v = out.get_wide128(step.in_a_chunk_slot, row);
				StoreWideOrInt64(out, step.out_chunk_slot, row, v < WideIntFromInt64(0) ? -v : v);
				out_nulls[row] = 0;
			});
			return;
		}

		case ProjectOp::COALESCE_INT64:
		{
			const uint8_t *const a_nulls = out.nulls[step.in_a_chunk_slot];
			const uint8_t *const b_nulls = out.nulls[step.in_b_chunk_slot];
			const bool wide = out.has_wide128(step.in_a_chunk_slot) || out.has_wide128(step.in_b_chunk_slot);
			if (!wide)
				out.clear_wide128(step.out_chunk_slot);
			ForEachActiveRow(out, [&](uint16_t row) {
				if (a_nulls[row] == 0)
				{
					if (wide)
						out.set_wide128(step.out_chunk_slot, row, out.get_wide128(step.in_a_chunk_slot, row));
					else
						out.int64_columns[step.out_chunk_slot][row] = out.int64_columns[step.in_a_chunk_slot][row];
					out_nulls[row] = 0;
				}
				else if (b_nulls[row] == 0)
				{
					if (wide)
						out.set_wide128(step.out_chunk_slot, row, out.get_wide128(step.in_b_chunk_slot, row));
					else
						out.int64_columns[step.out_chunk_slot][row] = out.int64_columns[step.in_b_chunk_slot][row];
					out_nulls[row] = 0;
				}
				else
					out_nulls[row] = 1;
			});
			return;
		}

		case ProjectOp::NULLIF_INT64:
		{
			const uint8_t *const a_nulls = out.nulls[step.in_a_chunk_slot];
			const uint8_t *const b_nulls = out.nulls[step.in_b_chunk_slot];
			const bool wide = out.has_wide128(step.in_a_chunk_slot) || out.has_wide128(step.in_b_chunk_slot);
			if (!wide)
				out.clear_wide128(step.out_chunk_slot);
			ForEachActiveRow(out, [&](uint16_t row) {
				if (a_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					return;
				}
				if (b_nulls[row] == 0 &&
					out.get_wide128(step.in_a_chunk_slot, row) == out.get_wide128(step.in_b_chunk_slot, row))
				{
					out_nulls[row] = 1;
					return;
				}
				if (wide)
					out.set_wide128(step.out_chunk_slot, row, out.get_wide128(step.in_a_chunk_slot, row));
				else
					out.int64_columns[step.out_chunk_slot][row] = out.int64_columns[step.in_a_chunk_slot][row];
				out_nulls[row] = 0;
			});
			return;
		}

		case ProjectOp::STRING_BTRIM:
		{
			const uint8_t *const in_nulls = out.nulls[step.in_a_chunk_slot];
			const VecStringRef *const input = out.string_columns[step.in_a_chunk_slot];
			VecStringRef *const output = out.string_columns[step.out_chunk_slot];
			const uint8_t mode = step.in_b_chunk_slot; /* 0=both, 1=ltrim, 2=rtrim */
			const uint64_t packed = static_cast<uint64_t>(step.const_value);
			const uint32_t chars_off = static_cast<uint32_t>(packed & 0xFFFFFFFFu);
			const uint32_t chars_len = static_cast<uint32_t>(packed >> 32);
			const bool default_space = (chars_len == 0 && chars_off == 0xFFFFFFFFu);
			if (!default_space && chars_len > 0 && chars_off + chars_len > string_consts.size())
				elog(ERROR, "pg_yaap: STRING_BTRIM string_consts out of bounds");
			const char *const chars_ptr = default_space ? " " : (chars_len > 0 ? (string_consts.data() + chars_off) : "");
			const uint32_t eff_chars_len = default_space ? 1u : chars_len;
			const bool trim_left = (mode == 0 || mode == 1);
			const bool trim_right = (mode == 0 || mode == 2);
			ForEachActiveRow(out, [&](uint16_t row) {
				if (in_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					return;
				}
				const VecStringRef &ref = input[row];
				const char *ptr = out.get_string_ptr(ref);
				if (ptr == nullptr && ref.len != 0)
				{
					out_nulls[row] = 1;
					return;
				}
				uint32_t start = 0;
				uint32_t end = ref.len;
				if (eff_chars_len == 1)
				{
					const char ch = chars_ptr[0];
					if (trim_left)
						while (start < end && ptr[start] == ch)
							++start;
					if (trim_right)
						while (end > start && ptr[end - 1] == ch)
							--end;
				}
				else if (eff_chars_len > 1)
				{
					if (trim_left)
						while (start < end && std::memchr(chars_ptr, static_cast<unsigned char>(ptr[start]), eff_chars_len) != nullptr)
							++start;
					if (trim_right)
						while (end > start && std::memchr(chars_ptr, static_cast<unsigned char>(ptr[end - 1]), eff_chars_len) != nullptr)
							--end;
				}
				const uint32_t new_len = end - start;
				output[row] = (new_len == 0) ? VecStringRef{0, 0, 0}
					: out.store_string_bytes(ptr + start, new_len);
				out_nulls[row] = 0;
			});
			return;
		}

		case ProjectOp::STRING_REPLACE:
		{
			const uint8_t *const in_nulls = out.nulls[step.in_a_chunk_slot];
			const VecStringRef *const input = out.string_columns[step.in_a_chunk_slot];
			VecStringRef *const output = out.string_columns[step.out_chunk_slot];
			const uint64_t packed = static_cast<uint64_t>(step.const_value);
			const uint32_t from_off = static_cast<uint32_t>(packed & 0xFFFFu);
			const uint32_t from_len = static_cast<uint32_t>((packed >> 16) & 0xFFFFu);
			const uint32_t to_off = static_cast<uint32_t>((packed >> 32) & 0xFFFFu);
			const uint32_t to_len = static_cast<uint32_t>((packed >> 48) & 0xFFFFu);
			if ((from_len > 0 && from_off + from_len > string_consts.size()) ||
				(to_len > 0 && to_off + to_len > string_consts.size()))
				elog(ERROR, "pg_yaap: STRING_REPLACE string_consts out of bounds");
			const char *const from_ptr = from_len > 0 ? (string_consts.data() + from_off) : "";
			const char *const to_ptr = to_len > 0 ? (string_consts.data() + to_off) : "";
			std::string buf;
			ForEachActiveRow(out, [&](uint16_t row) {
				if (in_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					return;
				}
				const VecStringRef &ref = input[row];
				if (from_len == 0 || ref.len < from_len)
				{
					output[row] = ref;
					out_nulls[row] = 0;
					return;
				}
				const char *ptr = out.get_string_ptr(ref);
				if (ptr == nullptr && ref.len != 0)
				{
					out_nulls[row] = 1;
					return;
				}
				buf.clear();
				uint32_t pos = 0;
				bool replaced = false;
				while (pos + from_len <= ref.len)
				{
					if (std::memcmp(ptr + pos, from_ptr, from_len) == 0)
					{
						if (to_len > 0)
							buf.append(to_ptr, to_len);
						pos += from_len;
						replaced = true;
					}
					else
					{
						buf.push_back(ptr[pos]);
						++pos;
					}
				}
				if (!replaced)
				{
					output[row] = ref;
					out_nulls[row] = 0;
					return;
				}
				if (pos < ref.len)
					buf.append(ptr + pos, ref.len - pos);
				output[row] = buf.empty() ? VecStringRef{0, 0, 0}
					: out.store_string_bytes(buf.data(), static_cast<uint32_t>(buf.size()));
				out_nulls[row] = 0;
			});
			return;
		}

		case ProjectOp::STRING_LOWER:
		case ProjectOp::STRING_UPPER:
		{
			const uint8_t *const in_nulls = out.nulls[step.in_a_chunk_slot];
			const VecStringRef *const input = out.string_columns[step.in_a_chunk_slot];
			VecStringRef *const output = out.string_columns[step.out_chunk_slot];
			const bool to_lower = (step.op == ProjectOp::STRING_LOWER);
			std::string buf;
			ForEachActiveRow(out, [&](uint16_t row) {
				if (in_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					return;
				}
				const VecStringRef &ref = input[row];
				if (ref.len == 0)
				{
					output[row] = VecStringRef{0, 0, 0};
					out_nulls[row] = 0;
					return;
				}
				const char *ptr = out.get_string_ptr(ref);
				if (ptr == nullptr)
				{
					out_nulls[row] = 1;
					return;
				}
				bool ascii = true;
				for (uint32_t b = 0; b < ref.len; ++b)
				{
					if (static_cast<unsigned char>(ptr[b]) >= 0x80u)
					{
						ascii = false;
						break;
					}
				}
				if (ascii)
				{
					buf.resize(ref.len);
					for (uint32_t b = 0; b < ref.len; ++b)
					{
						const unsigned char c = static_cast<unsigned char>(ptr[b]);
						buf[b] = static_cast<char>(to_lower
							? ((c >= 'A' && c <= 'Z') ? (c + ('a' - 'A')) : c)
							: ((c >= 'a' && c <= 'z') ? (c - ('a' - 'A')) : c));
					}
					output[row] = out.store_string_bytes(buf.data(), static_cast<uint32_t>(buf.size()));
					out_nulls[row] = 0;
				}
				else
				{
					if (op_state.scratch_mcxt == nullptr)
						op_state.scratch_mcxt = AllocSetContextCreate(
							CurrentMemoryContext, "pg_yaap_proj_str", ALLOCSET_SMALL_SIZES);
					MemoryContext old_mcxt = MemoryContextSwitchTo(op_state.scratch_mcxt);
					PG_TRY();
					{
						char *conv = to_lower
							? str_tolower(ptr, ref.len, DEFAULT_COLLATION_OID)
							: str_toupper(ptr, ref.len, DEFAULT_COLLATION_OID);
						const uint32_t conv_len = static_cast<uint32_t>(std::strlen(conv));
						MemoryContextSwitchTo(old_mcxt);
						output[row] = out.store_string_bytes(conv, conv_len);
						out_nulls[row] = 0;
					}
					PG_CATCH();
					{
						MemoryContextSwitchTo(old_mcxt);
						MemoryContextReset(op_state.scratch_mcxt);
						PG_RE_THROW();
					}
					PG_END_TRY();
					MemoryContextReset(op_state.scratch_mcxt);
				}
			});
			return;
		}

		case ProjectOp::STRING_SUBSTRING:
		{
			const uint8_t *const in_nulls = out.nulls[step.in_a_chunk_slot];
			const VecStringRef *const input = out.string_columns[step.in_a_chunk_slot];
			VecStringRef *const output = out.string_columns[step.out_chunk_slot];
			const int32_t raw_start = static_cast<int32_t>(static_cast<uint64_t>(step.const_value) & 0xFFFFFFFFu);
			const int32_t raw_len = static_cast<int32_t>(static_cast<uint64_t>(step.const_value) >> 32);
			ForEachActiveRow(out, [&](uint16_t row) {
				if (in_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					return;
				}
				const VecStringRef &ref = input[row];
				const char *ptr = out.get_string_ptr(ref);
				if (ptr == nullptr && ref.len != 0)
				{
					out_nulls[row] = 1;
					return;
				}
				int64_t start0 = static_cast<int64_t>(raw_start) - 1;
				int64_t take = raw_len;
				if (start0 < 0)
				{
					if (take >= 0)
						take += start0;
					start0 = 0;
				}
				if (take == 0 || (raw_len >= 0 && take <= 0) || ref.len == 0)
				{
					output[row] = VecStringRef{0, 0, 0};
					out_nulls[row] = 0;
					return;
				}
				uint32_t byte_pos = 0;
				int64_t char_idx = 0;
				while (byte_pos < ref.len && char_idx < start0)
				{
					const unsigned char c = static_cast<unsigned char>(ptr[byte_pos]);
					uint32_t cl = 1;
					if (c >= 0x80u)
					{
						if ((c & 0xE0u) == 0xC0u) cl = 2;
						else if ((c & 0xF0u) == 0xE0u) cl = 3;
						else if ((c & 0xF8u) == 0xF0u) cl = 4;
					}
					byte_pos = std::min<uint32_t>(ref.len, byte_pos + cl);
					++char_idx;
				}
				const uint32_t start_byte = byte_pos;
				uint32_t end_byte = ref.len;
				if (take > 0)
				{
					int64_t taken = 0;
					while (byte_pos < ref.len && taken < take)
					{
						const unsigned char c = static_cast<unsigned char>(ptr[byte_pos]);
						uint32_t cl = 1;
						if (c >= 0x80u)
						{
							if ((c & 0xE0u) == 0xC0u) cl = 2;
							else if ((c & 0xF0u) == 0xE0u) cl = 3;
							else if ((c & 0xF8u) == 0xF0u) cl = 4;
						}
						byte_pos = std::min<uint32_t>(ref.len, byte_pos + cl);
						++taken;
					}
					end_byte = byte_pos;
				}
				const uint32_t sub_len = (end_byte > start_byte) ? (end_byte - start_byte) : 0;
				output[row] = (sub_len == 0) ? VecStringRef{0, 0, 0}
					: out.store_string_bytes(ptr + start_byte, sub_len);
				out_nulls[row] = 0;
			});
			return;
		}

		case ProjectOp::STRING_CONCAT:
		{
			const uint8_t *const l_nulls = out.nulls[step.in_a_chunk_slot];
			const uint8_t *const r_nulls = out.nulls[step.in_b_chunk_slot];
			const VecStringRef *const lcol = out.string_columns[step.in_a_chunk_slot];
			const VecStringRef *const rcol = out.string_columns[step.in_b_chunk_slot];
			VecStringRef *const output = out.string_columns[step.out_chunk_slot];
			std::string buf;
			ForEachActiveRow(out, [&](uint16_t row) {
				if (l_nulls[row] != 0 || r_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					return;
				}
				const VecStringRef &lr = lcol[row];
				const VecStringRef &rr = rcol[row];
				const char *lp = out.get_string_ptr(lr);
				const char *rp = out.get_string_ptr(rr);
				buf.clear();
				if (lr.len > 0 && lp != nullptr)
					buf.append(lp, lr.len);
				if (rr.len > 0 && rp != nullptr)
					buf.append(rp, rr.len);
				output[row] = buf.empty() ? VecStringRef{0, 0, 0}
					: out.store_string_bytes(buf.data(), static_cast<uint32_t>(buf.size()));
				out_nulls[row] = 0;
			});
			return;
		}

		case ProjectOp::COALESCE_STRING:
		{
			const uint8_t *const a_nulls = out.nulls[step.in_a_chunk_slot];
			const uint8_t *const b_nulls = out.nulls[step.in_b_chunk_slot];
			const VecStringRef *const acol = out.string_columns[step.in_a_chunk_slot];
			const VecStringRef *const bcol = out.string_columns[step.in_b_chunk_slot];
			VecStringRef *const output = out.string_columns[step.out_chunk_slot];
			ForEachActiveRow(out, [&](uint16_t row) {
				if (a_nulls[row] == 0)
				{
					output[row] = acol[row];
					out_nulls[row] = 0;
				}
				else if (b_nulls[row] == 0)
				{
					output[row] = bcol[row];
					out_nulls[row] = 0;
				}
				else
					out_nulls[row] = 1;
			});
			return;
		}

		case ProjectOp::IS_NULL_VAR:
		case ProjectOp::IS_NOT_NULL_VAR:
		{
			const uint8_t *const in_nulls = out.nulls[step.in_a_chunk_slot];
			int64_t *const output = out.int64_columns[step.out_chunk_slot];
			out.clear_wide128(step.out_chunk_slot);
			const bool want_null = (step.op == ProjectOp::IS_NULL_VAR);
			if (dense)
			{
				std::memset(out_nulls, 0, count);
				for (uint16_t row = 0; row < count; ++row)
					output[row] = ((in_nulls[row] != 0) == want_null) ? 1 : 0;
				return;
			}
			ForEachActiveRow(out, [&](uint16_t row) {
				output[row] = ((in_nulls[row] != 0) == want_null) ? 1 : 0;
				out_nulls[row] = 0;
			});
			return;
		}

		case ProjectOp::NUMERIC_MOD_VAR_VAR:
		{
			const uint8_t *const left_nulls = out.nulls[step.in_a_chunk_slot];
			const uint8_t *const right_nulls = out.nulls[step.in_b_chunk_slot];
			if (out.has_wide128(step.in_a_chunk_slot) || out.has_wide128(step.in_b_chunk_slot))
			{
				ForEachActiveRow(out, [&](uint16_t row) {
					if ((left_nulls[row] != 0) || (right_nulls[row] != 0))
					{
						out_nulls[row] = 1;
						return;
					}
					const NumericWideInt denom = out.get_wide128(step.in_b_chunk_slot, row);
					if (denom == WideIntFromInt64(0))
						ereport(ERROR, (errcode(ERRCODE_DIVISION_BY_ZERO), errmsg("division by zero")));
					out.set_wide128(step.out_chunk_slot, row,
						out.get_wide128(step.in_a_chunk_slot, row) % denom);
					out_nulls[row] = 0;
				});
				return;
			}
			out.clear_wide128(step.out_chunk_slot);
			const int64_t *const left = out.int64_columns[step.in_a_chunk_slot];
			const int64_t *const right = out.int64_columns[step.in_b_chunk_slot];
			int64_t *const output = out.int64_columns[step.out_chunk_slot];
			ForEachActiveRow(out, [&](uint16_t row) {
				if ((left_nulls[row] != 0) || (right_nulls[row] != 0))
				{
					out_nulls[row] = 1;
					return;
				}
				const int64_t denom = right[row];
				if (denom == 0)
					ereport(ERROR, (errcode(ERRCODE_DIVISION_BY_ZERO), errmsg("division by zero")));
				output[row] = (left[row] == INT64_MIN && denom == -1) ? 0 : (left[row] % denom);
				out_nulls[row] = 0;
			});
			return;
		}

		case ProjectOp::INT_TO_STRING:
		{
			const uint8_t *const in_nulls = out.nulls[step.in_a_chunk_slot];
			const int64_t *const input = out.int64_columns[step.in_a_chunk_slot];
			VecStringRef *const output = out.string_columns[step.out_chunk_slot];
			const int scale = static_cast<int>(step.in_b_chunk_slot);
			char buf[64];
			ForEachActiveRow(out, [&](uint16_t row) {
				if (in_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					return;
				}
				const int64_t v = input[row];
				int len = 0;
				if (scale <= 0)
				{
					len = std::snprintf(buf, sizeof(buf), "%lld", static_cast<long long>(v));
				}
				else
				{
					int64_t div = 1;
					for (int s = 0; s < scale && s < 18; ++s)
						div *= 10;
					const bool neg = (v < 0);
					const uint64_t mag = neg ? (static_cast<uint64_t>(-(v + 1)) + 1ULL) : static_cast<uint64_t>(v);
					const uint64_t whole = mag / static_cast<uint64_t>(div);
					const uint64_t frac = mag % static_cast<uint64_t>(div);
					len = std::snprintf(buf, sizeof(buf), "%s%llu.%0*llu",
						neg ? "-" : "",
						static_cast<unsigned long long>(whole),
						scale,
						static_cast<unsigned long long>(frac));
				}
				output[row] = (len > 0)
					? out.store_string_bytes(buf, static_cast<uint32_t>(len))
					: VecStringRef{0, 0, 0};
				out_nulls[row] = 0;
			});
			return;
		}

		case ProjectOp::CONST_INT64:
		case ProjectOp::CONST_NULL_INT64:
		case ProjectOp::STRING_CONST:
			return;
	}

	elog(ERROR, "pg_yaap: unsupported projection opcode %u", static_cast<unsigned>(step.op));
}

} // namespace

std::unique_ptr<OperatorState>
PhysicalProjection::GetOperatorState(ExecCtx &ctx)
{
	(void) ctx;
	return std::make_unique<ProjectionOperatorState>();
}

OperatorResultType
PhysicalProjection::ExecuteInPlace(ExecCtx &ctx, PipelineChunk &chunk, OperatorState &state)
{
	(void) ctx;
	auto &op_state = static_cast<ProjectionOperatorState &>(state);
	if (chunk.logical_count() == 0)
	{
		chunk.reset_lightweight();
		return OperatorResultType::NEED_MORE_INPUT;
	}

	for (const ProjectExprDesc &expr : expr_descs_)
	{
		if (static_cast<size_t>(expr.first_step_idx) + static_cast<size_t>(expr.n_steps) > steps_.size())
			elog(ERROR, "pg_yaap: projection step range exceeds step tape");
		if (expr.n_steps == 0)
			continue;

		for (uint16_t step_idx = expr.first_step_idx;
		     step_idx < static_cast<uint16_t>(expr.first_step_idx + expr.n_steps);
		     ++step_idx)
		{
			const ProjectStep &step = steps_[step_idx];
			ExecuteStep(step, chunk, string_consts_, op_state);
		}

		if (expr.output_chunk_slot != steps_[expr.first_step_idx + expr.n_steps - 1].out_chunk_slot)
			elog(ERROR, "pg_yaap: projection output slot descriptor mismatch");
	}
	return OperatorResultType::HAVE_MORE_OUTPUT;
}

OperatorResultType
PhysicalProjection::Execute(ExecCtx &ctx, PipelineChunk &in, PipelineChunk &out, OperatorState &state)
{
	auto &op_state = static_cast<ProjectionOperatorState &>(state);
	if (op_state.current_input_drained)
	{
		op_state.current_input_drained = false;
		out.reset_lightweight();
		return OperatorResultType::NEED_MORE_INPUT;
	}
	out = in;
	const OperatorResultType res = ExecuteInPlace(ctx, out, state);
	op_state.current_input_drained = (res == OperatorResultType::HAVE_MORE_OUTPUT);
	return res;
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
