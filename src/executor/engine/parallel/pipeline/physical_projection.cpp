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
	return count != 0 && std::memchr(nulls, 1, count) != nullptr;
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

static void
ExecuteStep(const ProjectStep &step,
            PipelineChunk &out,
            const PgVector<char> &string_consts,
            ProjectionOperatorState &op_state)
{
	const uint16_t count = out.count;
	uint8_t *const out_nulls = out.nulls[step.out_chunk_slot];

	switch (step.op)
	{
		case ProjectOp::NUMERIC_SCALE_VAR_CONST:
		{
			const uint8_t *const in_nulls = out.nulls[step.in_a_chunk_slot];
			if (out.has_wide128(step.in_a_chunk_slot))
			{
				for (uint16_t row = 0; row < count; ++row)
				{
					if (in_nulls[row] != 0)
					{
						out_nulls[row] = 1;
						continue;
					}
					const NumericWideInt v = out.get_wide128(step.in_a_chunk_slot, row);
					const NumericWideInt res = (step.const_value >= 0) ?
						v * WideIntFromInt64(step.const_value) :
						v / WideIntFromInt64(-step.const_value);
					out.set_wide128(step.out_chunk_slot, row, res);
					out_nulls[row] = 0;
				}
				return;
			}
			out.clear_wide128(step.out_chunk_slot);
			const int64_t *const input = out.int64_columns[step.in_a_chunk_slot];
			int64_t *const output = out.int64_columns[step.out_chunk_slot];
			const bool in_place = (step.out_chunk_slot == step.in_a_chunk_slot);
			if (!ColumnHasNulls(in_nulls, count))
			{
				std::memset(out_nulls, 0, count);
				if (step.const_value >= 0)
				{
					if (!in_place)
					{
						bool overflow = false;
						for (uint16_t row = 0; row < count; ++row)
							overflow |= __builtin_mul_overflow(input[row], step.const_value, &output[row]);
						if (unlikely(overflow))
						{
							for (uint16_t row = 0; row < count; ++row)
								out.set_wide128(step.out_chunk_slot, row,
									WideIntFromInt64(input[row]) * WideIntFromInt64(step.const_value));
						}
					}
					else
					{
						for (uint16_t row = 0; row < count; ++row)
						{
							const int64_t in_val = input[row];
							int64_t res = 0;
							if (unlikely(__builtin_mul_overflow(in_val, step.const_value, &res)))
								out.set_wide128(step.out_chunk_slot, row,
									WideIntFromInt64(in_val) * WideIntFromInt64(step.const_value));
							else if (unlikely(out.has_wide128(step.out_chunk_slot)))
								out.set_wide128(step.out_chunk_slot, row, WideIntFromInt64(res));
							else
								output[row] = res;
						}
					}
				}
				else
				{
					for (uint16_t row = 0; row < count; ++row)
						output[row] = input[row] / (-step.const_value);
				}
				return;
			}
			for (uint16_t row = 0; row < count; ++row)
			{
				if (in_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					continue;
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
					output[row] = in_val / (-step.const_value);
				out_nulls[row] = 0;
			}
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
				for (uint16_t row = 0; row < count; ++row)
				{
					if (left_nulls[row] != 0 || right_nulls[row] != 0)
					{
						out_nulls[row] = 1;
						continue;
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
				}
				return;
			}
			out.clear_wide128(step.out_chunk_slot);
			const int64_t *const left = out.int64_columns[step.in_a_chunk_slot];
			const int64_t *const right = out.int64_columns[step.in_b_chunk_slot];
			int64_t *const output = out.int64_columns[step.out_chunk_slot];
			const bool in_place = (step.out_chunk_slot == step.in_a_chunk_slot ||
			                       step.out_chunk_slot == step.in_b_chunk_slot);
			if (!ColumnHasNulls(left_nulls, count) && !ColumnHasNulls(right_nulls, count))
			{
				std::memset(out_nulls, 0, count);
				if (!in_place)
				{
					bool overflow = false;
					switch (step.op)
					{
						case ProjectOp::NUMERIC_MUL_VAR_VAR:
							for (uint16_t row = 0; row < count; ++row)
								overflow |= __builtin_mul_overflow(left[row], right[row], &output[row]);
							if (unlikely(overflow))
								for (uint16_t row = 0; row < count; ++row)
									out.set_wide128(step.out_chunk_slot, row,
										WideIntFromInt64(left[row]) * WideIntFromInt64(right[row]));
							break;
						case ProjectOp::NUMERIC_ADD_VAR_VAR:
							for (uint16_t row = 0; row < count; ++row)
								overflow |= __builtin_add_overflow(left[row], right[row], &output[row]);
							if (unlikely(overflow))
								for (uint16_t row = 0; row < count; ++row)
									out.set_wide128(step.out_chunk_slot, row,
										WideIntFromInt64(left[row]) + WideIntFromInt64(right[row]));
							break;
						case ProjectOp::NUMERIC_SUB_VAR_VAR:
							for (uint16_t row = 0; row < count; ++row)
								overflow |= __builtin_sub_overflow(left[row], right[row], &output[row]);
							if (unlikely(overflow))
								for (uint16_t row = 0; row < count; ++row)
									out.set_wide128(step.out_chunk_slot, row,
										WideIntFromInt64(left[row]) - WideIntFromInt64(right[row]));
							break;
						default:
							break;
					}
					return;
				}
				for (uint16_t row = 0; row < count; ++row)
				{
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
				}
				return;
			}
			for (uint16_t row = 0; row < count; ++row)
			{
				if (left_nulls[row] != 0 || right_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					continue;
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
			}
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
				for (uint16_t row = 0; row < count; ++row)
				{
					if (in_nulls[row] != 0)
					{
						out_nulls[row] = 1;
						continue;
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
				}
				return;
			}
			out.clear_wide128(step.out_chunk_slot);
			const int64_t *const input = out.int64_columns[step.in_a_chunk_slot];
			int64_t *const output = out.int64_columns[step.out_chunk_slot];
			const bool in_place = (step.out_chunk_slot == step.in_a_chunk_slot);
			if (!ColumnHasNulls(in_nulls, count))
			{
				std::memset(out_nulls, 0, count);
				if (step.op == ProjectOp::COPY_VAR)
				{
					for (uint16_t row = 0; row < count; ++row)
						output[row] = input[row];
					return;
				}
				if (!in_place)
				{
					bool overflow = false;
					switch (step.op)
					{
						case ProjectOp::NUMERIC_MUL_VAR_CONST:
							for (uint16_t row = 0; row < count; ++row)
								overflow |= __builtin_mul_overflow(input[row], step.const_value, &output[row]);
							if (unlikely(overflow))
								for (uint16_t row = 0; row < count; ++row)
									out.set_wide128(step.out_chunk_slot, row,
										WideIntFromInt64(input[row]) * WideIntFromInt64(step.const_value));
							break;
						case ProjectOp::NUMERIC_ADD_VAR_CONST:
							for (uint16_t row = 0; row < count; ++row)
								overflow |= __builtin_add_overflow(input[row], step.const_value, &output[row]);
							if (unlikely(overflow))
								for (uint16_t row = 0; row < count; ++row)
									out.set_wide128(step.out_chunk_slot, row,
										WideIntFromInt64(input[row]) + WideIntFromInt64(step.const_value));
							break;
						case ProjectOp::NUMERIC_SUB_VAR_CONST:
							for (uint16_t row = 0; row < count; ++row)
								overflow |= __builtin_sub_overflow(input[row], step.const_value, &output[row]);
							if (unlikely(overflow))
								for (uint16_t row = 0; row < count; ++row)
									out.set_wide128(step.out_chunk_slot, row,
										WideIntFromInt64(input[row]) - WideIntFromInt64(step.const_value));
							break;
						default:
							break;
					}
					return;
				}
				for (uint16_t row = 0; row < count; ++row)
				{
					const int64_t v = input[row];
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
				}
				return;
			}
			for (uint16_t row = 0; row < count; ++row)
			{
				if (in_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					continue;
				}
				const int64_t v = input[row];
				if (step.op == ProjectOp::COPY_VAR)
				{
					output[row] = v;
					out_nulls[row] = 0;
					continue;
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
			}
			return;
		}

		case ProjectOp::NUMERIC_SUB_CONST_VAR:
		case ProjectOp::NUMERIC_ADD_CONST_VAR:
		{
			const uint8_t *const in_nulls = out.nulls[step.in_b_chunk_slot];
			if (out.has_wide128(step.in_b_chunk_slot))
			{
				for (uint16_t row = 0; row < count; ++row)
				{
					if (in_nulls[row] != 0)
					{
						out_nulls[row] = 1;
						continue;
					}
					const NumericWideInt v = out.get_wide128(step.in_b_chunk_slot, row);
					const NumericWideInt res = (step.op == ProjectOp::NUMERIC_SUB_CONST_VAR) ?
						WideIntFromInt64(step.const_value) - v :
						WideIntFromInt64(step.const_value) + v;
					out.set_wide128(step.out_chunk_slot, row, res);
					out_nulls[row] = 0;
				}
				return;
			}
			out.clear_wide128(step.out_chunk_slot);
			const int64_t *const input = out.int64_columns[step.in_b_chunk_slot];
			int64_t *const output = out.int64_columns[step.out_chunk_slot];
			const bool in_place = (step.out_chunk_slot == step.in_b_chunk_slot);
			if (!ColumnHasNulls(in_nulls, count))
			{
				std::memset(out_nulls, 0, count);
				if (!in_place)
				{
					bool overflow = false;
					if (step.op == ProjectOp::NUMERIC_SUB_CONST_VAR)
					{
						for (uint16_t row = 0; row < count; ++row)
							overflow |= __builtin_sub_overflow(step.const_value, input[row], &output[row]);
						if (unlikely(overflow))
							for (uint16_t row = 0; row < count; ++row)
								out.set_wide128(step.out_chunk_slot, row,
									WideIntFromInt64(step.const_value) - WideIntFromInt64(input[row]));
					}
					else
					{
						for (uint16_t row = 0; row < count; ++row)
							overflow |= __builtin_add_overflow(step.const_value, input[row], &output[row]);
						if (unlikely(overflow))
							for (uint16_t row = 0; row < count; ++row)
								out.set_wide128(step.out_chunk_slot, row,
									WideIntFromInt64(step.const_value) + WideIntFromInt64(input[row]));
					}
					return;
				}
				for (uint16_t row = 0; row < count; ++row)
				{
					const int64_t v = input[row];
					int64_t res = 0;
					const bool ov = (step.op == ProjectOp::NUMERIC_SUB_CONST_VAR) ?
						__builtin_sub_overflow(step.const_value, v, &res) :
						__builtin_add_overflow(step.const_value, v, &res);
					if (unlikely(ov))
						out.set_wide128(step.out_chunk_slot, row,
							(step.op == ProjectOp::NUMERIC_SUB_CONST_VAR) ?
								WideIntFromInt64(step.const_value) - WideIntFromInt64(v) :
								WideIntFromInt64(step.const_value) + WideIntFromInt64(v));
					else if (unlikely(out.has_wide128(step.out_chunk_slot)))
						out.set_wide128(step.out_chunk_slot, row, WideIntFromInt64(res));
					else
						output[row] = res;
				}
				return;
			}
			for (uint16_t row = 0; row < count; ++row)
			{
				if (in_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					continue;
				}
				const int64_t v = input[row];
				int64_t res = 0;
				const bool ov = (step.op == ProjectOp::NUMERIC_SUB_CONST_VAR) ?
					__builtin_sub_overflow(step.const_value, v, &res) :
					__builtin_add_overflow(step.const_value, v, &res);
				if (unlikely(ov))
					out.set_wide128(step.out_chunk_slot, row,
						(step.op == ProjectOp::NUMERIC_SUB_CONST_VAR) ?
							WideIntFromInt64(step.const_value) - WideIntFromInt64(v) :
							WideIntFromInt64(step.const_value) + WideIntFromInt64(v));
				else if (unlikely(out.has_wide128(step.out_chunk_slot)))
					out.set_wide128(step.out_chunk_slot, row, WideIntFromInt64(res));
				else
					output[row] = res;
				out_nulls[row] = 0;
			}
			return;
		}

		case ProjectOp::NUMERIC_DIV_VAR_VAR:
		{
			const uint8_t *const left_nulls = out.nulls[step.in_a_chunk_slot];
			const uint8_t *const right_nulls = out.nulls[step.in_b_chunk_slot];
			if (out.has_wide128(step.in_a_chunk_slot) || out.has_wide128(step.in_b_chunk_slot))
			{
				for (uint16_t row = 0; row < count; ++row)
				{
					if ((left_nulls[row] != 0) || (right_nulls[row] != 0))
					{
						out_nulls[row] = 1;
						continue;
					}
					const NumericWideInt denom = out.get_wide128(step.in_b_chunk_slot, row);
					if (denom == WideIntFromInt64(0))
					{
						out_nulls[row] = 1;
						continue;
					}
					const NumericWideInt numerator =
						out.get_wide128(step.in_a_chunk_slot, row) * WideIntFromInt64(step.const_value);
					out.set_wide128(step.out_chunk_slot, row, numerator / denom);
					out_nulls[row] = 0;
				}
				return;
			}
			out.clear_wide128(step.out_chunk_slot);
			const int64_t *const left = out.int64_columns[step.in_a_chunk_slot];
			const int64_t *const right = out.int64_columns[step.in_b_chunk_slot];
			if (!ColumnHasNulls(left_nulls, count) && !ColumnHasNulls(right_nulls, count))
				std::memset(out_nulls, 0, count);
			for (uint16_t row = 0; row < count; ++row)
			{
				if ((left_nulls[row] != 0) || (right_nulls[row] != 0))
				{
					out_nulls[row] = 1;
					continue;
				}
				const int64_t denom = right[row];
				if (denom == 0)
				{
					out_nulls[row] = 1;
					continue;
				}
				const NumericWideInt numerator =
					WideIntFromInt64(left[row]) * WideIntFromInt64(step.const_value);
				out.set_wide128(step.out_chunk_slot, row, numerator / WideIntFromInt64(denom));
				out_nulls[row] = 0;
			}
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
			if (!ColumnHasNulls(in_nulls, count))
				std::memset(out_nulls, 0, count);
			for (uint16_t row = 0; row < count; ++row)
			{
				if (in_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					continue;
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
			}
			return;
		}

		case ProjectOp::NUMERIC_CASE_VAR_CONST:
		{
			const uint8_t *const cond_nulls = out.nulls[step.in_a_chunk_slot];
			const uint8_t *const value_nulls = out.nulls[step.in_b_chunk_slot];
			const int64_t *const cond = out.int64_columns[step.in_a_chunk_slot];
			if (out.has_wide128(step.in_b_chunk_slot))
			{
				for (uint16_t row = 0; row < count; ++row)
				{
					if (cond_nulls[row] == 0 && cond[row] != 0)
					{
						if (value_nulls[row] != 0)
						{
							out_nulls[row] = 1;
							continue;
						}
						out.set_wide128(step.out_chunk_slot, row, out.get_wide128(step.in_b_chunk_slot, row));
					}
					else
						out.set_wide128(step.out_chunk_slot, row, WideIntFromInt64(step.const_value));
					out_nulls[row] = 0;
				}
				return;
			}
			out.clear_wide128(step.out_chunk_slot);
			const int64_t *const value = out.int64_columns[step.in_b_chunk_slot];
			int64_t *const output = out.int64_columns[step.out_chunk_slot];
			if (!ColumnHasNulls(cond_nulls, count) && !ColumnHasNulls(value_nulls, count))
			{
				std::memset(out_nulls, 0, count);
				for (uint16_t row = 0; row < count; ++row)
					output[row] = (cond[row] != 0) ? value[row] : step.const_value;
				return;
			}
			for (uint16_t row = 0; row < count; ++row)
			{
				if (cond_nulls[row] == 0 && cond[row] != 0)
				{
					if (value_nulls[row] != 0)
					{
						out_nulls[row] = 1;
						continue;
					}
					output[row] = value[row];
				}
				else
					output[row] = step.const_value;
				out_nulls[row] = 0;
			}
			return;
		}

		case ProjectOp::EXTRACT_YEAR_FROM_DATE:
		{
			const uint8_t *const in_nulls = out.nulls[step.in_a_chunk_slot];
			const int32_t *const input = out.int32_columns[step.in_a_chunk_slot];
			int64_t *const output = out.int64_columns[step.out_chunk_slot];
			for (uint16_t row = 0; row < count; ++row)
			{
				if (in_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					continue;
				}
				int year = 0, month = 0, day = 0;
				j2date(static_cast<int>(input[row]) + POSTGRES_EPOCH_JDATE, &year, &month, &day);
				output[row] = year;
				out_nulls[row] = 0;
			}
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
			for (uint16_t row = 0; row < count; ++row)
			{
				if (in_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					continue;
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
			}
			return;
		}

		case ProjectOp::STRING_PREFIX_SLICE:
		{
			const uint8_t *const in_nulls = out.nulls[step.in_a_chunk_slot];
			const VecStringRef *const input = out.string_columns[step.in_a_chunk_slot];
			VecStringRef *const output = out.string_columns[step.out_chunk_slot];
			const uint32_t prefix_len = step.in_b_chunk_slot;
			for (uint16_t row = 0; row < count; ++row)
			{
				if (in_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					continue;
				}
				const VecStringRef &ref = input[row];
				const char *ptr = out.get_string_ptr(ref);
				if (ptr == nullptr && ref.len != 0)
				{
					out_nulls[row] = 1;
					continue;
				}
				output[row] = out.store_string_bytes(ptr, std::min<uint32_t>(ref.len, prefix_len));
				out_nulls[row] = 0;
			}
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
				for (uint16_t row = 0; row < count; ++row)
				{
					const bool take_then = cond_nulls[row] == 0 && cond[row] != 0;
					const uint8_t src_slot = take_then ? step.in_b_chunk_slot : else_slot;
					const uint8_t *src_nulls = take_then ? then_nulls : else_nulls;
					if (src_nulls[row] != 0)
					{
						out_nulls[row] = 1;
						continue;
					}
					out.set_wide128(step.out_chunk_slot, row, out.get_wide128(src_slot, row));
					out_nulls[row] = 0;
				}
				return;
			}
			out.clear_wide128(step.out_chunk_slot);
			const int64_t *const then_vals = out.int64_columns[step.in_b_chunk_slot];
			const int64_t *const else_vals = out.int64_columns[else_slot];
			int64_t *const output = out.int64_columns[step.out_chunk_slot];
			for (uint16_t row = 0; row < count; ++row)
			{
				const bool take_then = cond_nulls[row] == 0 && cond[row] != 0;
				const uint8_t *src_nulls = take_then ? then_nulls : else_nulls;
				const int64_t *src_vals = take_then ? then_vals : else_vals;
				if (src_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					continue;
				}
				output[row] = src_vals[row];
				out_nulls[row] = 0;
			}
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
			for (uint16_t row = 0; row < count; ++row)
			{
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
			}
			return;
		}

		case ProjectOp::BOOL_NOT_VAR:
		{
			const uint8_t *const in_nulls = out.nulls[step.in_a_chunk_slot];
			const int64_t *const input = out.int64_columns[step.in_a_chunk_slot];
			int64_t *const output = out.int64_columns[step.out_chunk_slot];
			for (uint16_t row = 0; row < count; ++row)
			{
				if (in_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					continue;
				}
				output[row] = input[row] == 0 ? 1 : 0;
				out_nulls[row] = 0;
			}
			return;
		}

		case ProjectOp::CONST_INT64:
		{
			int64_t *const output = out.int64_columns[step.out_chunk_slot];
			std::memset(out_nulls, 0, count);
			for (uint16_t row = 0; row < count; ++row)
				output[row] = step.const_value;
			return;
		}

		case ProjectOp::INT32_TO_INT64_VAR:
		{
			const uint8_t *const in_nulls = out.nulls[step.in_a_chunk_slot];
			const int32_t *const input = out.int32_columns[step.in_a_chunk_slot];
			int64_t *const output = out.int64_columns[step.out_chunk_slot];
			for (uint16_t row = 0; row < count; ++row)
			{
				if (in_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					continue;
				}
				output[row] = input[row];
				out_nulls[row] = 0;
			}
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
			const NumericWideInt rhs_wide = WideIntFromInt64(step.const_value);
			if (step.out_chunk_slot != step.in_a_chunk_slot)
				out.clear_wide128(step.out_chunk_slot);
			for (uint16_t row = 0; row < count; ++row)
			{
				if (in_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					continue;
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
			}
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
			for (uint16_t row = 0; row < count; ++row)
			{
				if (in_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					continue;
				}
				int64_t rem = input[row] % INT64CONST(3600000000);
				if (rem < 0)
					rem += INT64CONST(3600000000);
				output[row] = rem / INT64CONST(60000000);
				out_nulls[row] = 0;
			}
			return;
		}

		case ProjectOp::DATE_TRUNC_MINUTE_TIMESTAMP:
		{
			const uint8_t *const in_nulls = out.nulls[step.in_a_chunk_slot];
			const int64_t *const input = out.int64_columns[step.in_a_chunk_slot];
			int64_t *const output = out.int64_columns[step.out_chunk_slot];
			out.clear_wide128(step.out_chunk_slot);
			for (uint16_t row = 0; row < count; ++row)
			{
				if (in_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					continue;
				}
				int64_t ts = input[row];
				int64_t rem = ts % INT64CONST(60000000);
				if (rem < 0)
					rem += INT64CONST(60000000);
				output[row] = ts - rem;
				out_nulls[row] = 0;
			}
			return;
		}

		case ProjectOp::STRING_LENGTH:
		{
			const uint8_t *const in_nulls = out.nulls[step.in_a_chunk_slot];
			const VecStringRef *const input = out.string_columns[step.in_a_chunk_slot];
			int64_t *const output = out.int64_columns[step.out_chunk_slot];
			out.clear_wide128(step.out_chunk_slot);
			for (uint16_t row = 0; row < count; ++row)
			{
				if (in_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					continue;
				}
				const VecStringRef &ref = input[row];
				if (ref.len == 0)
				{
					output[row] = 0;
					out_nulls[row] = 0;
					continue;
				}
				const char *ptr = out.get_string_ptr(ref);
				if (ptr == nullptr)
				{
					out_nulls[row] = 1;
					continue;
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
			}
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
				for (uint16_t row = 0; row < count; ++row)
				{
					if (in_nulls[row] != 0)
					{
						out_nulls[row] = 1;
						continue;
					}
					const VecStringRef &ref = input[row];
					const char *ptr = out.get_string_ptr(ref);
					if (ptr == nullptr && ref.len != 0)
					{
						out_nulls[row] = 1;
						continue;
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
				}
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
			for (uint16_t row = 0; row < count; ++row)
			{
				if (cond_nulls[row] == 0 && cond[row] != 0)
				{
					if (then_nulls[row] != 0)
					{
						out_nulls[row] = 1;
						continue;
					}
					output[row] = then_vals[row];
				}
				else
				{
					output[row] = else_len == 0 ? VecStringRef{0, 0, 0}
						: out.store_string_bytes(else_ptr, else_len);
				}
				out_nulls[row] = 0;
			}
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
			for (uint16_t row = 0; row < count; ++row)
			{
				const bool take_then = cond_nulls[row] == 0 && cond[row] != 0;
				const uint8_t *src_nulls = take_then ? then_nulls : else_nulls;
				const VecStringRef *src_vals = take_then ? then_vals : else_vals;
				if (src_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					continue;
				}
				output[row] = src_vals[row];
				out_nulls[row] = 0;
			}
			return;
		}

		case ProjectOp::STRING_CONST:
		{
			VecStringRef *const output = out.string_columns[step.out_chunk_slot];
			if (step.in_a_chunk_slot != 0)
			{
				std::memset(out_nulls, 1, count);
				return;
			}
			const uint64_t packed = static_cast<uint64_t>(step.const_value);
			const uint32_t off = static_cast<uint32_t>(packed & 0xFFFFFFFFu);
			const uint32_t len = static_cast<uint32_t>(packed >> 32);
			if (len > 0 && off + len > string_consts.size())
				elog(ERROR, "pg_yaap: STRING_CONST string_consts out of bounds");
			const char *ptr = len > 0 ? (string_consts.data() + off) : "";
			std::memset(out_nulls, 0, count);
			const VecStringRef val = (len == 0) ? VecStringRef{0, 0, 0} : out.store_string_bytes(ptr, len);
			for (uint16_t row = 0; row < count; ++row)
				output[row] = val;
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
			for (uint16_t row = 0; row < count; ++row)
			{
				if (in_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					continue;
				}
				const VecStringRef &ref = input[row];
				const char *const lhs = out.get_string_ptr(ref);
				if (lhs == nullptr && ref.len != 0)
				{
					out_nulls[row] = 1;
					continue;
				}
				const bool match = MatchSqlLikePattern(lhs != nullptr ? lhs : "", ref.len, pat, pat_len, case_insensitive);
				output[row] = (negate ? !match : match) ? 1 : 0;
				out_nulls[row] = 0;
			}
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
			for (uint16_t row = 0; row < count; ++row)
			{
				if (l_nulls[row] != 0 || r_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					continue;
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
			}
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
			for (uint16_t row = 0; row < count; ++row)
			{
				if (in_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					continue;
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
			}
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
			for (uint16_t row = 0; row < count; ++row)
			{
				if (l_nulls[row] != 0 || r_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					continue;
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
			}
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
			for (uint16_t row = 0; row < count; ++row)
			{
				if (in_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					continue;
				}
				output[row] = ExtractTimestampField(input[row], field_code);
				out_nulls[row] = 0;
			}
			return;
		}

		case ProjectOp::EXTRACT_FIELD_FROM_DATE:
		{
			const uint8_t *const in_nulls = out.nulls[step.in_a_chunk_slot];
			const bool from_int64 = (step.const_value == 1);
			const int32_t *const input32 = out.int32_columns[step.in_a_chunk_slot];
			const int64_t *const input64 = out.int64_columns[step.in_a_chunk_slot];
			int64_t *const output = out.int64_columns[step.out_chunk_slot];
			out.clear_wide128(step.out_chunk_slot);
			const uint8_t field_code = step.in_b_chunk_slot;
			for (uint16_t row = 0; row < count; ++row)
			{
				if (in_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					continue;
				}
				const int32_t d = from_int64 ? static_cast<int32_t>(input64[row]) : input32[row];
				output[row] = ExtractDateField(d, field_code);
				out_nulls[row] = 0;
			}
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
			for (uint16_t row = 0; row < count; ++row)
			{
				if (in_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					continue;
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
			}
			return;
		}

		case ProjectOp::NUMERIC_ROUND:
		{
			const uint8_t *const in_nulls = out.nulls[step.in_a_chunk_slot];
			const int input_scale = static_cast<int>(step.in_b_chunk_slot);
			const int target_digits = static_cast<int>(step.const_value);
			out.clear_wide128(step.out_chunk_slot);
			for (uint16_t row = 0; row < count; ++row)
			{
				if (in_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					continue;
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
			}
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
			for (uint16_t row = 0; row < count; ++row)
			{
				if (in_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					continue;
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
			}
			return;
		}

		case ProjectOp::NUMERIC_ABS:
		{
			const uint8_t *const in_nulls = out.nulls[step.in_a_chunk_slot];
			out.clear_wide128(step.out_chunk_slot);
			for (uint16_t row = 0; row < count; ++row)
			{
				if (in_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					continue;
				}
				const NumericWideInt v = out.get_wide128(step.in_a_chunk_slot, row);
				StoreWideOrInt64(out, step.out_chunk_slot, row, v < WideIntFromInt64(0) ? -v : v);
				out_nulls[row] = 0;
			}
			return;
		}

		case ProjectOp::COALESCE_INT64:
		{
			const uint8_t *const a_nulls = out.nulls[step.in_a_chunk_slot];
			const uint8_t *const b_nulls = out.nulls[step.in_b_chunk_slot];
			const bool wide = out.has_wide128(step.in_a_chunk_slot) || out.has_wide128(step.in_b_chunk_slot);
			if (!wide)
				out.clear_wide128(step.out_chunk_slot);
			for (uint16_t row = 0; row < count; ++row)
			{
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
			}
			return;
		}

		case ProjectOp::NULLIF_INT64:
		{
			const uint8_t *const a_nulls = out.nulls[step.in_a_chunk_slot];
			const uint8_t *const b_nulls = out.nulls[step.in_b_chunk_slot];
			const bool wide = out.has_wide128(step.in_a_chunk_slot) || out.has_wide128(step.in_b_chunk_slot);
			if (!wide)
				out.clear_wide128(step.out_chunk_slot);
			for (uint16_t row = 0; row < count; ++row)
			{
				if (a_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					continue;
				}
				if (b_nulls[row] == 0 &&
					out.get_wide128(step.in_a_chunk_slot, row) == out.get_wide128(step.in_b_chunk_slot, row))
				{
					out_nulls[row] = 1;
					continue;
				}
				if (wide)
					out.set_wide128(step.out_chunk_slot, row, out.get_wide128(step.in_a_chunk_slot, row));
				else
					out.int64_columns[step.out_chunk_slot][row] = out.int64_columns[step.in_a_chunk_slot][row];
				out_nulls[row] = 0;
			}
			return;
		}

		case ProjectOp::CONST_NULL_INT64:
		{
			out.clear_wide128(step.out_chunk_slot);
			std::memset(out_nulls, 1, count);
			std::memset(out.string_columns[step.out_chunk_slot], 0, count * sizeof(VecStringRef));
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
			for (uint16_t row = 0; row < count; ++row)
			{
				if (in_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					continue;
				}
				const VecStringRef &ref = input[row];
				const char *ptr = out.get_string_ptr(ref);
				if (ptr == nullptr && ref.len != 0)
				{
					out_nulls[row] = 1;
					continue;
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
			}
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
			for (uint16_t row = 0; row < count; ++row)
			{
				if (in_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					continue;
				}
				const VecStringRef &ref = input[row];
				if (from_len == 0 || ref.len < from_len)
				{
					output[row] = ref;
					out_nulls[row] = 0;
					continue;
				}
				const char *ptr = out.get_string_ptr(ref);
				if (ptr == nullptr && ref.len != 0)
				{
					out_nulls[row] = 1;
					continue;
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
					continue;
				}
				if (pos < ref.len)
					buf.append(ptr + pos, ref.len - pos);
				output[row] = buf.empty() ? VecStringRef{0, 0, 0}
					: out.store_string_bytes(buf.data(), static_cast<uint32_t>(buf.size()));
				out_nulls[row] = 0;
			}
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
			for (uint16_t row = 0; row < count; ++row)
			{
				if (in_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					continue;
				}
				const VecStringRef &ref = input[row];
				if (ref.len == 0)
				{
					output[row] = VecStringRef{0, 0, 0};
					out_nulls[row] = 0;
					continue;
				}
				const char *ptr = out.get_string_ptr(ref);
				if (ptr == nullptr)
				{
					out_nulls[row] = 1;
					continue;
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
			}
			return;
		}

		case ProjectOp::STRING_SUBSTRING:
		{
			const uint8_t *const in_nulls = out.nulls[step.in_a_chunk_slot];
			const VecStringRef *const input = out.string_columns[step.in_a_chunk_slot];
			VecStringRef *const output = out.string_columns[step.out_chunk_slot];
			const int32_t raw_start = static_cast<int32_t>(static_cast<uint64_t>(step.const_value) & 0xFFFFFFFFu);
			const int32_t raw_len = static_cast<int32_t>(static_cast<uint64_t>(step.const_value) >> 32);
			for (uint16_t row = 0; row < count; ++row)
			{
				if (in_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					continue;
				}
				const VecStringRef &ref = input[row];
				const char *ptr = out.get_string_ptr(ref);
				if (ptr == nullptr && ref.len != 0)
				{
					out_nulls[row] = 1;
					continue;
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
					continue;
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
			}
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
			for (uint16_t row = 0; row < count; ++row)
			{
				if (l_nulls[row] != 0 || r_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					continue;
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
			}
			return;
		}

		case ProjectOp::COALESCE_STRING:
		{
			const uint8_t *const a_nulls = out.nulls[step.in_a_chunk_slot];
			const uint8_t *const b_nulls = out.nulls[step.in_b_chunk_slot];
			const VecStringRef *const acol = out.string_columns[step.in_a_chunk_slot];
			const VecStringRef *const bcol = out.string_columns[step.in_b_chunk_slot];
			VecStringRef *const output = out.string_columns[step.out_chunk_slot];
			for (uint16_t row = 0; row < count; ++row)
			{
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
			}
			return;
		}

		case ProjectOp::IS_NULL_VAR:
		case ProjectOp::IS_NOT_NULL_VAR:
		{
			const uint8_t *const in_nulls = out.nulls[step.in_a_chunk_slot];
			int64_t *const output = out.int64_columns[step.out_chunk_slot];
			out.clear_wide128(step.out_chunk_slot);
			const bool want_null = (step.op == ProjectOp::IS_NULL_VAR);
			std::memset(out_nulls, 0, count);
			for (uint16_t row = 0; row < count; ++row)
				output[row] = ((in_nulls[row] != 0) == want_null) ? 1 : 0;
			return;
		}

		case ProjectOp::NUMERIC_MOD_VAR_VAR:
		{
			const uint8_t *const left_nulls = out.nulls[step.in_a_chunk_slot];
			const uint8_t *const right_nulls = out.nulls[step.in_b_chunk_slot];
			if (out.has_wide128(step.in_a_chunk_slot) || out.has_wide128(step.in_b_chunk_slot))
			{
				for (uint16_t row = 0; row < count; ++row)
				{
					if ((left_nulls[row] != 0) || (right_nulls[row] != 0))
					{
						out_nulls[row] = 1;
						continue;
					}
					const NumericWideInt denom = out.get_wide128(step.in_b_chunk_slot, row);
					if (denom == WideIntFromInt64(0))
						ereport(ERROR, (errcode(ERRCODE_DIVISION_BY_ZERO), errmsg("division by zero")));
					out.set_wide128(step.out_chunk_slot, row,
						out.get_wide128(step.in_a_chunk_slot, row) % denom);
					out_nulls[row] = 0;
				}
				return;
			}
			out.clear_wide128(step.out_chunk_slot);
			const int64_t *const left = out.int64_columns[step.in_a_chunk_slot];
			const int64_t *const right = out.int64_columns[step.in_b_chunk_slot];
			int64_t *const output = out.int64_columns[step.out_chunk_slot];
			for (uint16_t row = 0; row < count; ++row)
			{
				if ((left_nulls[row] != 0) || (right_nulls[row] != 0))
				{
					out_nulls[row] = 1;
					continue;
				}
				const int64_t denom = right[row];
				if (denom == 0)
					ereport(ERROR, (errcode(ERRCODE_DIVISION_BY_ZERO), errmsg("division by zero")));
				output[row] = (left[row] == INT64_MIN && denom == -1) ? 0 : (left[row] % denom);
				out_nulls[row] = 0;
			}
			return;
		}

		case ProjectOp::INT_TO_STRING:
		{
			const uint8_t *const in_nulls = out.nulls[step.in_a_chunk_slot];
			const int64_t *const input = out.int64_columns[step.in_a_chunk_slot];
			VecStringRef *const output = out.string_columns[step.out_chunk_slot];
			const int scale = static_cast<int>(step.in_b_chunk_slot);
			char buf[64];
			for (uint16_t row = 0; row < count; ++row)
			{
				if (in_nulls[row] != 0)
				{
					out_nulls[row] = 1;
					continue;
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
			}
			return;
		}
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
	if (chunk.count == 0)
		return OperatorResultType::NEED_MORE_INPUT;
	if (chunk.has_any_dictionary())
		chunk.flatten();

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
		out.reset();
		return OperatorResultType::NEED_MORE_INPUT;
	}
	out = in;
	const OperatorResultType res = ExecuteInPlace(ctx, out, state);
	op_state.current_input_drained = (res == OperatorResultType::HAVE_MORE_OUTPUT);
	return res;
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
