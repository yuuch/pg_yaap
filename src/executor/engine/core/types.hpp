#pragma once

#include <memory>
#include <limits>
#include <new>
#include <utility>
#include <vector>
#include <unordered_map>
#include <queue>
#include <cstdint>
#include <cstring>
#include <string>

extern "C" {
#include "postgres.h"
#include "utils/rel.h"
#include "access/heapam.h"
#include "access/htup_details.h"
#include "access/relscan.h"
#include "access/tableam.h"
#include "access/tupdesc_details.h"
#include "nodes/plannodes.h"
#include "executor/executor.h"
#include "jit/jit.h"
#include "storage/bufmgr.h"
#include "storage/buffile.h"
#include "storage/read_stream.h"
#include "catalog/pg_type_d.h"
#include "nodes/makefuncs.h"
#include "utils/builtins.h"
#include "utils/numeric.h"
#include "access/visibilitymap.h"
#include "optimizer/optimizer.h"
}

#include "adapter/postgres/types/pg_numeric_layout.h"
#include "types/decimal.hpp"

namespace pg_yaap
{

static constexpr uint16_t DEFAULT_CHUNK_SIZE = 2048;
static constexpr int MAX_REGISTERS = 64;
static constexpr int DEFAULT_NUMERIC_SCALE = yaap::core::kDefaultNumericScale;
static constexpr int VOLVEC_DEC_DIGITS = yaap::adapter::postgres::kPgNumericDecDigits;
static constexpr int VOLVEC_NBASE = yaap::adapter::postgres::kPgNumericNBase;

using yaap::core::VecNumericWidth;
using yaap::core::NumericWideInt;
using yaap::core::MakeWideIntBits;
using yaap::core::WideIntLow64;
using yaap::core::WideIntHigh64;
using yaap::core::WideIntFromInt64;
using yaap::core::WideIntFitsInt64;
using yaap::core::WideIntMul;
using yaap::core::CountDecimalDigitsInt64;
using yaap::core::WidthForNumericPrecision;

static inline int64_t
WideIntToInt64Checked(NumericWideInt value, const char *what)
{
	if (!WideIntFitsInt64(value))
		elog(ERROR, "pg_yaap %s exceeds int64 range", what);
	return static_cast<int64_t>(WideIntLow64(value));
}

/* PostgreSQL's NUMERIC NaN / Infinity, as numeric_in builds it. */
static inline Numeric
MakePgNumericSpecial(yaap::core::DecimalSpecial kind)
{
	const char *text = (kind == yaap::core::DecimalSpecial::kNaN)    ? "NaN"
						: (kind == yaap::core::DecimalSpecial::kPosInf) ? "Infinity"
																		 : "-Infinity";
	return DatumGetNumeric(DirectFunctionCall3(numeric_in,
		CStringGetDatum(text),
		ObjectIdGetDatum(InvalidOid),
		Int32GetDatum(-1)));
}

static inline Numeric
WideIntToNumeric(NumericWideInt value, int scale)
{
	if (yaap::core::IsDecimalSpecial(value))
		return MakePgNumericSpecial(yaap::core::DecimalClassify(value));
	if (WideIntFitsInt64(value))
		return int64_div_fast_to_numeric(static_cast<int64_t>(WideIntLow64(value)), scale);

	char buf[80];
	char digits[48];
	int ndigits = 0;
	bool neg = value < WideIntFromInt64(0);
#if defined(__SIZEOF_INT128__)
	unsigned __int128 mag = neg
		? (unsigned __int128) (-(value + (NumericWideInt) 1)) + (unsigned __int128) 1u
		: (unsigned __int128) value;
	if (mag == 0)
		digits[ndigits++] = '0';
	else
	{
		while (mag > 0)
		{
			digits[ndigits++] = (char) ('0' + (int) (mag % 10u));
			mag /= 10u;
		}
	}
#else
	NumericWideInt abs_val = neg ? -value : value;
	uint64_t hi = (uint64_t) abs_val.hi;
	uint64_t lo = abs_val.lo;
	if (hi == 0 && lo == 0)
		digits[ndigits++] = '0';
	else
	{
		while (hi != 0 || lo != 0)
		{
			uint64_t rem = hi % 10u;
			hi /= 10u;
			uint64_t hi_word = (rem << 32) | (lo >> 32);
			uint64_t q_hi = hi_word / 10u;
			rem = hi_word % 10u;
			uint64_t lo_word = (rem << 32) | (lo & 0xFFFFFFFFULL);
			uint64_t q_lo = lo_word / 10u;
			rem = lo_word % 10u;
			lo = (q_hi << 32) | q_lo;
			digits[ndigits++] = (char) ('0' + (int) rem);
		}
	}
#endif
	int pos = 0;
	if (neg)
		buf[pos++] = '-';
	if (scale <= 0)
	{
		for (int i = ndigits - 1; i >= 0; --i)
			buf[pos++] = digits[i];
	}
	else if (ndigits <= scale)
	{
		buf[pos++] = '0';
		buf[pos++] = '.';
		for (int i = 0; i < scale - ndigits; ++i)
			buf[pos++] = '0';
		for (int i = ndigits - 1; i >= 0; --i)
			buf[pos++] = digits[i];
	}
	else
	{
		for (int i = ndigits - 1; i >= scale; --i)
			buf[pos++] = digits[i];
		buf[pos++] = '.';
		for (int i = scale - 1; i >= 0; --i)
			buf[pos++] = digits[i];
	}
	buf[pos] = '\0';
	return DatumGetNumeric(DirectFunctionCall3(numeric_in,
		CStringGetDatum(buf),
		ObjectIdGetDatum(InvalidOid),
		Int32GetDatum(-1)));
}

static inline NumericWideInt
RescaleWideIntUp(NumericWideInt value, int delta_scale)
{
	static const int64_t kPowers[] = {
		INT64CONST(1),
		INT64CONST(10),
		INT64CONST(100),
		INT64CONST(1000),
		INT64CONST(10000),
		INT64CONST(100000),
		INT64CONST(1000000),
		INT64CONST(10000000),
		INT64CONST(100000000),
		INT64CONST(1000000000),
		INT64CONST(10000000000),
		INT64CONST(100000000000),
		INT64CONST(1000000000000),
		INT64CONST(10000000000000),
		INT64CONST(100000000000000),
		INT64CONST(1000000000000000),
		INT64CONST(10000000000000000),
		INT64CONST(100000000000000000),
		INT64CONST(1000000000000000000)
	};

	if (delta_scale <= 0)
		return value;
	if (delta_scale >= (int) lengthof(kPowers))
		elog(ERROR, "pg_yaap rescale delta %d exceeds supported range", delta_scale);
	return WideIntMul(value, WideIntFromInt64(kPowers[delta_scale]));
}

using VolVecNumericShort = yaap::adapter::postgres::PgNumericShort;
using VolVecNumericLong = yaap::adapter::postgres::PgNumericLong;

static inline int
GetNumericScaleFromTypmod(int32 typmod) noexcept
{
	return yaap::adapter::postgres::PgGetNumericScaleFromTypmod(typmod);
}

static inline int
GetNumericPrecisionFromTypmod(int32 typmod) noexcept
{
	return yaap::adapter::postgres::PgGetNumericPrecisionFromTypmod(typmod);
}

static inline bool
VolVecNumericHeaderIsShort(const void *datum_ptr) noexcept
{
	return yaap::adapter::postgres::PgNumericHeaderIsShort(datum_ptr);
}

static inline bool
VolVecNumericIsSpecial(const void *datum_ptr) noexcept
{
	return yaap::adapter::postgres::PgNumericIsSpecial(datum_ptr);
}

static inline int
VolVecNumericDscale(const void *datum_ptr) noexcept
{
	return yaap::adapter::postgres::PgNumericDscale(datum_ptr);
}

static inline int
VolVecNumericWeight(const void *datum_ptr) noexcept
{
	return yaap::adapter::postgres::PgNumericWeight(datum_ptr);
}

static inline bool
VolVecNumericNegative(const void *datum_ptr) noexcept
{
	return yaap::adapter::postgres::PgNumericNegative(datum_ptr);
}

static inline int
VolVecNumericHeaderSize(const void *datum_ptr) noexcept
{
	return yaap::adapter::postgres::PgNumericHeaderSize(datum_ptr);
}

static inline const int16 *
VolVecNumericDigits(const void *datum_ptr) noexcept
{
	return yaap::adapter::postgres::PgNumericDigits(datum_ptr);
}

static inline int
VolVecNumericNDigits(const void *datum_ptr) noexcept
{
	return yaap::adapter::postgres::PgNumericNDigits(datum_ptr);
}

static inline bool
TryFastNumericToScaledInt64(Datum value, int target_scale, int64_t *out) noexcept
{
	return yaap::adapter::postgres::TryFastNumericToScaledInt64(value, target_scale, out);
}

static inline bool
TryFastNumericToScaledWideInt(Datum value, int target_scale, NumericWideInt *out) noexcept
{
	return yaap::adapter::postgres::TryFastNumericToScaledWideInt(value, target_scale, out);
}

} // namespace pg_yaap
