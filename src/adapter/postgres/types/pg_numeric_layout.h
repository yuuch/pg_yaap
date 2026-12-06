#pragma once

extern "C" {
#include "postgres.h"
#include "catalog/pg_type_d.h"
#include "fmgr.h"
#include "utils/builtins.h"
#include "utils/lsyscache.h"
#include "utils/numeric.h"
#include "varatt.h"
}

#include "types/decimal.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>

namespace yaap::adapter::postgres {

inline constexpr int kPgNumericDecDigits = 4;
inline constexpr int kPgNumericNBase = 10000;

/*
 * Typmod that governs the on-disk representation of an attribute.
 *
 * A domain column always carries atttypmod = -1; the typmod of its base type
 * lives on the domain itself (pg_type.typtypmod).  TypeBinder::TryBindType
 * peels it with getBaseTypeAndTypmod(), so anything that decodes tuple data
 * has to derive precision/scale from the same value, otherwise the column is
 * decoded at one scale and interpreted at another.  This does a syscache
 * lookup for domain types: callers on a per-row path must precompute.
 */
inline int32_t
PgEffectiveAttTypmod(Oid atttypid, int32_t atttypmod)
{
	int32_t typmod = atttypmod;

	if (typmod < 0 && atttypid != NUMERICOID)
		(void) getBaseTypeAndTypmod(atttypid, &typmod);
	return typmod;
}

struct PgNumericShort
{
	uint16 n_header;
	int16  n_data[FLEXIBLE_ARRAY_MEMBER];
};

struct PgNumericLong
{
	uint16 n_sign_dscale;
	int16  n_weight;
	int16  n_data[FLEXIBLE_ARRAY_MEMBER];
};

inline int
PgGetNumericScaleFromTypmod(int32 typmod) noexcept
{
	if (typmod < static_cast<int32>(VARHDRSZ))
		return yaap::core::kDefaultNumericScale;
	return ((((typmod - VARHDRSZ) & 0x7ff) ^ 1024) - 1024);
}

inline int
PgGetNumericPrecisionFromTypmod(int32 typmod) noexcept
{
	if (typmod < static_cast<int32>(VARHDRSZ))
		return -1;
	return ((typmod - VARHDRSZ) >> 16) & 0xffff;
}

inline bool
PgDecodeNumericTypmod(int32_t typmod, uint8_t &prec, int8_t &scale) noexcept
{
	if (typmod < static_cast<int32_t>(VARHDRSZ))
	{
		prec = static_cast<uint8_t>(yaap::core::kDefaultNumericPrecision);
		scale = static_cast<int8_t>(yaap::core::kDefaultNumericScale);
		return true;
	}
	const uint32_t raw = static_cast<uint32_t>(typmod - VARHDRSZ);
	const int raw_prec = static_cast<int>((raw >> 16) & 0xFFFF);
	const int raw_scale = static_cast<int>(((raw & 0x7FF) ^ 1024) - 1024);
	if (raw_scale < 0 || raw_scale > 18 || raw_prec > 38)
		return false;
	prec = static_cast<uint8_t>(std::max(0, raw_prec));
	scale = static_cast<int8_t>(raw_scale);
	return true;
}

inline int32
PgMakeNumericTypmod(int precision, int scale) noexcept
{
	return ((precision << 16) | (scale & 0x7ff)) + VARHDRSZ;
}

inline bool
PgNumericHeaderIsShort(const void *datum_ptr) noexcept
{
	const auto *num =
		reinterpret_cast<const PgNumericShort *>(VARDATA_ANY(static_cast<const struct varlena *>(datum_ptr)));
	return (num->n_header & 0x8000) != 0;
}

inline bool
PgNumericIsSpecial(const void *datum_ptr) noexcept
{
	const auto *num =
		reinterpret_cast<const PgNumericShort *>(VARDATA_ANY(static_cast<const struct varlena *>(datum_ptr)));
	return (num->n_header & 0xC000) == 0xC000;
}

/*
 * +1 for Infinity, -1 for -Infinity, 0 for anything else (NaN included).
 * PostgreSQL encodes the kind in the sign nibble: NUMERIC_PINF 0xD, NUMERIC_NINF 0xF.
 */
inline int
PgNumericInfinitySign(const void *datum_ptr) noexcept
{
	const void *data = VARDATA_ANY(static_cast<const struct varlena *>(datum_ptr));
	const int nibble = PgNumericHeaderIsShort(datum_ptr)
		? (reinterpret_cast<const PgNumericShort *>(data)->n_header >> 12)
		: (reinterpret_cast<const PgNumericLong *>(data)->n_sign_dscale >> 12);
	if (nibble == 0xD)
		return 1;
	if (nibble == 0xF)
		return -1;
	return 0;
}

inline int
PgNumericDscale(const void *datum_ptr) noexcept
{
	if (PgNumericHeaderIsShort(datum_ptr))
	{
		const auto *num =
			reinterpret_cast<const PgNumericShort *>(VARDATA_ANY(static_cast<const struct varlena *>(datum_ptr)));
		return (num->n_header & 0x1F80) >> 7;
	}

	const auto *num =
		reinterpret_cast<const PgNumericLong *>(VARDATA_ANY(static_cast<const struct varlena *>(datum_ptr)));
	return (num->n_sign_dscale & 0x3FFF);
}

inline int
PgNumericWeight(const void *datum_ptr) noexcept
{
	if (PgNumericHeaderIsShort(datum_ptr))
	{
		const auto *num =
			reinterpret_cast<const PgNumericShort *>(VARDATA_ANY(static_cast<const struct varlena *>(datum_ptr)));
		int weight = num->n_header & 0x003F;
		if ((num->n_header & 0x0040) != 0)
			weight |= ~0x003F;
		return weight;
	}

	const auto *num =
		reinterpret_cast<const PgNumericLong *>(VARDATA_ANY(static_cast<const struct varlena *>(datum_ptr)));
	return num->n_weight;
}

inline bool
PgNumericNegative(const void *datum_ptr) noexcept
{
	if (PgNumericHeaderIsShort(datum_ptr))
	{
		const auto *num =
			reinterpret_cast<const PgNumericShort *>(VARDATA_ANY(static_cast<const struct varlena *>(datum_ptr)));
		return (num->n_header & 0x2000) != 0;
	}

	const auto *num =
		reinterpret_cast<const PgNumericLong *>(VARDATA_ANY(static_cast<const struct varlena *>(datum_ptr)));
	return (num->n_sign_dscale & 0xC000) == 0x4000;
}

inline int
PgNumericHeaderSize(const void *datum_ptr) noexcept
{
	return static_cast<int>(sizeof(uint16)) +
		   (PgNumericHeaderIsShort(datum_ptr) ? 0 : static_cast<int>(sizeof(int16)));
}

inline const int16 *
PgNumericDigits(const void *datum_ptr) noexcept
{
	if (PgNumericHeaderIsShort(datum_ptr))
	{
		const auto *num =
			reinterpret_cast<const PgNumericShort *>(VARDATA_ANY(static_cast<const struct varlena *>(datum_ptr)));
		return num->n_data;
	}

	const auto *num =
		reinterpret_cast<const PgNumericLong *>(VARDATA_ANY(static_cast<const struct varlena *>(datum_ptr)));
	return num->n_data;
}

inline int
PgNumericNDigits(const void *datum_ptr) noexcept
{
	return (VARSIZE_ANY_EXHDR(static_cast<const struct varlena *>(datum_ptr)) -
			PgNumericHeaderSize(datum_ptr)) / static_cast<int>(sizeof(int16));
}

inline bool
TryFastNumericToScaledInt64(Datum value, int target_scale, int64_t *out) noexcept
{
	const void *datum_ptr = DatumGetPointer(value);
	if (out == nullptr || datum_ptr == nullptr)
		return false;
	if (VARATT_IS_EXTENDED(static_cast<const struct varlena *>(datum_ptr)))
		return false;
	if (PgNumericIsSpecial(datum_ptr))
		return false;
	if (target_scale < 0 || target_scale > kPgNumericDecDigits)
		return false;

	const int dscale = PgNumericDscale(datum_ptr);
	if (dscale < 0 || dscale > kPgNumericDecDigits || dscale > target_scale)
		return false;

	const int ndigits = PgNumericNDigits(datum_ptr);
	if (ndigits <= 0)
	{
		*out = 0;
		return true;
	}

	const int16 *digits = PgNumericDigits(datum_ptr);
	const int weight = PgNumericWeight(datum_ptr);
	if (weight > 4 && digits[0] != 0)
		return false;

	const bool is_neg = PgNumericNegative(datum_ptr);
	const uint64_t max_mag = is_neg
		? (static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1ULL)
		: static_cast<uint64_t>(std::numeric_limits<int64_t>::max());

	uint64_t uaccum = 0;
	for (int i = 0; i <= weight; ++i)
	{
		if (uaccum == 0 && i >= ndigits)
			break;
		if (uaccum > max_mag / static_cast<uint64_t>(kPgNumericNBase))
			return false;
		uaccum *= static_cast<uint64_t>(kPgNumericNBase);
		if (i >= 0 && i < ndigits)
		{
			const int16 d = digits[i];
			if (d < 0 || d >= kPgNumericNBase)
				return false;
			if (static_cast<uint64_t>(d) > max_mag - uaccum)
				return false;
			uaccum += static_cast<uint64_t>(d);
		}
	}

	uint64_t scale_factor = 1;
	for (int i = 0; i < target_scale; ++i)
		scale_factor *= 10ULL;
	if (uaccum > max_mag / scale_factor)
		return false;
	uaccum *= scale_factor;

	const int frac_index = weight + 1;
	if (target_scale > 0)
	{
		const int16 frac_digit = (frac_index >= 0 && frac_index < ndigits) ? digits[frac_index] : 0;
		if (frac_digit < 0 || frac_digit >= kPgNumericNBase)
			return false;
		int divisor = 1;
		for (int i = 0; i < kPgNumericDecDigits - target_scale; ++i)
			divisor *= 10;
		if (frac_digit % divisor != 0)
			return false;
		const uint64_t frac_add = static_cast<uint64_t>(frac_digit / divisor);
		if (frac_add > max_mag - uaccum)
			return false;
		uaccum += frac_add;
	}

	for (int i = std::max(frac_index + 1, 0); i < ndigits; ++i)
	{
		if (digits[i] != 0)
			return false;
	}

	if (is_neg)
	{
		*out = (uaccum == max_mag)
			? std::numeric_limits<int64_t>::min()
			: -static_cast<int64_t>(uaccum);
	}
	else
	{
		*out = static_cast<int64_t>(uaccum);
	}
	/* INT64_MIN, INT64_MAX and the three codes next to them are reserved in
	 * the 64-bit decimal bank: a finite number there cannot be stored, so this
	 * is left to the caller's fallback (which reports it out of range). */
	if (!yaap::core::Decimal64IsFinite(*out))
		return false;
	return true;
}

inline bool
TryFastNumericToScaledWideInt(Datum value,
							  int target_scale,
							  yaap::core::NumericWideInt *out) noexcept
{
	const void *datum_ptr = DatumGetPointer(value);
	if (out == nullptr || datum_ptr == nullptr)
		return false;
	if (VARATT_IS_EXTENDED(static_cast<const struct varlena *>(datum_ptr)))
		return false;
	if (PgNumericIsSpecial(datum_ptr))
		return false;
	if (target_scale < 0 || target_scale > 18)
		return false;

	const int ndigits = PgNumericNDigits(datum_ptr);
	if (ndigits <= 0)
	{
		*out = yaap::core::WideIntFromInt64(0);
		return true;
	}

	const int16 *digits = PgNumericDigits(datum_ptr);
	const int weight = PgNumericWeight(datum_ptr);
	if (weight > 9 && digits[0] != 0)
		return false;

	const bool is_neg = PgNumericNegative(datum_ptr);

#if defined(__SIZEOF_INT128__)
	constexpr unsigned __int128 kMaxAbsWidePos = (static_cast<unsigned __int128>(1) << 127) - 1u;
	const unsigned __int128 max_mag = is_neg ? (kMaxAbsWidePos + 1u) : kMaxAbsWidePos;

	unsigned __int128 uaccum = 0;
	for (int i = 0; i <= weight; ++i)
	{
		if (uaccum == 0 && i >= ndigits)
			break;
		if (uaccum > max_mag / static_cast<unsigned __int128>(kPgNumericNBase))
			return false;
		uaccum *= static_cast<unsigned __int128>(kPgNumericNBase);
		if (i >= 0 && i < ndigits)
		{
			const int16 d = digits[i];
			if (d < 0 || d >= kPgNumericNBase)
				return false;
			if (static_cast<unsigned __int128>(d) > max_mag - uaccum)
				return false;
			uaccum += static_cast<unsigned __int128>(d);
		}
	}

	unsigned __int128 scale_factor = 1;
	for (int i = 0; i < target_scale; ++i)
		scale_factor *= 10u;
	if (uaccum > max_mag / scale_factor)
		return false;
	uaccum *= scale_factor;

	int remaining_scale = target_scale;
	const int processed_groups = (target_scale + kPgNumericDecDigits - 1) / kPgNumericDecDigits;
	for (int i = 0; i < processed_groups; ++i)
	{
		const int group_exp = -1 - i;
		const int digit_index = weight - group_exp;
		const int16 digit = (digit_index >= 0 && digit_index < ndigits) ? digits[digit_index] : 0;
		if (digit < 0 || digit >= kPgNumericNBase)
			return false;
		const int take = std::min(remaining_scale, kPgNumericDecDigits);
		const int drop = kPgNumericDecDigits - take;
		int64_t divisor = 1;
		for (int j = 0; j < drop; ++j)
			divisor *= 10;
		if (digit % divisor != 0)
			return false;
		uint64_t contrib = static_cast<uint64_t>(digit / divisor);
		for (int j = 0; j < remaining_scale - take; ++j)
			contrib *= 10ULL;
		if (static_cast<unsigned __int128>(contrib) > max_mag - uaccum)
			return false;
		uaccum += static_cast<unsigned __int128>(contrib);
		remaining_scale -= take;
	}

	for (int i = std::max(weight + 1 + processed_groups, 0); i < ndigits; ++i)
	{
		if (digits[i] != 0)
			return false;
	}

	if (is_neg)
	{
		if (uaccum == kMaxAbsWidePos + 1u)
			*out = -static_cast<yaap::core::NumericWideInt>(kMaxAbsWidePos) -
				   static_cast<yaap::core::NumericWideInt>(1);
		else
			*out = -static_cast<yaap::core::NumericWideInt>(uaccum);
	}
	else
	{
		*out = static_cast<yaap::core::NumericWideInt>(uaccum);
	}
	/* Likewise for the 128-bit bank (its special codes are INT128_MIN and the
	 * two largest values): a number of 39 digits may reach them. */
	if (yaap::core::IsDecimalSpecial(*out))
		return false;
	return true;
#else
	(void) is_neg;
	return false;
#endif
}

/* PostgreSQL's NUMERIC NaN / Infinity, as numeric_in builds it. */
inline Numeric
MakePgNumericSpecial(yaap::core::DecimalSpecial kind)
{
	const char *text = (kind == yaap::core::DecimalSpecial::kNaN)     ? "NaN"
					   : (kind == yaap::core::DecimalSpecial::kPosInf) ? "Infinity"
																	   : "-Infinity";
	return DatumGetNumeric(DirectFunctionCall3(numeric_in,
		CStringGetDatum(text),
		ObjectIdGetDatum(InvalidOid),
		Int32GetDatum(-1)));
}

inline Numeric
WideIntToNumeric(yaap::core::NumericWideInt value, int scale)
{
	if (yaap::core::IsDecimalSpecial(value))
		return MakePgNumericSpecial(yaap::core::DecimalClassify(value));
	if (yaap::core::WideIntFitsInt64(value))
		return int64_div_fast_to_numeric(static_cast<int64_t>(yaap::core::WideIntLow64(value)), scale);

	char buf[80];
	char digits[48];
	int ndigits = 0;
	const bool neg = value < yaap::core::WideIntFromInt64(0);
#if defined(__SIZEOF_INT128__)
	unsigned __int128 mag = neg
		? (unsigned __int128) (-(value + (yaap::core::NumericWideInt) 1)) + (unsigned __int128) 1u
		: (unsigned __int128) value;
	if (mag == 0)
	{
		digits[ndigits++] = '0';
	}
	else
	{
		while (mag > 0)
		{
			digits[ndigits++] = (char) ('0' + (int) (mag % 10u));
			mag /= 10u;
		}
	}
#else
	yaap::core::NumericWideInt abs_val = neg ? -value : value;
	uint64_t hi = (uint64_t) abs_val.hi;
	uint64_t lo = abs_val.lo;
	if (hi == 0 && lo == 0)
	{
		digits[ndigits++] = '0';
	}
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

}  // namespace yaap::adapter::postgres
