#pragma once

extern "C" {
#include "postgres.h"
#include "catalog/pg_type_d.h"
#include "fmgr.h"
#include "utils/builtins.h"
#include "utils/lsyscache.h"
#include "utils/numeric.h"
#include "postgres/compat/pg_compat.h"
}

#include "postgres/compat/pg_cpp_guard.hpp"
#include "postgres/types/pg_codec_spec.hpp"
#include "types/decimal.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>

namespace yaap::postgres {

static_assert(kPgVarHdrSz == VARHDRSZ, "kPgVarHdrSz must match PostgreSQL VARHDRSZ");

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
	{
		InvokePgKernelCall([&]() {
			(void) getBaseTypeAndTypmod(atttypid, &typmod);
		});
	}
	return typmod;
}

inline uint16
PgNumericLoadU16Unaligned(const void *p) noexcept
{
	uint16 v = 0;
	std::memcpy(&v, p, sizeof(v));
	return v;
}

inline int16
PgNumericLoadI16Unaligned(const void *p) noexcept
{
	int16 v = 0;
	std::memcpy(&v, p, sizeof(v));
	return v;
}

inline uint16
PgNumericHeaderWord(const void *datum_ptr) noexcept
{
	return PgNumericLoadU16Unaligned(
		VARDATA_ANY(static_cast<const struct varlena *>(datum_ptr)));
}

inline bool
PgNumericHeaderIsShort(const void *datum_ptr) noexcept
{
	return (PgNumericHeaderWord(datum_ptr) & 0x8000) != 0;
}

inline bool
PgNumericIsSpecial(const void *datum_ptr) noexcept
{
	return (PgNumericHeaderWord(datum_ptr) & 0xC000) == 0xC000;
}

/*
 * +1 for Infinity, -1 for -Infinity, 0 for anything else (NaN included).
 * PostgreSQL encodes the kind in the sign nibble: NUMERIC_PINF 0xD, NUMERIC_NINF 0xF.
 */
inline int
PgNumericInfinitySign(const void *datum_ptr) noexcept
{
	const int nibble = static_cast<int>(PgNumericHeaderWord(datum_ptr) >> 12);
	if (nibble == 0xD)
		return 1;
	if (nibble == 0xF)
		return -1;
	return 0;
}

inline int
PgNumericDscale(const void *datum_ptr) noexcept
{
	const uint16 hdr = PgNumericHeaderWord(datum_ptr);
	if ((hdr & 0x8000) != 0)
		return (hdr & 0x1F80) >> 7;
	return (hdr & 0x3FFF);
}

inline int
PgNumericWeight(const void *datum_ptr) noexcept
{
	const char *data = VARDATA_ANY(static_cast<const struct varlena *>(datum_ptr));
	const uint16 hdr = PgNumericLoadU16Unaligned(data);
	if ((hdr & 0x8000) != 0)
	{
		int weight = hdr & 0x003F;
		if ((hdr & 0x0040) != 0)
			weight |= ~0x003F;
		return weight;
	}
	return static_cast<int>(PgNumericLoadI16Unaligned(data + sizeof(uint16)));
}

inline bool
PgNumericNegative(const void *datum_ptr) noexcept
{
	const uint16 hdr = PgNumericHeaderWord(datum_ptr);
	if ((hdr & 0x8000) != 0)
		return (hdr & 0x2000) != 0;
	return (hdr & 0xC000) == 0x4000;
}

inline int
PgNumericHeaderSize(const void *datum_ptr) noexcept
{
	return static_cast<int>(sizeof(uint16)) +
		   (PgNumericHeaderIsShort(datum_ptr) ? 0 : static_cast<int>(sizeof(int16)));
}

inline const char *
PgNumericDigitsBytes(const void *datum_ptr) noexcept
{
	return VARDATA_ANY(static_cast<const struct varlena *>(datum_ptr)) +
		   PgNumericHeaderSize(datum_ptr);
}

inline int16
PgNumericDigitAt(const char *digits_bytes, int idx) noexcept
{
	return PgNumericLoadI16Unaligned(digits_bytes + static_cast<size_t>(idx) * sizeof(int16));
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
	const auto *vl = reinterpret_cast<const struct varlena *>(DatumGetPointer(value));
	const void *datum_ptr = vl;
	if (out == nullptr || vl == nullptr)
		return false;
	if (VARATT_IS_EXTERNAL(vl) || VARATT_IS_COMPRESSED(vl))
		return false;
	if (PgNumericIsSpecial(datum_ptr))
		return false;
	if (target_scale < 0 || target_scale > kPgNumericDecDigits)
		return false;

	const int dscale = PgNumericDscale(datum_ptr);
	if (dscale < 0)
		return false;

	const int ndigits = PgNumericNDigits(datum_ptr);
	if (ndigits <= 0)
	{
		*out = 0;
		return true;
	}

	const char *digits_bytes = PgNumericDigitsBytes(datum_ptr);
	const int weight = PgNumericWeight(datum_ptr);
	if (weight > 4 && PgNumericDigitAt(digits_bytes, 0) != 0)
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
			const int16 d = PgNumericDigitAt(digits_bytes, i);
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
		const int16 frac_digit = (frac_index >= 0 && frac_index < ndigits)
			? PgNumericDigitAt(digits_bytes, frac_index) : 0;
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

	const int first_tail_digit = (target_scale > 0) ? (frac_index + 1) : frac_index;
	for (int i = std::max(first_tail_digit, 0); i < ndigits; ++i)
	{
		if (PgNumericDigitAt(digits_bytes, i) != 0)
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
	const auto *vl = reinterpret_cast<const struct varlena *>(DatumGetPointer(value));
	const void *datum_ptr = vl;
	if (out == nullptr || vl == nullptr)
		return false;
	if (VARATT_IS_EXTERNAL(vl) || VARATT_IS_COMPRESSED(vl))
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

	const char *digits_bytes = PgNumericDigitsBytes(datum_ptr);
	const int weight = PgNumericWeight(datum_ptr);
	if (weight > 9 && PgNumericDigitAt(digits_bytes, 0) != 0)
		return false;

	const bool is_neg = PgNumericNegative(datum_ptr);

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
			const int16 d = PgNumericDigitAt(digits_bytes, i);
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
		const int16 digit = (digit_index >= 0 && digit_index < ndigits)
			? PgNumericDigitAt(digits_bytes, digit_index) : 0;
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
		if (PgNumericDigitAt(digits_bytes, i) != 0)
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

}  // namespace yaap::postgres
