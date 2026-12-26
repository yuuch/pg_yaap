#pragma once

/*
 * core/types/varnumeric_compare.hpp
 *
 * Self-contained total-order comparison and canonical hashing for the
 * VARNUMERIC compact base-10000 wire payload (matching PostgreSQL's detoasted
 * numeric varlena body format without requiring any PG backend headers):
 *   - Special header (bits [15:14] == 11): nibble 0xF = -Inf, 0xD = +Inf, else NaN.
 *   - Short header   (bits [15:14] == 10): 2-byte header (bit 13 = sign, bits [6:0] = signed weight).
 *   - Long header    (bits [15:14] == 00/01): 4-byte header (0x4000 = negative, int16 weight at +2).
 *   - Followed by little-endian int16 base-10000 digits (NBASE = 10000, DEC_DIGITS = 4).
 */

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace yaap::core {

namespace varnumeric_detail {

inline constexpr uint16_t kVarNumericWireSignMask      = 0xC000u;
inline constexpr uint16_t kVarNumericWireSpecialTag    = 0xC000u;
inline constexpr uint16_t kVarNumericWireShortTag      = 0x8000u;
inline constexpr uint16_t kVarNumericWireLongNegTag    = 0x4000u;
inline constexpr uint16_t kVarNumericWireShortNegBit   = 0x2000u;
inline constexpr uint16_t kVarNumericWireShortWtMask   = 0x003Fu;
inline constexpr uint16_t kVarNumericWireShortWtSign   = 0x0040u;
inline constexpr uint16_t kVarNumericWirePosInfNibble  = 0xDu;
inline constexpr uint16_t kVarNumericWireNegInfNibble  = 0xFu;

struct ParsedVarNumericView {
	/* Total-order rank class:
	 *  -2 = -Infinity
	 *  -1 = negative finite
	 *   0 = zero
	 *  +1 = positive finite
	 *  +2 = +Infinity
	 *  +3 = NaN (sorts greatest and equals NaN under SQL/PostgreSQL semantics) */
	int8_t      rank = 0;
	int32_t     weight = 0;
	int32_t     ndigits = 0;
	const char *digits_bytes = nullptr;
};

inline int16_t
LoadDigitI16(const char *digits_bytes, int32_t idx) noexcept
{
	int16_t v = 0;
	std::memcpy(&v, digits_bytes + static_cast<size_t>(idx) * sizeof(int16_t), sizeof(v));
	return v;
}

inline ParsedVarNumericView
ParseVarNumericBytes(const char *bytes, uint32_t len) noexcept
{
	ParsedVarNumericView out{};
	if (bytes == nullptr || len < sizeof(uint16_t))
		return out;

	uint16_t hdr = 0;
	std::memcpy(&hdr, bytes, sizeof(hdr));

	bool is_neg = false;
	int32_t weight = 0;
	const char *digits_ptr = nullptr;
	int32_t raw_ndigits = 0;

	if ((hdr & kVarNumericWireSignMask) == kVarNumericWireSpecialTag)
	{
		/* Short-format header with a special-value nibble in the top bits
		 * (wire format of the host's fixed-width numeric short header):
		 *   0xF -> -Infinity, 0xD -> +Infinity, anything else -> NaN.
		 * Finite short headers instead set bit 0x8000 and pack sign/weight
		 * below, so 0xC000 on both top bits can only mean a special value. */
		const uint16_t nibble = static_cast<uint16_t>(hdr >> 12);
		if (nibble == kVarNumericWireNegInfNibble)
			out.rank = -2;
		else if (nibble == kVarNumericWirePosInfNibble)
			out.rank = 2;
		else
			out.rank = 3;
		return out;
	}
	else if ((hdr & kVarNumericWireSignMask) == kVarNumericWireShortTag)
	{
		/* Short header: sign in bit 0x2000, 7-bit two's-complement weight in
		 * bits 0x0040 (weight sign) / 0x003F (weight magnitude); digit array
		 * (base-10000, one int16 each) follows the header immediately. */
		is_neg = (hdr & kVarNumericWireShortNegBit) != 0;
		weight = static_cast<int32_t>(hdr & kVarNumericWireShortWtMask);
		if ((hdr & kVarNumericWireShortWtSign) != 0)
			weight |= ~static_cast<int32_t>(kVarNumericWireShortWtMask);
		digits_ptr = bytes + sizeof(uint16_t);
		raw_ndigits = static_cast<int32_t>((len - sizeof(uint16_t)) / sizeof(int16_t));
	}
	else
	{
		/* Long header: sign flag in bit 0x4000 (set = negative), then an
		 * int16 digit count followed by an int16 weight, then the digit
		 * array.  Digit semantics match the short header. */
		if (len < 2 * sizeof(uint16_t))
			return out;
		is_neg = (hdr & kVarNumericWireSignMask) == kVarNumericWireLongNegTag;
		int16_t w16 = 0;
		std::memcpy(&w16, bytes + sizeof(uint16_t), sizeof(w16));
		weight = static_cast<int32_t>(w16);
		digits_ptr = bytes + 2 * sizeof(uint16_t);
		raw_ndigits = static_cast<int32_t>((len - 2 * sizeof(uint16_t)) / sizeof(int16_t));
	}

	int32_t first = 0;
	while (first < raw_ndigits && LoadDigitI16(digits_ptr, first) == 0)
	{
		++first;
		--weight;
	}
	int32_t last = raw_ndigits;
	while (last > first && LoadDigitI16(digits_ptr, last - 1) == 0)
		--last;

	const int32_t eff_n = last - first;
	if (eff_n <= 0)
	{
		out.rank = 0;
		return out;
	}

	out.rank = is_neg ? -1 : 1;
	out.weight = weight;
	out.ndigits = eff_n;
	out.digits_bytes = digits_ptr + static_cast<size_t>(first) * sizeof(int16_t);
	return out;
}

inline uint64_t
Mix64Word(uint64_t v) noexcept
{
	v ^= v >> 30;
	v *= UINT64_C(0xbf58476d1ce4e5b9);
	v ^= v >> 27;
	v *= UINT64_C(0x94d049bb133111eb);
	v ^= v >> 31;
	return v;
}

}  // namespace varnumeric_detail

inline int
CompareVarNumericBytes(const char *a, uint32_t alen, const char *b, uint32_t blen) noexcept
{
	using namespace varnumeric_detail;
	const ParsedVarNumericView pa = ParseVarNumericBytes(a, alen);
	const ParsedVarNumericView pb = ParseVarNumericBytes(b, blen);

	if (pa.rank != pb.rank)
		return (pa.rank > pb.rank) ? 1 : -1;
	if (pa.rank != 1 && pa.rank != -1)
		return 0;

	int mag_cmp = 0;
	if (pa.weight != pb.weight)
	{
		mag_cmp = (pa.weight > pb.weight) ? 1 : -1;
	}
	else
	{
		const int32_t common = std::min(pa.ndigits, pb.ndigits);
		for (int32_t i = 0; i < common; ++i)
		{
			const int16_t da = LoadDigitI16(pa.digits_bytes, i);
			const int16_t db = LoadDigitI16(pb.digits_bytes, i);
			if (da != db)
			{
				mag_cmp = (da > db) ? 1 : -1;
				break;
			}
		}
		if (mag_cmp == 0 && pa.ndigits != pb.ndigits)
			mag_cmp = (pa.ndigits > pb.ndigits) ? 1 : -1;
	}
	return (pa.rank < 0) ? -mag_cmp : mag_cmp;
}

inline uint64_t
HashVarNumericBytes(const char *bytes, uint32_t len) noexcept
{
	using namespace varnumeric_detail;
	const ParsedVarNumericView p = ParseVarNumericBytes(bytes, len);
	switch (p.rank)
	{
		case -2: return Mix64Word(UINT64_C(0x9e3779b97f4a7c01));
		case  0: return Mix64Word(UINT64_C(0x9e3779b97f4a7c00));
		case  2: return Mix64Word(UINT64_C(0x9e3779b97f4a7c02));
		case  3: return Mix64Word(UINT64_C(0x9e3779b97f4a7c03));
		default: break;
	}

	uint64_t h = Mix64Word(
		(p.rank < 0 ? UINT64_C(0x517cc1b727220a95) : UINT64_C(0x2545f4914f6cdd1d)) ^
		(static_cast<uint64_t>(static_cast<uint32_t>(p.weight)) << 32) ^
		static_cast<uint64_t>(static_cast<uint32_t>(p.ndigits)));

	int32_t i = 0;
	for (; i + 4 <= p.ndigits; i += 4)
	{
		uint64_t chunk = 0;
		std::memcpy(&chunk, p.digits_bytes + static_cast<size_t>(i) * sizeof(int16_t), sizeof(chunk));
		h = Mix64Word(h ^ chunk);
	}
	for (; i < p.ndigits; ++i)
	{
		const uint16_t d = static_cast<uint16_t>(LoadDigitI16(p.digits_bytes, i));
		h = Mix64Word(h ^ (static_cast<uint64_t>(d) + UINT64_C(0x9e3779b97f4a7c15)));
	}
	return h;
}

inline bool
IsVarNumericNaNBytes(const char *bytes, uint32_t len) noexcept
{
	return varnumeric_detail::ParseVarNumericBytes(bytes, len).rank == 3;
}

}  // namespace yaap::core
