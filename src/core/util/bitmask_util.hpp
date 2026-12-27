#pragma once

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <span>

namespace yaap::core::bitmask_util {

/* Pack 8 strictly 0/1 bytes into an 8-bit bitmask (MSB trick). */
inline uint8_t
PackBoolBytes8(uint64_t x) noexcept
{
#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
	return static_cast<uint8_t>((x * 0x0102040810204080ULL) >> 56);
#else
	uint8_t mask = 0;
	const uint8_t *p = reinterpret_cast<const uint8_t *>(&x);
	for (uint8_t i = 0; i < 8; ++i)
	{
		if (p[i] != 0)
			mask |= static_cast<uint8_t>(1u << i);
	}
	return mask;
#endif
}

/* Pack 64 strictly 0/1 bytes into a 64-bit bitmask. */
inline uint64_t
PackBoolBytes64(const uint8_t *__restrict bytes) noexcept
{
#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
	uint64_t mask = 0;
	for (int g = 0; g < 8; ++g)
	{
		uint64_t x = 0;
		std::memcpy(&x, bytes + g * 8, sizeof(x));
		mask |= static_cast<uint64_t>(PackBoolBytes8(x)) << (g * 8);
	}
	return mask;
#else
	uint64_t mask = 0;
	for (int i = 0; i < 64; ++i)
	{
		if (bytes[i] != 0)
			mask |= (uint64_t{1} << i);
	}
	return mask;
#endif
}

/* Normalize and pack 8 arbitrary bytes (non-zero => 1, zero => 0) into 8 bits. */
inline uint8_t
SwarPackNonZeroBytes8(uint64_t raw) noexcept
{
#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
	if (raw == 0)
		return 0;
	const uint64_t lo7 = raw & 0x7F7F7F7F7F7F7F7FULL;
	const uint64_t nz_msb = ((lo7 + 0x7F7F7F7F7F7F7F7FULL) | raw) & 0x8080808080808080ULL;
	const uint64_t chunk01 = nz_msb >> 7;
	return static_cast<uint8_t>((chunk01 * 0x0102040810204080ULL) >> 56);
#else
	uint8_t mask = 0;
	const uint8_t *p = reinterpret_cast<const uint8_t *>(&raw);
	for (uint8_t i = 0; i < 8; ++i)
	{
		if (p[i] != 0)
			mask |= static_cast<uint8_t>(1u << i);
	}
	return mask;
#endif
}

inline bool
AnyNonZero64(const uint8_t *__restrict bytes) noexcept
{
	uint8_t acc = 0;
	for (int i = 0; i < 64; ++i)
		acc |= bytes[i];
	return acc != 0;
}

inline bool
AnyNonZero(const uint8_t *__restrict bytes, uint16_t count) noexcept
{
	if (count == 0 || bytes == nullptr)
		return false;
	uint8_t acc = 0;
	for (uint16_t i = 0; i < count; ++i)
		acc |= bytes[i];
	return acc != 0;
}

inline bool
AnyNonZero(std::span<const uint8_t> bytes) noexcept
{
	uint8_t acc = 0;
	for (uint8_t b : bytes)
		acc |= b;
	return acc != 0;
}

inline uint64_t
PackNonZeroBytes64(const uint8_t *__restrict bytes, uint16_t limit) noexcept
{
	if (limit == 64u)
	{
		if (!AnyNonZero64(bytes))
			return 0;
		alignas(64) uint8_t norm[64];
		for (int i = 0; i < 64; ++i)
			norm[i] = bytes[i] != 0 ? 1u : 0u;
		return PackBoolBytes64(norm);
	}

	uint64_t mask = 0;
	uint16_t bit = 0;
	for (; bit + 8u <= limit; bit += 8u)
	{
		uint64_t chunk8 = 0;
		std::memcpy(&chunk8, bytes + bit, sizeof(chunk8));
		mask |= static_cast<uint64_t>(SwarPackNonZeroBytes8(chunk8)) << bit;
	}
	for (; bit < limit; ++bit)
	{
		if (bytes[bit] != 0)
			mask |= (uint64_t{1} << bit);
	}
	return mask;
}

inline void
UnpackMask8ToBytes(uint8_t mask8, uint8_t *dst) noexcept
{
#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
	const uint64_t bcast = static_cast<uint64_t>(mask8) * 0x0101010101010101ULL;
	const uint64_t iso = bcast & 0x8040201008040201ULL;
	const uint64_t out8 =
		((iso + 0x7F7F7F7F7F7F7F7FULL) & 0x8080808080808080ULL) >> 7;
	std::memcpy(dst, &out8, sizeof(out8));
#else
	for (uint8_t i = 0; i < 8; ++i)
		dst[i] = static_cast<uint8_t>((mask8 >> i) & 1u);
#endif
}

/* Extract set bit positions [0..lim) of `mask` (with `lim <= 64`) into `out_sel`,
 * adding `base` to each position and advancing `out_n`. */
inline void
ExtractMask64ToSel(uint64_t mask,
				   uint16_t base,
				   uint16_t lim,
				   uint16_t *__restrict out_sel,
				   uint16_t &out_n) noexcept
{
	if (lim < 64u)
		mask &= ((uint64_t{1} << lim) - 1u);
	if (mask == 0)
		return;
	if (lim == 64u && mask == ~uint64_t{0})
	{
		uint16_t *__restrict dst = out_sel + out_n;
		for (uint16_t j = 0; j < 64u; ++j)
			dst[j] = static_cast<uint16_t>(base + j);
		out_n = static_cast<uint16_t>(out_n + 64u);
		return;
	}
	while (mask != 0)
	{
		out_sel[out_n++] = static_cast<uint16_t>(base + static_cast<uint16_t>(std::countr_zero(mask)));
		mask &= (mask - 1u);
	}
}

}  // namespace yaap::core::bitmask_util
