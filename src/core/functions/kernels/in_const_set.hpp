#pragma once

#include "types/decimal.hpp"

#include <cstdint>
#include <cstring>

namespace yaap::core::kernels {

enum class InConstSetElemKind : uint8_t {
	INT64 = 0,
	INT128 = 1,
	BYTES = 2,
};

struct InConstSetHeader {
	uint32_t table_mask = 0;   /* (power-of-two capacity) - 1, 0 when table_cap == 0 */
	uint32_t table_cap = 0;    /* 0 when elem_count == 0, else power of 2 >= 8 */
	uint32_t elem_count = 0;
	uint8_t  elem_kind = static_cast<uint8_t>(InConstSetElemKind::INT64);
	uint8_t  is_not_in = 0;    /* 0 = IN (OR of =), 1 = NOT IN (AND of <>) */
	uint8_t  has_null = 0;     /* 1 if constant set contained at least one NULL */
	uint8_t  rtrim_spaces = 0; /* 1 for BPCHAR trailing ASCII space trimming */
};

static_assert(sizeof(InConstSetHeader) == 16, "InConstSetHeader must remain 16 bytes");

struct InConstSetBytesSlot {
	uint32_t hash = 0;
	uint32_t byte_off = 0; /* offset from start of string bytes blob */
	uint32_t byte_len = 0;
};

static_assert(sizeof(InConstSetBytesSlot) == 12, "InConstSetBytesSlot must remain 12 bytes");

inline uint64_t
InConstHash64(uint64_t x) noexcept
{
	x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
	x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
	x ^= (x >> 31);
	return x;
}

inline uint64_t
InConstHashWide128(NumericWideInt v) noexcept
{
	const uint64_t lo = WideIntLow64(v);
	const uint64_t hi = static_cast<uint64_t>(WideIntHigh64(v));
	return InConstHash64(lo ^ InConstHash64(hi + 0x9e3779b97f4a7c15ULL));
}

inline uint32_t
InConstHashBytes(const char *p, uint32_t len) noexcept
{
	uint64_t h = 14695981039346656037ULL;
	for (uint32_t i = 0; i < len; ++i)
	{
		h ^= static_cast<uint64_t>(static_cast<uint8_t>(p[i]));
		h *= 1099511628211ULL;
	}
	const uint64_t mixed = InConstHash64(h ^ static_cast<uint64_t>(len));
	return static_cast<uint32_t>(mixed ^ (mixed >> 32));
}

inline uint32_t
InConstRtrimmedLen(const char *p, uint32_t len) noexcept
{
	while (len > 0 && p[len - 1] == ' ')
		--len;
	return len;
}

}  // namespace yaap::core::kernels
