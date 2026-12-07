#pragma once

#include <cstdint>
#include <cstring>

namespace yaap::core {

/* PostgreSQL Interval layout: {int64 time; int32 day; int32 month;} (16 bytes). */
inline __int128
IntervalToSpan128(const char *bytes, uint32_t len) noexcept
{
	if (bytes == nullptr || len != 16)
		return 0;
	int64_t time = 0;
	int32_t day = 0;
	int32_t month = 0;
	std::memcpy(&time, bytes, sizeof(time));
	std::memcpy(&day, bytes + 8, sizeof(day));
	std::memcpy(&month, bytes + 12, sizeof(month));
	const int64_t days = static_cast<int64_t>(month) * INT64_C(30) + static_cast<int64_t>(day);
	return static_cast<__int128>(time) +
		   static_cast<__int128>(days) * static_cast<__int128>(86400000000LL);
}

inline int
CompareIntervalBytes(const char *a, uint32_t alen, const char *b, uint32_t blen) noexcept
{
	const __int128 sa = IntervalToSpan128(a, alen);
	const __int128 sb = IntervalToSpan128(b, blen);
	return (sa > sb) - (sa < sb);
}

inline uint64_t
HashIntervalBytes(const char *bytes, uint32_t len) noexcept
{
	const __int128 span = IntervalToSpan128(bytes, len);
	const uint64_t lo = static_cast<uint64_t>(span);
	const uint64_t hi = static_cast<uint64_t>(static_cast<unsigned __int128>(span) >> 64);
	uint64_t h = lo ^ (hi * UINT64_C(0x9e3779b97f4a7c15));
	h ^= h >> 30;
	h *= UINT64_C(0xbf58476d1ce4e5b9);
	h ^= h >> 27;
	h *= UINT64_C(0x94d049bb133111eb);
	h ^= h >> 31;
	return h;
}

/* PostgreSQL TimeTzADT layout: {int64 time; int32 zone;} (first 12 bytes). */
inline int
CompareTimetzBytes(const char *a, uint32_t alen, const char *b, uint32_t blen) noexcept
{
	if (a == nullptr || b == nullptr || alen < 12 || blen < 12)
		return 0;
	int64_t time1 = 0;
	int32_t zone1 = 0;
	int64_t time2 = 0;
	int32_t zone2 = 0;
	std::memcpy(&time1, a, sizeof(time1));
	std::memcpy(&zone1, a + 8, sizeof(zone1));
	std::memcpy(&time2, b, sizeof(time2));
	std::memcpy(&zone2, b + 8, sizeof(zone2));
	const int64_t t1 = time1 + static_cast<int64_t>(zone1) * INT64_C(1000000);
	const int64_t t2 = time2 + static_cast<int64_t>(zone2) * INT64_C(1000000);
	if (t1 != t2)
		return (t1 > t2) ? 1 : -1;
	return (zone1 > zone2) ? 1 : ((zone1 < zone2) ? -1 : 0);
}

}  // namespace yaap::core
