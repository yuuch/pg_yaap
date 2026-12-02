#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace yaap::core {

static constexpr int kDefaultNumericPrecision = 18;
static constexpr int kDefaultNumericScale = 3;

enum class VecNumericWidth : uint8_t {
	None = 0,
	Int64 = 1,
	Wide128 = 2
};

#if defined(__SIZEOF_INT128__)
using NumericWideInt = __int128_t;

inline NumericWideInt
MakeWideIntBits(uint64_t lo, uint64_t hi) noexcept
{
	return (((NumericWideInt) ((__int128_t) ((int64_t) hi))) << 64) |
		   (NumericWideInt) lo;
}

inline uint64_t
WideIntLow64(NumericWideInt value) noexcept
{
	return static_cast<uint64_t>(value);
}

inline int64_t
WideIntHigh64(NumericWideInt value) noexcept
{
	return static_cast<int64_t>(((__int128_t) value) >> 64);
}
#else
struct NumericWideInt {
	uint64_t lo;
	int64_t hi;

	constexpr NumericWideInt() : lo(0), hi(0) {}
	constexpr NumericWideInt(int64_t value)
		: lo(static_cast<uint64_t>(value)), hi(value < 0 ? -1 : 0) {}
	constexpr NumericWideInt(uint64_t lo_bits, int64_t hi_bits)
		: lo(lo_bits), hi(hi_bits) {}
};

inline NumericWideInt
MakeWideIntBits(uint64_t lo, uint64_t hi) noexcept
{
	return NumericWideInt(lo, static_cast<int64_t>(hi));
}

inline uint64_t
WideIntLow64(NumericWideInt value) noexcept
{
	return value.lo;
}

inline int64_t
WideIntHigh64(NumericWideInt value) noexcept
{
	return value.hi;
}

inline void
Mul64Wide(uint64_t left, uint64_t right, uint64_t *hi, uint64_t *lo) noexcept
{
	uint64_t left_lo = static_cast<uint32_t>(left);
	uint64_t left_hi = left >> 32;
	uint64_t right_lo = static_cast<uint32_t>(right);
	uint64_t right_hi = right >> 32;
	uint64_t prod_ll = left_lo * right_lo;
	uint64_t prod_lh = left_lo * right_hi;
	uint64_t prod_hl = left_hi * right_lo;
	uint64_t prod_hh = left_hi * right_hi;
	uint64_t middle = (prod_ll >> 32) + static_cast<uint32_t>(prod_lh) +
					  static_cast<uint32_t>(prod_hl);
	*lo = (middle << 32) | static_cast<uint32_t>(prod_ll);
	*hi = prod_hh + (prod_lh >> 32) + (prod_hl >> 32) + (middle >> 32);
}

inline bool
operator==(const NumericWideInt &left, const NumericWideInt &right) noexcept
{
	return left.hi == right.hi && left.lo == right.lo;
}

inline bool
operator!=(const NumericWideInt &left, const NumericWideInt &right) noexcept
{
	return !(left == right);
}

inline bool
operator<(const NumericWideInt &left, const NumericWideInt &right) noexcept
{
	if (left.hi != right.hi)
		return left.hi < right.hi;
	return left.lo < right.lo;
}

inline bool
operator<=(const NumericWideInt &left, const NumericWideInt &right) noexcept
{
	return !(right < left);
}

inline bool
operator>(const NumericWideInt &left, const NumericWideInt &right) noexcept
{
	return right < left;
}

inline bool
operator>=(const NumericWideInt &left, const NumericWideInt &right) noexcept
{
	return !(left < right);
}

inline NumericWideInt
operator-(const NumericWideInt &value) noexcept
{
	uint64_t lo = ~value.lo + 1;
	uint64_t hi = ~(static_cast<uint64_t>(value.hi)) + (lo == 0 ? 1 : 0);
	return MakeWideIntBits(lo, hi);
}

inline NumericWideInt
operator+(const NumericWideInt &left, const NumericWideInt &right) noexcept
{
	uint64_t lo = left.lo + right.lo;
	uint64_t carry = (lo < left.lo) ? 1 : 0;
	uint64_t hi = static_cast<uint64_t>(left.hi) + static_cast<uint64_t>(right.hi) + carry;
	return MakeWideIntBits(lo, hi);
}

inline NumericWideInt
operator-(const NumericWideInt &left, const NumericWideInt &right) noexcept
{
	uint64_t lo = left.lo - right.lo;
	uint64_t borrow = (left.lo < right.lo) ? 1 : 0;
	uint64_t hi = static_cast<uint64_t>(left.hi) - static_cast<uint64_t>(right.hi) - borrow;
	return MakeWideIntBits(lo, hi);
}

inline NumericWideInt
operator*(const NumericWideInt &left, const NumericWideInt &right) noexcept
{
	uint64_t prod_hi = 0, prod_lo = 0;
	uint64_t cross1_hi = 0, cross1_lo = 0;
	uint64_t cross2_hi = 0, cross2_lo = 0;
	Mul64Wide(left.lo, right.lo, &prod_hi, &prod_lo);
	Mul64Wide(left.lo, static_cast<uint64_t>(right.hi), &cross1_hi, &cross1_lo);
	Mul64Wide(static_cast<uint64_t>(left.hi), right.lo, &cross2_hi, &cross2_lo);
	uint64_t hi = prod_hi + cross1_lo + cross2_lo;
	return MakeWideIntBits(prod_lo, hi);
}

inline NumericWideInt &
operator+=(NumericWideInt &left, const NumericWideInt &right) noexcept
{
	left = left + right;
	return left;
}

inline NumericWideInt &
operator-=(NumericWideInt &left, const NumericWideInt &right) noexcept
{
	left = left - right;
	return left;
}

inline NumericWideInt &
operator*=(NumericWideInt &left, const NumericWideInt &right) noexcept
{
	left = left * right;
	return left;
}
#endif

inline constexpr NumericWideInt
WideIntFromInt64(int64_t value) noexcept
{
	return NumericWideInt(value);
}

inline bool
WideIntFitsInt64(NumericWideInt value) noexcept
{
	return value >= WideIntFromInt64(std::numeric_limits<int64_t>::min()) &&
		   value <= WideIntFromInt64(std::numeric_limits<int64_t>::max());
}

inline int64_t
WideIntToInt64Checked(NumericWideInt value, const char *what)
{
	if (!WideIntFitsInt64(value))
		throw std::overflow_error(std::string("pg_yaap ") + (what ? what : "value") + " exceeds int64 range");
#if defined(__SIZEOF_INT128__)
	return static_cast<int64_t>(value);
#else
	return static_cast<int64_t>(value.lo);
#endif
}

inline NumericWideInt
WideIntMul(NumericWideInt left, NumericWideInt right) noexcept
{
	return left * right;
}

bool Pow10Int64(int exp, int64_t &out) noexcept;
NumericWideInt Pow10WideInt(int exp);
NumericWideInt RescaleWideIntUp(NumericWideInt value, int delta_scale);
bool RescaleInt64Constant(int64_t value, int8_t from_scale, int8_t to_scale, int64_t &out) noexcept;
int CountDecimalDigitsInt64(int64_t value) noexcept;
std::string FormatWideIntDecimal(NumericWideInt value, int scale);
bool ParseDecimalStringScaled(const std::string &text,
							  int8_t target_scale,
							  bool auto_scale,
							  int8_t &out_scale,
							  int64_t &out_i64,
							  NumericWideInt &out_wide,
							  bool &out_is_wide);

inline VecNumericWidth
WidthForNumericPrecision(int precision) noexcept
{
	if (precision <= 0)
		return VecNumericWidth::None;
	return precision <= 18 ? VecNumericWidth::Int64 : VecNumericWidth::Wide128;
}

}  // namespace yaap::core
