#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace yaap::core {

static constexpr int kDefaultNumericPrecision = 18;
static constexpr int kDefaultNumericScale = 3;

inline constexpr int8_t
ComputeAvgDecimalScale(int in_prec, int in_scale, bool is_decimal_input) noexcept
{
	if (!is_decimal_input)
		return 16;
	if (in_scale > 18)
		return static_cast<int8_t>(in_scale);
	const int in_int = (in_prec > in_scale) ? (in_prec - in_scale) : 0;
	const int desired = (in_scale + 4 > 16) ? (in_scale + 4) : 16;
	const int desired_clamped = (desired < 18) ? desired : 18;
	const int headroom_scale = (38 - in_int > in_scale + 4) ? (38 - in_int) : (in_scale + 4);
	const int safe_scale = (desired_clamped < headroom_scale) ? desired_clamped : headroom_scale;
	return static_cast<int8_t>((safe_scale < 18) ? safe_scale : 18);
}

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
	return static_cast<NumericWideInt>(
		(static_cast<unsigned __int128>(hi) << 64) |
		static_cast<unsigned __int128>(lo));
}

inline uint64_t
WideIntLow64(NumericWideInt value) noexcept
{
	return static_cast<uint64_t>(value);
}

inline int64_t
WideIntHigh64(NumericWideInt value) noexcept
{
	return static_cast<int64_t>(static_cast<unsigned __int128>(value) >> 64);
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

/*
 * Special NUMERIC values (-Infinity, Infinity, NaN) of a DECIMAL value.
 *
 * PostgreSQL's NUMERIC has them: EXTRACT(year FROM 'infinity'::timestamp) is
 * Infinity, a column holds 'NaN'.  Each DECIMAL bank codes them as the integers
 * just outside every representable finite number, so the plain signed integer
 * order is PostgreSQL's order (-Infinity < finite < Infinity < NaN) and NaN
 * equals NaN.  Sorts, comparisons of equally scaled operands, GROUP BY /
 * DISTINCT / hash joins and MIN / MAX therefore need no special casing; only
 * arithmetic, casts and SUM / AVG look at the codes.
 *
 *   128-bit bank:  -Infinity = INT128_MIN,  Infinity = INT128_MAX - 1,
 *                  NaN = INT128_MAX
 *   64-bit bank:   -Infinity = INT64_MIN + 1,  Infinity = INT64_MAX - 2,
 *                  NaN = INT64_MAX - 1
 *
 * The 64-bit bank keeps INT64_MIN and INT64_MAX unused because the 8-byte
 * MIN_NUMERIC / MAX_NUMERIC aggregate states use them as "no value yet".
 * A finite DECIMAL(18, s) is below 10^18 in magnitude and the arithmetic is
 * overflow checked, so an ordinary value can never look special.
 */
enum class DecimalSpecial : uint8_t {
	kNone = 0,
	kNegInf = 1,
	kPosInf = 2,
	kNaN = 3,
};

#if defined(__SIZEOF_INT128__)
inline constexpr NumericWideInt kDecimalNegInfinity =
	static_cast<NumericWideInt>(static_cast<unsigned __int128>(1) << 127);
inline constexpr NumericWideInt kDecimalInfinity =
	static_cast<NumericWideInt>((~static_cast<unsigned __int128>(0) >> 1) - 1);
inline constexpr NumericWideInt kDecimalNaN =
	static_cast<NumericWideInt>(~static_cast<unsigned __int128>(0) >> 1);
#else
inline const NumericWideInt kDecimalNegInfinity = MakeWideIntBits(0, INT64_MIN);
inline const NumericWideInt kDecimalInfinity = MakeWideIntBits(UINT64_MAX - 1, INT64_MAX);
inline const NumericWideInt kDecimalNaN = MakeWideIntBits(UINT64_MAX, INT64_MAX);
#endif

inline constexpr int64_t kDecimal64NegInfinity = std::numeric_limits<int64_t>::min() + 1;
inline constexpr int64_t kDecimal64Infinity = std::numeric_limits<int64_t>::max() - 2;
inline constexpr int64_t kDecimal64NaN = std::numeric_limits<int64_t>::max() - 1;

template <typename Bank>
struct DecimalSpecialCodes;

template <>
struct DecimalSpecialCodes<int64_t> {
	static constexpr int64_t kNegInf = kDecimal64NegInfinity;
	static constexpr int64_t kPosInf = kDecimal64Infinity;
	static constexpr int64_t kNaN = kDecimal64NaN;
};

template <>
struct DecimalSpecialCodes<NumericWideInt> {
	static constexpr NumericWideInt kNegInf = kDecimalNegInfinity;
	static constexpr NumericWideInt kPosInf = kDecimalInfinity;
	static constexpr NumericWideInt kNaN = kDecimalNaN;
};

/* Which special value `value` is; kNone for every finite number. */
template <typename Bank>
inline DecimalSpecial
DecimalClassify(Bank value) noexcept
{
	return value <= DecimalSpecialCodes<Bank>::kNegInf
			   ? DecimalSpecial::kNegInf
			   : (value >= DecimalSpecialCodes<Bank>::kPosInf
					  ? (value == DecimalSpecialCodes<Bank>::kNaN ? DecimalSpecial::kNaN
																  : DecimalSpecial::kPosInf)
					  : DecimalSpecial::kNone);
}

/*
 * In the 64-bit bank the three codes are not the extremes of the type: exactly
 * they are special, and INT64_MIN / INT64_MAX stay the finite numbers they
 * always were (below and above the codes).
 */
template <>
inline DecimalSpecial
DecimalClassify<int64_t>(int64_t value) noexcept
{
	return value == kDecimal64NegInfinity ? DecimalSpecial::kNegInf
		   : value == kDecimal64Infinity ? DecimalSpecial::kPosInf
		   : value == kDecimal64NaN ? DecimalSpecial::kNaN
		   : DecimalSpecial::kNone;
}

template <typename Bank>
inline bool
IsDecimalSpecial(Bank value) noexcept
{
	return DecimalClassify(value) != DecimalSpecial::kNone;
}

constexpr bool
IsDecimalInfinity(NumericWideInt value) noexcept
{
	return value == kDecimalInfinity || value == kDecimalNegInfinity;
}

constexpr bool
IsDecimalNaN(NumericWideInt value) noexcept
{
	return value == kDecimalNaN;
}

constexpr NumericWideInt
DecimalInfinity(bool positive) noexcept
{
	return positive ? kDecimalInfinity : kDecimalNegInfinity;
}

constexpr NumericWideInt
DecimalSpecialValue(DecimalSpecial kind) noexcept
{
	return kind == DecimalSpecial::kNaN ? kDecimalNaN : DecimalInfinity(kind == DecimalSpecial::kPosInf);
}

/* 64-bit bank -> 128-bit bank: a special code becomes the 128-bit code of the
 * same value.  Numeric widening alone would turn it into a huge finite number. */
inline NumericWideInt
DecimalWiden(int64_t value) noexcept
{
	const DecimalSpecial kind = DecimalClassify(value);
	return kind == DecimalSpecial::kNone ? WideIntFromInt64(value) : DecimalSpecialValue(kind);
}

/* A finite 64-bit-bank value (clear of the special codes and sentinel limits). */
inline bool
Decimal64IsFinite(int64_t value) noexcept
{
	return value > kDecimal64NegInfinity && value < kDecimal64Infinity;
}

/*
 * A number computed in the 128-bit bank (a DECIMAL kernel works there) can be
 * stored in a bank only if it fits strictly between the bank's special codes.
 * In the 64-bit bank this also excludes INT64_MIN and INT64_MAX so the 8-byte
 * MIN_NUMERIC / MAX_NUMERIC aggregate states can reserve them as sentinels
 * without colliding with finite numbers or special codes.  A finite
 * DECIMAL(18, s) is below 10^18 in magnitude, so these checks only reject
 * out-of-range values (>= ~9.22e18); producers raise instead of storing them.
 */
inline bool
DecimalFitsBank64(NumericWideInt value) noexcept
{
	return value > WideIntFromInt64(kDecimal64NegInfinity) &&
		   value < WideIntFromInt64(kDecimal64Infinity);
}

inline bool
DecimalFitsBank128(NumericWideInt value) noexcept
{
	return value > kDecimalNegInfinity && value < kDecimalInfinity;
}

/*
 * Query-wide marker: has this query produced a special NUMERIC value yet?
 *
 * It starts false, is set (once) by the code that decodes or computes the first
 * special value and is shared by every process of the query.  While it is
 * false no DECIMAL vector can hold a special value, so the DECIMAL kernels skip
 * their special-value handling without looking at any per-vector property.
 * A thread attaches to the shared word of its query (Attach); before that, and
 * in code that never attaches, the marker is kept per thread.
 */
namespace decimal_special {
void Attach(uint32_t *shared_flag) noexcept;
void Detach() noexcept;

/* RAII guard that attaches to a query's shared flag and restores/detaches on
 * scope exit (nesting-safe).  Note: PostgreSQL PG_RE_THROW() longjmps over
 * C++ destructors, so PG_CATCH blocks must still call Detach() explicitly. */
class ScopedAttach {
public:
	explicit ScopedAttach(uint32_t *shared_flag) noexcept;
	~ScopedAttach() noexcept;
	ScopedAttach(const ScopedAttach &) = delete;
	ScopedAttach &operator=(const ScopedAttach &) = delete;

private:
	uint32_t *prev_shared_flag_ = nullptr;
	uint32_t prev_thread_flag_ = 0;
};

/* A special value was produced: sticky for the rest of the query. */
void Note() noexcept;
bool Seen() noexcept;
}  // namespace decimal_special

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

/*
 * 10^exp for 0 <= exp <= 18, from a table and without a call: the DECIMAL
 * division kernel needs it for every row (the dividend is brought to the scale
 * of the quotient), and there it sat between two other calls per row.
 */
inline NumericWideInt
Pow10WideSmall(int exp) noexcept
{
	static constexpr int64_t kPow10[] = {
		1,                    10,                    100,                     1000,
		10000,                100000,                1000000,                 10000000,
		100000000,            1000000000,            10000000000,             100000000000,
		1000000000000,        10000000000000,        100000000000000,         1000000000000000,
		10000000000000000,    100000000000000000,    1000000000000000000};
	return WideIntFromInt64(kPow10[exp]);
}
bool RescaleInt64Constant(int64_t value, int8_t from_scale, int8_t to_scale, int64_t &out) noexcept;
int CountDecimalDigitsInt64(int64_t value) noexcept;
/* Renders Infinity / -Infinity / NaN the way PostgreSQL's numeric_out does. */
std::string FormatWideIntDecimal(NumericWideInt value, int scale);
std::string FormatDecimalSpecial(DecimalSpecial kind);
/*
 * PostgreSQL numeric_in: after optional surrounding spaces it reads "nan", or
 * with an optional sign "inf" or "infinity", case-insensitively, as the special
 * value.  Returns false for every other input (digits, "-nan", trailing junk).
 */
bool ParseDecimalSpecial(const std::string &text, DecimalSpecial &out_kind);
bool ParseDecimalStringScaled(const std::string &text,
							  int8_t target_scale,
							  bool auto_scale,
							  int8_t &out_scale,
							  int64_t &out_i64,
							  NumericWideInt &out_wide,
							  bool &out_is_wide,
							  bool *out_overflow = nullptr);

inline VecNumericWidth
WidthForNumericPrecision(int precision) noexcept
{
	if (precision <= 0)
		return VecNumericWidth::None;
	return precision <= 18 ? VecNumericWidth::Int64 : VecNumericWidth::Wide128;
}

}  // namespace yaap::core
