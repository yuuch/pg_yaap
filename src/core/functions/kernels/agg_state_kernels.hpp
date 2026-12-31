#pragma once

#include "types/decimal.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace yaap::core::agg_kernels {

namespace detail {

inline int64_t
ReadI64(const uint8_t *p) noexcept
{
	int64_t v = 0;
	std::memcpy(&v, p, sizeof(v));
	return v;
}

inline void
WriteI64(uint8_t *p, int64_t v) noexcept
{
	std::memcpy(p, &v, sizeof(v));
}

inline uint64_t
ReadU64(const uint8_t *p) noexcept
{
	uint64_t v = 0;
	std::memcpy(&v, p, sizeof(v));
	return v;
}

inline void
WriteU64(uint8_t *p, uint64_t v) noexcept
{
	std::memcpy(p, &v, sizeof(v));
}

inline NumericWideInt
ReadWide(const uint8_t *p) noexcept
{
	NumericWideInt v{};
	std::memcpy(&v, p, sizeof(v));
	return v;
}

inline void
WriteWide(uint8_t *p, NumericWideInt v) noexcept
{
	std::memcpy(p, &v, sizeof(v));
}

inline double
ReadF64(const uint8_t *p) noexcept
{
	double v = 0.0;
	std::memcpy(&v, p, sizeof(v));
	return v;
}

inline void
WriteF64(uint8_t *p, double v) noexcept
{
	std::memcpy(p, &v, sizeof(v));
}

}  // namespace detail

/*
 * 8-byte integer COUNT state (`COUNT(*)`, `COUNT(col)`, `COUNT(DISTINCT col)`).
 * Uses wrapping unsigned addition to avoid signed overflow UB.
 */
struct CountStateOps {
	static constexpr size_t kStateSize = 8;

	static inline void
	Init(uint8_t *state) noexcept
	{
		detail::WriteI64(state, 0);
	}

	static inline void
	Add(uint8_t *state, int64_t delta = 1) noexcept
	{
		const uint64_t next =
			static_cast<uint64_t>(detail::ReadI64(state)) + static_cast<uint64_t>(delta);
		detail::WriteI64(state, static_cast<int64_t>(next));
	}

	static inline void
	Combine(uint8_t *dst_state, const uint8_t *src_state) noexcept
	{
		Add(dst_state, detail::ReadI64(src_state));
	}

	static inline void
	WriteSingle(uint8_t *state, int64_t val) noexcept
	{
		detail::WriteI64(state, val);
	}

	static inline int64_t
	Finalize(const uint8_t *state) noexcept
	{
		return detail::ReadI64(state);
	}
};

/*
 * 16-byte INT64 SUM state (`{int64_t sum; int64_t count;}`).
 * Uses wrapping unsigned addition so intermediate +/- accumulations never
 * trigger signed integer overflow UB across fast paths or combine order.
 */
struct Int64SumStateOps {
	static constexpr size_t kStateSize = 16;

	static inline void
	Init(uint8_t *state) noexcept
	{
		std::memset(state, 0, kStateSize);
	}

	static inline void
	Add(uint8_t *state, int64_t sum_delta, int64_t count_delta = 1) noexcept
	{
		const uint64_t next_sum =
			static_cast<uint64_t>(detail::ReadI64(state)) + static_cast<uint64_t>(sum_delta);
		const uint64_t next_cnt =
			static_cast<uint64_t>(detail::ReadI64(state + 8)) + static_cast<uint64_t>(count_delta);
		detail::WriteI64(state, static_cast<int64_t>(next_sum));
		detail::WriteI64(state + 8, static_cast<int64_t>(next_cnt));
	}

	static inline void
	Combine(uint8_t *dst_state, const uint8_t *src_state) noexcept
	{
		const int64_t src_cnt = detail::ReadI64(src_state + 8);
		if (src_cnt == 0)
			return;
		Add(dst_state, detail::ReadI64(src_state), src_cnt);
	}

	static inline void
	WriteSingle(uint8_t *state, int64_t val, bool is_null) noexcept
	{
		detail::WriteI64(state, is_null ? 0 : val);
		detail::WriteI64(state + 8, is_null ? 0 : 1);
	}

	static inline bool
	Finalize(const uint8_t *state, int64_t &out_sum) noexcept
	{
		if (detail::ReadI64(state + 8) == 0)
			return false;
		out_sum = detail::ReadI64(state);
		return true;
	}
};

/*
 * 16-byte INT64 MIN/MAX state (`{int64_t val; int64_t has_val;}`) and
 * 8-byte sentinel INT64 MIN/MAX state (`MIN_NUMERIC`/`MAX_NUMERIC`, where
 * `INT64_MAX`/`INT64_MIN` marks uninitialized).
 */
struct Int64MinMaxOps {
	static constexpr size_t kWithFlagStateSize = 16;
	static constexpr size_t kSentinelStateSize = 8;

	static inline void
	InitWithFlag(uint8_t *state) noexcept
	{
		std::memset(state, 0, kWithFlagStateSize);
	}

	static inline void
	UpdateWithFlag(uint8_t *state, int64_t val, bool is_max) noexcept
	{
		const int64_t cur = detail::ReadI64(state);
		const int64_t has_val = detail::ReadI64(state + 8);
		if (has_val == 0 || (is_max ? (val > cur) : (val < cur)))
		{
			detail::WriteI64(state, val);
			detail::WriteI64(state + 8, 1);
		}
	}

	static inline void
	CombineWithFlag(uint8_t *dst_state, const uint8_t *src_state, bool is_max) noexcept
	{
		if (detail::ReadI64(src_state + 8) == 0)
			return;
		UpdateWithFlag(dst_state, detail::ReadI64(src_state), is_max);
	}

	static inline void
	WriteSingleWithFlag(uint8_t *state, int64_t val, bool is_null) noexcept
	{
		detail::WriteI64(state, is_null ? 0 : val);
		detail::WriteI64(state + 8, is_null ? 0 : 1);
	}

	static inline bool
	FinalizeWithFlag(const uint8_t *state, int64_t &out_val) noexcept
	{
		if (detail::ReadI64(state + 8) == 0)
			return false;
		out_val = detail::ReadI64(state);
		return true;
	}

	static constexpr int64_t
	SentinelInitValue(bool is_max) noexcept
	{
		return is_max ? INT64_MIN : INT64_MAX;
	}

	static inline void
	InitSentinel(uint8_t *state, bool is_max) noexcept
	{
		detail::WriteI64(state, SentinelInitValue(is_max));
	}

	static inline void
	UpdateSentinel(uint8_t *state, int64_t val, bool is_max) noexcept
	{
		const int64_t sentinel = SentinelInitValue(is_max);
		const int64_t cur = detail::ReadI64(state);
		if (cur == sentinel || (is_max ? (val > cur) : (val < cur)))
			detail::WriteI64(state, val);
	}

	static inline void
	CombineSentinel(uint8_t *dst_state, const uint8_t *src_state, bool is_max) noexcept
	{
		const int64_t src = detail::ReadI64(src_state);
		if (src == SentinelInitValue(is_max))
			return;
		UpdateSentinel(dst_state, src, is_max);
	}

	static inline bool
	FinalizeSentinel(const uint8_t *state, bool is_max, int64_t &out_val) noexcept
	{
		const int64_t cur = detail::ReadI64(state);
		if (cur == SentinelInitValue(is_max))
			return false;
		out_val = cur;
		return true;
	}
};

/*
 * 24-byte 128-bit MIN/MAX state: `{NumericWideInt val; int64_t has_val;}`.
 */
struct Wide128MinMaxOps {
	static constexpr size_t kStateSize = 24;

	static inline void
	Init(uint8_t *state) noexcept
	{
		std::memset(state, 0, kStateSize);
	}

	static inline void
	Update(uint8_t *state, NumericWideInt val, bool is_max) noexcept
	{
		const int64_t has_val = detail::ReadI64(state + 16);
		if (has_val == 0)
		{
			detail::WriteWide(state, val);
			detail::WriteI64(state + 16, 1);
			return;
		}
		const NumericWideInt cur = detail::ReadWide(state);
		if (is_max ? (val > cur) : (val < cur))
			detail::WriteWide(state, val);
	}

	static inline void
	Combine(uint8_t *dst_state, const uint8_t *src_state, bool is_max) noexcept
	{
		if (detail::ReadI64(src_state + 16) == 0)
			return;
		Update(dst_state, detail::ReadWide(src_state), is_max);
	}

	static inline void
	WriteSingle(uint8_t *state, NumericWideInt val, bool is_null) noexcept
	{
		detail::WriteWide(state, is_null ? WideIntFromInt64(0) : val);
		detail::WriteI64(state + 16, is_null ? 0 : 1);
	}

	static inline bool
	Finalize(const uint8_t *state, NumericWideInt &out_val) noexcept
	{
		if (detail::ReadI64(state + 16) == 0)
			return false;
		out_val = detail::ReadWide(state);
		return true;
	}
};

/*
 * Exact signed 192-bit two's-complement decimal accumulator (`lo + mid*2^64 + hi*2^128`)
 * used by SUM_NUMERIC / AVG_NUMERIC states and window decimal frames so intermediate
 * + / - cancellations never depend on scan or parallel worker combine order.
 */
struct DecimalAccum192 {
	uint64_t lo = 0;
	uint64_t mid = 0;
	int64_t hi = 0;

	static inline DecimalAccum192
	FromWide(NumericWideInt v) noexcept
	{
		DecimalAccum192 r{};
		r.lo = WideIntLow64(v);
		const int64_t top = WideIntHigh64(v);
		r.mid = static_cast<uint64_t>(top);
		r.hi = (top < 0) ? -1 : 0;
		return r;
	}

	inline void
	AddWide(NumericWideInt v) noexcept
	{
		const uint64_t vlo = WideIntLow64(v);
		const int64_t vtop = WideIntHigh64(v);
		AddUnsignedLimbs(vlo, static_cast<uint64_t>(vtop), static_cast<uint64_t>(vtop < 0 ? -1 : 0));
	}

	inline void
	Add(const DecimalAccum192 &other) noexcept
	{
		AddUnsignedLimbs(other.lo, other.mid, static_cast<uint64_t>(other.hi));
	}

	inline bool
	IsNegative() const noexcept
	{
		return hi < 0;
	}

	inline bool
	TryToBank128(NumericWideInt &out) const noexcept
	{
		const int64_t sign_ext = (static_cast<int64_t>(mid) < 0) ? -1 : 0;
		if (hi != sign_ext)
			return false;
		const NumericWideInt v = MakeWideIntBits(lo, mid);
		if (!DecimalFitsBank128(v))
			return false;
		out = v;
		return true;
	}

private:
	inline void
	AddUnsignedLimbs(uint64_t add_lo, uint64_t add_mid, uint64_t add_hi) noexcept
	{
		const uint64_t next_lo = lo + add_lo;
		const uint64_t c0 = (next_lo < lo) ? 1ULL : 0ULL;
		const uint64_t mid1 = mid + add_mid;
		const uint64_t c1a = (mid1 < mid) ? 1ULL : 0ULL;
		const uint64_t next_mid = mid1 + c0;
		const uint64_t c1b = (next_mid < mid1) ? 1ULL : 0ULL;
		lo = next_lo;
		mid = next_mid;
		hi = static_cast<int64_t>(static_cast<uint64_t>(hi) + add_hi + (c1a + c1b));
	}
};

/*
 * 32-byte SUM_NUMERIC / AVG_NUMERIC state:
 *   bytes [0..23]:  DecimalAccum192 (exact signed 192-bit sum of finite inputs)
 *   bytes [24..31]: low 61 bits = finite count, top 3 bits = special flags
 *                   (NaN, +Inf, -Inf)
 */
struct DecimalSumStateOps {
	static constexpr size_t kStateSize = 32;
	static constexpr int64_t kFlagNaN = static_cast<int64_t>(UINT64_C(1) << 63);
	static constexpr int64_t kFlagPosInf = static_cast<int64_t>(UINT64_C(1) << 62);
	static constexpr int64_t kFlagNegInf = static_cast<int64_t>(UINT64_C(1) << 61);
	static constexpr int64_t kCountMask = (INT64_C(1) << 61) - 1;
	static constexpr int64_t kSpecialFlagsMask = kFlagNaN | kFlagPosInf | kFlagNegInf;
	static constexpr int64_t kFlagsMask = kSpecialFlagsMask;

	static inline DecimalAccum192
	ReadAccum192(const uint8_t *state) noexcept
	{
		DecimalAccum192 acc{};
		std::memcpy(&acc, state, sizeof(acc));
		return acc;
	}

	static inline void
	WriteAccum192(uint8_t *state, const DecimalAccum192 &acc) noexcept
	{
		std::memcpy(state, &acc, sizeof(acc));
	}

	static inline int64_t
	FlagOf(NumericWideInt value) noexcept
	{
		switch (DecimalClassify(value))
		{
			case DecimalSpecial::kNaN:    return kFlagNaN;
			case DecimalSpecial::kPosInf: return kFlagPosInf;
			case DecimalSpecial::kNegInf: return kFlagNegInf;
			default:                      return 0;
		}
	}

	static constexpr bool
	HasSpecial(int64_t word) noexcept
	{
		return (word & kSpecialFlagsMask) != 0;
	}

	static constexpr int64_t
	CountOf(int64_t word) noexcept
	{
		return word & kCountMask;
	}

	static constexpr NumericWideInt
	SpecialResult(int64_t word) noexcept
	{
		const bool both_infinities =
			(word & kFlagPosInf) != 0 && (word & kFlagNegInf) != 0;
		if ((word & kFlagNaN) != 0 || both_infinities)
			return kDecimalNaN;
		if ((word & kFlagPosInf) != 0)
			return kDecimalInfinity;
		return kDecimalNegInfinity;
	}

	static inline bool
	TryAverage192(const DecimalAccum192 &sum,
				  int64_t cnt,
				  int64_t scale_factor,
				  bool round_half_away,
				  NumericWideInt &out_res) noexcept
	{
		if (cnt <= 0 || scale_factor <= 0)
			return false;
		const bool neg = sum.IsNegative();
		uint64_t a_lo = sum.lo;
		uint64_t a_mid = sum.mid;
		uint64_t a_hi = static_cast<uint64_t>(sum.hi);
		if (neg)
		{
			const uint64_t nlo = ~a_lo + 1ULL;
			const uint64_t c0 = (nlo == 0ULL) ? 1ULL : 0ULL;
			const uint64_t nmid = ~a_mid + c0;
			const uint64_t c1 = (c0 != 0ULL && nmid == 0ULL) ? 1ULL : 0ULL;
			a_lo = nlo;
			a_mid = nmid;
			a_hi = ~a_hi + c1;
		}
		const uint64_t ucnt = static_cast<uint64_t>(cnt);
		const uint64_t ufactor_u64 = static_cast<uint64_t>(scale_factor);
		if (a_hi >= ucnt)
			return false;
		const unsigned __int128 d1 = (static_cast<unsigned __int128>(a_hi) << 64) | a_mid;
		const uint64_t q_mid = static_cast<uint64_t>(d1 / ucnt);
		const uint64_t r1 = static_cast<uint64_t>(d1 % ucnt);
		const unsigned __int128 d0 = (static_cast<unsigned __int128>(r1) << 64) | a_lo;
		const uint64_t q_lo = static_cast<uint64_t>(d0 / ucnt);
		const uint64_t rem = static_cast<uint64_t>(d0 % ucnt);
		const unsigned __int128 q_whole =
			(static_cast<unsigned __int128>(q_mid) << 64) | q_lo;

		const unsigned __int128 ufactor = static_cast<unsigned __int128>(ufactor_u64);
		unsigned __int128 whole_scaled = 0;
		if (WideUIntMulOverflow(q_whole, ufactor, &whole_scaled))
			return false;
		const unsigned __int128 num = static_cast<unsigned __int128>(rem) * ufactor;
		unsigned __int128 frac = num / ucnt;
		if (round_half_away)
		{
			const uint64_t frac_rem = static_cast<uint64_t>(num % ucnt);
			if (frac_rem >= ucnt - (ucnt >> 1))
				frac += 1;
		}
		unsigned __int128 mag_res = 0;
		if (__builtin_add_overflow(whole_scaled, frac, &mag_res))
			return false;
		const unsigned __int128 max_pos = static_cast<unsigned __int128>(kDecimalInfinity) - 1u;
		const unsigned __int128 max_neg = (static_cast<unsigned __int128>(1) << 127) - 1u;
		if (mag_res > (neg ? max_neg : max_pos))
			return false;
		out_res = (neg && mag_res != 0)
			? -static_cast<NumericWideInt>(mag_res)
			: static_cast<NumericWideInt>(mag_res);
		return DecimalFitsBank128(out_res);
	}

	static inline bool
	TryAverage(NumericWideInt sum,
			   int64_t cnt,
			   int64_t scale_factor,
			   NumericWideInt &out_res) noexcept
	{
		return TryAverage192(
			DecimalAccum192::FromWide(sum), cnt, scale_factor, false, out_res);
	}

	static inline void
	AddFinite(uint8_t *state, NumericWideInt val, int64_t count_delta = 1) noexcept
	{
		DecimalAccum192 acc = ReadAccum192(state);
		acc.AddWide(val);
		WriteAccum192(state, acc);
		const int64_t word = detail::ReadI64(state + 24);
		const int64_t next = ((word & kCountMask) + count_delta) | (word & kFlagsMask);
		detail::WriteI64(state + 24, next);
	}

	static inline void
	AddAccum192(uint8_t *state, const DecimalAccum192 &delta, int64_t count_delta) noexcept
	{
		DecimalAccum192 acc = ReadAccum192(state);
		acc.Add(delta);
		WriteAccum192(state, acc);
		const int64_t word = detail::ReadI64(state + 24);
		const int64_t next = ((word & kCountMask) + count_delta) | (word & kFlagsMask);
		detail::WriteI64(state + 24, next);
	}

	static inline void
	AddCountWord(uint8_t *state, int64_t count_delta, int64_t flag_bits) noexcept
	{
		const int64_t word = detail::ReadI64(state + 24);
		const int64_t next = ((word & kCountMask) + count_delta) | (word & kFlagsMask) | flag_bits;
		detail::WriteI64(state + 24, next);
	}

	static inline void
	AddValue(uint8_t *state, NumericWideInt val) noexcept
	{
		const int64_t flag = FlagOf(val);
		if (flag == 0)
		{
			DecimalAccum192 acc = ReadAccum192(state);
			acc.AddWide(val);
			WriteAccum192(state, acc);
		}
		AddCountWord(state, flag == 0 ? 1 : 0, flag);
	}

	static inline void
	WriteSingle(uint8_t *state, NumericWideInt val, bool is_null) noexcept
	{
		if (is_null)
		{
			std::memset(state, 0, kStateSize);
			return;
		}
		const int64_t flag = FlagOf(val);
		WriteAccum192(state, flag != 0 ? DecimalAccum192{} : DecimalAccum192::FromWide(val));
		detail::WriteI64(state + 24, (flag == 0 ? 1 : 0) | flag);
	}

	static inline void
	Combine(uint8_t *dst_state, const uint8_t *src_state) noexcept
	{
		DecimalAccum192 acc = ReadAccum192(dst_state);
		acc.Add(ReadAccum192(src_state));
		WriteAccum192(dst_state, acc);
		const int64_t src_word = detail::ReadI64(src_state + 24);
		AddCountWord(dst_state, src_word & kCountMask, src_word & kFlagsMask);
	}

	[[nodiscard]] static inline bool
	TryFinalizeSum(const uint8_t *state,
				   bool &out_has_val,
				   bool &out_is_special,
				   NumericWideInt &out_val) noexcept
	{
		const int64_t word = detail::ReadI64(state + 24);
		if (word == 0)
		{
			out_has_val = false;
			out_is_special = false;
			out_val = WideIntFromInt64(0);
			return true;
		}
		out_has_val = true;
		if (HasSpecial(word))
		{
			out_is_special = true;
			out_val = SpecialResult(word);
			return true;
		}
		out_is_special = false;
		return ReadAccum192(state).TryToBank128(out_val);
	}

	[[nodiscard]] static inline bool
	TryFinalizeAvg(const uint8_t *state,
				   int64_t scale_factor,
				   bool &out_has_val,
				   bool &out_is_special,
				   NumericWideInt &out_val) noexcept
	{
		const int64_t word = detail::ReadI64(state + 24);
		if (word == 0)
		{
			out_has_val = false;
			out_is_special = false;
			out_val = WideIntFromInt64(0);
			return true;
		}
		out_has_val = true;
		if (HasSpecial(word))
		{
			out_is_special = true;
			out_val = SpecialResult(word);
			return true;
		}
		out_is_special = false;
		return TryAverage192(
			ReadAccum192(state), CountOf(word), scale_factor, true, out_val);
	}
};

/*
 * 80-byte hybrid exact + Welford STDDEV/VAR state:
 *   bytes [0..7]:   int64_t count
 *   bytes [8..15]:  double mean (Welford fallback)
 *   bytes [16..23]: double m2 (Welford fallback; quiet_NaN if any special NUMERIC value was seen)
 *   bytes [24..31]: uint64_t flags (bit 0 = exact integer path disabled, bit 1 = special seen)
 *   bytes [32..47]: NumericWideInt sum_x (exact signed 128-bit sum of scaled inputs)
 *   bytes [48..79]: uint64_t sum_x2[4] (exact little-endian unsigned 256-bit sum of squares)
 *
 * Zero-initialization via Init() starts with exact integer accumulation enabled
 * so integer/DECIMAL VAR_POP, VAR_SAMP, STDDEV_POP, and STDDEV_SAMP avoid
 * 53-bit IEEE-754 double rounding noise when finalizing to DECIMAL(38, s).
 * If inputs arrive as raw doubles (UpdateFinite) or exceed 128/256-bit exact
 * sums, the state falls back seamlessly to the parallel Welford double path.
 */
struct WelfordStddevStateOps {
	static constexpr size_t kStateSize = 80;
	static constexpr uint64_t kFlagExactDisabled = 1ULL;
	static constexpr uint64_t kFlagHasSpecial = 2ULL;

	static inline unsigned __int128
	AbsU128(NumericWideInt val) noexcept
	{
		return (val < 0)
			? (static_cast<unsigned __int128>(-(val + 1)) + 1u)
			: static_cast<unsigned __int128>(val);
	}

	static inline void
	SquareU128ToU256(unsigned __int128 v, uint64_t out[4]) noexcept
	{
		const uint64_t lo = static_cast<uint64_t>(v);
		const uint64_t hi = static_cast<uint64_t>(v >> 64);
		const unsigned __int128 p0 = static_cast<unsigned __int128>(lo) * lo;
		const unsigned __int128 p1 = static_cast<unsigned __int128>(lo) * hi;
		const unsigned __int128 p2 = static_cast<unsigned __int128>(hi) * hi;
		out[0] = static_cast<uint64_t>(p0);
		const unsigned __int128 s1 =
			(p0 >> 64) + static_cast<uint64_t>(p1) + static_cast<uint64_t>(p1);
		out[1] = static_cast<uint64_t>(s1);
		const unsigned __int128 s2 =
			(s1 >> 64) + (p1 >> 64) + (p1 >> 64) + static_cast<uint64_t>(p2);
		out[2] = static_cast<uint64_t>(s2);
		out[3] = static_cast<uint64_t>((s2 >> 64) + (p2 >> 64));
	}

	static inline bool
	AddU256(uint64_t dst[4], const uint64_t add[4]) noexcept
	{
		unsigned __int128 carry = 0;
		for (int i = 0; i < 4; ++i)
		{
			const unsigned __int128 s =
				static_cast<unsigned __int128>(dst[i]) + add[i] + carry;
			dst[i] = static_cast<uint64_t>(s);
			carry = s >> 64;
		}
		return carry != 0;
	}

	static inline int
	CmpLimbs(const uint64_t *a, const uint64_t *b, int n) noexcept
	{
		for (int i = n - 1; i >= 0; --i)
		{
			if (a[i] != b[i])
				return a[i] < b[i] ? -1 : 1;
		}
		return 0;
	}

	static inline bool
	MulU512ByU64(uint64_t v[8], uint64_t m) noexcept
	{
		unsigned __int128 carry = 0;
		for (int i = 0; i < 8; ++i)
		{
			const unsigned __int128 p =
				static_cast<unsigned __int128>(v[i]) * m + carry;
			v[i] = static_cast<uint64_t>(p);
			carry = p >> 64;
		}
		return carry != 0;
	}

	static inline bool
	MulU512ByPow10(uint64_t v[8], int exp10) noexcept
	{
		static constexpr uint64_t kPow10[19] = {
			1ULL,
			10ULL,
			100ULL,
			1000ULL,
			10000ULL,
			100000ULL,
			1000000ULL,
			10000000ULL,
			100000000ULL,
			1000000000ULL,
			10000000000ULL,
			100000000000ULL,
			1000000000000ULL,
			10000000000000ULL,
			100000000000000ULL,
			1000000000000000ULL,
			10000000000000000ULL,
			100000000000000000ULL,
			1000000000000000000ULL,
		};
		while (exp10 > 0)
		{
			const int step = exp10 > 18 ? 18 : exp10;
			if (MulU512ByU64(v, kPow10[step]))
				return true;
			exp10 -= step;
		}
		return false;
	}

	static inline void
	DivModU512(const uint64_t num[8],
			   const uint64_t den[8],
			   uint64_t q[8],
			   uint64_t rem[8]) noexcept
	{
		std::memset(q, 0, sizeof(uint64_t) * 8);
		std::memset(rem, 0, sizeof(uint64_t) * 8);
		int top_limb = 7;
		while (top_limb >= 0 && num[top_limb] == 0)
			--top_limb;
		if (top_limb < 0)
			return;
		const int top_bit = top_limb * 64 + (63 - __builtin_clzll(num[top_limb]));
		for (int bit = top_bit; bit >= 0; --bit)
		{
			uint64_t carry = (num[bit >> 6] >> (bit & 63)) & 1ULL;
			for (int i = 0; i < 8; ++i)
			{
				const uint64_t next_carry = rem[i] >> 63;
				rem[i] = (rem[i] << 1) | carry;
				carry = next_carry;
			}
			if (carry != 0 || CmpLimbs(rem, den, 8) >= 0)
			{
				uint64_t borrow = 0;
				for (int i = 0; i < 8; ++i)
				{
					const uint64_t r_i = rem[i];
					const uint64_t d_i = den[i];
					const uint64_t sub = r_i - d_i - borrow;
					borrow = (r_i < d_i) || (borrow && r_i == d_i) ? 1ULL : 0ULL;
					rem[i] = sub;
				}
				q[bit >> 6] |= (1ULL << (bit & 63));
			}
		}
	}

	static inline void
	Init(uint8_t *state) noexcept
	{
		std::memset(state, 0, kStateSize);
	}

	static inline void
	MarkSpecial(uint8_t *state) noexcept
	{
		const int64_t count = detail::ReadI64(state) + 1;
		const uint64_t flags = detail::ReadU64(state + 24) | kFlagHasSpecial | kFlagExactDisabled;
		detail::WriteI64(state, count);
		detail::WriteF64(state + 16, std::numeric_limits<double>::quiet_NaN());
		detail::WriteU64(state + 24, flags);
	}

	static inline void
	UpdateWelfordDouble(uint8_t *state, double x) noexcept
	{
		int64_t count = detail::ReadI64(state);
		double mean = detail::ReadF64(state + 8);
		double m2 = detail::ReadF64(state + 16);
		count += 1;
		const double delta = x - mean;
		mean += delta / static_cast<double>(count);
		const double delta2 = x - mean;
		m2 += delta * delta2;
		detail::WriteI64(state, count);
		detail::WriteF64(state + 8, mean);
		detail::WriteF64(state + 16, m2);
	}

	static inline void
	UpdateFinite(uint8_t *state, double x) noexcept
	{
		UpdateWelfordDouble(state, x);
		const uint64_t flags = detail::ReadU64(state + 24) | kFlagExactDisabled;
		detail::WriteU64(state + 24, flags);
	}

	static inline void
	UpdateDecimalFinite(uint8_t *state, NumericWideInt val) noexcept
	{
		UpdateWelfordDouble(state, static_cast<double>(val));
		uint64_t flags = detail::ReadU64(state + 24);
		if ((flags & (kFlagExactDisabled | kFlagHasSpecial)) != 0)
			return;
		NumericWideInt sum_x = detail::ReadWide(state + 32);
		NumericWideInt new_sum_x = 0;
		if (__builtin_add_overflow(sum_x, val, &new_sum_x))
		{
			detail::WriteU64(state + 24, flags | kFlagExactDisabled);
			return;
		}
		uint64_t sum_x2[4];
		std::memcpy(sum_x2, state + 48, sizeof(sum_x2));
		uint64_t sq[4];
		SquareU128ToU256(AbsU128(val), sq);
		if (AddU256(sum_x2, sq))
		{
			detail::WriteU64(state + 24, flags | kFlagExactDisabled);
			return;
		}
		detail::WriteWide(state + 32, new_sum_x);
		std::memcpy(state + 48, sum_x2, sizeof(sum_x2));
	}

	static inline void
	UpdateDecimal(uint8_t *state, NumericWideInt val) noexcept
	{
		if (IsDecimalSpecial(val))
			MarkSpecial(state);
		else
			UpdateDecimalFinite(state, val);
	}

	static inline void
	WriteSingle(uint8_t *state, NumericWideInt val, bool is_null) noexcept
	{
		Init(state);
		if (is_null)
			return;
		if (IsDecimalSpecial(val))
		{
			detail::WriteI64(state, 1);
			detail::WriteF64(state + 8, std::numeric_limits<double>::quiet_NaN());
			detail::WriteF64(state + 16, std::numeric_limits<double>::quiet_NaN());
			detail::WriteU64(state + 24, kFlagHasSpecial | kFlagExactDisabled);
			return;
		}
		UpdateDecimalFinite(state, val);
	}

	static inline void
	Combine(uint8_t *dst_state, const uint8_t *src_state) noexcept
	{
		const int64_t n_b = detail::ReadI64(src_state);
		if (n_b == 0)
			return;
		const double mean_b = detail::ReadF64(src_state + 8);
		const double m2_b = detail::ReadF64(src_state + 16);
		const uint64_t flags_b = detail::ReadU64(src_state + 24);

		const int64_t n_a = detail::ReadI64(dst_state);
		if (n_a == 0)
		{
			std::memcpy(dst_state, src_state, kStateSize);
			return;
		}
		const double mean_a = detail::ReadF64(dst_state + 8);
		const double m2_a = detail::ReadF64(dst_state + 16);
		uint64_t flags_a = detail::ReadU64(dst_state + 24);

		const int64_t n = n_a + n_b;
		const double delta = mean_b - mean_a;
		const double mean = mean_a + delta * (static_cast<double>(n_b) / static_cast<double>(n));
		const double m2 = m2_a + m2_b +
			delta * delta * (static_cast<double>(n_a) * static_cast<double>(n_b) / static_cast<double>(n));
		detail::WriteI64(dst_state, n);
		detail::WriteF64(dst_state + 8, mean);
		detail::WriteF64(dst_state + 16, m2);

		flags_a |= flags_b;
		if ((flags_a & (kFlagExactDisabled | kFlagHasSpecial)) == 0)
		{
			const NumericWideInt sx_a = detail::ReadWide(dst_state + 32);
			const NumericWideInt sx_b = detail::ReadWide(src_state + 32);
			NumericWideInt sx_sum = 0;
			uint64_t sx2_a[4];
			uint64_t sx2_b[4];
			std::memcpy(sx2_a, dst_state + 48, sizeof(sx2_a));
			std::memcpy(sx2_b, src_state + 48, sizeof(sx2_b));
			if (__builtin_add_overflow(sx_a, sx_b, &sx_sum) || AddU256(sx2_a, sx2_b))
			{
				flags_a |= kFlagExactDisabled;
			}
			else
			{
				detail::WriteWide(dst_state + 32, sx_sum);
				std::memcpy(dst_state + 48, sx2_a, sizeof(sx2_a));
			}
		}
		detail::WriteU64(dst_state + 24, flags_a);
	}

	[[nodiscard]] static inline bool
	FinalizeDecimalExact(int64_t count,
						 NumericWideInt sum_x,
						 const uint64_t sum_x2[4],
						 int16_t in_scale,
						 int16_t out_scale,
						 bool is_variance,
						 bool is_sample,
						 bool &out_handled,
						 NumericWideInt &out_val) noexcept
	{
		out_handled = false;
		const uint64_t n = static_cast<uint64_t>(count);
		/* num = n * sum_x2 - sum_x^2 (guaranteed >= 0 by Cauchy-Schwarz). */
		uint64_t num[8]{};
		unsigned __int128 carry = 0;
		for (int i = 0; i < 4; ++i)
		{
			const unsigned __int128 p =
				static_cast<unsigned __int128>(sum_x2[i]) * n + carry;
			num[i] = static_cast<uint64_t>(p);
			carry = p >> 64;
		}
		num[4] = static_cast<uint64_t>(carry);

		uint64_t sx_sq[4];
		SquareU128ToU256(AbsU128(sum_x), sx_sq);
		uint64_t borrow = 0;
		for (int i = 0; i < 4; ++i)
		{
			const uint64_t a = num[i];
			const uint64_t b = sx_sq[i];
			num[i] = a - b - borrow;
			borrow = (a < b) || (borrow && a == b) ? 1ULL : 0ULL;
		}
		if (num[4] < borrow)
			return true;  /* Unexpected underflow: fall back to Welford double */
		num[4] -= borrow;

		const unsigned __int128 denom_u128 =
			static_cast<unsigned __int128>(n) *
			static_cast<unsigned __int128>(is_sample ? (n - 1u) : n);
		uint64_t den[8]{};
		den[0] = static_cast<uint64_t>(denom_u128);
		den[1] = static_cast<uint64_t>(denom_u128 >> 64);

		if (is_variance)
		{
			const int exp10 = static_cast<int>(out_scale) - 2 * static_cast<int>(in_scale);
			if (exp10 > 0)
			{
				if (MulU512ByPow10(num, exp10))
					return true;
			}
			else if (exp10 < 0)
			{
				if (MulU512ByPow10(den, -exp10))
					return true;
			}
			uint64_t q[8]{};
			uint64_t rem[8]{};
			DivModU512(num, den, q, rem);
			/* Round half-up: 2 * rem >= den. */
			uint64_t rem2[8]{};
			uint64_t rcarry = 0;
			for (int i = 0; i < 8; ++i)
			{
				const uint64_t next_c = rem[i] >> 63;
				rem2[i] = (rem[i] << 1) | rcarry;
				rcarry = next_c;
			}
			if (rcarry != 0 || CmpLimbs(rem2, den, 8) >= 0)
			{
				uint64_t c = 1;
				for (int i = 0; i < 8 && c != 0; ++i)
				{
					q[i] += c;
					c = (q[i] == 0) ? 1ULL : 0ULL;
				}
				if (c != 0)
				{
					out_handled = true;
					return false;
				}
			}
			out_handled = true;
			if ((q[2] | q[3] | q[4] | q[5] | q[6] | q[7]) != 0)
				return false;
			if ((q[1] >> 63) != 0)
				return false;
			const NumericWideInt res =
				static_cast<NumericWideInt>((static_cast<unsigned __int128>(q[1]) << 64) | q[0]);
			if (!DecimalFitsBank128(res))
				return false;
			out_val = res;
			return true;
		}

		/* Exact round-half-up integer square root:
		 * round_half_up(sqrt(V)) == (floor(sqrt(floor(4 * V))) + 1) >> 1. */
		const int exp10 = static_cast<int>(out_scale) - static_cast<int>(in_scale);
		if (MulU512ByU64(num, 4ULL))
			return true;
		if (exp10 > 0)
		{
			if (MulU512ByPow10(num, 2 * exp10))
				return true;
		}
		else if (exp10 < 0)
		{
			if (MulU512ByPow10(den, -2 * exp10))
				return true;
		}
		uint64_t q[8]{};
		uint64_t rem[8]{};
		DivModU512(num, den, q, rem);
		out_handled = true;
		if ((q[4] | q[5] | q[6] | q[7]) != 0)
			return false;
		unsigned __int128 r = 0;
		for (int bit = 127; bit >= 0; --bit)
		{
			const unsigned __int128 cand = r | (static_cast<unsigned __int128>(1) << bit);
			uint64_t sq[4];
			SquareU128ToU256(cand, sq);
			if (CmpLimbs(sq, q, 4) <= 0)
				r = cand;
		}
		const unsigned __int128 rounded = (r >> 1) + (r & 1u);
		if ((rounded >> 127) != 0)
			return false;
		const NumericWideInt res = static_cast<NumericWideInt>(rounded);
		if (!DecimalFitsBank128(res))
			return false;
		out_val = res;
		return true;
	}

	[[nodiscard]] static inline bool
	FinalizeDecimal(const uint8_t *state,
					int16_t in_scale,
					int16_t out_scale,
					bool is_variance,
					bool is_sample,
					bool &out_has_val,
					bool &out_is_special,
					NumericWideInt &out_val) noexcept
	{
		const int64_t count = detail::ReadI64(state);
		const double m2 = detail::ReadF64(state + 16);
		const uint64_t flags = detail::ReadU64(state + 24);
		if (count == 0 || (is_sample && count < 2))
		{
			out_has_val = false;
			out_is_special = false;
			out_val = WideIntFromInt64(0);
			return true;
		}
		out_has_val = true;
		if ((flags & kFlagHasSpecial) != 0 || std::isnan(m2))
		{
			out_is_special = true;
			out_val = kDecimalNaN;
			return true;
		}
		out_is_special = false;
		if ((flags & kFlagExactDisabled) == 0)
		{
			const NumericWideInt sum_x = detail::ReadWide(state + 32);
			uint64_t sum_x2[4];
			std::memcpy(sum_x2, state + 48, sizeof(sum_x2));
			bool handled = false;
			const bool ok = FinalizeDecimalExact(
				count, sum_x, sum_x2, in_scale, out_scale,
				is_variance, is_sample, handled, out_val);
			if (handled)
				return ok;
		}
		const double denom = static_cast<double>(is_sample ? (count - 1) : count);
		const double var_raw = (m2 > 0.0 ? m2 : 0.0) / denom;
		const double base_val = is_variance ? var_raw : std::sqrt(var_raw);
		const int exp10 = static_cast<int>(out_scale) -
						  (is_variance ? 2 : 1) * static_cast<int>(in_scale);
		const double scaled_val = base_val * std::pow(10.0, exp10);
		if (!std::isfinite(scaled_val) || scaled_val < 0.0 || scaled_val >= 1e38)
			return false;
		const NumericWideInt res = static_cast<NumericWideInt>(scaled_val + 0.5);
		if (!DecimalFitsBank128(res))
			return false;
		out_val = res;
		return true;
	}

	static inline bool
	DivModU512ByU16(uint64_t v[8], uint16_t d, uint16_t &rem_out) noexcept
	{
		uint64_t rem = 0;
		bool nonzero = false;
		for (int i = 7; i >= 0; --i)
		{
			const unsigned __int128 cur = (static_cast<unsigned __int128>(rem) << 64) | v[i];
			const uint64_t q = static_cast<uint64_t>(cur / d);
			rem = static_cast<uint64_t>(cur % d);
			v[i] = q;
			if (q != 0)
				nonzero = true;
		}
		rem_out = static_cast<uint16_t>(rem);
		return nonzero;
	}

	static inline bool
	EncodeU512ToVarNumericShort(const uint64_t q_in[8],
								int dscale,
								uint8_t out_buf[64],
								uint32_t &out_len) noexcept
	{
		if (dscale < 0 || dscale > 63)
			return false;
		uint64_t tmp[8];
		std::memcpy(tmp, q_in, sizeof(tmp));
		const int padded_scale = ((dscale + 3) / 4) * 4;
		const int pad = padded_scale - dscale;
		if (pad > 0 && MulU512ByPow10(tmp, pad))
			return false;

		int16_t rev_digits[40];
		int ndigits = 0;
		while (true)
		{
			bool any = false;
			for (int i = 0; i < 8; ++i)
			{
				if (tmp[i] != 0)
				{
					any = true;
					break;
				}
			}
			if (!any)
				break;
			if (ndigits >= 30)
				return false;
			uint16_t rem = 0;
			(void)DivModU512ByU16(tmp, 10000u, rem);
			rev_digits[ndigits++] = static_cast<int16_t>(rem);
		}

		if (ndigits == 0)
		{
			const uint16_t hdr = static_cast<uint16_t>(
				0x8000u | ((static_cast<uint16_t>(dscale) & 0x3Fu) << 7));
			std::memcpy(out_buf, &hdr, sizeof(hdr));
			out_len = sizeof(hdr);
			return true;
		}

		int16_t digits[40];
		for (int i = 0; i < ndigits; ++i)
			digits[i] = rev_digits[ndigits - 1 - i];

		const int weight = ndigits - 1 - (padded_scale / 4);
		if (weight < -64 || weight > 63)
			return false;
		while (ndigits > 0 && digits[ndigits - 1] == 0)
			--ndigits;

		const uint16_t hdr = static_cast<uint16_t>(
			0x8000u |
			((static_cast<uint16_t>(dscale) & 0x3Fu) << 7) |
			(static_cast<uint16_t>(weight) & 0x7Fu));
		std::memcpy(out_buf, &hdr, sizeof(hdr));
		if (ndigits > 0)
			std::memcpy(out_buf + sizeof(hdr), digits, static_cast<size_t>(ndigits) * sizeof(int16_t));
		out_len = static_cast<uint32_t>(sizeof(hdr) + static_cast<size_t>(ndigits) * sizeof(int16_t));
		return true;
	}

	/*
	 * Overflow-free exact variance finalizer emitting PG's detoasted VarNumeric
	 * short-header wire format directly from the O(1) 256-bit sum_x2 accumulator.
	 * Handles the full int64_t domain (including INT64_MIN..INT64_MAX) with
	 * exact round-half-up division and PG-compatible display scale selection.
	 */
	[[nodiscard]] static inline bool
	FinalizeVarNumeric(const uint8_t *state,
					   int16_t in_scale,
					   bool is_variance,
					   bool is_sample,
					   bool &out_has_val,
					   uint8_t out_buf[64],
					   uint32_t &out_len) noexcept
	{
		const int64_t count = detail::ReadI64(state);
		const uint64_t flags = detail::ReadU64(state + 24);
		if (count == 0 || (is_sample && count < 2))
		{
			out_has_val = false;
			out_len = 0;
			return true;
		}
		out_has_val = true;
		if ((flags & kFlagHasSpecial) != 0)
		{
			/* Canonical PG numeric NaN short header (0xC000). */
			const uint16_t nan_hdr = 0xC000u;
			std::memcpy(out_buf, &nan_hdr, sizeof(nan_hdr));
			out_len = sizeof(nan_hdr);
			return true;
		}
		if ((flags & kFlagExactDisabled) != 0)
			return false;

		const uint64_t n = static_cast<uint64_t>(count);
		const NumericWideInt sum_x = detail::ReadWide(state + 32);
		uint64_t sum_x2[4];
		std::memcpy(sum_x2, state + 48, sizeof(sum_x2));

		/* num = n * sum_x2 - sum_x^2 (guaranteed >= 0 by Cauchy-Schwarz). */
		uint64_t num[8]{};
		unsigned __int128 carry = 0;
		for (int i = 0; i < 4; ++i)
		{
			const unsigned __int128 p =
				static_cast<unsigned __int128>(sum_x2[i]) * n + carry;
			num[i] = static_cast<uint64_t>(p);
			carry = p >> 64;
		}
		num[4] = static_cast<uint64_t>(carry);

		uint64_t sx_sq[4];
		SquareU128ToU256(AbsU128(sum_x), sx_sq);
		uint64_t borrow = 0;
		for (int i = 0; i < 4; ++i)
		{
			const uint64_t a = num[i];
			const uint64_t b = sx_sq[i];
			num[i] = a - b - borrow;
			borrow = (a < b) || (borrow && a == b) ? 1ULL : 0ULL;
		}
		if (num[4] < borrow)
			return false;
		num[4] -= borrow;

		bool num_is_zero = true;
		for (int i = 0; i < 8; ++i)
		{
			if (num[i] != 0)
			{
				num_is_zero = false;
				break;
			}
		}
		if (num_is_zero)
		{
			const uint64_t zero[8]{};
			return EncodeU512ToVarNumericShort(zero, 0, out_buf, out_len);
		}

		const unsigned __int128 denom_u128 =
			static_cast<unsigned __int128>(n) *
			static_cast<unsigned __int128>(is_sample ? (n - 1u) : n);
		uint64_t den[8]{};
		den[0] = static_cast<uint64_t>(denom_u128);
		den[1] = static_cast<uint64_t>(denom_u128 >> 64);

		auto base10000_info = [](const uint64_t val[8], int &out_weight, int &out_first) noexcept {
			uint64_t t[8];
			std::memcpy(t, val, sizeof(t));
			int nd = 0;
			uint16_t last_d = 0;
			while (true)
			{
				uint16_t rem = 0;
				const bool more = DivModU512ByU16(t, 10000u, rem);
				last_d = rem;
				++nd;
				if (!more)
					break;
			}
			out_weight = nd - 1;
			out_first = static_cast<int>(last_d);
		};

		/* Match PostgreSQL select_div_scale(num, den) for integer variance:
		 * keep >= 16 significant digits (clamped to [0, 40]), dscale = 0 when
		 * the integer part already has >= 16 digits. */
		int w1 = 0, d1 = 0, w2 = 0, d2 = 0;
		base10000_info(num, w1, d1);
		base10000_info(den, w2, d2);
		auto sig_digits = [](int w, int d) noexcept -> int {
			int len = (d >= 1000) ? 4 : (d >= 100 ? 3 : (d >= 10 ? 2 : 1));
			return w * 4 + len;
		};
		const int sweight_digits = sig_digits(w1, d1) - sig_digits(w2, d2);
		int var_dscale = (sweight_digits >= 16) ? 0 : (20 - sweight_digits);
		if (var_dscale < 0)
			var_dscale = 0;
		if (var_dscale > 40)
			var_dscale = 40;

		/* Step 1: compute rounded variance q = round_half_up(V * 10^var_dscale),
		 * matching PostgreSQL's numeric_stddev_internal() div_var() step. */
		const int var_exp10 = var_dscale - 2 * static_cast<int>(in_scale);
		if (var_exp10 > 0)
		{
			if (MulU512ByPow10(num, var_exp10))
				return false;
		}
		else if (var_exp10 < 0)
		{
			if (MulU512ByPow10(den, -var_exp10))
				return false;
		}

		uint64_t q[8]{};
		uint64_t rem[8]{};
		DivModU512(num, den, q, rem);

		/* Round half-up: 2 * rem >= den. */
		uint64_t rem2[8]{};
		uint64_t rcarry = 0;
		for (int i = 0; i < 8; ++i)
		{
			const uint64_t next_c = rem[i] >> 63;
			rem2[i] = (rem[i] << 1) | rcarry;
			rcarry = next_c;
		}
		if (rcarry != 0 || CmpLimbs(rem2, den, 8) >= 0)
		{
			uint64_t c = 1;
			for (int i = 0; i < 8 && c != 0; ++i)
			{
				q[i] += c;
				c = (q[i] == 0) ? 1ULL : 0ULL;
			}
			if (c != 0)
				return false;
		}

		if (is_variance)
			return EncodeU512ToVarNumericShort(q, var_dscale, out_buf, out_len);

		/* Step 2: match PostgreSQL sqrt_var() on the rounded variance q:
		 * sweight = floor(var_weight / 2), dscale = max(16 - (sweight + 1) * 4, var_dscale, 0),
		 * round_half_up(sqrt(q * 10^-var_dscale) * 10^dscale) ==
		 *   (floor(sqrt(4 * q * 10^(2*dscale - var_dscale))) + 1) >> 1. */
		const int var_weight = (sweight_digits > 0)
			? ((sweight_digits - 1) / 4)
			: ((sweight_digits - 4) / 4);
		const int sweight = (var_weight >= 0) ? (var_weight / 2) : ((var_weight - 1) / 2);
		int dscale = 16 - (sweight + 1) * 4;
		if (dscale < var_dscale)
			dscale = var_dscale;
		if (dscale < 0)
			dscale = 0;
		if (dscale > 40)
			dscale = 40;

		if (MulU512ByU64(q, 4ULL))
			return false;
		const int sqrt_exp10 = 2 * dscale - var_dscale;
		if (sqrt_exp10 > 0)
		{
			if (MulU512ByPow10(q, sqrt_exp10))
				return false;
		}
		if ((q[4] | q[5] | q[6] | q[7]) != 0)
			return false;
		unsigned __int128 r = 0;
		for (int bit = 127; bit >= 0; --bit)
		{
			const unsigned __int128 cand = r | (static_cast<unsigned __int128>(1) << bit);
			uint64_t sq[4];
			SquareU128ToU256(cand, sq);
			if (CmpLimbs(sq, q, 4) <= 0)
				r = cand;
		}
		const unsigned __int128 rounded = (r >> 1) + (r & 1u);
		uint64_t res_limbs[8]{};
		res_limbs[0] = static_cast<uint64_t>(rounded);
		res_limbs[1] = static_cast<uint64_t>(rounded >> 64);
		return EncodeU512ToVarNumericShort(res_limbs, dscale, out_buf, out_len);
	}

	static inline void
	FinalizeScaledSampleStddev(const uint8_t *state,
							   int64_t scale_factor,
							   bool &out_has_val,
							   bool &out_is_special,
							   NumericWideInt &out_val) noexcept
	{
		const int64_t count = detail::ReadI64(state);
		const double m2 = detail::ReadF64(state + 16);
		const uint64_t flags = detail::ReadU64(state + 24);
		if (count < 2)
		{
			out_has_val = false;
			out_is_special = false;
			out_val = WideIntFromInt64(0);
			return;
		}
		out_has_val = true;
		if ((flags & kFlagHasSpecial) != 0 || std::isnan(m2))
		{
			out_is_special = true;
			out_val = kDecimalNaN;
			return;
		}
		out_is_special = false;
		const double var = (m2 > 0.0 ? m2 : 0.0) / static_cast<double>(count - 1);
		const double stddev = std::sqrt(var);
		const double scaled_val = stddev * static_cast<double>(scale_factor);
		if (!std::isfinite(scaled_val) || scaled_val >= 1e38)
		{
			out_is_special = true;
			out_val = std::isnan(scaled_val) ? kDecimalNaN : kDecimalInfinity;
			return;
		}
		out_val = static_cast<NumericWideInt>(scaled_val + 0.5);
	}
};

}  // namespace yaap::core::agg_kernels