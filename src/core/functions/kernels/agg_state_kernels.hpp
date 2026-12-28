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
	static constexpr int64_t kAvgScaleFactor = 1000000000000LL;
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
 * 24-byte Welford STDDEV_SAMP state:
 *   bytes [0..7]:   int64_t count
 *   bytes [8..15]:  double mean
 *   bytes [16..23]: double m2 (quiet_NaN if any special NUMERIC value was seen)
 */
struct WelfordStddevStateOps {
	static constexpr size_t kStateSize = 24;

	static inline void
	Init(uint8_t *state) noexcept
	{
		std::memset(state, 0, kStateSize);
	}

	static inline void
	MarkSpecial(uint8_t *state) noexcept
	{
		const int64_t count = detail::ReadI64(state) + 1;
		detail::WriteI64(state, count);
		detail::WriteF64(state + 16, std::numeric_limits<double>::quiet_NaN());
	}

	static inline void
	UpdateFinite(uint8_t *state, double x) noexcept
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
	UpdateDecimal(uint8_t *state, NumericWideInt val) noexcept
	{
		if (IsDecimalSpecial(val))
			MarkSpecial(state);
		else
			UpdateFinite(state, static_cast<double>(val));
	}

	static inline void
	WriteSingle(uint8_t *state, NumericWideInt val, bool is_null) noexcept
	{
		const int64_t cnt = is_null ? 0 : 1;
		const bool is_spec = !is_null && IsDecimalSpecial(val);
		const double mean = is_spec
			? std::numeric_limits<double>::quiet_NaN()
			: static_cast<double>(is_null ? WideIntFromInt64(0) : val);
		const double m2 = is_spec ? std::numeric_limits<double>::quiet_NaN() : 0.0;
		detail::WriteI64(state, cnt);
		detail::WriteF64(state + 8, mean);
		detail::WriteF64(state + 16, m2);
	}

	static inline void
	Combine(uint8_t *dst_state, const uint8_t *src_state) noexcept
	{
		const int64_t n_b = detail::ReadI64(src_state);
		if (n_b == 0)
			return;
		const double mean_b = detail::ReadF64(src_state + 8);
		const double m2_b = detail::ReadF64(src_state + 16);

		const int64_t n_a = detail::ReadI64(dst_state);
		if (n_a == 0)
		{
			detail::WriteI64(dst_state, n_b);
			detail::WriteF64(dst_state + 8, mean_b);
			detail::WriteF64(dst_state + 16, m2_b);
			return;
		}
		const double mean_a = detail::ReadF64(dst_state + 8);
		const double m2_a = detail::ReadF64(dst_state + 16);

		const int64_t n = n_a + n_b;
		const double delta = mean_b - mean_a;
		const double mean = mean_a + delta * (static_cast<double>(n_b) / static_cast<double>(n));
		const double m2 = m2_a + m2_b +
			delta * delta * (static_cast<double>(n_a) * static_cast<double>(n_b) / static_cast<double>(n));
		detail::WriteI64(dst_state, n);
		detail::WriteF64(dst_state + 8, mean);
		detail::WriteF64(dst_state + 16, m2);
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
		if (count == 0 || (is_sample && count < 2))
		{
			out_has_val = false;
			out_is_special = false;
			out_val = WideIntFromInt64(0);
			return true;
		}
		out_has_val = true;
		if (std::isnan(m2))
		{
			out_is_special = true;
			out_val = kDecimalNaN;
			return true;
		}
		out_is_special = false;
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

	static inline void
	FinalizeScaledSampleStddev(const uint8_t *state,
							   int64_t scale_factor,
							   bool &out_has_val,
							   bool &out_is_special,
							   NumericWideInt &out_val) noexcept
	{
		const int64_t count = detail::ReadI64(state);
		const double m2 = detail::ReadF64(state + 16);
		if (count < 2)
		{
			out_has_val = false;
			out_is_special = false;
			out_val = WideIntFromInt64(0);
			return;
		}
		out_has_val = true;
		if (std::isnan(m2))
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