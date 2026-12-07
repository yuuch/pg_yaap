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
 * 24-byte SUM_NUMERIC / AVG_NUMERIC state:
 *   bytes [0..15]:  128-bit sum of finite inputs
 *   bytes [16..23]: low 60 bits = finite count, bit 60 = finite overflow flag,
 *                   top 3 bits = special flags (NaN, +Inf, -Inf)
 */
struct DecimalSumStateOps {
	static constexpr size_t kStateSize = 24;
	static constexpr int64_t kAvgScaleFactor = 1000000000000LL;
	static constexpr int64_t kFlagNaN = static_cast<int64_t>(UINT64_C(1) << 63);
	static constexpr int64_t kFlagPosInf = static_cast<int64_t>(UINT64_C(1) << 62);
	static constexpr int64_t kFlagNegInf = static_cast<int64_t>(UINT64_C(1) << 61);
	static constexpr int64_t kFlagOverflow = static_cast<int64_t>(UINT64_C(1) << 60);
	static constexpr int64_t kCountMask = (INT64_C(1) << 60) - 1;
	static constexpr int64_t kSpecialFlagsMask = kFlagNaN | kFlagPosInf | kFlagNegInf;
	static constexpr int64_t kFlagsMask = kSpecialFlagsMask | kFlagOverflow;

	static inline bool
	AddWideChecked(NumericWideInt a, NumericWideInt b, NumericWideInt &out) noexcept
	{
#if defined(__SIZEOF_INT128__)
		return !__builtin_add_overflow(a, b, &out);
#else
		const uint64_t lo = a.lo + b.lo;
		const uint64_t carry = (lo < a.lo) ? 1ULL : 0ULL;
		const uint64_t hi_u = static_cast<uint64_t>(a.hi) + static_cast<uint64_t>(b.hi) + carry;
		const int64_t hi = static_cast<int64_t>(hi_u);
		if ((a.hi >= 0 && b.hi >= 0 && hi < 0) || (a.hi < 0 && b.hi < 0 && hi >= 0))
			return false;
		out = MakeWideIntBits(lo, hi_u);
		return true;
#endif
	}

	static inline void
	MarkOverflow(uint8_t *state) noexcept
	{
		detail::WriteI64(state + 16, detail::ReadI64(state + 16) | kFlagOverflow);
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
	TryAverage(NumericWideInt sum,
			   int64_t cnt,
			   int64_t scale_factor,
			   NumericWideInt &out_res) noexcept
	{
		const NumericWideInt cnt_w = WideIntFromInt64(cnt);
		const NumericWideInt factor = WideIntFromInt64(scale_factor);
		NumericWideInt whole = WideIntFromInt64(0);
		NumericWideInt rest = WideIntFromInt64(0);
		NumericWideInt res = WideIntFromInt64(0);
#if defined(__SIZEOF_INT128__)
		const bool overflow =
			__builtin_mul_overflow(sum / cnt_w, factor, &whole) ||
			__builtin_mul_overflow(sum % cnt_w, factor, &rest) ||
			__builtin_add_overflow(whole, rest / cnt_w, &res) ||
			!DecimalFitsBank128(res);
		if (overflow)
			return false;
#else
		res = (sum / cnt_w) * factor + ((sum % cnt_w) * factor) / cnt_w;
		if (!DecimalFitsBank128(res))
			return false;
#endif
		out_res = res;
		return true;
	}

	static inline void
	AddFinite(uint8_t *state, NumericWideInt val, int64_t count_delta = 1) noexcept
	{
		NumericWideInt sum = WideIntFromInt64(0);
		int64_t overflow_bit = 0;
		if (AddWideChecked(detail::ReadWide(state), val, sum))
			detail::WriteWide(state, sum);
		else
			overflow_bit = kFlagOverflow;
		const int64_t word = detail::ReadI64(state + 16);
		const int64_t next = ((word & kCountMask) + count_delta) | (word & kFlagsMask) | overflow_bit;
		detail::WriteI64(state + 16, next);
	}

	static inline void
	AddCountWord(uint8_t *state, int64_t count_delta, int64_t flag_bits) noexcept
	{
		const int64_t word = detail::ReadI64(state + 16);
		const int64_t next = ((word & kCountMask) + count_delta) | (word & kFlagsMask) | flag_bits;
		detail::WriteI64(state + 16, next);
	}

	static inline void
	AddValue(uint8_t *state, NumericWideInt val) noexcept
	{
		const int64_t flag = FlagOf(val);
		int64_t extra_flag = flag;
		if (flag == 0)
		{
			NumericWideInt sum = WideIntFromInt64(0);
			if (AddWideChecked(detail::ReadWide(state), val, sum))
				detail::WriteWide(state, sum);
			else
				extra_flag |= kFlagOverflow;
		}
		AddCountWord(state, flag == 0 ? 1 : 0, extra_flag);
	}

	static inline void
	WriteSingle(uint8_t *state, NumericWideInt val, bool is_null) noexcept
	{
		if (is_null)
		{
			detail::WriteWide(state, WideIntFromInt64(0));
			detail::WriteI64(state + 16, 0);
			return;
		}
		const int64_t flag = FlagOf(val);
		detail::WriteWide(state, flag != 0 ? WideIntFromInt64(0) : val);
		detail::WriteI64(state + 16, (flag == 0 ? 1 : 0) | flag);
	}

	static inline void
	Combine(uint8_t *dst_state, const uint8_t *src_state) noexcept
	{
		NumericWideInt sum = WideIntFromInt64(0);
		int64_t overflow_bit = 0;
		if (AddWideChecked(detail::ReadWide(dst_state), detail::ReadWide(src_state), sum))
			detail::WriteWide(dst_state, sum);
		else
			overflow_bit = kFlagOverflow;
		const int64_t src_word = detail::ReadI64(src_state + 16);
		AddCountWord(dst_state, src_word & kCountMask, (src_word & kFlagsMask) | overflow_bit);
	}

	[[nodiscard]] static inline bool
	TryFinalizeSum(const uint8_t *state,
				   bool &out_has_val,
				   bool &out_is_special,
				   NumericWideInt &out_val) noexcept
	{
		const int64_t word = detail::ReadI64(state + 16);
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
		if ((word & kFlagOverflow) != 0)
			return false;
		const NumericWideInt sum = detail::ReadWide(state);
		if (!DecimalFitsBank128(sum))
			return false;
		out_val = sum;
		return true;
	}

	[[nodiscard]] static inline bool
	TryFinalizeAvg(const uint8_t *state,
				   int64_t scale_factor,
				   bool &out_has_val,
				   bool &out_is_special,
				   NumericWideInt &out_val) noexcept
	{
		const int64_t word = detail::ReadI64(state + 16);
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
		if ((word & kFlagOverflow) != 0)
			return false;
		const NumericWideInt sum = detail::ReadWide(state);
		if (!DecimalFitsBank128(sum))
			return false;
		return TryAverage(sum, CountOf(word), scale_factor, out_val);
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
		out_val = static_cast<NumericWideInt>(scaled_val + 0.5);
	}
};

}  // namespace yaap::core::agg_kernels