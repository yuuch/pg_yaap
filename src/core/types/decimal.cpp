#include "types/decimal.hpp"

#include <algorithm>
#include <cctype>
#include <stdexcept>

namespace yaap::core {

static constexpr int64_t kPowersOf10[] = {
	1LL,
	10LL,
	100LL,
	1000LL,
	10000LL,
	100000LL,
	1000000LL,
	10000000LL,
	100000000LL,
	1000000000LL,
	10000000000LL,
	100000000000LL,
	1000000000000LL,
	10000000000000LL,
	100000000000000LL,
	1000000000000000LL,
	10000000000000000LL,
	100000000000000000LL,
	1000000000000000000LL,
};

bool
Pow10Int64(int exp, int64_t &out) noexcept
{
	if (exp < 0 || exp >= static_cast<int>(sizeof(kPowersOf10) / sizeof(kPowersOf10[0])))
		return false;
	out = kPowersOf10[exp];
	return true;
}

NumericWideInt
RescaleWideIntUp(NumericWideInt value, int delta_scale)
{
	if (delta_scale <= 0 || IsDecimalSpecial(value))
		return value;
	if (delta_scale > 38)
		throw std::overflow_error("rescale delta exceeds supported range");
	NumericWideInt res = 0;
	if (WideIntMulOverflow(value, Pow10WideUnchecked(delta_scale), &res) ||
		!DecimalFitsBank128(res))
		throw std::overflow_error("decimal rescale overflow");
	return res;
}

bool
RescaleInt64Constant(int64_t value, int8_t from_scale, int8_t to_scale, int64_t &out) noexcept
{
	if (to_scale < 0 || from_scale < 0)
		return false;
	if (to_scale == from_scale)
	{
		out = value;
		return true;
	}
	if (to_scale < from_scale)
	{
		int64_t factor = 1;
		if (!Pow10Int64(static_cast<int>(from_scale - to_scale), factor) || factor == 0)
			return false;
		out = value / factor;
		return true;
	}
	int64_t factor = 1;
	if (!Pow10Int64(static_cast<int>(to_scale - from_scale), factor))
		return false;
	return !__builtin_mul_overflow(value, factor, &out);
}

int
CountDecimalDigitsInt64(int64_t value) noexcept
{
	if (value == std::numeric_limits<int64_t>::min())
		return 19;
	uint64_t magnitude = static_cast<uint64_t>(value < 0 ? -value : value);
	int digits = 1;
	while (magnitude >= 10)
	{
		magnitude /= 10;
		digits++;
	}
	return digits;
}

std::string
FormatDecimalSpecial(DecimalSpecial kind)
{
	switch (kind)
	{
		case DecimalSpecial::kNegInf: return "-Infinity";
		case DecimalSpecial::kPosInf: return "Infinity";
		default:                      return "NaN";
	}
}

std::string
FormatWideIntDecimal(NumericWideInt value, int scale)
{
	if (IsDecimalSpecial(value))
		return FormatDecimalSpecial(DecimalClassify(value));

	char digits[48];
	int ndigits = 0;
	const bool neg = value < WideIntFromInt64(0);
	unsigned __int128 mag = neg
		? static_cast<unsigned __int128>(-(value + static_cast<NumericWideInt>(1))) + 1u
		: static_cast<unsigned __int128>(value);
	if (mag == 0)
		digits[ndigits++] = '0';
	else
	{
		while (mag > 0)
		{
			digits[ndigits++] = static_cast<char>('0' + static_cast<int>(mag % 10u));
			mag /= 10u;
		}
	}
	std::string out;
	out.reserve(static_cast<size_t>(ndigits + 4));
	if (neg)
		out.push_back('-');
	if (scale <= 0)
	{
		for (int i = ndigits - 1; i >= 0; --i)
			out.push_back(digits[i]);
	}
	else if (ndigits <= scale)
	{
		out.push_back('0');
		out.push_back('.');
		for (int i = 0; i < scale - ndigits; ++i)
			out.push_back('0');
		for (int i = ndigits - 1; i >= 0; --i)
			out.push_back(digits[i]);
	}
	else
	{
		for (int i = ndigits - 1; i >= scale; --i)
			out.push_back(digits[i]);
		out.push_back('.');
		for (int i = scale - 1; i >= 0; --i)
			out.push_back(digits[i]);
	}
	return out;
}

bool
ParseDecimalSpecial(const std::string &text, DecimalSpecial &out_kind)
{
	size_t pos = 0;
	const size_t n = text.size();
	while (pos < n && std::isspace(static_cast<unsigned char>(text[pos])))
		++pos;
	bool negative = false;
	bool has_sign = false;
	if (pos < n && (text[pos] == '-' || text[pos] == '+'))
	{
		negative = text[pos] == '-';
		has_sign = true;
		++pos;
	}
	size_t end = n;
	while (end > pos && std::isspace(static_cast<unsigned char>(text[end - 1])))
		--end;
	const size_t len = end - pos;
	const char *s = text.data() + pos;
	auto is_word = [&](const char *word, size_t word_len) {
		return len == word_len && std::equal(s, s + len, word,
			[](char a, char b) {
				return std::tolower(static_cast<unsigned char>(a)) ==
					   std::tolower(static_cast<unsigned char>(b));
			});
	};
	/* PostgreSQL reads "NaN" only without a sign: '-nan' is invalid input. */
	if (is_word("nan", 3) && !has_sign)
		out_kind = DecimalSpecial::kNaN;
	else if (is_word("inf", 3) || is_word("infinity", 8))
		out_kind = negative ? DecimalSpecial::kNegInf : DecimalSpecial::kPosInf;
	else
		return false;
	return true;
}

bool
ParseDecimalStringScaled(const std::string &text,
						 int8_t target_scale,
						 bool auto_scale,
						 int8_t &out_scale,
						 int64_t &out_i64,
						 NumericWideInt &out_wide,
						 bool &out_is_wide,
						 bool *out_overflow)
{
	if (out_overflow != nullptr)
		*out_overflow = false;

	size_t pos = 0;
	const size_t n = text.size();
	while (pos < n && std::isspace(static_cast<unsigned char>(text[pos])))
		++pos;
	if (pos >= n)
		return false;

	bool neg = false;
	if (text[pos] == '-')
	{
		neg = true;
		++pos;
	}
	else if (text[pos] == '+')
	{
		++pos;
	}
	if (pos >= n)
		return false;

	std::string int_digits;
	std::string frac_digits;
	bool saw_digit = false;
	bool int_saw_digit = false;
	bool int_prev_underscore = false;
	while (pos < n)
	{
		const unsigned char uc = static_cast<unsigned char>(text[pos]);
		if (std::isdigit(uc))
		{
			saw_digit = true;
			int_saw_digit = true;
			int_prev_underscore = false;
			int_digits.push_back(text[pos++]);
		}
		else if (text[pos] == '_')
		{
			if (!int_saw_digit || int_prev_underscore)
				return false;
			int_prev_underscore = true;
			++pos;
		}
		else
		{
			break;
		}
	}
	if (int_prev_underscore)
		return false;

	if (pos < n && text[pos] == '.')
	{
		++pos;
		bool frac_saw_digit = false;
		bool frac_prev_underscore = false;
		while (pos < n)
		{
			const unsigned char uc = static_cast<unsigned char>(text[pos]);
			if (std::isdigit(uc))
			{
				saw_digit = true;
				frac_saw_digit = true;
				frac_prev_underscore = false;
				frac_digits.push_back(text[pos++]);
			}
			else if (text[pos] == '_')
			{
				if (!frac_saw_digit || frac_prev_underscore)
					return false;
				frac_prev_underscore = true;
				++pos;
			}
			else
			{
				break;
			}
		}
		if (frac_prev_underscore)
			return false;
	}
	if (!saw_digit)
		return false;

	bool exp_neg = false;
	bool exp_overflow = false;
	uint64_t uexp = 0;
	if (pos < n && (text[pos] == 'e' || text[pos] == 'E'))
	{
		++pos;
		if (pos < n && text[pos] == '-')
		{
			exp_neg = true;
			++pos;
		}
		else if (pos < n && text[pos] == '+')
		{
			++pos;
		}

		bool exp_saw_digit = false;
		bool exp_prev_underscore = false;
		const uint64_t max_exp_mag =
			static_cast<uint64_t>(std::numeric_limits<int32_t>::max() / 2);
		while (pos < n)
		{
			const unsigned char uc = static_cast<unsigned char>(text[pos]);
			if (std::isdigit(uc))
			{
				exp_saw_digit = true;
				exp_prev_underscore = false;
				const uint64_t d = static_cast<uint64_t>(text[pos++] - '0');
				if (!exp_overflow)
				{
					if (uexp > (max_exp_mag - d) / 10)
						exp_overflow = true;
					else
						uexp = uexp * 10 + d;
				}
			}
			else if (text[pos] == '_')
			{
				if (!exp_saw_digit || exp_prev_underscore)
					return false;
				exp_prev_underscore = true;
				++pos;
			}
			else
			{
				break;
			}
		}
		if (!exp_saw_digit || exp_prev_underscore)
			return false;
	}

	while (pos < n && std::isspace(static_cast<unsigned char>(text[pos])))
		++pos;
	if (pos != n)
		return false;

	if (exp_overflow)
	{
		if (out_overflow != nullptr)
			*out_overflow = true;
		return false;
	}

	const int64_t exp_val = exp_neg
		? -static_cast<int64_t>(uexp)
		: static_cast<int64_t>(uexp);
	const int64_t raw_frac = static_cast<int64_t>(frac_digits.size());
	/* PostgreSQL Numeric format (NUMERIC_DSCALE_MAX = 0x3FFF = 16383): inputs
	 * whose uncompressed display scale exceeds 16383 overflow numeric_in with
	 * ERRCODE_NUMERIC_VALUE_OUT_OF_RANGE ("value overflows numeric format")
	 * even when subsequently rounded to a smaller typmod scale. */
	static constexpr int64_t kPgNumericDscaleMax = 0x3FFF;
	const int64_t raw_dscale = std::max<int64_t>(0, raw_frac - exp_val);
	if (raw_dscale > kPgNumericDscaleMax)
	{
		if (out_overflow != nullptr)
			*out_overflow = true;
		return false;
	}
	const size_t int_len = int_digits.size();
	const size_t total_raw = int_len + frac_digits.size();
	auto raw_digit_at = [&](size_t idx) -> char {
		return idx < int_len ? int_digits[idx] : frac_digits[idx - int_len];
	};
	size_t first_nz = 0;
	while (first_nz < total_raw && raw_digit_at(first_nz) == '0')
		++first_nz;

	const int64_t eff_scale_64 = auto_scale
		? std::max<int64_t>(0, raw_frac - exp_val)
		: static_cast<int64_t>(target_scale);
	if (first_nz == total_raw)
	{
		const int64_t zero_scale_64 = auto_scale
			? std::min<int64_t>(38, eff_scale_64)
			: eff_scale_64;
		if (zero_scale_64 < 0 || zero_scale_64 > 38)
			return false;
		out_scale = static_cast<int8_t>(zero_scale_64);
		out_wide = WideIntFromInt64(0);
		out_is_wide = false;
		out_i64 = 0;
		return true;
	}
	if (eff_scale_64 < 0 || eff_scale_64 > 38)
		return false;

	const size_t sig_digits = total_raw - first_nz;
	auto sig_digit_at = [&](size_t idx) -> char {
		return raw_digit_at(first_nz + idx);
	};

	const int64_t shift = exp_val - raw_frac + eff_scale_64;
	const int64_t keep_len = static_cast<int64_t>(sig_digits) + shift;
	NumericWideInt accum = WideIntFromInt64(0);

	if (keep_len < 0)
	{
		accum = WideIntFromInt64(0);
	}
	else if (keep_len == 0)
	{
		if (sig_digit_at(0) >= '5')
			accum = WideIntFromInt64(1);
	}
	else
	{
		if (keep_len > 39)
		{
			if (out_overflow != nullptr)
				*out_overflow = true;
			return false;
		}
		const NumericWideInt max_mag = neg
			? kDecimalNaN
			: (kDecimalInfinity - WideIntFromInt64(1));
		const NumericWideInt ten = WideIntFromInt64(10);
		const size_t digits_to_consume =
			std::min<size_t>(sig_digits, static_cast<size_t>(keep_len));
		for (size_t i = 0; i < digits_to_consume; ++i)
		{
			const NumericWideInt d = WideIntFromInt64(sig_digit_at(i) - '0');
			if (accum > (max_mag - d) / ten)
			{
				if (out_overflow != nullptr)
					*out_overflow = true;
				return false;
			}
			accum = accum * ten + d;
		}
		for (int64_t i = static_cast<int64_t>(digits_to_consume); i < keep_len; ++i)
		{
			if (accum > max_mag / ten)
			{
				if (out_overflow != nullptr)
					*out_overflow = true;
				return false;
			}
			accum = accum * ten;
		}
		/* Half-away-from-zero rounding if target_scale truncated fractional digits. */
		if (keep_len < static_cast<int64_t>(sig_digits) &&
			sig_digit_at(static_cast<size_t>(keep_len)) >= '5')
		{
			if (accum >= max_mag)
			{
				if (out_overflow != nullptr)
					*out_overflow = true;
				return false;
			}
			accum += WideIntFromInt64(1);
		}
	}

	if (neg && accum != WideIntFromInt64(0))
		accum = -accum;
	if (!DecimalFitsBank128(accum))
	{
		if (out_overflow != nullptr)
			*out_overflow = true;
		return false;
	}

	out_scale = static_cast<int8_t>(eff_scale_64);
	out_wide = accum;
	out_is_wide = !WideIntFitsInt64(accum);
	out_i64 = out_is_wide ? 0 : static_cast<int64_t>(WideIntLow64(accum));
	return true;
}

namespace decimal_special {

namespace {
/* The query's shared word once this thread attached to it, and a word of the
 * thread's own for what it produced before that (or without attaching). */
thread_local uint32_t *tls_shared_flag = nullptr;
thread_local uint32_t tls_thread_flag = 0;
}  // namespace

void
Attach(uint32_t *shared_flag) noexcept
{
	/* A note taken before attaching (or without a Detach in between) belongs to
	 * the query being attached to as far as anyone can tell: keep it. */
	if (tls_thread_flag != 0 && shared_flag != nullptr)
		__atomic_store_n(shared_flag, 1u, __ATOMIC_RELEASE);
	tls_shared_flag = shared_flag;
}

void
Detach() noexcept
{
	tls_shared_flag = nullptr;
	tls_thread_flag = 0;
}

bool
IsAttached() noexcept
{
	return tls_shared_flag != nullptr;
}

SavedState
CaptureState() noexcept
{
	return SavedState{tls_shared_flag, tls_thread_flag};
}

void
RestoreState(SavedState s) noexcept
{
	tls_shared_flag = s.shared_flag;
	tls_thread_flag = s.thread_flag;
}

ScopedAttach::ScopedAttach(uint32_t *shared_flag) noexcept
	: prev_shared_flag_(tls_shared_flag), prev_thread_flag_(tls_thread_flag)
{
	if (prev_shared_flag_ == nullptr)
	{
		if (tls_thread_flag != 0 && shared_flag != nullptr)
			__atomic_store_n(shared_flag, 1u, __ATOMIC_RELEASE);
	}
	else if (shared_flag != prev_shared_flag_)
	{
		/* Nested query attach: isolate the inner query's thread flag from the
		 * outer query's state; ~ScopedAttach restores the outer query's state. */
		tls_thread_flag = (shared_flag != nullptr &&
						   __atomic_load_n(shared_flag, __ATOMIC_ACQUIRE) != 0)
			? 1u
			: 0u;
	}
	tls_shared_flag = shared_flag;
}

ScopedAttach::~ScopedAttach() noexcept
{
	if (prev_shared_flag_ == nullptr)
	{
		tls_shared_flag = nullptr;
		tls_thread_flag = 0;
	}
	else
	{
		const uint32_t cur_shared_seen = tls_thread_flag;
		const bool same_flag = (tls_shared_flag == prev_shared_flag_);
		tls_shared_flag = prev_shared_flag_;
		tls_thread_flag = same_flag ? (prev_thread_flag_ | cur_shared_seen) : prev_thread_flag_;
	}
}

void
Note() noexcept
{
	tls_thread_flag = 1;
	if (tls_shared_flag != nullptr)
		__atomic_store_n(tls_shared_flag, 1u, __ATOMIC_RELEASE);
}

bool
Seen() noexcept
{
	return tls_thread_flag != 0 ||
		   (tls_shared_flag != nullptr && __atomic_load_n(tls_shared_flag, __ATOMIC_ACQUIRE) != 0);
}

}  // namespace decimal_special

}  // namespace yaap::core
