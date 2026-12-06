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
Pow10WideInt(int exp)
{
	if (exp < 0 || exp > 38)
		throw std::overflow_error("decimal power of 10 exponent out of range");
	NumericWideInt res = WideIntFromInt64(1);
	for (int i = 0; i < exp; ++i)
		res = res * WideIntFromInt64(10);
	return res;
}

NumericWideInt
RescaleWideIntUp(NumericWideInt value, int delta_scale)
{
	if (delta_scale <= 0)
		return value;
	if (delta_scale < static_cast<int>(sizeof(kPowersOf10) / sizeof(kPowersOf10[0])))
		return WideIntMul(value, WideIntFromInt64(kPowersOf10[delta_scale]));
	if (delta_scale > 38)
		throw std::overflow_error("rescale delta exceeds supported range");
	return WideIntMul(value, Pow10WideInt(delta_scale));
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
#if defined(__SIZEOF_INT128__)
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
#else
	NumericWideInt abs_val = neg ? -value : value;
	uint64_t hi = static_cast<uint64_t>(abs_val.hi);
	uint64_t lo = abs_val.lo;
	if (hi == 0 && lo == 0)
		digits[ndigits++] = '0';
	else
	{
		while (hi != 0 || lo != 0)
		{
			uint64_t rem = hi % 10u;
			hi /= 10u;
			uint64_t hi_word = (rem << 32) | (lo >> 32);
			uint64_t q_hi = hi_word / 10u;
			rem = hi_word % 10u;
			uint64_t lo_word = (rem << 32) | (lo & 0xFFFFFFFFULL);
			uint64_t q_lo = lo_word / 10u;
			rem = lo_word % 10u;
			lo = (q_hi << 32) | q_lo;
			digits[ndigits++] = static_cast<char>('0' + static_cast<int>(rem));
		}
	}
#endif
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
						 bool &out_is_wide)
{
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
	while (pos < n && std::isdigit(static_cast<unsigned char>(text[pos])))
	{
		saw_digit = true;
		int_digits.push_back(text[pos++]);
	}
	if (pos < n && text[pos] == '.')
	{
		++pos;
		while (pos < n && std::isdigit(static_cast<unsigned char>(text[pos])))
		{
			saw_digit = true;
			frac_digits.push_back(text[pos++]);
		}
	}
	while (pos < n && std::isspace(static_cast<unsigned char>(text[pos])))
		++pos;
	if (!saw_digit || pos != n)
		return false;

	int8_t eff_scale = auto_scale ? static_cast<int8_t>(frac_digits.size()) : target_scale;
	if (eff_scale < 0 || eff_scale > 38)
		return false;

	NumericWideInt accum = WideIntFromInt64(0);
	int total_digits = 0;
	auto push_digit = [&](int d) -> bool {
		if (total_digits >= 38 && accum != WideIntFromInt64(0))
			return false;
		accum = accum * WideIntFromInt64(10) + WideIntFromInt64(d);
		if (accum != WideIntFromInt64(0))
			++total_digits;
		return true;
	};

	for (char c : int_digits)
	{
		if (!push_digit(c - '0'))
			return false;
	}

	const size_t use_frac = std::min<size_t>(frac_digits.size(), static_cast<size_t>(eff_scale));
	for (size_t i = 0; i < use_frac; ++i)
	{
		if (!push_digit(frac_digits[i] - '0'))
			return false;
	}
	for (size_t i = use_frac; i < static_cast<size_t>(eff_scale); ++i)
	{
		if (!push_digit(0))
			return false;
	}
	/* Half-away-from-zero rounding if target_scale truncated fractional digits. */
	if (frac_digits.size() > static_cast<size_t>(eff_scale) &&
		frac_digits[static_cast<size_t>(eff_scale)] >= '5')
	{
		accum += WideIntFromInt64(1);
	}

	if (neg)
		accum = -accum;

	out_scale = eff_scale;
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
