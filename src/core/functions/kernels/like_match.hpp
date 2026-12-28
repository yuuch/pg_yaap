#pragma once

#include "eval/eval_batch.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace yaap::core::kernels {

inline unsigned char
FoldAsciiLower(unsigned char c) noexcept
{
	return (c >= 'A' && c <= 'Z') ? static_cast<unsigned char>(c + ('a' - 'A')) : c;
}

inline uint32_t
Utf8CharLen(unsigned char lead) noexcept
{
	if (lead < 0x80u)
		return 1;
	if ((lead & 0xE0u) == 0xC0u)
		return 2;
	if ((lead & 0xF0u) == 0xE0u)
		return 3;
	if ((lead & 0xF8u) == 0xF0u)
		return 4;
	return 1;
}

inline uint32_t
Utf8ValidatedCharLen(const unsigned char *ptr, uint32_t remaining) noexcept
{
	if (remaining == 0)
		return 0;
	const unsigned char b0 = ptr[0];
	if (b0 < 0x80u)
		return 1;
	if (b0 >= 0xC2u && b0 <= 0xDFu)
	{
		if (remaining < 2 || (ptr[1] & 0xC0u) != 0x80u)
			return 0;
		return 2;
	}
	if (b0 >= 0xE0u && b0 <= 0xEFu)
	{
		if (remaining < 3 || (ptr[1] & 0xC0u) != 0x80u || (ptr[2] & 0xC0u) != 0x80u)
			return 0;
		if (b0 == 0xE0u && ptr[1] < 0xA0u)
			return 0;
		if (b0 == 0xEDu && ptr[1] > 0x9Fu)
			return 0;
		return 3;
	}
	if (b0 >= 0xF0u && b0 <= 0xF4u)
	{
		if (remaining < 4 || (ptr[1] & 0xC0u) != 0x80u ||
			(ptr[2] & 0xC0u) != 0x80u || (ptr[3] & 0xC0u) != 0x80u)
			return 0;
		if (b0 == 0xF0u && ptr[1] < 0x90u)
			return 0;
		if (b0 == 0xF4u && ptr[1] > 0x8Fu)
			return 0;
		return 4;
	}
	return 0;
}

inline int64_t
CountUtf8Codepoints(const char *ptr, uint32_t len, bool *out_valid = nullptr) noexcept
{
	const auto *uptr = reinterpret_cast<const unsigned char *>(ptr);
	uint32_t pos = 0;
	int64_t chars = 0;
	while (pos < len)
	{
		const uint32_t step = Utf8ValidatedCharLen(uptr + pos, len - pos);
		if (step == 0)
		{
			if (out_valid != nullptr)
				*out_valid = false;
			return chars;
		}
		pos += step;
		++chars;
	}
	if (out_valid != nullptr)
		*out_valid = true;
	return chars;
}

inline const char *
FindSubstringFast(const char *haystack, uint32_t hlen, const char *needle, uint32_t nlen) noexcept
{
	if (nlen == 0)
		return haystack;
	if (nlen > hlen || haystack == nullptr || needle == nullptr)
		return nullptr;
	if (nlen == 1)
	{
		return static_cast<const char *>(
			std::memchr(haystack, static_cast<unsigned char>(needle[0]), hlen));
	}
#if defined(__APPLE__) || defined(__GLIBC__) || defined(_GNU_SOURCE)
	return static_cast<const char *>(::memmem(haystack, hlen, needle, nlen));
#else
	const char *end = haystack + hlen;
	const char *hit = std::search(haystack, end, needle, needle + nlen);
	return (hit == end) ? nullptr : hit;
#endif
}

inline bool
MatchSqlLikePattern(const char *str,
					uint32_t str_len,
					const char *pat,
					uint32_t pat_len,
					bool case_insensitive)
{
	if (str == nullptr) str = "";
	if (pat == nullptr) pat = "";
	if (case_insensitive)
	{
		/* PostgreSQL's Generic_Text_IC_like lowercases both operands through
		 * str_tolower() -> asc_tolower() -> cstring_to_text(), which stops at
		 * the first embedded NUL byte (e.g. char_bpchar('\0'::"char")). */
		if (const void *nul = std::memchr(str, '\0', str_len))
			str_len = static_cast<uint32_t>(static_cast<const char *>(nul) - str);
		if (const void *nul = std::memchr(pat, '\0', pat_len))
			pat_len = static_cast<uint32_t>(static_cast<const char *>(nul) - pat);
	}
	uint32_t si = 0;
	uint32_t pi = 0;
	uint32_t star_pi = UINT32_MAX;
	uint32_t star_si = 0;

	while (si < str_len)
	{
		if (pi < pat_len && pat[pi] == '%')
		{
			while (pi < pat_len && pat[pi] == '%')
				++pi;
			star_pi = pi;
			star_si = si;
			continue;
		}
		if (pi < pat_len && pat[pi] == '_')
		{
			++pi;
			si = std::min<uint32_t>(str_len, si + Utf8CharLen(static_cast<unsigned char>(str[si])));
			continue;
		}
		if (pi < pat_len)
		{
			uint32_t next_pi = pi;
			if (pat[next_pi] == '\\')
			{
				if (next_pi + 1 >= pat_len)
					throw CoreEvalError(
						CoreErrorCode::INVALID_ESCAPE_SEQUENCE,
						"LIKE pattern must not end with escape character");
				++next_pi;
			}
			unsigned char sc = static_cast<unsigned char>(str[si]);
			unsigned char pc = static_cast<unsigned char>(pat[next_pi]);
			if (case_insensitive)
			{
				sc = FoldAsciiLower(sc);
				pc = FoldAsciiLower(pc);
			}
			if (sc == pc)
			{
				++si;
				pi = next_pi + 1;
				continue;
			}
		}
		if (star_pi != UINT32_MAX)
		{
			pi = star_pi;
			star_si = std::min<uint32_t>(
				str_len,
				star_si + Utf8CharLen(static_cast<unsigned char>(str[star_si])));
			si = star_si;
			continue;
		}
		return false;
	}
	while (pi < pat_len && pat[pi] == '%')
		++pi;
	if (star_pi != UINT32_MAX && pi < pat_len && pat[pi] == '\\' && pi + 1 == pat_len)
	{
		bool only_wildcards_since_star = true;
		for (uint32_t k = star_pi; k < pi; ++k)
		{
			if (pat[k] != '%' && pat[k] != '_')
			{
				only_wildcards_since_star = false;
				break;
			}
		}
		if (only_wildcards_since_star)
			throw CoreEvalError(
				CoreErrorCode::INVALID_ESCAPE_SEQUENCE,
				"LIKE pattern must not end with escape character");
	}
	return pi == pat_len;
}

/* Pre-parsed fast-path matcher shared between Projection LIKE and Filter LIKE.
 * Compiles percent-only case-sensitive patterns (<= 16 literal tokens, no '_' or '\')
 * to avoid per-row backtracking while falling back cleanly to MatchSqlLikePattern. */
struct CompiledSqlLikePattern {
	struct Token {
		uint32_t off = 0;
		uint32_t len = 0;
	};
	static constexpr uint16_t kMaxTokens = 16;

	const char *pat = nullptr;
	uint32_t pat_len = 0;
	uint32_t min_len = 0;
	Token tokens[kMaxTokens]{};
	uint16_t n_tokens = 0;
	bool case_insensitive = false;
	bool use_fast_tokens = false;
	bool anchored_start = false;
	bool anchored_end = false;

	void Init(const char *pattern, uint32_t len, bool ci) noexcept
	{
		pat = (pattern != nullptr) ? pattern : "";
		pat_len = len;
		min_len = 0;
		n_tokens = 0;
		case_insensitive = ci;
		use_fast_tokens = false;
		anchored_start = false;
		anchored_end = false;

		if (ci || len == 0)
			return;
		if (std::memchr(pat, '_', len) != nullptr || std::memchr(pat, '\\', len) != nullptr)
			return;

		anchored_start = (pat[0] != '%');
		anchored_end = (pat[len - 1] != '%');

		uint32_t tok_start = 0;
		for (uint32_t i = 0; i <= len; ++i)
		{
			if (i < len && pat[i] != '%')
				continue;
			const uint32_t tok_len = i - tok_start;
			if (tok_len > 0)
			{
				if (n_tokens >= kMaxTokens)
					return;
				tokens[n_tokens++] = Token{tok_start, tok_len};
				min_len += tok_len;
			}
			tok_start = i + 1;
		}
		use_fast_tokens = true;
	}

	inline bool Match(const char *str, uint32_t str_len) const
	{
		if (!use_fast_tokens)
			return MatchSqlLikePattern(str, str_len, pat, pat_len, case_insensitive);
		if (str == nullptr)
			str = "";
		if (n_tokens == 0)
			return true;
		if (str_len < min_len)
			return false;

		if (n_tokens == 1 && anchored_start && anchored_end)
		{
			const Token &t0 = tokens[0];
			return str_len == t0.len && std::memcmp(str, pat + t0.off, t0.len) == 0;
		}

		uint32_t pos = 0;
		uint32_t end = str_len;
		uint16_t ti = 0;
		uint16_t limit = n_tokens;

		if (anchored_start)
		{
			const Token &t0 = tokens[0];
			if (std::memcmp(str, pat + t0.off, t0.len) != 0)
				return false;
			pos = t0.len;
			ti = 1;
		}
		if (anchored_end)
		{
			const Token &last = tokens[n_tokens - 1];
			if (end - pos < last.len ||
				std::memcmp(str + end - last.len, pat + last.off, last.len) != 0)
				return false;
			end -= last.len;
			--limit;
		}

		for (; ti < limit; ++ti)
		{
			const Token &tk = tokens[ti];
			const char *hit = FindSubstringFast(str + pos, end - pos, pat + tk.off, tk.len);
			if (hit == nullptr)
				return false;
			pos = static_cast<uint32_t>((hit - str) + tk.len);
		}
		return true;
	}
};

}  // namespace yaap::core::kernels
