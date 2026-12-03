#pragma once

#include "util/bitmask_util.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace yaap::core {

inline constexpr uint16_t kDefaultChunkCapacity = 2048;

/*
 * 64-bit Validity Bitmask (1 = valid / non-null, 0 = NULL), 64B aligned for
 * branchless bitwise propagation across SIMD expression kernels and LLVM JIT.
 *
 * Strong Invariant:
 *   1. Whenever all_valid == true, every word words[0..kWordCount-1] == ~0ULL.
 *   2. Whenever any bit in [0..Capacity-1] is 0, all_valid == false.
 *   3. all_valid == false is conservatively permitted even if [0..n) are all 1.
 */
template <uint16_t Capacity = kDefaultChunkCapacity>
struct alignas(64) ValidityMask {
	static constexpr uint16_t kCapacity = Capacity;
	static constexpr uint16_t kWordCount = (Capacity + 63u) / 64u;

	uint64_t words[kWordCount];
	bool all_valid;

	ValidityMask() noexcept : all_valid(true)
	{
		std::memset(words, 0xFF, sizeof(words));
	}

	static inline uint64_t tail_mask(uint16_t n) noexcept
	{
		const uint16_t rem = n & 63u;
		return rem == 0 ? ~uint64_t{0} : ((uint64_t{1} << rem) - 1u);
	}

	inline void set_all_valid() noexcept
	{
		if (!all_valid)
		{
			std::memset(words, 0xFF, sizeof(words));
			all_valid = true;
		}
	}

	inline void set_all_valid(uint16_t /*n*/) noexcept
	{
		set_all_valid();
	}

	inline void set_all_null(uint16_t n = Capacity) noexcept
	{
		if (n == 0)
		{
			set_all_valid();
			return;
		}
		std::memset(words, 0, sizeof(words));
		all_valid = false;
	}

	inline bool is_all_valid() const noexcept
	{
		return all_valid;
	}

	inline bool row_is_valid(uint16_t row) const noexcept
	{
		return all_valid || ((words[row >> 6] >> (row & 63u)) & uint64_t{1}) != 0;
	}

	inline bool row_is_null(uint16_t row) const noexcept
	{
		return !row_is_valid(row);
	}

	inline void set_valid(uint16_t row) noexcept
	{
		if (!all_valid)
			words[row >> 6] |= (uint64_t{1} << (row & 63u));
	}

	inline void set_null(uint16_t row) noexcept
	{
		words[row >> 6] &= ~(uint64_t{1} << (row & 63u));
		all_valid = false;
	}

	inline void set_row_valid(uint16_t row, bool valid) noexcept
	{
		if (valid)
			set_valid(row);
		else
			set_null(row);
	}

	inline void set_row_null(uint16_t row, bool is_null) noexcept
	{
		if (is_null)
			set_null(row);
		else
			set_valid(row);
	}

	inline void set_range_valid(uint16_t start, uint16_t count) noexcept
	{
		if (all_valid || count == 0 || start >= Capacity)
			return;
		const uint32_t end = std::min<uint32_t>(Capacity, static_cast<uint32_t>(start) + count);
		const uint16_t w_first = start >> 6;
		const uint16_t w_last = static_cast<uint16_t>((end - 1u) >> 6);
		const uint64_t first_mask = ~uint64_t{0} << (start & 63u);
		const uint16_t end_bit = static_cast<uint16_t>(end & 63u);
		const uint64_t last_mask = (end_bit == 0) ? ~uint64_t{0} : ((uint64_t{1} << end_bit) - 1u);
		if (w_first == w_last)
		{
			words[w_first] |= (first_mask & last_mask);
			return;
		}
		words[w_first] |= first_mask;
		for (uint16_t w = static_cast<uint16_t>(w_first + 1u); w < w_last; ++w)
			words[w] = ~uint64_t{0};
		words[w_last] |= last_mask;
	}

	inline void set_range_null(uint16_t start, uint16_t count) noexcept
	{
		if (count == 0 || start >= Capacity)
			return;
		const uint32_t end = std::min<uint32_t>(Capacity, static_cast<uint32_t>(start) + count);
		const uint16_t w_first = start >> 6;
		const uint16_t w_last = static_cast<uint16_t>((end - 1u) >> 6);
		const uint64_t first_mask = ~uint64_t{0} << (start & 63u);
		const uint16_t end_bit = static_cast<uint16_t>(end & 63u);
		const uint64_t last_mask = (end_bit == 0) ? ~uint64_t{0} : ((uint64_t{1} << end_bit) - 1u);
		all_valid = false;
		if (w_first == w_last)
		{
			words[w_first] &= ~(first_mask & last_mask);
			return;
		}
		words[w_first] &= ~first_mask;
		for (uint16_t w = static_cast<uint16_t>(w_first + 1u); w < w_last; ++w)
			words[w] = 0;
		words[w_last] &= ~last_mask;
	}

	inline bool has_any_null(uint16_t n) const noexcept
	{
		if (all_valid || n == 0)
			return false;
		const uint16_t clamped = std::min<uint16_t>(n, Capacity);
		const uint16_t full_words = clamped >> 6;
		for (uint16_t w = 0; w < full_words; ++w)
		{
			if (words[w] != ~uint64_t{0})
				return true;
		}
		if ((clamped & 63u) != 0)
		{
			const uint64_t mask = tail_mask(clamped);
			if ((words[full_words] & mask) != mask)
				return true;
		}
		return false;
	}

	inline void recompute_all_valid(uint16_t n) noexcept
	{
		if (!all_valid && !has_any_null(n))
			set_all_valid();
	}

	inline void copy_from(const ValidityMask &src, uint16_t n) noexcept
	{
		if (this == &src)
			return;
		if (src.all_valid || n == 0)
		{
			set_all_valid();
			return;
		}
		const uint16_t clamped = std::min<uint16_t>(n, Capacity);
		const uint16_t nwords = (clamped + 63u) / 64u;
		uint64_t missing = 0;
		for (uint16_t w = 0; w < nwords; ++w)
		{
			const uint64_t tail = (w + 1 == nwords) ? tail_mask(clamped) : ~uint64_t{0};
			const uint64_t vw = src.words[w] | (~tail);
			words[w] = vw;
			missing |= ~vw;
		}
		if (nwords < kWordCount)
			std::memset(words + nwords, 0xFF, (kWordCount - nwords) * sizeof(uint64_t));
		all_valid = (missing == 0);
	}

	inline void combine_and(const ValidityMask &lhs, const ValidityMask &rhs, uint16_t n) noexcept
	{
		if (n == 0 || (lhs.all_valid && rhs.all_valid))
		{
			set_all_valid();
			return;
		}
		if (lhs.all_valid)
		{
			copy_from(rhs, n);
			return;
		}
		if (rhs.all_valid)
		{
			copy_from(lhs, n);
			return;
		}
		const uint16_t clamped = std::min<uint16_t>(n, Capacity);
		const uint16_t nwords = (clamped + 63u) / 64u;
		uint64_t missing = 0;
		for (uint16_t w = 0; w < nwords; ++w)
		{
			const uint64_t tail = (w + 1 == nwords) ? tail_mask(clamped) : ~uint64_t{0};
			const uint64_t vw = (lhs.words[w] & rhs.words[w]) | (~tail);
			words[w] = vw;
			missing |= ~vw;
		}
		if (nwords < kWordCount)
			std::memset(words + nwords, 0xFF, (kWordCount - nwords) * sizeof(uint64_t));
		all_valid = (missing == 0);
	}

	inline void compact_selection(const uint16_t *__restrict sids, uint16_t selected) noexcept
	{
		if (all_valid || selected == 0)
		{
			set_all_valid();
			return;
		}
		const uint16_t clamped = std::min<uint16_t>(selected, Capacity);
		const uint16_t nwords = (clamped + 63u) / 64u;
		uint64_t tmp[kWordCount];
		uint64_t missing = 0;
		for (uint16_t w = 0; w < nwords; ++w)
		{
			const uint16_t base = static_cast<uint16_t>(w * 64u);
			const uint16_t limit = std::min<uint16_t>(64u, static_cast<uint16_t>(clamped - base));
			uint64_t vw = ~uint64_t{0};
			for (uint16_t b = 0; b < limit; ++b)
			{
				const uint16_t src = sids[base + b];
				if (((words[src >> 6] >> (src & 63u)) & uint64_t{1}) == 0)
					vw &= ~(uint64_t{1} << b);
			}
			tmp[w] = vw;
			missing |= ~vw;
		}
		if (missing == 0)
		{
			set_all_valid();
			return;
		}
		std::memcpy(words, tmp, nwords * sizeof(uint64_t));
		if (nwords < kWordCount)
			std::memset(words + nwords, 0xFF, (kWordCount - nwords) * sizeof(uint64_t));
		all_valid = false;
	}

	inline void from_null_bytes(const uint8_t *null_bytes, uint16_t n) noexcept
	{
		if (n == 0 || null_bytes == nullptr)
		{
			set_all_valid();
			return;
		}
		const uint16_t clamped = std::min<uint16_t>(n, Capacity);
		const uint16_t nwords = (clamped + 63u) / 64u;
		uint64_t any_null_bits = 0;
		for (uint16_t w = 0; w < nwords; ++w)
		{
			const uint16_t base = static_cast<uint16_t>(w * 64u);
			const uint16_t limit = std::min<uint16_t>(64u, static_cast<uint16_t>(clamped - base));
			const uint64_t null_mask = bitmask_util::PackNonZeroBytes64(null_bytes + base, limit);
			const uint64_t tail = (w + 1 == nwords) ? tail_mask(clamped) : ~uint64_t{0};
			const uint64_t masked_null = null_mask & tail;
			any_null_bits |= masked_null;
			words[w] = ~masked_null;
		}
		if (nwords < kWordCount)
			std::memset(words + nwords, 0xFF, (kWordCount - nwords) * sizeof(uint64_t));
		all_valid = (any_null_bits == 0);
	}

	inline void to_null_bytes(uint8_t *null_bytes, uint16_t n) const noexcept
	{
		if (n == 0 || null_bytes == nullptr)
			return;
		const uint16_t clamped = std::min<uint16_t>(n, Capacity);
		if (all_valid)
		{
			std::memset(null_bytes, 0, clamped);
			return;
		}
		const uint16_t nwords = (clamped + 63u) / 64u;
		for (uint16_t w = 0; w < nwords; ++w)
		{
			const uint64_t word = words[w];
			const uint16_t base = static_cast<uint16_t>(w * 64u);
			const uint16_t limit = std::min<uint16_t>(64u, static_cast<uint16_t>(clamped - base));
			if (word == ~uint64_t{0})
			{
				std::memset(null_bytes + base, 0, limit);
				continue;
			}
			const uint64_t null_word = ~word;
			uint16_t bit = 0;
			for (; bit + 8u <= limit; bit += 8u)
				bitmask_util::UnpackMask8ToBytes(static_cast<uint8_t>(null_word >> bit),
												 null_bytes + base + bit);
			for (; bit < limit; ++bit)
				null_bytes[base + bit] = static_cast<uint8_t>((null_word >> bit) & uint64_t{1});
		}
	}
};

using EvalValidityMask = ValidityMask<kDefaultChunkCapacity>;

static_assert(std::is_standard_layout_v<EvalValidityMask>,
			  "EvalValidityMask must remain standard-layout for LLVM JIT ABI");
static_assert(offsetof(EvalValidityMask, words) == 0,
			  "EvalValidityMask::words must start at offset 0");
static_assert(offsetof(EvalValidityMask, all_valid) ==
				  EvalValidityMask::kWordCount * sizeof(uint64_t),
			  "EvalValidityMask::all_valid offset must match JIT expectation");
static_assert(sizeof(EvalValidityMask::all_valid) == 1,
			  "EvalValidityMask::all_valid must be 1 byte");

}  // namespace yaap::core
