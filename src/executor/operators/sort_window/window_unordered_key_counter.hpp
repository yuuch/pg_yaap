#pragma once

#include "common/exec_host_runtime.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "buffer_manager/yaap_buffer_shared.hpp"
#include "common/memory.hpp"

namespace pg_yaap {
namespace pipeline {

/*
 * Bounded, budget-charged open-addressing per-worker frequency counter for
 * unordered partitioned ROW_NUMBER() <= K pre-filtering.
 *
 * Unlike an unbounded std::unordered_map, table growth is capped by both
 * kMaxCapacity (65536 slots = 1 MiB) and 1/16th of the query memory budget,
 * and every byte of table capacity is charged against YaapBufferSharedState.
 * When the table reaches its cap or the memory budget refuses growth, new keys
 * conservatively return true so rows spill safely through YaapSegmentedTdc,
 * while already-tracked hot keys continue pruning duplicates > rank_limit.
 */
class WindowUnorderedKeyCounter {
public:
	static constexpr size_t kInitialCapacity = 1024u;
	static constexpr size_t kMaxCapacity = 65536u;

	struct Slot {
		uint64_t key = 0;
		uint64_t count = 0;
	};

	explicit WindowUnorderedKeyCounter(YaapMemoryContext mcxt)
		: slots_(PgMemoryContextAllocator<Slot>(mcxt))
	{
	}
	~WindowUnorderedKeyCounter() { Release(); }

	WindowUnorderedKeyCounter(const WindowUnorderedKeyCounter &) = delete;
	WindowUnorderedKeyCounter &operator=(const WindowUnorderedKeyCounter &) = delete;

	bool TryAdmit(uint64_t key, uint64_t rank_limit, buffer::YaapBufferSharedState *budget)
	{
		if (rank_limit == 0)
			return false;
		if (slots_.empty() && !TryGrow(budget))
			return true;

		size_t idx = static_cast<size_t>(HashKey(key)) & mask_;
		for (;;)
		{
			Slot &slot = slots_[idx];
			if (slot.count == 0)
			{
				if (used_ >= max_used_)
				{
					if (!TryGrow(budget))
						return true;
					idx = static_cast<size_t>(HashKey(key)) & mask_;
					while (slots_[idx].count != 0)
						idx = (idx + 1u) & mask_;
					slots_[idx] = Slot{key, 1u};
					++used_;
					return true;
				}
				slot = Slot{key, 1u};
				++used_;
				return true;
			}
			if (slot.key == key)
			{
				if (slot.count >= rank_limit)
					return false;
				++slot.count;
				return true;
			}
			idx = (idx + 1u) & mask_;
		}
	}

	void Release() noexcept
	{
		PgVector<Slot>(slots_.get_allocator()).swap(slots_);
		mask_ = 0;
		used_ = 0;
		max_used_ = 0;
		if (charged_budget_ != nullptr && charged_bytes_ > 0)
			buffer::YaapBufferReleaseExternalBytes(charged_budget_, charged_bytes_);
		charged_bytes_ = 0;
		charged_budget_ = nullptr;
	}

	size_t capacity() const noexcept { return slots_.size(); }
	size_t size() const noexcept { return used_; }
	uint64_t charged_bytes() const noexcept { return charged_bytes_; }

private:
	static uint64_t HashKey(uint64_t key) noexcept
	{
		uint64_t h = key;
		h ^= h >> 30;
		h *= 0xbf58476d1ce4e5b9ULL;
		h ^= h >> 27;
		h *= 0x94d049bb133111ebULL;
		h ^= h >> 31;
		return h;
	}

	bool TryGrow(buffer::YaapBufferSharedState *budget)
	{
		const size_t cur_cap = slots_.size();
		const size_t next_cap = (cur_cap == 0) ? kInitialCapacity : (cur_cap * 2u);
		if (next_cap > kMaxCapacity)
			return false;

		const uint64_t next_bytes = static_cast<uint64_t>(next_cap) * sizeof(Slot);
		uint64_t delta_bytes = 0;
		bool charged_now = false;
		if (budget != nullptr)
		{
			if (charged_budget_ != nullptr && charged_budget_ != budget)
				return false;
			const uint64_t budget_ref =
				(budget->soft_limit > 0) ? budget->soft_limit : budget->hard_limit;
			const uint64_t max_budget_bytes = std::min<uint64_t>(
				static_cast<uint64_t>(kMaxCapacity) * sizeof(Slot),
				std::max<uint64_t>(static_cast<uint64_t>(kInitialCapacity) * sizeof(Slot),
				                   budget_ref / 16u));
			if (next_bytes > max_budget_bytes)
				return false;
			delta_bytes = next_bytes - charged_bytes_;
			if (!buffer::YaapBufferTryChargeExternalBytes(budget, delta_bytes))
				return false;
			charged_now = true;
		}

		try
		{
			PgVector<Slot> next_slots(next_cap);
			const size_t next_mask = next_cap - 1u;
			for (const Slot &s : slots_)
			{
				if (s.count == 0)
					continue;
				size_t idx = static_cast<size_t>(HashKey(s.key)) & next_mask;
				while (next_slots[idx].count != 0)
					idx = (idx + 1u) & next_mask;
				next_slots[idx] = s;
			}
			slots_.swap(next_slots);
			mask_ = next_mask;
			max_used_ = (next_cap * 7u) / 10u;
			if (charged_now)
			{
				charged_budget_ = budget;
				charged_bytes_ = next_bytes;
			}
			return true;
		}
		catch (...)
		{
			if (charged_now && delta_bytes > 0)
				buffer::YaapBufferReleaseExternalBytes(budget, delta_bytes);
			throw;
		}
	}

	PgVector<Slot> slots_;
	size_t mask_ = 0;
	size_t used_ = 0;
	size_t max_used_ = 0;
	uint64_t charged_bytes_ = 0;
	buffer::YaapBufferSharedState *charged_budget_ = nullptr;
};

}  // namespace pipeline
}  // namespace pg_yaap
