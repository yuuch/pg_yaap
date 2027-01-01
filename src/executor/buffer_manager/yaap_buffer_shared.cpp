#include "buffer_manager/yaap_buffer_shared.hpp"

#include "common/exec_error.hpp"

#include <cstdio>

namespace pg_yaap {
namespace buffer {

namespace {

static constexpr uint32_t kYaapGlobalBudgetMagic = 0x59474D42u;
static constexpr const char *kYaapGlobalBudgetSegName = "pg_yaap_global_memory_budget_v1";

struct YaapGlobalMemoryBudgetSeg
{
	uint32_t magic;
	uint32_t reserved;
	YaapAtomicU64 active_resident_bytes;
	YaapAtomicU64 peak_resident_bytes;
};

static YaapGlobalMemoryBudgetSeg *g_global_budget_seg = nullptr;

static void
InitGlobalBudgetSeg(void *ptr)
{
	auto *seg = static_cast<YaapGlobalMemoryBudgetSeg *>(ptr);
	seg->magic = kYaapGlobalBudgetMagic;
	seg->reserved = 0;
	YaapAtomicInit(&seg->active_resident_bytes, 0);
	YaapAtomicInit(&seg->peak_resident_bytes, 0);
}

static void
UpdateAtomicPeak(YaapAtomicU64 *peak_cell, uint64_t val) noexcept
{
	uint64_t peak = YaapAtomicRead(peak_cell);
	while (val > peak &&
	       !YaapAtomicCompareExchange(peak_cell, &peak, val))
		;
}

static void
UpdatePeak(YaapBufferSharedState *state, uint64_t resident) noexcept
{
	UpdateAtomicPeak(&state->peak_resident_bytes, resident);
}

static bool
TryChargeGlobalBytes(uint64_t global_limit, uint64_t bytes)
{
	if (global_limit == 0 || bytes == 0)
		return true;
	if (g_global_budget_seg == nullptr)
		return !GetExecHostRuntimeOps().is_under_postmaster();
	if (bytes > global_limit)
		return false;

	uint64_t cur = YaapAtomicRead(&g_global_budget_seg->active_resident_bytes);
	for (;;)
	{
		if (cur > global_limit - bytes)
			return false;
		uint64_t expected = cur;
		if (YaapAtomicCompareExchange(&g_global_budget_seg->active_resident_bytes,
		                              &expected,
		                              cur + bytes))
		{
			UpdateAtomicPeak(&g_global_budget_seg->peak_resident_bytes, cur + bytes);
			return true;
		}
		cur = expected;
	}
}

static void
SubtractGlobalBytesSaturating(uint64_t bytes) noexcept
{
	if (bytes == 0 || g_global_budget_seg == nullptr)
		return;
	uint64_t cur = YaapAtomicRead(&g_global_budget_seg->active_resident_bytes);
	for (;;)
	{
		const uint64_t next = (cur >= bytes) ? (cur - bytes) : 0;
		uint64_t expected = cur;
		if (YaapAtomicCompareExchange(&g_global_budget_seg->active_resident_bytes,
		                              &expected,
		                              next))
			return;
		cur = expected;
	}
}

}  /* namespace */

void
YaapBufferPreattachGlobalBudget(bool warn_if_local)
{
	const auto &ops = GetExecHostRuntimeOps();
	if (g_global_budget_seg != nullptr || !ops.is_under_postmaster())
		return;
	void *ptr = ops.attach_global_budget_segment(
		kYaapGlobalBudgetSegName,
		sizeof(YaapGlobalMemoryBudgetSeg),
		InitGlobalBudgetSeg,
		warn_if_local);
	if (ptr == nullptr)
		return;
	auto *seg = static_cast<YaapGlobalMemoryBudgetSeg *>(ptr);
	if (seg->magic != kYaapGlobalBudgetMagic)
		YaapThrowInternalError("pg_yaap: global memory budget segment has invalid magic");
	g_global_budget_seg = seg;
}

uint64_t
YaapBufferGlobalResidentBytes(void)
{
	if (g_global_budget_seg == nullptr)
		return 0;
	return YaapAtomicRead(&g_global_budget_seg->active_resident_bytes);
}

uint64_t
YaapBufferEffectiveHardLimit(const YaapBufferSharedState *state)
{
	if (state == nullptr)
		return 0;
	uint64_t eff = state->hard_limit;
	if (state->global_hard_limit > 0 && g_global_budget_seg != nullptr)
	{
		const uint64_t local_res = YaapBufferResidentBytes(state);
		const uint64_t global_res = YaapBufferGlobalResidentBytes();
		const uint64_t global_free =
			(state->global_hard_limit > global_res) ? (state->global_hard_limit - global_res) : 0;
		const uint64_t dyn_cap = local_res + global_free;
		if (dyn_cap < eff)
			eff = dyn_cap;
	}
	return eff;
}

void
YaapBufferReleaseAllGlobalBytes(YaapBufferSharedState *state)
{
	if (state == nullptr || state->global_hard_limit == 0)
		return;
	const uint64_t remaining = YaapAtomicExchange(&state->global_charged_bytes, 0);
	if (remaining > 0)
		SubtractGlobalBytesSaturating(remaining);
}

void
YaapBufferSharedStateInit(YaapBufferSharedState *state,
                          uint64_t hard_limit,
                          uint64_t soft_limit,
                          uint64_t global_hard_limit)
{
	if (state == nullptr || hard_limit == 0 || soft_limit > hard_limit)
		YaapThrowInternalError("pg_yaap: invalid shared buffer limits");
	if (global_hard_limit > 0 && global_hard_limit < hard_limit)
	{
		hard_limit = global_hard_limit;
		const uint64_t global_soft_cap = (global_hard_limit / 4u) * 3u;
		if (soft_limit > global_soft_cap)
			soft_limit = global_soft_cap;
		if (soft_limit > hard_limit)
			soft_limit = hard_limit;
	}
	state->hard_limit = hard_limit;
	state->soft_limit = soft_limit;
	state->global_hard_limit =
		GetExecHostRuntimeOps().has_global_budget_registry() ? global_hard_limit : 0;
	state->small_arena_dp = kInvalidShmemPtr;
	state->large_arena_dp = kInvalidShmemPtr;
	YaapAtomicInit(&state->resident_bytes, 0);
	YaapAtomicInit(&state->global_charged_bytes, 0);
	YaapAtomicInit(&state->spill_bytes, 0);
	YaapAtomicInit(&state->peak_resident_bytes, 0);
	YaapAtomicInit(&state->allocation_count, 0);
	YaapAtomicInit(&state->pressure_epoch, 0);
}

void
YaapBufferRegisterArenas(YaapBufferSharedState *state,
                         YaapShmemPtr small_arena_dp,
                         YaapShmemPtr large_arena_dp)
{
	if (state == nullptr)
		return;
	state->small_arena_dp = small_arena_dp;
	state->large_arena_dp = large_arena_dp;
}

bool
YaapBufferTryChargeExternalBytes(YaapBufferSharedState *state, uint64_t bytes)
{
	if (state == nullptr)
		return false;
	if (bytes > state->hard_limit)
		return false;
	const bool use_global_budget = (state->global_hard_limit > 0 && bytes > 0);
	if (use_global_budget && !TryChargeGlobalBytes(state->global_hard_limit, bytes))
		return false;
	const bool charged_global_seg = (use_global_budget && g_global_budget_seg != nullptr);

	uint64_t resident = YaapAtomicRead(&state->resident_bytes);
	for (;;)
	{
		if (resident > state->hard_limit - bytes)
		{
			if (charged_global_seg)
				SubtractGlobalBytesSaturating(bytes);
			return false;
		}
		uint64_t expected = resident;
		if (YaapAtomicCompareExchange(&state->resident_bytes,
		                              &expected,
		                              resident + bytes))
		{
			if (charged_global_seg)
				YaapAtomicFetchAdd(&state->global_charged_bytes, bytes);
			UpdatePeak(state, resident + bytes);
			if (resident < state->soft_limit && resident + bytes >= state->soft_limit)
				YaapAtomicFetchAdd(&state->pressure_epoch, 1);
			YaapAtomicFetchAdd(&state->allocation_count, 1);
			return true;
		}
		resident = expected;
	}
}

void
YaapBufferChargeExternalBytes(YaapBufferSharedState *state,
                              uint64_t bytes,
                              const char *what)
{
	if (!YaapBufferTryChargeExternalBytes(state, bytes))
	{
		char msg[512];
		char detail[512];
		std::snprintf(msg, sizeof(msg),
		              "pg_yaap: shared buffer limit exceeded while allocating %s",
		              what != nullptr ? what : "storage");
		std::snprintf(detail, sizeof(detail),
		              "requested %llu bytes with %llu bytes resident and a %llu-byte limit",
		              static_cast<unsigned long long>(bytes),
		              static_cast<unsigned long long>(YaapBufferResidentBytes(state)),
		              static_cast<unsigned long long>(state != nullptr ? state->hard_limit : 0));
		YaapThrowErrorWithDetail(YaapSqlState::kOutOfMemory, msg, detail);
	}
}

void
YaapBufferReleaseExternalBytes(YaapBufferSharedState *state, uint64_t bytes)
{
	if (state == nullptr || bytes == 0)
		return;
	uint64_t resident = YaapAtomicRead(&state->resident_bytes);
	for (;;)
	{
		if (resident < bytes)
			YaapThrowInternalError("pg_yaap: shared buffer accounting underflow");
		uint64_t expected = resident;
		if (YaapAtomicCompareExchange(&state->resident_bytes,
		                              &expected,
		                              resident - bytes))
			break;
		resident = expected;
	}
	if (state->global_hard_limit > 0 && g_global_budget_seg != nullptr)
	{
		uint64_t charged = YaapAtomicRead(&state->global_charged_bytes);
		for (;;)
		{
			if (charged == 0)
				break;
			const uint64_t dec = (charged >= bytes) ? bytes : charged;
			uint64_t expected = charged;
			if (YaapAtomicCompareExchange(&state->global_charged_bytes,
			                              &expected,
			                              charged - dec))
			{
				SubtractGlobalBytesSaturating(dec);
				break;
			}
			charged = expected;
		}
	}
}

void
YaapBufferRecordSpillBytes(YaapBufferSharedState *state, uint64_t bytes)
{
	if (state != nullptr && bytes > 0)
		YaapAtomicFetchAdd(&state->spill_bytes, bytes);
}

uint64_t
YaapBufferResidentBytes(const YaapBufferSharedState *state)
{
	return state == nullptr ? 0 : YaapAtomicRead(&state->resident_bytes);
}

bool
YaapBufferOverSoftLimit(const YaapBufferSharedState *state)
{
	if (state == nullptr)
		return false;
	if (YaapBufferResidentBytes(state) >= state->soft_limit)
		return true;
	if (state->global_hard_limit > 0 && g_global_budget_seg != nullptr)
	{
		const uint64_t global_soft = (state->global_hard_limit / 4u) * 3u;
		if (YaapBufferGlobalResidentBytes() >= global_soft)
			return true;
	}
	return false;
}

namespace {

struct LocalSpillFileSetBinding
{
	const YaapBufferSharedState *state = nullptr;
	YaapSpillFileSet *fileset = nullptr;
};

static constexpr size_t kMaxLocalSpillBindings = 16;
static constinit YaapSpinLock g_local_spill_lock{{0u}};
static LocalSpillFileSetBinding g_local_spill_bindings[kMaxLocalSpillBindings];
static size_t g_local_spill_next_evict = 0;

struct ScopedLocalSpillSpinLock {
	ScopedLocalSpillSpinLock() noexcept
	{
		YaapSpinLockAcquire(&g_local_spill_lock);
	}
	~ScopedLocalSpillSpinLock() noexcept
	{
		YaapSpinLockRelease(&g_local_spill_lock);
	}
	ScopedLocalSpillSpinLock(const ScopedLocalSpillSpinLock &) = delete;
	ScopedLocalSpillSpinLock &operator=(const ScopedLocalSpillSpinLock &) = delete;
};

struct ScopedLocalSpillCleanupSpinLock {
	bool acquired = false;
	ScopedLocalSpillCleanupSpinLock() noexcept
		: acquired(YaapSpinLockTryAcquireBounded(&g_local_spill_lock, kYaapCleanupSpinLockTimeoutUs)) {}
	~ScopedLocalSpillCleanupSpinLock() noexcept
	{
		if (acquired)
			YaapSpinLockRelease(&g_local_spill_lock);
	}
	ScopedLocalSpillCleanupSpinLock(const ScopedLocalSpillCleanupSpinLock &) = delete;
	ScopedLocalSpillCleanupSpinLock &operator=(const ScopedLocalSpillCleanupSpinLock &) = delete;
};

}  /* namespace */

void
YaapBufferRegisterLocalSpillFileSet(const YaapBufferSharedState *state,
                                    YaapSpillFileSet *fileset)
{
	if (state == nullptr || fileset == nullptr)
		return;
	ScopedLocalSpillSpinLock lk;
	size_t empty_slot = kMaxLocalSpillBindings;
	for (size_t i = 0; i < kMaxLocalSpillBindings; ++i)
	{
		if (g_local_spill_bindings[i].state == state)
		{
			g_local_spill_bindings[i].fileset = fileset;
			return;
		}
		if (empty_slot == kMaxLocalSpillBindings && g_local_spill_bindings[i].state == nullptr)
			empty_slot = i;
	}
	const size_t slot = (empty_slot < kMaxLocalSpillBindings)
		? empty_slot
		: (g_local_spill_next_evict++ % kMaxLocalSpillBindings);
	g_local_spill_bindings[slot].state = state;
	g_local_spill_bindings[slot].fileset = fileset;
}

void
YaapBufferUnregisterLocalSpillFileSet(const YaapBufferSharedState *state)
{
	if (state == nullptr)
		return;
	ScopedLocalSpillCleanupSpinLock lk;
	if (!lk.acquired)
		return;
	for (size_t i = 0; i < kMaxLocalSpillBindings; ++i)
	{
		if (g_local_spill_bindings[i].state == state)
		{
			g_local_spill_bindings[i].state = nullptr;
			g_local_spill_bindings[i].fileset = nullptr;
		}
	}
}

YaapSpillFileSet *
YaapBufferLookupLocalSpillFileSet(const YaapBufferSharedState *state)
{
	if (state == nullptr)
		return nullptr;
	ScopedLocalSpillSpinLock lk;
	for (size_t i = 0; i < kMaxLocalSpillBindings; ++i)
	{
		if (g_local_spill_bindings[i].state == state)
			return g_local_spill_bindings[i].fileset;
	}
	return nullptr;
}

}  /* namespace buffer */
}  /* namespace pg_yaap */
