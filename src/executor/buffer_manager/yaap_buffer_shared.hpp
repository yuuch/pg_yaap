#pragma once

#include <cstdint>

#include "common/exec_host_runtime.hpp"
#include "common/yaap_atomics.hpp"

namespace pg_yaap {
namespace buffer {

/*
 * Query-scoped accounting for shared breaker storage.
 *
 * This is deliberately a small control object.  It lives in shared memory,
 * while the actual payload is owned by an arena.  Writers charge at arena/slab
 * granularity; no hot-path row operation should touch these counters.
 */
struct YaapBufferSharedState
{
	uint64_t hard_limit;
	uint64_t soft_limit;
	uint64_t global_hard_limit;
	YaapShmemPtr small_arena_dp;
	YaapShmemPtr large_arena_dp;
	YaapAtomicU64 resident_bytes;
	YaapAtomicU64 global_charged_bytes;
	YaapAtomicU64 spill_bytes;
	YaapAtomicU64 peak_resident_bytes;
	YaapAtomicU64 allocation_count;
	YaapAtomicU64 pressure_epoch;
};

void YaapBufferSharedStateInit(YaapBufferSharedState *state,
                               uint64_t hard_limit,
                               uint64_t soft_limit,
                               uint64_t global_hard_limit = 0);

void YaapBufferRegisterArenas(YaapBufferSharedState *state,
                              YaapShmemPtr small_arena_dp,
                              YaapShmemPtr large_arena_dp);

void YaapBufferPreattachGlobalBudget(bool warn_if_local = true);
void YaapBufferReleaseAllGlobalBytes(YaapBufferSharedState *state);
uint64_t YaapBufferGlobalResidentBytes(void);
uint64_t YaapBufferEffectiveHardLimit(const YaapBufferSharedState *state);

bool YaapBufferTryChargeExternalBytes(YaapBufferSharedState *state,
                                      uint64_t bytes);

void YaapBufferChargeExternalBytes(YaapBufferSharedState *state,
                                   uint64_t bytes,
                                   const char *what);

void YaapBufferReleaseExternalBytes(YaapBufferSharedState *state,
                                    uint64_t bytes);

void YaapBufferRecordSpillBytes(YaapBufferSharedState *state, uint64_t bytes);

uint64_t YaapBufferResidentBytes(const YaapBufferSharedState *state);
bool YaapBufferOverSoftLimit(const YaapBufferSharedState *state);

/* Process-local mapping from a query's YaapBufferSharedState to its
 * spill file set so internal eviction paths (segment arena / row-ref allocation)
 * can spill never-before-spilled PUBLISHED segments without storing process-local
 * pointers inside shared memory. */
void YaapBufferRegisterLocalSpillFileSet(const YaapBufferSharedState *state,
                                         YaapSpillFileSet *fileset);
void YaapBufferUnregisterLocalSpillFileSet(const YaapBufferSharedState *state);
YaapSpillFileSet *YaapBufferLookupLocalSpillFileSet(const YaapBufferSharedState *state);

}  /* namespace buffer */
}  /* namespace pg_yaap */
