#pragma once

extern "C" {
#include "postgres.h"
#include "port/atomics.h"
#include "utils/dsa.h"
struct SharedFileSet;
}

#include <cstdint>

namespace pg_yaap {
namespace buffer {

/*
 * Query-scoped accounting for shared breaker storage.
 *
 * This is deliberately a small control object.  It lives in DSA, while the
 * actual payload is owned by an arena.  Writers charge at arena/slab
 * granularity; no hot-path row operation should touch these counters.
 */
struct YaapBufferSharedState
{
	uint64_t hard_limit;
	uint64_t soft_limit;
	uint64_t global_hard_limit;
	dsa_pointer small_arena_dp;
	dsa_pointer large_arena_dp;
	pg_atomic_uint64 resident_bytes;
	pg_atomic_uint64 global_charged_bytes;
	pg_atomic_uint64 spill_bytes;
	pg_atomic_uint64 peak_resident_bytes;
	pg_atomic_uint64 allocation_count;
	pg_atomic_uint64 pressure_epoch;
};

void YaapBufferSharedStateInit(YaapBufferSharedState *state,
							   uint64_t hard_limit,
							   uint64_t soft_limit,
							   uint64_t global_hard_limit = 0);

void YaapBufferRegisterArenas(YaapBufferSharedState *state,
							  dsa_pointer small_arena_dp,
							  dsa_pointer large_arena_dp);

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

/* Process-local mapping from a query's YaapBufferSharedState to its DSM-backed
 * SharedFileSet so internal eviction paths (segment arena / row-ref allocation)
 * can spill never-before-spilled PUBLISHED segments without storing process-local
 * pointers inside shared DSA memory. */
void YaapBufferRegisterLocalSpillFileSet(const YaapBufferSharedState *state,
                                         SharedFileSet *fileset);
void YaapBufferUnregisterLocalSpillFileSet(const YaapBufferSharedState *state);
SharedFileSet *YaapBufferLookupLocalSpillFileSet(const YaapBufferSharedState *state);

}  /* namespace buffer */
}  /* namespace pg_yaap */
