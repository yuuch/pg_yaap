#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "vector/yaap_jit_provider.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct YaapJitShmCacheStats {
	bool     active;
	uint32_t max_slots;
	uint32_t ready_entries;
	uint32_t compiling_entries;
	uint32_t data_capacity;
	uint32_t data_used;
	uint64_t hits;
	uint64_t misses;
	uint64_t stores;
	uint64_t single_flight_waits;
	uint64_t ring_resets;
	uint64_t bytes_stored;
} YaapJitShmCacheStats;

/* Postmaster hooks (called from _PG_init via shmem_request_hook / shmem_startup_hook) */
void pg_yaap_jit_shm_request(void);
void pg_yaap_jit_shm_startup(void);

/* Returns true and populates *out_cbs if the cluster-wide shmem PIC cache is active. */
bool pg_yaap_jit_shm_cache_get_callbacks(YaapJitObjCacheCallbacks *out_cbs);

/* Fast LW_SHARED check: true if (key_hash, kind_tag) is READY in shared memory. */
bool pg_yaap_jit_shm_cache_has_ready(uint64_t key_hash, uint32_t kind_tag);

/* Populates telemetry snapshot (safe even when shmem cache is inactive). */
void pg_yaap_jit_shm_cache_get_stats(YaapJitShmCacheStats *out_stats);

#ifdef __cplusplus
}
#endif
