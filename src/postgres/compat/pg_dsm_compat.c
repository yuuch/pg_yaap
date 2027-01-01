#include "postgres/compat/pg_dsm_compat.h"

#include "miscadmin.h"
#include "storage/ipc.h"
#include "storage/lwlock.h"

#if PG_VERSION_NUM < 170000
#include "storage/shmem.h"
#include "utils/memutils.h"

#include <string.h>

#define PG_YAAP_LEGACY_MAX_SLOTS 8
#define PG_YAAP_LEGACY_SLOT_NAME_LEN 64
#define PG_YAAP_LEGACY_SLOT_MAX_BYTES 256

typedef struct YaapLegacyNamedSlot
{
	char		name[PG_YAAP_LEGACY_SLOT_NAME_LEN];
	size_t		size;
	bool		in_use;
	bool		initialized;
	uint64		data[(PG_YAAP_LEGACY_SLOT_MAX_BYTES + sizeof(uint64) - 1) / sizeof(uint64)];
} YaapLegacyNamedSlot;

typedef struct YaapLegacyShmemRegistry
{
	YaapLegacyNamedSlot slots[PG_YAAP_LEGACY_MAX_SLOTS];
} YaapLegacyShmemRegistry;

static YaapLegacyShmemRegistry *g_shmem_registry = NULL;
static YaapLegacyShmemRegistry *g_local_registry = NULL;
#endif /* PG_VERSION_NUM < 170000 */

static shmem_request_hook_type prev_shmem_request_hook = NULL;
static shmem_startup_hook_type prev_shmem_startup_hook = NULL;
static int g_executor_lwlock_tranche_id = 0;

static void
yaap_shmem_request(void)
{
	if (prev_shmem_request_hook)
		prev_shmem_request_hook();

	/* Register a dedicated cluster-wide named LWLock tranche so pg_stat_activity
	 * wait events distinguish pg_yaap executor locks from ParallelQueryDSA. */
	RequestNamedLWLockTranche("pg_yaap_executor", 1);

#if PG_VERSION_NUM < 170000
	RequestAddinShmemSpace(MAXALIGN(sizeof(YaapLegacyShmemRegistry)));
#endif
}

static void
yaap_shmem_startup(void)
{
	LWLockPadded *tranche;

	if (prev_shmem_startup_hook)
		prev_shmem_startup_hook();

	tranche = GetNamedLWLockTranche("pg_yaap_executor");
	if (tranche != NULL)
		g_executor_lwlock_tranche_id = (int) tranche->lock.tranche;

#if PG_VERSION_NUM < 170000
	{
		bool		found = false;

		LWLockAcquire(AddinShmemInitLock, LW_EXCLUSIVE);
		g_shmem_registry = (YaapLegacyShmemRegistry *)
			ShmemInitStruct("pg_yaap_legacy_dsm_registry",
							sizeof(YaapLegacyShmemRegistry),
							&found);
		if (!found)
			memset(g_shmem_registry, 0, sizeof(YaapLegacyShmemRegistry));
		LWLockRelease(AddinShmemInitLock);
	}
#endif
}

void
pg_yaap_compat_register_shmem_hooks(void)
{
	if (!process_shared_preload_libraries_in_progress)
		return;

	prev_shmem_request_hook = shmem_request_hook;
	shmem_request_hook = yaap_shmem_request;

	prev_shmem_startup_hook = shmem_startup_hook;
	shmem_startup_hook = yaap_shmem_startup;
}

int
pg_yaap_compat_preloaded_executor_tranche_id(void)
{
	return g_executor_lwlock_tranche_id;
}

#if PG_VERSION_NUM < 170000

bool
pg_yaap_compat_has_shared_named_dsm_registry(void)
{
	return g_shmem_registry != NULL;
}

static void *
lookup_or_create_slot(YaapLegacyShmemRegistry *reg,
					  const char *name,
					  size_t size,
					  PgYaapNamedDsmInitFn init_callback,
					  bool *found)
{
	int			i;
	int			free_idx = -1;

	if (strlen(name) >= PG_YAAP_LEGACY_SLOT_NAME_LEN)
		return NULL;

	for (i = 0; i < PG_YAAP_LEGACY_MAX_SLOTS; i++)
	{
		if (reg->slots[i].in_use)
		{
			if (strncmp(reg->slots[i].name, name, PG_YAAP_LEGACY_SLOT_NAME_LEN) == 0)
			{
				if (reg->slots[i].size < size)
					return NULL;
				if (found != NULL)
					*found = reg->slots[i].initialized;
				if (!reg->slots[i].initialized)
				{
					memset(reg->slots[i].data, 0, sizeof(reg->slots[i].data));
					if (init_callback != NULL)
						init_callback(reg->slots[i].data);
					reg->slots[i].initialized = true;
				}
				return reg->slots[i].data;
			}
		}
		else if (free_idx < 0)
		{
			free_idx = i;
		}
	}

	if (free_idx < 0)
		return NULL;

	strlcpy(reg->slots[free_idx].name, name, PG_YAAP_LEGACY_SLOT_NAME_LEN);
	reg->slots[free_idx].size = size;
	reg->slots[free_idx].initialized = false;
	memset(reg->slots[free_idx].data, 0, sizeof(reg->slots[free_idx].data));
	if (found != NULL)
		*found = false;
	if (init_callback != NULL)
		init_callback(reg->slots[free_idx].data);
	reg->slots[free_idx].in_use = true;
	reg->slots[free_idx].initialized = true;
	return reg->slots[free_idx].data;
}

void *
pg_yaap_compat_get_named_dsm_segment_legacy(const char *name,
											size_t size,
											PgYaapNamedDsmInitFn init_callback,
											bool *found)
{
	void	   *ptr;

	if (found != NULL)
		*found = false;

	/* Large optional caches (e.g. cross-backend JIT object cache) degrade
	 * cleanly to session-local mode on PG 15-16. */
	if (name == NULL || size > PG_YAAP_LEGACY_SLOT_MAX_BYTES)
		return NULL;

	if (g_shmem_registry != NULL)
	{
		LWLockAcquire(AddinShmemInitLock, LW_EXCLUSIVE);
		ptr = lookup_or_create_slot(g_shmem_registry, name, size, init_callback, found);
		LWLockRelease(AddinShmemInitLock);
		return ptr;
	}

	/* Graceful zero-restart fallback when pg_yaap was loaded via CREATE EXTENSION / LOAD
	 * without shared_preload_libraries on PG 15-16. */
	if (g_local_registry == NULL)
		g_local_registry = (YaapLegacyShmemRegistry *)
			MemoryContextAllocZero(TopMemoryContext, sizeof(YaapLegacyShmemRegistry));

	return lookup_or_create_slot(g_local_registry, name, size, init_callback, found);
}

#endif /* PG_VERSION_NUM < 170000 */
