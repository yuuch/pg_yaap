#ifndef PG_YAAP_ADAPTER_POSTGRES_DSM_COMPAT_H
#define PG_YAAP_ADAPTER_POSTGRES_DSM_COMPAT_H

#ifdef __cplusplus
extern "C" {
#endif

#include "postgres.h"
#include "utils/dsa.h"
#if PG_VERSION_NUM >= 170000
#include "storage/dsm_registry.h"
#endif

typedef void (*PgYaapNamedDsmInitFn)(void *ptr);

void pg_yaap_compat_register_shmem_hooks(void);
int pg_yaap_compat_preloaded_executor_tranche_id(void);

#if PG_VERSION_NUM >= 170000
static inline bool
pg_yaap_compat_has_shared_named_dsm_registry(void)
{
	return true;
}

static inline bool
pg_yaap_compat_named_dsm_supports_large_segments(void)
{
	return true;
}
#else
bool pg_yaap_compat_has_shared_named_dsm_registry(void);

static inline bool
pg_yaap_compat_named_dsm_supports_large_segments(void)
{
	return false;
}
#endif

#if PG_VERSION_NUM >= 190000
static inline void
pg_yaap_compat_named_dsm_trampoline(void *ptr, void *arg)
{
	PgYaapNamedDsmInitFn fn = (PgYaapNamedDsmInitFn) arg;

	if (fn != NULL)
		fn(ptr);
}
#endif

#if PG_VERSION_NUM < 170000
void *pg_yaap_compat_get_named_dsm_segment_legacy(const char *name,
												  size_t size,
												  PgYaapNamedDsmInitFn init_callback,
												  bool *found);
#endif

static inline void *
pg_yaap_compat_get_named_dsm_segment(const char *name,
									 size_t size,
									 PgYaapNamedDsmInitFn init_callback,
									 bool *found)
{
#if PG_VERSION_NUM >= 190000
	return GetNamedDSMSegment(name,
							  size,
							  pg_yaap_compat_named_dsm_trampoline,
							  found,
							  (void *) init_callback);
#elif PG_VERSION_NUM >= 170000
	return GetNamedDSMSegment(name, size, init_callback, found);
#else
	return pg_yaap_compat_get_named_dsm_segment_legacy(name, size, init_callback, found);
#endif
}

static inline size_t
pg_yaap_compat_dsa_get_total_size(dsa_area *area)
{
#if PG_VERSION_NUM >= 170000
	return dsa_get_total_size(area);
#else
	(void) area;
	return 0;
#endif
}

#ifdef __cplusplus
}
#endif

#endif /* PG_YAAP_ADAPTER_POSTGRES_DSM_COMPAT_H */
