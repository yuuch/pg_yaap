#ifndef PG_YAAP_ADAPTER_POSTGRES_DSM_COMPAT_H
#define PG_YAAP_ADAPTER_POSTGRES_DSM_COMPAT_H

#ifdef __cplusplus
extern "C" {
#endif

#include "postgres.h"
#include "storage/dsm_registry.h"

typedef void (*PgYaapNamedDsmInitFn)(void *ptr);

#if PG_VERSION_NUM >= 190000
static inline void
pg_yaap_compat_named_dsm_trampoline(void *ptr, void *arg)
{
	PgYaapNamedDsmInitFn fn = (PgYaapNamedDsmInitFn) arg;

	if (fn != NULL)
		fn(ptr);
}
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
#else
	return GetNamedDSMSegment(name, size, init_callback, found);
#endif
}

#ifdef __cplusplus
}
#endif

#endif /* PG_YAAP_ADAPTER_POSTGRES_DSM_COMPAT_H */
