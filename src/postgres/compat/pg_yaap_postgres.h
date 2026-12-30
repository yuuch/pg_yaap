#ifndef PG_YAAP_POSTGRES_H
#define PG_YAAP_POSTGRES_H

/*
 * Include PostgreSQL server headers inside an extern "C" block when
 * compiling as C++, then undef common gettext macros to avoid conflicts
 * with system <libintl.h> pulled in by C++ standard headers.
 */

#ifdef __cplusplus
extern "C" {
#endif

#include "postgres.h"
#include "port/atomics.h"
#include "utils/wait_event.h"

/*
 * Bridge uint64_t* (unsigned long long* on macOS LP64) to PostgreSQL's
 * uint64* (unsigned long* in PG 15-17 on macOS LP64) for atomic CAS.
 */
static inline bool
pg_yaap_atomic_compare_exchange_u64(pg_atomic_uint64 *ptr,
									uint64_t *expected,
									uint64_t newval)
{
	uint64 expected_pg = (uint64) *expected;
	bool ok = pg_atomic_compare_exchange_u64(ptr, &expected_pg, (uint64) newval);

	*expected = (uint64_t) expected_pg;
	return ok;
}

#if PG_VERSION_NUM < 170000
static inline uint32
pg_atomic_read_membarrier_u32(volatile pg_atomic_uint32 *ptr)
{
	uint32 val;

	pg_memory_barrier();
	val = pg_atomic_read_u32(ptr);
	pg_memory_barrier();
	return val;
}

static inline void
pg_atomic_write_membarrier_u32(volatile pg_atomic_uint32 *ptr, uint32 val)
{
	pg_memory_barrier();
	pg_atomic_write_u32(ptr, val);
	pg_memory_barrier();
}

static inline uint64
pg_atomic_read_membarrier_u64(volatile pg_atomic_uint64 *ptr)
{
	uint64 val;

	pg_memory_barrier();
	val = pg_atomic_read_u64(ptr);
	pg_memory_barrier();
	return val;
}

static inline void
pg_atomic_write_membarrier_u64(volatile pg_atomic_uint64 *ptr, uint64 val)
{
	pg_memory_barrier();
	pg_atomic_write_u64(ptr, val);
	pg_memory_barrier();
}
#endif

static inline uint32
pg_yaap_compat_wait_event_extension_new(const char *wait_event_name)
{
#if PG_VERSION_NUM >= 170000
	return WaitEventExtensionNew(wait_event_name);
#else
	(void) wait_event_name;
	return PG_WAIT_EXTENSION;
#endif
}

#ifdef __cplusplus
}
#endif

#ifdef gettext
#undef gettext
#endif
#ifdef dgettext
#undef dgettext
#endif
#ifdef dngettext
#undef dngettext
#endif
#ifdef ngettext
#undef ngettext
#endif
#ifdef textdomain
#undef textdomain
#endif

#endif /* PG_YAAP_POSTGRES_H */
