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
