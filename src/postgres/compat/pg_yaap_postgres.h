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
#if PG_VERSION_NUM >= 160000
#include "varatt.h"
#endif
#include "port/atomics.h"
#include "utils/memutils.h"
#include "utils/wait_event.h"

/*
 * Allocate `size` bytes aligned to `alignto` (must be a power of two).
 * Pointers returned by pg_yaap_compat_alloc_aligned() MUST be released only
 * via pg_yaap_compat_free_aligned() (never raw pfree/repalloc/GetMemoryChunkContext),
 * because PostgreSQL 15 lacks native MemoryContextAllocAligned().
 */
static inline void *
pg_yaap_compat_alloc_aligned(MemoryContext mcxt, Size size, Size alignto, int flags)
{
#if PG_VERSION_NUM >= 160000
	return MemoryContextAllocAligned(mcxt, size, alignto, flags);
#else
	Size align = alignto < sizeof(void *) ? sizeof(void *) : alignto;
	Size total;
	int alloc_flags = flags;
	void *raw;
	uintptr_t aligned_addr;
	void **slot;

	Assert((align & (align - 1)) == 0);
	if ((align & (align - 1)) != 0 ||
		align > (Size) (128 * 1024 * 1024) ||
		size > ((Size) -1) - align - sizeof(void *))
		return NULL;
	total = size + align + sizeof(void *);
	if (total > MaxAllocSize)
		alloc_flags |= MCXT_ALLOC_HUGE;
	raw = MemoryContextAllocExtended(mcxt, total, alloc_flags);
	if (raw == NULL)
		return NULL;
	aligned_addr = ((uintptr_t) raw + sizeof(void *) + align - 1) &
		~(uintptr_t) (align - 1);
	slot = (void **) aligned_addr;
	slot[-1] = raw;
	return (void *) aligned_addr;
#endif
}

static inline void
pg_yaap_compat_free_aligned(void *ptr)
{
#if PG_VERSION_NUM >= 160000
	if (ptr != NULL)
		pfree(ptr);
#else
	if (ptr != NULL)
	{
		void *raw = ((void **) ptr)[-1];
		pfree(raw);
	}
#endif
}

#if PG_VERSION_NUM >= 160000
#define PG_YAAP_INSTR_TIME_GET_NANOSEC(t) INSTR_TIME_GET_NANOSEC(t)
#elif !defined(WIN32) && defined(HAVE_CLOCK_GETTIME)
#define PG_YAAP_INSTR_TIME_GET_NANOSEC(t) \
	(((uint64) (t).tv_sec * (uint64) 1000000000) + (uint64) (t).tv_nsec)
#else
#define PG_YAAP_INSTR_TIME_GET_NANOSEC(t) \
	((uint64) (INSTR_TIME_GET_MICROSEC(t) * (uint64) 1000))
#endif

#if PG_VERSION_NUM >= 160000
#define PG_YAAP_FILE_WRITE(file, data, amount, offset, wait_event) \
	FileWrite((file), (data), (amount), (offset), (wait_event))
#define PG_YAAP_BUFFILE_WRITE(file, ptr, size) \
	BufFileWrite((file), (ptr), (size))
#define PG_YAAP_BUFFILE_READ_EXACT(file, ptr, size) \
	BufFileReadExact((file), (ptr), (size))
#else
#define PG_YAAP_FILE_WRITE(file, data, amount, offset, wait_event) \
	FileWrite((file), (char *) (data), (int) (amount), (offset), (wait_event))
#define PG_YAAP_BUFFILE_WRITE(file, ptr, size) \
	BufFileWrite((file), (void *) (ptr), (size))
#define PG_YAAP_BUFFILE_READ_EXACT(file, ptr, size) \
	do { \
		size_t _yaap_req = (size); \
		size_t _yaap_got = BufFileRead((file), (ptr), _yaap_req); \
		if (_yaap_got != _yaap_req) \
			ereport(ERROR, \
					(errcode_for_file_access(), \
					 errmsg("could not read temporary file: read only %zu of %zu bytes", \
							_yaap_got, _yaap_req))); \
	} while (0)
#endif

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
