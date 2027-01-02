#include "postgres/compat/pg_yaap_postgres.h"

extern "C" {
#include "postgres.h"
#include "miscadmin.h"
#include "postgres/compat/pg_compat.h"
#include "postgres/compat/pg_dsm_compat.h"
#include "storage/buffile.h"
#include "storage/fd.h"
#include "storage/fileset.h"
#include "storage/latch.h"
#include "storage/lwlock.h"
#include "storage/proc.h"
#include "storage/procarray.h"
#include "storage/sharedfileset.h"
#include "utils/dsa.h"
#include "utils/elog.h"
#include "utils/memutils.h"
#include "utils/palloc.h"
#include "utils/wait_event.h"
}

#include "common/dsa_allocation.hpp"
#include "common/exec_host_runtime.hpp"
#include "common/yaap_atomics.hpp"
#include "pg_exec_host_runtime.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"

#include <cerrno>
#include <cstdio>
#include <fcntl.h>
#include <sys/stat.h>

namespace yaap::postgres {

namespace {

static_assert(PG_CACHE_LINE_SIZE == ::pg_yaap::kYaapCacheLineSize,
              "kYaapCacheLineSize must match PG_CACHE_LINE_SIZE");
static_assert(MAXIMUM_ALIGNOF == ::pg_yaap::kYaapMaxAlign,
              "kYaapMaxAlign must match MAXIMUM_ALIGNOF");
static_assert(static_cast<size_t>(MaxAllocSize) == ::pg_yaap::kYaapMaxStandardAllocBytes,
              "kYaapMaxStandardAllocBytes must match MaxAllocSize");
static_assert(sizeof(LWLock) <= sizeof(::pg_yaap::YaapSharedRwLock),
              "LWLock must fit inside YaapSharedRwLock");
static_assert(alignof(::pg_yaap::YaapSharedRwLock) >= alignof(LWLock),
              "YaapSharedRwLock alignment must satisfy LWLock");

LWLock *
AsPgLwLock(::pg_yaap::YaapSharedRwLock *lock) noexcept
{
	return reinterpret_cast<LWLock *>(&lock->opaque[0]);
}

LWLockMode
ToPgLwLockMode(::pg_yaap::YaapRwLockMode mode) noexcept
{
	return mode == ::pg_yaap::YaapRwLockMode::EXCLUSIVE ? LW_EXCLUSIVE : LW_SHARED;
}

int
GetYaapRuntimeLwLockTrancheId() noexcept
{
	static int s_cached_tranche_id = 0;
	if (s_cached_tranche_id > 0)
		return s_cached_tranche_id;

	const int preloaded = pg_yaap_compat_preloaded_executor_tranche_id();
	if (preloaded > 0)
	{
		s_cached_tranche_id = preloaded;
		return s_cached_tranche_id;
	}

	int resolved = LWTRANCHE_PARALLEL_QUERY_DSA;
	InvokePgCleanupNoThrow([&]() {
		resolved = pg_yaap_compat_executor_lwlock_tranche_id();
	});
	if (resolved != LWTRANCHE_PARALLEL_QUERY_DSA ||
	    !pg_yaap_compat_executor_tranche_supports_dynamic_load())
		s_cached_tranche_id = resolved;
	return resolved;
}

::pg_yaap::YaapMemoryContext
PgCurrentMemoryContext() noexcept
{
	return CurrentMemoryContext;
}

::pg_yaap::YaapMemoryContext
PgSwitchMemoryContext(::pg_yaap::YaapMemoryContext target) noexcept
{
	return MemoryContextSwitchTo(target);
}

bool
PgInTransientScratchContext() noexcept
{
	return InTransientScratchContext();
}

void
PgAdjustTransientScratchDepth(int delta) noexcept
{
	TransientScratchContextDepth() += delta;
}

int
ToPgMcxtFlags(uint32_t flags) noexcept
{
	int pg_flags = 0;
	if ((flags & ::pg_yaap::kHostAllocHuge) != 0)
		pg_flags |= MCXT_ALLOC_HUGE;
	if ((flags & ::pg_yaap::kHostAllocNoOom) != 0)
		pg_flags |= MCXT_ALLOC_NO_OOM;
	if ((flags & ::pg_yaap::kHostAllocZero) != 0)
		pg_flags |= MCXT_ALLOC_ZERO;
	return pg_flags;
}

void *
PgMcxtAlloc(::pg_yaap::YaapMemoryContext mcxt, size_t bytes, size_t align, uint32_t flags)
{
	MemoryContext target = (mcxt != nullptr) ? mcxt : CurrentMemoryContext;
	int pg_flags = ToPgMcxtFlags(flags);
	if (bytes > MaxAllocSize)
		pg_flags |= MCXT_ALLOC_HUGE;
	return InvokePgKernelCall([&]() -> void * {
		if (align > MAXIMUM_ALIGNOF)
			return pg_yaap_compat_alloc_aligned(target, bytes, align, pg_flags);
		return MemoryContextAllocExtended(target, bytes, pg_flags);
	});
}

void
PgMcxtFree(void *ptr, bool aligned) noexcept
{
	if (ptr == nullptr)
		return;
	InvokePgCleanupNoThrow([&]() {
		if (aligned)
			pg_yaap_compat_free_aligned(ptr);
		else
			pfree(ptr);
	});
}

::pg_yaap::YaapMemoryContext
PgMcxtCreateChild(::pg_yaap::YaapMemoryContext parent,
                  const char *name,
                  size_t min_size,
                  size_t init_size,
                  size_t max_size)
{
	MemoryContext p = (parent != nullptr) ? parent : CurrentMemoryContext;
	const char *ctx_name = (name != nullptr) ? name : "pg_yaap executor context";
	return InvokePgKernelCall([&]() {
		return AllocSetContextCreateInternal(p, ctx_name, min_size, init_size, max_size);
	});
}

void
PgMcxtReset(::pg_yaap::YaapMemoryContext mcxt) noexcept
{
	if (mcxt == nullptr)
		return;
	InvokePgCleanupNoThrow([mcxt]() {
		MemoryContextReset(mcxt);
	});
}

void
PgMcxtDelete(::pg_yaap::YaapMemoryContext mcxt,
             ::pg_yaap::YaapMemoryContext fallback_if_current) noexcept
{
	if (mcxt == nullptr)
		return;
	if (CurrentMemoryContext == mcxt)
	{
		MemoryContext target = (fallback_if_current != nullptr)
			? fallback_if_current
			: (mcxt->parent != nullptr ? mcxt->parent : TopMemoryContext);
		MemoryContextSwitchTo(target);
	}
	InvokePgCleanupNoThrow([mcxt]() {
		MemoryContextDelete(mcxt);
	});
}

int
ToPgDsaFlags(uint32_t flags) noexcept
{
	int pg_flags = 0;
	if ((flags & ::pg_yaap::kShmemAllocHuge) != 0)
		pg_flags |= DSA_ALLOC_HUGE;
	if ((flags & ::pg_yaap::kShmemAllocNoOom) != 0)
		pg_flags |= DSA_ALLOC_NO_OOM;
	if ((flags & ::pg_yaap::kShmemAllocZero) != 0)
		pg_flags |= DSA_ALLOC_ZERO;
	return pg_flags;
}

/* PostgreSQL's dsa.c::make_new_segment() odd-sized segment branch allocates
 * pagemap space for `usable_pages` entries instead of `metadata_pages + usable_pages`
 * entries. Whenever `metadata_pages * sizeof(dsa_pointer)` exceeds the 4 KiB
 * page-rounding slack of `metadata_bytes`, the tail of pagemap[] overlaps the
 * first usable data page and corrupts dsa_free(). Enforce 2 MiB safe rounding
 * and the 700 MiB odd-segment upper bound directly at the PG DSA boundary. */
::pg_yaap::YaapShmemPtr
PgShmemAlloc(::pg_yaap::YaapShmemArea *area, size_t bytes, uint32_t flags)
{
	const size_t safe_bytes = ::pg_yaap::YaapDsaSafeAllocBytes(bytes);
	if (safe_bytes > ::pg_yaap::kYaapMaxSafeDsaOddSegmentBytes)
	{
		if ((flags & ::pg_yaap::kShmemAllocNoOom) != 0)
			return ::pg_yaap::kInvalidShmemPtr;
		::pg_yaap::YaapThrowError(
			::pg_yaap::YaapSqlState::kProgramLimitExceeded,
			"pg_yaap: single DSA allocation (%zu bytes) exceeds safe odd-segment pagemap limit (%zu bytes)",
			safe_bytes,
			::pg_yaap::kYaapMaxSafeDsaOddSegmentBytes);
	}
	int pg_flags = ToPgDsaFlags(flags);
	if (!AllocSizeIsValid(safe_bytes))
		pg_flags |= DSA_ALLOC_HUGE;
	return InvokePgKernelCall([&]() -> ::pg_yaap::YaapShmemPtr {
		return static_cast<::pg_yaap::YaapShmemPtr>(
			dsa_allocate_extended(area, safe_bytes, pg_flags));
	});
}

void
PgShmemFree(::pg_yaap::YaapShmemArea *area, ::pg_yaap::YaapShmemPtr ptr) noexcept
{
	if (area == nullptr || !::pg_yaap::ShmemPtrIsValid(ptr))
		return;
	InvokePgCleanupNoThrow([area, ptr]() {
		dsa_free(area, static_cast<dsa_pointer>(ptr));
	});
}

void *
PgShmemGetAddress(::pg_yaap::YaapShmemArea *area, ::pg_yaap::YaapShmemPtr ptr) noexcept
{
	if (area == nullptr || !::pg_yaap::ShmemPtrIsValid(ptr))
		return nullptr;
	return dsa_get_address(area, static_cast<dsa_pointer>(ptr));
}

void
PgRwLockInit(::pg_yaap::YaapSharedRwLock *lock) noexcept
{
	LWLockInitialize(AsPgLwLock(lock), GetYaapRuntimeLwLockTrancheId());
}

void
PgRwLockAcquire(::pg_yaap::YaapSharedRwLock *lock, ::pg_yaap::YaapRwLockMode mode)
{
	LWLock *lw = AsPgLwLock(lock);
	const LWLockMode pg_mode = ToPgLwLockMode(mode);
	InvokePgKernelCall([lw, pg_mode]() {
		LWLockAcquire(lw, pg_mode);
	});
}

bool
PgRwLockTryAcquire(::pg_yaap::YaapSharedRwLock *lock, ::pg_yaap::YaapRwLockMode mode)
{
	LWLock *lw = AsPgLwLock(lock);
	const LWLockMode pg_mode = ToPgLwLockMode(mode);
	return InvokePgKernelCall([lw, pg_mode]() {
		return LWLockConditionalAcquire(lw, pg_mode);
	});
}

void
PgRwLockRelease(::pg_yaap::YaapSharedRwLock *lock) noexcept
{
	LWLock *lw = AsPgLwLock(lock);
	InvokePgCleanupNoThrow([lw]() {
		LWLockRelease(lw);
	});
}

bool
PgHasGlobalBudgetRegistry() noexcept
{
	return pg_yaap_compat_has_shared_named_dsm_registry();
}

bool
PgIsUnderPostmaster() noexcept
{
	return IsUnderPostmaster;
}

void *
PgAttachGlobalBudgetSegment(const char *name,
                            size_t bytes,
                            void (*init_fn)(void *),
                            bool warn_if_local)
{
	if (!IsUnderPostmaster)
		return nullptr;
	if (InterruptHoldoffCount > 0 || CritSectionCount > 0)
		YAAP_ERROR("pg_yaap: cannot attach global memory budget segment while interrupts are held");
	if (!pg_yaap_compat_has_shared_named_dsm_registry())
	{
		if (warn_if_local)
		{
			static bool warned_local_fallback = false;
			if (!warned_local_fallback)
			{
				warned_local_fallback = true;
				InvokePgKernelCall([]() {
					ereport(WARNING,
							(errmsg("pg_yaap.global_memory_limit is query-local on PostgreSQL 15-16 without shared_preload_libraries = 'pg_yaap'"),
							 errhint("Add pg_yaap to shared_preload_libraries and restart PostgreSQL to enforce the memory limit across sessions.")));
				});
			}
		}
		return nullptr;
	}
	void *ptr = InvokePgKernelCall([&]() {
		bool found = false;
		return pg_yaap_compat_get_named_dsm_segment(name, bytes, init_fn, &found);
	});
	if (ptr == nullptr)
		YAAP_ERROR("pg_yaap: GetNamedDSMSegment returned null for global memory budget");
	return ptr;
}

void
PgLogWarning(const char *msg) noexcept
{
	if (msg == nullptr)
		return;
	InvokePgCleanupNoThrow([msg]() {
		elog(WARNING, "%s", msg);
	});
}

void
PgLogNotice(const char *msg) noexcept
{
	if (msg == nullptr)
		return;
	InvokePgCleanupNoThrow([msg]() {
		elog(NOTICE, "%s", msg);
	});
}

bool
PgIsInterruptPending() noexcept
{
	return InterruptPending != 0;
}

void
PgCheckForInterrupts()
{
	if (unlikely(InterruptPending))
		InvokePgKernelCall([]() { CHECK_FOR_INTERRUPTS(); });
}

void
PgHoldInterrupts() noexcept
{
	InterruptHoldoffCount = InterruptHoldoffCount + 1u;
}

void
PgResumeInterrupts() noexcept
{
	Assert(InterruptHoldoffCount > 0);
	InterruptHoldoffCount = InterruptHoldoffCount - 1u;
}

pid_t
PgCurrentProcessPid() noexcept
{
	return MyProcPid;
}

bool
PgIsProcessAlive(pid_t pid) noexcept
{
	if (pid <= 0)
		return false;
	return BackendPidGetProc(pid) != nullptr;
}

void
PgWakeProcessByPid(pid_t pid) noexcept
{
	if (pid <= 0)
		return;
	InvokePgCleanupNoThrow([pid]() {
		PGPROC *proc = BackendPidGetProc(pid);
		if (proc != nullptr)
			SetLatch(&proc->procLatch);
	});
}

void
PgResetLocalLatch() noexcept
{
	ResetLatch(MyLatch);
}

bool
PgWaitLocalLatch(long timeout_ms, uint32_t wait_event_id)
{
	const int rc = InvokePgKernelCall([timeout_ms, wait_event_id]() {
		return WaitLatch(MyLatch,
		                 WL_LATCH_SET | WL_EXIT_ON_PM_DEATH | WL_TIMEOUT,
		                 timeout_ms,
		                 wait_event_id);
	});
	return (rc & WL_POSTMASTER_DEATH) != 0;
}

int
PgOpenTransientWriteFile(const char *path) noexcept
{
	if (path == nullptr)
		return -1;
	int fd = -1;
	int saved_errno = 0;
	InvokePgCleanupNoThrow([&]() {
		errno = 0;
		fd = OpenTransientFilePerm(path,
		                           O_WRONLY | O_CREAT | O_EXCL | PG_BINARY,
		                           S_IRUSR | S_IWUSR);
		if (fd < 0)
			saved_errno = errno;
	});
	if (fd < 0 && saved_errno != 0)
		errno = saved_errno;
	return fd;
}

int
PgCloseTransientFile(int fd) noexcept
{
	if (fd < 0)
		return -1;
	int rc = -1;
	int saved_errno = 0;
	InvokePgCleanupNoThrow([&]() {
		errno = 0;
		rc = CloseTransientFile(fd);
		if (rc != 0)
			saved_errno = errno;
	});
	if (rc != 0 && saved_errno != 0)
		errno = saved_errno;
	return rc;
}

int32_t
PgSpillSharedCreate(::pg_yaap::YaapSpillFileSet *fileset, const char *name)
{
	return InvokePgKernelCall([&]() -> int32_t {
		return static_cast<int32_t>(FileSetCreate(&fileset->fs, name));
	});
}

int32_t
PgSpillSharedOpenRead(::pg_yaap::YaapSpillFileSet *fileset, const char *name)
{
	return InvokePgKernelCall([&]() -> int32_t {
		return static_cast<int32_t>(FileSetOpen(&fileset->fs, name, O_RDONLY | PG_BINARY));
	});
}

void
PgSpillSharedDelete(::pg_yaap::YaapSpillFileSet *fileset, const char *name)
{
	InvokePgKernelCall([&]() {
		(void) FileSetDelete(&fileset->fs, name, false);
	});
}

void
PgSpillSharedClose(int32_t file_handle)
{
	if (file_handle >= 0)
	{
		InvokePgKernelCall([file_handle]() {
			FileClose(static_cast<File>(file_handle));
		});
	}
}

ssize_t
PgSpillSharedPwrite(int32_t file_handle,
                    const void *buf,
                    size_t bytes,
                    int64_t offset,
                    int *out_errno)
{
	int saved_errno = 0;
	const ssize_t rc = InvokePgKernelCall([&]() {
		errno = 0;
		const ssize_t w = PG_YAAP_FILE_WRITE(
			static_cast<File>(file_handle),
			const_cast<void *>(buf),
			bytes,
			static_cast<off_t>(offset),
			WAIT_EVENT_BUFFILE_WRITE);
		if (w <= 0)
			saved_errno = errno;
		return w;
	});
	if (rc <= 0 && out_errno != nullptr)
		*out_errno = saved_errno;
	return rc;
}

ssize_t
PgSpillSharedPread(int32_t file_handle,
                   void *buf,
                   size_t bytes,
                   int64_t offset,
                   int *out_errno)
{
	int saved_errno = 0;
	const ssize_t rc = InvokePgKernelCall([&]() {
		errno = 0;
		const ssize_t r = FileRead(
			static_cast<File>(file_handle),
			static_cast<char *>(buf),
			bytes,
			static_cast<off_t>(offset),
			WAIT_EVENT_BUFFILE_READ);
		if (r <= 0)
			saved_errno = errno;
		return r;
	});
	if (rc <= 0 && out_errno != nullptr)
		*out_errno = saved_errno;
	return rc;
}

bool
PgSpillSharedPrefetch(int32_t file_handle, int64_t offset, int64_t bytes)
{
	return InvokePgKernelCall([&]() {
		return FilePrefetch(
			static_cast<File>(file_handle),
			static_cast<off_t>(offset),
			static_cast<off_t>(bytes),
			WAIT_EVENT_BUFFILE_READ) == 0;
	});
}

void *
PgSpillLocalCreate()
{
	return InvokePgKernelCall([]() -> void * {
		return BufFileCreateTemp(true);
	});
}

void
PgSpillLocalClose(void *local_handle)
{
	if (local_handle != nullptr)
	{
		BufFile *bf = static_cast<BufFile *>(local_handle);
		InvokePgKernelCall([bf]() {
			BufFileClose(bf);
		});
	}
}

void
PgSpillLocalTellAndWrite(void *local_handle,
                         const void *hdr,
                         size_t hdr_sz,
                         const void *payload,
                         size_t payload_sz,
                         int32_t *out_fileno,
                         int64_t *out_offset)
{
	BufFile *bf = static_cast<BufFile *>(local_handle);
	int fileno = 0;
	off_t offset = 0;
	InvokePgKernelCall([&]() {
		BufFileTell(bf, &fileno, &offset);
		PG_YAAP_BUFFILE_WRITE(bf, const_cast<void *>(hdr), hdr_sz);
		if (payload_sz > 0)
			PG_YAAP_BUFFILE_WRITE(bf, const_cast<void *>(payload), payload_sz);
	});
	if (out_fileno != nullptr)
		*out_fileno = static_cast<int32_t>(fileno);
	if (out_offset != nullptr)
		*out_offset = static_cast<int64_t>(offset);
}

void
PgSpillLocalSeekAndRead(void *local_handle,
                        int32_t fileno,
                        int64_t offset,
                        void *hdr,
                        size_t hdr_sz,
                        void *payload,
                        size_t payload_sz)
{
	BufFile *bf = static_cast<BufFile *>(local_handle);
	const int seek_rc = InvokePgKernelCall([&]() {
		return BufFileSeek(bf, static_cast<int>(fileno), static_cast<off_t>(offset), SEEK_SET);
	});
	if (seek_rc != 0)
		YAAP_ERROR("pg_yaap: failed to seek local spill file");
	InvokePgKernelCall([&]() {
		PG_YAAP_BUFFILE_READ_EXACT(bf, hdr, hdr_sz);
		if (payload_sz > 0)
			PG_YAAP_BUFFILE_READ_EXACT(bf, payload, payload_sz);
	});
}

}  // namespace

void
RegisterPgExecHostRuntime() noexcept
{
	::pg_yaap::ExecHostRuntimeOps ops{};
	ops.current_memory_context = PgCurrentMemoryContext;
	ops.switch_memory_context = PgSwitchMemoryContext;
	ops.in_transient_scratch_context = PgInTransientScratchContext;
	ops.adjust_transient_scratch_depth = PgAdjustTransientScratchDepth;
	ops.mcxt_alloc = PgMcxtAlloc;
	ops.mcxt_free = PgMcxtFree;
	ops.mcxt_create_child = PgMcxtCreateChild;
	ops.mcxt_reset = PgMcxtReset;
	ops.mcxt_delete = PgMcxtDelete;

	ops.shmem_alloc = PgShmemAlloc;
	ops.shmem_free = PgShmemFree;
	ops.shmem_get_address = PgShmemGetAddress;

	ops.rwlock_init = PgRwLockInit;
	ops.rwlock_acquire = PgRwLockAcquire;
	ops.rwlock_try_acquire = PgRwLockTryAcquire;
	ops.rwlock_release = PgRwLockRelease;

	ops.has_global_budget_registry = PgHasGlobalBudgetRegistry;
	ops.is_under_postmaster = PgIsUnderPostmaster;
	ops.attach_global_budget_segment = PgAttachGlobalBudgetSegment;
	ops.log_warning = PgLogWarning;
	ops.log_notice = PgLogNotice;
	ops.is_interrupt_pending = PgIsInterruptPending;
	ops.check_for_interrupts = PgCheckForInterrupts;
	ops.hold_interrupts = PgHoldInterrupts;
	ops.resume_interrupts = PgResumeInterrupts;
	ops.current_process_pid = PgCurrentProcessPid;
	ops.is_process_alive = PgIsProcessAlive;
	ops.wake_process_by_pid = PgWakeProcessByPid;
	ops.reset_local_latch = PgResetLocalLatch;
	ops.wait_local_latch = PgWaitLocalLatch;
	ops.open_transient_write_file = PgOpenTransientWriteFile;
	ops.close_transient_file = PgCloseTransientFile;

	ops.spill_shared_create = PgSpillSharedCreate;
	ops.spill_shared_open_read = PgSpillSharedOpenRead;
	ops.spill_shared_delete = PgSpillSharedDelete;
	ops.spill_shared_close = PgSpillSharedClose;
	ops.spill_shared_pwrite = PgSpillSharedPwrite;
	ops.spill_shared_pread = PgSpillSharedPread;
	ops.spill_shared_prefetch = PgSpillSharedPrefetch;

	ops.spill_local_create = PgSpillLocalCreate;
	ops.spill_local_close = PgSpillLocalClose;
	ops.spill_local_tell_and_write = PgSpillLocalTellAndWrite;
	ops.spill_local_seek_and_read = PgSpillLocalSeekAndRead;

	::pg_yaap::RegisterExecHostRuntimeOps(ops);
}

}  // namespace yaap::postgres
