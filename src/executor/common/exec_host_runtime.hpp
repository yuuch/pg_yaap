#pragma once

/*
 * executor/common/exec_host_runtime.hpp
 *
 * Host-neutral OS/runtime contract for upper executor modules (memory arenas,
 * shared-memory dynamic allocations, cross-process RWLock, temporary spill file
 * I/O, global budget segment attachment, process liveness/latch signaling, and
 * interrupt/log hooks).
 *
 * Defaults to a self-contained pure-C++ implementation for standalone unit
 * tests (`-Dstandalone_no_pg=true`) and is bound to PostgreSQL's MemoryContext,
 * DSA, LWLock, SharedFileSet/BufFile, Latch, and interrupt subsystem at
 * extension startup (`RegisterPgExecHostRuntime()`).
 */

#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <sys/types.h>

struct MemoryContextData;
struct dsa_area;
struct SharedFileSet;
struct dsm_segment;

namespace pg_yaap {

using YaapMemoryContext = ::MemoryContextData *;
using YaapShmemArea = ::dsa_area;
using YaapShmemPtr = uint64_t;
using YaapSpillFileSet = ::SharedFileSet;

inline constexpr YaapShmemPtr kInvalidShmemPtr = 0;

inline constexpr bool
ShmemPtrIsValid(YaapShmemPtr p) noexcept
{
	return p != kInvalidShmemPtr;
}

/* Host memory context allocation flags. */
inline constexpr uint32_t kHostAllocHuge  = 0x01u;
inline constexpr uint32_t kHostAllocNoOom = 0x02u;
inline constexpr uint32_t kHostAllocZero  = 0x04u;

/* Host shared-memory (DSA) allocation flags (bit-compatible with PG DSA_ALLOC_*). */
inline constexpr uint32_t kShmemAllocHuge  = 0x01u;
inline constexpr uint32_t kShmemAllocNoOom = 0x02u;
inline constexpr uint32_t kShmemAllocZero  = 0x04u;

/* Standard child memory context sizing presets (mirrors ALLOCSET_*_SIZES). */
inline constexpr size_t kYaapDefaultCtxMinSize  = 0u;
inline constexpr size_t kYaapDefaultCtxInitSize = 8u * 1024u;
inline constexpr size_t kYaapDefaultCtxMaxSize  = 8u * 1024u * 1024u;

inline constexpr size_t kYaapSmallCtxMinSize  = 0u;
inline constexpr size_t kYaapSmallCtxInitSize = 1024u;
inline constexpr size_t kYaapSmallCtxMaxSize  = 8u * 1024u;

/* Opaque inline storage for a cross-process shared read/write lock.
 * Sized to 32 bytes (8-byte aligned) to fit both standard and LOCK_DEBUG
 * PostgreSQL LWLock instances as well as the standalone atomic RWLock. */
struct alignas(8) YaapSharedRwLock {
	unsigned char opaque[32];
};

enum class YaapRwLockMode : uint8_t {
	SHARED    = 0,
	EXCLUSIVE = 1,
};

struct ExecHostRuntimeOps {
	/* Process-local scoped memory context / arena operations */
	YaapMemoryContext (*current_memory_context)() noexcept = nullptr;
	YaapMemoryContext (*switch_memory_context)(YaapMemoryContext target) noexcept = nullptr;
	bool (*in_transient_scratch_context)() noexcept = nullptr;
	void (*adjust_transient_scratch_depth)(int delta) noexcept = nullptr;
	void *(*mcxt_alloc)(YaapMemoryContext mcxt,
	                    size_t bytes,
	                    size_t align,
	                    uint32_t flags) = nullptr;
	void (*mcxt_free)(void *ptr, bool aligned) noexcept = nullptr;
	YaapMemoryContext (*mcxt_create_child)(YaapMemoryContext parent,
	                                       const char *name,
	                                       size_t min_size,
	                                       size_t init_size,
	                                       size_t max_size) = nullptr;
	void (*mcxt_reset)(YaapMemoryContext mcxt) noexcept = nullptr;
	void (*mcxt_delete)(YaapMemoryContext mcxt,
	                    YaapMemoryContext fallback_if_current) noexcept = nullptr;

	/* Cross-process dynamic shared memory (DSA) operations */
	YaapShmemPtr (*shmem_alloc)(YaapShmemArea *area,
	                            size_t bytes,
	                            uint32_t flags) = nullptr;
	void (*shmem_free)(YaapShmemArea *area, YaapShmemPtr ptr) noexcept = nullptr;
	void *(*shmem_get_address)(YaapShmemArea *area, YaapShmemPtr ptr) noexcept = nullptr;

	/* Cross-process shared read/write lock operations */
	void (*rwlock_init)(YaapSharedRwLock *lock) noexcept = nullptr;
	void (*rwlock_acquire)(YaapSharedRwLock *lock, YaapRwLockMode mode) = nullptr;
	bool (*rwlock_try_acquire)(YaapSharedRwLock *lock, YaapRwLockMode mode) = nullptr;
	void (*rwlock_release)(YaapSharedRwLock *lock) noexcept = nullptr;

	/* Global budget segment, diagnostics, interrupt, process & latch primitives */
	bool (*has_global_budget_registry)() noexcept = nullptr;
	bool (*is_under_postmaster)() noexcept = nullptr;
	void *(*attach_global_budget_segment)(const char *name,
	                                      size_t bytes,
	                                      void (*init_fn)(void *),
	                                      bool warn_if_local) = nullptr;
	void (*log_warning)(const char *msg) noexcept = nullptr;
	void (*log_notice)(const char *msg) noexcept = nullptr;
	bool (*is_interrupt_pending)() noexcept = nullptr;
	void (*check_for_interrupts)() = nullptr;
	void (*hold_interrupts)() noexcept = nullptr;
	void (*resume_interrupts)() noexcept = nullptr;
	pid_t (*current_process_pid)() noexcept = nullptr;
	bool (*is_process_alive)(pid_t pid) noexcept = nullptr;
	void (*wake_process_by_pid)(pid_t pid) noexcept = nullptr;
	void (*reset_local_latch)() noexcept = nullptr;
	bool (*wait_local_latch)(long timeout_ms, uint32_t wait_event_id) = nullptr;
	int (*open_transient_write_file)(const char *path) noexcept = nullptr;
	int (*close_transient_file)(int fd) noexcept = nullptr;

	/* Temporary spill file I/O (shared fileset + local segmented temp file) */
	int32_t (*spill_shared_create)(YaapSpillFileSet *fileset, const char *name) = nullptr;
	int32_t (*spill_shared_open_read)(YaapSpillFileSet *fileset, const char *name) = nullptr;
	void (*spill_shared_delete)(YaapSpillFileSet *fileset, const char *name) = nullptr;
	void (*spill_shared_close)(int32_t file_handle) = nullptr;
	ssize_t (*spill_shared_pwrite)(int32_t file_handle,
	                               const void *buf,
	                               size_t bytes,
	                               int64_t offset,
	                               int *out_errno) = nullptr;
	ssize_t (*spill_shared_pread)(int32_t file_handle,
	                              void *buf,
	                              size_t bytes,
	                              int64_t offset,
	                              int *out_errno) = nullptr;
	bool (*spill_shared_prefetch)(int32_t file_handle,
	                              int64_t offset,
	                              int64_t bytes) = nullptr;

	void *(*spill_local_create)() = nullptr;
	void (*spill_local_close)(void *local_handle) = nullptr;
	void (*spill_local_tell_and_write)(void *local_handle,
	                                   const void *hdr,
	                                   size_t hdr_sz,
	                                   const void *payload,
	                                   size_t payload_sz,
	                                   int32_t *out_fileno,
	                                   int64_t *out_offset) = nullptr;
	void (*spill_local_seek_and_read)(void *local_handle,
	                                  int32_t fileno,
	                                  int64_t offset,
	                                  void *hdr,
	                                  size_t hdr_sz,
	                                  void *payload,
	                                  size_t payload_sz) = nullptr;
};

extern ExecHostRuntimeOps g_exec_host_runtime_ops;

const ExecHostRuntimeOps &DefaultExecHostRuntimeOps() noexcept;
inline const ExecHostRuntimeOps &
GetExecHostRuntimeOps() noexcept
{
	return g_exec_host_runtime_ops;
}
void RegisterExecHostRuntimeOps(const ExecHostRuntimeOps &ops) noexcept;

/* Convenience inline wrappers over GetExecHostRuntimeOps(). */
inline YaapMemoryContext
YaapCurrentMemoryContext() noexcept
{
	return GetExecHostRuntimeOps().current_memory_context();
}

inline YaapMemoryContext
YaapSwitchMemoryContext(YaapMemoryContext target) noexcept
{
	return GetExecHostRuntimeOps().switch_memory_context(target);
}

inline YaapShmemPtr
YaapShmemAlloc(YaapShmemArea *area, size_t bytes, uint32_t flags = 0)
{
	return GetExecHostRuntimeOps().shmem_alloc(area, bytes, flags);
}

inline YaapShmemPtr
YaapShmemAllocZero(YaapShmemArea *area, size_t bytes)
{
	return GetExecHostRuntimeOps().shmem_alloc(area, bytes, kShmemAllocZero);
}

inline void
YaapShmemFree(YaapShmemArea *area, YaapShmemPtr ptr) noexcept
{
	GetExecHostRuntimeOps().shmem_free(area, ptr);
}

inline void *
YaapShmemGetAddress(YaapShmemArea *area, YaapShmemPtr ptr) noexcept
{
	return GetExecHostRuntimeOps().shmem_get_address(area, ptr);
}

inline void
YaapRwLockInit(YaapSharedRwLock *lock) noexcept
{
	GetExecHostRuntimeOps().rwlock_init(lock);
}

inline void
YaapRwLockAcquire(YaapSharedRwLock *lock, YaapRwLockMode mode)
{
	GetExecHostRuntimeOps().rwlock_acquire(lock, mode);
}

inline bool
YaapRwLockTryAcquire(YaapSharedRwLock *lock, YaapRwLockMode mode)
{
	return GetExecHostRuntimeOps().rwlock_try_acquire(lock, mode);
}

inline void
YaapRwLockRelease(YaapSharedRwLock *lock) noexcept
{
	GetExecHostRuntimeOps().rwlock_release(lock);
}

inline bool
YaapIsInterruptPending() noexcept
{
	return GetExecHostRuntimeOps().is_interrupt_pending();
}

inline void
YaapCheckForInterrupts()
{
	GetExecHostRuntimeOps().check_for_interrupts();
}

inline void
YaapHoldInterrupts() noexcept
{
	GetExecHostRuntimeOps().hold_interrupts();
}

inline void
YaapResumeInterrupts() noexcept
{
	GetExecHostRuntimeOps().resume_interrupts();
}

inline void
YaapSleepMicros(long micros) noexcept
{
	if (micros <= 0)
		return;
	struct timespec req{};
	req.tv_sec = static_cast<time_t>(micros / 1000000L);
	req.tv_nsec = static_cast<long>((micros % 1000000L) * 1000L);
	(void) ::nanosleep(&req, nullptr);
}

inline constexpr size_t
YaapAlignToMax(size_t sz) noexcept
{
	return (sz + 7u) & ~size_t(7u);
}

__attribute__((format(printf, 1, 2))) inline void
YaapLogWarningf(const char *fmt, ...) noexcept
{
	const auto fn = GetExecHostRuntimeOps().log_warning;
	if (fn == nullptr || fmt == nullptr)
		return;
	char buf[1024];
	va_list ap;
	va_start(ap, fmt);
#ifdef vsnprintf
	vsnprintf(buf, sizeof(buf), fmt, ap);
#else
	std::vsnprintf(buf, sizeof(buf), fmt, ap);
#endif
	va_end(ap);
	fn(buf);
}

__attribute__((format(printf, 1, 2))) inline void
YaapLogNoticef(const char *fmt, ...) noexcept
{
	const auto fn = GetExecHostRuntimeOps().log_notice;
	if (fn == nullptr || fmt == nullptr)
		return;
	char buf[1024];
	va_list ap;
	va_start(ap, fmt);
#ifdef vsnprintf
	vsnprintf(buf, sizeof(buf), fmt, ap);
#else
	std::vsnprintf(buf, sizeof(buf), fmt, ap);
#endif
	va_end(ap);
	fn(buf);
}

/*
 * Standalone in-memory shared-memory area & spill-directory helpers for PG-free
 * C++ unit tests (`-Dstandalone_no_pg=true`). Never called in PostgreSQL runs.
 */
YaapShmemArea *CreateStandaloneTestShmemArea(size_t max_bytes = 256ull * 1024ull * 1024ull);
void DestroyStandaloneTestShmemArea(YaapShmemArea *area) noexcept;
YaapSpillFileSet *CreateStandaloneTestSpillFileSet(const char *dir_path);
void DestroyStandaloneTestSpillFileSet(YaapSpillFileSet *fileset) noexcept;

}  // namespace pg_yaap
