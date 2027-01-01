#include "common/exec_host_runtime.hpp"

#include "common/exec_error.hpp"
#include "common/yaap_atomics.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <new>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace pg_yaap {

namespace {

/*
 * Keep standalone implementations inside an anonymous namespace rather than
 * defining global `struct MemoryContextData`, `struct dsa_area`, or
 * `struct SharedFileSet` bodies. In full PostgreSQL builds, `pg_yaap` links
 * `libyaap_executor_storage.a` alongside TUs that include PostgreSQL's real
 * `memnodes.h` and `sharedfileset.h`, so leaving the global forward-declared
 * tags incomplete here preserves strict C++ ODR compliance (including `-flto`).
 */
struct StandaloneMemoryContext {
	StandaloneMemoryContext              *parent = nullptr;
	std::mutex                            mu;
	std::vector<void *>                   owned_blocks;
	std::vector<StandaloneMemoryContext *> children;
};

struct StandaloneShmemArea {
	size_t max_bytes = 0;
	size_t used_bytes = 0;
	uint64_t next_id = 1;
	std::mutex mu;
	struct Block {
		void  *ptr = nullptr;
		size_t bytes = 0;
	};
	std::unordered_map<uint64_t, Block> blocks;
};

struct StandaloneSpillFileSet {
	std::string dir_path;
};

StandaloneMemoryContext *
AsStandaloneMcxt(YaapMemoryContext mcxt) noexcept
{
	return reinterpret_cast<StandaloneMemoryContext *>(mcxt);
}

YaapMemoryContext
AsYaapMcxt(StandaloneMemoryContext *ctx) noexcept
{
	return reinterpret_cast<YaapMemoryContext>(ctx);
}

StandaloneShmemArea *
AsStandaloneShmem(YaapShmemArea *area) noexcept
{
	return reinterpret_cast<StandaloneShmemArea *>(area);
}

YaapShmemArea *
AsYaapShmem(StandaloneShmemArea *area) noexcept
{
	return reinterpret_cast<YaapShmemArea *>(area);
}

StandaloneSpillFileSet *
AsStandaloneSpillFs(YaapSpillFileSet *fs) noexcept
{
	return reinterpret_cast<StandaloneSpillFileSet *>(fs);
}

YaapSpillFileSet *
AsYaapSpillFs(StandaloneSpillFileSet *fs) noexcept
{
	return reinterpret_cast<YaapSpillFileSet *>(fs);
}

thread_local YaapMemoryContext g_tl_current_mcxt = nullptr;
thread_local int g_tl_scratch_depth = 0;
thread_local uint32_t g_tl_interrupt_holdoff = 0;

struct StandaloneAllocHeader {
	void                    *raw_base = nullptr;
	StandaloneMemoryContext *owner = nullptr;
	size_t                   owner_slot = 0;
};

YaapMemoryContext
StandaloneCurrentMcxt() noexcept
{
	return g_tl_current_mcxt;
}

YaapMemoryContext
StandaloneSwitchMcxt(YaapMemoryContext target) noexcept
{
	YaapMemoryContext prev = g_tl_current_mcxt;
	g_tl_current_mcxt = target;
	return prev;
}

bool
StandaloneInScratch() noexcept
{
	return g_tl_scratch_depth > 0;
}

void
StandaloneAdjustScratch(int delta) noexcept
{
	g_tl_scratch_depth += delta;
}

void *
StandaloneMcxtAlloc(YaapMemoryContext mcxt, size_t bytes, size_t align, uint32_t flags)
{
	const size_t eff_align = std::max<size_t>(align, alignof(std::max_align_t));
	const size_t req_bytes = bytes > 0 ? bytes : 1u;
	if (req_bytes > kYaapMaxStandardAllocBytes && (flags & kHostAllocHuge) == 0)
	{
		if ((flags & kHostAllocNoOom) != 0)
			return nullptr;
		throw std::bad_alloc();
	}
	if (req_bytes > (SIZE_MAX - eff_align - sizeof(StandaloneAllocHeader)))
	{
		if ((flags & kHostAllocNoOom) != 0)
			return nullptr;
		throw std::bad_alloc();
	}
	const size_t total = req_bytes + eff_align + sizeof(StandaloneAllocHeader);
	void *raw = std::malloc(total);
	if (raw == nullptr)
	{
		if ((flags & kHostAllocNoOom) != 0)
			return nullptr;
		throw std::bad_alloc();
	}
	const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(raw) + sizeof(StandaloneAllocHeader);
	const uintptr_t aligned_addr = (raw_addr + (eff_align - 1u)) & ~(eff_align - 1u);
	void *user_ptr = reinterpret_cast<void *>(aligned_addr);
	auto *hdr = reinterpret_cast<StandaloneAllocHeader *>(aligned_addr) - 1;
	StandaloneMemoryContext *owner = AsStandaloneMcxt(
		(mcxt != nullptr) ? mcxt : g_tl_current_mcxt);
	hdr->raw_base = raw;
	hdr->owner = owner;
	hdr->owner_slot = 0;
	if ((flags & kHostAllocZero) != 0)
		std::memset(user_ptr, 0, req_bytes);
	if (owner != nullptr)
	{
		std::lock_guard<std::mutex> lk(owner->mu);
		hdr->owner_slot = owner->owned_blocks.size();
		owner->owned_blocks.push_back(user_ptr);
	}
	return user_ptr;
}

void
StandaloneMcxtFree(void *ptr, bool /*aligned*/) noexcept
{
	if (ptr == nullptr)
		return;
	auto *hdr = static_cast<StandaloneAllocHeader *>(ptr) - 1;
	if (hdr->owner != nullptr)
	{
		std::lock_guard<std::mutex> lk(hdr->owner->mu);
		auto &vec = hdr->owner->owned_blocks;
		const size_t idx = hdr->owner_slot;
		if (idx < vec.size() && vec[idx] == ptr)
		{
			void *tail = vec.back();
			vec[idx] = tail;
			(static_cast<StandaloneAllocHeader *>(tail) - 1)->owner_slot = idx;
			vec.pop_back();
		}
	}
	std::free(hdr->raw_base);
}

YaapMemoryContext
StandaloneMcxtCreateChild(YaapMemoryContext parent,
                          const char * /*name*/,
                          size_t /*min_size*/,
                          size_t /*init_size*/,
                          size_t /*max_size*/)
{
	StandaloneMemoryContext *parent_ctx = AsStandaloneMcxt(
		(parent != nullptr) ? parent : g_tl_current_mcxt);
	auto *ctx = new StandaloneMemoryContext();
	ctx->parent = parent_ctx;
	if (parent_ctx != nullptr)
	{
		std::lock_guard<std::mutex> lk(parent_ctx->mu);
		parent_ctx->children.push_back(ctx);
	}
	return AsYaapMcxt(ctx);
}

void
StandaloneMcxtReset(YaapMemoryContext mcxt) noexcept
{
	if (mcxt == nullptr)
		return;
	auto *ctx = AsStandaloneMcxt(mcxt);
	std::vector<void *> blocks;
	{
		std::lock_guard<std::mutex> lk(ctx->mu);
		blocks.swap(ctx->owned_blocks);
	}
	for (void *user_ptr : blocks)
	{
		auto *hdr = static_cast<StandaloneAllocHeader *>(user_ptr) - 1;
		std::free(hdr->raw_base);
	}
}

void
StandaloneDeleteSubtree(StandaloneMemoryContext *ctx,
                        bool detach_from_parent,
                        YaapMemoryContext fallback_target) noexcept
{
	if (ctx == nullptr)
		return;
	if (g_tl_current_mcxt == AsYaapMcxt(ctx))
		g_tl_current_mcxt = fallback_target;
	if (detach_from_parent && ctx->parent != nullptr)
	{
		std::lock_guard<std::mutex> lk(ctx->parent->mu);
		auto &siblings = ctx->parent->children;
		for (size_t i = siblings.size(); i > 0; --i)
		{
			if (siblings[i - 1] == ctx)
			{
				siblings[i - 1] = siblings.back();
				siblings.pop_back();
				break;
			}
		}
		ctx->parent = nullptr;
	}
	std::vector<StandaloneMemoryContext *> kids;
	{
		std::lock_guard<std::mutex> lk(ctx->mu);
		kids.swap(ctx->children);
	}
	for (StandaloneMemoryContext *child : kids)
	{
		child->parent = nullptr;
		StandaloneDeleteSubtree(child, /*detach_from_parent=*/false, fallback_target);
	}
	StandaloneMcxtReset(AsYaapMcxt(ctx));
	delete ctx;
}

void
StandaloneMcxtDelete(YaapMemoryContext mcxt, YaapMemoryContext fallback_if_current) noexcept
{
	if (mcxt == nullptr)
		return;
	auto *ctx = AsStandaloneMcxt(mcxt);
	const YaapMemoryContext fallback_target = (fallback_if_current != nullptr)
		? fallback_if_current
		: AsYaapMcxt(ctx->parent);
	StandaloneDeleteSubtree(ctx, /*detach_from_parent=*/true, fallback_target);
}

YaapShmemPtr
StandaloneShmemAlloc(YaapShmemArea *raw_area, size_t bytes, uint32_t flags)
{
	auto *area = AsStandaloneShmem(raw_area);
	if (area == nullptr)
	{
		if ((flags & kShmemAllocNoOom) != 0)
			return kInvalidShmemPtr;
		YaapThrowError(YaapSqlState::kOutOfMemory, "pg_yaap: null standalone shmem area");
	}
	const size_t req = bytes > 0 ? bytes : 1u;
	if (req > kYaapMaxStandardAllocBytes && (flags & kShmemAllocHuge) == 0)
	{
		if ((flags & kShmemAllocNoOom) != 0)
			return kInvalidShmemPtr;
		YaapThrowError(YaapSqlState::kProgramLimitExceeded,
		               "pg_yaap: standalone shmem allocation exceeds standard size without huge flag");
	}
	std::lock_guard<std::mutex> lk(area->mu);
	if (area->max_bytes > 0 && (req > area->max_bytes || area->used_bytes > area->max_bytes - req))
	{
		if ((flags & kShmemAllocNoOom) != 0)
			return kInvalidShmemPtr;
		YaapThrowError(YaapSqlState::kOutOfMemory, "pg_yaap: standalone shmem area limit exceeded");
	}
	void *ptr = nullptr;
	if (posix_memalign(&ptr, 64u, ((req + 63u) & ~size_t(63u))) != 0 || ptr == nullptr)
	{
		if ((flags & kShmemAllocNoOom) != 0)
			return kInvalidShmemPtr;
		YaapThrowError(YaapSqlState::kOutOfMemory, "pg_yaap: standalone shmem posix_memalign failed");
	}
	if ((flags & kShmemAllocZero) != 0)
		std::memset(ptr, 0, req);
	const uint64_t id = area->next_id++;
	area->blocks[id] = StandaloneShmemArea::Block{ptr, req};
	area->used_bytes += req;
	return id;
}

void
StandaloneShmemFree(YaapShmemArea *raw_area, YaapShmemPtr dp) noexcept
{
	auto *area = AsStandaloneShmem(raw_area);
	if (area == nullptr || !ShmemPtrIsValid(dp))
		return;
	void *to_free = nullptr;
	{
		std::lock_guard<std::mutex> lk(area->mu);
		auto it = area->blocks.find(dp);
		if (it != area->blocks.end())
		{
			to_free = it->second.ptr;
			area->used_bytes = (area->used_bytes >= it->second.bytes)
				? (area->used_bytes - it->second.bytes)
				: 0;
			area->blocks.erase(it);
		}
	}
	std::free(to_free);
}

void *
StandaloneShmemGetAddress(YaapShmemArea *raw_area, YaapShmemPtr dp) noexcept
{
	auto *area = AsStandaloneShmem(raw_area);
	if (area == nullptr || !ShmemPtrIsValid(dp))
		return nullptr;
	std::lock_guard<std::mutex> lk(area->mu);
	auto it = area->blocks.find(dp);
	return it != area->blocks.end() ? it->second.ptr : nullptr;
}

/* Lock-free atomic reader/writer state inside YaapSharedRwLock::opaque:
 *   state == 0: unlocked
 *   state >  0: shared reader count
 *   state == -1: exclusive writer held */
struct StandaloneAtomicRwState {
	std::atomic<int32_t> state;
};
static_assert(sizeof(StandaloneAtomicRwState) <= sizeof(YaapSharedRwLock),
              "StandaloneAtomicRwState must fit in YaapSharedRwLock");
static_assert(std::atomic<int32_t>::is_always_lock_free,
              "StandaloneAtomicRwState must be lock-free");

StandaloneAtomicRwState *
AsStandaloneRw(YaapSharedRwLock *lock) noexcept
{
	return reinterpret_cast<StandaloneAtomicRwState *>(&lock->opaque[0]);
}

void
StandaloneRwLockInit(YaapSharedRwLock *lock) noexcept
{
	AsStandaloneRw(lock)->state.store(0, std::memory_order_relaxed);
}

bool
StandaloneRwLockTryAcquire(YaapSharedRwLock *lock, YaapRwLockMode mode)
{
	auto *rw = AsStandaloneRw(lock);
	if (mode == YaapRwLockMode::EXCLUSIVE)
	{
		int32_t expected = 0;
		return rw->state.compare_exchange_strong(expected, -1, std::memory_order_acquire);
	}
	int32_t cur = rw->state.load(std::memory_order_relaxed);
	while (cur >= 0)
	{
		if (rw->state.compare_exchange_weak(cur, cur + 1, std::memory_order_acquire))
			return true;
	}
	return false;
}

void
StandaloneRwLockAcquire(YaapSharedRwLock *lock, YaapRwLockMode mode)
{
	while (!StandaloneRwLockTryAcquire(lock, mode))
		YaapCpuRelax();
}

void
StandaloneRwLockRelease(YaapSharedRwLock *lock) noexcept
{
	auto *rw = AsStandaloneRw(lock);
	const int32_t cur = rw->state.load(std::memory_order_relaxed);
	if (cur == -1)
		rw->state.store(0, std::memory_order_release);
	else if (cur > 0)
		rw->state.fetch_sub(1, std::memory_order_release);
}

bool
StandaloneHasGlobalRegistry() noexcept
{
	return false;
}

bool
StandaloneIsUnderPostmaster() noexcept
{
	return false;
}

void *
StandaloneAttachGlobalSegment(const char *, size_t, void (*)(void *), bool)
{
	return nullptr;
}

void
StandaloneLogWarning(const char *msg) noexcept
{
	if (msg != nullptr)
		std::fprintf(stderr, "WARNING: %s\n", msg);
}

void
StandaloneLogNotice(const char *msg) noexcept
{
	if (msg != nullptr)
		std::fprintf(stderr, "NOTICE: %s\n", msg);
}

bool
StandaloneIsInterruptPending() noexcept
{
	return false;
}

void
StandaloneCheckForInterrupts()
{
}

void
StandaloneHoldInterrupts() noexcept
{
	++g_tl_interrupt_holdoff;
}

void
StandaloneResumeInterrupts() noexcept
{
	YAAP_ASSERT(g_tl_interrupt_holdoff > 0);
	--g_tl_interrupt_holdoff;
}

pid_t
StandaloneCurrentProcessPid() noexcept
{
	return ::getpid();
}

bool
StandaloneIsProcessAlive(pid_t pid) noexcept
{
	return pid > 0;
}

void
StandaloneWakeProcessByPid(pid_t /*pid*/) noexcept
{
}

void
StandaloneResetLocalLatch() noexcept
{
}

bool
StandaloneWaitLocalLatch(long /*timeout_ms*/, uint32_t /*wait_event_id*/)
{
	YaapCpuRelax();
	return false; /* returns true only on postmaster death */
}

int
StandaloneOpenTransientWriteFile(const char *path) noexcept
{
	if (path == nullptr)
		return -1;
	return ::open(path, O_WRONLY | O_CREAT | O_EXCL, S_IRUSR | S_IWUSR);
}

int
StandaloneCloseTransientFile(int fd) noexcept
{
	return fd >= 0 ? ::close(fd) : -1;
}

/* Standalone POSIX spill file implementation for PG-free unit tests.
 * Uses handle = fd + 1 so valid POSIX fd >= 0 maps to handle > 0. */
int32_t
StandaloneSpillSharedCreate(YaapSpillFileSet *raw_fs, const char *name)
{
	auto *fileset = AsStandaloneSpillFs(raw_fs);
	if (fileset == nullptr || name == nullptr || name[0] == '\0')
		return -1;
	const std::string path = fileset->dir_path + "/" + name;
	const int fd = ::open(path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0600);
	return fd >= 0 ? static_cast<int32_t>(fd + 1) : -1;
}

int32_t
StandaloneSpillSharedOpenRead(YaapSpillFileSet *raw_fs, const char *name)
{
	auto *fileset = AsStandaloneSpillFs(raw_fs);
	if (fileset == nullptr || name == nullptr || name[0] == '\0')
		return -1;
	const std::string path = fileset->dir_path + "/" + name;
	const int fd = ::open(path.c_str(), O_RDONLY);
	return fd >= 0 ? static_cast<int32_t>(fd + 1) : -1;
}

void
StandaloneSpillSharedDelete(YaapSpillFileSet *raw_fs, const char *name)
{
	auto *fileset = AsStandaloneSpillFs(raw_fs);
	if (fileset == nullptr || name == nullptr || name[0] == '\0')
		return;
	const std::string path = fileset->dir_path + "/" + name;
	(void) ::unlink(path.c_str());
}

void
StandaloneSpillSharedClose(int32_t handle)
{
	if (handle > 0)
		(void) ::close(handle - 1);
}

ssize_t
StandaloneSpillSharedPwrite(int32_t handle,
                            const void *buf,
                            size_t bytes,
                            int64_t offset,
                            int *out_errno)
{
	if (handle <= 0)
	{
		if (out_errno != nullptr)
			*out_errno = EBADF;
		return -1;
	}
	errno = 0;
	const ssize_t rc = ::pwrite(handle - 1, buf, bytes, static_cast<off_t>(offset));
	if (rc <= 0 && out_errno != nullptr)
		*out_errno = errno;
	return rc;
}

ssize_t
StandaloneSpillSharedPread(int32_t handle,
                           void *buf,
                           size_t bytes,
                           int64_t offset,
                           int *out_errno)
{
	if (handle <= 0)
	{
		if (out_errno != nullptr)
			*out_errno = EBADF;
		return -1;
	}
	errno = 0;
	const ssize_t rc = ::pread(handle - 1, buf, bytes, static_cast<off_t>(offset));
	if (rc <= 0 && out_errno != nullptr)
		*out_errno = errno;
	return rc;
}

bool
StandaloneSpillSharedPrefetch(int32_t handle, int64_t /*offset*/, int64_t /*bytes*/)
{
	return handle > 0;
}

struct StandaloneLocalSpillFile {
	int      fd = -1;
	int64_t  write_pos = 0;
};

void *
StandaloneSpillLocalCreate()
{
	char tmpl[] = "/tmp/pg_yaap_local_spill_XXXXXX";
	const int fd = ::mkstemp(tmpl);
	if (fd < 0)
		YaapThrowError(YaapSqlState::kIoError, "pg_yaap: mkstemp failed for standalone local spill");
	(void) ::unlink(tmpl);
	auto *lf = new StandaloneLocalSpillFile();
	lf->fd = fd;
	lf->write_pos = 0;
	return lf;
}

void
StandaloneSpillLocalClose(void *local_handle)
{
	if (local_handle == nullptr)
		return;
	auto *lf = static_cast<StandaloneLocalSpillFile *>(local_handle);
	if (lf->fd >= 0)
		(void) ::close(lf->fd);
	delete lf;
}

void
StandalonePwriteExact(int fd, const void *data, size_t size, int64_t offset)
{
	const char *cur = static_cast<const char *>(data);
	size_t rem = size;
	int64_t off = offset;
	while (rem > 0)
	{
		const ssize_t w = ::pwrite(fd, cur, rem, static_cast<off_t>(off));
		if (w <= 0)
			YaapThrowError(YaapSqlState::kIoError, "pg_yaap: standalone local spill write failed");
		cur += w;
		off += w;
		rem -= static_cast<size_t>(w);
	}
}

void
StandalonePreadExact(int fd, void *data, size_t size, int64_t offset)
{
	char *cur = static_cast<char *>(data);
	size_t rem = size;
	int64_t off = offset;
	while (rem > 0)
	{
		const ssize_t r = ::pread(fd, cur, rem, static_cast<off_t>(off));
		if (r <= 0)
			YaapThrowError(
				r == 0 ? YaapSqlState::kDataCorrupted : YaapSqlState::kIoError,
				"pg_yaap: standalone local spill read failed");
		cur += r;
		off += r;
		rem -= static_cast<size_t>(r);
	}
}

void
StandaloneSpillLocalTellAndWrite(void *local_handle,
                                 const void *hdr,
                                 size_t hdr_sz,
                                 const void *payload,
                                 size_t payload_sz,
                                 int32_t *out_fileno,
                                 int64_t *out_offset)
{
	auto *lf = static_cast<StandaloneLocalSpillFile *>(local_handle);
	if (lf == nullptr || lf->fd < 0)
		YaapThrowInternalError("pg_yaap: invalid standalone local spill handle");
	const int64_t start = lf->write_pos;
	if (hdr_sz > 0)
		StandalonePwriteExact(lf->fd, hdr, hdr_sz, start);
	if (payload_sz > 0)
		StandalonePwriteExact(lf->fd, payload, payload_sz, start + static_cast<int64_t>(hdr_sz));
	lf->write_pos = start + static_cast<int64_t>(hdr_sz + payload_sz);
	if (out_fileno != nullptr)
		*out_fileno = 0;
	if (out_offset != nullptr)
		*out_offset = start;
}

void
StandaloneSpillLocalSeekAndRead(void *local_handle,
                                int32_t fileno,
                                int64_t offset,
                                void *hdr,
                                size_t hdr_sz,
                                void *payload,
                                size_t payload_sz)
{
	auto *lf = static_cast<StandaloneLocalSpillFile *>(local_handle);
	if (lf == nullptr || lf->fd < 0 || fileno != 0 || offset < 0)
		YaapThrowInternalError("pg_yaap: failed to seek local spill file");
	if (hdr_sz > 0)
		StandalonePreadExact(lf->fd, hdr, hdr_sz, offset);
	if (payload_sz > 0)
		StandalonePreadExact(lf->fd, payload, payload_sz, offset + static_cast<int64_t>(hdr_sz));
}

constexpr ExecHostRuntimeOps
MakeDefaultOps() noexcept
{
	ExecHostRuntimeOps ops{};
	ops.current_memory_context = StandaloneCurrentMcxt;
	ops.switch_memory_context = StandaloneSwitchMcxt;
	ops.in_transient_scratch_context = StandaloneInScratch;
	ops.adjust_transient_scratch_depth = StandaloneAdjustScratch;
	ops.mcxt_alloc = StandaloneMcxtAlloc;
	ops.mcxt_free = StandaloneMcxtFree;
	ops.mcxt_create_child = StandaloneMcxtCreateChild;
	ops.mcxt_reset = StandaloneMcxtReset;
	ops.mcxt_delete = StandaloneMcxtDelete;

	ops.shmem_alloc = StandaloneShmemAlloc;
	ops.shmem_free = StandaloneShmemFree;
	ops.shmem_get_address = StandaloneShmemGetAddress;

	ops.rwlock_init = StandaloneRwLockInit;
	ops.rwlock_acquire = StandaloneRwLockAcquire;
	ops.rwlock_try_acquire = StandaloneRwLockTryAcquire;
	ops.rwlock_release = StandaloneRwLockRelease;

	ops.has_global_budget_registry = StandaloneHasGlobalRegistry;
	ops.is_under_postmaster = StandaloneIsUnderPostmaster;
	ops.attach_global_budget_segment = StandaloneAttachGlobalSegment;
	ops.log_warning = StandaloneLogWarning;
	ops.log_notice = StandaloneLogNotice;
	ops.is_interrupt_pending = StandaloneIsInterruptPending;
	ops.check_for_interrupts = StandaloneCheckForInterrupts;
	ops.hold_interrupts = StandaloneHoldInterrupts;
	ops.resume_interrupts = StandaloneResumeInterrupts;
	ops.current_process_pid = StandaloneCurrentProcessPid;
	ops.is_process_alive = StandaloneIsProcessAlive;
	ops.wake_process_by_pid = StandaloneWakeProcessByPid;
	ops.reset_local_latch = StandaloneResetLocalLatch;
	ops.wait_local_latch = StandaloneWaitLocalLatch;
	ops.open_transient_write_file = StandaloneOpenTransientWriteFile;
	ops.close_transient_file = StandaloneCloseTransientFile;

	ops.spill_shared_create = StandaloneSpillSharedCreate;
	ops.spill_shared_open_read = StandaloneSpillSharedOpenRead;
	ops.spill_shared_delete = StandaloneSpillSharedDelete;
	ops.spill_shared_close = StandaloneSpillSharedClose;
	ops.spill_shared_pwrite = StandaloneSpillSharedPwrite;
	ops.spill_shared_pread = StandaloneSpillSharedPread;
	ops.spill_shared_prefetch = StandaloneSpillSharedPrefetch;

	ops.spill_local_create = StandaloneSpillLocalCreate;
	ops.spill_local_close = StandaloneSpillLocalClose;
	ops.spill_local_tell_and_write = StandaloneSpillLocalTellAndWrite;
	ops.spill_local_seek_and_read = StandaloneSpillLocalSeekAndRead;
	return ops;
}

}  // namespace

constinit ExecHostRuntimeOps g_exec_host_runtime_ops = MakeDefaultOps();

const ExecHostRuntimeOps &
DefaultExecHostRuntimeOps() noexcept
{
	static constexpr ExecHostRuntimeOps kDefault = MakeDefaultOps();
	return kDefault;
}

void
RegisterExecHostRuntimeOps(const ExecHostRuntimeOps &ops) noexcept
{
	ExecHostRuntimeOps merged = DefaultExecHostRuntimeOps();
#define YAAP_MERGE_OP(field) \
	if (ops.field != nullptr) \
		merged.field = ops.field
	YAAP_MERGE_OP(current_memory_context);
	YAAP_MERGE_OP(switch_memory_context);
	YAAP_MERGE_OP(in_transient_scratch_context);
	YAAP_MERGE_OP(adjust_transient_scratch_depth);
	YAAP_MERGE_OP(mcxt_alloc);
	YAAP_MERGE_OP(mcxt_free);
	YAAP_MERGE_OP(mcxt_create_child);
	YAAP_MERGE_OP(mcxt_reset);
	YAAP_MERGE_OP(mcxt_delete);
	YAAP_MERGE_OP(shmem_alloc);
	YAAP_MERGE_OP(shmem_free);
	YAAP_MERGE_OP(shmem_get_address);
	YAAP_MERGE_OP(rwlock_init);
	YAAP_MERGE_OP(rwlock_acquire);
	YAAP_MERGE_OP(rwlock_try_acquire);
	YAAP_MERGE_OP(rwlock_release);
	YAAP_MERGE_OP(has_global_budget_registry);
	YAAP_MERGE_OP(is_under_postmaster);
	YAAP_MERGE_OP(attach_global_budget_segment);
	YAAP_MERGE_OP(log_warning);
	YAAP_MERGE_OP(log_notice);
	YAAP_MERGE_OP(is_interrupt_pending);
	YAAP_MERGE_OP(check_for_interrupts);
	YAAP_MERGE_OP(hold_interrupts);
	YAAP_MERGE_OP(resume_interrupts);
	YAAP_MERGE_OP(current_process_pid);
	YAAP_MERGE_OP(is_process_alive);
	YAAP_MERGE_OP(wake_process_by_pid);
	YAAP_MERGE_OP(reset_local_latch);
	YAAP_MERGE_OP(wait_local_latch);
	YAAP_MERGE_OP(open_transient_write_file);
	YAAP_MERGE_OP(close_transient_file);
	YAAP_MERGE_OP(spill_shared_create);
	YAAP_MERGE_OP(spill_shared_open_read);
	YAAP_MERGE_OP(spill_shared_delete);
	YAAP_MERGE_OP(spill_shared_close);
	YAAP_MERGE_OP(spill_shared_pwrite);
	YAAP_MERGE_OP(spill_shared_pread);
	YAAP_MERGE_OP(spill_shared_prefetch);
	YAAP_MERGE_OP(spill_local_create);
	YAAP_MERGE_OP(spill_local_close);
	YAAP_MERGE_OP(spill_local_tell_and_write);
	YAAP_MERGE_OP(spill_local_seek_and_read);
#undef YAAP_MERGE_OP
	g_exec_host_runtime_ops = merged;
}

namespace {

constexpr uint32_t kSpinLockSpinsPerDelay = 1024u;
constexpr uint64_t kSpinLockInitialDelayUs = 100u;
constexpr uint64_t kSpinLockMaxDelayUs = 10000u;

inline bool
TryAcquireSpinLockBurst(YaapSpinLock *lock) noexcept
{
	for (uint32_t spin = 0; spin < kSpinLockSpinsPerDelay; ++spin)
	{
		if (lock->locked.load(std::memory_order_relaxed) == 0u)
		{
			if (lock->locked.exchange(1u, std::memory_order_acquire) == 0u)
				return true;
		}
		YaapCpuRelax();
	}
	return false;
}

inline uint64_t
ElapsedMicrosSince(const std::chrono::steady_clock::time_point &start) noexcept
{
	const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
		std::chrono::steady_clock::now() - start).count();
	return elapsed > 0 ? static_cast<uint64_t>(elapsed) : 0u;
}

}  // namespace

void
YaapSpinLockAcquireWithTimeout(YaapSpinLock *lock, uint64_t timeout_us)
{
	YAAP_ASSERT(lock != nullptr);
	if (YAAP_LIKELY(lock->locked.exchange(1u, std::memory_order_acquire) == 0u))
		return;
	if (TryAcquireSpinLockBurst(lock))
		return;

	const auto start = std::chrono::steady_clock::now();
	uint64_t delay_us = kSpinLockInitialDelayUs;

	for (;;)
	{
		/* Check interrupts on every backoff cycle so SIGTERM / query cancel
		 * breaks out promptly instead of spinning indefinitely on a dead holder. */
		YaapCheckForInterrupts();

		const uint64_t elapsed_us = ElapsedMicrosSince(start);
		if (elapsed_us >= timeout_us)
		{
			YaapThrowInternalError(
				"pg_yaap: stuck spinlock detected after %llu ms",
				static_cast<unsigned long long>(elapsed_us / 1000ull));
		}

		const uint64_t remaining_us = timeout_us - elapsed_us;
		const uint64_t sleep_us = (delay_us < remaining_us) ? delay_us : remaining_us;
		YaapSleepMicros(static_cast<long>(sleep_us));

		if (delay_us < kSpinLockMaxDelayUs)
		{
			delay_us *= 2u;
			if (delay_us > kSpinLockMaxDelayUs)
				delay_us = kSpinLockMaxDelayUs;
		}

		if (TryAcquireSpinLockBurst(lock))
			return;
	}
}

void
YaapSpinLockAcquireSlow(YaapSpinLock *lock)
{
	YaapSpinLockAcquireWithTimeout(lock, kYaapDefaultSpinLockTimeoutUs);
}

bool
YaapSpinLockTryAcquireBounded(YaapSpinLock *lock, uint64_t timeout_us) noexcept
{
	if (lock == nullptr)
		return false;
	if (YAAP_LIKELY(lock->locked.exchange(1u, std::memory_order_acquire) == 0u))
		return true;
	if (TryAcquireSpinLockBurst(lock))
		return true;

	const auto start = std::chrono::steady_clock::now();
	uint64_t delay_us = kSpinLockInitialDelayUs;

	for (;;)
	{
		const uint64_t elapsed_us = ElapsedMicrosSince(start);
		if (elapsed_us >= timeout_us)
			return false;

		const uint64_t remaining_us = timeout_us - elapsed_us;
		const uint64_t sleep_us = (delay_us < remaining_us) ? delay_us : remaining_us;
		YaapSleepMicros(static_cast<long>(sleep_us));

		if (delay_us < kSpinLockMaxDelayUs)
		{
			delay_us *= 2u;
			if (delay_us > kSpinLockMaxDelayUs)
				delay_us = kSpinLockMaxDelayUs;
		}

		if (TryAcquireSpinLockBurst(lock))
			return true;
	}
}

YaapShmemArea *
CreateStandaloneTestShmemArea(size_t max_bytes)
{
	auto *area = new StandaloneShmemArea();
	area->max_bytes = max_bytes;
	return AsYaapShmem(area);
}

void
DestroyStandaloneTestShmemArea(YaapShmemArea *raw_area) noexcept
{
	auto *area = AsStandaloneShmem(raw_area);
	if (area == nullptr)
		return;
	for (auto &kv : area->blocks)
		std::free(kv.second.ptr);
	area->blocks.clear();
	delete area;
}

YaapSpillFileSet *
CreateStandaloneTestSpillFileSet(const char *dir_path)
{
	auto *fs = new StandaloneSpillFileSet();
	fs->dir_path = dir_path != nullptr ? dir_path : "/tmp";
	(void) ::mkdir(fs->dir_path.c_str(), 0700);
	return AsYaapSpillFs(fs);
}

void
DestroyStandaloneTestSpillFileSet(YaapSpillFileSet *raw_fs) noexcept
{
	delete AsStandaloneSpillFs(raw_fs);
}

}  // namespace pg_yaap
