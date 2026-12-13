#include "vector/yaap_jit_shm_cache.hpp"

extern "C" {
#include "postgres.h"
#include "miscadmin.h"
#include "storage/ipc.h"
#include "storage/lwlock.h"
#include "storage/shmem.h"
#include "utils/timestamp.h"
}

#include <cstdlib>
#include <cstring>

namespace {

static constexpr uint32_t kShmCacheMagic = 0x594A4954u; /* 'YJIT' */
static constexpr uint32_t kShmCacheVersion = 5u;
static constexpr uint32_t kShmCacheMaxSlots = 256u;
static constexpr size_t   kShmCacheTotalBytes = 16u * 1024u * 1024u;
static constexpr char     kShmCacheStructName[] = "yaap_jit_pic_obj_cache";
static constexpr char     kShmCacheTrancheName[] = "yaap_jit_pic_obj_cache";

static constexpr uint32_t kSlotEmpty = 0u;
static constexpr uint32_t kSlotCompiling = 1u;
static constexpr uint32_t kSlotReady = 2u;

/* Stale COMPILING slot timeout (1 second) and max single-flight wait (250 ms) */
static constexpr int64_t  kStaleCompileUs = 1000000LL;
static constexpr int64_t  kMaxSingleFlightWaitUs = 250000LL;

struct YaapJitShmSlot {
	uint64_t key_hash;
	uint32_t kind_tag;
	uint32_t state;
	uint32_t obj_offset;
	uint32_t obj_len;
	int32_t  compiler_pid;
	uint32_t _pad;
	int64_t  compile_start_us;
};

struct YaapJitShmCacheHeader {
	uint32_t magic;
	uint32_t version;
	uint32_t runtime_abi_version;
	uint32_t max_slots;
	uint32_t data_capacity;
	uint32_t write_cursor;
	uint64_t hits;
	uint64_t misses;
	uint64_t stores;
	uint64_t single_flight_waits;
	uint64_t ring_resets;
	uint64_t bytes_stored;
	YaapJitShmSlot slots[kShmCacheMaxSlots];
	/* Followed immediately by data_capacity bytes of relocatable PIC .o slab */
};

static YaapJitShmCacheHeader *g_shm_hdr = nullptr;
static LWLock                *g_shm_lock = nullptr;

static inline uint8_t *
shm_data_base(YaapJitShmCacheHeader *hdr) noexcept
{
	return reinterpret_cast<uint8_t *>(hdr) + sizeof(YaapJitShmCacheHeader);
}

static inline uint32_t
align8(uint32_t n) noexcept
{
	return (n + 7u) & ~7u;
}

static int
find_slot_locked(const YaapJitShmCacheHeader *hdr, uint64_t key_hash, uint32_t kind_tag) noexcept
{
	const uint32_t mask = hdr->max_slots - 1u;
	const uint32_t start = static_cast<uint32_t>((key_hash ^ (key_hash >> 32)) + kind_tag * 0x9e3779b9u) & mask;
	for (uint32_t step = 0; step < hdr->max_slots; ++step)
	{
		const uint32_t i = (start + step) & mask;
		const YaapJitShmSlot &s = hdr->slots[i];
		if (s.state != kSlotEmpty && s.key_hash == key_hash && s.kind_tag == kind_tag)
			return static_cast<int>(i);
	}
	return -1;
}

static int
shm_cache_lookup_cb(void * /*user_ctx*/,
					uint64_t key_hash,
					uint32_t kind_tag,
					const void **out_bytes,
					size_t *out_len,
					void **out_lease)
{
	if (g_shm_hdr == nullptr || g_shm_lock == nullptr || key_hash == 0)
		return 0;

	const TimestampTz wait_deadline = GetCurrentTimestamp() + kMaxSingleFlightWaitUs;
	bool counted_wait = false;

	for (;;)
	{
		/* Fast shared-lock read path */
		LWLockAcquire(g_shm_lock, LW_SHARED);
		int idx = find_slot_locked(g_shm_hdr, key_hash, kind_tag);
		if (idx >= 0)
		{
			const YaapJitShmSlot &s = g_shm_hdr->slots[idx];
			if (s.state == kSlotReady && s.obj_len > 0 &&
				static_cast<uint64_t>(s.obj_offset) + s.obj_len <= g_shm_hdr->data_capacity)
			{
				void *copy = std::malloc(s.obj_len);
				if (copy != nullptr)
				{
					std::memcpy(copy, shm_data_base(g_shm_hdr) + s.obj_offset, s.obj_len);
					const size_t len = s.obj_len;
					/* Relaxed telemetry increment; exactness not required for correctness */
					__atomic_fetch_add(&g_shm_hdr->hits, 1ULL, __ATOMIC_RELAXED);
					LWLockRelease(g_shm_lock);
					*out_bytes = copy;
					*out_len = len;
					*out_lease = copy;
					return 1;
				}
				LWLockRelease(g_shm_lock);
				return 0;
			}
			if (s.state == kSlotCompiling && s.compiler_pid != MyProcPid)
			{
				const TimestampTz now = GetCurrentTimestamp();
				const bool stale = (now - s.compile_start_us) > kStaleCompileUs;
				if (!stale && now < wait_deadline)
				{
					if (!counted_wait)
					{
						__atomic_fetch_add(&g_shm_hdr->single_flight_waits, 1ULL, __ATOMIC_RELAXED);
						counted_wait = true;
					}
					LWLockRelease(g_shm_lock);
					CHECK_FOR_INTERRUPTS();
					pg_usleep(500L);
					continue;
				}
			}
		}
		LWLockRelease(g_shm_lock);

		/* Slow exclusive path: double-check and claim a single-flight COMPILING slot */
		LWLockAcquire(g_shm_lock, LW_EXCLUSIVE);
		idx = find_slot_locked(g_shm_hdr, key_hash, kind_tag);
		if (idx >= 0)
		{
			YaapJitShmSlot &s = g_shm_hdr->slots[idx];
			if (s.state == kSlotReady && s.obj_len > 0 &&
				static_cast<uint64_t>(s.obj_offset) + s.obj_len <= g_shm_hdr->data_capacity)
			{
				void *copy = std::malloc(s.obj_len);
				if (copy != nullptr)
				{
					std::memcpy(copy, shm_data_base(g_shm_hdr) + s.obj_offset, s.obj_len);
					const size_t len = s.obj_len;
					++g_shm_hdr->hits;
					LWLockRelease(g_shm_lock);
					*out_bytes = copy;
					*out_len = len;
					*out_lease = copy;
					return 1;
				}
				LWLockRelease(g_shm_lock);
				return 0;
			}
			const TimestampTz now = GetCurrentTimestamp();
			if (s.state == kSlotCompiling && s.compiler_pid != MyProcPid &&
				(now - s.compile_start_us) <= kStaleCompileUs)
			{
				if (now < wait_deadline)
				{
					if (!counted_wait)
					{
						++g_shm_hdr->single_flight_waits;
						counted_wait = true;
					}
					LWLockRelease(g_shm_lock);
					CHECK_FOR_INTERRUPTS();
					pg_usleep(500L);
					continue;
				}
				/* Wait budget expired while original compiler is still healthy:
				 * fall back to local compilation without hijacking compiler_pid. */
				++g_shm_hdr->misses;
				LWLockRelease(g_shm_lock);
				return 0;
			}
			/* Take over genuinely stale slot (> kStaleCompileUs) or re-claim our own */
			s.state = kSlotCompiling;
			s.compiler_pid = MyProcPid;
			s.compile_start_us = now;
			s.obj_offset = 0;
			s.obj_len = 0;
			++g_shm_hdr->misses;
			LWLockRelease(g_shm_lock);
			return 0;
		}

		/* Allocate an empty slot starting from the open-addressed hash bucket */
		const uint32_t mask = g_shm_hdr->max_slots - 1u;
		const uint32_t start = static_cast<uint32_t>((key_hash ^ (key_hash >> 32)) + kind_tag * 0x9e3779b9u) & mask;
		int free_idx = -1;
		for (uint32_t step = 0; step < g_shm_hdr->max_slots; ++step)
		{
			const uint32_t i = (start + step) & mask;
			if (g_shm_hdr->slots[i].state == kSlotEmpty)
			{
				free_idx = static_cast<int>(i);
				break;
			}
		}
		if (free_idx < 0)
		{
			for (uint32_t step = 0; step < g_shm_hdr->max_slots; ++step)
			{
				const uint32_t i = (start + step) & mask;
				if (g_shm_hdr->slots[i].state == kSlotReady)
				{
					free_idx = static_cast<int>(i);
					break;
				}
			}
		}
		if (free_idx >= 0)
		{
			YaapJitShmSlot &s = g_shm_hdr->slots[free_idx];
			s.key_hash = key_hash;
			s.kind_tag = kind_tag;
			s.state = kSlotCompiling;
			s.obj_offset = 0;
			s.obj_len = 0;
			s.compiler_pid = MyProcPid;
			s.compile_start_us = GetCurrentTimestamp();
		}
		++g_shm_hdr->misses;
		LWLockRelease(g_shm_lock);
		return 0;
	}
}

static void
shm_cache_store_cb(void * /*user_ctx*/,
				   uint64_t key_hash,
				   uint32_t kind_tag,
				   const void *bytes,
				   size_t len)
{
	if (g_shm_hdr == nullptr || g_shm_lock == nullptr ||
		key_hash == 0 || bytes == nullptr || len == 0 ||
		len > g_shm_hdr->data_capacity)
		return;

	const uint32_t ulen = static_cast<uint32_t>(len);
	const uint32_t aligned_len = align8(ulen);

	LWLockAcquire(g_shm_lock, LW_EXCLUSIVE);

	/* If another worker already published this exact PIC .o while we compiled
	 * locally after a single-flight wait timeout, avoid duplicate ring writes. */
	const int existing_idx = find_slot_locked(g_shm_hdr, key_hash, kind_tag);
	if (existing_idx >= 0 && g_shm_hdr->slots[existing_idx].state == kSlotReady)
	{
		LWLockRelease(g_shm_lock);
		return;
	}

	/* Wrap write cursor when reaching end of slab, and evict ONLY ready slots
	 * whose byte range overlaps [off, off + aligned_len) (no full-cache cliff). */
	if (static_cast<uint64_t>(g_shm_hdr->write_cursor) + aligned_len > g_shm_hdr->data_capacity)
	{
		g_shm_hdr->write_cursor = 0;
		++g_shm_hdr->ring_resets;
	}
	const uint32_t write_start = g_shm_hdr->write_cursor;
	const uint32_t write_end = write_start + aligned_len;
	for (uint32_t i = 0; i < g_shm_hdr->max_slots; ++i)
	{
		const YaapJitShmSlot &s = g_shm_hdr->slots[i];
		if (s.state == kSlotReady)
		{
			const uint32_t s_start = s.obj_offset;
			const uint32_t s_end = s.obj_offset + align8(s.obj_len);
			if (s_start < write_end && write_start < s_end)
				g_shm_hdr->slots[i].state = kSlotEmpty;
		}
	}

	int idx = find_slot_locked(g_shm_hdr, key_hash, kind_tag);
	if (idx < 0)
	{
		const uint32_t mask = g_shm_hdr->max_slots - 1u;
		const uint32_t start = static_cast<uint32_t>((key_hash ^ (key_hash >> 32)) + kind_tag * 0x9e3779b9u) & mask;
		for (uint32_t step = 0; step < g_shm_hdr->max_slots; ++step)
		{
			const uint32_t i = (start + step) & mask;
			if (g_shm_hdr->slots[i].state == kSlotEmpty)
			{
				idx = static_cast<int>(i);
				break;
			}
		}
	}
	if (idx >= 0)
	{
		const uint32_t off = g_shm_hdr->write_cursor;
		std::memcpy(shm_data_base(g_shm_hdr) + off, bytes, ulen);
		g_shm_hdr->write_cursor = off + aligned_len;

		YaapJitShmSlot &s = g_shm_hdr->slots[idx];
		s.key_hash = key_hash;
		s.kind_tag = kind_tag;
		s.obj_offset = off;
		s.obj_len = ulen;
		s.state = kSlotReady;
		++g_shm_hdr->stores;
		g_shm_hdr->bytes_stored += ulen;
	}

	LWLockRelease(g_shm_lock);
}

static void
shm_cache_abort_cb(void * /*user_ctx*/, uint64_t key_hash, uint32_t kind_tag)
{
	if (g_shm_hdr == nullptr || g_shm_lock == nullptr || key_hash == 0)
		return;

	LWLockAcquire(g_shm_lock, LW_EXCLUSIVE);
	const int idx = find_slot_locked(g_shm_hdr, key_hash, kind_tag);
	if (idx >= 0 &&
		g_shm_hdr->slots[idx].state == kSlotCompiling &&
		g_shm_hdr->slots[idx].compiler_pid == MyProcPid)
	{
		g_shm_hdr->slots[idx].state = kSlotEmpty;
	}
	LWLockRelease(g_shm_lock);
}

static void
shm_cache_release_cb(void * /*user_ctx*/, void *lease)
{
	if (lease != nullptr)
		std::free(lease);
}

}  // namespace

extern "C" {

void
pg_yaap_jit_shm_request(void)
{
	RequestAddinShmemSpace(kShmCacheTotalBytes);
	RequestNamedLWLockTranche(kShmCacheTrancheName, 1);
}

void
pg_yaap_jit_shm_startup(void)
{
	bool found = false;
	LWLockAcquire(AddinShmemInitLock, LW_EXCLUSIVE);
	auto *hdr = static_cast<YaapJitShmCacheHeader *>(
		ShmemInitStruct(kShmCacheStructName, kShmCacheTotalBytes, &found));
	if (!found && hdr != nullptr)
	{
		std::memset(hdr, 0, sizeof(*hdr));
		hdr->magic = kShmCacheMagic;
		hdr->version = kShmCacheVersion;
		hdr->runtime_abi_version = YAAP_JIT_RUNTIME_ABI_VERSION;
		hdr->max_slots = kShmCacheMaxSlots;
		hdr->data_capacity = static_cast<uint32_t>(kShmCacheTotalBytes - sizeof(YaapJitShmCacheHeader));
		hdr->write_cursor = 0;
	}
	LWLockRelease(AddinShmemInitLock);

	if (hdr != nullptr &&
		hdr->magic == kShmCacheMagic &&
		hdr->version == kShmCacheVersion &&
		hdr->runtime_abi_version == YAAP_JIT_RUNTIME_ABI_VERSION)
	{
		LWLockPadded *tranche = GetNamedLWLockTranche(kShmCacheTrancheName);
		if (tranche != nullptr)
		{
			g_shm_hdr = hdr;
			g_shm_lock = &tranche[0].lock;
		}
	}
}

bool
pg_yaap_jit_shm_cache_get_callbacks(YaapJitObjCacheCallbacks *out_cbs)
{
	if (out_cbs == nullptr || g_shm_hdr == nullptr || g_shm_lock == nullptr)
		return false;
	out_cbs->user_ctx = nullptr;
	out_cbs->lookup = shm_cache_lookup_cb;
	out_cbs->store = shm_cache_store_cb;
	out_cbs->abort_compile = shm_cache_abort_cb;
	out_cbs->release = shm_cache_release_cb;
	return true;
}

bool
pg_yaap_jit_shm_cache_has_ready(uint64_t key_hash, uint32_t kind_tag)
{
	if (g_shm_hdr == nullptr || g_shm_lock == nullptr || key_hash == 0)
		return false;
	LWLockAcquire(g_shm_lock, LW_SHARED);
	const int idx = find_slot_locked(g_shm_hdr, key_hash, kind_tag);
	const bool ready = (idx >= 0 && g_shm_hdr->slots[idx].state == kSlotReady);
	LWLockRelease(g_shm_lock);
	return ready;
}

void
pg_yaap_jit_shm_cache_get_stats(YaapJitShmCacheStats *out_stats)
{
	if (out_stats == nullptr)
		return;
	std::memset(out_stats, 0, sizeof(*out_stats));
	if (g_shm_hdr == nullptr || g_shm_lock == nullptr)
		return;

	LWLockAcquire(g_shm_lock, LW_SHARED);
	out_stats->active = true;
	out_stats->max_slots = g_shm_hdr->max_slots;
	out_stats->data_capacity = g_shm_hdr->data_capacity;
	out_stats->data_used = g_shm_hdr->write_cursor;
	out_stats->hits = __atomic_load_n(&g_shm_hdr->hits, __ATOMIC_RELAXED);
	out_stats->misses = g_shm_hdr->misses;
	out_stats->stores = g_shm_hdr->stores;
	out_stats->single_flight_waits = __atomic_load_n(&g_shm_hdr->single_flight_waits, __ATOMIC_RELAXED);
	out_stats->ring_resets = g_shm_hdr->ring_resets;
	out_stats->bytes_stored = g_shm_hdr->bytes_stored;
	for (uint32_t i = 0; i < g_shm_hdr->max_slots; ++i)
	{
		if (g_shm_hdr->slots[i].state == kSlotReady)
			++out_stats->ready_entries;
		else if (g_shm_hdr->slots[i].state == kSlotCompiling)
			++out_stats->compiling_entries;
	}
	LWLockRelease(g_shm_lock);
}

}  // extern "C"
