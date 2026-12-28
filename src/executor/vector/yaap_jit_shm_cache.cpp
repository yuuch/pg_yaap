extern "C" {
#include "postgres.h"

#include "datatype/timestamp.h"
#include "miscadmin.h"
#include "port/atomics.h"
#include "storage/ipc.h"
#include "storage/lwlock.h"
#include "storage/proc.h"
#include "storage/procarray.h"
#include "utils/memutils.h"
#include "utils/resowner.h"
#include "postgres/compat/pg_compat.h"
}

#include "common/pg_interrupts.hpp"
#include "vector/yaap_jit_shm_cache.hpp"

#include <cstdlib>
#include <cstring>

namespace pg_yaap {

namespace {

static constexpr uint32_t kShmCacheMagic          = 0x594A4F43u; /* 'YJOC' */
static constexpr uint32_t kShmCacheFormatVersion  = 3u;
static constexpr uint32_t kNumSlots               = 2048u;       /* power of 2 */
static constexpr uint32_t kSlotMask               = kNumSlots - 1u;
static constexpr uint32_t kMaxProbeSteps          = 16u;
static constexpr uint64_t kRingCapacityBytes      = 8ULL * 1024ULL * 1024ULL; /* 8 MiB */
static constexpr size_t   kMaxSingleKeyBytes      = 64u * 1024u;              /* 64 KiB */
static constexpr size_t   kMaxSingleObjectBytes   = 256u * 1024u;             /* 256 KiB */
static constexpr int64_t  kMaxSingleFlightWaitUs  = 250000;   /* 250 ms */
static constexpr int64_t  kStaleCompileTimeoutUs  = 1000000;  /* 1000 ms */
static constexpr long     kWaitPollSleepUs        = 200;      /* 0.2 ms */

enum SlotState : uint8_t {
	kSlotEmpty     = 0,
	kSlotCompiling = 1,
	kSlotReady     = 2,
};

struct alignas(64) YaapJitShmSlot {
	uint64_t         key_hash;
	uint64_t         key_fp2;          /* secondary 64-bit digest disambiguating kSlotCompiling */
	uint64_t         ring_start;       /* monotonic logical offset of [key_bytes | obj_bytes] */
	uint32_t         key_len;
	uint32_t         obj_len;
	uint32_t         kind_tag;
	int32_t          compiler_pid;
	int64_t          compile_start_us;
	pg_atomic_uint64 last_access_seq;
	uint8_t          state;
	uint8_t          _pad[7];
};
static_assert(sizeof(YaapJitShmSlot) == 64, "YaapJitShmSlot must fit in one 64B cache line");

struct alignas(64) YaapJitShmSegment {
	LWLock           lock;
	uint32_t         magic;
	uint32_t         format_version;
	uint32_t         abi_version;
	uint32_t         _reserved;
	uint64_t         ring_write_pos;
	pg_atomic_uint64 access_clock;
	pg_atomic_uint64 hits;
	pg_atomic_uint64 misses;
	pg_atomic_uint64 stores;
	pg_atomic_uint64 single_flight_waits;
	YaapJitShmSlot   slots[kNumSlots];
	alignas(64) uint8_t ring[kRingCapacityBytes];
};

struct OwnedClaim {
	uint64_t key_hash = 0;
	uint64_t key_fp2 = 0;
	uint32_t kind_tag = 0;
	bool     active = false;
};

static constexpr size_t kMaxOwnedClaims = 32;
static OwnedClaim g_owned_claims[kMaxOwnedClaims];
static YaapJitShmSegment *g_shm_seg = nullptr;
static int g_jit_shm_tranche_id = 0;
static bool g_shm_attach_failed = false;
static bool g_shm_exit_hook_registered = false;

static inline void
release_seg_lock_if_held(YaapJitShmSegment *seg) noexcept
{
	if (seg != nullptr && MyProc != nullptr && LWLockHeldByMe(&seg->lock))
		LWLockRelease(&seg->lock);
}

static inline uint64_t
compute_secondary_key_fp(uint64_t key_hash,
						 uint32_t kind_tag,
						 const void *key_data,
						 size_t key_len) noexcept
{
	const uint64_t seed = 0x9e3779b97f4a7c15ULL ^ key_hash ^
		(static_cast<uint64_t>(kind_tag) * 0xbf58476d1ce4e5b9ULL);
	if (key_data == nullptr || key_len == 0)
		return yaap_jit_splitmix64(seed);
	return yaap_jit_hash_bytes_seeded(key_data, key_len, seed);
}

/*
 * Invoked inside GetNamedDSMSegment while dsm_registry holds its dshash
 * exclusive partition LWLock: NEVER call GetNamedDSMSegment re-entrantly here.
 */
static void
init_shm_cache_segment(void *ptr)
{
	auto *seg = static_cast<YaapJitShmSegment *>(ptr);
	std::memset(seg, 0, offsetof(YaapJitShmSegment, ring));
	LWLockInitialize(&seg->lock, g_jit_shm_tranche_id);
	pg_atomic_init_u64(&seg->access_clock, 0);
	pg_atomic_init_u64(&seg->hits, 0);
	pg_atomic_init_u64(&seg->misses, 0);
	pg_atomic_init_u64(&seg->stores, 0);
	pg_atomic_init_u64(&seg->single_flight_waits, 0);
	for (uint32_t i = 0; i < kNumSlots; ++i)
		pg_atomic_init_u64(&seg->slots[i].last_access_seq, 0);
	seg->magic = kShmCacheMagic;
	seg->format_version = kShmCacheFormatVersion;
	seg->abi_version = YAAP_JIT_PROVIDER_ABI_VERSION;
}

static void
shm_cache_on_proc_exit(int /*code*/, Datum /*arg*/)
{
	pg_yaap_jit_shm_cache_abort_owned_claims();
}

static YaapJitShmSegment *
ensure_shm_segment_attached(bool allow_create) noexcept
{
	if (g_shm_seg != nullptr)
		return g_shm_seg;
	if (!allow_create || g_shm_attach_failed)
		return nullptr;
	if ((!IsUnderPostmaster && MyProc == nullptr) || MyProc == nullptr)
		return nullptr;
	/*
	 * In PostgreSQL, every LWLockAcquire increments InterruptHoldoffCount.
	 * Refusing creation whenever InterruptHoldoffCount > 0 or CritSectionCount > 0
	 * guarantees zero caller LWLocks are held if GetNamedDSMSegment fails.
	 */
	if (InterruptHoldoffCount > 0 || CritSectionCount > 0)
		return nullptr;

	bool found = false;
	void *raw = nullptr;
	MemoryContext volatile saved_mcxt = CurrentMemoryContext;
	ResourceOwner volatile saved_owner = CurrentResourceOwner;
	pg_yaap::HoldInterrupts();
	PG_TRY();
	{
		/* Resolve & cache tranche ID BEFORE acquiring dsm_registry partition lock
		 * for the main cache segment so init_shm_cache_segment never re-enters. */
		g_jit_shm_tranche_id = pg_yaap_compat_jit_shm_cache_tranche_id();
		raw = pg_yaap_compat_get_named_dsm_segment(
			"pg_yaap_deform_jit_obj_cache_v3",
			sizeof(YaapJitShmSegment),
			init_shm_cache_segment,
			&found);
		pg_yaap::ResumeInterrupts();
	}
	PG_CATCH();
	{
		/* Safe because InterruptHoldoffCount == 0 at entry proved 0 caller LWLocks. */
		LWLockReleaseAll();
		InterruptHoldoffCount = 0;
		CurrentResourceOwner = saved_owner;
		MemoryContextSwitchTo(saved_mcxt);
		g_shm_attach_failed = true;
		FlushErrorState();
		raw = nullptr;
	}
	PG_END_TRY();

	if (raw == nullptr)
		return nullptr;

	auto *seg = static_cast<YaapJitShmSegment *>(raw);
	if (seg->magic != kShmCacheMagic ||
		seg->format_version != kShmCacheFormatVersion ||
		seg->abi_version != YAAP_JIT_PROVIDER_ABI_VERSION)
	{
		g_shm_attach_failed = true;
		return nullptr;
	}

	if (!g_shm_exit_hook_registered)
	{
		before_shmem_exit(shm_cache_on_proc_exit, (Datum) 0);
		g_shm_exit_hook_registered = true;
	}
	g_shm_seg = seg;
	return seg;
}

static inline bool
slot_ring_bytes_alive(const YaapJitShmSegment *seg, const YaapJitShmSlot &s) noexcept
{
	if (s.state != kSlotReady || s.obj_len == 0 ||
		s.key_len > kMaxSingleKeyBytes || s.obj_len > kMaxSingleObjectBytes)
		return false;
	const uint64_t total_len = static_cast<uint64_t>(s.key_len) + static_cast<uint64_t>(s.obj_len);
	if (total_len == 0 || total_len > kRingCapacityBytes)
		return false;
	const uint64_t end_pos = s.ring_start + total_len;
	if (end_pos > seg->ring_write_pos)
		return false;
	return (seg->ring_write_pos - s.ring_start) <= kRingCapacityBytes;
}

static inline bool
ring_equals(const YaapJitShmSegment *seg,
			uint64_t ring_start,
			const uint8_t *expected,
			uint32_t len) noexcept
{
	if (len == 0)
		return true;
	if (expected == nullptr)
		return false;
	const uint64_t off = ring_start & (kRingCapacityBytes - 1ULL);
	const uint64_t first = kRingCapacityBytes - off;
	if (static_cast<uint64_t>(len) <= first)
		return std::memcmp(seg->ring + off, expected, len) == 0;
	return std::memcmp(seg->ring + off, expected, static_cast<size_t>(first)) == 0 &&
		   std::memcmp(seg->ring, expected + first, static_cast<size_t>(len - first)) == 0;
}

static inline void
copy_from_ring(const YaapJitShmSegment *seg,
			   uint64_t ring_start,
			   uint32_t len,
			   uint8_t *dst) noexcept
{
	const uint64_t off = ring_start & (kRingCapacityBytes - 1ULL);
	const uint64_t first = kRingCapacityBytes - off;
	if (static_cast<uint64_t>(len) <= first)
	{
		std::memcpy(dst, seg->ring + off, len);
	}
	else
	{
		std::memcpy(dst, seg->ring + off, static_cast<size_t>(first));
		std::memcpy(dst + first, seg->ring, static_cast<size_t>(len - first));
	}
}

static inline void
copy_to_ring(YaapJitShmSegment *seg,
			 uint64_t ring_start,
			 const uint8_t *src,
			 uint32_t len) noexcept
{
	if (len == 0)
		return;
	const uint64_t off = ring_start & (kRingCapacityBytes - 1ULL);
	const uint64_t first = kRingCapacityBytes - off;
	if (static_cast<uint64_t>(len) <= first)
	{
		std::memcpy(seg->ring + off, src, len);
	}
	else
	{
		std::memcpy(seg->ring + off, src, static_cast<size_t>(first));
		std::memcpy(seg->ring, src + first, static_cast<size_t>(len - first));
	}
}

static inline uint32_t
base_slot_index(uint64_t key_hash, uint32_t kind_tag) noexcept
{
	uint64_t mixed = key_hash ^ (static_cast<uint64_t>(kind_tag) * 0x9e3779b97f4a7c15ULL);
	mixed ^= (mixed >> 33);
	mixed *= 0xff51afd7ed558ccdULL;
	mixed ^= (mixed >> 33);
	return static_cast<uint32_t>(mixed) & kSlotMask;
}

static void
reset_slot_empty(YaapJitShmSlot &s) noexcept
{
	s.key_hash = 0;
	s.key_fp2 = 0;
	s.ring_start = 0;
	s.key_len = 0;
	s.obj_len = 0;
	s.kind_tag = 0;
	s.compiler_pid = 0;
	s.compile_start_us = 0;
	pg_atomic_write_u64(&s.last_access_seq, 0);
	s.state = kSlotEmpty;
}

static void
abort_single_claim_in_shm(uint64_t key_hash, uint64_t key_fp2, uint32_t kind_tag) noexcept
{
	YaapJitShmSegment *seg = g_shm_seg;
	if (seg == nullptr || MyProc == nullptr)
		return;

	MemoryContext volatile saved_mcxt = CurrentMemoryContext;
	PG_TRY();
	{
		const uint32_t base = base_slot_index(key_hash, kind_tag);
		LWLockAcquire(&seg->lock, LW_EXCLUSIVE);
		for (uint32_t step = 0; step < kMaxProbeSteps; ++step)
		{
			YaapJitShmSlot &s = seg->slots[(base + step) & kSlotMask];
			if (s.state == kSlotCompiling &&
				s.key_hash == key_hash &&
				s.key_fp2 == key_fp2 &&
				s.kind_tag == kind_tag &&
				s.compiler_pid == MyProcPid)
			{
				reset_slot_empty(s);
				break;
			}
		}
		LWLockRelease(&seg->lock);
	}
	PG_CATCH();
	{
		release_seg_lock_if_held(seg);
		MemoryContextSwitchTo(saved_mcxt);
		FlushErrorState();
	}
	PG_END_TRY();
}

static void
record_owned_claim(uint64_t key_hash, uint64_t key_fp2, uint32_t kind_tag) noexcept
{
	for (auto &c : g_owned_claims)
	{
		if (c.active && c.key_hash == key_hash && c.key_fp2 == key_fp2 && c.kind_tag == kind_tag)
			return;
	}
	for (auto &c : g_owned_claims)
	{
		if (!c.active)
		{
			c.key_hash = key_hash;
			c.key_fp2 = key_fp2;
			c.kind_tag = kind_tag;
			c.active = true;
			return;
		}
	}
	/* All tracking slots occupied: actively release slot 0 in SHM rather than leaking it. */
	abort_single_claim_in_shm(g_owned_claims[0].key_hash,
							  g_owned_claims[0].key_fp2,
							  g_owned_claims[0].kind_tag);
	g_owned_claims[0].key_hash = key_hash;
	g_owned_claims[0].key_fp2 = key_fp2;
	g_owned_claims[0].kind_tag = kind_tag;
	g_owned_claims[0].active = true;
}

static void
clear_owned_claim(uint64_t key_hash, uint64_t key_fp2, uint32_t kind_tag) noexcept
{
	for (auto &c : g_owned_claims)
	{
		if (c.active && c.key_hash == key_hash && c.key_fp2 == key_fp2 && c.kind_tag == kind_tag)
			c.active = false;
	}
}

static inline bool
compiler_is_alive_and_fresh(const YaapJitShmSlot &s, TimestampTz now_us) noexcept
{
	if (s.compiler_pid <= 0)
		return false;
	if (s.compiler_pid != MyProcPid && BackendPidGetProc(s.compiler_pid) == nullptr)
		return false;
	if (now_us > s.compile_start_us &&
		(now_us - s.compile_start_us) > kStaleCompileTimeoutUs)
		return false;
	return true;
}

static bool
shm_cache_lookup_impl(uint64_t key_hash,
					  uint32_t kind_tag,
					  const uint8_t *key_bytes,
					  uint32_t key_len,
					  const void **out_bytes,
					  size_t *out_len,
					  void **out_lease)
{
	YaapJitShmSegment *seg = ensure_shm_segment_attached(/*allow_create=*/false);
	if (seg == nullptr || MyProc == nullptr || key_len > kMaxSingleKeyBytes)
		return false;

	const uint64_t key_fp2 = compute_secondary_key_fp(key_hash, kind_tag, key_bytes, key_len);
	const uint32_t base = base_slot_index(key_hash, kind_tag);
	const TimestampTz wait_start_us = GetCurrentTimestamp();
	const TimestampTz wait_deadline_us = wait_start_us + kMaxSingleFlightWaitUs;
	bool counted_wait = false;

	auto try_lease_ready_slot = [&](int32_t slot_idx,
									uint64_t expected_ring_start,
									uint32_t expected_obj_len) -> int {
		/* Allocate lease buffer OUTSIDE seg->lock and publish to *out_lease
		 * immediately so outer PG_CATCH always frees it if LWLockAcquire is
		 * interrupted by ereport(ERROR) / query cancel. */
		uint8_t *buf = static_cast<uint8_t *>(std::malloc(expected_obj_len));
		if (buf == nullptr)
			return -1;
		*out_lease = buf;

		LWLockAcquire(&seg->lock, LW_SHARED);
		YaapJitShmSlot &s = seg->slots[slot_idx];
		if (s.state == kSlotReady &&
			s.key_hash == key_hash &&
			s.key_fp2 == key_fp2 &&
			s.kind_tag == kind_tag &&
			s.ring_start == expected_ring_start &&
			s.key_len == key_len &&
			s.obj_len == expected_obj_len &&
			slot_ring_bytes_alive(seg, s) &&
			ring_equals(seg, expected_ring_start, key_bytes, key_len))
		{
			copy_from_ring(seg,
						   expected_ring_start + static_cast<uint64_t>(key_len),
						   expected_obj_len,
						   buf);
			const uint64_t seq = pg_atomic_fetch_add_u64(&seg->access_clock, 1) + 1;
			pg_atomic_write_u64(&s.last_access_seq, seq);
			pg_atomic_fetch_add_u64(&seg->hits, 1);
			LWLockRelease(&seg->lock);
			*out_bytes = buf;
			*out_len = expected_obj_len;
			return 1;
		}
		LWLockRelease(&seg->lock);
		*out_lease = nullptr;
		std::free(buf);
		return 0;
	};

	for (;;)
	{
		if (QueryCancelPending || ProcDiePending)
			return false;

		/* Fast shared-lock check for READY hit or active single-flight compiler.
		 * Note: aborted compiles reset slots to kSlotEmpty without tombstones, so
		 * always scan the full 16-slot probe window rather than breaking on holes. */
		bool need_exclusive = false;
		bool wait_for_peer = false;
		int32_t hit_idx = -1;
		uint64_t hit_ring_start = 0;
		uint32_t hit_obj_len = 0;

		LWLockAcquire(&seg->lock, LW_SHARED);
		for (uint32_t step = 0; step < kMaxProbeSteps; ++step)
		{
			const uint32_t idx = (base + step) & kSlotMask;
			const YaapJitShmSlot &s = seg->slots[idx];
			if (s.state == kSlotEmpty)
			{
				need_exclusive = true;
				continue;
			}
			if (s.key_hash != key_hash || s.key_fp2 != key_fp2 || s.kind_tag != kind_tag)
				continue;

			if (s.state == kSlotReady)
			{
				if (!slot_ring_bytes_alive(seg, s))
				{
					need_exclusive = true;
					continue;
				}
				/* Byte-exact descriptor verification prevents hash-collision wrong-code hits. */
				if (s.key_len != key_len || !ring_equals(seg, s.ring_start, key_bytes, key_len))
					continue;

				hit_idx = static_cast<int32_t>(idx);
				hit_ring_start = s.ring_start;
				hit_obj_len = s.obj_len;
				break;
			}

			if (s.state == kSlotCompiling && s.compiler_pid != MyProcPid)
			{
				const TimestampTz now_us = GetCurrentTimestamp();
				if (compiler_is_alive_and_fresh(s, now_us))
				{
					if (now_us < wait_deadline_us && !(QueryCancelPending || ProcDiePending))
					{
						wait_for_peer = true;
					}
					else
					{
						/* Waiter timed out or interrupted while original compiler is alive:
						 * fall back to local compile WITHOUT hijacking compiler_pid. */
						pg_atomic_fetch_add_u64(&seg->misses, 1);
						LWLockRelease(&seg->lock);
						return false;
					}
				}
				else
				{
					need_exclusive = true;
				}
				break;
			}

			need_exclusive = true;
			break;
		}
		LWLockRelease(&seg->lock);

		if (hit_idx >= 0)
		{
			const int leased = try_lease_ready_slot(hit_idx, hit_ring_start, hit_obj_len);
			if (leased == 1)
				return true;
			if (leased < 0)
				return false;
			continue;
		}

		if (wait_for_peer)
		{
			if (QueryCancelPending || ProcDiePending)
				return false;
			if (!counted_wait)
			{
				counted_wait = true;
				pg_atomic_fetch_add_u64(&seg->single_flight_waits, 1);
			}
			pg_usleep(kWaitPollSleepUs);
			continue;
		}

		need_exclusive = true;
		if (need_exclusive)
		{
			LWLockAcquire(&seg->lock, LW_EXCLUSIVE);
			const TimestampTz now_us = GetCurrentTimestamp();
			int32_t target_idx = -1;
			int32_t first_free_or_dead_idx = -1;
			int32_t lru_idx = static_cast<int32_t>(base);
			uint64_t lru_seq = UINT64_MAX;
			bool retry_wait = false;
			int32_t race_hit_idx = -1;
			uint64_t race_ring_start = 0;
			uint32_t race_obj_len = 0;

			for (uint32_t step = 0; step < kMaxProbeSteps; ++step)
			{
				const uint32_t idx = (base + step) & kSlotMask;
				YaapJitShmSlot &s = seg->slots[idx];

				if (s.state != kSlotEmpty &&
					s.key_hash == key_hash &&
					s.key_fp2 == key_fp2 &&
					s.kind_tag == kind_tag)
				{
					if (s.state == kSlotReady && slot_ring_bytes_alive(seg, s))
					{
						if (s.key_len != key_len || !ring_equals(seg, s.ring_start, key_bytes, key_len))
							goto check_eviction_candidate;
						race_hit_idx = static_cast<int32_t>(idx);
						race_ring_start = s.ring_start;
						race_obj_len = s.obj_len;
						break;
					}
					if (s.state == kSlotCompiling && s.compiler_pid != MyProcPid &&
						compiler_is_alive_and_fresh(s, now_us))
					{
						if (now_us < wait_deadline_us && !(QueryCancelPending || ProcDiePending))
						{
							if (!counted_wait)
							{
								counted_wait = true;
								pg_atomic_fetch_add_u64(&seg->single_flight_waits, 1);
							}
							retry_wait = true;
						}
						else
						{
							pg_atomic_fetch_add_u64(&seg->misses, 1);
						}
						LWLockRelease(&seg->lock);
						if (retry_wait)
							break;
						return false;
					}
					target_idx = static_cast<int32_t>(idx);
					break;
				}

			check_eviction_candidate:
				if (first_free_or_dead_idx < 0)
				{
					if (s.state == kSlotEmpty ||
						(s.state == kSlotReady && !slot_ring_bytes_alive(seg, s)) ||
						(s.state == kSlotCompiling && !compiler_is_alive_and_fresh(s, now_us)))
					{
						first_free_or_dead_idx = static_cast<int32_t>(idx);
					}
				}
				if (s.state != kSlotCompiling)
				{
					const uint64_t seq = pg_atomic_read_u64(&s.last_access_seq);
					if (seq < lru_seq)
					{
						lru_seq = seq;
						lru_idx = static_cast<int32_t>(idx);
					}
				}
			}

			if (race_hit_idx >= 0)
			{
				LWLockRelease(&seg->lock);
				const int leased = try_lease_ready_slot(race_hit_idx, race_ring_start, race_obj_len);
				if (leased == 1)
					return true;
				if (leased < 0)
					return false;
				continue;
			}

			if (retry_wait)
			{
				if (QueryCancelPending || ProcDiePending)
					return false;
				pg_usleep(kWaitPollSleepUs);
				continue;
			}

			if (target_idx < 0)
				target_idx = (first_free_or_dead_idx >= 0) ? first_free_or_dead_idx : lru_idx;

			YaapJitShmSlot &claim = seg->slots[target_idx];
			if (claim.state == kSlotCompiling &&
				claim.compiler_pid != MyProcPid &&
				compiler_is_alive_and_fresh(claim, now_us))
			{
				/* All 16 probe slots are actively compiling on live peers: fall back locally. */
				pg_atomic_fetch_add_u64(&seg->misses, 1);
				LWLockRelease(&seg->lock);
				return false;
			}

			claim.key_hash = key_hash;
			claim.key_fp2 = key_fp2;
			claim.ring_start = 0;
			claim.key_len = 0;
			claim.obj_len = 0;
			claim.kind_tag = kind_tag;
			claim.compiler_pid = MyProcPid;
			claim.compile_start_us = now_us;
			const uint64_t seq = pg_atomic_fetch_add_u64(&seg->access_clock, 1) + 1;
			pg_atomic_write_u64(&claim.last_access_seq, seq);
			claim.state = kSlotCompiling;
			pg_atomic_fetch_add_u64(&seg->misses, 1);
			LWLockRelease(&seg->lock);

			record_owned_claim(key_hash, key_fp2, kind_tag);
			return false;
		}
	}
}

/*
 * Note: All callbacks below are invoked across C++ / std::lock_guard frames in
 * yaap_llvmjit.dylib. Never allow a PostgreSQL siglongjmp (ereport/ERROR) to
 * unwind out of these callbacks, and never release caller-held LWLocks.
 */
static bool
shm_cache_lookup_cb(void * /*user_ctx*/,
					uint64_t key_hash,
					uint32_t kind_tag,
					const void *key_data,
					size_t key_len,
					const void **out_bytes,
					size_t *out_len,
					void **out_lease)
{
	*out_bytes = nullptr;
	*out_len = 0;
	*out_lease = nullptr;
	if (key_len > kMaxSingleKeyBytes)
		return false;

	volatile bool hit = false;
	MemoryContext volatile saved_mcxt = CurrentMemoryContext;
	PG_TRY();
	{
		hit = shm_cache_lookup_impl(key_hash,
									kind_tag,
									static_cast<const uint8_t *>(key_data),
									static_cast<uint32_t>(key_len),
									out_bytes,
									out_len,
									out_lease);
	}
	PG_CATCH();
	{
		release_seg_lock_if_held(g_shm_seg);
		MemoryContextSwitchTo(saved_mcxt);
		FlushErrorState();
		if (*out_lease != nullptr)
			std::free(*out_lease);
		*out_bytes = nullptr;
		*out_len = 0;
		*out_lease = nullptr;
		hit = false;
	}
	PG_END_TRY();
	return hit;
}

static void
shm_cache_release_cb(void * /*user_ctx*/, void *lease)
{
	if (lease != nullptr)
		std::free(lease);
}

static void
shm_cache_store_cb(void * /*user_ctx*/,
				   uint64_t key_hash,
				   uint32_t kind_tag,
				   const void *key_data,
				   size_t key_len,
				   const void *bytes,
				   size_t len)
{
	const volatile uint64_t key_fp2 = compute_secondary_key_fp(key_hash, kind_tag, key_data, key_len);
	clear_owned_claim(key_hash, key_fp2, kind_tag);
	if (bytes == nullptr || len == 0 || len > kMaxSingleObjectBytes || key_len > kMaxSingleKeyBytes)
	{
		abort_single_claim_in_shm(key_hash, key_fp2, kind_tag);
		return;
	}

	YaapJitShmSegment *seg = ensure_shm_segment_attached(/*allow_create=*/false);
	if (seg == nullptr || MyProc == nullptr)
		return;

	MemoryContext volatile saved_mcxt = CurrentMemoryContext;
	PG_TRY();
	{
		const auto *key_bytes = static_cast<const uint8_t *>(key_data);
		const uint32_t ukey_len = static_cast<uint32_t>(key_len);
		const uint32_t uobj_len = static_cast<uint32_t>(len);
		const uint32_t base = base_slot_index(key_hash, kind_tag);
		const TimestampTz now_us = GetCurrentTimestamp();

		LWLockAcquire(&seg->lock, LW_EXCLUSIVE);
		int32_t target_idx = -1;
		int32_t first_free_idx = -1;
		int32_t lru_idx = static_cast<int32_t>(base);
		uint64_t lru_seq = UINT64_MAX;
		bool already_ready = false;

		for (uint32_t step = 0; step < kMaxProbeSteps; ++step)
		{
			const uint32_t idx = (base + step) & kSlotMask;
			YaapJitShmSlot &s = seg->slots[idx];
			if (s.state != kSlotEmpty &&
				s.key_hash == key_hash &&
				s.key_fp2 == key_fp2 &&
				s.kind_tag == kind_tag)
			{
				if (s.state == kSlotReady && slot_ring_bytes_alive(seg, s))
				{
					if (s.key_len != ukey_len || !ring_equals(seg, s.ring_start, key_bytes, ukey_len))
						goto store_evict_check;
					already_ready = true;
				}
				target_idx = static_cast<int32_t>(idx);
				break;
			}

		store_evict_check:
			if (first_free_idx < 0 &&
				(s.state == kSlotEmpty ||
				 (s.state == kSlotReady && !slot_ring_bytes_alive(seg, s)) ||
				 (s.state == kSlotCompiling && !compiler_is_alive_and_fresh(s, now_us))))
			{
				first_free_idx = static_cast<int32_t>(idx);
			}
			if (s.state != kSlotCompiling)
			{
				const uint64_t seq = pg_atomic_read_u64(&s.last_access_seq);
				if (seq < lru_seq)
				{
					lru_seq = seq;
					lru_idx = static_cast<int32_t>(idx);
				}
			}
		}

		if (!already_ready)
		{
			if (target_idx < 0)
				target_idx = (first_free_idx >= 0) ? first_free_idx : lru_idx;

			YaapJitShmSlot &dst = seg->slots[target_idx];
			if (!(dst.state == kSlotCompiling &&
				  dst.compiler_pid != MyProcPid &&
				  compiler_is_alive_and_fresh(dst, now_us)))
			{
				const uint64_t start_pos = seg->ring_write_pos;
				copy_to_ring(seg, start_pos, key_bytes, ukey_len);
				copy_to_ring(seg,
							 start_pos + static_cast<uint64_t>(ukey_len),
							 static_cast<const uint8_t *>(bytes),
							 uobj_len);
				seg->ring_write_pos =
					start_pos + static_cast<uint64_t>(ukey_len) + static_cast<uint64_t>(uobj_len);

				dst.key_hash = key_hash;
				dst.key_fp2 = key_fp2;
				dst.ring_start = start_pos;
				dst.key_len = ukey_len;
				dst.obj_len = uobj_len;
				dst.kind_tag = kind_tag;
				dst.compiler_pid = 0;
				dst.compile_start_us = 0;
				const uint64_t seq = pg_atomic_fetch_add_u64(&seg->access_clock, 1) + 1;
				pg_atomic_write_u64(&dst.last_access_seq, seq);
				dst.state = kSlotReady;
				pg_atomic_fetch_add_u64(&seg->stores, 1);
			}
		}
		LWLockRelease(&seg->lock);
	}
	PG_CATCH();
	{
		release_seg_lock_if_held(seg);
		MemoryContextSwitchTo(saved_mcxt);
		FlushErrorState();
	}
	PG_END_TRY();
}

static void
shm_cache_abort_cb(void * /*user_ctx*/,
				   uint64_t key_hash,
				   uint32_t kind_tag,
				   const void *key_data,
				   size_t key_len)
{
	const uint64_t key_fp2 = compute_secondary_key_fp(key_hash, kind_tag, key_data, key_len);
	clear_owned_claim(key_hash, key_fp2, kind_tag);
	abort_single_claim_in_shm(key_hash, key_fp2, kind_tag);
}

static const YaapJitObjCacheCallbacks kShmCacheCallbacks = {
	nullptr,
	shm_cache_lookup_cb,
	shm_cache_store_cb,
	shm_cache_release_cb,
	shm_cache_abort_cb
};

}  // namespace

void
pg_yaap_jit_shm_cache_preattach() noexcept
{
	(void) ensure_shm_segment_attached(/*allow_create=*/true);
}

const YaapJitObjCacheCallbacks *
pg_yaap_jit_shm_cache_callbacks() noexcept
{
	return &kShmCacheCallbacks;
}

void
pg_yaap_jit_shm_cache_abort_owned_claims() noexcept
{
	bool any_active = false;
	for (const auto &c : g_owned_claims)
	{
		if (c.active)
		{
			any_active = true;
			break;
		}
	}
	if (!any_active)
		return;

	YaapJitShmSegment *seg = g_shm_seg;
	if (seg != nullptr && MyProc != nullptr)
	{
		MemoryContext volatile saved_mcxt = CurrentMemoryContext;
		PG_TRY();
		{
			LWLockAcquire(&seg->lock, LW_EXCLUSIVE);
			for (auto &c : g_owned_claims)
			{
				if (!c.active)
					continue;
				const uint32_t base = base_slot_index(c.key_hash, c.kind_tag);
				for (uint32_t step = 0; step < kMaxProbeSteps; ++step)
				{
					YaapJitShmSlot &s = seg->slots[(base + step) & kSlotMask];
					if (s.state == kSlotCompiling &&
						s.key_hash == c.key_hash &&
						s.key_fp2 == c.key_fp2 &&
						s.kind_tag == c.kind_tag &&
						s.compiler_pid == MyProcPid)
					{
						reset_slot_empty(s);
						break;
					}
				}
				c.active = false;
			}
			LWLockRelease(&seg->lock);
		}
		PG_CATCH();
		{
			release_seg_lock_if_held(seg);
			MemoryContextSwitchTo(saved_mcxt);
			FlushErrorState();
			for (auto &c : g_owned_claims)
				c.active = false;
		}
		PG_END_TRY();
	}
	else
	{
		for (auto &c : g_owned_claims)
			c.active = false;
	}
}

bool
pg_yaap_jit_shm_cache_get_stats(YaapJitShmCacheStats *out_stats) noexcept
{
	if (out_stats == nullptr)
		return false;
	YaapJitShmSegment *seg = ensure_shm_segment_attached(/*allow_create=*/true);
	if (seg == nullptr || MyProc == nullptr)
		return false;

	volatile bool ok = false;
	MemoryContext volatile saved_mcxt = CurrentMemoryContext;
	PG_TRY();
	{
		LWLockAcquire(&seg->lock, LW_SHARED);
		out_stats->hits = pg_atomic_read_u64(&seg->hits);
		out_stats->misses = pg_atomic_read_u64(&seg->misses);
		out_stats->stores = pg_atomic_read_u64(&seg->stores);
		out_stats->single_flight_waits = pg_atomic_read_u64(&seg->single_flight_waits);
		out_stats->ring_bytes_written = seg->ring_write_pos;
		LWLockRelease(&seg->lock);
		ok = true;
	}
	PG_CATCH();
	{
		release_seg_lock_if_held(seg);
		MemoryContextSwitchTo(saved_mcxt);
		FlushErrorState();
		ok = false;
	}
	PG_END_TRY();
	return ok;
}

}  // namespace pg_yaap
