#include "buffer_manager/yaap_shared_segment_arena.hpp"

#include "common/exec_error.hpp"
#include "common/trace_probe.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <utility>

namespace pg_yaap {
namespace buffer {

namespace {

static constexpr uint32_t kSegmentIndexRootEntries = 1024;
static constexpr uint32_t kSegmentIndexLeafEntries = 4096;

static constexpr uint32_t kSegmentSpillMagic = 0x59415350; /* YASP */

template <typename BodyFn, typename CleanupFn>
inline void
RunWithErrorCleanup(BodyFn &&body, CleanupFn &&on_error_cleanup)
{
	try
	{
		body();
	}
	catch (...)
	{
		try
		{
			on_error_cleanup();
		}
		catch (...)
		{
		}
		throw;
	}
}

static uint64_t
SegmentChecksum(const void *data, uint32_t bytes) noexcept
{
	const auto *p = static_cast<const unsigned char *>(data);
	constexpr uint64_t kP1 = UINT64_C(0x9E3779B185EBCA87);
	constexpr uint64_t kP2 = UINT64_C(0xC2B2AE3D27D4EB4F);
	constexpr uint64_t kP3 = UINT64_C(0x165667B19E3779F9);
	constexpr uint64_t kP4 = UINT64_C(0x85EBCA77C2B2AE63);
	uint64_t h0 = UINT64_C(0x517CC1B727220A95) ^ bytes;
	uint64_t h1 = UINT64_C(0x94D049BB133111EB) ^ (static_cast<uint64_t>(bytes) * kP1);
	uint64_t h2 = UINT64_C(0xBF58476D1CE4E5B9);
	uint64_t h3 = UINT64_C(0x369DEA0F31A53F85);
	uint32_t i = 0;
	for (; i + 32u <= bytes; i += 32u)
	{
		uint64_t v0, v1, v2, v3;
		std::memcpy(&v0, p + i, sizeof(v0));
		std::memcpy(&v1, p + i + 8, sizeof(v1));
		std::memcpy(&v2, p + i + 16, sizeof(v2));
		std::memcpy(&v3, p + i + 24, sizeof(v3));
		h0 = (h0 ^ (v0 * kP2)) * kP1;
		h1 = (h1 ^ (v1 * kP3)) * kP2;
		h2 = (h2 ^ (v2 * kP4)) * kP3;
		h3 = (h3 ^ (v3 * kP1)) * kP4;
	}
	uint64_t h = (h0 ^ (h1 >> 13) ^ (h2 << 7) ^ (h3 >> 17)) * kP1;
	for (; i + 8u <= bytes; i += 8u)
	{
		uint64_t v;
		std::memcpy(&v, p + i, sizeof(v));
		h = (h ^ (v * kP2)) * kP1;
	}
	for (; i < bytes; ++i)
		h = (h ^ p[i]) * UINT64_C(1099511628211);
	h ^= h >> 33;
	h *= UINT64_C(0xFF51AFD7ED558CCD);
	h ^= h >> 33;
	h *= UINT64_C(0xC4CEB9FE1A85EC53);
	h ^= h >> 33;
	return h;
}

static YaapSharedSegmentDesc *
ResolveDesc(YaapShmemArea *dsa, YaapShmemPtr dp)
{
	return dsa == nullptr || !ShmemPtrIsValid(dp) ? nullptr :
		static_cast<YaapSharedSegmentDesc *>(YaapShmemGetAddress(dsa, dp));
}

static uint64_t
SegmentAllocationBytes(uint32_t payload_capacity)
{
	return sizeof(YaapSharedSegmentDesc) + static_cast<uint64_t>(payload_capacity);
}

static YaapSegmentHandle
HandleFor(const YaapSharedSegmentDesc *segment)
{
	return YaapSegmentHandle{segment->arena_id, segment->segment_id, segment->generation};
}

static uint64_t
EvictAcrossRegisteredArenas(YaapShmemArea *dsa,
                            YaapBufferSharedState *state,
                            YaapShmemPtr own_arena_dp,
                            uint64_t bytes)
{
	YaapSpillFileSet *spill_fileset = YaapBufferLookupLocalSpillFileSet(state);
	YaapMemoryContext spill_mcxt = spill_fileset != nullptr ? YaapCurrentMemoryContext() : nullptr;
	uint64_t freed = 0;
	if (ShmemPtrIsValid(own_arena_dp))
	{
		freed += YaapSharedSegmentArenaEvictPublished(
			dsa, state, own_arena_dp, spill_fileset, spill_mcxt, bytes);
	}
	if (freed < bytes && state != nullptr)
	{
		const YaapShmemPtr siblings[2] = {state->large_arena_dp, state->small_arena_dp};
		for (YaapShmemPtr sib_dp : siblings)
		{
			if (freed >= bytes)
				break;
			if (!ShmemPtrIsValid(sib_dp) || sib_dp == own_arena_dp)
				continue;
			freed += YaapSharedSegmentArenaEvictPublished(
				dsa, state, sib_dp, spill_fileset, spill_mcxt, bytes - freed);
		}
	}
	return freed;
}

static YaapShmemPtr
AllocSegmentPayloadWithEvict(YaapShmemArea *dsa,
                             YaapBufferSharedState *state,
                             YaapShmemPtr arena_dp,
                             uint32_t payload_capacity,
                             bool zero_payload)
{
	const uint32_t base_flags = zero_payload ? kShmemAllocZero : 0u;
	YaapShmemPtr dp = YaapShmemAlloc(dsa, payload_capacity, base_flags | kShmemAllocNoOom);
	if (!ShmemPtrIsValid(dp))
	{
		(void) EvictAcrossRegisteredArenas(
			dsa, state, arena_dp,
			std::max<uint64_t>(payload_capacity, 8u * 1024u * 1024u));
		dp = YaapShmemAlloc(dsa, payload_capacity, base_flags);
	}
	return dp;
}

static YaapSharedSegmentDesc *
AllocateNew(YaapShmemArea *dsa, YaapBufferSharedState *state,
            YaapSharedSegmentArena *arena, YaapShmemPtr arena_dp,
            uint32_t owner_worker, uint64_t owner_tag, bool already_charged,
            bool zero_payload, uint32_t payload_capacity)
{
	const uint64_t bytes = SegmentAllocationBytes(payload_capacity);
	if (!already_charged)
	{
		if (!YaapBufferTryChargeExternalBytes(state, bytes))
		{
			(void) EvictAcrossRegisteredArenas(dsa, state, arena_dp, bytes);
			char purpose[64];
			std::snprintf(purpose, sizeof(purpose), "shared-segment arena=%u",
			              arena->arena_id);
			YaapBufferChargeExternalBytes(state, bytes, purpose);
		}
	}
	YaapShmemPtr desc_dp = kInvalidShmemPtr;
	YaapShmemPtr payload_dp = kInvalidShmemPtr;
	RunWithErrorCleanup(
		[&]() {
			desc_dp = YaapShmemAllocZero(dsa, sizeof(YaapSharedSegmentDesc));
			payload_dp = AllocSegmentPayloadWithEvict(
				dsa, state, arena_dp, payload_capacity, zero_payload);
			auto *segment = ResolveDesc(dsa, desc_dp);
			if (segment == nullptr || !ShmemPtrIsValid(payload_dp))
				YaapThrowInternalError("pg_yaap: shared segment allocation failed");
			segment->arena_id = arena->arena_id;
			segment->generation = 1;
			segment->owner_worker = owner_worker;
			segment->owner_tag = owner_tag;
			segment->capacity = payload_capacity;
			segment->used = 0;
			segment->payload_dp = payload_dp;
			segment->self_dp = desc_dp;
			segment->next_dp = kInvalidShmemPtr;
			segment->chain_next_dp = kInvalidShmemPtr;
			segment->free_next_dp = kInvalidShmemPtr;
			YaapAtomicInit(&segment->state,
			               static_cast<uint32_t>(YaapSharedSegmentState::FREE));
			YaapAtomicInit(&segment->readers, 0);
			for (;;)
			{
				YaapSpinLockAcquire(&arena->mutex);
				const uint32_t id = arena->next_segment_id;
				const uint32_t root_slot = id / kSegmentIndexLeafEntries;
				const uint32_t leaf_slot = id % kSegmentIndexLeafEntries;
				if (root_slot >= kSegmentIndexRootEntries)
				{
					YaapSpinLockRelease(&arena->mutex);
					YaapThrowInternalError("pg_yaap: shared segment index id space exhausted");
				}
				auto *root = static_cast<YaapShmemPtr *>(
					YaapShmemGetAddress(dsa, arena->segment_index_root_dp));
				YaapShmemPtr leaf_dp = root[root_slot];
				if (ShmemPtrIsValid(leaf_dp))
				{
					auto *leaf = static_cast<YaapShmemPtr *>(YaapShmemGetAddress(dsa, leaf_dp));
					if (leaf == nullptr)
					{
						YaapSpinLockRelease(&arena->mutex);
						YaapThrowInternalError("pg_yaap: shared segment index page is unavailable");
					}
					segment->segment_id = id;
					++arena->next_segment_id;
					leaf[leaf_slot] = desc_dp;
					if (ShmemPtrIsValid(arena->last_segment_dp))
					{
						auto *last = ResolveDesc(dsa, arena->last_segment_dp);
						last->next_dp = desc_dp;
					}
					else
						arena->first_segment_dp = desc_dp;
					arena->last_segment_dp = desc_dp;
					++arena->segment_count;
					YaapSpinLockRelease(&arena->mutex);
					break;
				}
				YaapSpinLockRelease(&arena->mutex);

				const size_t leaf_bytes =
					static_cast<size_t>(kSegmentIndexLeafEntries) * sizeof(YaapShmemPtr);
				YaapBufferChargeExternalBytes(state, leaf_bytes, "shared-segment-index-page");
				YaapShmemPtr candidate_dp = kInvalidShmemPtr;
				RunWithErrorCleanup(
					[&]() {
						candidate_dp = YaapShmemAllocZero(dsa, leaf_bytes);
					},
					[&]() {
						YaapBufferReleaseExternalBytes(state, leaf_bytes);
					});

				YaapSpinLockAcquire(&arena->mutex);
				root = static_cast<YaapShmemPtr *>(
					YaapShmemGetAddress(dsa, arena->segment_index_root_dp));
				if (!ShmemPtrIsValid(root[root_slot]))
				{
					root[root_slot] = candidate_dp;
					candidate_dp = kInvalidShmemPtr;
					arena->segment_index_bytes += leaf_bytes;
				}
				YaapSpinLockRelease(&arena->mutex);
				if (ShmemPtrIsValid(candidate_dp))
				{
					YaapShmemFree(dsa, candidate_dp);
					YaapBufferReleaseExternalBytes(state, leaf_bytes);
				}
			}
		},
		[&]() {
			if (ShmemPtrIsValid(payload_dp))
				YaapShmemFree(dsa, payload_dp);
			if (ShmemPtrIsValid(desc_dp))
				YaapShmemFree(dsa, desc_dp);
			if (!already_charged)
				YaapBufferReleaseExternalBytes(state, bytes);
		});
	return ResolveDesc(dsa, desc_dp);
}

}  /* namespace */

bool
YaapSharedSegmentSpill(YaapShmemArea *dsa, YaapBufferSharedState *buffer_state,
                       const YaapSegmentHandle &handle, YaapShmemPtr arena_dp,
                       YaapSpillStore *store,
                       YaapSpillExtent *extent)
{
	if (buffer_state == nullptr || extent == nullptr)
		return false;
	auto *segment = YaapSharedSegmentResolve(dsa, arena_dp, handle);
	if (segment == nullptr || YaapAtomicRead(&segment->state) !=
		static_cast<uint32_t>(YaapSharedSegmentState::PUBLISHED))
		return false;
	if (YaapAtomicRead(&segment->readers) != 0)
		return false;
	uint32_t expected = static_cast<uint32_t>(YaapSharedSegmentState::PUBLISHED);
	if (!YaapAtomicCompareExchange(&segment->state, &expected,
	                               static_cast<uint32_t>(YaapSharedSegmentState::SPILLING)))
		return false;
	if (YaapAtomicReadMembarrier(&segment->readers) != 0)
	{
		YaapAtomicWriteMembarrier(&segment->state,
		                          static_cast<uint32_t>(YaapSharedSegmentState::PUBLISHED));
		return false;
	}
	const void *payload = YaapShmemGetAddress(dsa, segment->payload_dp);
	if (payload == nullptr)
	{
		YaapAtomicWriteMembarrier(&segment->state,
		                          static_cast<uint32_t>(YaapSharedSegmentState::PUBLISHED));
		return false;
	}
	YaapSegmentSpillImageHeader header{
		kSegmentSpillMagic, 1, 0, handle.arena_id, handle.segment_id,
		handle.generation, segment->used, SegmentChecksum(payload, segment->used)};
	const YaapSpillExtent previous_extent = segment->spill_extent;
	const bool has_shared_backing = previous_extent.file_name[0] != '\0';
	if (!has_shared_backing && store == nullptr)
	{
		YaapAtomicWrite(&segment->state,
		                static_cast<uint32_t>(YaapSharedSegmentState::PUBLISHED));
		return false;
	}
	if (has_shared_backing)
		*extent = previous_extent;
	else
	{
		uint32_t spill_sequence = ++segment->spill_sequence;
		if (spill_sequence == 0)
			spill_sequence = ++segment->spill_sequence;
		(void) spill_sequence;
	}
	RunWithErrorCleanup(
		[&]() {
			if (!has_shared_backing)
			{
				store->WriteBlock(&header, sizeof(header), payload, segment->used, extent);
				segment->spill_extent = *extent;
			}
			YaapShmemFree(dsa, segment->payload_dp);
			segment->payload_dp = kInvalidShmemPtr;
			YaapBufferReleaseExternalBytes(buffer_state, segment->capacity);
			if (!has_shared_backing)
				YaapBufferRecordSpillBytes(buffer_state, extent->bytes);
			YaapAtomicWriteMembarrier(&segment->state,
			                          static_cast<uint32_t>(YaapSharedSegmentState::SPILLED));
		},
		[&]() {
			YaapAtomicWrite(&segment->state,
			                static_cast<uint32_t>(YaapSharedSegmentState::PUBLISHED));
		});
	return true;
}

bool
YaapSharedSegmentReload(YaapShmemArea *dsa, YaapBufferSharedState *buffer_state,
                        const YaapSegmentHandle &handle, YaapShmemPtr arena_dp,
                        YaapSpillStore *store,
                        const YaapSpillExtent &extent,
                        YaapSharedSegmentReadLease *lease)
{
	if (buffer_state == nullptr || store == nullptr)
		return false;
	auto *segment = YaapSharedSegmentResolve(dsa, arena_dp, handle);
	if (segment == nullptr)
		return false;
	const uint32_t state = YaapAtomicRead(&segment->state);
	bool allocated = false;
	bool charged = false;
	if (state != static_cast<uint32_t>(YaapSharedSegmentState::SPILLED))
		return false;
	uint32_t expected = state;
	if (!YaapAtomicCompareExchange(&segment->state, &expected,
	                               static_cast<uint32_t>(YaapSharedSegmentState::RELOADING)))
		return false;
	allocated = true;
	if (segment->spill_extent.fileno != extent.fileno ||
	    segment->spill_extent.offset != extent.offset ||
	    segment->spill_extent.bytes != extent.bytes ||
	    std::strcmp(segment->spill_extent.file_name, extent.file_name) != 0)
	{
		YaapAtomicWrite(&segment->state,
		                static_cast<uint32_t>(YaapSharedSegmentState::SPILLED));
		return false;
	}
	pipeline::YaapTraceWaitScope reload_wait = pipeline::YaapTraceWaitBegin(
		pipeline::YaapTraceCategory::MEMORY,
		pipeline::YaapTraceWaitKind::SEGMENT_RELOAD,
		extent.bytes);
	bool reload_ok = true;
	RunWithErrorCleanup(
		[&]() {
			if (allocated)
			{
				if (!YaapBufferTryChargeExternalBytes(buffer_state, segment->capacity))
				{
					YaapAtomicWrite(&segment->state,
					                static_cast<uint32_t>(YaapSharedSegmentState::SPILLED));
					reload_ok = false;
				}
				else
				{
					charged = true;
					segment->payload_dp = YaapShmemAlloc(
						dsa, segment->capacity, kShmemAllocZero | kShmemAllocNoOom);
					if (!ShmemPtrIsValid(segment->payload_dp))
					{
						YaapBufferReleaseExternalBytes(buffer_state, segment->capacity);
						charged = false;
						YaapAtomicWrite(&segment->state,
						                static_cast<uint32_t>(YaapSharedSegmentState::SPILLED));
						reload_ok = false;
					}
				}
			}
			if (reload_ok)
			{
				void *payload = YaapShmemGetAddress(dsa, segment->payload_dp);
				if (payload == nullptr)
					YaapThrowInternalError("pg_yaap: shared segment reload payload is missing");
				YaapSegmentSpillImageHeader header{};
				if (extent.bytes < sizeof(header) || extent.bytes - sizeof(header) > segment->capacity)
					YaapThrowInternalError("pg_yaap: shared segment spill extent is oversized");
				store->ReadBlock(extent, &header, sizeof(header), payload,
				                 static_cast<uint32_t>(extent.bytes - sizeof(header)));
				const uint64_t actual_checksum = header.payload_bytes <= segment->capacity
					? SegmentChecksum(payload, header.payload_bytes) : 0;
				if (header.magic != kSegmentSpillMagic || header.version != 1 ||
				    header.arena_id != handle.arena_id || header.segment_id != handle.segment_id ||
				    header.generation != handle.generation || header.payload_bytes > segment->capacity ||
				    header.payload_bytes != extent.bytes - sizeof(header) ||
				    header.checksum != actual_checksum)
					YaapThrowInternalError(
						"pg_yaap: invalid shared segment spill image handle=(%u,%u,%u) header=(magic=%u version=%u arena=%u segment=%u generation=%u payload=%u checksum=%llu actual_checksum=%llu) extent=(file=%s offset=%llu bytes=%llu) segment_capacity=%u",
						handle.arena_id, handle.segment_id, handle.generation,
						header.magic, header.version, header.arena_id,
						header.segment_id, header.generation,
						header.payload_bytes,
						static_cast<unsigned long long>(header.checksum),
						static_cast<unsigned long long>(actual_checksum),
						extent.file_name,
						static_cast<unsigned long long>(extent.offset),
						static_cast<unsigned long long>(extent.bytes),
						segment->capacity);
				segment->used = header.payload_bytes;
				if (lease != nullptr)
				{
					if (YaapAtomicRead(&segment->readers) != 0)
						YaapThrowInternalError("pg_yaap: spilled segment reload found existing readers");
					YaapAtomicWrite(&segment->readers, 1);
					lease->handle = handle;
					lease->data = payload;
					lease->used = segment->used;
				}
				YaapAtomicWriteMembarrier(&segment->state,
				                          static_cast<uint32_t>(YaapSharedSegmentState::PUBLISHED));
			}
		},
		[&]() {
			if (allocated && ShmemPtrIsValid(segment->payload_dp))
			{
				YaapShmemFree(dsa, segment->payload_dp);
				segment->payload_dp = kInvalidShmemPtr;
			}
			if (charged)
				YaapBufferReleaseExternalBytes(buffer_state, segment->capacity);
			YaapAtomicWrite(&segment->state,
			                static_cast<uint32_t>(YaapSharedSegmentState::SPILLED));
		});
	pipeline::YaapTraceWaitEnd(&reload_wait);
	return reload_ok;
}

bool
YaapSharedSegmentGetSpillExtent(YaapShmemArea *dsa, const YaapSegmentHandle &handle,
                                YaapShmemPtr arena_dp, YaapSpillExtent *extent)
{
	if (extent == nullptr)
		return false;
	auto *segment = YaapSharedSegmentResolve(dsa, arena_dp, handle);
	if (segment == nullptr || YaapAtomicReadMembarrier(&segment->state) !=
		static_cast<uint32_t>(YaapSharedSegmentState::SPILLED))
		return false;
	*extent = segment->spill_extent;
	return true;
}

YaapShmemPtr
YaapSharedSegmentArenaCreate(YaapShmemArea *dsa, YaapBufferSharedState *state,
                             uint32_t arena_id, uint32_t segment_size)
{
	if (dsa == nullptr || state == nullptr || arena_id == 0 || segment_size == 0)
		YaapThrowInternalError("pg_yaap: invalid shared segment arena parameters");
	YaapBufferChargeExternalBytes(state, sizeof(YaapSharedSegmentArena), "segment-arena-metadata");
	YaapShmemPtr arena_dp = kInvalidShmemPtr;
	RunWithErrorCleanup(
		[&]() {
			arena_dp = YaapShmemAllocZero(dsa, sizeof(YaapSharedSegmentArena));
		},
		[&]() {
			YaapBufferReleaseExternalBytes(state, sizeof(YaapSharedSegmentArena));
		});
	auto *arena = static_cast<YaapSharedSegmentArena *>(YaapShmemGetAddress(dsa, arena_dp));
	if (arena == nullptr)
	{
		YaapBufferReleaseExternalBytes(state, sizeof(YaapSharedSegmentArena));
		YaapThrowInternalError("pg_yaap: shared segment arena metadata allocation failed");
	}
	arena->arena_id = arena_id;
	YaapSpinLockInit(&arena->mutex);
	arena->segment_size = segment_size;
	const size_t index_bytes =
		static_cast<size_t>(kSegmentIndexRootEntries) * sizeof(YaapShmemPtr);
	YaapBufferChargeExternalBytes(state, index_bytes, "shared-segment-index-root");
	YaapShmemPtr index_dp = kInvalidShmemPtr;
	RunWithErrorCleanup(
		[&]() {
			index_dp = YaapShmemAllocZero(dsa, index_bytes);
		},
		[&]() {
			YaapBufferReleaseExternalBytes(state, index_bytes);
			YaapShmemFree(dsa, arena_dp);
			YaapBufferReleaseExternalBytes(state, sizeof(YaapSharedSegmentArena));
		});
	arena->segment_index_root_dp = index_dp;
	arena->segment_index_bytes = 0;
	arena->segment_count = 0;
	arena->free_segment_count = 0;
	YaapAtomicInit(&arena->free_payload_count, 0);
	arena->next_segment_id = 0;
	arena->self_dp = arena_dp;
	arena->first_segment_dp = kInvalidShmemPtr;
	arena->last_segment_dp = kInvalidShmemPtr;
	arena->eviction_cursor_dp = kInvalidShmemPtr;
	arena->free_segment_dp = kInvalidShmemPtr;
	arena->free_payload_segment_dp = kInvalidShmemPtr;
	return arena_dp;
}

YaapSharedSegmentArena *
YaapSharedSegmentArenaResolve(YaapShmemArea *dsa, YaapShmemPtr arena_dp)
{
	return dsa == nullptr || !ShmemPtrIsValid(arena_dp) ? nullptr :
		static_cast<YaapSharedSegmentArena *>(YaapShmemGetAddress(dsa, arena_dp));
}

YaapSharedSegmentDesc *
YaapSharedSegmentResolve(YaapShmemArea *dsa, YaapShmemPtr arena_dp,
                         const YaapSegmentHandle &handle)
{
	auto *arena = YaapSharedSegmentArenaResolve(dsa, arena_dp);
	if (arena == nullptr || handle.arena_id != arena->arena_id || !handle.IsValid())
		return nullptr;
	const uint32_t root_slot = handle.segment_id / kSegmentIndexLeafEntries;
	const uint32_t leaf_slot = handle.segment_id % kSegmentIndexLeafEntries;
	if (root_slot >= kSegmentIndexRootEntries ||
	    !ShmemPtrIsValid(arena->segment_index_root_dp))
		return nullptr;
	auto *root = static_cast<const YaapShmemPtr *>(
		YaapShmemGetAddress(dsa, arena->segment_index_root_dp));
	if (root == nullptr || !ShmemPtrIsValid(root[root_slot]))
		return nullptr;
	auto *leaf = static_cast<const YaapShmemPtr *>(
		YaapShmemGetAddress(dsa, root[root_slot]));
	if (leaf == nullptr || !ShmemPtrIsValid(leaf[leaf_slot]))
		return nullptr;
	auto *segment = ResolveDesc(dsa, leaf[leaf_slot]);
	return segment != nullptr && segment->segment_id == handle.segment_id &&
		segment->generation == handle.generation ? segment : nullptr;
}

YaapSegmentHandle
YaapSharedSegmentArenaAllocate(YaapShmemArea *dsa, YaapBufferSharedState *state,
                               YaapShmemPtr arena_dp, uint32_t owner_worker,
                               uint64_t owner_tag, bool zero_payload,
                               uint32_t min_capacity)
{
	auto *arena = YaapSharedSegmentArenaResolve(dsa, arena_dp);
	if (arena == nullptr || state == nullptr)
		YaapThrowInternalError("pg_yaap: invalid shared segment allocation state");
	const uint32_t target_capacity =
		(min_capacity > arena->segment_size) ? min_capacity : arena->segment_size;
	YaapSharedSegmentDesc *segment = nullptr;
	YaapSpinLockAcquire(&arena->mutex);
	const bool pop_from_payload_list =
		target_capacity == arena->segment_size &&
		ShmemPtrIsValid(arena->free_payload_segment_dp);
	const bool pop_from_empty_list =
		!pop_from_payload_list &&
		target_capacity == arena->segment_size &&
		ShmemPtrIsValid(arena->free_segment_dp);
	if (pop_from_payload_list || pop_from_empty_list)
	{
		const YaapShmemPtr head_dp = pop_from_payload_list
			? arena->free_payload_segment_dp
			: arena->free_segment_dp;
		segment = ResolveDesc(dsa, head_dp);
		if (segment == nullptr || arena->free_segment_count == 0)
		{
			YaapSpinLockRelease(&arena->mutex);
			YaapThrowInternalError("pg_yaap: shared segment free-list is corrupt");
		}
		if (pop_from_payload_list)
		{
			arena->free_payload_segment_dp = segment->free_next_dp;
			const uint32_t cur_free_payloads = YaapAtomicRead(&arena->free_payload_count);
			if (cur_free_payloads > 0)
				YaapAtomicWrite(&arena->free_payload_count, cur_free_payloads - 1u);
		}
		else
		{
			arena->free_segment_dp = segment->free_next_dp;
		}
		--arena->free_segment_count;
		segment->free_next_dp = kInvalidShmemPtr;
		segment->owner_worker = owner_worker;
		segment->owner_tag = owner_tag;
		segment->used = 0;
		segment->spill_sequence = 0;
		segment->chain_next_dp = kInvalidShmemPtr;
		segment->spill_extent = YaapSpillExtent{};
		const bool needs_payload = !ShmemPtrIsValid(segment->payload_dp);
		YaapAtomicWrite(&segment->readers, 0);
		YaapAtomicWrite(&segment->state,
		                static_cast<uint32_t>(YaapSharedSegmentState::WRITABLE_LOCAL));
		YaapSpinLockRelease(&arena->mutex);
		if (needs_payload)
		{
			const uint64_t bytes = segment->capacity;
			bool charged = false;
			RunWithErrorCleanup(
				[&]() {
					if (!YaapBufferTryChargeExternalBytes(state, bytes))
					{
						(void) EvictAcrossRegisteredArenas(dsa, state, arena_dp, bytes);
						char purpose[64];
						std::snprintf(purpose, sizeof(purpose),
						              "shared-segment-reuse arena=%u", arena->arena_id);
						YaapBufferChargeExternalBytes(state, bytes, purpose);
					}
					charged = true;
					segment->payload_dp = AllocSegmentPayloadWithEvict(
						dsa, state, arena_dp, segment->capacity, zero_payload);
				},
				[&]() {
					const YaapShmemPtr rollback_payload_dp = segment->payload_dp;
					segment->payload_dp = kInvalidShmemPtr;
					if (charged)
						YaapBufferReleaseExternalBytes(state, bytes);
					YaapSpinLockAcquire(&arena->mutex);
					segment->free_next_dp = arena->free_segment_dp;
					arena->free_segment_dp = segment->self_dp;
					++arena->free_segment_count;
					YaapAtomicWrite(&segment->state,
					                static_cast<uint32_t>(YaapSharedSegmentState::FREE));
					YaapSpinLockRelease(&arena->mutex);
					if (ShmemPtrIsValid(rollback_payload_dp))
						YaapShmemFree(dsa, rollback_payload_dp);
				});
		}
		else if (zero_payload)
		{
			void *payload = YaapShmemGetAddress(dsa, segment->payload_dp);
			if (payload != nullptr)
				std::memset(payload, 0, segment->capacity);
		}
		return HandleFor(segment);
	}
	YaapSpinLockRelease(&arena->mutex);
	segment = AllocateNew(dsa, state, arena, arena_dp, owner_worker, owner_tag, false,
	                      zero_payload, target_capacity);
	YaapAtomicWrite(&segment->state,
	                static_cast<uint32_t>(YaapSharedSegmentState::WRITABLE_LOCAL));
	return HandleFor(segment);
}

void
YaapSharedSegmentSetUsed(YaapSharedSegmentDesc *segment, uint32_t used)
{
	if (segment == nullptr || used > segment->capacity)
		YaapThrowInternalError("pg_yaap: shared segment used bytes exceed capacity");
	segment->used = used;
}

void
YaapSharedSegmentSeal(YaapSharedSegmentDesc *segment)
{
	if (segment == nullptr || YaapAtomicRead(&segment->state) !=
		static_cast<uint32_t>(YaapSharedSegmentState::WRITABLE_LOCAL))
		YaapThrowInternalError("pg_yaap: shared segment seal requires writable state");
	YaapAtomicWrite(&segment->state,
	                static_cast<uint32_t>(YaapSharedSegmentState::SEALED_LOCAL));
}

void
YaapSharedSegmentPublish(YaapSharedSegmentDesc *segment)
{
	if (segment == nullptr || YaapAtomicRead(&segment->state) !=
		static_cast<uint32_t>(YaapSharedSegmentState::SEALED_LOCAL))
		YaapThrowInternalError("pg_yaap: shared segment publish requires sealed state");
	YaapAtomicWriteMembarrier(&segment->state,
	                          static_cast<uint32_t>(YaapSharedSegmentState::PUBLISHED));
}

bool
YaapSharedSegmentAcquireRead(YaapShmemArea *dsa, YaapShmemPtr arena_dp,
                             const YaapSegmentHandle &handle,
                             YaapSharedSegmentReadLease *lease)
{
	if (lease == nullptr)
		return false;
	*lease = YaapSharedSegmentReadLease{};
	auto *segment = YaapSharedSegmentResolve(dsa, arena_dp, handle);
	if (segment == nullptr ||
	    YaapAtomicReadMembarrier(&segment->state) !=
	        static_cast<uint32_t>(YaapSharedSegmentState::PUBLISHED) ||
	    segment->generation != handle.generation)
		return false;
	YaapAtomicAddFetch(&segment->readers, 1);
	if (YaapAtomicReadMembarrier(&segment->state) !=
	        static_cast<uint32_t>(YaapSharedSegmentState::PUBLISHED) ||
	    segment->generation != handle.generation)
	{
		YaapAtomicSubFetch(&segment->readers, 1);
		return false;
	}
	lease->handle = handle;
	lease->data = YaapShmemGetAddress(dsa, segment->payload_dp);
	lease->used = segment->used;
	if (lease->data == nullptr)
	{
		YaapAtomicSubFetch(&segment->readers, 1);
		*lease = YaapSharedSegmentReadLease{};
	}
	return lease->data != nullptr;
}

void
YaapSharedSegmentReleaseRead(YaapShmemArea *dsa, YaapShmemPtr arena_dp,
                             YaapSharedSegmentReadLease *lease)
{
	if (lease == nullptr || !lease->IsValid())
		return;
	auto *segment = YaapSharedSegmentResolve(dsa, arena_dp, lease->handle);
	if (segment != nullptr)
		YaapAtomicSubFetch(&segment->readers, 1);
	*lease = YaapSharedSegmentReadLease{};
}

bool
YaapSharedSegmentRetire(YaapShmemArea *dsa, YaapBufferSharedState *state,
                        YaapShmemPtr arena_dp, const YaapSegmentHandle &handle,
                        bool discard_payload)
{
	auto *segment = YaapSharedSegmentResolve(dsa, arena_dp, handle);
	auto *arena = YaapSharedSegmentArenaResolve(dsa, arena_dp);
	if (segment == nullptr || arena == nullptr || state == nullptr)
		return false;

	YaapSpinLockAcquire(&arena->mutex);
	if (segment->generation != handle.generation || YaapAtomicRead(&segment->readers) != 0)
	{
		YaapSpinLockRelease(&arena->mutex);
		return false;
	}
	uint32_t expected = static_cast<uint32_t>(YaapSharedSegmentState::PUBLISHED);
	const bool spilled = YaapAtomicRead(&segment->state) ==
		static_cast<uint32_t>(YaapSharedSegmentState::SPILLED);
	if (spilled)
		expected = static_cast<uint32_t>(YaapSharedSegmentState::SPILLED);
	if (!YaapAtomicCompareExchange(&segment->state, &expected,
	                               static_cast<uint32_t>(YaapSharedSegmentState::RETIRED)))
	{
		YaapSpinLockRelease(&arena->mutex);
		return false;
	}
	if (!spilled && YaapAtomicReadMembarrier(&segment->readers) != 0)
	{
		YaapAtomicWriteMembarrier(&segment->state,
		                          static_cast<uint32_t>(YaapSharedSegmentState::PUBLISHED));
		YaapSpinLockRelease(&arena->mutex);
		return false;
	}
	if (spilled)
	{
		YaapSpinLockRelease(&arena->mutex);
		return true;
	}
	if (discard_payload || segment->capacity != arena->segment_size)
	{
		const YaapShmemPtr payload_dp = segment->payload_dp;
		segment->payload_dp = kInvalidShmemPtr;
		YaapSpinLockRelease(&arena->mutex);
		if (ShmemPtrIsValid(payload_dp))
		{
			YaapShmemFree(dsa, payload_dp);
			YaapBufferReleaseExternalBytes(state, segment->capacity);
		}
		return true;
	}
	const bool evict_free_payload =
		YaapAtomicRead(&arena->free_payload_count) >= 4u ||
		YaapBufferResidentBytes(state) >= state->soft_limit / 4u;
	YaapShmemPtr free_payload_dp = kInvalidShmemPtr;
	const uint64_t cap_bytes = segment->capacity;
	if (evict_free_payload && ShmemPtrIsValid(segment->payload_dp))
	{
		free_payload_dp = segment->payload_dp;
		segment->payload_dp = kInvalidShmemPtr;
	}
	if (ShmemPtrIsValid(segment->payload_dp))
	{
		segment->free_next_dp = arena->free_payload_segment_dp;
		arena->free_payload_segment_dp = segment->self_dp;
		YaapAtomicWrite(&arena->free_payload_count,
		                YaapAtomicRead(&arena->free_payload_count) + 1u);
	}
	else
	{
		segment->free_next_dp = arena->free_segment_dp;
		arena->free_segment_dp = segment->self_dp;
	}
	++arena->free_segment_count;
	++segment->generation;
	if (segment->generation == 0)
		segment->generation = 1;
	YaapAtomicWrite(&segment->state,
	                static_cast<uint32_t>(YaapSharedSegmentState::FREE));
	YaapSpinLockRelease(&arena->mutex);
	if (ShmemPtrIsValid(free_payload_dp))
	{
		YaapShmemFree(dsa, free_payload_dp);
		YaapBufferReleaseExternalBytes(state, cap_bytes);
	}
	return true;
}

uint64_t
YaapSharedSegmentArenaReleaseFreePayloads(YaapShmemArea *dsa,
                                          YaapBufferSharedState *buffer_state,
                                          YaapShmemPtr arena_dp)
{
	auto *arena = YaapSharedSegmentArenaResolve(dsa, arena_dp);
	if (arena == nullptr || buffer_state == nullptr)
		return 0;
	if (YaapAtomicRead(&arena->free_payload_count) == 0)
		return 0;

	struct DetachedPayload
	{
		YaapShmemPtr dp;
		uint64_t bytes;
	};
	constexpr size_t kDetachBatch = 64;
	DetachedPayload detached[kDetachBatch];
	uint64_t released = 0;

	for (;;)
	{
		if (YaapAtomicRead(&arena->free_payload_count) == 0)
			break;
		size_t count = 0;
		bool list_exhausted = false;
		bool corrupt_freelist = false;
		YaapSpinLockAcquire(&arena->mutex);
		uint32_t remaining = YaapAtomicRead(&arena->free_payload_count);
		while (count < kDetachBatch && ShmemPtrIsValid(arena->free_payload_segment_dp))
		{
			auto *seg = ResolveDesc(dsa, arena->free_payload_segment_dp);
			if (seg == nullptr || arena->free_segment_count == 0)
			{
				corrupt_freelist = true;
				break;
			}
			arena->free_payload_segment_dp = seg->free_next_dp;
			if (ShmemPtrIsValid(seg->payload_dp))
			{
				detached[count++] = {seg->payload_dp, seg->capacity};
				seg->payload_dp = kInvalidShmemPtr;
			}
			seg->free_next_dp = arena->free_segment_dp;
			arena->free_segment_dp = seg->self_dp;
			if (remaining > 0)
				--remaining;
		}
		if (!corrupt_freelist && !ShmemPtrIsValid(arena->free_payload_segment_dp))
			list_exhausted = true;
		YaapAtomicWrite(&arena->free_payload_count,
		                list_exhausted ? 0u : remaining);
		YaapSpinLockRelease(&arena->mutex);
		if (count > 0)
		{
			size_t completed = 0;
			RunWithErrorCleanup(
				[&]() {
					for (size_t i = 0; i < count; ++i)
					{
						YaapShmemFree(dsa, detached[i].dp);
						YaapBufferReleaseExternalBytes(buffer_state, detached[i].bytes);
						released += detached[i].bytes;
						completed = i + 1;
					}
				},
				[&]() {
					for (size_t rem = completed; rem < count; ++rem)
						YaapBufferReleaseExternalBytes(buffer_state, detached[rem].bytes);
				});
		}
		if (corrupt_freelist)
			YaapThrowInternalError("pg_yaap: shared segment free-list is corrupt");
		if (count == 0 || count < kDetachBatch || list_exhausted)
			break;
	}
	return released;
}

uint64_t
YaapSharedSegmentArenaEvictPublished(YaapShmemArea *dsa,
                                     YaapBufferSharedState *buffer_state,
                                     YaapShmemPtr arena_dp,
                                     YaapSpillFileSet *spill_fileset,
                                     YaapMemoryContext mcxt,
                                     uint64_t bytes_needed,
                                     const YaapSegmentHandle &exclude,
                                     uint64_t owner_tag)
{
	auto *arena = YaapSharedSegmentArenaResolve(dsa, arena_dp);
	if (arena == nullptr || buffer_state == nullptr)
		return 0;

	pipeline::YaapTraceWaitScope evict_wait = pipeline::YaapTraceWaitBegin(
		pipeline::YaapTraceCategory::MEMORY,
		pipeline::YaapTraceWaitKind::MEMORY_EVICT,
		bytes_needed);
	uint64_t freed = YaapSharedSegmentArenaReleaseFreePayloads(dsa, buffer_state, arena_dp);
	if (bytes_needed > 0 && freed >= bytes_needed)
	{
		pipeline::YaapTraceWaitEnd(&evict_wait, freed);
		return freed;
	}

	YaapSpinLockAcquire(&arena->mutex);
	const YaapShmemPtr first = arena->first_segment_dp;
	YaapShmemPtr start = ShmemPtrIsValid(arena->eviction_cursor_dp)
		? arena->eviction_cursor_dp : first;
	YaapSpinLockRelease(&arena->mutex);
	if (!ShmemPtrIsValid(first))
	{
		pipeline::YaapTraceWaitEnd(&evict_wait, freed);
		return freed;
	}
	if (YaapShmemGetAddress(dsa, start) == nullptr)
		start = first;

	const uint64_t kMinBatchBytes = 16ULL * 1024ULL * 1024ULL;
	const uint64_t target_bytes = (bytes_needed > 0)
		? (bytes_needed > kMinBatchBytes ? bytes_needed : kMinBatchBytes)
		: 0;
	YaapSpillStore *spill_ptr = nullptr;
	YaapSpillStore spill_storage(mcxt != nullptr ? mcxt : YaapCurrentMemoryContext());
	bool spill_attached = false;

	RunWithErrorCleanup(
		[&]() {
			YaapShmemPtr dp = start;
			do
			{
				auto *segment = ResolveDesc(dsa, dp);
				if (segment == nullptr)
					break;
				const YaapShmemPtr next = segment->next_dp;
				const YaapSegmentHandle handle{segment->arena_id,
				                               segment->segment_id, segment->generation};
				const bool excluded = exclude.IsValid() &&
					handle.arena_id == exclude.arena_id &&
					handle.segment_id == exclude.segment_id;
				if (!excluded &&
				    (owner_tag == 0 || segment->owner_tag == owner_tag) &&
				    YaapAtomicRead(&segment->state) ==
				        static_cast<uint32_t>(YaapSharedSegmentState::PUBLISHED) &&
				    YaapAtomicRead(&segment->readers) == 0)
				{
					const uint64_t cap = segment->capacity;
					YaapSpillExtent extent{};
					bool evicted = false;
					if (segment->spill_extent.file_name[0] != '\0')
					{
						evicted = YaapSharedSegmentSpill(dsa, buffer_state, handle,
						                                 arena_dp, nullptr, &extent);
					}
					else if (spill_fileset != nullptr)
					{
						if (!spill_attached)
						{
							spill_storage.AttachSharedFileSet(spill_fileset);
							spill_ptr = &spill_storage;
							spill_attached = true;
						}
						evicted = YaapSharedSegmentSpill(dsa, buffer_state, handle,
						                                 arena_dp, spill_ptr, &extent);
					}
					if (evicted)
					{
						freed += cap;
						YaapSpinLockAcquire(&arena->mutex);
						arena->eviction_cursor_dp = ShmemPtrIsValid(next) ? next : first;
						YaapSpinLockRelease(&arena->mutex);
						if (target_bytes > 0 && freed >= target_bytes)
							break;
					}
				}
				dp = ShmemPtrIsValid(next) ? next : first;
			}
			while (dp != start);
		},
		[&]() {
			if (spill_attached)
				spill_storage.Close();
		});

	if (spill_attached)
		spill_storage.Close();
	pipeline::YaapTraceWaitEnd(&evict_wait, freed);
	return freed;
}

void
YaapSharedSegmentArenaDestroy(YaapShmemArea *dsa, YaapBufferSharedState *state,
                              YaapShmemPtr arena_dp)
{
	auto *arena = YaapSharedSegmentArenaResolve(dsa, arena_dp);
	if (arena == nullptr)
		return;
	const YaapShmemPtr first_segment_dp = arena->first_segment_dp;
	const YaapShmemPtr segment_index_root_dp = arena->segment_index_root_dp;
	const uint64_t segment_index_bytes = arena->segment_index_bytes;
	for (YaapShmemPtr dp = first_segment_dp; ShmemPtrIsValid(dp);)
	{
		auto *segment = ResolveDesc(dsa, dp);
		if (segment == nullptr)
			break;
		const YaapShmemPtr next = segment->next_dp;
		const YaapShmemPtr payload_dp = segment->payload_dp;
		const uint32_t capacity = segment->capacity;
		if (ShmemPtrIsValid(payload_dp))
		{
			YaapShmemFree(dsa, payload_dp);
			YaapBufferReleaseExternalBytes(state, capacity);
		}
		YaapShmemFree(dsa, dp);
		YaapBufferReleaseExternalBytes(state, sizeof(YaapSharedSegmentDesc));
		dp = next;
	}
	const size_t root_bytes =
		static_cast<size_t>(kSegmentIndexRootEntries) * sizeof(YaapShmemPtr);
	auto *root = static_cast<YaapShmemPtr *>(YaapShmemGetAddress(dsa, segment_index_root_dp));
	if (root != nullptr)
	{
		for (uint32_t i = 0; i < kSegmentIndexRootEntries; ++i)
			if (ShmemPtrIsValid(root[i]))
				YaapShmemFree(dsa, root[i]);
	}
	YaapShmemFree(dsa, segment_index_root_dp);
	YaapShmemFree(dsa, arena_dp);
	YaapBufferReleaseExternalBytes(state, root_bytes + segment_index_bytes);
	YaapBufferReleaseExternalBytes(state, sizeof(YaapSharedSegmentArena));
}

}  /* namespace buffer */
}  /* namespace pg_yaap */
