#pragma once

extern "C" {
#include "postgres.h"
#include "port/atomics.h"
#include "storage/spin.h"
#include "utils/dsa.h"
}

#include <cstdint>

#include "buffer_manager/yaap_buffer_shared.hpp"
#include "buffer_manager/yaap_spill_store.hpp"

namespace pg_yaap {
namespace buffer {

struct YaapSegmentHandle
{
	uint32_t arena_id = 0;
	uint32_t segment_id = UINT32_MAX;
	uint32_t generation = 0;

	bool IsValid() const { return segment_id != UINT32_MAX && generation != 0; }
};

enum class YaapSharedSegmentState : uint32_t
{
	FREE = 0,
	WRITABLE_LOCAL = 1,
	SEALED_LOCAL = 2,
	PUBLISHED = 3,
	RETIRED = 5,
	SPILLING = 6,
	SPILLED = 7,
	RELOADING = 8,
};

/* Runtime-only descriptor; payload contains only caller-defined bytes. */
struct YaapSharedSegmentDesc
{
	pg_atomic_uint32 state;
	pg_atomic_uint32 readers;
	uint32_t arena_id;
	uint32_t segment_id;
	uint32_t generation;
	uint32_t owner_worker;
	uint64_t owner_tag;
	uint32_t capacity;
	uint32_t used;
	dsa_pointer payload_dp;
	dsa_pointer self_dp;
	dsa_pointer next_dp;
	dsa_pointer chain_next_dp;
	YaapSpillExtent spill_extent;
	uint32_t spill_sequence;
	dsa_pointer free_next_dp;
};

struct YaapSharedSegmentArena
{
	slock_t mutex;
	uint32_t arena_id;
	uint32_t segment_size;
	uint32_t segment_count;
	uint32_t free_segment_count;
	/* Count of segments on free_payload_segment_dp (each guaranteed to hold a
	 * valid payload_dp). All writes must hold arena->mutex; lock-free reads are
	 * advisory fast-path hints only. */
	pg_atomic_uint32 free_payload_count;
	uint32_t next_segment_id;
	uint64_t segment_index_bytes;
	dsa_pointer self_dp;
	dsa_pointer segment_index_root_dp;
	dsa_pointer first_segment_dp;
	dsa_pointer last_segment_dp;
	dsa_pointer eviction_cursor_dp;
	/* Payload-less FREE descriptors (payload_dp == InvalidDsaPointer). */
	dsa_pointer free_segment_dp;
	/* Payload-bearing FREE descriptors (DsaPointerIsValid(payload_dp)). */
	dsa_pointer free_payload_segment_dp;
};

struct YaapSharedSegmentReadLease
{
	YaapSegmentHandle handle;
	const void *data = nullptr;
	uint32_t used = 0;

	bool IsValid() const { return handle.IsValid() && data != nullptr; }
};

struct YaapSegmentSpillImageHeader
{
	uint32_t magic;
	uint16_t version;
	uint16_t reserved;
	uint32_t arena_id;
	uint32_t segment_id;
	uint32_t generation;
	uint32_t payload_bytes;
	uint64_t checksum;
};

/* Release a published segment's resident payload.  When a shared spill image
 * already exists, preserve and reuse it without requiring a spill store. */
bool YaapSharedSegmentSpill(dsa_area *dsa,
							 YaapBufferSharedState *buffer_state,
							 const YaapSegmentHandle &handle,
							 dsa_pointer arena_dp,
							 YaapSpillStore *store,
							 YaapSpillExtent *extent);

bool YaapSharedSegmentReload(dsa_area *dsa,
							  YaapBufferSharedState *buffer_state,
							  const YaapSegmentHandle &handle,
							  dsa_pointer arena_dp,
							  YaapSpillStore *store,
							  const YaapSpillExtent &extent,
							  YaapSharedSegmentReadLease *lease = nullptr);

bool YaapSharedSegmentGetSpillExtent(dsa_area *dsa,
									 const YaapSegmentHandle &handle,
									 dsa_pointer arena_dp,
									 YaapSpillExtent *extent);

dsa_pointer YaapSharedSegmentArenaCreate(dsa_area *dsa,
										 YaapBufferSharedState *buffer_state,
										 uint32_t arena_id,
										 uint32_t segment_size);

YaapSharedSegmentArena *YaapSharedSegmentArenaResolve(dsa_area *dsa,
												   dsa_pointer arena_dp);

YaapSharedSegmentDesc *YaapSharedSegmentResolve(dsa_area *dsa,
												 dsa_pointer arena_dp,
												 const YaapSegmentHandle &handle);

YaapSegmentHandle YaapSharedSegmentArenaAllocate(dsa_area *dsa,
														 YaapBufferSharedState *buffer_state,
														 dsa_pointer arena_dp,
														 uint32_t owner_worker,
														 uint64_t owner_tag = 0,
														 bool zero_payload = true,
														 uint32_t min_capacity = 0);

void YaapSharedSegmentSetUsed(YaapSharedSegmentDesc *segment, uint32_t used);
void YaapSharedSegmentSeal(YaapSharedSegmentDesc *segment);
void YaapSharedSegmentPublish(YaapSharedSegmentDesc *segment);

bool YaapSharedSegmentAcquireRead(dsa_area *dsa,
									 dsa_pointer arena_dp,
									 const YaapSegmentHandle &handle,
									 YaapSharedSegmentReadLease *lease);
void YaapSharedSegmentReleaseRead(dsa_area *dsa,
									 dsa_pointer arena_dp,
									 YaapSharedSegmentReadLease *lease);

bool YaapSharedSegmentRetire(dsa_area *dsa,
								 YaapBufferSharedState *buffer_state,
								 dsa_pointer arena_dp,
									 const YaapSegmentHandle &handle,
									 bool discard_payload = false);

void YaapSharedSegmentArenaDestroy(dsa_area *dsa,
										YaapBufferSharedState *buffer_state,
										dsa_pointer arena_dp);

uint64_t YaapSharedSegmentArenaReleaseFreePayloads(dsa_area *dsa,
												   YaapBufferSharedState *buffer_state,
												   dsa_pointer arena_dp);

/* Reclaim resident memory from free payloads and idle (readers == 0)
 * PUBLISHED segments in the given arena until at least bytes_needed bytes
 * have been freed or no evictable segments remain.
 * When spill_fileset is nullptr, eviction is reclaim-only (releases FREE and
 * already-spilled PUBLISHED payloads without performing new disk spills). */
uint64_t YaapSharedSegmentArenaEvictPublished(dsa_area *dsa,
											  YaapBufferSharedState *buffer_state,
											  dsa_pointer arena_dp,
											  SharedFileSet *spill_fileset,
											  MemoryContext mcxt,
											  uint64_t bytes_needed,
											  const YaapSegmentHandle &exclude = YaapSegmentHandle{},
											  uint64_t owner_tag = 0);

}  /* namespace buffer */
}  /* namespace pg_yaap */
