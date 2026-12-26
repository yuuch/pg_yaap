#pragma once

/*
 * operators/join/hash_join_shared_state.hpp
 *
 * Operator-private DSA-resident mutable shared payloads for ExecHashJoin,
 * ExecHashJoinProbe, and ExecHashJoinSource.
 */

extern "C" {
#include "postgres.h"
#include "port/atomics.h"
#include "storage/lwlock.h"
#include "utils/dsa.h"
}

#include <cstdint>

namespace pg_yaap::pipeline {

struct HashJoinLocalBuildRegistryEntry {
	dsa_pointer build_keys_dp;
	dsa_pointer build_rows_dp;
	dsa_pointer build_key_segment_desc_dp;
	dsa_pointer build_row_segment_desc_dp;
	dsa_pointer build_key_refs_dp;
	dsa_pointer build_row_refs_dp;
	dsa_pointer partition_state_dp;
	uint32_t    row_count;
	uint32_t    key_heap_used;
	uint32_t    row_heap_used;
	uint32_t    global_row_offset;
	uint32_t    global_key_heap_offset;
	uint32_t    global_row_heap_offset;
};

struct HashJoinLocalPartitionState {
	dsa_pointer build_key_segment_desc_dp;
	dsa_pointer build_row_segment_desc_dp;
	dsa_pointer build_key_refs_dp;
	dsa_pointer build_row_refs_dp;
	uint32_t    row_count;
	uint32_t    _pad;
};

struct HashJoinBatchRowRef {
	uint32_t segment_index;
	uint32_t row_offset;
};

struct HashJoinBatchSegment {
	dsa_pointer descriptor_dp;
	dsa_pointer payload_dp;
	uint32_t    arena_id;
	uint32_t    segment_id;
	uint32_t    generation;
	uint32_t    capacity;
};

enum class HashJoinBatchKind : uint8_t {
	NORMAL            = 0,  /* top-level paired batch from root partitions */
	SUB_PARTITION     = 1,  /* repartitioned sub-partition or single-chunk skew window */
	SKEW_INTERMEDIATE = 2,  /* non-final chunk of a multi-chunk skew window */
	SKEW_FINAL        = 3,  /* final chunk of a multi-chunk skew window */
};

struct HashJoinBatch {
	uint64_t          partition_mask;
	uint64_t          charged_bytes;
	uint32_t          row_count;
	uint32_t          hash_capacity;
	uint32_t          segment_count;
	uint32_t          segment_map_count;
	dsa_pointer       segments_dp;
	dsa_pointer       segment_map_dp;
	dsa_pointer       hash_table_dp;
	dsa_pointer       hash_links_dp;
	dsa_pointer       hash_salts_dp;
	dsa_pointer       key_refs_dp;
	dsa_pointer       row_refs_dp;
	uint32_t          partition_offsets[64];
	uint32_t          bucket_offsets[64];
	uint32_t          bucket_masks[64];
	pg_atomic_uint32  next_pin;
	pg_atomic_uint32  next_partition;
	dsa_pointer       matched_bitmap_dp;
	pg_atomic_uint32  unmatched_cursor;
	pg_atomic_uint32  matched_build_rows;
	HashJoinBatchKind batch_kind;
	uint8_t           _sub_pad[7];
	dsa_pointer      sub_build_key_first_dp;
	dsa_pointer      sub_build_row_first_dp;
	dsa_pointer      skew_probe_state_dp;
	uint64_t         skew_probe_state_words;
	int64_t          perfect_min_key;
	uint32_t         perfect_range;
	pg_atomic_uint32 perfect_has_duplicates;
	uint8_t          perfect_hash_enabled;
	uint8_t          _perfect_pad[7];
};

struct HashJoinPartition {
	dsa_pointer build_keys_dp;
	dsa_pointer build_rows_dp;
	dsa_pointer build_key_refs_dp;
	dsa_pointer build_row_refs_dp;
	dsa_pointer build_row_slots_dp;
	dsa_pointer build_row_local_idxs_dp;
	dsa_pointer hash_table_dp;
	dsa_pointer hash_links_dp;
	dsa_pointer hash_salts_dp;
	dsa_pointer hash_key_values_dp;
	uint64_t    directory_charged_bytes;
	uint32_t    hash_table_capacity;
	uint32_t    row_count;
};

enum class HashJoinBuildMode : uint8_t {
	FLAT_SINGLE            = 0,  /* 1 partition, flat DSA TDC */
	FLAT_PARTITIONED       = 1,  /* >1 partitions, flat DSA TDC */
	SEGMENTED_GLOBAL       = 2,  /* 1 partition, direct segmented TDC */
	SEGMENTED_PARTITIONED  = 3,  /* >1 partitions, direct segmented TDC, non-paired */
	PAIRED_PARTITION_PROBE = 4,  /* >1 partitions, direct segmented TDC, paired probe */
};

enum class HashJoinProbeMode : uint8_t {
	FLAT_SINGLE           = 0,
	FLAT_PARTITIONED      = 1,
	SEGMENTED_GLOBAL      = 2,
	SEGMENTED_PARTITIONED = 3,
	PAIRED_BATCH          = 4,
	PAIRED_SKEW_BATCH     = 5,
};

struct HashJoinSharedPayload {
	LWLock            mutex;
	uint64_t          directory_charged_bytes;
	uint64_t          owner_tag;
	uint32_t          local_state_slot_count;
	uint32_t          build_partition_count;
	uint32_t          hash_table_capacity;
	uint8_t           radix_bits;
	bool              combined;
	bool              build_rows_use_keys;
	bool              finalized;
	HashJoinBuildMode build_mode;
	uint8_t           _pad0[3];
	pg_atomic_uint32  release_state;
	pg_atomic_uint32  build_has_null_key;
	pg_atomic_uint32  combine_prepare_state;
	uint32_t          combined_row_count;
	uint32_t          combined_key_heap_used;
	uint32_t          combined_row_heap_used;
	dsa_pointer       local_build_registry_dp;
	dsa_pointer       build_keys_dp;
	dsa_pointer       build_rows_dp;
	dsa_pointer       hash_table_dp;
	dsa_pointer       hash_buckets_dp;
	dsa_pointer       hash_links_dp;
	dsa_pointer       hash_salts_dp;
	dsa_pointer       partitions_dp;
	uint32_t          partition_mask;
	uint32_t          partition_shift;
	pg_atomic_uint32  combine_partitions_done;
	pg_atomic_uint32  finalize_partitions_done;
	dsa_pointer       segment_arena_dp;
	dsa_pointer       build_key_refs_dp;
	dsa_pointer       build_row_refs_dp;
	uint32_t          segmented_row_count;
	uint8_t           _segmented_pad[4];
	int64_t           build_key_min;
	int64_t           build_key_max;
	uint64_t          build_non_null_key_rows;
	uint8_t           build_key_range_tracked;
	uint8_t           _key_range_pad[7];
};

inline bool
IsHashJoinSegmentedBuild(const HashJoinSharedPayload *payload) noexcept
{
	return payload != nullptr &&
	       (payload->build_mode == HashJoinBuildMode::SEGMENTED_GLOBAL ||
	        payload->build_mode == HashJoinBuildMode::SEGMENTED_PARTITIONED ||
	        payload->build_mode == HashJoinBuildMode::PAIRED_PARTITION_PROBE);
}

inline bool
IsHashJoinPartitionedBuild(const HashJoinSharedPayload *payload) noexcept
{
	return payload != nullptr &&
	       (payload->build_mode == HashJoinBuildMode::FLAT_PARTITIONED ||
	        payload->build_mode == HashJoinBuildMode::SEGMENTED_PARTITIONED ||
	        payload->build_mode == HashJoinBuildMode::PAIRED_PARTITION_PROBE);
}

inline bool
IsHashJoinPairedProbeBuild(const HashJoinSharedPayload *payload) noexcept
{
	return payload != nullptr &&
	       payload->build_mode == HashJoinBuildMode::PAIRED_PARTITION_PROBE;
}

inline bool
IsSubPartitionBatch(const HashJoinBatch *batch) noexcept
{
	return batch != nullptr && batch->batch_kind != HashJoinBatchKind::NORMAL;
}

inline bool
IsSkewBatch(const HashJoinBatch *batch) noexcept
{
	return batch != nullptr &&
	       (batch->batch_kind == HashJoinBatchKind::SKEW_INTERMEDIATE ||
	        batch->batch_kind == HashJoinBatchKind::SKEW_FINAL);
}

inline bool
IsFinalSkewBatch(const HashJoinBatch *batch) noexcept
{
	return batch == nullptr || batch->batch_kind != HashJoinBatchKind::SKEW_INTERMEDIATE;
}

inline void
ValidateHashJoinBatch(const HashJoinBatch *batch) noexcept
{
	Assert(batch != nullptr);
	switch (batch->batch_kind)
	{
		case HashJoinBatchKind::NORMAL:
			Assert(!DsaPointerIsValid(batch->sub_build_key_first_dp));
			Assert(!DsaPointerIsValid(batch->sub_build_row_first_dp));
			Assert(!DsaPointerIsValid(batch->skew_probe_state_dp));
			Assert(batch->skew_probe_state_words == 0);
			break;
		case HashJoinBatchKind::SUB_PARTITION:
			Assert(!DsaPointerIsValid(batch->skew_probe_state_dp));
			Assert(batch->skew_probe_state_words == 0);
			break;
		case HashJoinBatchKind::SKEW_INTERMEDIATE:
		case HashJoinBatchKind::SKEW_FINAL:
			Assert(DsaPointerIsValid(batch->skew_probe_state_dp) ==
			       (batch->skew_probe_state_words > 0));
			break;
		default:
			Assert(false);
			break;
	}
}

inline HashJoinProbeMode
ResolveHashJoinProbeMode(const HashJoinSharedPayload *payload,
                         const HashJoinBatch *batch) noexcept
{
	if (batch != nullptr)
		return IsSkewBatch(batch)
			? HashJoinProbeMode::PAIRED_SKEW_BATCH
			: HashJoinProbeMode::PAIRED_BATCH;
	switch (payload->build_mode)
	{
		case HashJoinBuildMode::FLAT_PARTITIONED:
			return HashJoinProbeMode::FLAT_PARTITIONED;
		case HashJoinBuildMode::SEGMENTED_GLOBAL:
			return HashJoinProbeMode::SEGMENTED_GLOBAL;
		case HashJoinBuildMode::SEGMENTED_PARTITIONED:
		case HashJoinBuildMode::PAIRED_PARTITION_PROBE:
			return HashJoinProbeMode::SEGMENTED_PARTITIONED;
		case HashJoinBuildMode::FLAT_SINGLE:
		default:
			return HashJoinProbeMode::FLAT_SINGLE;
	}
}

inline bool
IsPartitionedProbeMode(HashJoinProbeMode mode) noexcept
{
	return mode == HashJoinProbeMode::FLAT_PARTITIONED ||
	       mode == HashJoinProbeMode::SEGMENTED_PARTITIONED;
}

inline bool
IsSegmentedProbeMode(HashJoinProbeMode mode) noexcept
{
	return mode == HashJoinProbeMode::SEGMENTED_GLOBAL ||
	       mode == HashJoinProbeMode::SEGMENTED_PARTITIONED;
}

inline bool
IsPairedBatchProbeMode(HashJoinProbeMode mode) noexcept
{
	return mode == HashJoinProbeMode::PAIRED_BATCH ||
	       mode == HashJoinProbeMode::PAIRED_SKEW_BATCH;
}

}  // namespace pg_yaap::pipeline
