#pragma once

#include "common/exec_host_runtime.hpp"
#include "common/yaap_atomics.hpp"

/*
 * operators/aggregate/hash_aggregate_shared_state.hpp
 *
 * Shared execution state and partition-routing geometry for ExecHashAggregate
 * and ExecPerfectHashAggregate (kept out of row_store/aggregate_hash_table.hpp
 * so Row Store stays agnostic of operator execution lifecycle).
 */

#include <cstdint>

#include "buffer_manager/yaap_spill_store.hpp"
#include "row_store/tuple_data_collection.hpp"

namespace pg_yaap {
namespace pipeline {

struct HashAggSpilledBatch
{
	buffer::YaapSpillExtent extent;
	YaapShmemPtr next_dp;
	uint32_t    row_count;
	bool        is_distinct;
	bool        rows_unique;
};

struct HashAggBypassSlabHeader
{
	YaapShmemPtr next_slab_dp;
	uint64_t    _pad;
};
static_assert(sizeof(HashAggBypassSlabHeader) == 16,
              "HashAggBypassSlabHeader must be 16 bytes");

struct HashAggBypassBlock
{
	YaapShmemPtr         next_dp;
	uint64_t            _pad;
	TupleDataCollection tdc;
};

enum class HashAggLocalMode : uint8_t
{
	PREAGGREGATE = 0,  /* Normal local AHT pre-aggregation */
	FROZEN_AHT = 1,    /* Existing local AHT read-only; misses stream to bypass blocks */
	BYPASS_AHT = 2,    /* Skip local AHT completely; append raw rows for global combine */
};

struct HashAggPartition
{
	YaapSharedRwLock           mutex;
	YaapShmemPtr      aht_dp;
	YaapShmemPtr      tdc_dp;
	YaapShmemPtr      segment_arena_dp;
	uint32_t         segment_arena_id;
	YaapShmemPtr      segment_first_desc_dp;
	YaapShmemPtr      segment_desc_dp;
	uint32_t         segment_id;
	uint32_t         segment_generation;
	uint32_t         segment_row_count;
	bool             segment_backed;
	bool             combine_done;
	bool             all_spilled;
	HashAggLocalMode local_mode;
	bool             source_claimed;
	YaapShmemPtr      local_spill_head_dp;
	YaapShmemPtr      flat_spill_extent_dp;
	YaapShmemPtr      bypass_head_dp;
	YaapShmemPtr      bypass_tail_dp;
	uint32_t         bypass_row_count;
};

struct HashAggSharedPayload
{
	uint32_t    partition_count;
	uint32_t    partition_mask;
	uint32_t    max_groups;
	uint32_t    local_state_slot_count;
	bool        finalized;
	uint8_t     _pad[1];
	uint16_t    distinct_agg_count;
	YaapAtomicU32 source_partition_next;
	YaapShmemPtr layout_dp;                     /* TupleDataLayout for grouped output rows */
	YaapShmemPtr partitions_dp;                 /* HashAggPartition[partition_count] */
	YaapShmemPtr distinct_layout_dp;            /* TupleDataLayout for COUNT(DISTINCT) #0, optional */
	YaapShmemPtr distinct_partitions_dp;        /* HashAggPartition[partition_count] #0, optional */
	YaapShmemPtr distinct_agg_indices_dp;       /* uint16_t[distinct_agg_count] */
	YaapShmemPtr distinct_layout_dps_dp;        /* YaapShmemPtr[distinct_agg_count] */
	YaapShmemPtr distinct_partitions_dps_dp;    /* YaapShmemPtr[distinct_agg_count] */
	YaapShmemPtr local_partitions_registry_dp;  /* YaapShmemPtr[local_state_slot_count] */
	YaapShmemPtr local_bypass_slabs_dp;         /* YaapShmemPtr[local_state_slot_count] */
	YaapAtomicU64 topn_bound_w0;
	YaapAtomicU32 combine_partitions_done;
	YaapAtomicU32 distinct_saw_input;
};

struct PerfectHashLocalRegistryEntry
{
	YaapShmemPtr tdc_dp;
	uint64_t    charged_bytes;
};

struct PerfectHashAggSharedPayload
{
	uint32_t    max_groups;
	uint32_t    local_state_slot_count;
	uint32_t    perfect_hash_capacity;
	bool        finalized;
	uint8_t     _pad[3];
	YaapShmemPtr global_tdc_dp;                 /* TupleDataCollection */
	uint64_t    global_tdc_charged_bytes;
	uint64_t    global_index_charged_bytes;
	YaapShmemPtr segment_arena_dp;
	YaapShmemPtr segment_desc_dp;
	uint32_t    segment_arena_id;
	uint32_t    segment_id;
	uint32_t    segment_generation;
	bool        segment_backed;
	bool        segment_retired;
	uint8_t     _segment_pad[2];
	YaapShmemPtr global_index_dp;               /* uint32_t[perfect_hash_capacity] */
	YaapShmemPtr local_partitions_registry_dp;  /* PerfectHashLocalRegistryEntry[local_state_slot_count] */
};

inline uint32_t
HashAggChoosePartitionCount(uint32_t worker_count, uint32_t row_width) noexcept
{
	uint32_t width_target;
	if (row_width < 32u)
		width_target = 1u << 8;
	else if (row_width < 64u)
		width_target = 1u << 7;
	else
		width_target = 1u << 6;

	uint32_t target = worker_count < 1 ? 1u : worker_count * 4u;
	if (target > width_target)
		target = width_target;
	if (target < 8u)
		target = 8u;
	if (target > 64u)
		target = 64u;

	uint32_t pow2 = 1;
	while (pow2 < target)
		pow2 <<= 1;
	return pow2;
}

inline uint32_t
HashAggPartitionShift(uint32_t partition_mask) noexcept
{
	if (partition_mask == 0)
		return 0;
	uint32_t bits = 0;
	uint32_t tmp = partition_mask;
	while (tmp != 0)
	{
		bits++;
		tmp >>= 1;
	}
	return 64u - bits;
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
