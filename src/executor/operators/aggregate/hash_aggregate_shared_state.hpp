#pragma once

/*
 * operators/aggregate/hash_aggregate_shared_state.hpp
 *
 * Shared execution state and partition-routing geometry for ExecHashAggregate
 * and ExecPerfectHashAggregate (kept out of row_store/aggregate_hash_table.hpp
 * so Row Store stays agnostic of operator execution lifecycle).
 */

extern "C" {
#include "postgres.h"
#include "port/atomics.h"
#include "storage/lwlock.h"
#include "utils/dsa.h"
}

#include <cstdint>

#include "buffer_manager/yaap_spill_store.hpp"
#include "row_store/tuple_data_collection.hpp"

namespace pg_yaap {
namespace pipeline {

struct HashAggSpilledBatch
{
	buffer::YaapSpillExtent extent;
	dsa_pointer next_dp;
	uint32_t    row_count;
	bool        is_distinct;
	bool        rows_unique;
};

struct HashAggBypassSlabHeader
{
	dsa_pointer next_slab_dp;
	uint64_t    _pad;
};
static_assert(sizeof(HashAggBypassSlabHeader) == 16,
              "HashAggBypassSlabHeader must be 16 bytes");

struct HashAggBypassBlock
{
	dsa_pointer         next_dp;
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
	LWLock           mutex;
	dsa_pointer      aht_dp;
	dsa_pointer      tdc_dp;
	dsa_pointer      segment_arena_dp;
	uint32_t         segment_arena_id;
	dsa_pointer      segment_first_desc_dp;
	dsa_pointer      segment_desc_dp;
	uint32_t         segment_id;
	uint32_t         segment_generation;
	uint32_t         segment_row_count;
	bool             segment_backed;
	bool             combine_done;
	bool             all_spilled;
	HashAggLocalMode local_mode;
	bool             source_claimed;
	dsa_pointer      local_spill_head_dp;
	dsa_pointer      flat_spill_extent_dp;
	dsa_pointer      bypass_head_dp;
	dsa_pointer      bypass_tail_dp;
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
	pg_atomic_uint32 source_partition_next;
	dsa_pointer layout_dp;                     /* TupleDataLayout for grouped output rows */
	dsa_pointer partitions_dp;                 /* HashAggPartition[partition_count] */
	dsa_pointer distinct_layout_dp;            /* TupleDataLayout for COUNT(DISTINCT) #0, optional */
	dsa_pointer distinct_partitions_dp;        /* HashAggPartition[partition_count] #0, optional */
	dsa_pointer distinct_agg_indices_dp;       /* uint16_t[distinct_agg_count] */
	dsa_pointer distinct_layout_dps_dp;        /* dsa_pointer[distinct_agg_count] */
	dsa_pointer distinct_partitions_dps_dp;    /* dsa_pointer[distinct_agg_count] */
	dsa_pointer local_partitions_registry_dp;  /* dsa_pointer[local_state_slot_count] */
	dsa_pointer local_bypass_slabs_dp;         /* dsa_pointer[local_state_slot_count] */
	dsa_pointer publication_dp;                /* YaapSegmentPublicationDirectory, optional */
	pg_atomic_uint64 topn_bound_w0;
	pg_atomic_uint32 combine_partitions_done;
	pg_atomic_uint32 distinct_saw_input;
};

struct PerfectHashLocalRegistryEntry
{
	dsa_pointer tdc_dp;
	uint64_t    charged_bytes;
};

struct PerfectHashAggSharedPayload
{
	uint32_t    max_groups;
	uint32_t    local_state_slot_count;
	uint32_t    perfect_hash_capacity;
	bool        finalized;
	uint8_t     _pad[3];
	dsa_pointer global_tdc_dp;                 /* TupleDataCollection */
	uint64_t    global_tdc_charged_bytes;
	uint64_t    global_index_charged_bytes;
	dsa_pointer segment_arena_dp;
	dsa_pointer segment_desc_dp;
	uint32_t    segment_arena_id;
	uint32_t    segment_id;
	uint32_t    segment_generation;
	bool        segment_backed;
	bool        segment_retired;
	uint8_t     _segment_pad[2];
	dsa_pointer global_index_dp;               /* uint32_t[perfect_hash_capacity] */
	dsa_pointer local_partitions_registry_dp;  /* PerfectHashLocalRegistryEntry[local_state_slot_count] */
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

inline uint32_t
HashAggPartitionIndex(uint64_t hash, uint32_t partition_mask) noexcept
{
	return static_cast<uint32_t>(hash >> HashAggPartitionShift(partition_mask)) & partition_mask;
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
