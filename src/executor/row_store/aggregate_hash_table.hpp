#pragma once

/*
 * pipeline/aggregate_hash_table.hpp
 *
 * 3g.2-final — DSA-resident open-addressing hash table that maps a tuple of
 * group-by column values to a row index in a TupleDataCollection. The TDC
 * stores the materialized group + aggregate state row; the AHT only stores
 * directory entries (8 bytes each) for fast probe.
 *
 * v1 scope (per design §3.4, §10 step 4):
 *   - Single global AHT under a coarse spinlock — workers contend directly.
 *     Per-thread local AHTs land at Q3+.
 *   - Capacity is fixed at Init time (power of two, sized from estimated
 *     groups). Overflow on insert = elog(ERROR) in v1.
 *   - DuckDB-style odd-step probing on collision; Robin-Hood deferred.
 *   - Hash function = FNV-1a over col.width bytes per group col (consistent
 *     with TupleDataMatchGroup's typed compare width).
 *   - 16-bit salt stored alongside row_index for early reject during probe.
 *
 * Memory layout (single dsa_allocate0):
 *
 *   | AggregateHashTable header | entries[capacity] |
 *
 * Each entry is 8 bytes; UINT64_MAX marks empty. Caller MUST re-init
 * entries[] after dsa_allocate0 (which gives 0, a valid [salt=0,row=0]
 * encoding — bug landmine).
 *
 * Spec: .sisyphus/plans/3g2-tuple-data-collection-design.md §3.4, §10 step 4.
 */

extern "C" {
#include "postgres.h"
#include "storage/spin.h"
#include "storage/lwlock.h"
#include "utils/dsa.h"
}

#include <cstdint>

#include "row_store/tuple_data_collection.hpp"
#include "row_store/tuple_data_layout.hpp"
#include "buffer_manager/yaap_segment_row_refs.hpp"
#include "buffer_manager/yaap_segmented_tdc.hpp"
#include "common/pipeline_types.hpp"

namespace pg_yaap {
namespace pipeline {

/*
 * Sentinels marking an empty AHT slot. dsa_allocate0 gives value=0, which is
 * a valid packed [salt=0,row=0] entry, so AggregateHashTableInit overwrites
 * every entry with AHT_EMPTY_ENTRY_VALUE before use.
 */
static constexpr uint32_t AHT_INVALID_ROW_INDEX = UINT32_MAX;
static constexpr uint64_t AHT_EMPTY_ENTRY_VALUE = UINT64_MAX;
static constexpr uint64_t AHT_ROW_INDEX_MASK = UINT64CONST(0x0000FFFFFFFFFFFF);

/*
 * Directory entry. 8 bytes — fits a cache line worth (8 entries / 64B).
 * DuckDB-style packing:
 *   - upper 16 bits: salt from the hash high bits.
 *   - lower 48 bits: row index into the backing TupleDataCollection.
 */
struct AggHtEntry
{
	uint64_t value;
};
static_assert(sizeof(AggHtEntry) == 8, "AggHtEntry must be 8 bytes");

struct AggregateHashTable
{
	/* immutable after Init */
	uint32_t   capacity;       /* power of two; mask = capacity - 1 */
	uint32_t   capacity_mask;  /* capacity - 1, cached */
	dsa_pointer tdc_dp;        /* -> TupleDataCollection backing canonical rows */
	dsa_pointer row_refs_dp;   /* optional segment row-reference sidecar */
	uint32_t    row_ref_capacity;

	/* mutator-side guard. Insert and lookup-then-insert both take this. */
	slock_t    mutex;

	uint32_t   _pad;

	/* Trailing entries[capacity]. See AggregateHashTableAllocSize(). */
	AggHtEntry entries[1];
};

struct HashAggSpilledBatch
{
	buffer::YaapSpillExtent extent;
	dsa_pointer next_dp;
	uint32_t    row_count;
	bool        is_distinct;
};

struct HashAggPartition
{
	LWLock      mutex;
	dsa_pointer aht_dp;
	dsa_pointer tdc_dp;
	dsa_pointer segment_arena_dp;
	uint32_t    segment_arena_id;
	dsa_pointer segment_first_desc_dp;
	dsa_pointer segment_desc_dp;
	uint32_t    segment_id;
	uint32_t    segment_generation;
	uint32_t    segment_row_count;
	bool        segment_backed;
	bool        combine_done;
	bool        all_spilled;
	uint8_t     _segment_pad[1];
	dsa_pointer local_spill_head_dp;
	dsa_pointer flat_spill_extent_dp;
};

static constexpr uint16_t kHashAggMaxDistinctAggs = 8;

struct HashAggSharedPayload
{
	uint32_t    partition_count;
	uint32_t    partition_mask;
	uint32_t    max_groups;
	uint32_t    local_state_slot_count;
	uint32_t    perfect_hash_capacity;
	bool        finalized;
	uint8_t     _pad[1];
	uint16_t    distinct_agg_count;
	uint16_t    distinct_agg_indices[kHashAggMaxDistinctAggs];
	pg_atomic_uint32 source_partition_next;
	dsa_pointer layout_dp;      /* TupleDataLayout for grouped output rows */
	dsa_pointer partitions_dp;  /* HashAggPartition[partition_count] */
	dsa_pointer distinct_layout_dp; /* TupleDataLayout for COUNT(DISTINCT) #0, optional */
	dsa_pointer distinct_partitions_dp; /* HashAggPartition[partition_count] #0, optional */
	dsa_pointer distinct_layout_dps[kHashAggMaxDistinctAggs];
	dsa_pointer distinct_partitions_dps[kHashAggMaxDistinctAggs];
	dsa_pointer local_partitions_registry_dp; /* dsa_pointer[local_state_slot_count] */
	dsa_pointer publication_dp; /* YaapSegmentPublicationDirectory, optional */
	pg_atomic_uint32 combine_partitions_done;
	pg_atomic_uint32 distinct_saw_input;
};

struct PerfectHashAggSharedPayload
{
	uint32_t    max_groups;
	uint32_t    local_state_slot_count;
	uint32_t    perfect_hash_capacity;
	bool        finalized;
	uint8_t     _pad[3];
	dsa_pointer global_tdc_dp;                /* TupleDataCollection */
	dsa_pointer segment_arena_dp;
	dsa_pointer segment_desc_dp;
	uint32_t    segment_id;
	uint32_t    segment_generation;
	bool        segment_backed;
	uint8_t     _segment_pad[3];
	dsa_pointer global_index_dp;              /* uint32_t[perfect_hash_capacity] */
	dsa_pointer local_partitions_registry_dp; /* dsa_pointer[local_state_slot_count] */
};

struct AggregateHashTableBatchProbeInput
{
	uint16_t row_idx;
	uint64_t hash;
};

struct AggregateHashTableBatchProbeResult
{
	uint16_t row_idx;
	uint32_t canonical_row_idx;
	bool inserted;
};

/*
 * Allocation size. Use with dsa_allocate0; then call AggregateHashTableInit
 * to overwrite the zero-init row_index fields with AHT_INVALID_ROW_INDEX.
 */
inline uint16_t
AggregateHashTableSalt(uint64_t hash)
{
	return static_cast<uint16_t>(hash >> 48);
}

inline uint32_t
AggregateHashTableProbeStep(uint64_t hash)
{
	return static_cast<uint32_t>((hash >> 59) | UINT64CONST(1));
}

inline size_t
AggregateHashTableAllocSize(uint32_t capacity)
{
	Assert(capacity > 0 && (capacity & (capacity - 1)) == 0);
	return offsetof(AggregateHashTable, entries) +
	       static_cast<size_t>(capacity) * sizeof(AggHtEntry);
}

/*
 * Choose AHT capacity for a given expected max distinct group count.
 * Returns the next power of two at roughly DuckDB's 1.5x load headroom.
 */
uint32_t AggregateHashTableChooseCapacity(uint32_t max_groups);

uint32_t HashAggChoosePartitionCount(uint32_t worker_count, uint32_t row_width);

uint32_t HashAggPartitionIndex(uint64_t hash, uint32_t partition_mask);

uint32_t HashAggPartitionShift(uint32_t partition_mask);

/*
 * Initialize an already-zeroed AHT in place. Sets capacity / mask /
 * spinlock, publishes the backing TupleDataCollection pointer, and overwrites
 * entries[] with AHT_EMPTY_ENTRY_VALUE.
 */
void AggregateHashTableInit(AggregateHashTable *aht,
						 uint32_t capacity,
							 dsa_pointer tdc_dp = InvalidDsaPointer);

void AggregateHashTableEnableSegmentRefs(dsa_area *dsa,
										 AggregateHashTable *aht,
										 uint32_t row_capacity);

bool AggregateHashTableRecordSegmentRow(dsa_area *dsa,
										 AggregateHashTable *aht,
										 uint32_t row_index,
										 dsa_pointer arena_dp,
										 dsa_pointer segment_desc_dp,
										 const buffer::YaapSegmentHandle &segment,
										 uint32_t segment_row_index = UINT32_MAX);

void AggregateHashTableCopySegmentRefs(dsa_area *dsa,
										const AggregateHashTable *src,
										AggregateHashTable *dst);

const uint8_t *AggregateHashTableResolveRow(dsa_area *dsa,
										 const AggregateHashTable *aht,
										 const TupleDataCollection *flat_tdc,
										 uint32_t row_index,
										 dsa_pointer arena_dp);

void AggregateHashTableRehash(AggregateHashTable *aht,
                              TupleDataCollection *tdc,
                              const TupleDataLayout *layout);

void AggregateHashTableRehashSegmented(AggregateHashTable *aht,
                                       dsa_area *dsa,
                                       dsa_pointer arena_dp,
                                       TupleDataCollection *flat_tdc,
                                       const TupleDataLayout *layout);

bool AggregateHashTableShouldResize(const AggregateHashTable *aht,
                                    TupleDataCollection *tdc);

/*
 * Lookup-or-insert: given group_row_ptr (a fully-Scattered row in tdc that
 * the caller pre-allocated via TupleDataCollectionAppendRow), find an
 * existing matching group or claim this entry as the new group.
 *
 * Inputs:
 *   - aht, tdc, layout: hash table, backing collection, row schema.
 *   - group_row_idx: index returned by AppendRow for the candidate row.
 *   - group_row_ptr: pointer returned by AppendRow (already Scattered with
 *                    group col values; agg slots zero from dsa_allocate0).
 *   - hash:         FNV-1a over the group cols (caller computes via
 *                   HashGroup or per-row equivalent). Full 64-bit value;
 *                   AHT narrows internally for slot index and salt.
 *
 * Outputs:
 *   - *out_existing_row_idx: the canonical row index for this group. If
 *     equal to group_row_idx, the caller's row was inserted (claim); else
 *     a pre-existing row matched and the caller's row is now garbage at the
 *     tail of the TDC (acceptable v1 waste — fixed at Q3+ via probe-first).
 *
 * Returns true if a NEW group was inserted (caller's row is canonical),
 * false if an EXISTING group matched (caller must Combine into existing).
 *
 * Thread-safe under the spinlock. On AHT-full, elog(ERROR).
 */
bool AggregateHashTableFindOrInsert(AggregateHashTable *aht,
                                    TupleDataCollection *tdc,
                                    const TupleDataLayout *layout,
                                    uint32_t group_row_idx,
                                    const uint8_t *group_row_ptr,
                                    uint64_t hash,
                                    uint32_t *out_existing_row_idx);

void AggregateHashTableFindOrInsertBatch(AggregateHashTable *aht,
                                         TupleDataCollection *tdc,
                                         const TupleDataLayout *layout,
                                         PipelineChunk &chunk,
                                         const AggregateHashTableBatchProbeInput *inputs,
                                         uint16_t count,
                                         AggregateHashTableBatchProbeResult *results,
                                         dsa_area *segment_dsa = nullptr,
                                         dsa_pointer segment_arena_dp = InvalidDsaPointer);

bool AggregateHashTableFindOrInsertSegmented(AggregateHashTable *aht,
									 dsa_area *dsa,
									 dsa_pointer arena_dp,
									 buffer::YaapBufferSharedState *buffer_state,
									 buffer::YaapSegmentedTdc *segmented_tdc,
									 uint32_t *row_count,
									 const TupleDataLayout *layout,
									 PipelineChunk &chunk,
									 uint16_t input_row_idx,
									 uint64_t hash,
									 TupleDataCollection **row_store,
									 uint8_t **row);

/*
 * Atomic combine: probe AHT for a row matching src_row's group cols; on
 * miss, append a new canonical row to tdc, copy group cols into it, and
 * mark it claimed; on hit, locate the existing canonical row. Either way,
 * merge src_row's aggregate state into the canonical row via
 * CombineAggregates(layout, ...).
 *
 * Bug P: serializes probe + (optional) append + group-col copy + agg merge
 * under aht->mutex so concurrent COMBINE workers cannot strand a
 * partially-populated row at the tail of the global TDC. Replaces the
 * pre-Bug-P pattern in PhysicalHashAggregate::Combine that did
 * speculative AppendRow → FindOrInsert → RollbackLastAppend (rollback
 * was racy under wake-on-pop).
 *
 * Caller MUST NOT hold aht->mutex. CombineAggregates() is invoked while
 * the mutex is held; for v1 (single global AHT) this also serializes
 * canonical-row aggregate updates — necessary to prevent lost-update
 * races on the same group across workers.
 */
void AggregateHashTableCombineRow(AggregateHashTable *aht,
                                  TupleDataCollection *tdc,
                                  const TupleDataLayout *layout,
								  const TupleDataCollection *src_tdc,
                                  const uint8_t *src_row,
                                  uint64_t hash);

/* Combine into a segmented canonical-row store.  row_index is the stable
 * global AHT row id; the segmented writer supplies the physical segment and
 * per-segment row id. */
void AggregateHashTableCombineRowSegmented(AggregateHashTable *aht,
									 dsa_area *dsa,
									 dsa_pointer arena_dp,
									 buffer::YaapBufferSharedState *buffer_state,
									 buffer::YaapSegmentedTdc *segmented_tdc,
									 uint32_t *row_count,
									 const TupleDataLayout *layout,
									 const TupleDataCollection *src_tdc,
									 const uint8_t *src_row,
									 uint64_t hash);

/* Batched exclusive-owner combine helpers (caller holds partition LWLock and
 * ensures AHT/TDC headroom for up to `count` inserts). Prefetching hides DRAM
 * latency on large hash tables and avoids per-row spinlock / DSA resolution. */
void AggregateHashTableCombineRowBatchFlat(AggregateHashTable *aht,
										   TupleDataCollection *tdc,
										   const TupleDataLayout *layout,
										   const TupleDataCollection *src_tdc,
										   uint32_t start_row,
										   uint32_t count,
										   const uint64_t *hashes,
										   uint8_t *inserted_out = nullptr,
										   bool src_rows_known_unique = false);

void AggregateHashTableCombineRowBatchSegmented(AggregateHashTable *aht,
												dsa_area *dsa,
												dsa_pointer arena_dp,
												buffer::YaapBufferSharedState *buffer_state,
												buffer::YaapSegmentedTdc *segmented_tdc,
												uint32_t *row_count,
												const TupleDataLayout *layout,
												const TupleDataCollection *src_tdc,
												uint32_t start_row,
												uint32_t count,
												const uint64_t *hashes,
												bool src_rows_known_unique = false);

}  /* namespace pipeline */
}  /* namespace pg_yaap */
