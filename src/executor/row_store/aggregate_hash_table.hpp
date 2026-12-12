#pragma once

/*
 * row_store/aggregate_hash_table.hpp
 *
 * DSA-resident Swiss16 open-addressing hash table mapping group-by tuples to
 * row indices in a flat TupleDataCollection or segmented row-reference table.
 *
 * Contiguous layout within a single DSA allocation:
 *   [ AggregateHashTable header (16-byte aligned) ]
 *   [ uint16_t fingerprints[capacity + AHT_GROUP_WIDTH] (8-slot mirrored tail) ]
 *   [ uint32_t row_indices[capacity] ]
 *
 * Empty slots store AHT_EMPTY_FP (0xFFFF). Hash tags in [0x0000, 0xFFFE]
 * provide 16-bit fingerprints for 8-wide SIMD (NEON/SSE2) group probing with
 * triangular probing at up to 80% load factor.
 */

extern "C" {
#include "postgres.h"
#include "storage/spin.h"
#include "storage/lwlock.h"
#include "utils/dsa.h"
}

#include <cstdint>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif

#include "row_store/tuple_data_collection.hpp"
#include "row_store/tuple_data_layout.hpp"
#include "buffer_manager/yaap_segment_row_refs.hpp"
#include "buffer_manager/yaap_segmented_tdc.hpp"
#include "common/pipeline_types.hpp"

namespace pg_yaap {
namespace pipeline {

static constexpr uint32_t AHT_INVALID_ROW_INDEX = UINT32_MAX;
static constexpr uint16_t AHT_EMPTY_FP = 0xFFFFu;
static constexpr uint32_t AHT_GROUP_WIDTH = 8u;

struct alignas(16) AggregateHashTable
{
	/* immutable after Init */
	uint32_t    capacity;       /* power of two >= AHT_GROUP_WIDTH; mask = capacity - 1 */
	uint32_t    capacity_mask;  /* capacity - 1, cached */
	dsa_pointer tdc_dp;         /* -> TupleDataCollection backing canonical rows */
	dsa_pointer row_refs_dp;    /* optional segment row-reference sidecar */
	uint32_t    row_ref_capacity;

	/* mutator-side guard. Insert and lookup-then-insert both take this. */
	slock_t     mutex;

	uint32_t    _pad;
};
static_assert(sizeof(AggregateHashTable) % 16 == 0,
              "AggregateHashTable header must be 16-byte aligned");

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
static_assert(sizeof(HashAggBypassSlabHeader) == 16, "HashAggBypassSlabHeader must be 16 bytes");

struct HashAggBypassBlock
{
	dsa_pointer         next_dp;
	uint64_t            _pad;
	TupleDataCollection tdc;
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
	bool        bypass_local_aht;
	dsa_pointer local_spill_head_dp;
	dsa_pointer flat_spill_extent_dp;
	dsa_pointer bypass_head_dp;
	dsa_pointer bypass_tail_dp;
	uint32_t    bypass_row_count;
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
	dsa_pointer layout_dp;      /* TupleDataLayout for grouped output rows */
	dsa_pointer partitions_dp;  /* HashAggPartition[partition_count] */
	dsa_pointer distinct_layout_dp; /* TupleDataLayout for COUNT(DISTINCT) #0, optional */
	dsa_pointer distinct_partitions_dp; /* HashAggPartition[partition_count] #0, optional */
	dsa_pointer distinct_agg_indices_dp;    /* uint16_t[distinct_agg_count] */
	dsa_pointer distinct_layout_dps_dp;     /* dsa_pointer[distinct_agg_count] */
	dsa_pointer distinct_partitions_dps_dp; /* dsa_pointer[distinct_agg_count] */
	dsa_pointer local_partitions_registry_dp; /* dsa_pointer[local_state_slot_count] */
	dsa_pointer local_bypass_slabs_dp;        /* dsa_pointer[local_state_slot_count] */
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
	bool        segment_retired;
	uint8_t     _segment_pad[2];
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

inline uint16_t *
AggregateHashTableFingerprints(AggregateHashTable *aht)
{
	return reinterpret_cast<uint16_t *>(
		reinterpret_cast<uint8_t *>(aht) + sizeof(AggregateHashTable));
}

inline const uint16_t *
AggregateHashTableFingerprints(const AggregateHashTable *aht)
{
	return reinterpret_cast<const uint16_t *>(
		reinterpret_cast<const uint8_t *>(aht) + sizeof(AggregateHashTable));
}

inline uint32_t *
AggregateHashTableRowIndices(AggregateHashTable *aht)
{
	return reinterpret_cast<uint32_t *>(
		reinterpret_cast<uint8_t *>(aht) +
		sizeof(AggregateHashTable) +
		(static_cast<size_t>(aht->capacity) + AHT_GROUP_WIDTH) * sizeof(uint16_t));
}

inline const uint32_t *
AggregateHashTableRowIndices(const AggregateHashTable *aht)
{
	return reinterpret_cast<const uint32_t *>(
		reinterpret_cast<const uint8_t *>(aht) +
		sizeof(AggregateHashTable) +
		(static_cast<size_t>(aht->capacity) + AHT_GROUP_WIDTH) * sizeof(uint16_t));
}

inline void
AggregateHashTableSetSlot(AggregateHashTable *aht,
                          uint32_t slot,
                          uint16_t fp,
                          uint32_t row_idx)
{
	Assert(slot < aht->capacity);
	Assert(fp != AHT_EMPTY_FP);
	Assert(row_idx != AHT_INVALID_ROW_INDEX);
	uint16_t *fps = AggregateHashTableFingerprints(aht);
	fps[slot] = fp;
	if (unlikely(slot < AHT_GROUP_WIDTH))
		fps[slot + aht->capacity] = fp;
	AggregateHashTableRowIndices(aht)[slot] = row_idx;
}

inline uint16_t
AggregateHashTableSalt(uint64_t hash)
{
	const uint16_t tag = static_cast<uint16_t>(hash >> 48);
	return tag == AHT_EMPTY_FP ? static_cast<uint16_t>(0xFFFEu) : tag;
}

inline size_t
AggregateHashTableAllocSize(uint32_t capacity)
{
	Assert(capacity >= AHT_GROUP_WIDTH && (capacity & (capacity - 1)) == 0);
	return sizeof(AggregateHashTable) +
	       (static_cast<size_t>(capacity) + AHT_GROUP_WIDTH) * sizeof(uint16_t) +
	       static_cast<size_t>(capacity) * sizeof(uint32_t);
}

inline bool
AggregateHashTableNeedsResizeForCount(uint32_t capacity, uint64_t row_count)
{
	return row_count * 5u >= static_cast<uint64_t>(capacity) * 4u;
}

/*
 * Software prefetch for 16-byte Swiss16 fingerprint groups.
 * Intentionally skipped on AArch64: microbenchmarks on Apple Silicon (M-series)
 * show its wide out-of-order window and hardware prefetcher absorb the 8-lane
 * probe latency, making explicit `prfm` instruction issue net-negative.
 */
inline void
AggregateHashTablePrefetchGroup(const AggregateHashTable *aht, uint32_t slot)
{
#if (defined(__GNUC__) || defined(__clang__)) && !defined(__aarch64__)
	__builtin_prefetch(&AggregateHashTableFingerprints(aht)[slot], 0, 1);
#else
	(void) aht;
	(void) slot;
#endif
}

inline uint64_t
AhtSwiss16MatchMask(const uint16_t *group_ptr, uint16_t tag)
{
#if defined(__ARM_NEON) || defined(__aarch64__)
	uint16x8_t v = vld1q_u16(group_ptr);
	uint16x8_t eq = vceqq_u16(v, vdupq_n_u16(tag));
	uint8x8_t narrow = vmovn_u16(eq);
	uint64_t bits = vget_lane_u64(vreinterpret_u64_u8(narrow), 0);
	return bits & UINT64CONST(0x8080808080808080);
#elif defined(__SSE2__)
	__m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i *>(group_ptr));
	__m128i eq = _mm_cmpeq_epi16(v, _mm_set1_epi16(static_cast<short>(tag)));
	return static_cast<uint64_t>(_mm_movemask_epi8(eq)) & UINT64CONST(0x5555);
#else
	uint64_t mask = 0;
	for (uint32_t k = 0; k < AHT_GROUP_WIDTH; ++k)
	{
		if (group_ptr[k] == tag)
			mask |= (UINT64CONST(1) << k);
	}
	return mask;
#endif
}

inline uint32_t
AhtSwiss16FirstLane(uint64_t mask)
{
	Assert(mask != 0);
#if defined(__ARM_NEON) || defined(__aarch64__)
	return static_cast<uint32_t>(__builtin_ctzll(mask)) >> 3;
#elif defined(__SSE2__)
	return static_cast<uint32_t>(__builtin_ctzll(mask)) >> 1;
#else
	return static_cast<uint32_t>(__builtin_ctzll(mask));
#endif
}

/*
 * Probe Swiss16 groups for `hash` using caller-supplied `match_existing(row_idx)`
 * predicate, or claim the first empty slot via `claim_empty(slot, tag)` when
 * absent. Encapsulates triangular group probing so callers never duplicate
 * Swiss16 layout arithmetic.
 */
template <typename MatchFn, typename ClaimEmptyFn>
inline bool
AggregateHashTableProbeOrClaimSlot(AggregateHashTable *aht,
                                   uint64_t hash,
                                   MatchFn &&match_existing,
                                   ClaimEmptyFn &&claim_empty)
{
	const uint32_t mask = aht->capacity_mask;
	const uint32_t max_groups = aht->capacity >> 3;
	const uint16_t *const fps = AggregateHashTableFingerprints(aht);
	const uint32_t *const idxs = AggregateHashTableRowIndices(aht);
	const uint16_t tag = AggregateHashTableSalt(hash);
	uint32_t pos = static_cast<uint32_t>(hash) & mask;
	uint32_t jump = 0;

	for (uint32_t g = 0; g < max_groups; ++g)
	{
		uint64_t m = AhtSwiss16MatchMask(fps + pos, tag);
		while (m != 0)
		{
			const uint32_t slot = (pos + AhtSwiss16FirstLane(m)) & mask;
			if (match_existing(idxs[slot]))
				return true;
			m &= m - 1u;
		}
		const uint64_t em = AhtSwiss16MatchMask(fps + pos, AHT_EMPTY_FP);
		if (em != 0)
		{
			const uint32_t slot = (pos + AhtSwiss16FirstLane(em)) & mask;
			claim_empty(slot, tag);
			return true;
		}
		jump += AHT_GROUP_WIDTH;
		pos = (pos + jump) & mask;
	}
	return false;
}

/*
 * Choose AHT capacity for a given expected max distinct group count.
 * Returns the next power of two at 1.25x headroom for Swiss16's 80% max load.
 */
uint32_t AggregateHashTableChooseCapacity(uint32_t max_groups);

uint32_t HashAggChoosePartitionCount(uint32_t worker_count, uint32_t row_width);

uint32_t HashAggPartitionIndex(uint64_t hash, uint32_t partition_mask);

uint32_t HashAggPartitionShift(uint32_t partition_mask);

/*
 * Initialize an already-zeroed AHT in place. Sets capacity / mask /
 * spinlock, publishes the backing TupleDataCollection pointer, and fills
 * fingerprints[capacity + AHT_GROUP_WIDTH] with AHT_EMPTY_FP.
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

void AggregateHashTableCombineRow(AggregateHashTable *aht,
                                  TupleDataCollection *tdc,
                                  const TupleDataLayout *layout,
                                  const TupleDataCollection *src_tdc,
                                  const uint8_t *src_row,
                                  uint64_t hash,
                                  dsa_area *dsa = nullptr);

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

void AggregateHashTableCombineRowBatchFlat(AggregateHashTable *aht,
                                           TupleDataCollection *tdc,
                                           const TupleDataLayout *layout,
                                           const TupleDataCollection *src_tdc,
                                           uint32_t start_row,
                                           uint32_t count,
                                           const uint64_t *hashes,
                                           uint8_t *inserted_out = nullptr,
                                           bool src_rows_known_unique = false,
                                           dsa_area *dsa = nullptr);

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

void AggregateHashTableRehashDirectPacked(AggregateHashTable *aht,
                                          TupleDataCollection *const *seg_stores,
                                          uint32_t seg_count,
                                          const TupleDataLayout *layout);

void AggregateHashTableCombineBatchDirectPacked(AggregateHashTable *aht,
                                                dsa_area *dsa,
                                                dsa_pointer arena_dp,
                                                buffer::YaapBufferSharedState *buffer_state,
                                                buffer::YaapSegmentedTdc *segmented_tdc,
                                                TupleDataCollection **seg_stores,
                                                buffer::YaapSharedSegmentReadLease *seg_leases,
                                                uint32_t *seg_count,
                                                uint32_t max_segs,
                                                uint32_t *row_count,
                                                const TupleDataLayout *layout,
                                                const TupleDataCollection *src_tdc,
                                                uint32_t start_row,
                                                uint32_t count,
                                                const uint64_t *hashes,
                                                bool src_rows_known_unique = false);

}  /* namespace pipeline */
}  /* namespace pg_yaap */
