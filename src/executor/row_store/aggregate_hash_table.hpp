#pragma once

/*
 * row_store/aggregate_hash_table.hpp
 *
 * Shared-memory-resident Swiss16 open-addressing hash table mapping group-by
 * tuples to row indices in a flat TupleDataCollection or segmented
 * row-reference table.
 *
 * Contiguous layout within a single shared-memory allocation (8-byte aligned):
 *   [ AggregateHashTable header (sizeof(AggregateHashTable), 8-byte aligned) ]
 *   [ uint16_t fingerprints[capacity + AHT_GROUP_WIDTH] (8-slot mirrored tail) ]
 *   [ uint32_t row_indices[capacity] ]
 *
 * Empty slots store AHT_EMPTY_FP (0xFFFF). Hash tags in [0x0000, 0xFFFE]
 * provide 16-bit fingerprints for 8-wide SIMD (NEON/SSE2) group probing with
 * triangular probing at up to 80% load factor.
 */

#include <bit>
#include <cstddef>
#include <cstdint>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif

#include "buffer_manager/yaap_segment_row_refs.hpp"
#include "common/exec_host_runtime.hpp"
#include "common/pipeline_types.hpp"
#include "common/yaap_atomics.hpp"
#include "row_store/tuple_data_collection.hpp"
#include "row_store/tuple_data_layout.hpp"
#include "row_store/yaap_segmented_tdc.hpp"

namespace pg_yaap {
namespace pipeline {

static constexpr uint32_t AHT_INVALID_ROW_INDEX = UINT32_MAX;
static constexpr uint16_t AHT_EMPTY_FP = 0xFFFFu;
static constexpr uint32_t AHT_GROUP_WIDTH = 8u;

struct alignas(8) AggregateHashTable
{
	/* immutable after Init */
	uint32_t         capacity;       /* power of two >= AHT_GROUP_WIDTH; mask = capacity - 1 */
	uint32_t         capacity_mask;  /* capacity - 1, cached */
	YaapShmemPtr     tdc_dp;         /* -> TupleDataCollection backing canonical rows */
	YaapShmemPtr     row_refs_dp;    /* optional segment row-reference sidecar */
	uint32_t         row_ref_capacity;
	uint32_t         _pad;

	/* mutator-side guard. Uses YaapSharedRwLock (never spinlock) because
	 * insert/combine paths may allocate from shared memory, evict segments,
	 * or throw C++ exceptions. */
	YaapSharedRwLock mutex;
};
static_assert(sizeof(AggregateHashTable) % 8 == 0,
              "AggregateHashTable header must be 8-byte aligned");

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
	YAAP_ASSERT(slot < aht->capacity);
	YAAP_ASSERT(fp != AHT_EMPTY_FP);
	YAAP_ASSERT(row_idx != AHT_INVALID_ROW_INDEX);
	uint16_t *fps = AggregateHashTableFingerprints(aht);
	fps[slot] = fp;
	if (YAAP_UNLIKELY(slot < AHT_GROUP_WIDTH))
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
	YAAP_ASSERT(capacity >= AHT_GROUP_WIDTH && (capacity & (capacity - 1)) == 0);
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
	return bits & UINT64_C(0x8080808080808080);
#elif defined(__SSE2__)
	__m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i *>(group_ptr));
	__m128i eq = _mm_cmpeq_epi16(v, _mm_set1_epi16(static_cast<short>(tag)));
	return static_cast<uint64_t>(_mm_movemask_epi8(eq)) & UINT64_C(0x5555);
#else
	uint64_t mask = 0;
	for (uint32_t k = 0; k < AHT_GROUP_WIDTH; ++k)
	{
		if (group_ptr[k] == tag)
			mask |= (UINT64_C(1) << k);
	}
	return mask;
#endif
}

inline uint32_t
AhtSwiss16FirstLane(uint64_t mask)
{
	YAAP_ASSERT(mask != 0);
#if defined(__ARM_NEON) || defined(__aarch64__)
	return static_cast<uint32_t>(std::countr_zero(mask)) >> 3;
#elif defined(__SSE2__)
	return static_cast<uint32_t>(std::countr_zero(mask)) >> 1;
#else
	return static_cast<uint32_t>(std::countr_zero(mask));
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

uint32_t AggregateHashTableChooseCapacity(uint32_t max_groups);

void AggregateHashTableInit(AggregateHashTable *aht,
                            uint32_t capacity,
                            YaapShmemPtr tdc_dp = kInvalidShmemPtr);

void AggregateHashTableEnableSegmentRefs(YaapShmemArea *dsa,
                                         AggregateHashTable *aht,
                                         uint32_t row_capacity,
                                         YaapShmemPtr budget_dp = kInvalidShmemPtr);

bool AggregateHashTableRecordSegmentRow(YaapShmemArea *dsa,
                                        AggregateHashTable *aht,
                                        uint32_t row_index,
                                        YaapShmemPtr arena_dp,
                                        YaapShmemPtr segment_desc_dp,
                                        const buffer::YaapSegmentHandle &segment,
                                        uint32_t segment_row_index = UINT32_MAX);

const uint8_t *AggregateHashTableResolveRow(YaapShmemArea *dsa,
                                            const AggregateHashTable *aht,
                                            const TupleDataCollection *flat_tdc,
                                            uint32_t row_index,
                                            YaapShmemPtr arena_dp);

void AggregateHashTableRehash(AggregateHashTable *aht,
                              TupleDataCollection *tdc,
                              const TupleDataLayout *layout);

void AggregateHashTableRehashSegmented(AggregateHashTable *aht,
                                       YaapShmemArea *dsa,
                                       YaapShmemPtr arena_dp,
                                       TupleDataCollection *flat_tdc,
                                       const TupleDataLayout *layout);

bool AggregateHashTableShouldResize(const AggregateHashTable *aht,
                                    TupleDataCollection *tdc);

void AggregateHashTableFindOrInsertBatch(AggregateHashTable *aht,
                                         TupleDataCollection *tdc,
                                         const TupleDataLayout *layout,
                                         PipelineChunk &chunk,
                                         const AggregateHashTableBatchProbeInput *inputs,
                                         uint16_t count,
                                         AggregateHashTableBatchProbeResult *results,
                                         YaapShmemArea *segment_dsa = nullptr,
                                         YaapShmemPtr segment_arena_dp = kInvalidShmemPtr);

uint16_t AggregateHashTableProbeOnlyBatch(const AggregateHashTable *aht,
                                          const TupleDataCollection *tdc,
                                          const TupleDataLayout *layout,
                                          const PipelineChunk &chunk,
                                          const AggregateHashTableBatchProbeInput *inputs,
                                          uint16_t count,
                                          AggregateHashTableBatchProbeResult *results);

bool AggregateHashTableFindOrInsertSegmented(AggregateHashTable *aht,
                                             YaapShmemArea *dsa,
                                             YaapShmemPtr arena_dp,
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
                                  YaapShmemArea *dsa = nullptr);

void AggregateHashTableCombineRowBatchFlat(AggregateHashTable *aht,
                                           TupleDataCollection *tdc,
                                           const TupleDataLayout *layout,
                                           const TupleDataCollection *src_tdc,
                                           uint32_t start_row,
                                           uint32_t count,
                                           const uint64_t *hashes,
                                           uint8_t *inserted_out = nullptr,
                                           bool src_rows_known_unique = false,
                                           YaapShmemArea *dsa = nullptr);

void AggregateHashTableCombineRowBatchSegmented(AggregateHashTable *aht,
                                                YaapShmemArea *dsa,
                                                YaapShmemPtr arena_dp,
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
