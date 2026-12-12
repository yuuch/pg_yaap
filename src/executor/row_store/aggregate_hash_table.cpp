/*
 * row_store/aggregate_hash_table.cpp
 *
 * Swiss16 open-addressing hash table over flat or segmented
 * TupleDataCollection stores with 8-wide SIMD (NEON/SSE2) group probing.
 */

#include "row_store/aggregate_hash_table.hpp"
#include "buffer_manager/yaap_segment_row_refs.hpp"

extern "C" {
#include "postgres.h"
#include "utils/elog.h"
}

#include <cstring>

#include "row_store/tuple_data_ops.hpp"
#include "row_store/tuple_data_jit.hpp"

namespace pg_yaap {
namespace pipeline {

namespace {

static void
CopyGroupColumns(const TupleDataLayout *layout,
                 const TupleDataCollection *src_tdc,
                 const uint8_t *src_row,
                 TupleDataCollection *dst_tdc,
                 uint8_t *dst_row)
{
	for (uint16_t col_idx = 0; col_idx < layout->column_count; ++col_idx)
	{
		const TdcColumnDesc &col = layout->columns[col_idx];
		if (TupleDataLayoutColumnIsNull(layout, src_row, col_idx))
		{
			std::memset(dst_row + col.offset, 0, col.width);
			continue;
		}
		if (col.kind != TdcColumnKind::STRING_REF)
		{
			std::memcpy(dst_row + col.offset, src_row + col.offset, col.width);
			continue;
		}

		TdcStringRef src_ref;
		std::memcpy(&src_ref, src_row + col.offset, sizeof(src_ref));
		const char *src_ptr = TdcStringRefDataPtr(src_ref,
			src_tdc != nullptr ? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(src_tdc)) : nullptr);
		TdcStringRef dst_ref;
		if ((src_ptr == nullptr && src_ref.len != 0) ||
			!TupleDataCollectionStoreStringBytes(dst_tdc, src_ptr, src_ref.len, &dst_ref))
			elog(ERROR, "pg_yaap: aggregate hash table string group copy failed");
		std::memcpy(dst_row + col.offset, &dst_ref, sizeof(dst_ref));
	}
	if (layout->validity_width > 0)
		std::memcpy(dst_row + TupleDataLayoutValidityOffset(layout),
			src_row + TupleDataLayoutValidityOffset(layout),
			layout->validity_width);
}

static bool
FindOrInsertLocked(AggregateHashTable *aht,
                   TupleDataCollection *tdc,
                   const TupleDataLayout *layout,
                   uint32_t group_row_idx,
                   const uint8_t *group_row_ptr,
                   uint64_t hash,
                   uint32_t *out_existing_row_idx)
{
	const uint16_t tag = AggregateHashTableSalt(hash);
	const uint32_t mask = aht->capacity_mask;
	const uint32_t max_groups = aht->capacity >> 3;
	uint16_t *const fps = AggregateHashTableFingerprints(aht);
	const uint32_t *const idxs = AggregateHashTableRowIndices(aht);
	uint32_t pos = static_cast<uint32_t>(hash) & mask;
	uint32_t jump = 0;

	for (uint32_t g = 0; g < max_groups; ++g)
	{
		uint64_t m = AhtSwiss16MatchMask(fps + pos, tag);
		while (m != 0)
		{
			const uint32_t slot = (pos + AhtSwiss16FirstLane(m)) & mask;
			const uint32_t existing_idx = idxs[slot];
			const uint8_t *existing_ptr = TupleDataCollectionGetRowConst(tdc, existing_idx);
			if (MatchGroupRow(layout, tdc, group_row_ptr, tdc, existing_ptr))
			{
				*out_existing_row_idx = existing_idx;
				return false;
			}
			m &= m - 1u;
		}
		const uint64_t em = AhtSwiss16MatchMask(fps + pos, AHT_EMPTY_FP);
		if (em != 0)
		{
			const uint32_t slot = (pos + AhtSwiss16FirstLane(em)) & mask;
			AggregateHashTableSetSlot(aht, slot, tag, group_row_idx);
			*out_existing_row_idx = group_row_idx;
			return true;
		}
		jump += AHT_GROUP_WIDTH;
		pos = (pos + jump) & mask;
	}

	ereport(ERROR,
	        (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
	         errmsg("pg_yaap: AggregateHashTable full (capacity=%u)",
	                aht->capacity)));
	pg_unreachable();
}

static inline bool
InsertUniqueSlot(AggregateHashTable *aht, uint64_t hash, uint32_t row_idx)
{
	const uint16_t tag = AggregateHashTableSalt(hash);
	const uint32_t mask = aht->capacity_mask;
	const uint32_t max_groups = aht->capacity >> 3;
	const uint16_t *const fps = AggregateHashTableFingerprints(aht);
	uint32_t pos = static_cast<uint32_t>(hash) & mask;
	uint32_t jump = 0;

	for (uint32_t g = 0; g < max_groups; ++g)
	{
		const uint64_t em = AhtSwiss16MatchMask(fps + pos, AHT_EMPTY_FP);
		if (em != 0)
		{
			const uint32_t slot = (pos + AhtSwiss16FirstLane(em)) & mask;
			AggregateHashTableSetSlot(aht, slot, tag, row_idx);
			return true;
		}
		jump += AHT_GROUP_WIDTH;
		pos = (pos + jump) & mask;
	}
	return false;
}

}  /* namespace */

uint32_t
AggregateHashTableChooseCapacity(uint32_t max_groups)
{
	constexpr uint32_t kMinCapacity = 32;
	constexpr uint32_t kMaxCapacity = 1u << 27;
	uint64_t needed = static_cast<uint64_t>(max_groups < 1 ? 1u : max_groups);
	needed = needed + (needed >> 2) + 1u;
	if (needed < kMinCapacity)
		needed = kMinCapacity;
	if (needed > kMaxCapacity)
		needed = kMaxCapacity;

	uint32_t pow2 = 1;
	while (pow2 < needed)
		pow2 <<= 1;
	return pow2;
}

uint32_t
HashAggChoosePartitionCount(uint32_t worker_count, uint32_t row_width)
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

uint32_t
HashAggPartitionIndex(uint64_t hash, uint32_t partition_mask)
{
	return static_cast<uint32_t>(hash >> HashAggPartitionShift(partition_mask)) & partition_mask;
}

uint32_t
HashAggPartitionShift(uint32_t partition_mask)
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

void
AggregateHashTableInit(AggregateHashTable *aht, uint32_t capacity, dsa_pointer tdc_dp)
{
	Assert(aht != nullptr);
	Assert(capacity >= AHT_GROUP_WIDTH && (capacity & (capacity - 1)) == 0);

	aht->capacity         = capacity;
	aht->capacity_mask    = capacity - 1u;
	aht->tdc_dp           = tdc_dp;
	aht->row_refs_dp      = InvalidDsaPointer;
	aht->row_ref_capacity = 0;
	SpinLockInit(&aht->mutex);
	aht->_pad = 0;

	/* Fill fingerprints[0 .. capacity + AHT_GROUP_WIDTH - 1] with AHT_EMPTY_FP (0xFFFF). */
	std::memset(AggregateHashTableFingerprints(aht),
	            0xFF,
	            (static_cast<size_t>(capacity) + AHT_GROUP_WIDTH) * sizeof(uint16_t));
}

void
AggregateHashTableEnableSegmentRefs(dsa_area *dsa, AggregateHashTable *aht,
                                    uint32_t row_capacity)
{
	if (dsa == nullptr || aht == nullptr || row_capacity == 0)
		ereport(ERROR, (errmsg("pg_yaap: invalid AHT segment reference parameters")));
	if (DsaPointerIsValid(aht->row_refs_dp))
		return;
	aht->row_refs_dp = buffer::YaapSegmentRowRefTableCreate(dsa, row_capacity);
	aht->row_ref_capacity = row_capacity;
}

bool
AggregateHashTableRecordSegmentRow(dsa_area *dsa, AggregateHashTable *aht,
                                   uint32_t row_index,
                                   dsa_pointer arena_dp,
                                   dsa_pointer segment_desc_dp,
                                   const buffer::YaapSegmentHandle &segment,
                                   uint32_t segment_row_index)
{
	if (aht == nullptr || !DsaPointerIsValid(aht->row_refs_dp))
		return true;
	auto *table = static_cast<buffer::YaapSegmentRowRefTable *>(
		dsa_get_address(dsa, aht->row_refs_dp));
	if (table == nullptr)
		return false;
	const uint32_t count = pg_atomic_read_u32(&table->count);
	if (row_index < count)
	{
		const auto *existing = buffer::YaapSegmentRowRefGet(dsa, table, row_index);
		return existing != nullptr && existing->segment.arena_id == segment.arena_id &&
			existing->segment.segment_id == segment.segment_id &&
			existing->segment.generation == segment.generation &&
			existing->row_index == (segment_row_index == UINT32_MAX ? row_index : segment_row_index);
	}
	if (row_index != count)
		return false;
	(void) arena_dp;
	auto *segment_desc = segment_desc_dp != InvalidDsaPointer
		? static_cast<buffer::YaapSharedSegmentDesc *>(dsa_get_address(dsa, segment_desc_dp))
		: nullptr;
	if (segment_desc == nullptr)
		return false;
	const auto ref_id = buffer::YaapSegmentRowRefAppend(dsa, table,
		buffer::YaapSegmentRowRef{segment,
			segment_row_index == UINT32_MAX ? row_index : segment_row_index});
	if (ref_id != buffer::YAAP_INVALID_SEGMENT_ROW_REF)
		aht->row_ref_capacity = table->capacity;
	return ref_id == row_index;
}

static inline const uint8_t *
ResolveSegmentedHitRowAndStore(dsa_area *dsa,
                               const AggregateHashTable *aht,
                               uint32_t row_index,
                               dsa_pointer arena_dp,
                               const TupleDataCollection **store_out)
{
	if (aht == nullptr || !DsaPointerIsValid(aht->row_refs_dp))
		return nullptr;
	const auto *table = static_cast<const buffer::YaapSegmentRowRefTable *>(
		dsa_get_address(dsa, aht->row_refs_dp));
	const auto *ref = buffer::YaapSegmentRowRefGet(dsa, table, row_index);
	if (ref == nullptr)
		return nullptr;
	const auto *arena = buffer::YaapSharedSegmentArenaResolve(dsa, arena_dp);
	const auto *segment = buffer::YaapSharedSegmentResolve(dsa, arena_dp, ref->segment);
	if (arena == nullptr || segment == nullptr ||
		segment->arena_id != ref->segment.arena_id ||
		segment->segment_id != ref->segment.segment_id ||
		segment->generation != ref->segment.generation ||
		segment->arena_id != arena->arena_id ||
		!DsaPointerIsValid(segment->payload_dp))
		return nullptr;
	const auto *store = static_cast<const TupleDataCollection *>(
		dsa_get_address(dsa, segment->payload_dp));
	if (store == nullptr ||
		ref->row_index >= pg_atomic_read_u32(const_cast<pg_atomic_uint32 *>(&store->row_count)))
		return nullptr;
	if (store_out != nullptr)
		*store_out = store;
	return TupleDataCollectionGetRowConst(store, ref->row_index);
}

void
AggregateHashTableCombineRowSegmented(AggregateHashTable *aht,
                                      dsa_area *dsa,
                                      dsa_pointer arena_dp,
                                      buffer::YaapBufferSharedState *buffer_state,
                                      buffer::YaapSegmentedTdc *segmented_tdc,
                                      uint32_t *row_count,
                                      const TupleDataLayout *layout,
                                      const TupleDataCollection *src_tdc,
                                      const uint8_t *src_row,
                                      uint64_t hash)
{
	if (aht == nullptr || dsa == nullptr || buffer_state == nullptr ||
		segmented_tdc == nullptr || row_count == nullptr || layout == nullptr ||
		src_tdc == nullptr || src_row == nullptr)
		ereport(ERROR, (errmsg("pg_yaap: invalid segmented hash aggregate combine state")));

	const uint16_t tag = AggregateHashTableSalt(hash);
	const uint32_t mask = aht->capacity_mask;
	const uint32_t max_groups = aht->capacity >> 3;
	const uint16_t *const fps = AggregateHashTableFingerprints(aht);
	const uint32_t *const idxs = AggregateHashTableRowIndices(aht);
	uint32_t pos = static_cast<uint32_t>(hash) & mask;
	uint32_t jump = 0;

	/* Partition owner serializes combine; appending may allocate or ERROR. */
	for (uint32_t g = 0; g < max_groups; ++g)
	{
		uint64_t m = AhtSwiss16MatchMask(fps + pos, tag);
		while (m != 0)
		{
			const uint32_t slot = (pos + AhtSwiss16FirstLane(m)) & mask;
			const uint32_t existing_index = idxs[slot];
			const TupleDataCollection *store = nullptr;
			const uint8_t *existing_row = ResolveSegmentedHitRowAndStore(
				dsa, aht, existing_index, arena_dp, &store);
			if (existing_row != nullptr && store != nullptr &&
				MatchGroupRow(layout, store, existing_row, src_tdc, src_row))
			{
				CombineAggregates(layout, const_cast<uint8_t *>(existing_row), src_row,
					const_cast<TupleDataCollection *>(store), src_tdc, dsa);
				return;
			}
			m &= m - 1u;
		}
		const uint64_t em = AhtSwiss16MatchMask(fps + pos, AHT_EMPTY_FP);
		if (em != 0)
		{
			const uint32_t slot = (pos + AhtSwiss16FirstLane(em)) & mask;
			const uint32_t global_row_index = *row_count;
			buffer::YaapSegmentedRowHandle handle;
			TupleDataCollection *store = nullptr;
			uint8_t *canonical_row = nullptr;
			if (!buffer::YaapSegmentedTdcAppendWithHeap(dsa, buffer_state, segmented_tdc,
				TupleDataCollectionRequiredHeapBytesForRow(layout, src_tdc, src_row),
				&handle, &store, &canonical_row) || store == nullptr)
			{
				ereport(ERROR, (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
							 errmsg("pg_yaap: segmented hash aggregate row append failed")));
			}
			/* A retired DSA segment can be reused with old payload bytes. Every
			 * newly claimed canonical row must start with zero aggregate state. */
			std::memset(canonical_row, 0, layout->row_width);
			CopyGroupColumns(layout, src_tdc, src_row, store, canonical_row);
			InitAggregateRowStates(layout, canonical_row);
			auto *segment = buffer::YaapSharedSegmentResolve(dsa, arena_dp, handle.segment);
			if (segment == nullptr || !AggregateHashTableRecordSegmentRow(dsa, aht,
				global_row_index, arena_dp, segment->self_dp, handle.segment, handle.row_index))
			{
				ereport(ERROR, (errmsg("pg_yaap: segmented hash aggregate row reference append failed")));
			}
			AggregateHashTableSetSlot(aht, slot, tag, global_row_index);
			++*row_count;
			CombineAggregates(layout, canonical_row, src_row, store, src_tdc, dsa);
			return;
		}
		jump += AHT_GROUP_WIDTH;
		pos = (pos + jump) & mask;
	}
	ereport(ERROR, (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
				 errmsg("pg_yaap: segmented hash aggregate AHT full (capacity=%u)",
						aht->capacity)));
}

void
AggregateHashTableCopySegmentRefs(dsa_area *dsa, const AggregateHashTable *src,
                                  AggregateHashTable *dst)
{
	if (src == nullptr || dst == nullptr || !DsaPointerIsValid(src->row_refs_dp))
		return;
	const auto *src_table = static_cast<const buffer::YaapSegmentRowRefTable *>(
		dsa_get_address(dsa, src->row_refs_dp));
	const uint32_t count = pg_atomic_read_u32(
		const_cast<pg_atomic_uint32 *>(&src_table->count));
	AggregateHashTableEnableSegmentRefs(dsa, dst, dst->row_ref_capacity > 0 ?
		dst->row_ref_capacity : src->row_ref_capacity);
	auto *dst_table = static_cast<buffer::YaapSegmentRowRefTable *>(
		dsa_get_address(dsa, dst->row_refs_dp));
	for (uint32_t i = 0; i < count; ++i)
	{
		const auto *ref = buffer::YaapSegmentRowRefGet(dsa, src_table, i);
		if (ref == nullptr || buffer::YaapSegmentRowRefAppend(dsa, dst_table, *ref) != i)
			ereport(ERROR, (errmsg("pg_yaap: AHT segmented reference copy failed at row %u", i)));
	}
}

const uint8_t *
AggregateHashTableResolveRow(dsa_area *dsa, const AggregateHashTable *aht,
                             const TupleDataCollection *flat_tdc,
                             uint32_t row_index, dsa_pointer arena_dp)
{
	if (aht != nullptr && DsaPointerIsValid(aht->row_refs_dp))
	{
		auto *table = static_cast<const buffer::YaapSegmentRowRefTable *>(
			dsa_get_address(dsa, aht->row_refs_dp));
		const auto *ref = buffer::YaapSegmentRowRefGet(dsa, table, row_index);
		if (ref == nullptr)
			return nullptr;
		auto *arena = buffer::YaapSharedSegmentArenaResolve(dsa, arena_dp);
		auto *segment = buffer::YaapSharedSegmentResolve(dsa, arena_dp, ref->segment);
		if (arena == nullptr || segment == nullptr || segment->arena_id != ref->segment.arena_id ||
			segment->segment_id != ref->segment.segment_id ||
			segment->generation != ref->segment.generation ||
			segment->arena_id != arena->arena_id)
			return nullptr;
		auto *store = static_cast<const TupleDataCollection *>(
			dsa_get_address(dsa, segment->payload_dp));
		if (store == nullptr || ref->row_index >= pg_atomic_read_u32(
			const_cast<pg_atomic_uint32 *>(&store->row_count)))
			return nullptr;
		return TupleDataCollectionGetRowConst(store, ref->row_index);
	}
	if (flat_tdc == nullptr || row_index >= pg_atomic_read_u32(
		const_cast<pg_atomic_uint32 *>(&flat_tdc->row_count)))
		return nullptr;
	return TupleDataCollectionGetRowConst(flat_tdc, row_index);
}

void
AggregateHashTableRehash(AggregateHashTable *aht,
                         TupleDataCollection *tdc,
                         const TupleDataLayout *layout)
{
	Assert(aht != nullptr && tdc != nullptr && layout != nullptr);

	std::memset(AggregateHashTableFingerprints(aht),
	            0xFF,
	            (static_cast<size_t>(aht->capacity) + AHT_GROUP_WIDTH) * sizeof(uint16_t));

	const uint32_t row_count = pg_atomic_read_u32(&tdc->row_count);
	for (uint32_t row_idx = 0; row_idx < row_count; ++row_idx)
	{
		const uint8_t *row_ptr = TupleDataCollectionGetRowConst(tdc, row_idx);
		const uint64_t hash = HashGroupRow(layout, tdc, row_ptr);
		if (unlikely(!InsertUniqueSlot(aht, hash, row_idx)))
			ereport(ERROR,
			        (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
			         errmsg("pg_yaap: AggregateHashTable rehash failed (capacity=%u)",
			                aht->capacity)));
	}
}

void
AggregateHashTableRehashSegmented(AggregateHashTable *aht, dsa_area *dsa,
                                  dsa_pointer arena_dp, TupleDataCollection *flat_tdc,
                                  const TupleDataLayout *layout)
{
	Assert(aht != nullptr && dsa != nullptr && flat_tdc != nullptr && layout != nullptr);

	std::memset(AggregateHashTableFingerprints(aht),
	            0xFF,
	            (static_cast<size_t>(aht->capacity) + AHT_GROUP_WIDTH) * sizeof(uint16_t));

	const auto *table = static_cast<const buffer::YaapSegmentRowRefTable *>(
		dsa_get_address(dsa, aht->row_refs_dp));
	const uint32_t row_count = pg_atomic_read_u32(&flat_tdc->row_count);
	for (uint32_t row_idx = 0; row_idx < row_count; ++row_idx)
	{
		const auto *ref = buffer::YaapSegmentRowRefGet(dsa, table, row_idx);
		if (ref == nullptr)
			ereport(ERROR, (errmsg("pg_yaap: segmented AHT row reference missing during rehash")));
		const auto segmented = buffer::YaapSegmentedRowHandle{ref->segment, ref->row_index};
		auto *store = buffer::YaapSegmentedTdcResolveStore(dsa, segmented, arena_dp);
		const uint8_t *row = buffer::YaapSegmentedTdcResolveRow(dsa, segmented, arena_dp);
		if (store == nullptr || row == nullptr)
			ereport(ERROR, (errmsg("pg_yaap: segmented AHT row unavailable during rehash")));
		const uint64_t hash = HashGroupRow(layout, store, row);
		if (unlikely(!InsertUniqueSlot(aht, hash, row_idx)))
			ereport(ERROR, (errmsg("pg_yaap: segmented AHT rehash failed")));
	}
}

bool
AggregateHashTableShouldResize(const AggregateHashTable *aht,
                               TupleDataCollection *tdc)
{
	Assert(aht != nullptr && tdc != nullptr);
	const uint32_t row_count = pg_atomic_read_u32(&tdc->row_count);
	return AggregateHashTableNeedsResizeForCount(aht->capacity, row_count);
}

bool
AggregateHashTableFindOrInsert(AggregateHashTable *aht,
                               TupleDataCollection *tdc,
                               const TupleDataLayout *layout,
                               uint32_t group_row_idx,
                               const uint8_t *group_row_ptr,
                               uint64_t hash,
                               uint32_t *out_existing_row_idx)
{
	Assert(aht != nullptr && tdc != nullptr && layout != nullptr);
	Assert(group_row_ptr != nullptr && out_existing_row_idx != nullptr);
	Assert(group_row_idx != AHT_INVALID_ROW_INDEX);

	AggregateHashTablePrefetchGroup(aht, static_cast<uint32_t>(hash) & aht->capacity_mask);
	uint32_t found_idx = AHT_INVALID_ROW_INDEX;
	SpinLockAcquire(&aht->mutex);
	const bool inserted = FindOrInsertLocked(aht,
		tdc,
		layout,
		group_row_idx,
		group_row_ptr,
		hash,
		&found_idx);
	SpinLockRelease(&aht->mutex);

	*out_existing_row_idx = found_idx;
	return inserted;
}

void
AggregateHashTableFindOrInsertBatch(AggregateHashTable *aht,
                                    TupleDataCollection *tdc,
                                    const TupleDataLayout *layout,
                                    PipelineChunk &chunk,
                                    const AggregateHashTableBatchProbeInput *inputs,
                                    uint16_t count,
                                    AggregateHashTableBatchProbeResult *results,
                                    dsa_area *segment_dsa,
                                    dsa_pointer segment_arena_dp)
{
	Assert(aht != nullptr && tdc != nullptr && layout != nullptr);
	Assert(inputs != nullptr && results != nullptr);
	Assert(count <= PIPELINE_DEFAULT_CHUNK_SIZE);

	const uint32_t capacity = aht->capacity;
	const uint32_t mask = aht->capacity_mask;
	const uint32_t max_groups = capacity >> 3;
	uint16_t *const __restrict fps = AggregateHashTableFingerprints(aht);
	uint32_t *const __restrict idxs = AggregateHashTableRowIndices(aht);

	if (segment_dsa == nullptr &&
		!DsaPointerIsValid(aht->row_refs_dp) &&
		layout->column_count == 1 &&
		(layout->columns[0].kind == TdcColumnKind::INT32 ||
		 layout->columns[0].kind == TdcColumnKind::INT64) &&
		!chunk.has_any_dictionary_on_slot(layout->columns[0].src_col_idx) &&
		!chunk.is_constant(layout->columns[0].src_col_idx))
	{
		bool has_unsupported_init_agg = false;
		bool needs_agg_init = false;
		const TdcAggregateDesc *aggs = layout->aggregates();
		for (uint16_t a = 0; a < layout->aggregate_count; ++a)
		{
			const TdcAggKind ak = aggs[a].kind;
			if (ak == TdcAggKind::GENERIC_CALLBACK || ak == TdcAggKind::LIST_AGG)
			{
				has_unsupported_init_agg = true;
				break;
			}
			if (ak == TdcAggKind::MIN_NUMERIC || ak == TdcAggKind::MAX_NUMERIC ||
				ak == TdcAggKind::MIN_STRING || ak == TdcAggKind::MAX_STRING)
			{
				needs_agg_init = true;
			}
		}
		if (!has_unsupported_init_agg)
		{
			const TdcColumnDesc &col = layout->columns[0];
			const uint32_t val_width = layout->validity_width;
			bool any_null = false;
			if (val_width > 0)
			{
				const auto *vm = chunk.try_validity(col.src_col_idx);
				if (vm != nullptr && !vm->all_valid)
				{
					for (uint16_t i = 0; i < count; ++i)
					{
						if (vm->row_is_null(inputs[i].row_idx))
						{
							any_null = true;
							break;
						}
					}
				}
			}
			if (!any_null)
			{
				const uint32_t key_off = col.offset;
				const uint32_t val_off = val_width > 0 ? TupleDataLayoutValidityOffset(layout) : 0;
				constexpr uint16_t kPrefetchDist = 8;
				const uint16_t pre = count < kPrefetchDist ? count : kPrefetchDist;
				for (uint16_t p = 0; p < pre; ++p)
					AggregateHashTablePrefetchGroup(aht, static_cast<uint32_t>(inputs[p].hash) & mask);

				SpinLockAcquire(&aht->mutex);
				SpinLockAcquire(&tdc->mutex);
				uint32_t row_count = pg_atomic_read_u32(&tdc->row_count);
				const uint32_t row_cap = tdc->row_capacity;
				const uint32_t row_width = tdc->row_width;
				uint8_t *const rows_base = tdc->rows;

				auto run_single_int_loop = [&](const auto *__restrict key_col) {
					using KeyT = std::decay_t<decltype(*key_col)>;
					for (uint16_t i = 0; i < count; ++i)
					{
						if (i + kPrefetchDist < count)
							AggregateHashTablePrefetchGroup(aht, static_cast<uint32_t>(inputs[i + kPrefetchDist].hash) & mask);
						const uint16_t row_idx = inputs[i].row_idx;
						const uint64_t hash = inputs[i].hash;
						const KeyT key = key_col[row_idx];
						const uint16_t tag = AggregateHashTableSalt(hash);
						uint32_t pos = static_cast<uint32_t>(hash) & mask;
						uint32_t jump = 0;
						bool found = false;

						for (uint32_t g = 0; g < max_groups; ++g)
						{
							uint64_t m = AhtSwiss16MatchMask(fps + pos, tag);
							while (m != 0)
							{
								const uint32_t slot = (pos + AhtSwiss16FirstLane(m)) & mask;
								const uint32_t existing = idxs[slot];
								const uint8_t *erow = rows_base + static_cast<size_t>(existing) * row_width;
								KeyT existing_key;
								std::memcpy(&existing_key, erow + key_off, sizeof(existing_key));
								if (existing_key == key && (val_width == 0 || (erow[val_off] & 1u) == 0))
								{
									results[i].row_idx = row_idx;
									results[i].canonical_row_idx = existing;
									results[i].inserted = false;
									found = true;
									break;
								}
								m &= m - 1u;
							}
							if (found)
								break;
							const uint64_t em = AhtSwiss16MatchMask(fps + pos, AHT_EMPTY_FP);
							if (em != 0)
							{
								if (unlikely(row_count >= row_cap))
								{
									pg_atomic_write_u32(&tdc->row_count, row_count);
									SpinLockRelease(&tdc->mutex);
									SpinLockRelease(&aht->mutex);
									elog(ERROR, "pg_yaap: local hash aggregate row capacity exceeded");
								}
								const uint32_t slot = (pos + AhtSwiss16FirstLane(em)) & mask;
								const uint32_t cand = row_count++;
								uint8_t *dst = rows_base + static_cast<size_t>(cand) * row_width;
								std::memcpy(dst + key_off, &key, sizeof(key));
								if (val_width > 0)
									std::memset(dst + val_off, 0, val_width);
								if (unlikely(needs_agg_init))
									InitAggregateRowStates(layout, dst);
								AggregateHashTableSetSlot(aht, slot, tag, cand);
								results[i].row_idx = row_idx;
								results[i].canonical_row_idx = cand;
								results[i].inserted = true;
								found = true;
								break;
							}
							jump += AHT_GROUP_WIDTH;
							pos = (pos + jump) & mask;
						}
						if (unlikely(!found))
						{
							pg_atomic_write_u32(&tdc->row_count, row_count);
							SpinLockRelease(&tdc->mutex);
							SpinLockRelease(&aht->mutex);
							ereport(ERROR,
							        (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
							         errmsg("pg_yaap: AggregateHashTable full (capacity=%u)",
							                capacity)));
						}
					}
				};

				if (col.kind == TdcColumnKind::INT32)
					run_single_int_loop(chunk.try_int32_col(col.src_col_idx));
				else
					run_single_int_loop(chunk.try_int64_col(col.src_col_idx));

				pg_atomic_write_u32(&tdc->row_count, row_count);
				SpinLockRelease(&tdc->mutex);
				SpinLockRelease(&aht->mutex);
				return;
			}
		}
	}

	/* Step 3B: Multi-column & STRING_REF/INT128/FLOAT PIC JIT Swiss16 probe/insert fast path */
	if (segment_dsa == nullptr && !DsaPointerIsValid(aht->row_refs_dp) && pg_yaap_jit_is_enabled())
	{
		if (LocalTdcGroupJitSlot *jit_slot = ResolveTdcGroupJitSlot(layout, 0);
			jit_slot != nullptr && jit_slot->match_fn != nullptr)
		{
			YaapColumnSliceABI in_slices[kMaxTdcGroupJitCols];
			for (uint16_t c = 0; c < jit_slot->num_in_cols; ++c)
				in_slices[c] = yaap::core::jit::BindReadColumnSlice(chunk, jit_slot->in_slots[c]);

			const YaapCompiledTdcMatchFn match_fn = jit_slot->match_fn;
			const YaapCompiledTdcScatterInitFn scatter_fn = jit_slot->scatter_init_fn;

			constexpr uint16_t kPrefetchDist = 8;
			const uint16_t pre = count < kPrefetchDist ? count : kPrefetchDist;
			for (uint16_t p = 0; p < pre; ++p)
				AggregateHashTablePrefetchGroup(aht, static_cast<uint32_t>(inputs[p].hash) & mask);

			SpinLockAcquire(&aht->mutex);
			SpinLockAcquire(&tdc->mutex);
			uint32_t row_count = pg_atomic_read_u32(&tdc->row_count);
			const uint32_t row_cap = tdc->row_capacity;
			const uint32_t row_width = tdc->row_width;
			uint8_t *const rows_base = tdc->rows;

			for (uint16_t i = 0; i < count; ++i)
			{
				if (i + kPrefetchDist < count)
					AggregateHashTablePrefetchGroup(aht, static_cast<uint32_t>(inputs[i + kPrefetchDist].hash) & mask);
				const uint16_t input_row_idx = inputs[i].row_idx;
				const uint64_t hash = inputs[i].hash;
				const uint16_t tag = AggregateHashTableSalt(hash);
				uint32_t pos = static_cast<uint32_t>(hash) & mask;
				uint32_t jump = 0;
				bool resolved = false;

				for (uint32_t g = 0; g < max_groups; ++g)
				{
					uint64_t m = AhtSwiss16MatchMask(fps + pos, tag);
					while (m != 0)
					{
						const uint32_t slot = (pos + AhtSwiss16FirstLane(m)) & mask;
						const uint32_t existing = idxs[slot];
						const uint8_t *erow = rows_base + static_cast<size_t>(existing) * row_width;
						const int32_t mr = match_fn(in_slices, input_row_idx, erow);
						if (mr > 0 || (mr < 0 && MatchGroup(layout, tdc, erow, chunk, input_row_idx)))
						{
							results[i].row_idx = input_row_idx;
							results[i].canonical_row_idx = existing;
							results[i].inserted = false;
							resolved = true;
							break;
						}
						m &= m - 1u;
					}
					if (resolved)
						break;
					const uint64_t em = AhtSwiss16MatchMask(fps + pos, AHT_EMPTY_FP);
					if (em != 0)
					{
						if (unlikely(row_count >= row_cap))
						{
							pg_atomic_write_u32(&tdc->row_count, row_count);
							SpinLockRelease(&tdc->mutex);
							SpinLockRelease(&aht->mutex);
							elog(ERROR, "pg_yaap: local hash aggregate row capacity exceeded");
						}
						const uint32_t slot = (pos + AhtSwiss16FirstLane(em)) & mask;
						const uint32_t cand = row_count++;
						uint8_t *dst = rows_base + static_cast<size_t>(cand) * row_width;
						if (scatter_fn == nullptr || scatter_fn(in_slices, input_row_idx, dst) <= 0)
						{
							/* Release tdc->mutex around host ScatterGroupOnly so >12B
							 * TupleDataCollectionStoreStringBytes can allocate safely. */
							pg_atomic_write_u32(&tdc->row_count, row_count);
							SpinLockRelease(&tdc->mutex);
							ScatterGroupOnly(layout, tdc, dst, chunk, input_row_idx);
							SpinLockAcquire(&tdc->mutex);
							row_count = pg_atomic_read_u32(&tdc->row_count);
						}
						AggregateHashTableSetSlot(aht, slot, tag, cand);
						results[i].row_idx = input_row_idx;
						results[i].canonical_row_idx = cand;
						results[i].inserted = true;
						resolved = true;
						break;
					}
					jump += AHT_GROUP_WIDTH;
					pos = (pos + jump) & mask;
				}
				if (unlikely(!resolved))
				{
					pg_atomic_write_u32(&tdc->row_count, row_count);
					SpinLockRelease(&tdc->mutex);
					SpinLockRelease(&aht->mutex);
					ereport(ERROR,
					        (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
					         errmsg("pg_yaap: AggregateHashTable full (capacity=%u)",
					                capacity)));
				}
			}
			pg_atomic_write_u32(&tdc->row_count, row_count);
			SpinLockRelease(&tdc->mutex);
			SpinLockRelease(&aht->mutex);
			return;
		}
	}

	constexpr uint16_t kPrefetchDist = 8;
	const uint16_t pre = count < kPrefetchDist ? count : kPrefetchDist;
	for (uint16_t p = 0; p < pre; ++p)
		AggregateHashTablePrefetchGroup(aht, static_cast<uint32_t>(inputs[p].hash) & mask);

	const bool segmented_mode = (segment_dsa != nullptr && DsaPointerIsValid(aht->row_refs_dp));
	const auto *refs = segmented_mode
		? static_cast<const buffer::YaapSegmentRowRefTable *>(
			dsa_get_address(segment_dsa, aht->row_refs_dp))
		: nullptr;

	SpinLockAcquire(&aht->mutex);
	for (uint16_t i = 0; i < count; ++i)
	{
		if (i + kPrefetchDist < count)
			AggregateHashTablePrefetchGroup(aht, static_cast<uint32_t>(inputs[i + kPrefetchDist].hash) & mask);
		const uint16_t input_row_idx = inputs[i].row_idx;
		const uint64_t hash = inputs[i].hash;
		const uint16_t tag = AggregateHashTableSalt(hash);
		uint32_t pos = static_cast<uint32_t>(hash) & mask;
		uint32_t jump = 0;
		bool resolved = false;

		for (uint32_t g = 0; g < max_groups; ++g)
		{
			uint64_t m = AhtSwiss16MatchMask(fps + pos, tag);
			while (m != 0)
			{
				const uint32_t slot = (pos + AhtSwiss16FirstLane(m)) & mask;
				const uint32_t existing_idx = idxs[slot];
				bool matched = false;
				if (segmented_mode)
				{
					const auto *ref = buffer::YaapSegmentRowRefGet(segment_dsa, refs, existing_idx);
					if (ref == nullptr)
					{
						SpinLockRelease(&aht->mutex);
						ereport(ERROR, (errmsg("pg_yaap: segmented AHT match reference missing")));
					}
					auto *segment = buffer::YaapSharedSegmentResolve(
						segment_dsa, segment_arena_dp, ref->segment);
					auto *row_store = segment != nullptr
						? static_cast<TupleDataCollection *>(dsa_get_address(segment_dsa, segment->payload_dp))
						: nullptr;
					const uint8_t *row = AggregateHashTableResolveRow(
						segment_dsa, aht, tdc, existing_idx, segment_arena_dp);
					if (row_store == nullptr || row == nullptr)
					{
						SpinLockRelease(&aht->mutex);
						ereport(ERROR, (errmsg("pg_yaap: segmented AHT match row unavailable")));
					}
					matched = MatchGroup(layout, row_store, row, chunk, input_row_idx);
				}
				else
				{
					const uint8_t *existing_row = TupleDataCollectionGetRowConst(tdc, existing_idx);
					matched = MatchGroup(layout, tdc, existing_row, chunk, input_row_idx);
				}
				if (matched)
				{
					results[i].row_idx = input_row_idx;
					results[i].canonical_row_idx = existing_idx;
					results[i].inserted = false;
					resolved = true;
					break;
				}
				m &= m - 1u;
			}
			if (resolved)
				break;
			const uint64_t em = AhtSwiss16MatchMask(fps + pos, AHT_EMPTY_FP);
			if (em != 0)
			{
				const uint32_t slot = (pos + AhtSwiss16FirstLane(em)) & mask;
				uint8_t *candidate_row = nullptr;
				const uint32_t candidate_idx = TupleDataCollectionAppendRow(tdc, &candidate_row);
				if (candidate_idx == TDC_INVALID_ROW_INDEX)
				{
					SpinLockRelease(&aht->mutex);
					elog(ERROR, "pg_yaap: local hash aggregate row capacity exceeded");
				}
				ScatterGroupOnly(layout, tdc, candidate_row, chunk, input_row_idx);
				AggregateHashTableSetSlot(aht, slot, tag, candidate_idx);
				results[i].row_idx = input_row_idx;
				results[i].canonical_row_idx = candidate_idx;
				results[i].inserted = true;
				resolved = true;
				break;
			}
			jump += AHT_GROUP_WIDTH;
			pos = (pos + jump) & mask;
		}
		if (unlikely(!resolved))
		{
			SpinLockRelease(&aht->mutex);
			ereport(ERROR,
			        (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
			         errmsg("pg_yaap: AggregateHashTable full (capacity=%u)",
			                capacity)));
		}
	}
	SpinLockRelease(&aht->mutex);
}

void
AggregateHashTableCombineRow(AggregateHashTable *aht,
                             TupleDataCollection *tdc,
                             const TupleDataLayout *layout,
                             const TupleDataCollection *src_tdc,
                             const uint8_t *src_row,
                             uint64_t hash,
                             dsa_area *dsa)
{
	Assert(aht != nullptr && tdc != nullptr && layout != nullptr && src_row != nullptr);

	const uint16_t tag = AggregateHashTableSalt(hash);
	const uint32_t mask = aht->capacity_mask;
	const uint32_t max_groups = aht->capacity >> 3;
	const uint16_t *const fps = AggregateHashTableFingerprints(aht);
	const uint32_t *const idxs = AggregateHashTableRowIndices(aht);
	uint32_t pos = static_cast<uint32_t>(hash) & mask;
	uint32_t jump = 0;

	uint8_t *canonical_row = nullptr;
	bool     overflow      = false;

	SpinLockAcquire(&aht->mutex);
	{
		for (uint32_t g = 0; g < max_groups; ++g)
		{
			uint64_t m = AhtSwiss16MatchMask(fps + pos, tag);
			while (m != 0)
			{
				const uint32_t slot = (pos + AhtSwiss16FirstLane(m)) & mask;
				const uint32_t existing_idx = idxs[slot];
				const uint8_t *existing_ptr =
					TupleDataCollectionGetRowConst(tdc, existing_idx);
				if (MatchGroupRow(layout, src_tdc, src_row, tdc, existing_ptr))
				{
					canonical_row = TupleDataCollectionGetRow(tdc, existing_idx);
					break;
				}
				m &= m - 1u;
			}
			if (canonical_row != nullptr)
				break;
			const uint64_t em = AhtSwiss16MatchMask(fps + pos, AHT_EMPTY_FP);
			if (em != 0)
			{
				const uint32_t slot = (pos + AhtSwiss16FirstLane(em)) & mask;
				uint8_t *new_row = nullptr;
				const uint32_t new_idx = TupleDataCollectionAppendRow(tdc, &new_row);
				if (new_idx == TDC_INVALID_ROW_INDEX)
				{
					overflow = true;
					break;
				}
				CopyGroupColumns(layout, src_tdc, src_row, tdc, new_row);
				InitAggregateRowStates(layout, new_row);
				AggregateHashTableSetSlot(aht, slot, tag, new_idx);
				canonical_row = new_row;
				break;
			}
			jump += AHT_GROUP_WIDTH;
			pos = (pos + jump) & mask;
		}

		if (canonical_row != nullptr)
			CombineAggregates(layout, canonical_row, src_row, tdc, src_tdc, dsa);
	}
	SpinLockRelease(&aht->mutex);

	if (overflow)
		ereport(ERROR,
		        (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
		         errmsg("pg_yaap: AggregateHashTableCombineRow TDC full")));

	if (canonical_row == nullptr)
		ereport(ERROR,
		        (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
		         errmsg("pg_yaap: AggregateHashTableCombineRow AHT full (capacity=%u)",
		                aht->capacity)));
}

bool
AggregateHashTableFindOrInsertSegmented(AggregateHashTable *aht,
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
                                        uint8_t **row)
{
	if (aht == nullptr || dsa == nullptr || buffer_state == nullptr ||
		segmented_tdc == nullptr || row_count == nullptr || layout == nullptr ||
		row_store == nullptr || row == nullptr || input_row_idx >= chunk.count)
		ereport(ERROR, (errmsg("pg_yaap: invalid segmented aggregate probe state")));

	const uint16_t tag = AggregateHashTableSalt(hash);
	const uint32_t mask = aht->capacity_mask;
	const uint32_t max_groups = aht->capacity >> 3;
	const uint16_t *const fps = AggregateHashTableFingerprints(aht);
	const uint32_t *const idxs = AggregateHashTableRowIndices(aht);
	uint32_t pos = static_cast<uint32_t>(hash) & mask;
	uint32_t jump = 0;

	SpinLockAcquire(&aht->mutex);
	for (uint32_t g = 0; g < max_groups; ++g)
	{
		uint64_t m = AhtSwiss16MatchMask(fps + pos, tag);
		while (m != 0)
		{
			const uint32_t slot = (pos + AhtSwiss16FirstLane(m)) & mask;
			const uint32_t existing_idx = idxs[slot];
			const TupleDataCollection *store = nullptr;
			const uint8_t *existing = ResolveSegmentedHitRowAndStore(
				dsa, aht, existing_idx, arena_dp, &store);
			if (existing != nullptr && store != nullptr &&
				MatchGroup(layout, store, existing, chunk, input_row_idx))
			{
				*row_store = const_cast<TupleDataCollection *>(store);
				*row = const_cast<uint8_t *>(existing);
				SpinLockRelease(&aht->mutex);
				return false;
			}
			m &= m - 1u;
		}
		const uint64_t em = AhtSwiss16MatchMask(fps + pos, AHT_EMPTY_FP);
		if (em != 0)
		{
			const uint32_t slot = (pos + AhtSwiss16FirstLane(em)) & mask;
			const uint32_t stable_row_idx = *row_count;
			buffer::YaapSegmentedRowHandle handle;
			if (!buffer::YaapSegmentedTdcAppendWithHeap(dsa, buffer_state, segmented_tdc,
				TupleDataCollectionRequiredHeapBytesForChunkRow(layout, chunk, input_row_idx),
				&handle, row_store, row))
			{
				SpinLockRelease(&aht->mutex);
				ereport(ERROR, (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
							 errmsg("pg_yaap: segmented aggregate row append failed")));
			}
			/* A retired DSA segment may be reused with stale payload bytes. */
			std::memset(*row, 0, layout->row_width);
			ScatterGroupOnly(layout, *row_store, *row, chunk, input_row_idx);
			auto *segment = buffer::YaapSharedSegmentResolve(dsa, arena_dp, handle.segment);
			if (segment == nullptr || !AggregateHashTableRecordSegmentRow(dsa, aht,
				stable_row_idx, arena_dp, segment->self_dp, handle.segment, handle.row_index))
			{
				SpinLockRelease(&aht->mutex);
				ereport(ERROR, (errmsg("pg_yaap: segmented aggregate row reference append failed")));
			}
			AggregateHashTableSetSlot(aht, slot, tag, stable_row_idx);
			++*row_count;
			SpinLockRelease(&aht->mutex);
			return true;
		}
		jump += AHT_GROUP_WIDTH;
		pos = (pos + jump) & mask;
	}
	SpinLockRelease(&aht->mutex);
	ereport(ERROR, (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
				 errmsg("pg_yaap: segmented aggregate AHT full (capacity=%u)", aht->capacity)));
}

static inline bool
LayoutHasStringCols(const TupleDataLayout *layout)
{
	return TdcLayoutHasAnyString(layout);
}

static inline void
CopyWholeAggregateRow(const TupleDataLayout *layout,
                      bool has_strings,
                      const TupleDataCollection *src_tdc,
                      const uint8_t *src_row,
                      TupleDataCollection *dst_tdc,
                      uint8_t *dst_row)
{
	std::memcpy(dst_row, src_row, layout->row_width);
	const TdcAggregateDesc *aggs = layout->aggregates();
	for (uint16_t agg_idx = 0; agg_idx < layout->aggregate_count; ++agg_idx)
	{
		const TdcAggregateDesc &agg = aggs[agg_idx];
		if (agg.kind != TdcAggKind::LIST_AGG)
			continue;
		AggListState st{};
		std::memcpy(&st, src_row + agg.offset, sizeof(st));
		st.head_block_dp = InvalidDsaPointer;
		st.tail_block_dp = InvalidDsaPointer;
		st.count = 0;
		std::memcpy(const_cast<uint8_t *>(src_row) + agg.offset, &st, sizeof(st));
	}
	if (!has_strings)
		return;
	const char *src_heap = src_tdc != nullptr
		? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(src_tdc))
		: nullptr;
	for (uint16_t col_idx = 0; col_idx < layout->column_count; ++col_idx)
	{
		const TdcColumnDesc &col = layout->columns[col_idx];
		if (col.kind != TdcColumnKind::STRING_REF)
			continue;
		TdcStringRef src_ref;
		std::memcpy(&src_ref, src_row + col.offset, sizeof(src_ref));
		const char *src_ptr = TdcStringRefDataPtr(src_ref, src_heap);
		TdcStringRef dst_ref;
		if ((src_ptr == nullptr && src_ref.len != 0) ||
			!TupleDataCollectionStoreStringBytes(dst_tdc, src_ptr, src_ref.len, &dst_ref))
			elog(ERROR, "pg_yaap: aggregate hash table string group copy failed");
		std::memcpy(dst_row + col.offset, &dst_ref, sizeof(dst_ref));
	}
	for (uint16_t agg_idx = 0; agg_idx < layout->aggregate_count; ++agg_idx)
	{
		const TdcAggregateDesc &agg = aggs[agg_idx];
		if (agg.kind != TdcAggKind::MIN_STRING && agg.kind != TdcAggKind::MAX_STRING)
			continue;
		TdcStringRef src_ref;
		std::memcpy(&src_ref, src_row + agg.offset, sizeof(src_ref));
		if (IsUninitializedTdcStringAgg(src_ref))
			continue;
		const char *src_ptr = TdcStringRefDataPtr(src_ref, src_heap);
		TdcStringRef dst_ref;
		if ((src_ptr == nullptr && src_ref.len != 0) ||
			!TupleDataCollectionStoreStringBytes(dst_tdc, src_ptr, src_ref.len, &dst_ref))
			elog(ERROR, "pg_yaap: aggregate hash table MIN/MAX string copy failed");
		std::memcpy(dst_row + agg.offset, &dst_ref, sizeof(dst_ref));
	}
}

void
AggregateHashTableCombineRowBatchFlat(AggregateHashTable *aht,
                                      TupleDataCollection *tdc,
                                      const TupleDataLayout *layout,
                                      const TupleDataCollection *src_tdc,
                                      uint32_t start_row,
                                      uint32_t count,
                                      const uint64_t *hashes,
                                      uint8_t *inserted_out,
                                      bool src_rows_known_unique,
                                      dsa_area *dsa)
{
	Assert(aht != nullptr && tdc != nullptr && layout != nullptr && src_tdc != nullptr && hashes != nullptr);
	const uint32_t mask = aht->capacity_mask;
	const uint32_t max_groups = aht->capacity >> 3;
	const uint16_t *const fps = AggregateHashTableFingerprints(aht);
	const uint32_t *const idxs = AggregateHashTableRowIndices(aht);
	const bool has_strings = LayoutHasStringCols(layout);

	for (uint32_t i = 0; i < count; ++i)
		AggregateHashTablePrefetchGroup(aht, static_cast<uint32_t>(hashes[i]) & mask);

	for (uint32_t i = 0; i < count; ++i)
	{
		const uint8_t *src_row = TupleDataCollectionGetRowConst(src_tdc, start_row + i);
		const uint64_t hash = hashes[i];
		const uint16_t tag = AggregateHashTableSalt(hash);
		uint32_t pos = static_cast<uint32_t>(hash) & mask;
		uint32_t jump = 0;
		bool done = false;

		if (src_rows_known_unique)
		{
			for (uint32_t g = 0; g < max_groups; ++g)
			{
				const uint64_t em = AhtSwiss16MatchMask(fps + pos, AHT_EMPTY_FP);
				if (em != 0)
				{
					const uint32_t slot = (pos + AhtSwiss16FirstLane(em)) & mask;
					uint8_t *new_row = nullptr;
					const uint32_t new_idx = TupleDataCollectionAppendRow(tdc, &new_row);
					if (new_idx == TDC_INVALID_ROW_INDEX)
						ereport(ERROR,
						        (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
						         errmsg("pg_yaap: AggregateHashTableCombineRowBatchFlat TDC full")));
					CopyWholeAggregateRow(layout, has_strings, src_tdc, src_row, tdc, new_row);
					AggregateHashTableSetSlot(aht, slot, tag, new_idx);
					if (inserted_out != nullptr)
						inserted_out[i] = 1;
					done = true;
					break;
				}
				jump += AHT_GROUP_WIDTH;
				pos = (pos + jump) & mask;
			}
			if (!done)
				ereport(ERROR,
				        (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
				         errmsg("pg_yaap: AggregateHashTableCombineRowBatchFlat AHT full (capacity=%u)",
				                aht->capacity)));
			continue;
		}

		for (uint32_t g = 0; g < max_groups; ++g)
		{
			uint64_t m = AhtSwiss16MatchMask(fps + pos, tag);
			while (m != 0)
			{
				const uint32_t slot = (pos + AhtSwiss16FirstLane(m)) & mask;
				const uint32_t existing_idx = idxs[slot];
				uint8_t *existing_ptr = TupleDataCollectionGetRow(tdc, existing_idx);
				if (MatchGroupRow(layout, src_tdc, src_row, tdc, existing_ptr))
				{
					if (layout->aggregate_count > 0)
						CombineAggregates(layout, existing_ptr, src_row, tdc, src_tdc, dsa);
					if (inserted_out != nullptr)
						inserted_out[i] = 0;
					done = true;
					break;
				}
				m &= m - 1u;
			}
			if (done)
				break;
			const uint64_t em = AhtSwiss16MatchMask(fps + pos, AHT_EMPTY_FP);
			if (em != 0)
			{
				const uint32_t slot = (pos + AhtSwiss16FirstLane(em)) & mask;
				uint8_t *new_row = nullptr;
				const uint32_t new_idx = TupleDataCollectionAppendRow(tdc, &new_row);
				if (new_idx == TDC_INVALID_ROW_INDEX)
					ereport(ERROR,
					        (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
					         errmsg("pg_yaap: AggregateHashTableCombineRowBatchFlat TDC full")));
				CopyWholeAggregateRow(layout, has_strings, src_tdc, src_row, tdc, new_row);
				AggregateHashTableSetSlot(aht, slot, tag, new_idx);
				if (inserted_out != nullptr)
					inserted_out[i] = 1;
				done = true;
				break;
			}
			jump += AHT_GROUP_WIDTH;
			pos = (pos + jump) & mask;
		}
		if (!done)
			ereport(ERROR,
			        (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
			         errmsg("pg_yaap: AggregateHashTableCombineRowBatchFlat AHT full (capacity=%u)",
			                aht->capacity)));
	}
}

void
AggregateHashTableCombineRowBatchSegmented(AggregateHashTable *aht,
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
                                           bool src_rows_known_unique)
{
	if (aht == nullptr || dsa == nullptr || buffer_state == nullptr ||
		segmented_tdc == nullptr || row_count == nullptr || layout == nullptr ||
		src_tdc == nullptr || hashes == nullptr || !DsaPointerIsValid(aht->row_refs_dp))
		ereport(ERROR, (errmsg("pg_yaap: invalid segmented hash aggregate batch combine state")));

	const uint32_t mask = aht->capacity_mask;
	const uint32_t max_groups = aht->capacity >> 3;
	const uint16_t *const fps = AggregateHashTableFingerprints(aht);
	const uint32_t *const idxs = AggregateHashTableRowIndices(aht);
	const bool has_strings = LayoutHasStringCols(layout);
	bool has_list_agg = false;
	const TdcAggregateDesc *const aggs = layout->aggregates();
	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
	{
		if (aggs[a].kind == TdcAggKind::LIST_AGG)
		{
			has_list_agg = true;
			break;
		}
	}
	const bool fast_fixed_copy = (!has_strings && !has_list_agg);
	const uint32_t row_width = layout->row_width;
	const bool fast_single_int_key =
		(!has_strings && layout->column_count == 1 &&
		 (layout->columns[0].kind == TdcColumnKind::INT32 ||
		  layout->columns[0].kind == TdcColumnKind::INT64));
	const uint16_t key0_off = fast_single_int_key ? layout->columns[0].offset : 0u;
	const uint16_t key0_bytes = fast_single_int_key
		? (layout->columns[0].kind == TdcColumnKind::INT64 ? 8u : 4u)
		: 0u;
	const bool has_validity = (layout->validity_width > 0);
	const uint32_t val_off = has_validity ? TupleDataLayoutValidityOffset(layout) : 0u;
	const bool fast_single_agg = (layout->aggregate_count == 1);
	const TdcAggKind agg0_kind = fast_single_agg ? aggs[0].kind : TdcAggKind::COUNT_STAR;
	const uint16_t agg0_off = fast_single_agg ? aggs[0].offset : 0u;

	auto *row_refs_table = static_cast<buffer::YaapSegmentRowRefTable *>(
		dsa_get_address(dsa, aht->row_refs_dp));
	if (row_refs_table == nullptr)
		ereport(ERROR, (errmsg("pg_yaap: segmented hash aggregate row ref table missing")));

	for (uint32_t i = 0; i < count; ++i)
		AggregateHashTablePrefetchGroup(aht, static_cast<uint32_t>(hashes[i]) & mask);

	buffer::YaapSegmentRowRefCache ref_cache;
	buffer::YaapSegmentHandle active_handle{};
	TupleDataCollection *active_store = nullptr;
	if (segmented_tdc->active.IsValid())
	{
		auto *active_seg = buffer::YaapSharedSegmentResolve(dsa, arena_dp, segmented_tdc->active);
		if (active_seg != nullptr &&
			pg_atomic_read_u32(&active_seg->state) ==
				static_cast<uint32_t>(buffer::YaapSharedSegmentState::WRITABLE_LOCAL) &&
			DsaPointerIsValid(active_seg->payload_dp))
		{
			active_handle = segmented_tdc->active;
			active_store = static_cast<TupleDataCollection *>(
				dsa_get_address(dsa, active_seg->payload_dp));
		}
	}

	buffer::YaapSegmentHandle hit_handles[2]{};
	TupleDataCollection *hit_stores[2]{nullptr, nullptr};
	uint8_t hit_next = 0;

	for (uint32_t i = 0; i < count; ++i)
	{
		if (i + 8u < count)
			__builtin_prefetch(TupleDataCollectionGetRowConst(src_tdc, start_row + i + 8u), 0, 1);
		const uint8_t *src_row = TupleDataCollectionGetRowConst(src_tdc, start_row + i);
		const uint64_t hash = hashes[i];
		const uint16_t tag = AggregateHashTableSalt(hash);
		uint32_t pos = static_cast<uint32_t>(hash) & mask;
		uint32_t jump = 0;
		bool done = false;

		if (src_rows_known_unique)
		{
			for (uint32_t g = 0; g < max_groups; ++g)
			{
				const uint64_t em = AhtSwiss16MatchMask(fps + pos, AHT_EMPTY_FP);
				if (em != 0)
				{
					const uint32_t slot = (pos + AhtSwiss16FirstLane(em)) & mask;
					const uint32_t global_row_index = *row_count;
					const uint32_t req_heap = has_strings
						? TupleDataCollectionRequiredHeapBytesForRow(layout, src_tdc, src_row)
						: 0u;
					buffer::YaapSegmentedRowHandle handle{};
					TupleDataCollection *store = nullptr;
					uint8_t *canonical_row = nullptr;

					if (active_store != nullptr)
					{
						const uint32_t cur_rows = pg_atomic_read_u32(&active_store->row_count);
						if (cur_rows < active_store->row_capacity &&
							(!has_strings || TupleDataCollectionHasSpaceForAppend(active_store, req_heap)))
						{
							pg_atomic_write_u32(&active_store->row_count, cur_rows + 1u);
							canonical_row = TupleDataCollectionGetRow(active_store, cur_rows);
							handle = buffer::YaapSegmentedRowHandle{active_handle, cur_rows};
							store = active_store;
							++segmented_tdc->row_count;
						}
					}
					if (store == nullptr)
					{
						if (!buffer::YaapSegmentedTdcAppendWithHeap(dsa, buffer_state, segmented_tdc,
							req_heap, &handle, &store, &canonical_row) || store == nullptr)
							ereport(ERROR, (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
										 errmsg("pg_yaap: segmented hash aggregate row append failed")));
						active_handle = handle.segment;
						active_store = store;
						hit_stores[0] = nullptr;
						hit_stores[1] = nullptr;
					}

					if (fast_fixed_copy)
						std::memcpy(canonical_row, src_row, row_width);
					else
						CopyWholeAggregateRow(layout, has_strings, src_tdc, src_row, store, canonical_row);
					const auto ref_id = buffer::YaapSegmentRowRefAppendCached(dsa, row_refs_table,
						buffer::YaapSegmentRowRef{handle.segment, handle.row_index}, ref_cache);
					if (ref_id != global_row_index)
						ereport(ERROR, (errmsg("pg_yaap: segmented hash aggregate row reference append failed")));
					aht->row_ref_capacity = row_refs_table->capacity;

					AggregateHashTableSetSlot(aht, slot, tag, global_row_index);
					++*row_count;
					done = true;
					break;
				}
				jump += AHT_GROUP_WIDTH;
				pos = (pos + jump) & mask;
			}
			if (!done)
				ereport(ERROR, (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
							 errmsg("pg_yaap: segmented hash aggregate AHT full (capacity=%u)",
									aht->capacity)));
			continue;
		}

		const uint8_t src_null = (fast_single_int_key && has_validity)
			? static_cast<uint8_t>(src_row[val_off] & 1u)
			: 0u;

		for (uint32_t g = 0; g < max_groups; ++g)
		{
			uint64_t m = AhtSwiss16MatchMask(fps + pos, tag);
			while (m != 0)
			{
				const uint32_t slot = (pos + AhtSwiss16FirstLane(m)) & mask;
				const uint32_t existing_index = idxs[slot];
				const auto *ref = buffer::YaapSegmentRowRefGetCached(dsa, row_refs_table, existing_index, ref_cache);
				TupleDataCollection *store = nullptr;
				if (ref != nullptr)
				{
					if (active_store != nullptr &&
						ref->segment.segment_id == active_handle.segment_id &&
						ref->segment.generation == active_handle.generation &&
						ref->segment.arena_id == active_handle.arena_id)
					{
						store = active_store;
					}
					else if (hit_stores[0] != nullptr &&
						ref->segment.segment_id == hit_handles[0].segment_id &&
						ref->segment.generation == hit_handles[0].generation &&
						ref->segment.arena_id == hit_handles[0].arena_id)
					{
						store = hit_stores[0];
					}
					else if (hit_stores[1] != nullptr &&
						ref->segment.segment_id == hit_handles[1].segment_id &&
						ref->segment.generation == hit_handles[1].generation &&
						ref->segment.arena_id == hit_handles[1].arena_id)
					{
						store = hit_stores[1];
					}
					else
					{
						const auto *segment = buffer::YaapSharedSegmentResolve(dsa, arena_dp, ref->segment);
						if (segment != nullptr && DsaPointerIsValid(segment->payload_dp))
						{
							store = static_cast<TupleDataCollection *>(
								dsa_get_address(dsa, segment->payload_dp));
							hit_handles[hit_next] = ref->segment;
							hit_stores[hit_next] = store;
							hit_next ^= 1u;
						}
					}
				}
				if (store != nullptr && ref->row_index < pg_atomic_read_u32(&store->row_count))
				{
					uint8_t *existing_row = TupleDataCollectionGetRow(store, ref->row_index);
					bool key_matched = false;
					if (fast_single_int_key)
					{
						if (!has_validity)
						{
							key_matched = (std::memcmp(existing_row + key0_off,
								src_row + key0_off, key0_bytes) == 0);
						}
						else
						{
							const uint8_t dst_null = static_cast<uint8_t>(existing_row[val_off] & 1u);
							key_matched = (dst_null == src_null) &&
								(src_null != 0u || std::memcmp(existing_row + key0_off,
									src_row + key0_off, key0_bytes) == 0);
						}
					}
					else
					{
						key_matched = MatchGroupRow(layout, store, existing_row, src_tdc, src_row);
					}
					if (key_matched)
					{
						if (fast_single_agg)
						{
							switch (agg0_kind)
							{
								case TdcAggKind::SUM_NUMERIC:
								case TdcAggKind::AVG_NUMERIC:
									yaap::core::agg_kernels::DecimalSumStateOps::Combine(
										existing_row + agg0_off, src_row + agg0_off);
									break;
								case TdcAggKind::COUNT_STAR:
								case TdcAggKind::COUNT_NONNULL:
								case TdcAggKind::COUNT_DISTINCT_NONNULL:
								{
									int64_t dv, sv;
									std::memcpy(&dv, existing_row + agg0_off, sizeof(dv));
									std::memcpy(&sv, src_row + agg0_off, sizeof(sv));
									dv += sv;
									std::memcpy(existing_row + agg0_off, &dv, sizeof(dv));
									break;
								}
								case TdcAggKind::SUM_INT64:
								{
									int64_t ds, ss, dc, sc;
									std::memcpy(&ds, existing_row + agg0_off, sizeof(ds));
									std::memcpy(&ss, src_row + agg0_off, sizeof(ss));
									std::memcpy(&dc, existing_row + agg0_off + 8, sizeof(dc));
									std::memcpy(&sc, src_row + agg0_off + 8, sizeof(sc));
									ds += ss;
									dc += sc;
									std::memcpy(existing_row + agg0_off, &ds, sizeof(ds));
									std::memcpy(existing_row + agg0_off + 8, &dc, sizeof(dc));
									break;
								}
								default:
									CombineAggregates(layout, existing_row, src_row, store, src_tdc, dsa);
									break;
							}
						}
						else if (layout->aggregate_count > 0)
						{
							CombineAggregates(layout, existing_row, src_row, store, src_tdc, dsa);
						}
						done = true;
						break;
					}
				}
				m &= m - 1u;
			}
			if (done)
				break;
			const uint64_t em = AhtSwiss16MatchMask(fps + pos, AHT_EMPTY_FP);
			if (em != 0)
			{
				const uint32_t slot = (pos + AhtSwiss16FirstLane(em)) & mask;
				const uint32_t global_row_index = *row_count;
				const uint32_t req_heap = has_strings
					? TupleDataCollectionRequiredHeapBytesForRow(layout, src_tdc, src_row)
					: 0u;
				buffer::YaapSegmentedRowHandle handle{};
				TupleDataCollection *store = nullptr;
				uint8_t *canonical_row = nullptr;

				if (active_store != nullptr)
				{
					const uint32_t cur_rows = pg_atomic_read_u32(&active_store->row_count);
					if (cur_rows < active_store->row_capacity &&
						(!has_strings || TupleDataCollectionHasSpaceForAppend(active_store, req_heap)))
					{
						/* Global partition LWLock is held exclusively by combine;
						 * avoid a per-row spinlock on active_store. */
						pg_atomic_write_u32(&active_store->row_count, cur_rows + 1u);
						canonical_row = TupleDataCollectionGetRow(active_store, cur_rows);
						handle = buffer::YaapSegmentedRowHandle{active_handle, cur_rows};
						store = active_store;
						++segmented_tdc->row_count;
					}
				}
				if (store == nullptr)
				{
					if (!buffer::YaapSegmentedTdcAppendWithHeap(dsa, buffer_state, segmented_tdc,
						req_heap, &handle, &store, &canonical_row) || store == nullptr)
						ereport(ERROR, (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
									 errmsg("pg_yaap: segmented hash aggregate row append failed")));
					active_handle = handle.segment;
					active_store = store;
					hit_stores[0] = nullptr;
					hit_stores[1] = nullptr;
				}

				if (fast_fixed_copy)
					std::memcpy(canonical_row, src_row, row_width);
				else
					CopyWholeAggregateRow(layout, has_strings, src_tdc, src_row, store, canonical_row);
				const auto ref_id = buffer::YaapSegmentRowRefAppendCached(dsa, row_refs_table,
					buffer::YaapSegmentRowRef{handle.segment, handle.row_index}, ref_cache);
				if (ref_id != global_row_index)
					ereport(ERROR, (errmsg("pg_yaap: segmented hash aggregate row reference append failed")));
				aht->row_ref_capacity = row_refs_table->capacity;

				AggregateHashTableSetSlot(aht, slot, tag, global_row_index);
				++*row_count;
				done = true;
				break;
			}
			jump += AHT_GROUP_WIDTH;
			pos = (pos + jump) & mask;
		}
		if (!done)
			ereport(ERROR, (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
						 errmsg("pg_yaap: segmented hash aggregate AHT full (capacity=%u)",
								aht->capacity)));
	}
}

void
AggregateHashTableRehashDirectPacked(AggregateHashTable *aht,
                                     TupleDataCollection *const *seg_stores,
                                     uint32_t seg_count,
                                     const TupleDataLayout *layout)
{
	Assert(aht != nullptr && seg_stores != nullptr && layout != nullptr);

	std::memset(AggregateHashTableFingerprints(aht),
	            0xFF,
	            (static_cast<size_t>(aht->capacity) + AHT_GROUP_WIDTH) * sizeof(uint16_t));

	const bool fast_single_key =
		(layout->column_count == 1 &&
		 (layout->columns[0].kind == TdcColumnKind::INT32 ||
		  layout->columns[0].kind == TdcColumnKind::INT64));
	const uint16_t k0_off = fast_single_key ? layout->columns[0].offset : 0u;
	const bool is_i64 = fast_single_key && (layout->columns[0].kind == TdcColumnKind::INT64);
	const bool has_val = (layout->validity_width > 0);
	const uint64_t null_key_hash = (fast_single_key && has_val)
		? HashSingleGroupInt64Value(static_cast<int64_t>(UINT64CONST(0x9e3779b97f4a7c15)))
		: 0;

	for (uint32_t s = 0; s < seg_count; ++s)
	{
		const TupleDataCollection *store = seg_stores[s];
		if (store == nullptr)
			continue;
		const uint32_t cnt = pg_atomic_read_u32(const_cast<pg_atomic_uint32 *>(&store->row_count));
		if (cnt > 65536u)
			ereport(ERROR, (errmsg("pg_yaap: direct packed segmented AHT row_count %u exceeds 65536", cnt)));
		for (uint32_t r = 0; r < cnt; ++r)
		{
			const uint8_t *row = TupleDataCollectionGetRowConst(store, r);
			uint64_t hash = 0;
			if (fast_single_key)
			{
				if (has_val && TupleDataLayoutColumnIsNull(layout, row, 0))
					hash = null_key_hash;
				else if (is_i64)
				{
					int64_t v;
					std::memcpy(&v, row + k0_off, sizeof(v));
					hash = HashSingleGroupInt64Value(v);
				}
				else
				{
					int32_t v;
					std::memcpy(&v, row + k0_off, sizeof(v));
					hash = HashSingleGroupInt32Value(v);
				}
			}
			else
			{
				hash = HashGroupRow(layout, store, row);
			}
			const uint32_t packed = (s << 16) | r;
			if (unlikely(!InsertUniqueSlot(aht, hash, packed)))
				ereport(ERROR, (errmsg("pg_yaap: direct packed segmented AHT rehash failed")));
		}
	}
}

void
AggregateHashTableCombineBatchDirectPacked(AggregateHashTable *aht,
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
                                           bool src_rows_known_unique)
{
	if (aht == nullptr || dsa == nullptr || buffer_state == nullptr ||
		segmented_tdc == nullptr || seg_stores == nullptr || seg_leases == nullptr ||
		seg_count == nullptr || *seg_count == 0 || *seg_count > max_segs ||
		row_count == nullptr || layout == nullptr || src_tdc == nullptr || hashes == nullptr)
		ereport(ERROR, (errmsg("pg_yaap: invalid direct packed segmented combine state")));

	const uint32_t mask = aht->capacity_mask;
	const uint32_t max_groups = aht->capacity >> 3;
	const uint16_t *const fps = AggregateHashTableFingerprints(aht);
	const uint32_t *const idxs = AggregateHashTableRowIndices(aht);
	const uint32_t row_width = layout->row_width;
	const TdcAggregateDesc *const aggs = layout->aggregates();
	const bool fast_single_int_key =
		(layout->column_count == 1 &&
		 (layout->columns[0].kind == TdcColumnKind::INT32 ||
		  layout->columns[0].kind == TdcColumnKind::INT64));
	const uint16_t key0_off = fast_single_int_key ? layout->columns[0].offset : 0u;
	const uint16_t key0_bytes = fast_single_int_key
		? (layout->columns[0].kind == TdcColumnKind::INT64 ? 8u : 4u)
		: 0u;
	const bool has_validity = (layout->validity_width > 0);
	const uint32_t val_off = has_validity ? TupleDataLayoutValidityOffset(layout) : 0u;
	const bool fast_single_agg = (layout->aggregate_count == 1);
	const TdcAggKind agg0_kind = fast_single_agg ? aggs[0].kind : TdcAggKind::COUNT_STAR;
	const uint16_t agg0_off = fast_single_agg ? aggs[0].offset : 0u;

	for (uint32_t p = 0; p < count; ++p)
		AggregateHashTablePrefetchGroup(aht, static_cast<uint32_t>(hashes[p]) & mask);

	auto copy_row_fast = [row_width](uint8_t *__restrict dst, const uint8_t *__restrict src) noexcept {
		if (row_width == 48u)
		{
			uint64_t w0, w1, w2, w3, w4, w5;
			std::memcpy(&w0, src + 0, 8);
			std::memcpy(&w1, src + 8, 8);
			std::memcpy(&w2, src + 16, 8);
			std::memcpy(&w3, src + 24, 8);
			std::memcpy(&w4, src + 32, 8);
			std::memcpy(&w5, src + 40, 8);
			std::memcpy(dst + 0, &w0, 8);
			std::memcpy(dst + 8, &w1, 8);
			std::memcpy(dst + 16, &w2, 8);
			std::memcpy(dst + 24, &w3, 8);
			std::memcpy(dst + 32, &w4, 8);
			std::memcpy(dst + 40, &w5, 8);
		}
		else if (row_width == 24u)
		{
			uint64_t w0, w1, w2;
			std::memcpy(&w0, src + 0, 8);
			std::memcpy(&w1, src + 8, 8);
			std::memcpy(&w2, src + 16, 8);
			std::memcpy(dst + 0, &w0, 8);
			std::memcpy(dst + 8, &w1, 8);
			std::memcpy(dst + 16, &w2, 8);
		}
		else
		{
			std::memcpy(dst, src, row_width);
		}
	};

	uint32_t active_seg_ord = *seg_count - 1u;
	TupleDataCollection *active_store = seg_stores[active_seg_ord];
	uint32_t active_cur_rows = pg_atomic_read_u32(&active_store->row_count);
	uint32_t active_row_cap = active_store->row_capacity;
	if (active_row_cap > 65536u)
		ereport(ERROR, (errmsg("pg_yaap: direct packed segment row_capacity %u exceeds 65536", active_row_cap)));
	uint8_t *active_rows_base = active_store->rows;

	auto claim_canonical_row = [&](uint32_t &out_packed) -> uint8_t * {
		if (likely(active_cur_rows < active_row_cap))
		{
			const uint32_t r = active_cur_rows++;
			++segmented_tdc->row_count;
			out_packed = (active_seg_ord << 16) | r;
			return active_rows_base + static_cast<size_t>(r) * row_width;
		}
		pg_atomic_write_u32(&active_store->row_count, active_cur_rows);
		if (*seg_count >= max_segs || *seg_count >= 65535u)
			ereport(ERROR, (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
						 errmsg("pg_yaap: direct packed segmented combine exceeded segment limit")));
		const buffer::YaapSegmentHandle prev_handle = segmented_tdc->active;
		buffer::YaapSegmentedTdcSealPublish(dsa, segmented_tdc);
		if (!buffer::YaapSharedSegmentAcquireRead(dsa, arena_dp, prev_handle, &seg_leases[active_seg_ord]))
			ereport(ERROR, (errmsg("pg_yaap: direct packed combine failed to pin sealed segment")));

		buffer::YaapSegmentedRowHandle handle{};
		TupleDataCollection *new_store = nullptr;
		uint8_t *first_row = nullptr;
		if (!buffer::YaapSegmentedTdcAppendWithHeap(dsa, buffer_state, segmented_tdc,
			0u, &handle, &new_store, &first_row) || new_store == nullptr ||
			new_store->row_capacity > 65536u)
		{
			ereport(ERROR, (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
						 errmsg("pg_yaap: direct packed segmented combine row append failed")));
		}
		active_seg_ord = (*seg_count)++;
		seg_stores[active_seg_ord] = new_store;
		active_store = new_store;
		active_rows_base = new_store->rows;
		active_row_cap = new_store->row_capacity;
		active_cur_rows = 1u;
		out_packed = (active_seg_ord << 16) | 0u;
		return first_row;
	};

	for (uint32_t i = 0; i < count; ++i)
	{
		const uint8_t *src_row = TupleDataCollectionGetRowConst(src_tdc, start_row + i);
		const uint64_t hash = hashes[i];
		const uint16_t tag = AggregateHashTableSalt(hash);
		uint32_t pos = static_cast<uint32_t>(hash) & mask;
		uint32_t jump = 0;
		bool done = false;

		if (src_rows_known_unique)
		{
			for (uint32_t g = 0; g < max_groups; ++g)
			{
				const uint64_t em = AhtSwiss16MatchMask(fps + pos, AHT_EMPTY_FP);
				if (em != 0)
				{
					const uint32_t slot = (pos + AhtSwiss16FirstLane(em)) & mask;
					uint32_t packed = 0;
					uint8_t *canonical_row = claim_canonical_row(packed);
					copy_row_fast(canonical_row, src_row);
					AggregateHashTableSetSlot(aht, slot, tag, packed);
					++*row_count;
					done = true;
					break;
				}
				jump += AHT_GROUP_WIDTH;
				pos = (pos + jump) & mask;
			}
			if (unlikely(!done))
			{
				pg_atomic_write_u32(&active_store->row_count, active_cur_rows);
				ereport(ERROR, (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
							 errmsg("pg_yaap: direct packed segmented AHT full (capacity=%u)",
									aht->capacity)));
			}
			continue;
		}

		const uint8_t src_null = (fast_single_int_key && has_validity)
			? static_cast<uint8_t>(src_row[val_off] & 1u)
			: 0u;

		for (uint32_t g = 0; g < max_groups; ++g)
		{
			uint64_t m = 0;
			uint64_t em = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
			const uint16x8_t v = vld1q_u16(fps + pos);
			m = vget_lane_u64(vreinterpret_u64_u8(vmovn_u16(vceqq_u16(v, vdupq_n_u16(tag)))), 0) &
				UINT64CONST(0x8080808080808080);
			em = vget_lane_u64(vreinterpret_u64_u8(vmovn_u16(vceqq_u16(v, vdupq_n_u16(AHT_EMPTY_FP)))), 0) &
				UINT64CONST(0x8080808080808080);
#else
			m = AhtSwiss16MatchMask(fps + pos, tag);
			em = AhtSwiss16MatchMask(fps + pos, AHT_EMPTY_FP);
#endif
			while (m != 0)
			{
				const uint32_t slot = (pos + AhtSwiss16FirstLane(m)) & mask;
				const uint32_t packed = idxs[slot];
				TupleDataCollection *store = seg_stores[packed >> 16];
				uint8_t *existing_row = store->rows +
					static_cast<size_t>(packed & 0xFFFFu) * row_width;
				bool key_matched = false;
				if (fast_single_int_key)
				{
					if (!has_validity)
					{
						key_matched = (std::memcmp(existing_row + key0_off,
							src_row + key0_off, key0_bytes) == 0);
					}
					else
					{
						const uint8_t dst_null = static_cast<uint8_t>(existing_row[val_off] & 1u);
						key_matched = (dst_null == src_null) &&
							(src_null != 0u || std::memcmp(existing_row + key0_off,
								src_row + key0_off, key0_bytes) == 0);
					}
				}
				else
				{
					key_matched = MatchGroupRow(layout, store, existing_row, src_tdc, src_row);
				}
				if (key_matched)
				{
					if (fast_single_agg)
					{
						switch (agg0_kind)
						{
							case TdcAggKind::SUM_NUMERIC:
							case TdcAggKind::AVG_NUMERIC:
								yaap::core::agg_kernels::DecimalSumStateOps::Combine(
									existing_row + agg0_off, src_row + agg0_off);
								break;
							case TdcAggKind::COUNT_STAR:
							case TdcAggKind::COUNT_NONNULL:
							case TdcAggKind::COUNT_DISTINCT_NONNULL:
							{
								int64_t dv, sv;
								std::memcpy(&dv, existing_row + agg0_off, sizeof(dv));
								std::memcpy(&sv, src_row + agg0_off, sizeof(sv));
								dv += sv;
								std::memcpy(existing_row + agg0_off, &dv, sizeof(dv));
								break;
							}
							case TdcAggKind::SUM_INT64:
							{
								int64_t ds, ss, dc, sc;
								std::memcpy(&ds, existing_row + agg0_off, sizeof(ds));
								std::memcpy(&ss, src_row + agg0_off, sizeof(ss));
								std::memcpy(&dc, existing_row + agg0_off + 8, sizeof(dc));
								std::memcpy(&sc, src_row + agg0_off + 8, sizeof(sc));
								ds += ss;
								dc += sc;
								std::memcpy(existing_row + agg0_off, &ds, sizeof(ds));
								std::memcpy(existing_row + agg0_off + 8, &dc, sizeof(dc));
								break;
							}
							default:
								pg_atomic_write_u32(&active_store->row_count, active_cur_rows);
								CombineAggregates(layout, existing_row, src_row, store, src_tdc, dsa);
								break;
						}
					}
					else if (layout->aggregate_count > 0)
					{
						pg_atomic_write_u32(&active_store->row_count, active_cur_rows);
						CombineAggregates(layout, existing_row, src_row, store, src_tdc, dsa);
					}
					done = true;
					break;
				}
				m &= m - 1u;
			}
			if (done)
				break;
			if (em != 0)
			{
				const uint32_t slot = (pos + AhtSwiss16FirstLane(em)) & mask;
				uint32_t packed = 0;
				uint8_t *canonical_row = claim_canonical_row(packed);
				copy_row_fast(canonical_row, src_row);
				AggregateHashTableSetSlot(aht, slot, tag, packed);
				++*row_count;
				done = true;
				break;
			}
			jump += AHT_GROUP_WIDTH;
			pos = (pos + jump) & mask;
		}
		if (unlikely(!done))
		{
			pg_atomic_write_u32(&active_store->row_count, active_cur_rows);
			ereport(ERROR, (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
						 errmsg("pg_yaap: direct packed segmented AHT full (capacity=%u)",
								aht->capacity)));
		}
	}
	pg_atomic_write_u32(&active_store->row_count, active_cur_rows);
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
