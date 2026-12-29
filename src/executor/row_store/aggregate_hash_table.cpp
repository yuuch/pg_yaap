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
#include "postgres/compat/pg_cpp_guard.hpp"

namespace pg_yaap {
namespace pipeline {

namespace {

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

	YAAP_ERROR_CODE(ERRCODE_PROGRAM_LIMIT_EXCEEDED, "pg_yaap: AggregateHashTable full (capacity=%u)",
	                aht->capacity);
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
                                    uint32_t row_capacity, dsa_pointer budget_dp)
{
	if (dsa == nullptr || aht == nullptr || row_capacity == 0)
		YAAP_ERROR("pg_yaap: invalid AHT segment reference parameters");
	if (DsaPointerIsValid(aht->row_refs_dp))
		return;
	aht->row_refs_dp = buffer::YaapSegmentRowRefTableCreate(dsa, row_capacity, budget_dp);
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
		YAAP_ERROR("pg_yaap: invalid segmented hash aggregate combine state");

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
			if (existing_row == nullptr || store == nullptr)
				YAAP_ERROR("pg_yaap: segmented hash aggregate combine referenced unavailable row %u",
					existing_index);
			if (MatchGroupRow(layout, store, existing_row, src_tdc, src_row))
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
				YAAP_ERROR_CODE(ERRCODE_PROGRAM_LIMIT_EXCEEDED, "pg_yaap: segmented hash aggregate row append failed");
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
				YAAP_ERROR("pg_yaap: segmented hash aggregate row reference append failed");
			}
			AggregateHashTableSetSlot(aht, slot, tag, global_row_index);
			++*row_count;
			CombineAggregates(layout, canonical_row, src_row, store, src_tdc, dsa);
			return;
		}
		jump += AHT_GROUP_WIDTH;
		pos = (pos + jump) & mask;
	}
	YAAP_ERROR_CODE(ERRCODE_PROGRAM_LIMIT_EXCEEDED, "pg_yaap: segmented hash aggregate AHT full (capacity=%u)",
						aht->capacity);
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
		dst->row_ref_capacity : src->row_ref_capacity, src_table->budget_dp);
	auto *dst_table = static_cast<buffer::YaapSegmentRowRefTable *>(
		dsa_get_address(dsa, dst->row_refs_dp));
	for (uint32_t i = 0; i < count; ++i)
	{
		const auto *ref = buffer::YaapSegmentRowRefGet(dsa, src_table, i);
		if (ref == nullptr || buffer::YaapSegmentRowRefAppend(dsa, dst_table, *ref) != i)
			YAAP_ERROR("pg_yaap: AHT segmented reference copy failed at row %u", i);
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
			YAAP_ERROR_CODE(ERRCODE_PROGRAM_LIMIT_EXCEEDED, "pg_yaap: AggregateHashTable rehash failed (capacity=%u)",
			                aht->capacity);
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
			YAAP_ERROR("pg_yaap: segmented AHT row reference missing during rehash");
		const auto segmented = buffer::YaapSegmentedRowHandle{ref->segment, ref->row_index};
		auto *store = buffer::YaapSegmentedTdcResolveStore(dsa, segmented, arena_dp);
		const uint8_t *row = buffer::YaapSegmentedTdcResolveRow(dsa, segmented, arena_dp);
		if (store == nullptr || row == nullptr)
			YAAP_ERROR("pg_yaap: segmented AHT row unavailable during rehash");
		const uint64_t hash = HashGroupRow(layout, store, row);
		if (unlikely(!InsertUniqueSlot(aht, hash, row_idx)))
			YAAP_ERROR("pg_yaap: segmented AHT rehash failed");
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
		layout->columns[0].kind == TdcColumnKind::INT32 &&
		!chunk.has_any_dictionary_on_slot(layout->columns[0].src_col_idx) &&
		!chunk.is_constant(layout->columns[0].src_col_idx))
	{
		bool has_sentinel_agg = false;
		const TdcAggregateDesc *aggs = layout->aggregates();
		for (uint16_t a = 0; a < layout->aggregate_count; ++a)
		{
			const TdcAggKind ak = aggs[a].kind;
			if (ak == TdcAggKind::MIN_NUMERIC || ak == TdcAggKind::MAX_NUMERIC ||
				ak == TdcAggKind::MIN_STRING || ak == TdcAggKind::MAX_STRING ||
				ak == TdcAggKind::GENERIC_CALLBACK)
			{
				has_sentinel_agg = true;
				break;
			}
		}
		if (!has_sentinel_agg)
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
				const int32_t *__restrict key_col = chunk.try_int32_col(col.src_col_idx);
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

				for (uint16_t i = 0; i < count; ++i)
				{
					if (i + kPrefetchDist < count)
						AggregateHashTablePrefetchGroup(aht, static_cast<uint32_t>(inputs[i + kPrefetchDist].hash) & mask);
					const uint16_t row_idx = inputs[i].row_idx;
					const uint64_t hash = inputs[i].hash;
					const int32_t key = key_col[row_idx];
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
							int32_t existing_key;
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
								YAAP_ERROR("pg_yaap: local hash aggregate row capacity exceeded");
							}
							const uint32_t slot = (pos + AhtSwiss16FirstLane(em)) & mask;
							const uint32_t cand = row_count++;
							uint8_t *dst = rows_base + static_cast<size_t>(cand) * row_width;
							std::memcpy(dst + key_off, &key, sizeof(key));
							if (val_width > 0)
								std::memset(dst + val_off, 0, val_width);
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
						YAAP_ERROR_CODE(ERRCODE_PROGRAM_LIMIT_EXCEEDED, "pg_yaap: AggregateHashTable full (capacity=%u)",
						                capacity);
					}
				}
				pg_atomic_write_u32(&tdc->row_count, row_count);
				SpinLockRelease(&tdc->mutex);
				SpinLockRelease(&aht->mutex);
				return;
			}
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
						YAAP_ERROR("pg_yaap: segmented AHT match reference missing");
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
						YAAP_ERROR("pg_yaap: segmented AHT match row unavailable");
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
					YAAP_ERROR("pg_yaap: local hash aggregate row capacity exceeded");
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
			YAAP_ERROR_CODE(ERRCODE_PROGRAM_LIMIT_EXCEEDED, "pg_yaap: AggregateHashTable full (capacity=%u)",
			                capacity);
		}
	}
	SpinLockRelease(&aht->mutex);
}

uint16_t
AggregateHashTableProbeOnlyBatch(const AggregateHashTable *aht,
                                 const TupleDataCollection *tdc,
                                 const TupleDataLayout *layout,
                                 const PipelineChunk &chunk,
                                 const AggregateHashTableBatchProbeInput *inputs,
                                 uint16_t count,
                                 AggregateHashTableBatchProbeResult *results)
{
	Assert(aht != nullptr && tdc != nullptr && layout != nullptr);
	Assert(inputs != nullptr && results != nullptr);
	Assert(count <= PIPELINE_DEFAULT_CHUNK_SIZE);

	const uint32_t mask = aht->capacity_mask;
	const uint32_t max_groups = aht->capacity >> 3;
	const uint16_t *const __restrict fps = AggregateHashTableFingerprints(aht);
	const uint32_t *const __restrict idxs = AggregateHashTableRowIndices(aht);
	const uint32_t row_width = tdc->row_width;
	const uint8_t *const __restrict rows_base = tdc->rows;
	uint16_t hits = 0;

	if (!DsaPointerIsValid(aht->row_refs_dp) &&
	    layout->column_count == 1 &&
	    (layout->columns[0].kind == TdcColumnKind::INT32 ||
	     layout->columns[0].kind == TdcColumnKind::INT64) &&
	    !chunk.has_any_dictionary_on_slot(layout->columns[0].src_col_idx) &&
	    !chunk.is_constant(layout->columns[0].src_col_idx))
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
			auto probe_typed = [&](const auto *__restrict key_col) {
				using KeyT = std::remove_cv_t<std::remove_reference_t<decltype(*key_col)>>;
				for (uint16_t i = 0; i < count; ++i)
				{
					const uint16_t row_idx = inputs[i].row_idx;
					const uint64_t hash = inputs[i].hash;
					const KeyT key = key_col[row_idx];
					const uint16_t tag = AggregateHashTableSalt(hash);
					uint32_t pos = static_cast<uint32_t>(hash) & mask;
					uint32_t jump = 0;
					uint32_t matched_idx = AHT_INVALID_ROW_INDEX;

					for (uint32_t g = 0; g < max_groups; ++g)
					{
						uint64_t m = AhtSwiss16MatchMask(fps + pos, tag);
						while (m != 0)
						{
							const uint32_t slot = (pos + AhtSwiss16FirstLane(m)) & mask;
							const uint32_t existing = idxs[slot];
							const uint8_t *erow = rows_base + static_cast<size_t>(existing) * row_width;
							KeyT existing_key;
							std::memcpy(&existing_key, erow + key_off, sizeof(KeyT));
							if (existing_key == key && (val_width == 0 || (erow[val_off] & 1u) == 0))
							{
								matched_idx = existing;
								break;
							}
							m &= m - 1u;
						}
						if (matched_idx != AHT_INVALID_ROW_INDEX ||
						    AhtSwiss16MatchMask(fps + pos, AHT_EMPTY_FP) != 0)
							break;
						jump += AHT_GROUP_WIDTH;
						pos = (pos + jump) & mask;
					}

					results[i].row_idx = row_idx;
					results[i].canonical_row_idx = matched_idx;
					results[i].inserted = false;
					hits += static_cast<uint16_t>(matched_idx != AHT_INVALID_ROW_INDEX);
				}
			};
			if (col.kind == TdcColumnKind::INT32)
				probe_typed(chunk.try_int32_col(col.src_col_idx));
			else
				probe_typed(chunk.try_int64_col(col.src_col_idx));
			return hits;
		}
	}

	for (uint16_t i = 0; i < count; ++i)
	{
		const uint16_t input_row_idx = inputs[i].row_idx;
		const uint64_t hash = inputs[i].hash;
		const uint16_t tag = AggregateHashTableSalt(hash);
		uint32_t pos = static_cast<uint32_t>(hash) & mask;
		uint32_t jump = 0;
		uint32_t matched_idx = AHT_INVALID_ROW_INDEX;

		for (uint32_t g = 0; g < max_groups; ++g)
		{
			uint64_t m = AhtSwiss16MatchMask(fps + pos, tag);
			while (m != 0)
			{
				const uint32_t slot = (pos + AhtSwiss16FirstLane(m)) & mask;
				const uint32_t existing_idx = idxs[slot];
				const uint8_t *existing_row = rows_base + static_cast<size_t>(existing_idx) * row_width;
				if (MatchGroup(layout, tdc, existing_row, const_cast<PipelineChunk &>(chunk), input_row_idx))
				{
					matched_idx = existing_idx;
					break;
				}
				m &= m - 1u;
			}
			if (matched_idx != AHT_INVALID_ROW_INDEX ||
			    AhtSwiss16MatchMask(fps + pos, AHT_EMPTY_FP) != 0)
				break;
			jump += AHT_GROUP_WIDTH;
			pos = (pos + jump) & mask;
		}

		results[i].row_idx = input_row_idx;
		results[i].canonical_row_idx = matched_idx;
		results[i].inserted = false;
		hits += static_cast<uint16_t>(matched_idx != AHT_INVALID_ROW_INDEX);
	}
	return hits;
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
		YAAP_ERROR_CODE(ERRCODE_PROGRAM_LIMIT_EXCEEDED, "pg_yaap: AggregateHashTableCombineRow TDC full");

	if (canonical_row == nullptr)
		YAAP_ERROR_CODE(ERRCODE_PROGRAM_LIMIT_EXCEEDED, "pg_yaap: AggregateHashTableCombineRow AHT full (capacity=%u)",
		                aht->capacity);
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
		YAAP_ERROR("pg_yaap: invalid segmented aggregate probe state");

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
			if (existing == nullptr || store == nullptr)
			{
				SpinLockRelease(&aht->mutex);
				YAAP_ERROR("pg_yaap: segmented aggregate probe referenced unavailable row %u",
					existing_idx);
			}
			if (MatchGroup(layout, store, existing, chunk, input_row_idx))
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
				YAAP_ERROR_CODE(ERRCODE_PROGRAM_LIMIT_EXCEEDED, "pg_yaap: segmented aggregate row append failed");
			}
			/* A retired DSA segment may be reused with stale payload bytes. */
			std::memset(*row, 0, layout->row_width);
			ScatterGroupOnly(layout, *row_store, *row, chunk, input_row_idx);
			auto *segment = buffer::YaapSharedSegmentResolve(dsa, arena_dp, handle.segment);
			if (segment == nullptr || !AggregateHashTableRecordSegmentRow(dsa, aht,
				stable_row_idx, arena_dp, segment->self_dp, handle.segment, handle.row_index))
			{
				SpinLockRelease(&aht->mutex);
				YAAP_ERROR("pg_yaap: segmented aggregate row reference append failed");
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
	YAAP_ERROR_CODE(ERRCODE_PROGRAM_LIMIT_EXCEEDED, "pg_yaap: segmented aggregate AHT full (capacity=%u)", aht->capacity);
}

static inline bool
LayoutHasStringCols(const TupleDataLayout *layout)
{
	return TdcLayoutHasAnyString(layout);
}

static inline void
CopyWholeAggregateRow(const TupleDataLayout *layout,
                      bool /*has_strings*/,
                      const TupleDataCollection *src_tdc,
                      const uint8_t *src_row,
                      TupleDataCollection *dst_tdc,
                      uint8_t *dst_row)
{
	CopyRowWithHeap(layout, src_tdc, src_row, dst_tdc, dst_row,
	                "aggregate hash table row copy",
	                /*transfer_list_agg_ownership=*/true);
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
						YAAP_ERROR_CODE(ERRCODE_PROGRAM_LIMIT_EXCEEDED, "pg_yaap: AggregateHashTableCombineRowBatchFlat TDC full");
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
				YAAP_ERROR_CODE(ERRCODE_PROGRAM_LIMIT_EXCEEDED, "pg_yaap: AggregateHashTableCombineRowBatchFlat AHT full (capacity=%u)",
				                aht->capacity);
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
					YAAP_ERROR_CODE(ERRCODE_PROGRAM_LIMIT_EXCEEDED, "pg_yaap: AggregateHashTableCombineRowBatchFlat TDC full");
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
			YAAP_ERROR_CODE(ERRCODE_PROGRAM_LIMIT_EXCEEDED, "pg_yaap: AggregateHashTableCombineRowBatchFlat AHT full (capacity=%u)",
			                aht->capacity);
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
		YAAP_ERROR("pg_yaap: invalid segmented hash aggregate batch combine state");

	const uint32_t mask = aht->capacity_mask;
	const uint32_t max_groups = aht->capacity >> 3;
	const uint16_t *const fps = AggregateHashTableFingerprints(aht);
	const uint32_t *const idxs = AggregateHashTableRowIndices(aht);
	const bool has_strings = LayoutHasStringCols(layout);
	auto *row_refs_table = static_cast<buffer::YaapSegmentRowRefTable *>(
		dsa_get_address(dsa, aht->row_refs_dp));
	if (row_refs_table == nullptr)
		YAAP_ERROR("pg_yaap: segmented hash aggregate row ref table missing");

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
							YAAP_ERROR_CODE(ERRCODE_PROGRAM_LIMIT_EXCEEDED, "pg_yaap: segmented hash aggregate row append failed");
						active_handle = handle.segment;
						active_store = store;
						hit_stores[0] = nullptr;
						hit_stores[1] = nullptr;
					}

					CopyWholeAggregateRow(layout, has_strings, src_tdc, src_row, store, canonical_row);
					const auto ref_id = buffer::YaapSegmentRowRefAppendCached(dsa, row_refs_table,
						buffer::YaapSegmentRowRef{handle.segment, handle.row_index}, ref_cache);
					if (ref_id != global_row_index)
						YAAP_ERROR("pg_yaap: segmented hash aggregate row reference append failed");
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
				YAAP_ERROR_CODE(ERRCODE_PROGRAM_LIMIT_EXCEEDED, "pg_yaap: segmented hash aggregate AHT full (capacity=%u)",
									aht->capacity);
			continue;
		}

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
				if (store == nullptr || ref == nullptr ||
					ref->row_index >= pg_atomic_read_u32(&store->row_count))
				{
					YAAP_ERROR("pg_yaap: segmented global aggregate combine referenced unavailable row %u",
						existing_index);
				}
				uint8_t *existing_row = TupleDataCollectionGetRow(store, ref->row_index);
				if (MatchGroupRow(layout, store, existing_row, src_tdc, src_row))
				{
					CombineAggregates(layout, existing_row, src_row, store, src_tdc, dsa);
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
						YAAP_ERROR_CODE(ERRCODE_PROGRAM_LIMIT_EXCEEDED, "pg_yaap: segmented hash aggregate row append failed");
					active_handle = handle.segment;
					active_store = store;
					hit_stores[0] = nullptr;
					hit_stores[1] = nullptr;
				}

				CopyWholeAggregateRow(layout, has_strings, src_tdc, src_row, store, canonical_row);
				const auto ref_id = buffer::YaapSegmentRowRefAppendCached(dsa, row_refs_table,
					buffer::YaapSegmentRowRef{handle.segment, handle.row_index}, ref_cache);
				if (ref_id != global_row_index)
					YAAP_ERROR("pg_yaap: segmented hash aggregate row reference append failed");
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
			YAAP_ERROR_CODE(ERRCODE_PROGRAM_LIMIT_EXCEEDED, "pg_yaap: segmented hash aggregate AHT full (capacity=%u)",
								aht->capacity);
	}
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
