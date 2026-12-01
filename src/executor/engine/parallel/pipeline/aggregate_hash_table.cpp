/*
 * pipeline/aggregate_hash_table.cpp
 *
 * Open-addressing hash table over TupleDataCollection. See header for the
 * design contract. Spec: §3.4, §10 step 4 of
 * .sisyphus/plans/3g2-tuple-data-collection-design.md.
 *
 * Probe algorithm:
 *   slot = hash & mask
 *   step = ((hash >> 59) | 1)  # odd, covers power-of-two table
 *   for tries = 0 .. capacity:
 *     entry = entries[slot]
 *     if entry is empty:
 *         claim: write [salt:16 | row_idx:48], return INSERTED
 *     elif entry.salt == our_salt and MatchGroup(our_row, entry.row):
 *         existing match: return EXISTING with entry.row_index
 *     else:
 *         slot = (slot + step) & mask
 *   elog(ERROR, "AHT full")
 *
 * The whole probe is under the mutex in v1 — coarse but trivially correct.
 * Q3+ moves to per-thread local AHTs + merge phase, eliminating the lock.
 */

#include "aggregate_hash_table.hpp"
#include "buffer_manager/yaap_segment_row_refs.hpp"

extern "C" {
#include "postgres.h"
#include "utils/elog.h"
}

#include <cstring>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "tuple_data_ops.hpp"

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

		VecStringRef src_ref;
		std::memcpy(&src_ref, src_row + col.offset, sizeof(src_ref));
		const char *src_ptr = VecStringRefDataPtr(src_ref,
			src_tdc != nullptr ? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(src_tdc)) : nullptr);
		VecStringRef dst_ref;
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

static inline uint16_t
HashSalt(uint64_t hash)
{
	return static_cast<uint16_t>(hash >> 48);
}

static inline uint32_t
ProbeStep(uint64_t hash)
{
	return static_cast<uint32_t>((hash >> 59) | UINT64CONST(1));
}

static inline uint64_t
PackEntry(uint16_t salt, uint32_t row_index)
{
	Assert(row_index != AHT_INVALID_ROW_INDEX);
	return (static_cast<uint64_t>(salt) << 48) |
		(static_cast<uint64_t>(row_index) & AHT_ROW_INDEX_MASK);
}

static inline bool
EntryIsEmpty(const AggHtEntry &entry)
{
	return entry.value == AHT_EMPTY_ENTRY_VALUE;
}

static inline uint16_t
EntrySalt(const AggHtEntry &entry)
{
	return static_cast<uint16_t>(entry.value >> 48);
}

static inline uint32_t
EntryRowIndex(const AggHtEntry &entry)
{
	return static_cast<uint32_t>(entry.value & AHT_ROW_INDEX_MASK);
}

struct ProbeMeta
{
	uint16_t salt;
	uint32_t slot;
	uint32_t step;
};

struct ProbeVector
{
	static constexpr uint16_t kWidth = 8;
	uint16_t lane_input[kWidth];
	uint64_t entry_value[kWidth];
	uint16_t count;
	uint16_t empty_mask;
	uint16_t salt_match_mask;
};

static inline ProbeMeta
BuildProbeMeta(const AggregateHashTable *aht, uint64_t hash)
{
	ProbeMeta meta;
	meta.salt = HashSalt(hash);
	meta.slot = static_cast<uint32_t>(hash) & aht->capacity_mask;
	meta.step = ProbeStep(hash);
	return meta;
}

static inline void
PrefetchEntry(const AggregateHashTable *aht, uint32_t slot)
{
#if defined(__GNUC__) || defined(__clang__)
	__builtin_prefetch(&aht->entries[slot], 0, 1);
#else
	(void) aht;
	(void) slot;
#endif
}

static inline bool
EntryValueIsEmpty(uint64_t value)
{
	return value == AHT_EMPTY_ENTRY_VALUE;
}

static inline uint16_t
EntryValueSalt(uint64_t value)
{
	return static_cast<uint16_t>(value >> 48);
}

static inline uint32_t
EntryValueRowIndex(uint64_t value)
{
	return static_cast<uint32_t>(value & AHT_ROW_INDEX_MASK);
}

static inline void
ProbeVectorInit(ProbeVector &vec)
{
	vec.count = 0;
	vec.empty_mask = 0;
	vec.salt_match_mask = 0;
}

static inline void
ProbeVectorAppend(ProbeVector &vec,
                  uint16_t input_idx,
                  uint64_t entry_value,
                  uint16_t wanted_salt)
{
	Assert(vec.count < ProbeVector::kWidth);
	const uint16_t lane = vec.count++;
	vec.lane_input[lane] = input_idx;
	vec.entry_value[lane] = entry_value;
	if (EntryValueIsEmpty(entry_value))
		vec.empty_mask |= static_cast<uint16_t>(1u << lane);
	else if (EntryValueSalt(entry_value) == wanted_salt)
		vec.salt_match_mask |= static_cast<uint16_t>(1u << lane);
}

#if defined(__aarch64__)
static inline uint8_t
NeonMaskEqU64x2(uint64x2_t cmp)
{
	uint8_t mask = 0;
	if (vgetq_lane_u64(cmp, 0) == UINT64_MAX)
		mask |= 1u << 0;
	if (vgetq_lane_u64(cmp, 1) == UINT64_MAX)
		mask |= 1u << 1;
	return mask;
}

static inline void
ProbeVectorFinalizeMasks(ProbeVector &vec, const uint16_t *wanted_salts)
{
	vec.empty_mask = 0;
	vec.salt_match_mask = 0;
	uint16_t lane = 0;
	for (; lane + 2 <= vec.count; lane += 2)
	{
		const uint64_t values[2] = {vec.entry_value[lane], vec.entry_value[lane + 1]};
		const uint64_t wanted[2] = {
			static_cast<uint64_t>(wanted_salts[lane]) << 48,
			static_cast<uint64_t>(wanted_salts[lane + 1]) << 48,
		};
		const uint64x2_t loaded = vld1q_u64(values);
		const uint64x2_t empty_cmp = vceqq_u64(loaded, vdupq_n_u64(AHT_EMPTY_ENTRY_VALUE));
		const uint64x2_t salt_cmp = vceqq_u64(
			vandq_u64(loaded, vdupq_n_u64(UINT64CONST(0xFFFF000000000000))),
			vld1q_u64(wanted));
		vec.empty_mask |= static_cast<uint16_t>(NeonMaskEqU64x2(empty_cmp) << lane);
		vec.salt_match_mask |= static_cast<uint16_t>(NeonMaskEqU64x2(salt_cmp) << lane);
	}
	for (; lane < vec.count; ++lane)
	{
		const uint64_t entry_value = vec.entry_value[lane];
		if (EntryValueIsEmpty(entry_value))
			vec.empty_mask |= static_cast<uint16_t>(1u << lane);
		else if (EntryValueSalt(entry_value) == wanted_salts[lane])
			vec.salt_match_mask |= static_cast<uint16_t>(1u << lane);
	}
}
#endif

static bool FindOrInsertLocked(AggregateHashTable *aht,
                               TupleDataCollection *tdc,
                               const TupleDataLayout *layout,
                               uint32_t group_row_idx,
                               const uint8_t *group_row_ptr,
                               const ProbeMeta &meta,
                               uint32_t *out_existing_row_idx);

static bool FindOrInsertFromSlotLocked(AggregateHashTable *aht,
                                       TupleDataCollection *tdc,
                                       const TupleDataLayout *layout,
                                       uint32_t group_row_idx,
                                       const uint8_t *group_row_ptr,
                                       const ProbeMeta &meta,
                                       uint32_t slot,
                                       uint32_t already_tried,
                                       uint32_t *out_existing_row_idx);

static bool
FindOrInsertLocked(AggregateHashTable *aht,
                   TupleDataCollection *tdc,
                   const TupleDataLayout *layout,
                   uint32_t group_row_idx,
                   const uint8_t *group_row_ptr,
                   uint64_t hash,
                   uint32_t *out_existing_row_idx)
{
	const ProbeMeta meta = BuildProbeMeta(aht, hash);
	PrefetchEntry(aht, meta.slot);
	return FindOrInsertLocked(aht,
		tdc,
		layout,
		group_row_idx,
		group_row_ptr,
		meta,
		out_existing_row_idx);
}

static bool
FindOrInsertLocked(AggregateHashTable *aht,
                   TupleDataCollection *tdc,
                   const TupleDataLayout *layout,
                   uint32_t group_row_idx,
                   const uint8_t *group_row_ptr,
                   const ProbeMeta &meta,
                   uint32_t *out_existing_row_idx)
{
	return FindOrInsertFromSlotLocked(aht,
		tdc,
		layout,
		group_row_idx,
		group_row_ptr,
		meta,
		meta.slot,
		0,
		out_existing_row_idx);
}

static bool
FindOrInsertFromSlotLocked(AggregateHashTable *aht,
                           TupleDataCollection *tdc,
                           const TupleDataLayout *layout,
                           uint32_t group_row_idx,
                           const uint8_t *group_row_ptr,
                           const ProbeMeta &meta,
                           uint32_t slot,
                           uint32_t already_tried,
                           uint32_t *out_existing_row_idx)
{
	const uint16_t our_salt = meta.salt;
	const uint32_t mask = aht->capacity_mask;
	const uint32_t step = meta.step;

	for (uint32_t tries = already_tried; tries < aht->capacity; ++tries)
	{
		AggHtEntry &e = aht->entries[slot];
		if (EntryIsEmpty(e))
		{
			e.value = PackEntry(our_salt, group_row_idx);
			*out_existing_row_idx = group_row_idx;
			return true;
		}
		if (EntrySalt(e) == our_salt)
		{
			const uint32_t existing_idx = EntryRowIndex(e);
			const uint8_t *existing_ptr = TupleDataCollectionGetRowConst(tdc, existing_idx);
				if (MatchGroupRow(layout, tdc, group_row_ptr, tdc, existing_ptr))
			{
				*out_existing_row_idx = existing_idx;
				return false;
			}
		}
		slot = (slot + step) & mask;
	}

	ereport(ERROR,
	        (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
	         errmsg("pg_yaap: AggregateHashTable full (capacity=%u)",
	                aht->capacity)));
	pg_unreachable();
}

}  /* namespace */

uint32_t
AggregateHashTableChooseCapacity(uint32_t max_groups)
{
	constexpr uint32_t kMinCapacity = 32;
	constexpr uint32_t kMaxCapacity = 1u << 27;
	uint64_t needed = static_cast<uint64_t>(max_groups < 1 ? 1u : max_groups);
	needed = needed + (needed >> 1) + 1u;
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
	Assert(capacity > 0 && (capacity & (capacity - 1)) == 0);

	aht->capacity      = capacity;
	aht->capacity_mask = capacity - 1u;
	aht->tdc_dp        = tdc_dp;
	aht->row_refs_dp   = InvalidDsaPointer;
	aht->row_ref_capacity = 0;
	SpinLockInit(&aht->mutex);
	aht->_pad = 0;

	/* dsa_allocate0 gives value=0, a valid packed [salt=0,row=0] entry. */
	for (uint32_t i = 0; i < capacity; ++i)
		aht->entries[i].value = AHT_EMPTY_ENTRY_VALUE;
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

	const uint16_t salt = HashSalt(hash);
	const uint32_t step = ProbeStep(hash);
	uint32_t slot = static_cast<uint32_t>(hash) & aht->capacity_mask;
	uint8_t *canonical_row = nullptr;

	/* Partition owner serializes combine; appending may allocate or ERROR. */
	for (uint32_t tries = 0; tries < aht->capacity; ++tries)
	{
		AggHtEntry &entry = aht->entries[slot];
		if (EntryIsEmpty(entry))
		{
			const uint32_t global_row_index = *row_count;
			buffer::YaapSegmentedRowHandle handle;
			TupleDataCollection *store = nullptr;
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
			for (uint16_t agg_idx = 0; agg_idx < layout->aggregate_count; ++agg_idx)
			{
				const TdcAggregateDesc &agg = layout->aggregates[agg_idx];
				if (agg.kind == TdcAggKind::MIN_INT64 || agg.kind == TdcAggKind::MIN_NUMERIC)
				{
					const int64_t init_min = INT64_MAX;
					std::memcpy(canonical_row + agg.offset, &init_min, sizeof(init_min));
				}
				else if (agg.kind == TdcAggKind::MAX_INT64 || agg.kind == TdcAggKind::MAX_NUMERIC)
				{
					const int64_t init_max = INT64_MIN;
					std::memcpy(canonical_row + agg.offset, &init_max, sizeof(init_max));
				}
				else if (agg.kind == TdcAggKind::MIN_STRING || agg.kind == TdcAggKind::MAX_STRING)
				{
					const VecStringRef init_str{0, kTdcMinMaxStringEmptyOffset, 0};
					std::memcpy(canonical_row + agg.offset, &init_str, sizeof(init_str));
				}
			}
			auto *segment = buffer::YaapSharedSegmentResolve(dsa, arena_dp, handle.segment);
			if (segment == nullptr || !AggregateHashTableRecordSegmentRow(dsa, aht,
				global_row_index, arena_dp, segment->self_dp, handle.segment, handle.row_index))
			{
				ereport(ERROR, (errmsg("pg_yaap: segmented hash aggregate row reference append failed")));
			}
			entry.value = PackEntry(salt, global_row_index);
			++*row_count;
			CombineAggregates(layout, canonical_row, src_row, store, src_tdc);
			return;
		}

		if (EntrySalt(entry) == salt)
		{
			const uint32_t existing_index = EntryRowIndex(entry);
			const TupleDataCollection *store = nullptr;
			const uint8_t *existing_row = ResolveSegmentedHitRowAndStore(
				dsa, aht, existing_index, arena_dp, &store);
			if (existing_row != nullptr && store != nullptr &&
				MatchGroupRow(layout, store, existing_row, src_tdc, src_row))
			{
				CombineAggregates(layout, const_cast<uint8_t *>(existing_row), src_row,
					const_cast<TupleDataCollection *>(store), src_tdc);
				return;
			}
		}
		slot = (slot + step) & aht->capacity_mask;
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

	for (uint32_t i = 0; i < aht->capacity; ++i)
		aht->entries[i].value = AHT_EMPTY_ENTRY_VALUE;

	const uint32_t row_count = pg_atomic_read_u32(&tdc->row_count);
	for (uint32_t row_idx = 0; row_idx < row_count; ++row_idx)
	{
		const uint8_t *row_ptr = TupleDataCollectionGetRowConst(tdc, row_idx);
		const uint64_t hash = HashGroupRow(layout, tdc, row_ptr);
		const uint16_t salt = HashSalt(hash);
		const uint32_t mask = aht->capacity_mask;
		const uint32_t step = ProbeStep(hash);
		uint32_t slot = static_cast<uint32_t>(hash) & mask;

		for (uint32_t tries = 0; tries < aht->capacity; ++tries)
		{
			AggHtEntry &e = aht->entries[slot];
			if (EntryIsEmpty(e))
			{
				e.value = PackEntry(salt, row_idx);
				break;
			}
			slot = (slot + step) & mask;
			if (tries + 1 == aht->capacity)
				ereport(ERROR,
				        (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
				         errmsg("pg_yaap: AggregateHashTable rehash failed (capacity=%u)",
				                aht->capacity)));
		}
	}
}

void
AggregateHashTableRehashSegmented(AggregateHashTable *aht, dsa_area *dsa,
                                  dsa_pointer arena_dp, TupleDataCollection *flat_tdc,
                                  const TupleDataLayout *layout)
{
	Assert(aht != nullptr && dsa != nullptr && flat_tdc != nullptr && layout != nullptr);
	for (uint32_t i = 0; i < aht->capacity; ++i)
		aht->entries[i].value = AHT_EMPTY_ENTRY_VALUE;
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
		const uint16_t salt = HashSalt(hash);
		uint32_t slot = static_cast<uint32_t>(hash) & aht->capacity_mask;
		const uint32_t step = ProbeStep(hash);
		for (uint32_t tries = 0; tries < aht->capacity; ++tries)
		{
			if (EntryIsEmpty(aht->entries[slot]))
			{
				aht->entries[slot].value = PackEntry(salt, row_idx);
				break;
			}
			slot = (slot + step) & aht->capacity_mask;
			if (tries + 1 == aht->capacity)
				ereport(ERROR, (errmsg("pg_yaap: segmented AHT rehash failed")));
		}
	}
}

bool
AggregateHashTableShouldResize(const AggregateHashTable *aht,
                               TupleDataCollection *tdc)
{
	Assert(aht != nullptr && tdc != nullptr);
	const uint32_t row_count = pg_atomic_read_u32(&tdc->row_count);
	return static_cast<uint64_t>(row_count) * 3u >=
		static_cast<uint64_t>(aht->capacity) * 2u;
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

	if (segment_dsa == nullptr &&
		!DsaPointerIsValid(aht->row_refs_dp) &&
		layout->column_count == 1 &&
		layout->columns[0].kind == TdcColumnKind::INT32 &&
		!chunk.has_any_dictionary_on_slot(static_cast<uint8_t>(layout->columns[0].src_col_idx)) &&
		!chunk.is_constant(static_cast<uint8_t>(layout->columns[0].src_col_idx)))
	{
		bool has_sentinel_agg = false;
		for (uint16_t a = 0; a < layout->aggregate_count; ++a)
		{
			const TdcAggKind ak = layout->aggregates[a].kind;
			if (ak == TdcAggKind::MIN_INT64 || ak == TdcAggKind::MIN_NUMERIC ||
				ak == TdcAggKind::MAX_INT64 || ak == TdcAggKind::MAX_NUMERIC ||
				ak == TdcAggKind::MIN_STRING || ak == TdcAggKind::MAX_STRING)
			{
				has_sentinel_agg = true;
				break;
			}
		}
		if (!has_sentinel_agg)
		{
			const TdcColumnDesc &col = layout->columns[0];
			const uint16_t val_width = layout->validity_width;
			bool any_null = false;
			if (val_width > 0)
			{
				const uint8_t *__restrict key_nulls = chunk.nulls[col.src_col_idx];
				uint8_t null_acc = 0;
				for (uint16_t i = 0; i < count; ++i)
					null_acc |= key_nulls[inputs[i].row_idx];
				any_null = (null_acc != 0);
			}
			if (!any_null)
			{
				const int32_t *__restrict key_col = chunk.int32_columns[col.src_col_idx];
				const uint16_t key_off = col.offset;
				const uint16_t val_off = val_width > 0 ? TupleDataLayoutValidityOffset(layout) : 0;
				const uint32_t capacity = aht->capacity;
				const uint32_t mask = aht->capacity_mask;
				AggHtEntry *__restrict entries = aht->entries;
				constexpr uint16_t kPrefetchDist = 8;
				const uint16_t pre = count < kPrefetchDist ? count : kPrefetchDist;
				for (uint16_t p = 0; p < pre; ++p)
					PrefetchEntry(aht, static_cast<uint32_t>(inputs[p].hash) & mask);

				SpinLockAcquire(&aht->mutex);
				SpinLockAcquire(&tdc->mutex);
				uint32_t row_count = pg_atomic_read_u32(&tdc->row_count);
				const uint32_t row_cap = tdc->row_capacity;
				const uint32_t row_width = tdc->row_width;
				uint8_t *const rows_base = tdc->rows;

				for (uint16_t i = 0; i < count; ++i)
				{
					if (i + kPrefetchDist < count)
						PrefetchEntry(aht, static_cast<uint32_t>(inputs[i + kPrefetchDist].hash) & mask);
					const uint16_t row_idx = inputs[i].row_idx;
					const uint64_t hash = inputs[i].hash;
					const int32_t key = key_col[row_idx];
					const uint16_t salt = HashSalt(hash);
					const uint32_t step = ProbeStep(hash);
					uint32_t slot = static_cast<uint32_t>(hash) & mask;
					uint32_t tries = 0;
					for (; tries < capacity; ++tries)
					{
						const uint64_t ev = entries[slot].value;
						if (ev == AHT_EMPTY_ENTRY_VALUE)
						{
							if (unlikely(row_count >= row_cap))
							{
								pg_atomic_write_u32(&tdc->row_count, row_count);
								SpinLockRelease(&tdc->mutex);
								SpinLockRelease(&aht->mutex);
								elog(ERROR, "pg_yaap: local hash aggregate row capacity exceeded");
							}
							const uint32_t cand = row_count++;
							uint8_t *dst = rows_base + static_cast<size_t>(cand) * row_width;
							std::memcpy(dst + key_off, &key, sizeof(key));
							if (val_width > 0)
								std::memset(dst + val_off, 0, val_width);
							entries[slot].value = PackEntry(salt, cand);
							results[i].row_idx = row_idx;
							results[i].canonical_row_idx = cand;
							results[i].inserted = true;
							break;
						}
						if (EntryValueSalt(ev) == salt)
						{
							const uint32_t existing = EntryValueRowIndex(ev);
							const uint8_t *erow = rows_base + static_cast<size_t>(existing) * row_width;
							int32_t existing_key;
							std::memcpy(&existing_key, erow + key_off, sizeof(existing_key));
							if (existing_key == key && (val_width == 0 || (erow[val_off] & 1u) == 0))
							{
								results[i].row_idx = row_idx;
								results[i].canonical_row_idx = existing;
								results[i].inserted = false;
								break;
							}
						}
						slot = (slot + step) & mask;
					}
					if (unlikely(tries >= capacity))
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
	}

	ProbeMeta probe_meta[PIPELINE_DEFAULT_CHUNK_SIZE];
	uint32_t current_slot[PIPELINE_DEFAULT_CHUNK_SIZE];
	uint32_t probe_tries[PIPELINE_DEFAULT_CHUNK_SIZE];
	uint16_t active[PIPELINE_DEFAULT_CHUNK_SIZE];
	uint16_t deferred[PIPELINE_DEFAULT_CHUNK_SIZE];
	const uint8_t *match_rows[ProbeVector::kWidth];
	uint16_t match_input_indices[ProbeVector::kWidth];
	uint16_t match_row_indices[ProbeVector::kWidth];
	uint32_t match_existing_indices[ProbeVector::kWidth];
	bool match_results[ProbeVector::kWidth];
	bool resolved[PIPELINE_DEFAULT_CHUNK_SIZE];
	Assert(count <= PIPELINE_DEFAULT_CHUNK_SIZE);

	for (uint16_t i = 0; i < count; ++i)
	{
		probe_meta[i] = BuildProbeMeta(aht, inputs[i].hash);
		current_slot[i] = probe_meta[i].slot;
		probe_tries[i] = 0;
		active[i] = i;
		resolved[i] = false;
		PrefetchEntry(aht, probe_meta[i].slot);
	}

	SpinLockAcquire(&aht->mutex);
	{
		uint16_t active_count = count;
		while (active_count > 0)
		{
			uint16_t deferred_count = 0;
			uint16_t pos = 0;

			while (pos < active_count)
			{
				ProbeVector vec;
				uint16_t wanted_salts[ProbeVector::kWidth];
				ProbeVectorInit(vec);
				while (pos < active_count && vec.count < ProbeVector::kWidth)
				{
					const uint16_t input_idx = active[pos++];
					if (probe_tries[input_idx] >= aht->capacity)
						ereport(ERROR,
						        (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
						         errmsg("pg_yaap: AggregateHashTable full (capacity=%u)",
						                aht->capacity)));
					const uint32_t slot = current_slot[input_idx];
					const uint16_t lane = vec.count;
					ProbeVectorAppend(vec,
						input_idx,
						aht->entries[slot].value,
						probe_meta[input_idx].salt);
					wanted_salts[lane] = probe_meta[input_idx].salt;
				}
				#if defined(__aarch64__)
				ProbeVectorFinalizeMasks(vec, wanted_salts);
				#endif

				uint16_t match_count = 0;
				for (uint16_t lane = 0; lane < vec.count; ++lane)
				{
					const uint16_t input_idx = vec.lane_input[lane];
					const uint16_t lane_bit = static_cast<uint16_t>(1u << lane);
					const uint32_t slot = current_slot[input_idx];
					AggHtEntry &entry = aht->entries[slot];

					if ((vec.empty_mask & lane_bit) != 0 && EntryIsEmpty(entry))
					{
						uint8_t *candidate_row = nullptr;
						const uint32_t candidate_idx = TupleDataCollectionAppendRow(tdc, &candidate_row);
						if (candidate_idx == TDC_INVALID_ROW_INDEX)
							elog(ERROR, "pg_yaap: local hash aggregate row capacity exceeded");

						ScatterGroupOnly(layout, tdc, candidate_row, chunk, inputs[input_idx].row_idx);
						entry.value = PackEntry(probe_meta[input_idx].salt, candidate_idx);
						results[input_idx].row_idx = inputs[input_idx].row_idx;
						results[input_idx].canonical_row_idx = candidate_idx;
						results[input_idx].inserted = true;
						resolved[input_idx] = true;
						continue;
					}

					const uint64_t value = entry.value;
					if (!EntryValueIsEmpty(value) &&
						EntryValueSalt(value) == probe_meta[input_idx].salt)
					{
						const uint32_t existing_idx = EntryValueRowIndex(value);
						match_rows[match_count] = TupleDataCollectionGetRowConst(tdc, existing_idx);
						match_input_indices[match_count] = input_idx;
						match_row_indices[match_count] = inputs[input_idx].row_idx;
						match_existing_indices[match_count] = existing_idx;
						++match_count;
						continue;
					}

					current_slot[input_idx] = (slot + probe_meta[input_idx].step) & aht->capacity_mask;
					++probe_tries[input_idx];
					PrefetchEntry(aht, current_slot[input_idx]);
					deferred[deferred_count++] = input_idx;
				}

				if (match_count > 0)
				{
					if (segment_dsa != nullptr && DsaPointerIsValid(aht->row_refs_dp))
					{
						const auto *refs = static_cast<const buffer::YaapSegmentRowRefTable *>(
							dsa_get_address(segment_dsa, aht->row_refs_dp));
						for (uint16_t m = 0; m < match_count; ++m)
						{
							const auto *ref = buffer::YaapSegmentRowRefGet(segment_dsa, refs,
								match_existing_indices[m]);
							if (ref == nullptr)
								ereport(ERROR, (errmsg("pg_yaap: segmented AHT match reference missing")));
								auto *segment = buffer::YaapSharedSegmentResolve(
									segment_dsa, segment_arena_dp, ref->segment);
							auto *row_store = segment != nullptr
								? static_cast<TupleDataCollection *>(dsa_get_address(segment_dsa,
									segment->payload_dp)) : nullptr;
							const uint8_t *row = AggregateHashTableResolveRow(segment_dsa, aht,
								tdc, match_existing_indices[m], segment_arena_dp);
							if (row_store == nullptr || row == nullptr)
								ereport(ERROR, (errmsg("pg_yaap: segmented AHT match row unavailable")));
							match_results[m] = MatchGroup(layout, row_store, row, chunk,
								match_row_indices[m]);
						}
					}
					else
						MatchGroupBatch(layout, tdc, match_rows, chunk,
							match_row_indices, match_count, match_results);
					for (uint16_t m = 0; m < match_count; ++m)
					{
						const uint16_t input_idx = match_input_indices[m];
						if (match_results[m])
						{
							results[input_idx].row_idx = inputs[input_idx].row_idx;
							results[input_idx].canonical_row_idx = match_existing_indices[m];
							results[input_idx].inserted = false;
							resolved[input_idx] = true;
							continue;
						}

						const uint32_t slot = current_slot[input_idx];
						current_slot[input_idx] = (slot + probe_meta[input_idx].step) & aht->capacity_mask;
						++probe_tries[input_idx];
						PrefetchEntry(aht, current_slot[input_idx]);
						deferred[deferred_count++] = input_idx;
					}
				}
			}

			for (uint16_t i = 0; i < deferred_count; ++i)
				active[i] = deferred[i];
			active_count = deferred_count;
		}
	}
	SpinLockRelease(&aht->mutex);

	for (uint16_t i = 0; i < count; ++i)
		Assert(resolved[i]);
}

void
AggregateHashTableCombineRow(AggregateHashTable *aht,
                             TupleDataCollection *tdc,
                             const TupleDataLayout *layout,
							 const TupleDataCollection *src_tdc,
                             const uint8_t *src_row,
                             uint64_t hash)
{
	Assert(aht != nullptr && tdc != nullptr && layout != nullptr && src_row != nullptr);

	const uint16_t our_salt = HashSalt(hash);
	const uint32_t mask     = aht->capacity_mask;
	uint32_t       slot     = static_cast<uint32_t>(hash) & mask;
	const uint32_t step     = ProbeStep(hash);

	uint8_t *canonical_row = nullptr;
	bool     overflow      = false;

	SpinLockAcquire(&aht->mutex);
	{
		for (uint32_t tries = 0; tries < aht->capacity; ++tries)
		{
			AggHtEntry &e = aht->entries[slot];
			if (EntryIsEmpty(e))
			{
				/* Miss: allocate a fresh canonical row, copy group cols, claim
				 * the slot. The new row's aggregate slots are zero from
				 * dsa_allocate0; CombineAggregates() below merges src into
				 * that zero state, leaving a fully-initialized canonical row
				 * before we drop the mutex. No window for a peer worker to
				 * see a half-built row. */
				uint8_t *new_row = nullptr;
				const uint32_t new_idx = TupleDataCollectionAppendRow(tdc, &new_row);
				if (new_idx == TDC_INVALID_ROW_INDEX)
				{
					overflow = true;
					break;
				}
				CopyGroupColumns(layout, src_tdc, src_row, tdc, new_row);
				for (uint16_t agg_idx = 0; agg_idx < layout->aggregate_count; ++agg_idx)
				{
					const TdcAggregateDesc &agg = layout->aggregates[agg_idx];
					if (agg.kind == TdcAggKind::MIN_INT64 || agg.kind == TdcAggKind::MIN_NUMERIC)
					{
						const int64_t init_min = INT64_MAX;
						std::memcpy(new_row + agg.offset, &init_min, sizeof(int64_t));
					}
					else if (agg.kind == TdcAggKind::MAX_INT64 || agg.kind == TdcAggKind::MAX_NUMERIC)
					{
						const int64_t init_max = INT64_MIN;
						std::memcpy(new_row + agg.offset, &init_max, sizeof(int64_t));
					}
					else if (agg.kind == TdcAggKind::MIN_STRING || agg.kind == TdcAggKind::MAX_STRING)
					{
						const VecStringRef init_str{0, kTdcMinMaxStringEmptyOffset, 0};
						std::memcpy(new_row + agg.offset, &init_str, sizeof(init_str));
					}
				}
				e.value       = PackEntry(our_salt, new_idx);
				canonical_row = new_row;
				break;
			}
			if (EntrySalt(e) == our_salt)
			{
				const uint32_t existing_idx = EntryRowIndex(e);
				const uint8_t *existing_ptr =
					TupleDataCollectionGetRowConst(tdc, existing_idx);
				if (MatchGroupRow(layout, src_tdc, src_row, tdc, existing_ptr))
				{
					canonical_row = TupleDataCollectionGetRow(tdc, existing_idx);
					break;
				}
			}
			slot = (slot + step) & mask;
		}

		if (canonical_row != nullptr)
			CombineAggregates(layout, canonical_row, src_row, tdc, src_tdc);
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
	const uint16_t salt = HashSalt(hash);
	const uint32_t step = ProbeStep(hash);
	uint32_t slot = static_cast<uint32_t>(hash) & aht->capacity_mask;
	SpinLockAcquire(&aht->mutex);
	for (uint32_t tries = 0; tries < aht->capacity; ++tries)
	{
		AggHtEntry &entry = aht->entries[slot];
		if (EntryIsEmpty(entry))
		{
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
			for (uint16_t agg_idx = 0; agg_idx < layout->aggregate_count; ++agg_idx)
			{
				const TdcAggregateDesc &agg = layout->aggregates[agg_idx];
				if (agg.kind == TdcAggKind::MIN_INT64 || agg.kind == TdcAggKind::MIN_NUMERIC)
				{
					const int64_t init_min = INT64_MAX;
					std::memcpy(*row + agg.offset, &init_min, sizeof(init_min));
				}
				else if (agg.kind == TdcAggKind::MAX_INT64 || agg.kind == TdcAggKind::MAX_NUMERIC)
				{
					const int64_t init_max = INT64_MIN;
					std::memcpy(*row + agg.offset, &init_max, sizeof(init_max));
				}
				else if (agg.kind == TdcAggKind::MIN_STRING || agg.kind == TdcAggKind::MAX_STRING)
				{
					const VecStringRef init_str{0, kTdcMinMaxStringEmptyOffset, 0};
					std::memcpy(*row + agg.offset, &init_str, sizeof(init_str));
				}
			}
			auto *segment = buffer::YaapSharedSegmentResolve(dsa, arena_dp, handle.segment);
			if (segment == nullptr || !AggregateHashTableRecordSegmentRow(dsa, aht,
				stable_row_idx, arena_dp, segment->self_dp, handle.segment, handle.row_index))
			{
				SpinLockRelease(&aht->mutex);
				ereport(ERROR, (errmsg("pg_yaap: segmented aggregate row reference append failed")));
			}
			entry.value = PackEntry(salt, stable_row_idx);
			++*row_count;
			SpinLockRelease(&aht->mutex);
			return true;
		}
		if (EntrySalt(entry) == salt)
		{
			const uint32_t existing_idx = EntryRowIndex(entry);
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
		}
		slot = (slot + step) & aht->capacity_mask;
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
		VecStringRef src_ref;
		std::memcpy(&src_ref, src_row + col.offset, sizeof(src_ref));
		const char *src_ptr = VecStringRefDataPtr(src_ref, src_heap);
		VecStringRef dst_ref;
		if ((src_ptr == nullptr && src_ref.len != 0) ||
			!TupleDataCollectionStoreStringBytes(dst_tdc, src_ptr, src_ref.len, &dst_ref))
			elog(ERROR, "pg_yaap: aggregate hash table string group copy failed");
		std::memcpy(dst_row + col.offset, &dst_ref, sizeof(dst_ref));
	}
	for (uint16_t agg_idx = 0; agg_idx < layout->aggregate_count; ++agg_idx)
	{
		const TdcAggregateDesc &agg = layout->aggregates[agg_idx];
		if (agg.kind != TdcAggKind::MIN_STRING && agg.kind != TdcAggKind::MAX_STRING)
			continue;
		VecStringRef src_ref;
		std::memcpy(&src_ref, src_row + agg.offset, sizeof(src_ref));
		if (src_ref.len == 0 && src_ref.offset == kTdcMinMaxStringEmptyOffset)
			continue;
		const char *src_ptr = VecStringRefDataPtr(src_ref, src_heap);
		VecStringRef dst_ref;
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
									  bool src_rows_known_unique)
{
	Assert(aht != nullptr && tdc != nullptr && layout != nullptr && src_tdc != nullptr && hashes != nullptr);
	const uint32_t mask = aht->capacity_mask;
	const bool has_strings = LayoutHasStringCols(layout);

	for (uint32_t i = 0; i < count; ++i)
		PrefetchEntry(aht, static_cast<uint32_t>(hashes[i]) & mask);

	for (uint32_t i = 0; i < count; ++i)
	{
		const uint8_t *src_row = TupleDataCollectionGetRowConst(src_tdc, start_row + i);
		const uint64_t hash = hashes[i];
		const uint16_t our_salt = HashSalt(hash);
		const uint32_t step = ProbeStep(hash);
		uint32_t slot = static_cast<uint32_t>(hash) & mask;
		bool done = false;

		if (src_rows_known_unique)
		{
			for (uint32_t tries = 0; tries < aht->capacity; ++tries)
			{
				AggHtEntry &e = aht->entries[slot];
				if (EntryIsEmpty(e))
				{
					uint8_t *new_row = nullptr;
					const uint32_t new_idx = TupleDataCollectionAppendRow(tdc, &new_row);
					if (new_idx == TDC_INVALID_ROW_INDEX)
						ereport(ERROR,
						        (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
						         errmsg("pg_yaap: AggregateHashTableCombineRowBatchFlat TDC full")));
					CopyWholeAggregateRow(layout, has_strings, src_tdc, src_row, tdc, new_row);
					e.value = PackEntry(our_salt, new_idx);
					if (inserted_out != nullptr)
						inserted_out[i] = 1;
					done = true;
					break;
				}
				slot = (slot + step) & mask;
			}
			if (!done)
				ereport(ERROR,
				        (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
				         errmsg("pg_yaap: AggregateHashTableCombineRowBatchFlat AHT full (capacity=%u)",
				                aht->capacity)));
			continue;
		}

		for (uint32_t tries = 0; tries < aht->capacity; ++tries)
		{
			AggHtEntry &e = aht->entries[slot];
			if (EntryIsEmpty(e))
			{
				uint8_t *new_row = nullptr;
				const uint32_t new_idx = TupleDataCollectionAppendRow(tdc, &new_row);
				if (new_idx == TDC_INVALID_ROW_INDEX)
					ereport(ERROR,
					        (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
					         errmsg("pg_yaap: AggregateHashTableCombineRowBatchFlat TDC full")));
				CopyWholeAggregateRow(layout, has_strings, src_tdc, src_row, tdc, new_row);
				e.value = PackEntry(our_salt, new_idx);
				if (inserted_out != nullptr)
					inserted_out[i] = 1;
				done = true;
				break;
			}
			if (EntrySalt(e) == our_salt)
			{
				const uint32_t existing_idx = EntryRowIndex(e);
				uint8_t *existing_ptr = TupleDataCollectionGetRow(tdc, existing_idx);
				if (MatchGroupRow(layout, src_tdc, src_row, tdc, existing_ptr))
				{
					if (layout->aggregate_count > 0)
						CombineAggregates(layout, existing_ptr, src_row, tdc, src_tdc);
					if (inserted_out != nullptr)
						inserted_out[i] = 0;
					done = true;
					break;
				}
			}
			slot = (slot + step) & mask;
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
	const bool has_strings = LayoutHasStringCols(layout);
	auto *row_refs_table = static_cast<buffer::YaapSegmentRowRefTable *>(
		dsa_get_address(dsa, aht->row_refs_dp));
	if (row_refs_table == nullptr)
		ereport(ERROR, (errmsg("pg_yaap: segmented hash aggregate row ref table missing")));

	for (uint32_t i = 0; i < count; ++i)
		PrefetchEntry(aht, static_cast<uint32_t>(hashes[i]) & mask);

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
		const uint16_t salt = HashSalt(hash);
		const uint32_t step = ProbeStep(hash);
		uint32_t slot = static_cast<uint32_t>(hash) & mask;
		bool done = false;

		if (src_rows_known_unique)
		{
			for (uint32_t tries = 0; tries < aht->capacity; ++tries)
			{
				AggHtEntry &entry = aht->entries[slot];
				if (EntryIsEmpty(entry))
				{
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

					CopyWholeAggregateRow(layout, has_strings, src_tdc, src_row, store, canonical_row);
					const auto ref_id = buffer::YaapSegmentRowRefAppendCached(dsa, row_refs_table,
						buffer::YaapSegmentRowRef{handle.segment, handle.row_index}, ref_cache);
					if (ref_id != global_row_index)
						ereport(ERROR, (errmsg("pg_yaap: segmented hash aggregate row reference append failed")));
					aht->row_ref_capacity = row_refs_table->capacity;

					entry.value = PackEntry(salt, global_row_index);
					++*row_count;
					done = true;
					break;
				}
				slot = (slot + step) & mask;
			}
			if (!done)
				ereport(ERROR, (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
							 errmsg("pg_yaap: segmented hash aggregate AHT full (capacity=%u)",
									aht->capacity)));
			continue;
		}

		for (uint32_t tries = 0; tries < aht->capacity; ++tries)
		{
			AggHtEntry &entry = aht->entries[slot];
			if (EntryIsEmpty(entry))
			{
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

				CopyWholeAggregateRow(layout, has_strings, src_tdc, src_row, store, canonical_row);
				const auto ref_id = buffer::YaapSegmentRowRefAppendCached(dsa, row_refs_table,
					buffer::YaapSegmentRowRef{handle.segment, handle.row_index}, ref_cache);
				if (ref_id != global_row_index)
					ereport(ERROR, (errmsg("pg_yaap: segmented hash aggregate row reference append failed")));
				aht->row_ref_capacity = row_refs_table->capacity;

				entry.value = PackEntry(salt, global_row_index);
				++*row_count;
				done = true;
				break;
			}

			if (EntrySalt(entry) == salt)
			{
				const uint32_t existing_index = EntryRowIndex(entry);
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
					if (MatchGroupRow(layout, store, existing_row, src_tdc, src_row))
					{
						CombineAggregates(layout, existing_row, src_row, store, src_tdc);
						done = true;
						break;
					}
				}
			}
			slot = (slot + step) & mask;
		}
		if (!done)
			ereport(ERROR, (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
						 errmsg("pg_yaap: segmented hash aggregate AHT full (capacity=%u)",
								aht->capacity)));
	}
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
