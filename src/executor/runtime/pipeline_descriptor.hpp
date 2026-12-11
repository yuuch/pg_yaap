#pragma once

/*
 * runtime/pipeline_descriptor.hpp
 *
 * Cross-process POD IR descriptors for a CompiledPlanImage plus leader
 * publication and symmetric worker reconstruction entry points.
 *
 * Static read-only metadata inside OpDescriptor/SharedChannelSpec/PipelineSpec
 * uses strictly relocatable 32-bit offsets (RelOffset / RelSlice<T>) relative
 * to the 64B-aligned plan image base — ZERO dsa_pointers appear in a frozen
 * CompiledPlanImage. Mutable per-execution runtime payloads live in DSA and
 * are materialized by PublishPlanImage.
 */

extern "C" {
#include "postgres.h"
#include "access/relscan.h"
#include "storage/block.h"
#include "storage/lwlock.h"
#include "port/atomics.h"
#include "utils/dsa.h"
}

#include <cstdint>
#include <memory>  // IWYU pragma: keep
#include <type_traits>
#include <unordered_map>

#include "postgres/types/pg_edge_codec.hpp"
#include "common/memory.hpp"  // IWYU pragma: keep
#include "expression/expr_executor.hpp"
#include "plan/compiled_plan_arena.hpp"
#include "row_store/tuple_data_layout.hpp"
#include "runtime/dsm_task_queue.hpp"
#include "types/logical_type.hpp"
#include "types/window_range_offset.hpp"

namespace pg_yaap {

namespace pipeline {

class  ExecOperator;
struct Pipeline;
struct ExecCtx;
struct PipelineSharedControl;        /* defined in dsm_control.hpp */

inline dsa_pointer
ResolveArenaDsaPointer(dsa_pointer aligned_base_dp, yaap::core::RelOffset off) noexcept
{
	return (!off.empty() && DsaPointerIsValid(aligned_base_dp))
		? static_cast<dsa_pointer>(aligned_base_dp + off.byte_offset)
		: InvalidDsaPointer;
}

template <typename T>
inline dsa_pointer
ResolveArenaSliceDsaPointer(dsa_pointer aligned_base_dp, yaap::core::RelSlice<T> slice) noexcept
{
	return (!slice.empty() && DsaPointerIsValid(aligned_base_dp))
		? static_cast<dsa_pointer>(aligned_base_dp + slice.byte_offset)
		: InvalidDsaPointer;
}

/* -------------------------------------------------------------------------
 * Operator kind tag (POD).
 * ------------------------------------------------------------------------- */
enum class OpKind : uint8_t {
	SEQ_SCAN               = 0,
	DELIM_SCAN             = 1,
	HASH_AGGREGATE         = 2,
	PERFECT_HASH_AGGREGATE = 3,
	HASH_JOIN              = 4,
	CROSS_PRODUCT          = 5,
	ORDER                  = 6,
	TOP_N                  = 7,
	OUTPUT                 = 8,
	FILTER                 = 9,
	PROJECTION             = 10,
	HASH_JOIN_PROBE        = 11,
	MATERIALIZE            = 12,
	WINDOW                 = 13,
	LIMIT                  = 14,
	DUMMY_SCAN             = 15,
	VALUES_SCAN            = 16,
	EXPAND_ROWS            = 17,
	HASH_JOIN_SOURCE       = 18,
	BITMAP_HEAP_SCAN       = 19,
	INDEX_SCAN             = 20,
	INDEX_ONLY_SCAN        = 21,
	STREAMING_WINDOW       = 22,
	RANGE_JOIN             = 23,
};

enum ColumnSchemaFlags : uint8_t {
	kColumnSchemaFlagNone           = 0,
	kColumnSchemaFlagDecimal        = 1 << 0,
	kColumnSchemaFlagSingleByteChar = 1 << 1,
};

struct ColumnSchema {
	Oid                               type_oid;
	int32                             typmod;
	int16_t                           typlen;
	bool                              typbyval;
	uint8_t                           schema_flags; /* ColumnSchemaFlags */
	uint16_t                          chunk_slot;   /* DataChunk slot [0, kDataChunkMaxSlots) */
	int16_t                           src_attno;    /* 1-based heap attno; 0 if not from SeqScan */
	yaap::core::PhysicalType          storage_phys; /* canonical PhysicalType storage bank */
	yaap::core::LogicalType           logical_type{};
	yaap::postgres::PgColumnCodecSpec codec{};
};

static_assert(std::is_trivially_copyable_v<ColumnSchema>,
              "ColumnSchema must remain trivially copyable for CompiledPlanArena");

inline bool
ColumnSchemaIsDecimal(const ColumnSchema &cs) noexcept
{
	return (cs.storage_phys == yaap::core::PhysicalType::INT64 ||
	        cs.storage_phys == yaap::core::PhysicalType::INT128) &&
	       ((cs.schema_flags & kColumnSchemaFlagDecimal) != 0 ||
	        cs.logical_type.id == yaap::core::LogicalTypeId::DECIMAL);
}

inline bool
ColumnSchemaIsSingleByteChar(const ColumnSchema &cs) noexcept
{
	return cs.storage_phys == yaap::core::PhysicalType::INT8 &&
	       ((cs.schema_flags & kColumnSchemaFlagSingleByteChar) != 0 ||
	        cs.logical_type.IsSingleByteChar());
}

inline bool
ColumnSchemaIsWideNumeric(const ColumnSchema &cs)
{
	if (!ColumnSchemaIsDecimal(cs))
		return false;
	if (cs.storage_phys == yaap::core::PhysicalType::INT128)
		return true;
	if (cs.logical_type.IsValid() && cs.logical_type.id == yaap::core::LogicalTypeId::DECIMAL)
		return cs.logical_type.precision > 18;
	if (cs.typmod < VARHDRSZ)
		return false;
	const int32_t precision = ((cs.typmod - VARHDRSZ) >> 16) & 0xFFFF;
	return precision > 18;
}

struct SchemaDescriptor {
	uint16_t     n_columns;
	uint16_t     _pad0;
	uint32_t     _pad1;
	ColumnSchema columns[FLEXIBLE_ARRAY_MEMBER];
};

inline const SchemaDescriptor *
ResolveArenaSchema(const void *base, uint32_t total_bytes, yaap::core::RelOffset off) noexcept
{
	if (base == nullptr || off.empty() || off.byte_offset + offsetof(SchemaDescriptor, columns) > total_bytes)
		return nullptr;
	const auto *schema = static_cast<const SchemaDescriptor *>(
		static_cast<const void *>(static_cast<const uint8_t *>(base) + off.byte_offset));
	const size_t required = offsetof(SchemaDescriptor, columns) +
		static_cast<size_t>(schema->n_columns) * sizeof(ColumnSchema);
	if (off.byte_offset + required > total_bytes)
		return nullptr;
	return schema;
}

inline const TupleDataLayout *
ResolveArenaLayout(const void *base, uint32_t total_bytes, yaap::core::RelOffset off) noexcept
{
	if (base == nullptr || off.empty() || (off.byte_offset % alignof(TupleDataLayout)) != 0 ||
	    off.byte_offset + offsetof(TupleDataLayout, columns) > total_bytes)
		return nullptr;
	const auto *layout = static_cast<const TupleDataLayout *>(
		static_cast<const void *>(static_cast<const uint8_t *>(base) + off.byte_offset));
	if (layout->total_bytes < offsetof(TupleDataLayout, columns) ||
	    static_cast<uint64_t>(off.byte_offset) + layout->total_bytes > total_bytes)
		return nullptr;
	return layout;
}

inline yaap::core::RelOffset
PackTupleDataLayout(yaap::core::CompiledPlanArenaBuilder &arena, const TupleDataLayoutSpec &spec)
{
	const uint32_t bytes = TupleDataLayoutSerializedBytes(spec);
	const yaap::core::RelOffset off = arena.AllocateRawBytes(bytes, alignof(TupleDataLayout));
	if (off.empty())
		return off;
	TupleDataLayoutSerializeTo(spec, arena.MutableRawPtr(off, bytes), bytes);
	return off;
}

enum FilterInputFlags : uint8_t {
	kFilterInputFlagNone                 = 0,
	kFilterInputFlagTargetDecimal        = 1 << 0,
	kFilterInputFlagSourceDecimal        = 1 << 1,
	kFilterInputFlagSourceSingleByteChar = 1 << 2,
};

struct FilterInputDesc {
	uint16_t                 attno;
	uint16_t                 dst_col;
	yaap::core::PhysicalType storage_phys;
	yaap::core::PhysicalType source_phys;
	uint8_t                  numeric_scale;
	uint8_t                  flags;

	constexpr bool is_decimal() const noexcept
	{
		return (storage_phys == yaap::core::PhysicalType::INT64 ||
		        storage_phys == yaap::core::PhysicalType::INT128) &&
		       (flags & kFilterInputFlagTargetDecimal) != 0;
	}
	constexpr bool source_is_decimal() const noexcept
	{
		return (source_phys == yaap::core::PhysicalType::INT64 ||
		        source_phys == yaap::core::PhysicalType::INT128) &&
		       (flags & kFilterInputFlagSourceDecimal) != 0;
	}
	constexpr bool source_is_single_byte_char() const noexcept
	{
		return source_phys == yaap::core::PhysicalType::INT8 &&
		       (flags & kFilterInputFlagSourceSingleByteChar) != 0;
	}
};

struct FilterOpBody {
	yaap::core::FlatExprProgramDesc program;
};

struct ProjectOpBody {
	yaap::core::FlatExprProgramDesc program;
};

enum class HashJoinOutputSide : uint8_t {
	LEFT  = 0,
	RIGHT = 1,
	MARK  = 2,
};

struct HashJoinFilterInputDesc {
	HashJoinOutputSide       side;
	yaap::core::PhysicalType storage_phys;
	yaap::core::PhysicalType source_phys;
	uint8_t                  numeric_scale;
	uint8_t                  flags;
	uint8_t                  _pad0;
	uint16_t                 input_chunk_slot;

	constexpr bool is_decimal() const noexcept
	{
		return (storage_phys == yaap::core::PhysicalType::INT64 ||
		        storage_phys == yaap::core::PhysicalType::INT128) &&
		       (flags & kFilterInputFlagTargetDecimal) != 0;
	}
	constexpr bool source_is_decimal() const noexcept
	{
		return (source_phys == yaap::core::PhysicalType::INT64 ||
		        source_phys == yaap::core::PhysicalType::INT128) &&
		       (flags & kFilterInputFlagSourceDecimal) != 0;
	}
};

enum HashJoinOutFlags : uint8_t {
	kHashJoinOutFlagNone    = 0,
	kHashJoinOutFlagValid   = 1 << 0,
	kHashJoinOutFlagDecimal = 1 << 1,
};

struct HashJoinOutputColumnDesc {
	HashJoinOutputSide       side;
	yaap::core::PhysicalType storage_phys;
	uint8_t                  flags;
	uint8_t                  _pad0;
	uint16_t                 input_chunk_slot;
	uint16_t                 output_chunk_slot;

	constexpr bool is_valid() const noexcept
	{
		return (flags & kHashJoinOutFlagValid) != 0;
	}
	constexpr bool is_decimal() const noexcept
	{
		return (storage_phys == yaap::core::PhysicalType::INT64 ||
		        storage_phys == yaap::core::PhysicalType::INT128) &&
		       (flags & kHashJoinOutFlagDecimal) != 0;
	}
};

enum class HashJoinMatchMode : uint8_t {
	INNER           = 0,
	SEMI            = 1,
	ANTI            = 2,
	LEFT            = 3,
	RIGHT           = 4,
	BUILD_SEMI      = 5,
	BUILD_ANTI      = 6,
	MARK            = 7,
	MARK_FILTER_NOT = 8,
	FULL            = 9,
	SINGLE          = 10,
};

inline bool HashJoinTracksBuildMatches(HashJoinMatchMode mode) {
	return mode == HashJoinMatchMode::RIGHT ||
	       mode == HashJoinMatchMode::FULL ||
	       mode == HashJoinMatchMode::BUILD_SEMI ||
	       mode == HashJoinMatchMode::BUILD_ANTI;
}

inline bool HashJoinScansBuildResults(HashJoinMatchMode mode) {
	return HashJoinTracksBuildMatches(mode);
}

inline bool HashJoinEmitsBuildMatch(HashJoinMatchMode mode, bool matched) {
	return mode == HashJoinMatchMode::BUILD_SEMI ? matched : !matched;
}

inline bool HashJoinNeedsUnmatchedBuildRows(HashJoinMatchMode mode) {
	return mode == HashJoinMatchMode::RIGHT ||
	       mode == HashJoinMatchMode::FULL ||
	       mode == HashJoinMatchMode::BUILD_ANTI;
}

static constexpr uint32_t MAX_SEQ_SCAN_RUNTIME_FILTERS = 4;
static constexpr uint32_t MAX_HASH_JOIN_RUNTIME_FILTERS = 2;

/*
 * Mutable DSA-resident runtime Bloom + Min/Max filter produced by a
 * ExecHashJoin build pipeline and consumed by an upstream ExecSeqScan.
 */
struct HashJoinRuntimeFilter {
	slock_t                  mutex;
	pg_atomic_uint32         ready;          /* 0 = building, 1 = finalized & readable */
	uint8_t                  empty_build;    /* 1 iff total_rows == 0 */
	uint8_t                  bloom_usable;   /* 1 iff words_dp valid & not saturated */
	uint8_t                  has_minmax;     /* 1 iff total_rows > 0 */
	yaap::core::PhysicalType key_phys;       /* canonical PhysicalType of join key */
	uint32_t                 num_words;      /* power of 2, 0 if bloom disabled */
	uint32_t                 word_mask;      /* num_words - 1 */
	uint64_t                 estimated_rows; /* optimizer build cardinality hint */
	uint64_t                 total_rows;     /* non-null build keys inserted */
	int64_t                  min_val;
	int64_t                  max_val;
	dsa_pointer              words_dp;       /* pg_atomic_uint64[num_words] */
};

/* Declarative compile-time spec packed in CompiledPlanHeader::runtime_filters. */
struct RuntimeFilterSpec {
	yaap::core::PhysicalType key_phys;
	uint8_t                  _pad0[7];
	uint64_t                 estimated_rows;
};

static inline uint64_t
RuntimeFilterHashKey(int64_t key)
{
	uint64_t x = static_cast<uint64_t>(key);
	x ^= x >> 33;
	x *= UINT64_C(0xff51afd7ed558ccd);
	x ^= x >> 33;
	x *= UINT64_C(0xc4ceb9fe1a85ec53);
	x ^= x >> 33;
	return x;
}

static inline uint64_t
RuntimeFilterWordMask(uint64_t h)
{
	return (UINT64_C(1) << (h & 63u)) |
	       (UINT64_C(1) << ((h >> 6) & 63u)) |
	       (UINT64_C(1) << ((h >> 12) & 63u));
}

/* Resolved runtime attachment passed to ExecSeqScan::AttachRuntimeFilter. */
struct SeqScanRuntimeFilterDesc {
	dsa_pointer              filter_dp;    /* HashJoinRuntimeFilter * in DSA */
	uint16_t                 attno;        /* 1-based PG attribute number */
	yaap::core::PhysicalType storage_phys; /* canonical PhysicalType storage bank */
	uint8_t                  _pad0;
};

/* Immutable arena spec inside SeqScanOpBody (no dsa_pointer). */
struct SeqScanRuntimeFilterSpec {
	uint16_t                 filter_id;    /* index into CompiledPlanHeader::runtime_filters */
	uint16_t                 attno;        /* 1-based PG attribute number */
	yaap::core::PhysicalType storage_phys; /* canonical PhysicalType storage bank */
	uint8_t                  _pad0[3];
};

/* Dynamic Top-N cutoff filter pushed from same-pipeline ExecTopN into ExecSeqScan. */
struct SeqScanTopNFilterSpec {
	uint32_t                 topn_channel_id; /* SharedChannelId holding TopNSharedPayload */
	uint16_t                 attno;           /* 1-based PG attribute number */
	yaap::core::PhysicalType storage_phys;    /* canonical PhysicalType storage bank */
	uint8_t                  asc;             /* 1 = ASC, 0 = DESC */
	uint8_t                  nulls_first;     /* 1 = NULLS FIRST, 0 = NULLS LAST */
	uint8_t                  has_null;        /* 1 iff TopN PrefixSortPlan encodes a 1B null tag */
	uint8_t                  enabled;         /* 1 iff TopN dynamic filter is attached */
	uint8_t                  _pad0;
};

struct HashJoinOpBody {
	yaap::core::RelOffset                          left_key_layout;
	yaap::core::RelOffset                          right_key_layout;
	yaap::core::RelOffset                          left_payload_layout;
	yaap::core::RelOffset                          right_payload_layout;
	yaap::core::RelSlice<HashJoinOutputColumnDesc> output_columns;
	yaap::core::RelSlice<HashJoinFilterInputDesc>  filter_inputs;
	yaap::core::FlatExprProgramDesc                filter_program;
	uint16_t                                       runtime_filter_ids[MAX_HASH_JOIN_RUNTIME_FILTERS];
	uint16_t                                       n_left_keys;
	uint16_t                                       n_right_keys;
	uint16_t                                       output_column_count;
	uint16_t                                       n_filter_inputs;
	HashJoinMatchMode                              join_mode;
	uint8_t                                        null_keys_match;
	uint8_t                                        n_runtime_filters;
	uint8_t                                        runtime_filter_key_idx[MAX_HASH_JOIN_RUNTIME_FILTERS];
	uint8_t                                        null_aware_mark;
	uint8_t                                        has_partition_probe;
	uint8_t                                        _pad0;
	uint32_t                                       max_rows;
};

struct CrossProductOpBody {
	yaap::core::RelOffset                          right_payload_layout;
	yaap::core::RelSlice<HashJoinOutputColumnDesc> output_columns;
	uint16_t                                       output_column_count;
	uint16_t                                       _pad0;
	uint32_t                                       max_rows;
};

enum class RangeJoinCmpOp : uint8_t {
	LT = 0,
	LE = 1,
	GT = 2,
	GE = 3,
};

struct RangeJoinPredDesc {
	uint16_t       probe_chunk_slot;
	uint16_t       build_col_idx;
	RangeJoinCmpOp cmp_op;
	uint8_t        _pad0[3];
	Oid            collation_oid;
};

struct RangeJoinOpBody {
	yaap::core::RelOffset                          right_payload_layout;
	yaap::core::RelSlice<HashJoinOutputColumnDesc> output_columns;
	yaap::core::RelSlice<HashJoinFilterInputDesc>  filter_inputs;
	yaap::core::FlatExprProgramDesc                filter_program;
	RangeJoinPredDesc                              preds[2];
	uint16_t                                       output_column_count;
	uint16_t                                       n_filter_inputs;
	uint8_t                                        n_preds;
	uint8_t                                        _pad0[3];
	uint32_t                                       max_rows;
};

/* -------------------------------------------------------------------------
 * Per-operator mutable shared payload PODs (DSA-resident at execution time).
 * ------------------------------------------------------------------------- */
struct DummyScanSharedPayload {
	pg_atomic_uint32 emitted;
	uint32_t         _pad;
};

struct ValuesScanSharedPayload {
	pg_atomic_uint32 next_row;
	uint32_t         total_rows;
};

struct SeqScanPartitionDesc {
	Oid      relid;
	uint16_t n_attno_map;
	uint16_t _pad0;
	uint32_t attno_map_byte_delta; /* byte offset from &parts[idx] to int16_t[n_attno_map] */
};

struct SeqScanPartitionRuntimeState {
	ParallelBlockTableScanDescData pbscan;
	BlockNumber                    nblocks;
	uint32_t                       _pad;
};

struct SeqScanSharedPayload {
	ParallelBlockTableScanDescData pbscan;
	BlockNumber                    total_blocks;
	uint32_t                       n_partitions;
	uint32_t                       sample_seed;
	uint32_t                       _sample_pad;
};

inline size_t
SeqScanPartitionStatesOffset() noexcept
{
	const size_t align = alignof(SeqScanPartitionRuntimeState);
	return (sizeof(SeqScanSharedPayload) + align - 1) & ~(align - 1);
}

inline SeqScanPartitionRuntimeState *
SeqScanPartitionStates(SeqScanSharedPayload *payload) noexcept
{
	if (payload == nullptr || payload->n_partitions == 0)
		return nullptr;
	return reinterpret_cast<SeqScanPartitionRuntimeState *>(
		reinterpret_cast<char *>(payload) + SeqScanPartitionStatesOffset());
}

struct BitmapScanPartitionRuntimeState {
	dsa_pointer shared_tbm_dp;
	BlockNumber nblocks;
	uint8_t     tbm_empty;
	uint8_t     _pad[3];
};

struct BitmapScanSharedPayload {
	dsa_pointer      shared_tbm_dp;
	pg_atomic_uint64 exact_pages;
	pg_atomic_uint64 lossy_pages;
	pg_atomic_uint32 next_partition;
	BlockNumber      total_blocks;
	uint32_t         n_partitions;
	uint32_t         estimated_heap_pages;
	uint8_t          wave_phase;
	uint8_t          tbm_empty;
	uint8_t          claim_partitions_atomically;
	uint8_t          _pad;
};

inline size_t
BitmapScanPartitionStatesOffset() noexcept
{
	const size_t align = alignof(BitmapScanPartitionRuntimeState);
	return (sizeof(BitmapScanSharedPayload) + align - 1) & ~(align - 1);
}

inline BitmapScanPartitionRuntimeState *
BitmapScanPartitionStates(BitmapScanSharedPayload *payload) noexcept
{
	if (payload == nullptr || payload->n_partitions == 0)
		return nullptr;
	return reinterpret_cast<BitmapScanPartitionRuntimeState *>(
		reinterpret_cast<char *>(payload) + BitmapScanPartitionStatesOffset());
}

struct IndexScanPartitionRuntimeState {
	dsa_pointer pscan_dp;
	BlockNumber nblocks;
	uint32_t    _pad;
};

struct IndexScanSharedPayload {
	dsa_pointer      pscan_dp;
	pg_atomic_uint64 heap_fetches;
	pg_atomic_uint32 next_partition;
	BlockNumber      total_blocks;
	uint32_t         n_partitions;
	uint32_t         max_workers;
	uint8_t          claim_partitions_atomically;
	uint8_t          _pad[3];
};

inline size_t
IndexScanPartitionStatesOffset() noexcept
{
	const size_t align = alignof(IndexScanPartitionRuntimeState);
	return (sizeof(IndexScanSharedPayload) + align - 1) & ~(align - 1);
}

inline IndexScanPartitionRuntimeState *
IndexScanPartitionStates(IndexScanSharedPayload *payload) noexcept
{
	if (payload == nullptr || payload->n_partitions == 0)
		return nullptr;
	return reinterpret_cast<IndexScanPartitionRuntimeState *>(
		reinterpret_cast<char *>(payload) + IndexScanPartitionStatesOffset());
}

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

struct HashJoinBatch {
	uint64_t         partition_mask;
	uint64_t         charged_bytes;
	uint32_t         row_count;
	uint32_t         hash_capacity;
	uint32_t         segment_count;
	uint32_t         segment_map_count;
	dsa_pointer      segments_dp;
	dsa_pointer      segment_map_dp;
	dsa_pointer      hash_table_dp;
	dsa_pointer      hash_links_dp;
	dsa_pointer      hash_salts_dp;
	dsa_pointer      key_refs_dp;
	dsa_pointer      row_refs_dp;
	uint32_t         partition_offsets[64];
	uint32_t         bucket_offsets[64];
	uint32_t         bucket_masks[64];
	pg_atomic_uint32 next_pin;
	pg_atomic_uint32 next_partition;
	dsa_pointer      matched_bitmap_dp;
	pg_atomic_uint32 unmatched_cursor;
	pg_atomic_uint32 matched_build_rows;
	uint8_t          is_subpartition;
	uint8_t          _sub_pad[7];
	dsa_pointer      sub_build_key_first_dp;
	dsa_pointer      sub_build_row_first_dp;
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

struct HashJoinSharedPayload {
	LWLock           mutex;
	uint64_t         directory_charged_bytes;
	uint64_t         owner_tag;
	uint32_t         local_state_slot_count;
	uint32_t         build_partition_count;
	uint32_t         hash_table_capacity;
	uint8_t          radix_bits;
	bool             combined;
	bool             build_rows_use_keys;
	bool             finalized;
	bool             partition_probe_mode;
	uint8_t          _pad0[3];
	pg_atomic_uint32 release_state;
	pg_atomic_uint32 build_has_null_key;
	pg_atomic_uint32 combine_prepare_state;
	uint32_t         combined_row_count;
	uint32_t         combined_key_heap_used;
	uint32_t         combined_row_heap_used;
	dsa_pointer      local_build_registry_dp;
	dsa_pointer      build_keys_dp;
	dsa_pointer      build_rows_dp;
	dsa_pointer      hash_table_dp;
	dsa_pointer      hash_buckets_dp;
	dsa_pointer      hash_links_dp;
	dsa_pointer      hash_salts_dp;
	dsa_pointer      partitions_dp;
	uint32_t         partition_mask;
	uint32_t         partition_shift;
	pg_atomic_uint32 combine_partitions_done;
	pg_atomic_uint32 finalize_partitions_done;
	dsa_pointer      segment_arena_dp;
	dsa_pointer      build_key_refs_dp;
	dsa_pointer      build_row_refs_dp;
	uint32_t         segmented_row_count;
	bool             segmented_build;
	bool             direct_segmented_build;
	uint8_t          _segmented_pad[2];
	int64_t          build_key_min;
	int64_t          build_key_max;
	uint64_t         build_non_null_key_rows;
	uint8_t          build_key_range_tracked;
	uint8_t          _key_range_pad[7];
};

struct CrossProductLocalBuildRegistryEntry {
	dsa_pointer build_rows_dp;
	uint32_t    row_count;
};

struct CrossProductSharedPayload {
	LWLock           mutex;
	uint32_t         local_state_slot_count;
	bool             finalized;
	uint8_t          _pad0[3];
	pg_atomic_uint32 release_state;
	uint32_t         combined_row_count;
	dsa_pointer      local_build_registry_dp;
	dsa_pointer      build_rows_dp;
	dsa_pointer      segment_arena_dp;
	dsa_pointer      segment_first_desc_dp;
	dsa_pointer      segment_desc_dp;
	uint32_t         segment_id;
	uint32_t         segment_generation;
	uint32_t         segment_row_count;
	bool             segment_backed;
	uint8_t          _segment_pad[3];
};

struct RangeJoinLocalBuildRegistryEntry {
	dsa_pointer build_rows_dp;
	uint64_t    charged_bytes;
	uint32_t    row_count;
	uint32_t    _pad0;
};

struct RangeJoinSharedPayload {
	LWLock           mutex;
	uint64_t         global_tdc_charged_bytes;
	uint64_t         finalize_charged_bytes;
	uint32_t         local_state_slot_count;
	bool             finalized;
	uint8_t          mode; /* 1 = PMJ, 2 = IEJoin */
	uint8_t          _pad0[2];
	pg_atomic_uint32 release_state;
	uint32_t         combined_row_count;
	dsa_pointer      local_build_registry_dp;
	dsa_pointer      build_rows_dp;
	dsa_pointer      sorted_l1_dp;
	dsa_pointer      sorted_l2_dp;
	dsa_pointer      perm_p_dp;
	dsa_pointer      prefix_l1_dp;
	dsa_pointer      prefix_l2_dp;
};

struct TopNSharedPayload {
	LWLock           mutex;
	pg_atomic_uint64 global_worst_w0;
	dsa_pointer      tdc_dp;
	dsa_pointer      tie_tdc_dp;
	dsa_pointer      sort_indices_dp;
	bool             finalized;
	bool             with_ties;
	uint8_t          _pad[2];
	uint32_t         offset_rows;
};

inline constexpr uint32_t kMaxOutputRingSlots = 32;

struct OutputSharedPayload {
	LWLock           mutex;
	uint32_t         slot_count;
	uint32_t         default_heap_capacity;
	uint32_t         free_count;
	uint32_t         ready_head;
	uint32_t         ready_tail;
	uint32_t         ready_count;
	uint32_t         waiting_workers;
	uint8_t          ring_needed;
	uint8_t          ring_initialized;
	uint8_t          _pad0[2];
	pg_atomic_uint32 ready_slots_approx;
	pg_atomic_uint32 receiver_done;
	dsa_pointer      slot_tdcs[kMaxOutputRingSlots];
	uint32_t         free_stack[kMaxOutputRingSlots];
	uint32_t         ready_ring[kMaxOutputRingSlots];
};

/* SortKeyDesc is defined in row_store/tuple_data_layout.hpp. */

enum class TableSampleModeDesc : uint8_t {
	NONE      = 0,
	SYSTEM    = 1,
	BERNOULLI = 2,
};

struct SeqScanOpBody {
	Oid                                        relid;
	uint32_t                                   n_partitions;
	yaap::core::RelOffset                      output_schema;
	yaap::core::RelSlice<FilterInputDesc>      filter_inputs;
	yaap::core::RelSlice<SeqScanPartitionDesc> partitions;
	yaap::core::FlatExprProgramDesc            filter_program;
	uint16_t                                   n_filter_inputs;
	uint8_t                                    n_runtime_filters;
	uint8_t                                    is_partitioned;
	uint8_t                                    sample_mode;
	uint8_t                                    sample_has_seed;
	uint8_t                                    _sample_pad[2];
	uint32_t                                   sample_seed;
	uint64_t                                   sample_cutoff;
	SeqScanRuntimeFilterSpec                   runtime_filters[MAX_SEQ_SCAN_RUNTIME_FILTERS];
	SeqScanTopNFilterSpec                      topn_filter;
};

enum class IndexKeyBoundKindDesc : uint8_t {
	SCALAR_CMP  = 0,
	IN_LIST     = 1,
	IS_NULL     = 2,
	IS_NOT_NULL = 3,
};

struct IndexKeyArgSpec {
	uint64_t                          inline_datum;
	yaap::core::RelOffset             datum_bytes;
	uint32_t                          datum_len;
	uint16_t                          param_slot;
	uint8_t                           is_const_null;
	uint8_t                           is_byval;
	int8_t                            decimal_scale;
	uint8_t                           is_decimal;
	uint8_t                           _pad[4];
	yaap::postgres::PgColumnCodecSpec codec;
};

struct IndexScanKeySpec {
	IndexKeyBoundKindDesc                 kind;
	uint8_t                               _pad0;
	uint16_t                              index_attno;
	int16_t                               strategy_num;
	uint16_t                              _pad1;
	Oid                                   subtype_oid;
	Oid                                   collation_oid;
	RegProcedure                          op_func_oid;
	Oid                                   rhs_type_oid;
	Oid                                   array_type_oid;
	yaap::core::RelSlice<IndexKeyArgSpec> args;
};

enum class BitmapNodeKindDesc : uint8_t {
	INDEX_LEAF = 0,
	BITMAP_AND = 1,
	BITMAP_OR  = 2,
};

struct BitmapNodeSpec {
	BitmapNodeKindDesc                     kind;
	uint8_t                                _pad0[3];
	Oid                                    index_oid;
	yaap::core::RelSlice<Oid>              partition_index_oids;
	yaap::core::RelSlice<IndexScanKeySpec> keys;
	yaap::core::RelSlice<uint32_t>         children;
};

struct BitmapScanOpBody {
	Oid                                        relid;
	uint32_t                                   n_partitions;
	uint32_t                                   bitmap_root;
	uint32_t                                   estimated_heap_pages;
	yaap::core::RelOffset                      output_schema;
	yaap::core::RelSlice<FilterInputDesc>      residual_filter_inputs;
	yaap::core::RelSlice<FilterInputDesc>      recheck_filter_inputs;
	yaap::core::RelSlice<SeqScanPartitionDesc> partitions;
	yaap::core::RelSlice<BitmapNodeSpec>       bitmap_nodes;
	yaap::core::FlatExprProgramDesc            residual_filter_program;
	yaap::core::FlatExprProgramDesc            recheck_filter_program;
	uint16_t                                   n_residual_filter_inputs;
	uint16_t                                   n_recheck_filter_inputs;
	uint8_t                                    n_runtime_filters;
	uint8_t                                    is_partitioned;
	uint8_t                                    _pad0[2];
	SeqScanRuntimeFilterSpec                   runtime_filters[MAX_SEQ_SCAN_RUNTIME_FILTERS];
};

struct IndexOnlyColMapSpec {
	uint16_t parent_attno;
	uint16_t index_attno;
};

struct IndexScanPartitionDesc {
	Oid      relid;
	Oid      index_oid;
	uint16_t n_attno_map;
	uint16_t _pad0;
	uint32_t attno_map_byte_delta;
};

struct IndexScanOpBody {
	Oid                                          relid;
	Oid                                          index_oid;
	uint32_t                                     n_partitions;
	uint32_t                                     estimated_heap_pages;
	uint64_t                                     estimated_index_rows;
	yaap::core::RelOffset                        output_schema;
	yaap::core::RelSlice<FilterInputDesc>        residual_filter_inputs;
	yaap::core::RelSlice<FilterInputDesc>        recheck_filter_inputs;
	yaap::core::RelSlice<IndexScanPartitionDesc> partitions;
	yaap::core::RelSlice<IndexScanKeySpec>       index_keys;
	yaap::core::RelSlice<IndexOnlyColMapSpec>    index_only_cols;
	yaap::core::FlatExprProgramDesc              residual_filter_program;
	yaap::core::FlatExprProgramDesc              recheck_filter_program;
	uint16_t                                     n_residual_filter_inputs;
	uint16_t                                     n_recheck_filter_inputs;
	uint8_t                                      n_runtime_filters;
	uint8_t                                      is_partitioned;
	uint8_t                                      is_index_only;
	uint8_t                                      is_backward;
	uint8_t                                      preserves_order;
	uint8_t                                      _pad0[3];
	SeqScanRuntimeFilterSpec                     runtime_filters[MAX_SEQ_SCAN_RUNTIME_FILTERS];
};

struct HashAggOpBody {
	yaap::core::RelOffset layout;
	uint32_t              max_groups;
	uint32_t              perfect_hash_capacity;
};

struct MaterializeOpBody {
	yaap::core::RelOffset layout;
};

struct DelimScanOpBody {
	uint32_t _reserved;
};

struct DummyScanOpBody {
	uint32_t _reserved;
};

struct ValuesScanOpBody {
	yaap::core::RelOffset                                 output_schema;
	yaap::core::RelSlice<yaap::core::FlatExprProgramDesc> row_programs;
};

struct OrderOpBody {
	yaap::core::RelSlice<SortKeyDesc> sort_keys;
	yaap::core::RelOffset             key_layout;
	yaap::core::RelOffset             payload_layout;
	uint64_t                          limit_count;
	uint64_t                          limit_offset;
	uint32_t                          max_rows;
	uint16_t                          n_sort_keys;
	uint16_t                          limit_param_slot;
	uint16_t                          offset_param_slot;
	bool                              limit_with_ties;
	bool                              has_limit;
	uint8_t                           _pad0[2];
};

struct TopNOpBody {
	yaap::core::RelOffset             input_schema;
	yaap::core::RelOffset             layout;
	yaap::core::RelSlice<SortKeyDesc> sort_keys;
	uint16_t                          n_sort_keys;
	uint8_t                           with_ties;
	uint8_t                           _pad0;
	uint32_t                          max_rows;
	uint32_t                          offset_rows;
};

enum class WindowFuncKind : uint8_t {
	ROW_NUMBER   = 0,
	RANK         = 1,
	DENSE_RANK   = 2,
	LAG          = 3,
	LEAD         = 4,
	SUM          = 5,
	COUNT        = 6,
	AVG          = 7,
	MIN          = 8,
	MAX          = 9,
	FIRST_VALUE  = 10,
	LAST_VALUE   = 11,
	NTH_VALUE    = 12,
	NTILE        = 13,
	PERCENT_RANK = 14,
	CUME_DIST    = 15,
};

enum class WindowFrameModeDesc : uint8_t {
	RANGE  = 0,
	ROWS   = 1,
	GROUPS = 2,
};

enum class WindowFrameBoundDesc : uint8_t {
	UNBOUNDED_PRECEDING = 0,
	OFFSET_PRECEDING    = 1,
	CURRENT_ROW         = 2,
	OFFSET_FOLLOWING    = 3,
	UNBOUNDED_FOLLOWING = 4,
};

enum class WindowFrameExcludeDesc : uint8_t {
	NO_OTHERS   = 0,
	CURRENT_ROW = 1,
	GROUP       = 2,
	TIES        = 3,
};

struct WindowFuncDesc {
	WindowFuncKind                kind;
	WindowFrameModeDesc           frame_mode;
	WindowFrameBoundDesc          frame_start;
	WindowFrameBoundDesc          frame_end;
	WindowFrameExcludeDesc        frame_exclude;
	uint16_t                      arg_col_idx;
	uint16_t                      default_col_idx;
	uint16_t                      arg2_col_idx;
	uint16_t                      out_chunk_slot;
	yaap::core::PhysicalType      out_storage_phys;
	uint8_t                       out_is_decimal;
	uint8_t                       avg_extra_scale;
	int64_t                       lag_offset;
	int64_t                       start_offset;
	int64_t                       end_offset;
	Oid                           arg_collation_oid;
	uint16_t                      filter_col_idx;
	uint8_t                       order_key_is_decimal;
	int8_t                        order_key_scale;
	Oid                           order_key_type_oid;
	yaap::core::WindowRangeOffset start_range_offset;
	yaap::core::WindowRangeOffset end_range_offset;
};

struct WindowOpBody {
	yaap::core::RelOffset                layout;
	yaap::core::RelSlice<uint16_t>       partition_keys;
	yaap::core::RelSlice<SortKeyDesc>    order_keys;
	yaap::core::RelSlice<WindowFuncDesc> window_funcs;
	uint16_t                             n_partition_keys;
	uint16_t                             n_order_keys;
	uint16_t                             n_window_funcs;
	uint16_t                             _pad0;
	uint64_t                             rank_limit;
};

struct LimitOpBody {
	uint64_t limit_count;
	uint64_t limit_offset;
	uint16_t limit_param_slot;
	uint16_t offset_param_slot;
	bool     has_limit;
	uint8_t  _pad0[3];
};

inline void
ResolveRuntimeLimitParam(const yaap::core::RuntimeParamTableView &params,
                         uint16_t slot_idx,
                         bool is_offset,
                         bool &out_is_null,
                         uint64_t &out_val)
{
	if (slot_idx >= params.count || params.entries == nullptr)
		throw yaap::core::CoreEvalError(
			yaap::core::CoreErrorCode::INTERNAL,
			"pg_yaap: runtime LIMIT/OFFSET parameter slot out of bounds");
	const yaap::core::RuntimeParamEntry &ent = params.entries[slot_idx];
	if (ent.is_null != 0)
	{
		out_is_null = true;
		out_val = 0;
		return;
	}
	int64_t sval = 0;
	switch (ent.bank_type)
	{
		case yaap::core::PhysicalType::INT8:
			sval = static_cast<int8_t>(ent.val.u8);
			break;
		case yaap::core::PhysicalType::INT16:
			sval = ent.val.i16;
			break;
		case yaap::core::PhysicalType::INT32:
			sval = ent.val.i32;
			break;
		case yaap::core::PhysicalType::UINT32:
			sval = static_cast<int64_t>(ent.val.u32);
			break;
		case yaap::core::PhysicalType::INT64:
			sval = ent.val.i64;
			break;
		default:
			throw yaap::core::CoreEvalError(
				yaap::core::CoreErrorCode::INTERNAL,
				"pg_yaap: unsupported runtime LIMIT/OFFSET parameter bank type");
	}
	if (sval < 0)
	{
		if (is_offset)
			throw yaap::core::CoreEvalError(
				yaap::core::CoreErrorCode::INTERNAL,
				"OFFSET must not be negative",
				ERRCODE_INVALID_ROW_COUNT_IN_RESULT_OFFSET_CLAUSE);
		throw yaap::core::CoreEvalError(
			yaap::core::CoreErrorCode::INTERNAL,
			"LIMIT must not be negative",
			ERRCODE_INVALID_ROW_COUNT_IN_LIMIT_CLAUSE);
	}
	out_is_null = false;
	out_val = static_cast<uint64_t>(sval);
}

struct ExpandRowsOpBody {
	yaap::core::RelOffset schema;
	uint16_t              count_slot;
	uint16_t              _pad[3];
};

struct OutputOpBody {
	yaap::core::RelOffset input_schema;
	yaap::core::RelOffset layout;
};

using OperatorId      = uint32_t;
using StageId         = uint32_t;
using SharedChannelId = uint32_t;
using MetaPipelineId  = uint32_t;
inline constexpr uint32_t kInvalidRuntimeId = UINT32_MAX;

struct OpRuntimeStats {
	pg_atomic_uint64 rows_out;
	pg_atomic_uint64 elapsed_ns;
	pg_atomic_uint64 calls;
};

/* Per-stage mutable execution slot in DSA, indexed by OpDescriptor::stage_id. */
struct StageExecSlot {
	OperatorId     operator_id;
	int32_t        pipeline_id;
	dsa_pointer    aux_dp; /* per-stage mutable state (e.g. MaterializeScanShared) */
	OpRuntimeStats stats;
};

/* Cross-stage mutable shared-state channel in DSA, indexed by SharedChannelId. */
struct SharedChannelState {
	OperatorId       owner_operator_id;
	StageId          producer_stage_id;
	StageId          last_consumer_stage_id;
	uint32_t         payload_borrowed;
	pg_atomic_uint32 remaining_consumers;
	uint32_t         _pad0;
	pg_atomic_uint64 payload_dp;
};

struct OpDescriptor {
	OpKind          kind;
	uint8_t         _pad0[3];
	OperatorId      operator_id;
	StageId         stage_id;
	SharedChannelId shared_channel_id;
	SharedChannelId secondary_channel_id;

	union OpBodyUnion {
		SeqScanOpBody      seq_scan;
		BitmapScanOpBody   bitmap_scan;
		IndexScanOpBody    index_scan;
		DummyScanOpBody    dummy_scan;
		ValuesScanOpBody   values_scan;
		DelimScanOpBody    delim_scan;
		MaterializeOpBody  materialize;
		HashAggOpBody      hash_agg;
		HashAggOpBody      perfect_hash_agg;
		HashJoinOpBody     hash_join;
		CrossProductOpBody cross_product;
		RangeJoinOpBody    range_join;
		OrderOpBody        order;
		TopNOpBody         top_n;
		OutputOpBody       output;
		FilterOpBody       filter;
		LimitOpBody        limit;
		ExpandRowsOpBody   expand_rows;
		ProjectOpBody      project;
		WindowOpBody       window;
	} body;
};

static_assert(std::is_trivially_copyable_v<OpDescriptor>,
              "OpDescriptor must be trivially copyable for CompiledPlanArena");
static_assert(std::is_standard_layout_v<OpDescriptor>,
              "OpDescriptor must be standard-layout for CompiledPlanArena");

/* Immutable per-pipeline descriptor packed inside CompiledPlanImage. */
struct PipelineSpec {
	int32_t                        pipeline_id;
	uint32_t                       stage_offset;
	uint32_t                       stage_count;
	MetaPipelineId                 meta_pipeline_id;
	yaap::core::RelSlice<uint32_t> depends_on;
};

static_assert(std::is_trivially_copyable_v<PipelineSpec>);
static_assert(std::is_standard_layout_v<PipelineSpec>);

/* Immutable shared-sink lifecycle group packed inside CompiledPlanImage. */
struct MetaPipelineSpec {
	MetaPipelineId                 meta_pipeline_id;
	int32_t                        sink_pipeline_id;
	SharedChannelId                sink_channel_id;
	OperatorId                     sink_operator_id;
	uint32_t                       completion_event_id;
	uint32_t                       _pad0;
	yaap::core::RelSlice<uint32_t> pipelines;
};

static_assert(std::is_trivially_copyable_v<MetaPipelineSpec>);
static_assert(std::is_standard_layout_v<MetaPipelineSpec>);

/* Explicit compiled Event DAG node packed inside CompiledPlanImage.
 * Decouples Event count/topology from Pipeline count (eliminates 3-events-per-pipeline). */
struct EventSpec {
	uint32_t                       event_id;
	int32_t                        pipeline_id;
	MetaPipelineId                 meta_pipeline_id;
	StageId                        target_stage_id;
	OperatorId                     operator_id;
	uint32_t                       initial_deps;
	EventAction                    action;
	EventStageRole                 stage_role;
	uint16_t                       stage_op_idx;
	yaap::core::RelSlice<uint32_t> successors;
};

static_assert(std::is_trivially_copyable_v<EventSpec>);
static_assert(std::is_standard_layout_v<EventSpec>);

/* Declarative runtime shared-payload kind materialized by PublishPlanImage.
 * Operator-private payloads (DummyScan, ValuesScan, Limit, HashAgg, Window,
 * TopN, Order, HashJoin, CrossProduct, SeqScan) use NONE and initialize their
 * own shared state inside InitializeShared{Source,Operator,Sink}State. */
enum class SharedPayloadKind : uint8_t {
	NONE                 = 0,
	MATERIALIZE          = 1,
	EXTERNAL_MATERIALIZE = 2, /* external_key = key into ExternalSpoolMap */
	OUTPUT               = 3,
};

/* Immutable cross-stage channel specification packed inside CompiledPlanImage. */
struct SharedChannelSpec {
	OperatorId        owner_operator_id;
	StageId           producer_stage_id;
	StageId           last_consumer_stage_id;
	uint32_t          consumer_count;
	SharedPayloadKind payload_kind;
	uint8_t           _pad0[3];
	uint32_t          _pad1;
	uint64_t          external_key;
};

static_assert(std::is_trivially_copyable_v<SharedChannelSpec>);
static_assert(std::is_standard_layout_v<SharedChannelSpec>);

inline constexpr uint32_t kCompiledPlanBinaryAbiTag =
	static_cast<uint32_t>((sizeof(OpDescriptor) << 16) ^
	                      (sizeof(PipelineSpec) << 10) ^
	                      (sizeof(MetaPipelineSpec) << 6) ^
	                      (sizeof(EventSpec) << 3) ^
	                      (sizeof(SharedChannelSpec) << 1) ^
	                      sizeof(RuntimeFilterSpec));

/* 64B-aligned immutable header at byte offset 0 of every CompiledPlanImage. */
struct alignas(64) CompiledPlanHeader {
	uint32_t                                magic;
	uint32_t                                binary_abi_tag;
	uint32_t                                total_bytes;
	uint32_t                                max_alignment;
	uint32_t                                num_pipelines;
	uint32_t                                num_meta_pipelines;
	uint32_t                                num_events;
	uint32_t                                num_operators;
	uint32_t                                num_stages;
	uint32_t                                num_shared_channels;
	uint32_t                                num_runtime_filters;
	uint32_t                                _hdr_pad0;
	yaap::core::RelSlice<PipelineSpec>      pipelines;
	yaap::core::RelSlice<MetaPipelineSpec>  meta_pipelines;
	yaap::core::RelSlice<EventSpec>         events;
	yaap::core::RelSlice<OpDescriptor>      stages;
	yaap::core::RelSlice<SharedChannelSpec> channels;
	yaap::core::RelSlice<RuntimeFilterSpec> runtime_filters;
};

/* Stage / SharedChannelState access helpers. */
const char *OpKindName(OpKind kind) noexcept;
void        StoreSharedPayloadOnDescriptor(const ExecOperator *op, dsa_pointer dp);
dsa_pointer LoadSharedPayloadFromDescriptor(const ExecOperator *op);
void        ClearSharedPayloadOnDescriptor(const ExecOperator *op);

/* Serialize or clone a variable-length TupleDataLayout into DSA for dynamic runtime use. */
dsa_pointer SerializeTupleDataLayout(const TupleDataLayoutSpec &spec, dsa_area *dsa);
dsa_pointer CloneTupleDataLayoutInDsa(const TupleDataLayout *src, dsa_area *dsa);

/* -------------------------------------------------------------------------
 * CompiledPlanImage lifecycle & symmetric Leader/Worker kernel attachment.
 * ------------------------------------------------------------------------- */
using ExternalSpoolMap = std::unordered_map<uint64_t, dsa_pointer>;

void AcquireCompiledPlanPartitionLocks(const yaap::core::FrozenCompiledPlan &plan);

const void *PublishPlanImage(const yaap::core::FrozenCompiledPlan &plan,
                             dsa_area *dsa,
                             PipelineSharedControl *ctl,
                             const ExternalSpoolMap *external_spools = nullptr);

bool FindPublishedOutputSink(dsa_area *dsa,
                             const PipelineSharedControl *ctl,
                             uint32_t &out_meta_pipeline_id,
                             const SchemaDescriptor *&out_schema,
                             const TupleDataLayout *&out_layout,
                             dsa_pointer &out_layout_dp,
                             dsa_pointer &out_payload_dp);

const void *ResolvePlanImageBase(dsa_area *dsa,
                                 const PipelineSharedControl *ctl);

void FreePublishedPlanImage(dsa_area *dsa,
                            PipelineSharedControl *ctl);

/* Symmetric Leader & Background Worker kernel attachment entry point. */
void AttachOperatorKernels(const void                          *plan_image_base,
                           uint32_t                             plan_image_bytes,
                           PipelineSharedControl               *ctl,
                           ExecCtx                             &exec_ctx,
                           PgVector<std::unique_ptr<Pipeline>> &out);

}  /* namespace pipeline */
}  /* namespace pg_yaap */
