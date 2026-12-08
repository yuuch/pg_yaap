#pragma once

/*
 * runtime/pipeline_descriptor.hpp
 *
 * Cross-process POD IR descriptors for a MetaPipeline bundle plus leader
 * serialization and worker reconstruction entry points. No palloc'd pointer
 * may appear in any *Body field; cross-process handles use dsa_pointer.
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

#include "postgres/types/pg_edge_codec.hpp"
#include "common/memory.hpp"  // IWYU pragma: keep
#include "expression/expr_executor.hpp"
#include "plan/compiled_plan_arena.hpp"
#include "row_store/tuple_data_layout.hpp"
#include "types/logical_type.hpp"
#include "types/window_range_offset.hpp"

namespace pg_yaap {

/*
 * Forward declarations only -- pipeline_descriptor.hpp must not pull in the
 * full operator/pipeline headers so it remains a leaf of the include graph.
 */
namespace pipeline {

class  PhysicalOperator;
struct Pipeline;
struct ExecCtx;
struct MetaPipelineBundle;
struct PipelineSharedControl;        /* defined in dsm_control.hpp */

/* -------------------------------------------------------------------------
 * §8.5.4.2 Operator kind tag (POD).
 * ------------------------------------------------------------------------- */
enum class OpKind : uint8_t {
	SEQ_SCAN       = 0,
	DELIM_SCAN     = 1,
	HASH_AGGREGATE = 2,
	PERFECT_HASH_AGGREGATE = 3,
	HASH_JOIN      = 4,
	CROSS_PRODUCT  = 5,
	ORDER          = 6,
	TOP_N          = 7,
	OUTPUT         = 8,
	FILTER         = 9,
	PROJECTION     = 10,
	HASH_JOIN_PROBE = 11,
	MATERIALIZE = 12,
	WINDOW = 13,
	LIMIT = 14,
	DUMMY_SCAN = 15,
	VALUES_SCAN = 16,
	EXPAND_ROWS = 17,
};

/*
 * Schema descriptor (POD with flexible array trailer):
 *   - `src_attno`: 1-based heap attno for PhysicalSeqScan (0 otherwise).
 *   - `chunk_slot`: per-bank DataChunk slot [0, kDataChunkMaxSlots).
 *   - `storage_phys` & `codec`: storage bank and PostgreSQL edge codec.
 */
enum ColumnSchemaFlags : uint8_t {
	kColumnSchemaFlagNone           = 0,
	kColumnSchemaFlagDecimal        = 1 << 0,
	kColumnSchemaFlagSingleByteChar = 1 << 1,
};

struct ColumnSchema {
	Oid                         type_oid;
	int32                       typmod;
	int16_t                     typlen;
	bool                        typbyval;
	uint8_t                     chunk_slot;   /* per-storage-type DataChunk slot [0, kDataChunkMaxSlots) */
	int16_t                     src_attno;    /* 1-based heap attno; 0 if not from SeqScan */
	yaap::core::PhysicalType    storage_phys; /* canonical PhysicalType storage bank */
	uint8_t                     schema_flags; /* ColumnSchemaFlags */
	yaap::core::LogicalType     logical_type{};
	yaap::postgres::PgColumnCodecSpec codec{};
};

static_assert(std::is_trivially_copyable_v<ColumnSchema>,
			  "ColumnSchema must remain trivially copyable for DSA descriptors");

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

struct SerializedExprProgramDesc {
	dsa_pointer expr_descs = InvalidDsaPointer;
	dsa_pointer steps = InvalidDsaPointer;
	dsa_pointer extra_args = InvalidDsaPointer;
	dsa_pointer const_bytes = InvalidDsaPointer;
	dsa_pointer func_bindings = InvalidDsaPointer;
	dsa_pointer host_func_blob = InvalidDsaPointer;
	uint32_t    n_exprs = 0;
	uint32_t    n_steps = 0;
	uint32_t    n_extra_args = 0;
	uint32_t    const_bytes_len = 0;
	uint32_t    n_func_bindings = 0;
	uint32_t    host_func_blob_len = 0;
};

static_assert(std::is_trivially_copyable_v<SerializedExprProgramDesc>,
              "SerializedExprProgramDesc must remain POD for DSA placement");

SerializedExprProgramDesc SerializeExprProgram(const yaap::core::ExprProgram &program,
                                               dsa_area *dsa);
yaap::core::ExprProgram DeserializeExprProgram(dsa_area *dsa,
                                               const SerializedExprProgramDesc &desc);

static constexpr uint16_t FILTER_MAX_INPUTS = 16;

enum FilterInputFlags : uint8_t {
	kFilterInputFlagNone                 = 0,
	kFilterInputFlagTargetDecimal        = 1 << 0,
	kFilterInputFlagSourceDecimal        = 1 << 1,
	kFilterInputFlagSourceSingleByteChar = 1 << 2,
};

struct FilterInputDesc {
	uint16_t                 attno;
	uint8_t                  dst_col;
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
	dsa_pointer                     input_schema;
	yaap::core::FlatExprProgramDesc program;
};

/* -------------------------------------------------------------------------
 * Projection expression descriptor (POD).
 *
 * PhysicalProjection executes an arena-packed yaap::core::ExprProgram over
 * PipelineChunk slots via yaap::core::ExprExecutor.
 * ------------------------------------------------------------------------- */
struct ProjectOpBody {
	dsa_pointer                     input_schema;
	dsa_pointer                     output_schema;
	yaap::core::FlatExprProgramDesc program;
};

enum class HashJoinOutputSide : uint8_t {
	LEFT = 0,
	RIGHT = 1,
	MARK = 2,
};

struct HashJoinFilterInputDesc {
	HashJoinOutputSide       side;
	uint8_t                  input_chunk_slot;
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
};

enum HashJoinOutFlags : uint8_t {
	kHashJoinOutFlagNone    = 0,
	kHashJoinOutFlagValid   = 1 << 0,
	kHashJoinOutFlagDecimal = 1 << 1,
};

struct HashJoinOutputColumnDesc {
	HashJoinOutputSide       side;
	uint8_t                  input_chunk_slot;
	yaap::core::PhysicalType storage_phys;
	uint8_t                  output_chunk_slot;
	uint8_t                  flags;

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
	INNER = 0,
	SEMI = 1,
	ANTI = 2,
	LEFT = 3,
	RIGHT = 4,
	BUILD_SEMI = 5,
	BUILD_ANTI = 6,
	MARK = 7,
	MARK_FILTER_NOT = 8,
	FULL = 9,
	SINGLE = 10,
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
 * Runtime Bloom + Min/Max filter produced by a PhysicalHashJoin build pipeline
 * and consumed by an upstream PhysicalSeqScan on the probe side.
 * Populated during build SinkChunk/FinishLocalSink/Finalize; immutable during
 * probe SeqScan.GetData because the event DAG guarantees build FINALIZE completes
 * before the probe pipeline RUN event starts.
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

struct SeqScanRuntimeFilterDesc {
	dsa_pointer              filter_dp;    /* HashJoinRuntimeFilter * in DSA */
	uint16_t                 attno;        /* 1-based PG attribute number */
	yaap::core::PhysicalType storage_phys; /* canonical PhysicalType storage bank */
	uint8_t                  _pad0;
};

struct HashJoinOpBody {
	dsa_pointer               left_input_schema;
	dsa_pointer               right_input_schema;
	dsa_pointer               output_schema;
	dsa_pointer               left_key_layout;
	dsa_pointer               right_key_layout;
	dsa_pointer               left_payload_layout;
	dsa_pointer               right_payload_layout;
	dsa_pointer               output_columns; /* HashJoinOutputColumnDesc[output_column_count] */
	dsa_pointer               filter_inputs;  /* HashJoinFilterInputDesc[n_filter_inputs] */
	dsa_pointer               shared_payload;
	dsa_pointer               runtime_filters[MAX_HASH_JOIN_RUNTIME_FILTERS]; /* optional HashJoinRuntimeFilter * */
	SerializedExprProgramDesc filter_program;
	uint16_t                  n_left_keys;
	uint16_t                  n_right_keys;
	uint16_t                  output_column_count;
	uint16_t                  n_filter_inputs;
	HashJoinMatchMode         join_mode;
	uint8_t                   null_keys_match;
	uint8_t                   n_runtime_filters;
	uint8_t                   runtime_filter_key_idx[MAX_HASH_JOIN_RUNTIME_FILTERS];
	uint8_t                   null_aware_mark;
	uint8_t                   has_partition_probe;
	uint8_t                   _pad0;
	uint32_t                  max_rows;
};

struct CrossProductOpBody {
	dsa_pointer left_input_schema;
	dsa_pointer right_input_schema;
	dsa_pointer output_schema;
	dsa_pointer right_payload_layout;
	dsa_pointer output_columns; /* HashJoinOutputColumnDesc[output_column_count] */
	dsa_pointer shared_payload;
	uint16_t    output_column_count;
	uint16_t    _pad0;
	uint32_t    max_rows;
};

/* -------------------------------------------------------------------------
 * §6.3 + §8.5.4.5 Per-operator shared payload PODs.
 *
 * These structures are dsa_allocated by the leader and addressed via
 * dsa_pointer fields on the corresponding *OpBody. They are NOT owned by
 * any C++ class; the operator's GlobalSinkState/GlobalSourceState C++ object
 * holds a *view* via dsa_get_address() on every method call.
 * ------------------------------------------------------------------------- */
struct DummyScanSharedPayload {
	pg_atomic_uint32 emitted;
	uint32_t         _pad;
};

struct ValuesScanSharedPayload {
	pg_atomic_uint32 next_row;
	uint32_t         total_rows;
	uint8_t          has_decimal_special;
	uint8_t          _pad[7];
};

struct SeqScanPartitionDesc {
	Oid         relid;
	uint16_t    n_attno_map;
	uint16_t    _pad0;
	dsa_pointer attno_map;  /* int16_t[n_attno_map] */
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
	/* When n_partitions > 0, followed in the same DSA allocation by
	 * SeqScanPartitionRuntimeState[n_partitions] aligned to
	 * alignof(SeqScanPartitionRuntimeState). */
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

struct HashJoinLocalBuildRegistryEntry {
	dsa_pointer build_keys_dp;
	dsa_pointer build_rows_dp;
	dsa_pointer build_key_segment_desc_dp;
	dsa_pointer build_row_segment_desc_dp;
	dsa_pointer build_key_refs_dp;
	dsa_pointer build_row_refs_dp;
	dsa_pointer partition_state_dp; /* HashJoinLocalPartitionState[build_partition_count] */
	uint32_t    row_count;
	uint32_t    key_heap_used;
	uint32_t    row_heap_used;
	uint32_t    global_row_offset;
	uint32_t    global_key_heap_offset;
	uint32_t    global_row_heap_offset;
};

/* Per-worker partition metadata. Segment payloads are worker-owned and
 * immutable after COMBINE; row-reference tables remain partition-local. */
struct HashJoinLocalPartitionState {
	dsa_pointer build_key_segment_desc_dp;
	dsa_pointer build_row_segment_desc_dp;
	dsa_pointer build_key_refs_dp;
	dsa_pointer build_row_refs_dp;
	uint32_t    row_count;
	uint32_t    _pad;
};

/* A partition is exclusively combined by one COMBINE task.  All fields are
 * DSA offsets so the same payload can be reconstructed in every backend. */
struct HashJoinBatchRowRef {
	uint32_t segment_index;
	uint32_t row_offset; /* byte offset from the segment payload/TDC base */
};

struct HashJoinBatchSegment {
	dsa_pointer descriptor_dp;
	dsa_pointer payload_dp;
	uint32_t arena_id;
	uint32_t segment_id;
	uint32_t generation;
	uint32_t capacity;
};

/* One immutable hash directory shared by a resident batch of radix partitions.
 * Segment payloads stay pinned until every batch probe worker has finished. */
struct HashJoinBatch {
	uint64_t partition_mask;
	uint64_t charged_bytes;
	uint32_t row_count;
	uint32_t hash_capacity;
	uint32_t segment_count;
	uint32_t segment_map_count;
	dsa_pointer segments_dp;
	dsa_pointer segment_map_dp; /* uint32_t[segment_map_count], indexed by segment_id */
	dsa_pointer hash_table_dp; /* pg_atomic_uint32[hash_capacity] */
	dsa_pointer hash_links_dp;
	dsa_pointer hash_salts_dp;
	dsa_pointer key_refs_dp; /* HashJoinBatchRowRef[row_count] */
	dsa_pointer row_refs_dp;
	uint32_t partition_offsets[64];
	/* One allocation/table, with disjoint bucket ranges per radix owner. */
	uint32_t bucket_offsets[64];
	uint32_t bucket_masks[64];
	pg_atomic_uint32 next_pin;
	pg_atomic_uint32 next_partition;
	dsa_pointer matched_bitmap_dp; /* pg_atomic_uint32[ceil(row_count / 32)] */
	pg_atomic_uint32 unmatched_cursor;
	pg_atomic_uint32 matched_build_rows;
	uint8_t     is_subpartition;
	uint8_t     _sub_pad[7];
	dsa_pointer sub_build_key_first_dp;
	dsa_pointer sub_build_row_first_dp;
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
	dsa_pointer hash_key_values_dp; /* optional exact INT32/INT64 keys replacing salts */
	uint64_t   directory_charged_bytes;
	uint32_t    hash_table_capacity;
	uint32_t    row_count;
};

struct HashJoinSharedPayload {
	LWLock      mutex;
	uint64_t    directory_charged_bytes; /* non-spillable heads/links/salts */
	uint64_t    owner_tag;
	uint32_t    local_state_slot_count;
	uint32_t    build_partition_count;
	uint32_t    hash_table_capacity;
	uint8_t     radix_bits;
	bool        combined;
	bool        build_rows_use_keys;
	bool        finalized;
	bool        partition_probe_mode;
	uint8_t     _pad0[3];
	pg_atomic_uint32 release_state;       /* 0=live, 1=releasing, 2=released */
	pg_atomic_uint32 build_has_null_key;
	pg_atomic_uint32 combine_prepare_state; /* 0=pending, 1=preparing, 2=ready */
	uint32_t    combined_row_count;
	uint32_t    combined_key_heap_used;
	uint32_t    combined_row_heap_used;
	dsa_pointer local_build_registry_dp; /* HashJoinLocalBuildRegistryEntry[local_state_slot_count] */
	dsa_pointer build_keys_dp;           /* global build-side key row store */
	dsa_pointer build_rows_dp;           /* future global build-side row store */
	dsa_pointer hash_table_dp;           /* uint32_t[hash_table_capacity] bucket heads */
	dsa_pointer hash_buckets_dp;         /* uint32_t[build_rows.row_count] cached bucket indices */
	dsa_pointer hash_links_dp;           /* uint32_t[build_rows.row_count] next indices */
	dsa_pointer hash_salts_dp;           /* uint16_t[build_rows.row_count] high-hash salts */
	dsa_pointer partitions_dp;           /* HashJoinPartition[build_partition_count] */
	uint32_t    partition_mask;
	uint32_t    partition_shift;
	pg_atomic_uint32 combine_partitions_done;
	pg_atomic_uint32 finalize_partitions_done;
	/* Immutable segmented build representation installed via direct_segmented_build. */
	dsa_pointer segment_arena_dp;
	dsa_pointer build_key_refs_dp;
	dsa_pointer build_row_refs_dp;
	uint32_t    segmented_row_count;
	bool        segmented_build;
	bool        direct_segmented_build;
	uint8_t     _segmented_pad[2];
};

struct CrossProductLocalBuildRegistryEntry {
	dsa_pointer build_rows_dp;
	uint32_t    row_count;
};

struct CrossProductSharedPayload {
	LWLock      mutex;
	uint32_t    local_state_slot_count;
	bool        finalized;
	uint8_t     _pad0[3];
	pg_atomic_uint32 release_state;
	uint32_t    combined_row_count;
	dsa_pointer local_build_registry_dp; /* CrossProductLocalBuildRegistryEntry[local_state_slot_count] */
	dsa_pointer build_rows_dp;           /* global build-side row store */
	dsa_pointer segment_arena_dp;
	dsa_pointer segment_first_desc_dp;
	dsa_pointer segment_desc_dp;
	uint32_t    segment_id;
	uint32_t    segment_generation;
	uint32_t    segment_row_count;
	bool        segment_backed;
	uint8_t     _segment_pad[3];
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

/* Shared row storage descriptors use TupleDataLayout + TupleDataCollection/AggregateHashTable. */

/* Aggregate function descriptor (POD per aggregate). */
struct AggFuncDesc {
	Oid      agg_oid;
	Oid      transtype;
	Oid      finaltype;
	uint16_t input_col_idx;
	uint16_t _pad;
};

/* -------------------------------------------------------------------------
 * §8.5.4.2 L1141 Sort key descriptor (POD per-key).
 * ------------------------------------------------------------------------- */
struct SortKeyDesc {
	Oid      collation_oid;
	uint16_t col_idx;
	bool     asc;
	bool     nulls_first;
	uint32_t _pad;
};

/* -------------------------------------------------------------------------
 * §8.5.4.2 L1090-1162 Per-OpKind body PODs. Each is the payload of the
 * tagged-union slot inside OpDescriptor.body.
 *
 * Sizing rule: every *OpBody is fixed-size (no FAM). Variable-length data
 * (input/output schemas, group key indices, agg/sort descriptors) is held
 * via *separate* dsa_pointer allocations or by inlining in a sibling FAM
 * struct (HashAgg/Order use the latter, see comments at struct site).
 * ------------------------------------------------------------------------- */
enum class TableSampleModeDesc : uint8_t {
	NONE      = 0,
	SYSTEM    = 1,
	BERNOULLI = 2,
};

struct SeqScanOpBody {
	Oid                       relid;
	uint32_t                  n_partitions;
	dsa_pointer               input_schema;        /* SchemaDescriptor */
	dsa_pointer               output_schema;       /* SchemaDescriptor (may equal input_schema) */
	dsa_pointer               filter_inputs;       /* FilterInputDesc[n_filter_inputs] */
	dsa_pointer               shared_payload;      /* SeqScanSharedPayload */
	dsa_pointer               partitions;          /* SeqScanPartitionDesc[n_partitions] */
	SerializedExprProgramDesc filter_program;
	uint16_t                  n_filter_inputs;
	uint8_t                   n_runtime_filters;
	uint8_t                   is_partitioned;
	uint8_t                   sample_mode;         /* TableSampleModeDesc */
	uint8_t                   sample_has_seed;
	uint8_t                   _sample_pad[2];
	uint32_t                  sample_seed;
	uint64_t                  sample_cutoff;
	SeqScanRuntimeFilterDesc  runtime_filters[MAX_SEQ_SCAN_RUNTIME_FILTERS];
};

struct HashAggOpBody {
	dsa_pointer                       input_schema;        /* SchemaDescriptor */
	dsa_pointer                       output_schema;       /* SchemaDescriptor */
	yaap::core::RelSlice<uint16_t>    group_keys;          /* arena-packed uint16_t[] */
	yaap::core::RelSlice<AggFuncDesc> agg_funcs;           /* arena-packed AggFuncDesc[] */
	dsa_pointer                       layout;              /* TupleDataLayout serialized from PG Agg plan */
	dsa_pointer                       shared_payload;      /* HashAggSharedPayload wrapper */
	uint32_t                          max_groups;
	uint32_t                          perfect_hash_capacity;
};

struct MaterializeOpBody { dsa_pointer layout; dsa_pointer shared_payload; dsa_pointer scan; };

struct DelimScanOpBody {
	dsa_pointer input_schema;        /* SchemaDescriptor */
	dsa_pointer shared_payload;      /* HashAggSharedPayload wrapper */
};

struct DummyScanOpBody {
	dsa_pointer output_schema;       /* SchemaDescriptor */
	dsa_pointer shared_payload;      /* DummyScanSharedPayload */
};

struct ValuesScanOpBody {
	dsa_pointer output_schema;       /* SchemaDescriptor */
	dsa_pointer layout;              /* TupleDataLayout */
	dsa_pointer tdc;                 /* TupleDataCollection */
	dsa_pointer shared_payload;      /* ValuesScanSharedPayload */
};

struct OrderOpBody {
	dsa_pointer input_schema;        /* SchemaDescriptor */
	dsa_pointer sort_keys;           /* SortKeyDesc[n_sort_keys] */
	dsa_pointer key_layout;          /* TupleDataLayout for sort-key row storage */
	dsa_pointer payload_layout;      /* TupleDataLayout for full payload row storage */
	dsa_pointer shared_payload;      /* OrderSharedPayload; may be Invalid until activation */
	uint64_t    limit_count;         /* when has_limit: emit at most limit_count rows (after offset) */
	uint64_t    limit_offset;        /* >0: skip limit_offset rows before emitting */
	uint32_t    max_rows;
	uint16_t    n_sort_keys;
	bool        limit_with_ties;
	bool        has_limit;
};

struct TopNOpBody {
	dsa_pointer input_schema;        /* SchemaDescriptor */
	dsa_pointer layout;              /* TupleDataLayout for payload storage */
	dsa_pointer sort_keys;           /* SortKeyDesc[n_sort_keys] */
	dsa_pointer shared_payload;      /* TopNSharedPayload */
	dsa_pointer sort_indices;        /* OrderSortIndices; populated in Finalize */
	uint16_t    n_sort_keys;
	uint16_t    _pad0;
	uint32_t    max_rows;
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
	WindowFuncKind         kind;
	WindowFrameModeDesc    frame_mode;
	WindowFrameBoundDesc   frame_start;
	WindowFrameBoundDesc   frame_end;
	WindowFrameExcludeDesc frame_exclude;
	uint16_t             arg_col_idx;     /* index in input TupleDataLayout; UINT16_MAX if none */
	uint16_t             default_col_idx; /* index in input TupleDataLayout for LAG/LEAD default; UINT16_MAX if none */
	uint16_t             arg2_col_idx;    /* index in input TupleDataLayout for NTH_VALUE n; UINT16_MAX if none */
	uint8_t                  out_chunk_slot;   /* destination chunk slot in output DataChunk */
	yaap::core::PhysicalType out_storage_phys; /* output slot PhysicalType storage bank */
	uint8_t                  out_is_decimal;   /* 1 if scaled decimal output */
	uint8_t                  avg_extra_scale;  /* extra decimal digits for scaled-numeric AVG */
	int64_t              lag_offset;      /* positive offset for LAG/LEAD (default 1) */
	int64_t              start_offset;    /* offset for OFFSET_PRECEDING/OFFSET_FOLLOWING */
	int64_t              end_offset;      /* offset for OFFSET_PRECEDING/OFFSET_FOLLOWING */
	/* Collation ordering MIN/MAX over a string argument (InvalidOid: bytewise).
	 * Partition rows are compared with it, like ORDER BY does for sort keys. */
	Oid                  arg_collation_oid;
	uint16_t             filter_col_idx;  /* index in input TupleDataLayout for FILTER (WHERE ...); UINT16_MAX if none */
	uint8_t              order_key_is_decimal;
	int8_t               order_key_scale;
	Oid                  order_key_type_oid;
	yaap::core::WindowRangeOffset start_range_offset;
	yaap::core::WindowRangeOffset end_range_offset;
};

struct WindowOpBody {
	dsa_pointer layout;              /* TupleDataLayout of all input columns (with validity) */
	dsa_pointer partition_keys;      /* uint16_t[n_partition_keys] indices into layout */
	dsa_pointer order_keys;          /* SortKeyDesc[n_order_keys] (col_idx into layout) */
	dsa_pointer window_funcs;        /* WindowFuncDesc[n_window_funcs] */
	dsa_pointer shared_payload;      /* WindowSharedPayload */
	uint16_t    n_partition_keys;
	uint16_t    n_order_keys;
	uint16_t    n_window_funcs;
	uint16_t    _pad0;
	uint64_t    rank_limit;          /* >0: pushed top-K rank filter limit per partition */
};

struct LimitOpBody {
	dsa_pointer shared_payload;
	uint64_t    limit_count;
	uint64_t    limit_offset;
	bool        has_limit;
	uint8_t     _pad0[7];
};

struct ExpandRowsOpBody {
	dsa_pointer schema;
	uint16_t    count_slot;
	uint16_t    _pad[3];
};
struct OutputOpBody {
	dsa_pointer input_schema;        /* SchemaDescriptor */
	dsa_pointer layout;              /* TupleDataLayout serialized from input_schema */
	dsa_pointer shared_payload;      /* OutputSharedPayload; bound in BuildOutputContract */
};

/* -------------------------------------------------------------------------
 * §8.5.4.2 L1145-1162 OpDescriptor: tagged union of operator bodies plus
 * fixed-fanout child indexing (OpDescriptor[]-relative inside the parent
 * PipelineDescriptor).
 *
 * `n_children` is the populated count; only `child_indices[0..n_children)`
	 * is meaningful. 4-slot inline cap matches the maximum fanout of the five
	 * locked operator types (HashAgg/Order are dual Sink+Source, so they
	 * appear in two pipelines but each pipeline references the operator via
	 * a single child index).
	 * ------------------------------------------------------------------------- */
using OperatorId      = uint32_t;
using StageId         = uint32_t;
using SharedChannelId = uint32_t;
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
	OpRuntimeStats stats;
};

/* Cross-stage mutable shared-state channel in DSA, indexed by SharedChannelId. */
struct SharedChannelState {
	OperatorId       owner_operator_id;
	StageId          producer_stage_id;
	StageId          last_consumer_stage_id;
	uint32_t         _pad0;
	pg_atomic_uint64 payload_dp;
};

struct OpDescriptor {
	OpKind          kind;
	uint8_t         n_children;
	uint16_t        _pad0;
	uint32_t        child_indices[4];
	/* Orthogonal runtime identities: operator ownership, per-pipeline stage
	 * execution slot, and cross-stage shared-state channel handles. */
	OperatorId      operator_id;
	StageId         stage_id;
	SharedChannelId shared_channel_id;
	SharedChannelId secondary_channel_id;

	union OpBodyUnion {
		SeqScanOpBody seq_scan;
		DummyScanOpBody dummy_scan;
		ValuesScanOpBody values_scan;
		DelimScanOpBody delim_scan;
        MaterializeOpBody materialize;
		HashAggOpBody hash_agg;
		HashAggOpBody perfect_hash_agg;
		HashJoinOpBody hash_join;
		CrossProductOpBody cross_product;
		OrderOpBody   order;
		TopNOpBody    top_n;
		OutputOpBody  output;
		FilterOpBody  filter;
		LimitOpBody   limit;
		ExpandRowsOpBody expand_rows;
		ProjectOpBody project;
		WindowOpBody  window;
	} body;
};

static_assert(std::is_trivially_copyable_v<OpDescriptor>,
              "OpDescriptor must be trivially copyable for CompiledPlanArena");
static_assert(std::is_standard_layout_v<OpDescriptor>,
              "OpDescriptor must be standard-layout for CompiledPlanArena");

/* Immutable per-pipeline descriptor packed inside CompiledPlanImage. */
struct PipelineSpec {
	int32_t  pipeline_id;
	uint32_t stage_offset; /* start index inside CompiledPlanHeader::stages */
	uint32_t stage_count;  /* number of stages (source + mid ops + sink) */
	uint32_t _pad0;
};

/* Immutable cross-stage channel specification packed inside CompiledPlanImage. */
struct SharedChannelSpec {
	OperatorId  owner_operator_id;
	StageId     producer_stage_id;
	StageId     last_consumer_stage_id;
	uint32_t    _pad0;
	dsa_pointer initial_payload_dp;
};

inline constexpr uint32_t kCompiledPlanBinaryAbiTag =
	static_cast<uint32_t>((sizeof(OpDescriptor) << 16) ^
	                      (sizeof(PipelineSpec) << 8) ^
	                      sizeof(SharedChannelSpec));

/* 64B-aligned immutable header at byte offset 0 of every CompiledPlanImage. */
struct alignas(64) CompiledPlanHeader {
	uint32_t                                magic;
	uint32_t                                binary_abi_tag;
	uint32_t                                total_bytes;
	uint32_t                                max_alignment;
	uint32_t                                num_pipelines;
	uint32_t                                num_operators;
	uint32_t                                num_stages;
	uint32_t                                num_shared_channels;
	yaap::core::RelSlice<PipelineSpec>      pipelines;
	yaap::core::RelSlice<OpDescriptor>      stages;
	yaap::core::RelSlice<SharedChannelSpec> channels;
};

/* Stage / SharedChannelState access helpers. */
OpDescriptor *GetOperatorDescriptor(const PhysicalOperator *op);
const char *OpKindName(OpKind kind) noexcept;
void        StoreSharedPayloadOnDescriptor(const PhysicalOperator *op, dsa_pointer dp);
dsa_pointer LoadSharedPayloadFromDescriptor(const PhysicalOperator *op);
void        ClearSharedPayloadOnDescriptor(const PhysicalOperator *op);

/* Serialize a TupleDataLayout POD into DSA for worker reconstruction. */
dsa_pointer     SerializeTupleDataLayout(const TupleDataLayout &layout, dsa_area *dsa);

/* -------------------------------------------------------------------------
 * CompiledPlanImage lifecycle & symmetric Leader/Worker kernel attachment.
 * ------------------------------------------------------------------------- */
yaap::core::FrozenCompiledPlan CompilePlanImage(MetaPipelineBundle &bundle,
                                                dsa_area *dsa);
const void *PublishPlanImage(const yaap::core::FrozenCompiledPlan &plan,
                             dsa_area *dsa,
                             PipelineSharedControl *ctl,
                             bool publish_to_dsa);
const void *ResolvePlanImageBase(dsa_area *dsa,
                                 const PipelineSharedControl *ctl);
void FreePublishedPlanImage(dsa_area *dsa,
                            const void *local_plan_image,
                            uint32_t local_plan_bytes,
                            PipelineSharedControl *ctl);

/* Symmetric Leader & Background Worker kernel attachment entry point. */
void AttachOperatorKernels(const void                          *plan_image_base,
                           uint32_t                             plan_image_bytes,
                           PipelineSharedControl               *ctl,
                           ExecCtx                             &exec_ctx,
                           PgVector<std::unique_ptr<Pipeline>> &out);

}  /* namespace pipeline */
}  /* namespace pg_yaap */
