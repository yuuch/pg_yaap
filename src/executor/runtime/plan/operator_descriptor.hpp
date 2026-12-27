#pragma once

/*
 * runtime/plan/operator_descriptor.hpp
 *
 * Host-neutral cross-process immutable POD descriptors (OpKind,
 * SchemaDescriptor, per-op OpBody structs, and OpDescriptor) stored inside a
 * frozen CompiledPlanImage.
 *
 * Contains ZERO PostgreSQL backend headers and ZERO mutable DSA payload structs.
 */

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "common/codec_spec.hpp"
#include "expression/expr_executor.hpp"
#include "plan/compiled_plan_arena.hpp"
#include "row_store/tuple_data_layout.hpp"
#include "runtime/plan/pipeline_spec.hpp"
#include "runtime/plan/runtime_filter_spec.hpp"
#include "types/logical_type.hpp"
#include "types/window_range_offset.hpp"

namespace pg_yaap::pipeline {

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
	HEAP_FETCH             = 24,
};

inline constexpr const char *
OpKindName(OpKind kind) noexcept
{
	switch (kind)
	{
		case OpKind::SEQ_SCAN:               return "SEQ_SCAN";
		case OpKind::BITMAP_HEAP_SCAN:       return "BITMAP_HEAP_SCAN";
		case OpKind::INDEX_SCAN:             return "INDEX_SCAN";
		case OpKind::INDEX_ONLY_SCAN:        return "INDEX_ONLY_SCAN";
		case OpKind::DELIM_SCAN:             return "DELIM_SCAN";
		case OpKind::HASH_AGGREGATE:         return "HASH_AGGREGATE";
		case OpKind::PERFECT_HASH_AGGREGATE: return "PERFECT_HASH_AGGREGATE";
		case OpKind::HASH_JOIN:              return "HASH_JOIN";
		case OpKind::CROSS_PRODUCT:          return "CROSS_PRODUCT";
		case OpKind::RANGE_JOIN:             return "RANGE_JOIN";
		case OpKind::ORDER:                  return "ORDER";
		case OpKind::TOP_N:                  return "TOP_N";
		case OpKind::OUTPUT:                 return "OUTPUT";
		case OpKind::FILTER:                 return "FILTER";
		case OpKind::LIMIT:                  return "LIMIT";
		case OpKind::EXPAND_ROWS:            return "EXPAND_ROWS";
		case OpKind::PROJECTION:             return "PROJECTION";
		case OpKind::HASH_JOIN_PROBE:        return "HASH_JOIN_PROBE";
		case OpKind::HASH_JOIN_SOURCE:       return "HASH_JOIN_SOURCE";
		case OpKind::MATERIALIZE:            return "MATERIALIZE";
		case OpKind::WINDOW:                 return "WINDOW";
		case OpKind::STREAMING_WINDOW:       return "STREAMING_WINDOW";
		case OpKind::DUMMY_SCAN:             return "DUMMY_SCAN";
		case OpKind::VALUES_SCAN:            return "VALUES_SCAN";
		case OpKind::HEAP_FETCH:             return "HEAP_FETCH";
	}
	return "UNKNOWN";
}

enum ColumnSchemaFlags : uint8_t {
	kColumnSchemaFlagNone           = 0,
	kColumnSchemaFlagDecimal        = 1 << 0,
	kColumnSchemaFlagSingleByteChar = 1 << 1,
};

struct ColumnSchema {
	uint8_t                  schema_flags; /* ColumnSchemaFlags */
	yaap::core::PhysicalType storage_phys; /* canonical PhysicalType storage bank */
	uint16_t                 chunk_slot;   /* DataChunk slot [0, kDataChunkMaxSlots) */
	int16_t                  src_attno;    /* 1-based heap attno; 0 if not from SeqScan */
	uint16_t                 _pad0;
	yaap::core::LogicalType  logical_type{};
	pg_yaap::ColumnCodecSpec codec{};

	constexpr uint32_t host_type_tag() const noexcept { return codec.host_type_tag; }
	constexpr int32_t host_type_mod() const noexcept { return codec.host_type_mod; }

	constexpr int16_t derived_typlen() const noexcept
	{
		if (logical_type.id == yaap::core::LogicalTypeId::DECIMAL)
			return -1;
		if (yaap::core::PhysicalTypeUsesStringBank(logical_type.physical_type) &&
		    !logical_type.IsSingleByteChar())
			return (codec.fixed_len > 0) ? static_cast<int16_t>(codec.fixed_len) : int16_t{-1};
		return (codec.byval_len > 0) ? static_cast<int16_t>(codec.byval_len) : int16_t{-1};
	}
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
ColumnSchemaIsWideNumeric(const ColumnSchema &cs) noexcept
{
	if (!ColumnSchemaIsDecimal(cs))
		return false;
	if (cs.storage_phys == yaap::core::PhysicalType::INT128)
		return true;
	return cs.logical_type.IsValid() &&
	       cs.logical_type.id == yaap::core::LogicalTypeId::DECIMAL &&
	       cs.logical_type.precision > 18;
}

struct SchemaDescriptor {
	uint16_t     n_columns;
	uint16_t     _pad0;
	uint32_t     _pad1;
	ColumnSchema columns[];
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

inline bool HashJoinTracksBuildMatches(HashJoinMatchMode mode) noexcept
{
	return mode == HashJoinMatchMode::RIGHT ||
	       mode == HashJoinMatchMode::FULL ||
	       mode == HashJoinMatchMode::BUILD_SEMI ||
	       mode == HashJoinMatchMode::BUILD_ANTI;
}

inline bool HashJoinScansBuildResults(HashJoinMatchMode mode) noexcept
{
	return HashJoinTracksBuildMatches(mode);
}

inline bool HashJoinEmitsBuildMatch(HashJoinMatchMode mode, bool matched) noexcept
{
	return mode == HashJoinMatchMode::BUILD_SEMI ? matched : !matched;
}

inline bool HashJoinNeedsUnmatchedBuildRows(HashJoinMatchMode mode) noexcept
{
	return mode == HashJoinMatchMode::RIGHT ||
	       mode == HashJoinMatchMode::FULL ||
	       mode == HashJoinMatchMode::BUILD_ANTI;
}

/* Dynamic Top-N cutoff filter pushed from same-pipeline ExecTopN (or grouped
 * Top-N ExecHashAggregate) into ExecSeqScan. */
struct SeqScanTopNFilterSpec {
	uint32_t                 topn_channel_id;     /* SharedChannelId holding TopNSharedPayload / HashAggSharedPayload */
	uint16_t                 attno;               /* 1-based PG attribute number */
	yaap::core::PhysicalType storage_phys;        /* canonical PhysicalType storage bank */
	uint8_t                  asc;                 /* 1 = ASC, 0 = DESC */
	uint8_t                  nulls_first;         /* 1 = NULLS FIRST, 0 = NULLS LAST */
	uint8_t                  has_null;            /* 1 iff TopN PrefixSortPlan encodes a 1B null tag */
	uint8_t                  enabled;             /* 1 iff TopN dynamic filter is attached */
	uint8_t                  is_hash_agg_channel; /* 1 iff topn_channel_id points to HashAggSharedPayload */
};

/* Query-local physical Heap tuple locator packed into an INT64 DataChunk slot
 * for cross-pipeline Top-N Late Materialization (`SeqScan -> TopN -> HeapFetch`). */
inline int64_t
PackHeapRowRef(uint16_t part_idx, uint32_t blkno, uint16_t offnum) noexcept
{
	const uint64_t u = (static_cast<uint64_t>(part_idx) << 48) |
	                   (static_cast<uint64_t>(blkno) << 16) |
	                   static_cast<uint64_t>(offnum);
	return static_cast<int64_t>(u);
}

inline void
UnpackHeapRowRef(int64_t packed,
                 uint16_t &out_part_idx,
                 uint32_t &out_blkno,
                 uint16_t &out_offnum) noexcept
{
	const uint64_t u = static_cast<uint64_t>(packed);
	out_part_idx = static_cast<uint16_t>(u >> 48);
	out_blkno = static_cast<uint32_t>((u >> 16) & UINT64_C(0xFFFFFFFF));
	out_offnum = static_cast<uint16_t>(u & UINT64_C(0xFFFF));
}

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
	uint32_t       collation_oid;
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

struct SeqScanPartitionDesc {
	uint32_t relid;
	uint16_t n_attno_map;
	uint16_t _pad0;
	uint32_t attno_map_byte_delta; /* byte offset from &parts[idx] to int16_t[n_attno_map] */
};

enum class TableSampleModeDesc : uint8_t {
	NONE      = 0,
	SYSTEM    = 1,
	BERNOULLI = 2,
};

struct SeqScanOpBody {
	uint32_t                                   relid;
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
	uint8_t                                    emit_rowref;
	uint8_t                                    _sample_pad;
	uint16_t                                   rowref_chunk_slot;
	uint16_t                                   _rowref_pad;
	uint32_t                                   sample_seed;
	uint64_t                                   sample_cutoff;
	SeqScanRuntimeFilterSpec                   runtime_filters[MAX_SEQ_SCAN_RUNTIME_FILTERS];
	SeqScanTopNFilterSpec                      topn_filter;
};

struct HeapFetchOpBody {
	uint32_t                                   relid;
	uint32_t                                   n_partitions;
	yaap::core::RelOffset                      fetch_schema;
	yaap::core::RelSlice<SeqScanPartitionDesc> partitions;
	uint16_t                                   rowref_chunk_slot;
	uint8_t                                    is_partitioned;
	uint8_t                                    _pad0;
};

enum class IndexKeyBoundKindDesc : uint8_t {
	SCALAR_CMP  = 0,
	IN_LIST     = 1,
	IS_NULL     = 2,
	IS_NOT_NULL = 3,
};

struct IndexKeyArgSpec {
	uint64_t                    inline_datum;
	yaap::core::RelOffset       datum_bytes;
	uint32_t                    datum_len;
	uint16_t                    param_slot;
	uint8_t                     is_const_null;
	uint8_t                     is_byval;
	int8_t                      decimal_scale;
	uint8_t                     is_decimal;
	uint8_t                     _pad[4];
	pg_yaap::ColumnCodecSpec    codec;
};

struct IndexScanKeySpec {
	IndexKeyBoundKindDesc                 kind;
	uint8_t                               _pad0;
	uint16_t                              index_attno;
	int16_t                               strategy_num;
	uint16_t                              _pad1;
	uint32_t                              subtype_oid;
	uint32_t                              collation_oid;
	uint32_t                              op_func_oid;
	uint32_t                              rhs_type_oid;
	uint32_t                              array_type_oid;
	int16_t                               rhs_typlen;
	uint8_t                               rhs_typbyval;
	char                                  rhs_typalign;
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
	uint32_t                               index_oid;
	yaap::core::RelSlice<uint32_t>         partition_index_oids;
	yaap::core::RelSlice<IndexScanKeySpec> keys;
	yaap::core::RelSlice<uint32_t>         children;
};

struct BitmapScanOpBody {
	uint32_t                                   relid;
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
	uint32_t relid;
	uint32_t index_oid;
	uint16_t n_attno_map;
	uint16_t _pad0;
	uint32_t attno_map_byte_delta;
};

struct IndexScanOpBody {
	uint32_t                                     relid;
	uint32_t                                     index_oid;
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

/* Bounded group-key prefix pruning pushed from post-aggregate ExecTopN into
 * ExecHashAggregate when ORDER BY leading key is a GROUP BY scalar column. */
struct HashAggTopNFilterSpec {
	uint32_t                 keep_rows;     /* TopN max_rows (limit + offset) */
	uint16_t                 group_col_idx; /* index into TupleDataLayout::columns[] */
	yaap::core::PhysicalType storage_phys;  /* canonical PhysicalType storage bank */
	uint8_t                  asc;           /* 1 = ASC, 0 = DESC */
	uint8_t                  nulls_first;   /* 1 = NULLS FIRST, 0 = NULLS LAST */
	uint8_t                  has_null;      /* 1 iff TopN PrefixSortPlan encodes a 1B null tag */
	uint8_t                  enabled;       /* 1 iff TopN group-key pruning is active */
	uint8_t                  _pad0;
};

struct HashAggOpBody {
	yaap::core::RelOffset layout;
	uint32_t              max_groups;
	uint32_t              perfect_hash_capacity;
	HashAggTopNFilterSpec topn_filter;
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

enum class OrderLimitMode : uint8_t {
	NONE      = 0,
	EXACT     = 1,
	WITH_TIES = 2,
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
	OrderLimitMode                    limit_mode;
	uint8_t                           _pad0[3];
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
	uint32_t                      arg_collation_oid;
	uint16_t                      filter_col_idx;
	uint8_t                       order_key_is_decimal;
	int8_t                        order_key_scale;
	uint32_t                      order_key_type_oid;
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

enum class LimitMode : uint8_t {
	NONE   = 0,  /* no LIMIT (may still have OFFSET) */
	STATIC = 1,  /* static limit_count */
	PARAM  = 2,  /* runtime parameter at limit_param_slot */
};

struct LimitOpBody {
	uint64_t  limit_count;
	uint64_t  limit_offset;
	uint16_t  limit_param_slot;
	uint16_t  offset_param_slot;
	LimitMode limit_mode;
	uint8_t   _pad0[3];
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
				yaap::core::CoreErrorCode::INVALID_ROW_COUNT_IN_RESULT_OFFSET_CLAUSE,
				"OFFSET must not be negative");
		throw yaap::core::CoreEvalError(
			yaap::core::CoreErrorCode::INVALID_ROW_COUNT_IN_LIMIT_CLAUSE,
			"LIMIT must not be negative");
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

struct OpDescriptor {
	OpKind          kind;
	uint8_t         _pad0[3];
	OperatorId      operator_id;
	StageId         stage_id;
	SharedChannelId shared_channel_id;
	SharedChannelId secondary_channel_id;

	union OpBodyUnion {
		SeqScanOpBody      seq_scan;
		HeapFetchOpBody    heap_fetch;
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

}  // namespace pg_yaap::pipeline
