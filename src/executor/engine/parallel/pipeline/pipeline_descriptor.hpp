#pragma once

/*
 * pipeline/pipeline_descriptor.hpp
 *
 * Cross-process IR descriptors for a single MetaPipeline bundle, plus the
 * leader-side serialize / worker-side reconstruct entry points.
 *
 * This header ships the POD layout that §8.5.4.2 of
 * `docs/GLOBAL_LOCAL_STATE_DESIGN.md` (HEAD eb7901b022a) locks down, plus the
 * leader-side serialize / worker-side reconstruct entry points used by the
 * MetaPipeline runtime cut-over.
 *
 * Anti-pattern compliance (pipeline/AGENTS.md + core/AGENTS.md):
 *   - No palloc'd pointer is ever stored in any *Body field. Only POD
 *     primitives, Oid, and dsa_pointer. Any pointer that crosses the
 *     leader/worker boundary is a DSA offset.
 *   - All `dsa_allocate` happens leader-side under
 *     `MemoryContextSwitchTo(per-query-mcxt)`.
 *
 * Spec: docs/GLOBAL_LOCAL_STATE_DESIGN.md §8.5.4.2 (POD layout, L1079-1162),
 * §8.5.4.3 (leader serialize, L1163-1250), §8.5.4.4 (worker reconstruct,
 * L1251-1299), §8.5.4.5 (lazy GlobalSinkState, L1300-1345),
 * §8.5.4.7 (ExprBytecode constraints, L1346-1357).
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

#include "core/memory.hpp"  // IWYU pragma: keep
#include "parallel/pipeline/tuple_data_layout.hpp"

namespace pg_yaap {

/*
 * Forward declarations only -- pipeline_descriptor.hpp must not pull in the
 * full operator/pipeline headers. That keeps the descriptor IR a leaf of the
 * include graph and avoids circular dependencies once 3g.2-final wires
 * physical_*.hpp to call StoreSharedPayloadOnDescriptor() on themselves.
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
};

/* -------------------------------------------------------------------------
 * §8.5.4.2 Schema descriptor (POD with FAM).
 *
 * `columns` is a flexible-array trailer; total dsa_allocate size =
 *   offsetof(SchemaDescriptor, columns) + n_columns * sizeof(ColumnSchema).
 *
 * 3g.2-final Step 7 contract additions (descriptor-driven SeqScan projection):
 *   - `src_attno` is the 1-based heap attno that PhysicalSeqScan reads via
 *     heap_getattr(tuple, src_attno, tupdesc, &isnull). It is meaningful
 *     ONLY for SeqScan output_schema. For HashAgg / Order / Output schemas
 *     the translator MUST set src_attno = 0 and consumers MUST NOT read it.
 *   - `chunk_slot` is the per-storage-type DataChunk column index in
 *     [0, 16). DataChunk has int32_columns[16], int64_columns[16],
 *     double_columns[16], string_columns[16], nulls[16] (see
 *     core/data_chunk.hpp lines 66-69). Two columns of different storage
 *     kinds may legitimately share the same chunk_slot (one in int32,
 *     another in int64). Translator owns the assignment.
 *   - `decode_kind` selects how SeqScan converts a heap Datum to the
 *     scaled DataChunk slot. CHAR -> int32; NUMERIC(15,2) -> scaled int64
 *     via DirectFunctionCall; DATE -> int32 (DateADT is int32); etc.
 * ------------------------------------------------------------------------- */
enum class ColumnDecodeKind : uint8_t {
	NONE                 = 0,   /* not produced by SeqScan; consumer-defined */
	INT32_CHAR           = 1,   /* DatumGetChar -> int32_columns */
	INT32_DATE           = 2,   /* DatumGetDateADT -> int32_columns */
	INT32_INT4           = 3,   /* DatumGetInt32 -> int32_columns */
	INT64_INT8           = 4,   /* DatumGetInt64 -> int64_columns */
	INT64_NUMERIC_SCALED = 5,   /* numeric * 100 -> int64_columns */
	DOUBLE_FLOAT8        = 6,   /* DatumGetFloat8 -> double_columns */
	STRING_REF           = 7,   /* varlena/text-like -> string_columns */
};

struct ColumnSchema {
	Oid              type_oid;
	int32            typmod;
	int16_t          typlen;
	bool             typbyval;
	uint8_t          chunk_slot;     /* per-storage-type DataChunk slot [0, 16) */
	int16_t          src_attno;      /* 1-based heap attno; 0 if not from SeqScan */
	ColumnDecodeKind decode_kind;    /* how SeqScan converts Datum -> chunk slot */
	uint8_t          _pad0;
};

inline bool
ColumnSchemaIsWideNumeric(const ColumnSchema &cs)
{
	if (cs.decode_kind != ColumnDecodeKind::INT64_NUMERIC_SCALED || cs.typmod < VARHDRSZ)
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

/* -------------------------------------------------------------------------
 * Generic conjunctive qual descriptor for SeqScan.
 *
 * The translator publishes a compact AND-of-simple-clauses form so the scan
 * runtime can stay detached from PostgreSQL's planner node tree. Each clause
 * is still a single column-op-const comparison with a by-value payload; the
 * descriptor now just holds several of them so Q6-style filters avoid a
 * separate expression bytecode dependency.
 * ------------------------------------------------------------------------- */
enum class QualKind : uint8_t {
	NONE         = 0,   /* identically true */
	COL_OP_CONST = 1,
};

enum class QualOp : uint8_t {
	LE = 0,
	LT = 1,
	EQ = 2,
	GE = 3,
	GT = 4,
	NE = 5,
};

struct QualDescriptor {
	static constexpr uint16_t MAX_CLAUSES = 8;

	struct Clause {
		QualOp           op;
		ColumnDecodeKind decode_kind;     /* drives qual deform kind */
		uint16_t         col_attno;       /* 1-based heap attno (not chunk_slot) */
		uint16_t         _pad0;
		Oid              const_typoid;    /* runtime compare dispatch type */
		uint64_t         const_value;     /* by-value payload only */
	};

	QualKind kind;
	uint8_t  n_clauses;
	uint16_t _pad0;
	uint32_t _pad1;
	Clause   clauses[MAX_CLAUSES];
};

static constexpr uint16_t FILTER_MAX_INPUTS = 16;
static constexpr uint16_t FILTER_MAX_STEPS = 64;
static constexpr uint16_t FILTER_MAX_BOOL_REGS = 64;

enum class FilterStepOp : uint8_t {
	INT32_CMP_CONST    = 0,
	INT64_CMP_CONST    = 1,
	STRING_EQ_CONST    = 2,
	STRING_NE_CONST    = 3,
	STRING_PREFIX_LIKE = 4,
	STRING_CONTAINS_LIKE = 5,
	STRING_SQL_LIKE    = 6,
	BOOL_AND           = 7,
	BOOL_OR            = 8,
	BOOL_NOT           = 9,
	INT32_CMP_VAR      = 10,
	INT64_CMP_VAR      = 11,
	IS_NULL            = 12,
	IS_NOT_NULL        = 13,
};

struct FilterInputDesc {
	uint16_t         attno;
	uint8_t          dst_col;
	ColumnDecodeKind decode_kind;
	ColumnDecodeKind source_decode_kind;
	uint8_t          numeric_scale;
	uint8_t          _pad0;
};

struct FilterExprDesc {
	uint16_t first_step_idx;
	uint16_t n_steps;
	uint16_t output_bool_reg;
	uint16_t _pad0;
};

struct FilterOpBody {
	dsa_pointer input_schema;
	dsa_pointer filter_inputs;
	dsa_pointer filter_exprs;
	dsa_pointer filter_steps;
	dsa_pointer filter_string_consts;
	uint16_t    n_filter_inputs;
	uint16_t    n_filter_exprs;
	uint16_t    n_filter_steps;
	uint16_t    filter_bool_regs;
	uint32_t    filter_string_const_bytes;
};

struct FilterStep {
	FilterStepOp op;
	QualOp       cmp_op;
	uint16_t     left_idx;
	uint16_t     right_idx;
	uint16_t     out_bool_reg;
	uint16_t     _pad0;
	uint32_t     const_offset;
	uint32_t     const_len;
	uint64_t     const_value;
};

/* -------------------------------------------------------------------------
 * §8.5.4.7 Expression bytecode (POD; integer-index operands; by-value or
 * by-bytes-copied constants; Oid function dispatch via fmgr_info_cxt;
 * host byte order). 3g.2-prep ships the layout only; SerializeExprProgram
 * returns InvalidDsaPointer for nullptr quals and ereport(ERROR) for any
 * non-null qual until 3g.2-final/M-Q1-PERF lowers real expressions.
 * ------------------------------------------------------------------------- */
struct ExprBytecode {
	uint32_t n_insns;
	uint32_t n_consts;
	uint32_t const_pool_bytes;
	uint32_t _pad0;
	/* trailing layout (deferred to 3g.2-final implementation):
	 *   Insn      insns[n_insns];
	 *   ConstSlot consts[n_consts];
	 *   uint8_t   const_pool[const_pool_bytes];
	 */
};

/* -------------------------------------------------------------------------
 * Projection expression descriptor (POD).
 *
 * PhysicalProjection evaluates a small int64 opcode tape over DataChunk
 * chunk_slot inputs. Constants are pre-scaled integer payloads. The runtime
 * stays interpreter-only for now.
 * ------------------------------------------------------------------------- */
enum class ProjectOp : uint8_t {
	NUMERIC_SCALE_VAR_CONST = 0,
	NUMERIC_MUL_VAR_VAR   = 1,
	NUMERIC_MUL_VAR_CONST = 2,
	NUMERIC_SUB_CONST_VAR = 3,
	NUMERIC_ADD_CONST_VAR = 4,
	NUMERIC_ADD_VAR_VAR   = 5,
	NUMERIC_SUB_VAR_VAR   = 6,
	NUMERIC_ADD_VAR_CONST = 7,
	NUMERIC_SUB_VAR_CONST = 8,
	COPY_VAR              = 9,
	NUMERIC_DIV_VAR_VAR   = 10,
	STRING_PREFIX_LIKE    = 11,
	NUMERIC_CASE_VAR_CONST = 12,
	EXTRACT_YEAR_FROM_DATE = 13,
	STRING_EQ_VAR_CONST = 14,
	STRING_NE_VAR_CONST = 15,
	NUMERIC_CASE_ELSE_VAR = 16,
	BOOL_AND_VAR_VAR = 17,
	BOOL_OR_VAR_VAR = 18,
	BOOL_NOT_VAR = 19,
	CONST_INT64 = 20,
	INT32_TO_INT64_VAR = 21,
	STRING_PREFIX_SLICE = 22,
	INT64_LT_VAR_CONST = 23,
	INT64_LE_VAR_CONST = 24,
	INT64_EQ_VAR_CONST = 25,
	INT64_GE_VAR_CONST = 26,
	INT64_GT_VAR_CONST = 27,
	INT64_NE_VAR_CONST = 28,
	EXTRACT_MINUTE_FROM_TIMESTAMP = 29,
	DATE_TRUNC_MINUTE_TIMESTAMP = 30,
	STRING_LENGTH = 31,
	STRING_REGEXP_REPLACE = 32,
	STRING_CASE_VAR_CONST = 33,
	STRING_CASE_ELSE_VAR = 34,
	STRING_CONST = 35,
	STRING_LIKE_PATTERN = 36,
	STRING_EQ_VAR_VAR = 37,
	STRING_NE_VAR_VAR = 38,
	STRING_EQ_VAR_POOL_CONST = 39,
	STRING_NE_VAR_POOL_CONST = 40,
	INT64_LT_VAR_VAR = 41,
	INT64_LE_VAR_VAR = 42,
	INT64_EQ_VAR_VAR = 43,
	INT64_GE_VAR_VAR = 44,
	INT64_GT_VAR_VAR = 45,
	INT64_NE_VAR_VAR = 46,
	EXTRACT_FIELD_FROM_TIMESTAMP = 47,
	EXTRACT_FIELD_FROM_DATE = 48,
	DATE_TRUNC_TIMESTAMP = 49,
	NUMERIC_ROUND = 50,
	NUMERIC_FLOOR = 51,
	NUMERIC_CEIL = 52,
	NUMERIC_ABS = 53,
	COALESCE_INT64 = 54,
	NULLIF_INT64 = 55,
	CONST_NULL_INT64 = 56,
	STRING_BTRIM = 57,
	STRING_REPLACE = 58,
	STRING_LOWER = 59,
	STRING_UPPER = 60,
	STRING_SUBSTRING = 61,
	STRING_CONCAT = 62,
	COALESCE_STRING = 63,
	IS_NULL_VAR = 64,
	IS_NOT_NULL_VAR = 65,
	NUMERIC_MOD_VAR_VAR = 66,
	INT_TO_STRING = 67,
};

struct ProjectStep {
	ProjectOp op;
	uint8_t   in_a_chunk_slot;
	uint8_t   in_b_chunk_slot;
	uint8_t   out_chunk_slot;
	int64_t   const_value;
};

struct ProjectExprDesc {
	uint16_t first_step_idx;
	uint16_t n_steps;
	uint8_t  output_chunk_slot;
	int8_t   output_scale;
	uint16_t _pad0;
};

struct ProjectOpBody {
	dsa_pointer input_schema;
	dsa_pointer output_schema;
	dsa_pointer expr_descs;
	dsa_pointer steps;
	dsa_pointer string_consts;
	uint16_t    n_exprs;
	uint16_t    n_steps_total;
	uint32_t    string_const_bytes;
};

enum class HashJoinOutputSide : uint8_t {
	LEFT = 0,
	RIGHT = 1,
	MARK = 2,
};

struct HashJoinFilterInputDesc {
	HashJoinOutputSide side;
	uint8_t            input_chunk_slot;
	ColumnDecodeKind   decode_kind;
	ColumnDecodeKind   source_decode_kind;
	uint8_t            numeric_scale;
};

struct HashJoinOutputColumnDesc {
	HashJoinOutputSide side;
	uint8_t            input_chunk_slot;
	ColumnDecodeKind   decode_kind;
	uint8_t            output_chunk_slot;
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
	slock_t          mutex;
	pg_atomic_uint32 ready;          /* 0 = building, 1 = finalized & readable */
	uint8_t          empty_build;    /* 1 iff total_rows == 0 */
	uint8_t          bloom_usable;   /* 1 iff words_dp valid & not saturated */
	uint8_t          has_minmax;     /* 1 iff total_rows > 0 */
	uint8_t          key_is_int64;   /* 0 = INT32 (int4/date), 1 = INT64 (int8) */
	uint32_t         num_words;      /* power of 2, 0 if bloom disabled */
	uint32_t         word_mask;      /* num_words - 1 */
	uint64_t         estimated_rows; /* optimizer build cardinality hint */
	uint64_t         total_rows;     /* non-null build keys inserted */
	int64_t          min_val;
	int64_t          max_val;
	dsa_pointer      words_dp;       /* pg_atomic_uint64[num_words] */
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
	dsa_pointer      filter_dp;   /* HashJoinRuntimeFilter * in DSA */
	uint16_t         attno;       /* 1-based PG attribute number */
	ColumnDecodeKind decode_kind; /* INT32_INT4, INT32_DATE, or INT64_INT8 */
	uint8_t          _pad0;
};

struct HashJoinOpBody {
	dsa_pointer left_input_schema;
	dsa_pointer right_input_schema;
	dsa_pointer output_schema;
	dsa_pointer left_key_layout;
	dsa_pointer right_key_layout;
	dsa_pointer left_payload_layout;
	dsa_pointer right_payload_layout;
	dsa_pointer output_columns; /* HashJoinOutputColumnDesc[output_column_count] */
	dsa_pointer filter_inputs; /* HashJoinFilterInputDesc[n_filter_inputs] */
	dsa_pointer filter_exprs;  /* FilterExprDesc[n_filter_exprs] */
	dsa_pointer filter_steps;  /* FilterStep[n_filter_steps] */
	dsa_pointer filter_string_consts; /* char[filter_string_const_bytes] */
	dsa_pointer shared_payload;
	dsa_pointer probe_shared_payload;
	dsa_pointer runtime_filters[MAX_HASH_JOIN_RUNTIME_FILTERS]; /* optional HashJoinRuntimeFilter * */
	uint16_t    n_left_keys;
	uint16_t    n_right_keys;
	uint16_t    output_column_count;
	uint16_t    n_filter_inputs;
	uint16_t    n_filter_exprs;
	uint16_t    n_filter_steps;
	uint16_t    filter_bool_regs;
	HashJoinMatchMode join_mode;
	uint8_t     null_keys_match;
	uint8_t     n_runtime_filters;
	uint8_t     runtime_filter_key_idx[MAX_HASH_JOIN_RUNTIME_FILTERS];
	uint8_t     _rf_pad0;
	uint32_t    filter_string_const_bytes;
	uint32_t    max_rows;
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
struct SeqScanSharedPayload {
	ParallelBlockTableScanDescData pbscan;
	BlockNumber                    total_blocks;
};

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
	bool        build_rows_shared_local;
	bool        build_rows_use_keys;
	bool        finalized;
	bool        partition_probe_mode;
	uint8_t     _pad0[2];
	pg_atomic_uint32 release_state;       /* 0=live, 1=releasing, 2=released */
	pg_atomic_uint32 build_has_null_key;
	pg_atomic_uint32 combine_prepare_state; /* 0=pending, 1=preparing, 2=ready */
	uint32_t    combined_row_count;
	uint32_t    combined_key_heap_used;
	uint32_t    combined_row_heap_used;
	dsa_pointer local_build_registry_dp; /* HashJoinLocalBuildRegistryEntry[local_state_slot_count] */
	dsa_pointer build_keys_dp;           /* global build-side key row store */
	dsa_pointer build_rows_dp;           /* future global build-side row store */
	dsa_pointer build_row_slots_dp;      /* uint32_t[combined_row_count] -> registry slot */
	dsa_pointer build_row_local_idxs_dp; /* uint32_t[combined_row_count] -> row index within slot-local payload TDC */
	dsa_pointer hash_table_dp;           /* uint32_t[hash_table_capacity] bucket heads */
	dsa_pointer hash_buckets_dp;         /* uint32_t[build_rows.row_count] cached bucket indices */
	dsa_pointer hash_links_dp;           /* uint32_t[build_rows.row_count] next indices */
	dsa_pointer hash_salts_dp;           /* uint16_t[build_rows.row_count] high-hash salts */
	dsa_pointer partitions_dp;           /* HashJoinPartition[build_partition_count] */
	uint32_t    partition_mask;
	uint32_t    partition_shift;
	pg_atomic_uint32 combine_partitions_done;
	pg_atomic_uint32 finalize_partitions_done;
	/* Immutable segmented build representation, installed after hash finalize. */
	dsa_pointer segment_arena_dp;
	dsa_pointer build_key_segment_desc_dp;
	dsa_pointer build_row_segment_desc_dp;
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

struct OutputSharedPayload {
	dsa_pointer tdc_dp;
	dsa_pointer sort_indices_dp;
	dsa_pointer segment_arena_dp;
	dsa_pointer segment_first_desc_dp;
	dsa_pointer segment_desc_dp;
	uint32_t segment_id;
	uint32_t segment_generation;
	uint32_t segment_row_count;
	bool segment_backed;
	bool finalized;
	uint8_t _pad[2];
	uint64_t skip_emit_rows;
	LWLock write_lock;
};

/*
 * 3g.2-final step 5 removes the Q1-specific payload aliases entirely. Shared
 * row storage is now described by TupleDataLayout and materialized either as a
 * TupleDataCollection (Order) or an AggregateHashTable over a TDC (HashAgg).
 */

/* -------------------------------------------------------------------------
 * §8.5.4.2 L1133 Aggregate function descriptor (POD per-agg).
 * ------------------------------------------------------------------------- */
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
struct SeqScanOpBody {
	Oid         relid;
	dsa_pointer input_schema;        /* SchemaDescriptor */
	dsa_pointer output_schema;       /* SchemaDescriptor (may equal input_schema) */
	dsa_pointer filter_inputs;       /* FilterInputDesc[n_filter_inputs] */
	dsa_pointer filter_exprs;        /* FilterExprDesc[n_filter_exprs] */
	dsa_pointer filter_steps;        /* FilterStep[n_filter_steps] */
	dsa_pointer filter_string_consts; /* char[filter_string_const_bytes] */
	dsa_pointer shared_payload;      /* SeqScanSharedPayload */
	uint16_t    n_filter_inputs;
	uint16_t    n_filter_exprs;
	uint16_t    n_filter_steps;
	uint16_t    filter_bool_regs;
	uint32_t    filter_string_const_bytes;
	SeqScanRuntimeFilterDesc runtime_filters[MAX_SEQ_SCAN_RUNTIME_FILTERS];
	uint8_t     n_runtime_filters;
	uint8_t     _rf_pad[7];
};

struct HashAggOpBody {
	dsa_pointer input_schema;        /* SchemaDescriptor */
	dsa_pointer output_schema;       /* SchemaDescriptor */
	dsa_pointer group_keys;          /* uint16_t[n_group_keys] */
	dsa_pointer agg_funcs;           /* AggFuncDesc[n_agg_funcs] */
	dsa_pointer layout;              /* TupleDataLayout serialized from PG Agg plan */
	dsa_pointer shared_payload;      /* HashAggSharedPayload wrapper */
	uint16_t    n_group_keys;
	uint16_t    n_agg_funcs;
	uint32_t    max_groups;
	uint32_t    perfect_hash_capacity;
};

struct MaterializeOpBody { dsa_pointer layout; dsa_pointer shared_payload; dsa_pointer scan; };

struct DelimScanOpBody {
	dsa_pointer input_schema;        /* SchemaDescriptor */
	dsa_pointer shared_payload;      /* HashAggSharedPayload wrapper */
};

struct OrderOpBody {
	dsa_pointer input_schema;        /* SchemaDescriptor */
	dsa_pointer sort_keys;           /* SortKeyDesc[n_sort_keys] */
	dsa_pointer key_layout;          /* TupleDataLayout for sort-key row storage */
	dsa_pointer payload_layout;      /* TupleDataLayout for full payload row storage */
	dsa_pointer shared_payload;      /* TupleDataCollection; may be Invalid until leader attach */
	dsa_pointer sort_indices;        /* OrderSortIndices; populated in Finalize, consumed in GetData */
	uint16_t    n_sort_keys;
	uint16_t    _pad0;
	uint32_t    max_rows;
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
	ROW_NUMBER = 0,
	RANK       = 1,
	DENSE_RANK = 2,
	LAG        = 3,
	LEAD       = 4,
	SUM        = 5,
	COUNT      = 6,
	AVG        = 7,
	MIN        = 8,
	MAX        = 9,
};

enum class WindowFrameModeDesc : uint8_t {
	RANGE = 0,
	ROWS  = 1,
};

enum class WindowFrameBoundDesc : uint8_t {
	UNBOUNDED_PRECEDING = 0,
	OFFSET_PRECEDING    = 1,
	CURRENT_ROW         = 2,
	OFFSET_FOLLOWING    = 3,
	UNBOUNDED_FOLLOWING = 4,
};

struct WindowFuncDesc {
	WindowFuncKind       kind;
	WindowFrameModeDesc  frame_mode;
	WindowFrameBoundDesc frame_start;
	WindowFrameBoundDesc frame_end;
	uint16_t             arg_col_idx;     /* index in input TupleDataLayout; UINT16_MAX if none */
	uint16_t             default_col_idx; /* index in input TupleDataLayout for LAG/LEAD default; UINT16_MAX if none */
	uint8_t              out_chunk_slot;  /* destination chunk slot in output DataChunk */
	ColumnDecodeKind     out_decode_kind; /* output slot storage kind */
	uint8_t              avg_extra_scale; /* extra decimal digits for scaled-numeric AVG */
	uint8_t              _pad0;
	int64_t              lag_offset;      /* positive offset for LAG/LEAD (default 1) */
	int64_t              start_offset;    /* offset for OFFSET_PRECEDING/OFFSET_FOLLOWING */
	int64_t              end_offset;      /* offset for OFFSET_PRECEDING/OFFSET_FOLLOWING */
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

struct OutputOpBody {
	dsa_pointer input_schema;        /* SchemaDescriptor */
	dsa_pointer layout;              /* TupleDataLayout serialized from input_schema */
	dsa_pointer sort_keys;           /* SortKeyDesc[n_sort_keys] for final top-N pruning */
	dsa_pointer shared_payload;      /* OutputSharedPayload; lazy-init on first GetGlobalSinkState */
	uint16_t    n_sort_keys;
	uint16_t    _pad0;
	uint32_t    tdc_max_rows;        /* row capacity bound (clamp(plan_rows*1.5, 1024, 1<<20)) */
	uint64_t    max_emit_rows;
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
struct OpDescriptor {
	OpKind   kind;
	uint8_t  n_children;
	uint16_t _pad0;
	uint32_t child_indices[4];
	/* One identity across all occurrences of an operator. Probe occurrences
	 * also carry the identity of the build payload they consume. */
	uint32_t operator_id;
	uint32_t build_operator_id;

	union OpBodyUnion {
		SeqScanOpBody seq_scan;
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
		ProjectOpBody project;
		WindowOpBody  window;
	} body;
};

/* -------------------------------------------------------------------------
 * §8.5.4.2 PipelineDescriptor: one entry per pipeline inside a MetaPipeline
 * bundle. `ops` is a dsa_pointer to OpDescriptor[op_count].
 *
 * `global_source_state` / `global_sink_state` start at InvalidDsaPointer at
 * serialize time; operator payloads are published through the corresponding
 * OpDescriptor aliases before dependent tasks are queued.
 *
 * `task_slot_next` is a per-pipeline atomic morsel cursor used by the
 * scheduler to hand out PipelineTask slots round-robin.
 * ------------------------------------------------------------------------- */
struct PipelineDescriptor {
	int32              pipeline_id;
	int32              op_count;
	dsa_pointer        ops;                  /* OpDescriptor[op_count] */
	dsa_pointer        global_source_state;  /* lazy; set by leader on first Get */
	dsa_pointer        global_sink_state;    /* lazy; set by leader on first Get */
	pg_atomic_uint32   task_slot_next;
	uint32_t           _pad;
};

/* -------------------------------------------------------------------------
 * §8.5.4.5 Helper API for lazy GlobalSinkState publication.
 *
 * Each PhysicalOperator instance carries a raw `OpDescriptor *desc_` field
 * (added in 3g.2-final when ctors are wired), populated when the worker
 * placement-news the operator in §8.5.4.4 L1264. These two helpers translate
 * between that pointer and the descriptor's `global_sink_state` slot.
 *
 * 3g.2-prep ships declarations only; bodies land in 3g.2-final next to the
 * GetGlobalSinkState/GetGlobalSourceState factories that call them.
 * ------------------------------------------------------------------------- */
void        StoreSharedPayloadOnDescriptor(const PhysicalOperator *op, dsa_pointer dp);
dsa_pointer LoadSharedPayloadFromDescriptor(const PhysicalOperator *op);
void        ClearSharedPayloadOnDescriptor(const PhysicalOperator *op);

/*
 * Step 5 contract delta: HashAggregate / Order descriptor bodies now publish
 * serialized TupleDataLayout PODs so workers reconstruct the exact row codec
 * the leader derived from the real PostgreSQL plan tree.
 */
dsa_pointer     SerializeTupleDataLayout(const TupleDataLayout &layout, dsa_area *dsa);

/* -------------------------------------------------------------------------
 * §8.5.4.3 Leader entry point.
 *
 * Walks `bundle` (one MetaPipeline tree, post-Translate) and emits a single
 * dsa-rooted PipelineDescriptor[] block. Returns the dsa_pointer that the
 * leader installs into PipelineSharedControl.pipelines_root.
 *
 * Serializes one MetaPipeline bundle into a DSA-rooted PipelineDescriptor[]
 * block for publication through PipelineSharedControl.pipelines_root.
 * ------------------------------------------------------------------------- */
dsa_pointer LeaderSerializePipelines(MetaPipelineBundle &bundle, dsa_area *dsa);

/* -------------------------------------------------------------------------
 * §8.5.4.4 Worker entry point.
 *
 * Reads `ctl->pipelines_root` from the attached DSA, placement-news every
 * PhysicalOperator into `worker_ctx.mcxt`, builds the C++ Pipeline objects,
 * and appends them to `out` in pipeline_id order.
 *
 * Reconstructs per-process Pipeline / PhysicalOperator objects from the
 * attached descriptor IR and appends them to `out` in pipeline_id order.
 * ------------------------------------------------------------------------- */
void WorkerReconstructPipelines(PipelineSharedControl                 *ctl,
                                ExecCtx                               &worker_ctx,
                                PgVector<std::unique_ptr<Pipeline>>   &out);

}  /* namespace pipeline */
}  /* namespace pg_yaap */
