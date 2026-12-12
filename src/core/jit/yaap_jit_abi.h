#ifndef PG_YAAP_CORE_JIT_ABI_H
#define PG_YAAP_CORE_JIT_ABI_H

/*
 * Position-Independent Runtime ABI for YAAP Compiled Execution Kernels.
 *
 * Architectural Contract (PostgreSQL 18 Multi-Process + DSM/DSA + siglongjmp):
 *   1. Zero PostgreSQL or LLVM headers: safe to include from src/core/,
 *      src/executor/, and isolated dlopen() JIT providers (yaap_llvmjit).
 *   2. 100% Position-Independent Code (PIC): JIT-generated machine code MUST
 *      NEVER embed process-specific 64-bit virtual pointers (no baked DSA/DSM
 *      addresses, no baked RuntimeParam addresses, no baked DataChunk pointers,
 *      and no hardcoded helper function addresses). All external state and
 *      helper callbacks are accessed through fixed offsets off `ctx`.
 *   3. Zero C++ exceptions or PostgreSQL siglongjmp (ereport) unwinding across
 *      JIT frames: pure compute errors (overflow, division by zero) return a
 *      non-zero `YaapJitStatus` integer code directly; C/PG helper callbacks
 *      must trap exceptions at their boundary, populate `ctx->error_slot`, and
 *      return `YAAP_JIT_STATUS_HELPER_BRIDGE_ERROR`.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define YAAP_JIT_RUNTIME_ABI_VERSION 1u

/*
 * Integer return status from all position-independent JIT kernels.
 * Values 1..4 mirror yaap::core::CoreErrorCode ordinals 1:1.
 */
typedef enum YaapJitStatus {
	YAAP_JIT_STATUS_OK = 0,
	YAAP_JIT_STATUS_DIVISION_BY_ZERO = 1,
	YAAP_JIT_STATUS_NUMERIC_OUT_OF_RANGE = 2,
	YAAP_JIT_STATUS_INVALID_TEXT_REPRESENTATION = 3,
	YAAP_JIT_STATUS_INVALID_ESCAPE_SEQUENCE = 4,
	/* Non-error fast-path bailouts to C++ vectorized slow path: */
	YAAP_JIT_STATUS_DECIMAL_SPECIAL_FALLBACK = 5,
	YAAP_JIT_STATUS_ENCODED_VECTOR_FALLBACK = 6,
	/* Trapped C++/PG helper error stored in YaapJitErrorSlotABI: */
	YAAP_JIT_STATUS_HELPER_BRIDGE_ERROR = 7,
	YAAP_JIT_STATUS_CANCELLED = 8,
	YAAP_JIT_STATUS_INTERNAL_ERROR = 9,
	/* Step 2 Fused Pre-Agg cold group miss (host allocates TDC group row & resumes): */
	YAAP_JIT_STATUS_PREAGG_GROUP_MISS = 10
} YaapJitStatus;

/*
 * Optimization pipeline tier selectable per compile request or benchmark.
 */
typedef enum YaapJitOptTier {
	/* Tier 0 (Flying-Start / Sub-ms Baseline): curated SSA cleanup passes +
	 * FastISel / RegAllocFast (-O0 backend). ~0.5-3.3 ms compile time. */
	YAAP_JIT_OPT_BASELINE_FAST = 0,
	/* Tier 1 (Default Production Sweet-Spot): curated inline + SSA + CFG passes +
	 * -O1 backend codegen. ~3-11 ms compile time with full -O3 runtime speed. */
	YAAP_JIT_OPT_LIGHT_O1 = 1,
	/* Tier 2: LLVM NewPM "default<O1>" + -O1 backend codegen. */
	YAAP_JIT_OPT_DEFAULT_O1 = 2,
	/* Tier 3 (Legacy Reference): LLVM NewPM "default<O3>" + -O3 backend codegen. */
	YAAP_JIT_OPT_DEFAULT_O3 = 3,
	/* Backward-compatible alias */
	YAAP_JIT_OPT_LIGHT_CURATED = YAAP_JIT_OPT_LIGHT_O1
} YaapJitOptTier;

/*
 * Per-column slice flags passed in YaapColumnSliceABI::flags.
 */
typedef enum YaapColumnSliceFlags {
	YAAP_COL_SLICE_FLAG_FLAT            = 0u,
	YAAP_COL_SLICE_FLAG_CONSTANT        = (1u << 0),
	YAAP_COL_SLICE_FLAG_DICTIONARY      = (1u << 1),
	YAAP_COL_SLICE_FLAG_ALL_VALID       = (1u << 2),
	YAAP_COL_SLICE_FLAG_DEC_MAY_SPECIAL = (1u << 3)
} YaapColumnSliceFlags;

/*
 * 32-byte (half-cache-line) column descriptor passed to compiled batch kernels.
 *
 * Exact byte offsets (64-bit host):
 *   [0..7]   data           : Flat payload array (or scalar slot if CONSTANT)
 *   [8..15]  validity_words : EvalValidityMask::words[0] (NULL => all valid)
 *   [16..23] dict_indices   : uint16_t* selection indices if DICTIONARY, else NULL
 *   [24..25] flags          : Bitmask of YaapColumnSliceFlags
 *   [26..27] phys_type      : yaap::core::PhysicalType ordinal
 *   [28..31] aux_meta       : Decimal scale / fixed byte len / dict domain size
 */
typedef struct YaapColumnSliceABI {
	uint8_t        *data;
	uint64_t       *validity_words;
	const uint16_t *dict_indices;
	uint16_t        flags;
	uint16_t        phys_type;
	uint32_t        aux_meta;
} YaapColumnSliceABI;

/*
 * 32-byte C ABI mirror of yaap::core::RuntimeParamEntry (16-byte aligned due
 * to 128-bit integer value slot). Verified via static_assert in C++ bridge.
 */
typedef struct
#if defined(__cplusplus)
alignas(16)
#elif defined(__GNUC__) || defined(__clang__)
__attribute__((aligned(16)))
#endif
YaapJitParamEntryABI {
	uint8_t  bank_type;
	uint8_t  is_null;
	uint8_t  is_decimal_special;
	uint8_t  _pad0;
	uint32_t str_offset;
	uint32_t str_len;
	uint32_t _pad1;
	union {
		uint8_t  u8;
		int16_t  i16;
		int32_t  i32;
		uint32_t u32;
		int64_t  i64;
		uint64_t i128_words[2];
		float    f32;
		double   f64;
	} val;
} YaapJitParamEntryABI;

/*
 * 256-byte non-throwing diagnostic capture slot populated before returning a
 * non-zero YaapJitStatus.
 */
typedef struct YaapJitErrorSlotABI {
	int32_t  status_code;   /* YaapJitStatus */
	int32_t  pg_sqlstate;   /* Optional PostgreSQL MAKE_SQLSTATE code (0 if unset) */
	uint32_t failing_row;   /* Physical row index in DataChunk */
	uint32_t failing_step;  /* Micro-IR / expression step index */
	char     message[240];  /* Null-terminated diagnostic summary */
} YaapJitErrorSlotABI;

/*
 * Position-independent runtime helper table.
 */
typedef struct YaapJitHelperTableABI {
	int32_t (*store_chunk_string)(void *owner_chunk,
								  const char *src,
								  uint32_t len,
								  void *out_str_view16,
								  YaapJitErrorSlotABI *err_slot);
	int32_t (*compare_string_view)(const void *lhs_view16,
								   const void *rhs_view16);
	int32_t (*decimal128_div_rescale)(const void *lhs16,
									  const void *rhs16,
									  int32_t scale_delta,
									  void *out16,
									  YaapJitErrorSlotABI *err_slot);
} YaapJitHelperTableABI;

/*
 * Runtime context flags (YaapJitRuntimeContext::flags).
 */
typedef enum YaapJitContextFlags {
	YAAP_JIT_CTX_FLAG_NONE                 = 0u,
	YAAP_JIT_CTX_FLAG_DECIMAL_SPECIAL_SEEN = (1u << 0)
} YaapJitContextFlags;

/*
 * Process-local, position-independent execution context passed as argument 0
 * (`%rdi` on x86-64, `x0` on AArch64) to every compiled YAAP kernel.
 * Total size = 88 bytes (frozen).
 */
typedef struct YaapJitRuntimeContext {
	uint32_t                     abi_version;
	uint32_t                     flags;
	const YaapJitParamEntryABI  *runtime_params;
	const char                  *runtime_param_str_blob;
	uint32_t                     runtime_param_count;
	uint32_t                     runtime_param_str_blob_len;
	void * const                *dsa_resolved_bases;
	uint32_t                     dsa_resolved_base_count;
	uint32_t                     worker_slot_id;
	void                        *owner_chunk;
	void                        *operator_local_state;
	const YaapJitHelperTableABI *helpers;
	YaapJitErrorSlotABI         *error_slot;
	const volatile uint32_t     *cancel_pending_flag;
} YaapJitRuntimeContext;

/* ============================================================================
 * Phase 0 / Phase 1: Compiled Expressions & Filter+Projection Micro-Fusion ABI
 * ============================================================================ */

typedef int32_t (*YaapCompiledBatchKernelFn)(
	YaapJitRuntimeContext *ctx,
	const YaapColumnSliceABI *in_cols,
	YaapColumnSliceABI *out_cols,
	const uint16_t *sel_in,
	uint16_t *sel_out,
	uint16_t count,
	uint16_t *out_count);

/* Mirrors yaap::core::CmpKind 0..5. */
typedef enum YaapMicroCmpKind {
	YAAP_MICRO_CMP_EQ = 0,
	YAAP_MICRO_CMP_NE = 1,
	YAAP_MICRO_CMP_LT = 2,
	YAAP_MICRO_CMP_LE = 3,
	YAAP_MICRO_CMP_GT = 4,
	YAAP_MICRO_CMP_GE = 5
} YaapMicroCmpKind;

/*
 * Linear SSA micro-instruction opcode set for Phase 0/1 position-independent
 * expression evaluation and Filter + Projection micro-fusion.
 * Values 0..10 are frozen from Phase 0; 11..47 extend coverage for Phase 1.
 */
typedef enum YaapMicroOpKind {
	YAAP_MICRO_LOAD_COL_I64      = 0,  /* dst = in_cols[imm_u32][row] (i64/decimal64) */
	YAAP_MICRO_LOAD_PARAM_I64    = 1,  /* dst = ctx->runtime_params[imm_u32].val.i64 */
	YAAP_MICRO_CONST_I64         = 2,  /* dst = imm_i64 */
	YAAP_MICRO_ADD_CHECKED_I64   = 3,  /* dst = CheckedAdd(v[src0], v[src1]) */
	YAAP_MICRO_SUB_CHECKED_I64   = 4,  /* dst = CheckedSub(v[src0], v[src1]) */
	YAAP_MICRO_MUL_CHECKED_I64   = 5,  /* dst = CheckedMul(v[src0], v[src1]) */
	YAAP_MICRO_DIV_CHECKED_I64   = 6,  /* dst = CheckedDiv(v[src0], v[src1]) */
	YAAP_MICRO_CMP_GE_I64        = 7,  /* flag = (v[src0] >= v[src1]) */
	YAAP_MICRO_CMP_LE_I64        = 8,  /* flag = (v[src0] <= v[src1]) */
	YAAP_MICRO_FILTER_KEEP_IF    = 9,  /* continue row if v[src0] non-null & true, else skip */
	YAAP_MICRO_STORE_COL_I64     = 10, /* out_cols[imm_u32][out_idx] = v[src0] */

	/* Phase 1 scalar loads & constants */
	YAAP_MICRO_LOAD_COL_I32      = 11,
	YAAP_MICRO_LOAD_COL_F64      = 12,
	YAAP_MICRO_LOAD_COL_U8       = 13,
	YAAP_MICRO_LOAD_PARAM_I32    = 14,
	YAAP_MICRO_LOAD_PARAM_F64    = 15,
	YAAP_MICRO_LOAD_PARAM_U8     = 16,
	YAAP_MICRO_CONST_I32         = 17,
	YAAP_MICRO_CONST_F64         = 18, /* IEEE-754 double bit-pattern in imm_i64 */
	YAAP_MICRO_CONST_U8          = 19,
	YAAP_MICRO_CONST_NULL        = 20,

	/* Phase 1 checked INT32 & IEEE-754 FLOAT64 arithmetic */
	YAAP_MICRO_ADD_CHECKED_I32   = 21,
	YAAP_MICRO_SUB_CHECKED_I32   = 22,
	YAAP_MICRO_MUL_CHECKED_I32   = 23,
	YAAP_MICRO_DIV_CHECKED_I32   = 24,
	YAAP_MICRO_ADD_F64           = 25,
	YAAP_MICRO_SUB_F64           = 26,
	YAAP_MICRO_MUL_F64           = 27,
	YAAP_MICRO_DIV_F64           = 28,

	/* Phase 1 fixed-point DECIMAL64 multiply + rescale (imm_i64 = divisor >= 1) */
	YAAP_MICRO_DEC_MUL_RESCALE_I64 = 29,

	/* Phase 1 typed comparisons (flags = YaapMicroCmpKind 0..5) */
	YAAP_MICRO_CMP_I32           = 30,
	YAAP_MICRO_CMP_I64           = 31,
	YAAP_MICRO_CMP_F64           = 32,
	YAAP_MICRO_CMP_U8            = 33,

	/* Phase 1 three-valued SQL boolean & NULL ops */
	YAAP_MICRO_BOOL_AND          = 34,
	YAAP_MICRO_BOOL_OR           = 35,
	YAAP_MICRO_BOOL_NOT          = 36,
	YAAP_MICRO_IS_NULL           = 37,
	YAAP_MICRO_IS_NOT_NULL       = 38,

	/* Phase 1 scalar casts */
	YAAP_MICRO_CAST_I32_TO_I64   = 39,
	YAAP_MICRO_CAST_I64_TO_I32   = 40,
	YAAP_MICRO_CAST_I32_TO_F64   = 41,
	YAAP_MICRO_CAST_I64_TO_F64   = 42,
	YAAP_MICRO_CAST_I64_SCALE    = 43, /* Checked mul by imm_i64 (>1) or div by -imm_i64 */

	/* Phase 1 typed column stores & reg copy */
	YAAP_MICRO_STORE_COL_I32     = 44,
	YAAP_MICRO_STORE_COL_F64     = 45,
	YAAP_MICRO_STORE_COL_U8      = 46,
	YAAP_MICRO_COPY_REG          = 47,

	/* Phase 1B: INT16 scalar support */
	YAAP_MICRO_LOAD_COL_I16      = 48,
	YAAP_MICRO_LOAD_PARAM_I16    = 49,
	YAAP_MICRO_CONST_I16         = 50,
	YAAP_MICRO_STORE_COL_I16     = 51,
	YAAP_MICRO_CMP_I16           = 52,
	YAAP_MICRO_ADD_CHECKED_I16   = 53,
	YAAP_MICRO_SUB_CHECKED_I16   = 54,
	YAAP_MICRO_MUL_CHECKED_I16   = 55,
	YAAP_MICRO_DIV_CHECKED_I16   = 56,

	/* Phase 1B: Unary checked negation & IS [NOT] FALSE */
	YAAP_MICRO_NEG_CHECKED_I64   = 57,
	YAAP_MICRO_NEG_CHECKED_I32   = 58,
	YAAP_MICRO_NEG_F64           = 59,
	YAAP_MICRO_IS_FALSE          = 60,
	YAAP_MICRO_IS_NOT_FALSE      = 61,

	/* Phase 1B: 100% PIC German-String (16B YaapStringView) inline predicates
	 * against <= 12-byte constant literals (imm_u32 = in_col_idx,
	 * flags = (is_ne ? 0x80 : 0) | const_len,
	 * src0_reg = prefix_lo16, src1_reg = prefix_hi16, imm_i64 = tail8_le). */
	YAAP_MICRO_STR_PREFIX_CONST12  = 62,
	YAAP_MICRO_STR_EQ_CONST12      = 63,
	YAAP_MICRO_STR_EQ_TRIM_CONST12 = 64,

	/* Phase 1B: Structured acyclic forward jumps (imm_u32 = target PC > pc)
	 * for CASE WHEN, COALESCE, and trap-safe short-circuit AND / OR. */
	YAAP_MICRO_JUMP              = 65,
	YAAP_MICRO_JUMP_IF_NOT_TRUE  = 66, /* branch to imm_u32 unless (valid[src0] && val[src0] != 0) */
	YAAP_MICRO_JUMP_IF_VALID     = 67, /* branch to imm_u32 if valid[src0] */
	YAAP_MICRO_JUMP_IF_BOOL_DONE = 68  /* merge src0 into dst via 3VL AND(flags=0)/OR(flags=1), jump to imm_u32 if short-circuited */
} YaapMicroOpKind;

typedef struct YaapMicroInstABI {
	uint8_t  op;       /* YaapMicroOpKind */
	uint8_t  flags;    /* YaapMicroCmpKind for CMP_*, or flags */
	uint16_t dst_reg;  /* Virtual SSA register index */
	uint16_t src0_reg;
	uint16_t src1_reg;
	uint32_t imm_u32;  /* Column index or RuntimeParam slot index */
	uint32_t _pad;
	int64_t  imm_i64;  /* Immediate 64-bit constant / bitcast f64 / scale factor */
} YaapMicroInstABI;

typedef struct YaapPicMicroProgramRequest {
	uint32_t                abi_version;    /* YAAP_JIT_RUNTIME_ABI_VERSION */
	uint8_t                 opt_tier;       /* YaapJitOptTier */
	bool                    compact_output; /* Store projected outputs densely at out_idx vs physical row */
	uint16_t                num_regs;
	uint16_t                num_in_cols;
	uint16_t                num_out_cols;
	const YaapMicroInstABI *insts;
	uint32_t                num_insts;
} YaapPicMicroProgramRequest;

/* ============================================================================
 * Phase 2: TupleDataLayout-Specialized Compiled Aggregation ABI
 * ============================================================================ */

/* Matches TdcAggKind ordinals for JIT-supported aggregates. */
typedef enum YaapAggJitKind {
	YAAP_AGG_JIT_SUM_INT64     = 0,  /* 16B state: {int64 sum, int64 count} */
	YAAP_AGG_JIT_COUNT_STAR    = 1,  /*  8B state: {int64 count} */
	YAAP_AGG_JIT_COUNT_NONNULL = 2,  /*  8B state: {int64 count} */
	YAAP_AGG_JIT_SUM_NUMERIC   = 4,  /* 32B state: {i192 accum (24B), int64 count_and_flags (8B)} */
	YAAP_AGG_JIT_AVG_NUMERIC   = 5,  /* 32B state: {i192 accum (24B), int64 count_and_flags (8B)} */
	YAAP_AGG_JIT_MIN_INT64     = 6,  /* 16B state: {int64 val, int64 has_val} */
	YAAP_AGG_JIT_MIN_NUMERIC   = 7,  /*  8B state: {int64 val (INT64_MAX sentinel)} */
	YAAP_AGG_JIT_MAX_INT64     = 8,  /* 16B state: {int64 val, int64 has_val} */
	YAAP_AGG_JIT_MAX_NUMERIC   = 9   /*  8B state: {int64 val (INT64_MIN sentinel)} */
} YaapAggJitKind;

typedef enum YaapAggJitInputPhys {
	YAAP_AGG_IN_UINT8  = 0,
	YAAP_AGG_IN_INT16  = 1,
	YAAP_AGG_IN_INT32  = 2,
	YAAP_AGG_IN_UINT32 = 3,
	YAAP_AGG_IN_INT64  = 4
} YaapAggJitInputPhys;

typedef struct YaapAggJitDescABI {
	uint8_t  kind;         /* YaapAggJitKind */
	uint8_t  input_phys;   /* YaapAggJitInputPhys */
	uint16_t src_col_idx;  /* Index into in_cols[] passed to kernel */
	uint32_t state_offset; /* Byte offset inside TupleDataLayout row */
} YaapAggJitDescABI;

typedef struct YaapAggJitRequest {
	uint32_t                 abi_version; /* YAAP_JIT_RUNTIME_ABI_VERSION */
	uint8_t                  opt_tier;    /* YaapJitOptTier */
	uint8_t                  _pad[3];
	uint32_t                 row_width;
	uint16_t                 agg_count;
	uint16_t                 num_in_cols;
	const YaapAggJitDescABI *aggs;
} YaapAggJitRequest;

/*
 * Unrolled compiled aggregate update for contiguous TupleDataCollection gather:
 *   row_ptr = tdc_base + (size_t)canonical_row_indices[i] * row_width
 */
typedef int32_t (*YaapCompiledAggGatherFn)(
	YaapJitRuntimeContext *ctx,
	uint8_t *tdc_base,
	const uint32_t *canonical_row_indices,
	const YaapColumnSliceABI *in_cols,
	const uint16_t *row_indices,
	uint16_t count);

/*
 * Unrolled compiled aggregate update for pointer-array batch:
 *   row_ptr = row_ptrs[i]
 */
typedef int32_t (*YaapCompiledAggBatchPtrsFn)(
	YaapJitRuntimeContext *ctx,
	uint8_t * const *row_ptrs,
	const YaapColumnSliceABI *in_cols,
	const uint16_t *row_indices,
	uint16_t count);

/* ============================================================================
 * Phase 3: Compiled Composite-Key & Residual-Predicate Hash Join Probe ABI
 * ============================================================================ */

/* Matches TdcColumnKind ordinals for fixed-width join key / filter columns. */
typedef enum YaapJoinColKind {
	YAAP_JOIN_COL_UINT8   = 0,
	YAAP_JOIN_COL_INT16   = 1,
	YAAP_JOIN_COL_INT32   = 2,
	YAAP_JOIN_COL_UINT32  = 3,
	YAAP_JOIN_COL_INT64   = 4,
	YAAP_JOIN_COL_FLOAT32 = 6,
	YAAP_JOIN_COL_FLOAT64 = 7
} YaapJoinColKind;

typedef struct YaapJoinKeyColABI {
	uint8_t  col_kind;         /* YaapJoinColKind */
	uint8_t  _pad;
	uint16_t probe_col_idx;    /* Index into probe_cols[] passed to kernel */
	uint16_t build_key_col_idx;/* Column index in build_key_layout (for null bitmap) */
	uint16_t _pad2;
	uint32_t build_key_offset; /* Byte offset inside build_key_row */
} YaapJoinKeyColABI;

typedef struct YaapJoinResidualFilterABI {
	uint8_t  cmp_op;           /* YaapMicroCmpKind 0..5 (probe <op> build) */
	uint8_t  col_kind;         /* YaapJoinColKind (INT32, INT64, FLOAT64) */
	uint16_t probe_col_idx;    /* Index into probe_cols[] */
	uint16_t build_col_idx;    /* Column index in build_row_layout (for null bitmap) */
	uint16_t _pad;
	uint32_t build_col_offset; /* Byte offset inside build_payload_row */
} YaapJoinResidualFilterABI;

typedef enum YaapJoinProbeMode {
	YAAP_JOIN_PROBE_MODE_INNER      = 0,
	YAAP_JOIN_PROBE_MODE_SEMI       = 1,
	YAAP_JOIN_PROBE_MODE_LEFT       = 2,
	YAAP_JOIN_PROBE_MODE_BUILD_SEMI = 3
} YaapJoinProbeMode;

typedef struct YaapJoinProbeJitRequest {
	uint32_t                         abi_version; /* YAAP_JIT_RUNTIME_ABI_VERSION */
	uint8_t                          opt_tier;    /* YaapJitOptTier */
	uint8_t                          build_key_has_validity;
	uint8_t                          build_row_has_validity;
	uint8_t                          probe_mode;  /* YaapJoinProbeMode */
	uint32_t                         build_key_validity_offset;
	uint32_t                         build_row_validity_offset;
	uint16_t                         num_keys;
	uint16_t                         num_filters;
	uint16_t                         num_probe_cols;
	uint16_t                         _pad2;
	const YaapJoinKeyColABI         *keys;
	const YaapJoinResidualFilterABI *filters;
} YaapJoinProbeJitRequest;

/*
 * Vectorized 64-row batch key hashing for arbitrary composite fixed-width keys.
 * Matches TupleDataCollection's exact HashStart() + HashCombine(Mix64) formula.
 */
typedef void (*YaapCompiledJoinHashBatchFn)(
	const YaapColumnSliceABI *probe_cols,
	const uint16_t *phys_rows,
	uint16_t count,
	uint64_t *out_hashes,
	uint8_t *out_valid);

/*
 * Unrolled composite key equality + optional inline residual predicate check
 * for a single (probe_phys, build_key_row, build_payload_row) candidate pair.
 * Returns 1 if matched, 0 otherwise.
 */
typedef uint32_t (*YaapCompiledJoinMatchKeyFn)(
	const YaapColumnSliceABI *probe_cols,
	uint16_t probe_phys,
	const uint8_t *build_key_row,
	const uint8_t *build_payload_row);

/*
 * Partitioned resident hash table descriptor for the fused 3-stage batch probe
 * kernel (100% PIC, zero PG/TDC headers).
 */
typedef struct YaapJoinHashTableABI {
	const uint32_t *bucket_offsets;        /* off 0  : [num_partitions] */
	const uint32_t *bucket_masks;          /* off 8  : [num_partitions] */
	const uint32_t *batch_heads;           /* off 16 : bucket heads (UINT32_MAX = empty) */
	const uint16_t *salts;                 /* off 24 : [batch_row_count] */
	const uint32_t *links;                 /* off 32 : [batch_row_count] */
	const uint64_t *key_refs_u64;          /* off 40 : [batch_row_count] low32=seg, high32=off */
	const uint8_t *const *segment_bases;   /* off 48 : [segment_count] TDC base pointers */
	uint64_t partition_mask;               /* off 56 : resident partition bitmask */
	uint32_t partition_shift;              /* off 64 */
	uint32_t partition_mask32;             /* off 68 */
	uint32_t batch_row_count;              /* off 72 */
	uint32_t segment_count;                /* off 76 */
	const uint64_t *row_refs_u64;          /* off 80 : [batch_row_count] low32=seg, high32=off */
	const uint32_t *skip_matched_bitmap;   /* off 88 : optional matched_bitmap for BUILD_SEMI/ANTI */
} YaapJoinHashTableABI;

enum {
	YAAP_JOIN_PROBE_ERR_PARTITION = -1,
	YAAP_JOIN_PROBE_ERR_BOUNDS    = -2,
	YAAP_JOIN_PROBE_FALLBACK      = -3
};

/*
 * Fused 3-Stage Batch Probe Kernel (INNER join fast path, 0 per-row indirect calls):
 *   - 4x ILP composite-key hashing -> (part, bucket, salt) with software prefetching
 *   - Bucket head fetch + salt-filtered chain walk + inline composite-key match
 *   - Emits matching (probe_phys, build_row_idx) pairs up to max_matches
 *   - Supports exact mid-chain suspension/resumption via out_rows_consumed /
 *     out_resume_build_idx / out_resume_salt
 * Returns >= 0 match count, or YAAP_JOIN_PROBE_ERR_* / YAAP_JOIN_PROBE_FALLBACK.
 */
typedef int32_t (*YaapCompiledJoinProbeBatchFn)(
	const YaapColumnSliceABI *probe_cols,
	const uint16_t *phys_rows,
	uint16_t count,
	const YaapJoinHashTableABI *ht,
	uint16_t max_matches,
	uint16_t *out_probe_phys,
	uint32_t *out_build_idx,
	uint16_t *out_rows_consumed,
	uint32_t *out_resume_build_idx,
	uint16_t *out_resume_salt);

/* ============================================================================
 * Step 2: Cross-Operator Fused [Filter?] -> [Projection?] -> L1 Pre-Agg ABI
 * ============================================================================ */

typedef enum YaapFusedPreAggMode {
	/* Ungrouped single-state aggregate: accumulators stay 100% in CPU registers
	 * across the entire chunk and flush once to tdc_rows_base at chunk exit. */
	YAAP_PREAGG_SINGLE_STATE  = 0,
	/* 1- or 2-column UINT8 direct-indexed perfect-hash aggregate (radix 257). */
	YAAP_PREAGG_PERFECT_HASH  = 1,
	/* Direct-mapped worker-local L1 Pre-Agg hash cache in front of HashAggregate;
	 * hits update row_ptr in-register, misses materialize projected cols & miss_sel. */
	YAAP_PREAGG_L1_HASH_TABLE = 2
} YaapFusedPreAggMode;

typedef enum YaapPreAggKeyKind {
	YAAP_PREAGG_KEY_UINT8           = 0,
	YAAP_PREAGG_KEY_INT16           = 1,
	YAAP_PREAGG_KEY_INT32           = 2,
	YAAP_PREAGG_KEY_UINT32          = 3,
	YAAP_PREAGG_KEY_INT64           = 4,
	YAAP_PREAGG_KEY_FLOAT64         = 5,
	YAAP_PREAGG_KEY_STRING_INLINE12 = 6
} YaapPreAggKeyKind;

typedef struct YaapFusedGroupKeyABI {
	uint8_t  key_kind;     /* YaapPreAggKeyKind */
	uint8_t  src_is_reg;   /* 1 => read from projected Micro-IR reg src_idx; 0 => in_cols[src_idx] */
	uint16_t src_idx;      /* Micro-IR reg index or in_cols[] index */
	uint16_t null_bit_idx; /* Group column index in TDC row validity bitmap */
	uint16_t _pad;
	uint32_t row_offset;   /* Byte offset inside TDC group row */
} YaapFusedGroupKeyABI;

typedef struct YaapFusedAggSlotABI {
	uint8_t  kind;         /* YaapAggJitKind */
	uint8_t  input_phys;   /* YaapAggJitInputPhys (used when src_is_reg == 0) */
	uint8_t  src_is_reg;   /* 1 => read from projected Micro-IR reg src_idx; 0 => in_cols[src_idx] */
	uint8_t  _pad;
	uint16_t src_idx;      /* Micro-IR reg index or in_cols[] index */
	uint16_t _pad2;
	uint32_t state_offset; /* Byte offset inside TDC group row */
} YaapFusedAggSlotABI;

/* 16-byte direct-mapped worker-local L1 Pre-Agg cache slot (tag_hash == 0 => empty). */
typedef struct YaapPreAggL1SlotABI {
	uint64_t tag_hash; /* off 0 : non-zero Mix64 key hash | 1ULL */
	uint8_t *row_ptr;  /* off 8 : resident worker-local TDC row pointer */
} YaapPreAggL1SlotABI;

/* 64-byte runtime call arguments for fused Pre-Agg kernel (zero baked pointers). */
typedef struct YaapFusedPreAggRuntimeArgsABI {
	uint8_t             *tdc_rows_base;         /* off 0  : row 0 ptr (SINGLE) or TDC rows base (PERFECT) */
	const uint32_t      *perfect_table;         /* off 8  : perfect_row_indices[] (UINT32_MAX = cold miss) */
	YaapPreAggL1SlotABI *l1_table;              /* off 16 : direct-mapped L1 slot array */
	uint16_t            *miss_sel_out;          /* off 24 : physical row indices of L1 misses */
	uint64_t            *miss_tag_hashes_out;   /* off 32 : indexed by phys row [0..2048), 0 if uncacheable */
	uint32_t             perfect_capacity;      /* off 40 */
	uint32_t             l1_mask;               /* off 44 : power-of-two capacity - 1 (e.g. 511) */
	uint16_t             start_idx;             /* off 48 : logical loop start [0..count) */
	uint16_t             out_resume_or_misses;  /* off 50 : resume logical idx (PERFECT miss) or miss_cnt (L1) */
	uint32_t             out_matched_rows;      /* off 52 : accumulated post-filter surviving row count */
	uint64_t             _reserved;             /* off 56 */
} YaapFusedPreAggRuntimeArgsABI;

typedef struct YaapFusedPreAggJitRequest {
	uint32_t                    abi_version;              /* YAAP_JIT_RUNTIME_ABI_VERSION */
	uint8_t                     opt_tier;                 /* YaapJitOptTier */
	uint8_t                     mode;                     /* YaapFusedPreAggMode */
	uint8_t                     row_has_validity;         /* layout->validity_width > 0 */
	uint8_t                     check_perfect_key_nulls;  /* 1 => map NULL key to code 256 */
	uint32_t                    row_width;
	uint32_t                    row_validity_offset;
	uint16_t                    num_regs;
	uint16_t                    num_in_cols;
	uint16_t                    num_out_cols;
	uint16_t                    num_group_keys;
	uint16_t                    num_aggs;
	uint16_t                    _pad;
	uint32_t                    num_insts;
	const YaapMicroInstABI     *insts;
	const YaapFusedGroupKeyABI *group_keys;
	const YaapFusedAggSlotABI  *aggs;
} YaapFusedPreAggJitRequest;

typedef int32_t (*YaapCompiledFusedPreAggFn)(
	YaapJitRuntimeContext *ctx,
	const YaapColumnSliceABI *in_cols,
	YaapColumnSliceABI *out_cols,
	const uint16_t *sel_in,
	uint16_t count,
	YaapFusedPreAggRuntimeArgsABI *agg_args);

/* ============================================================================
 * Step 3: TupleDataLayout Multi-Column Hash / Match / Scatter-Init &
 *         Row-Major Prefetched Hash Join Right-Payload Gather PIC ABI
 * ============================================================================ */

/* Matches TdcColumnKind ordinals 0..8 1:1. */
typedef enum YaapTdcColKind {
	YAAP_TDC_COL_UINT8      = 0,
	YAAP_TDC_COL_INT16      = 1,
	YAAP_TDC_COL_INT32      = 2,
	YAAP_TDC_COL_UINT32     = 3,
	YAAP_TDC_COL_INT64      = 4,
	YAAP_TDC_COL_INT128     = 5,
	YAAP_TDC_COL_FLOAT32    = 6,
	YAAP_TDC_COL_FLOAT64    = 7,
	YAAP_TDC_COL_STRING_REF = 8
} YaapTdcColKind;

typedef enum YaapTdcGroupColFlags {
	YAAP_TDC_COL_FLAG_NONE        = 0u,
	YAAP_TDC_COL_FLAG_TRIM_SPACES = (1u << 0)
} YaapTdcGroupColFlags;

typedef struct YaapTdcGroupColABI {
	uint8_t  col_kind;     /* YaapTdcColKind 0..8 */
	uint8_t  col_flags;    /* Bitmask of YaapTdcGroupColFlags */
	uint16_t in_col_idx;   /* Index into in_cols[] passed to kernel */
	uint16_t null_bit_idx; /* Column index in TDC row validity bitmap */
	uint16_t _pad2;
	uint32_t row_offset;   /* Byte offset inside TDC row */
} YaapTdcGroupColABI;

/* Non-zero 64-bit aggregate state initializer applied after zeroing row_width. */
typedef struct YaapTdcAggInitABI {
	uint32_t byte_offset;
	uint32_t _pad;
	uint64_t init_u64;
} YaapTdcAggInitABI;

typedef struct YaapTdcGroupJitRequest {
	uint32_t                  abi_version;         /* YAAP_JIT_RUNTIME_ABI_VERSION */
	uint8_t                   opt_tier;            /* YaapJitOptTier */
	uint8_t                   row_has_validity;    /* layout->validity_width > 0 */
	uint8_t                   can_scatter_init;    /* 1 => emit scatter_init_fn */
	uint8_t                   _pad;
	uint32_t                  row_width;
	uint32_t                  row_validity_offset;
	uint16_t                  num_cols;            /* layout->column_count (1..16) */
	uint16_t                  num_in_cols;
	uint16_t                  num_agg_inits;
	uint16_t                  _pad2;
	const YaapTdcGroupColABI *cols;
	const YaapTdcAggInitABI  *agg_inits;
} YaapTdcGroupJitRequest;

/*
 * Single-pass multi-column HashGroup batch kernel (100% bit-identical to C++
 * HashGroup / HashGroupRow across all 9 TdcColumnKinds including STRING_REF).
 * If `out_physical != 0`, stores into `out_hashes[phys_row]` (and optional
 * `out_parts[phys_row]` + `++io_part_counts[p]`); otherwise stores densely
 * into `out_hashes[0..logical_count)`.
 */
typedef void (*YaapCompiledTdcHashBatchFn)(
	const YaapColumnSliceABI *in_cols,
	const uint16_t *sel_in,
	uint16_t logical_count,
	uint64_t *out_hashes,
	uint32_t *out_parts,
	uint16_t *io_part_counts,
	uint8_t partition_shift,
	uint32_t partition_mask,
	uint8_t out_physical);

/*
 * Unrolled multi-column MatchGroup kernel:
 *   returns  1 if `row_ptr` matches `in_cols` at `phys_row`,
 *            0 on mismatch,
 *           -1 if a >12B external STRING_REF matched length + 4B prefix and
 *              needs host heap payload memcmp.
 */
typedef int32_t (*YaapCompiledTdcMatchFn)(
	const YaapColumnSliceABI *in_cols,
	uint16_t phys_row,
	const uint8_t *row_ptr);

/*
 * Unrolled multi-column ScatterGroupOnly kernel:
 *   zeroes `dst_row_ptr[0..row_width)`, scatters all group columns + validity
 *   bits, and applies non-zero aggregate initializers.
 *   returns  1 on complete inline scatter,
 *           -1 (without modifying `dst_row_ptr`) if any non-null STRING_REF
 *              has len > 12 requiring host TDC heap allocation.
 */
typedef int32_t (*YaapCompiledTdcScatterInitFn)(
	const YaapColumnSliceABI *in_cols,
	uint16_t phys_row,
	uint8_t *dst_row_ptr);

typedef struct YaapJoinRightGatherColABI {
	uint8_t  col_kind;       /* YaapTdcColKind 0..8 */
	uint8_t  has_null_bit;   /* 1 => check right_row[null_byte_off] & null_bit_mask */
	uint8_t  null_bit_mask;  /* (1u << (right_col_idx & 7u)) */
	uint8_t  _pad;
	uint16_t out_col_idx;    /* Index into out_cols[] passed to kernel */
	uint16_t _pad2;
	uint32_t right_offset;   /* Byte offset inside build_payload_row */
	uint32_t null_byte_off;  /* right_validity_offset + (right_col_idx >> 3) */
} YaapJoinRightGatherColABI;

typedef struct YaapJoinRightGatherJitRequest {
	uint32_t                         abi_version; /* YAAP_JIT_RUNTIME_ABI_VERSION */
	uint8_t                          opt_tier;    /* YaapJitOptTier */
	uint8_t                          _pad[3];
	uint16_t                         num_cols;
	uint16_t                         _pad2;
	const YaapJoinRightGatherColABI *cols;
} YaapJoinRightGatherJitRequest;

/*
 * Single-pass row-major prefetched gather of RIGHT-side build payload columns
 * into `out_cols[0..num_cols)` at `[out_row_base .. out_row_base + batch_count)`.
 * Inline <= 12B TdcStringRef values are copied directly as 16B YaapStringView
 * without dereferencing TDC pointers; returns count of batch indices written
 * to `out_ext_str_rows` that contain at least one non-null > 12B heap string.
 */
typedef uint32_t (*YaapCompiledJoinRightGatherFn)(
	const uint8_t *const *right_rows,
	YaapColumnSliceABI *out_cols,
	uint16_t out_row_base,
	uint16_t batch_count,
	uint16_t *out_ext_str_rows);

/* ============================================================================
 * Step 4C: Prefix-Sort & Top-N Register-Direct Big-Endian Encoder & Tiebreak ABI
 * ============================================================================ */

typedef struct YaapPrefixKeyABI {
	uint8_t  col_kind;      /* YaapTdcColKind 0..8 */
	uint8_t  col_flags;     /* Bitmask of YaapTdcGroupColFlags */
	uint8_t  asc;           /* 1 = ASC, 0 = DESC */
	uint8_t  nulls_first;   /* 1 = NULLS FIRST, 0 = NULLS LAST */
	uint8_t  has_null;      /* 1 = emit 1-byte null tag at prefix_offset */
	uint8_t  prefix_offset; /* Byte offset within [0, 24) */
	uint8_t  value_bytes;   /* Value byte count within [0, 24] */
	uint8_t  _pad;
	uint16_t in_col_idx;    /* Index into in_cols[] (TopNFilterEncode) */
	uint16_t null_bit_idx;  /* Column index in TDC row validity bitmap */
	uint32_t row_offset;    /* Byte offset inside TDC row */
} YaapPrefixKeyABI;

typedef struct YaapSortCmpKeyABI {
	uint8_t  col_kind;      /* YaapTdcColKind 0..8 (C-collation for STRING_REF) */
	uint8_t  col_flags;     /* Bitmask of YaapTdcGroupColFlags */
	uint8_t  asc;           /* 1 = ASC, 0 = DESC */
	uint8_t  nulls_first;   /* 1 = NULLS FIRST, 0 = NULLS LAST */
	uint8_t  has_null;      /* 1 = check TDC row validity bitmap */
	uint8_t  _pad;
	uint16_t null_bit_idx;  /* Column index in TDC row validity bitmap */
	uint32_t row_offset;    /* Byte offset inside TDC row */
} YaapSortCmpKeyABI;

typedef struct YaapPrefixSortJitRequest {
	uint32_t                 abi_version;         /* YAAP_JIT_RUNTIME_ABI_VERSION */
	uint8_t                  opt_tier;            /* YaapJitOptTier */
	uint8_t                  n_words;             /* 1, 2, or 3 (PrefixSortEntry<NWords>) */
	uint8_t                  row_has_validity;    /* layout->validity_width > 0 */
	uint8_t                  emit_topn_filter;    /* 1 => compile topn_filter_encode_fn */
	uint8_t                  emit_prefix_encode;  /* 1 => compile prefix_encode_rows_fn */
	uint8_t                  emit_row_cmp;        /* 1 => compile sort_row_cmp_fn */
	uint16_t                 num_in_cols;
	uint32_t                 row_width;
	uint32_t                 row_validity_offset;
	uint16_t                 num_prefix_keys;
	uint16_t                 num_cmp_keys;
	const YaapPrefixKeyABI  *prefix_keys;
	const YaapSortCmpKeyABI *cmp_keys;
} YaapPrefixSortJitRequest;

/*
 * Vectorized Top-N Chunk Screening + 8-Byte Prefix Encoder:
 * Encodes 8-byte big-endian `w0` directly from `in_cols` across `[0..logical_count)`,
 * prunes rows with `w0 > bound_w0`, and writes surviving physical row indices
 * and `w0` prefixes densely into `out_row_indices` and `out_w0`.
 */
typedef uint32_t (*YaapCompiledTopNFilterEncodeFn)(
	const YaapColumnSliceABI *in_cols,
	const uint16_t *sel_in,
	uint16_t logical_count,
	uint64_t bound_w0,
	uint16_t *out_row_indices,
	uint64_t *out_w0);

/*
 * Batch TDC / Raw-Row Prefix Encoder into PrefixSortEntry<1|2|3>:
 * Prefetches 16 rows ahead and packs `n_words` big-endian prefix words plus
 * SortRowRef{0, idx} into `out_entries`. If `indices == NULL`, uses `idx = i`.
 */
typedef void (*YaapCompiledPrefixEncodeRowsFn)(
	const uint8_t *rows_base,
	const char *heap_base,
	const uint32_t *indices,
	uint32_t count,
	void *out_entries);

/*
 * Unrolled Exact Tie-Break Comparator for two TDC / Raw rows:
 * Returns < 0 if lhs < rhs, > 0 if lhs > rhs, 0 if equal.
 */
typedef int32_t (*YaapCompiledSortRowCmpFn)(
	const uint8_t *lhs_row,
	const char *lhs_heap,
	const uint8_t *rhs_row,
	const char *rhs_heap);

#ifdef __cplusplus
}
#endif

#endif /* PG_YAAP_CORE_JIT_ABI_H */
