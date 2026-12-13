#ifndef PG_YAAP_JIT_PROVIDER_H
#define PG_YAAP_JIT_PROVIDER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "jit/yaap_jit_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

#define YAAP_JIT_PROVIDER_ABI_VERSION 5u
#define YAAP_JIT_PROVIDER_INIT_SYMBOL "YaapJitProviderInit"
#ifndef YAAP_JIT_DEFAULT_PROVIDER
#define YAAP_JIT_DEFAULT_PROVIDER "yaap_llvmjit"
#endif

#if defined(_WIN32)
#define YAAP_JIT_EXPORT __declspec(dllexport)
#else
#define YAAP_JIT_EXPORT __attribute__((visibility("default")))
#endif

#ifndef YAAP_JIT_MODE_DEFINED
#define YAAP_JIT_MODE_DEFINED
typedef enum YaapJitMode {
	YAAP_JIT_OFF = 0,
	YAAP_JIT_AUTO = 1,
	YAAP_JIT_REQUIRED = 2
} YaapJitMode;
#endif

/* Must stay 1:1 with yaap::postgres::PgDeformKind. */
typedef enum YaapJitDecodeKind {
	YAAP_JIT_DECODE_INT16 = 0,
	YAAP_JIT_DECODE_INT32 = 1,
	YAAP_JIT_DECODE_INT64 = 2,
	YAAP_JIT_DECODE_DATE32 = 3,
	YAAP_JIT_DECODE_FLOAT8 = 4,
	YAAP_JIT_DECODE_NUMERIC = 5,
	YAAP_JIT_DECODE_NUMERIC128 = 6,
	YAAP_JIT_DECODE_STRING_REF = 7,
	YAAP_JIT_DECODE_NAME = 8,
	YAAP_JIT_DECODE_BPCHAR1 = 9,
	YAAP_JIT_DECODE_BOOL1 = 10,
	YAAP_JIT_DECODE_CHAR1 = 11,
	YAAP_JIT_DECODE_UINT32 = 12,
	YAAP_JIT_DECODE_FLOAT4 = 13,
	YAAP_JIT_DECODE_FIXED_BYTES = 14,
	YAAP_JIT_DECODE_VARLENA_RAW = 15
} YaapJitDecodeKind;

typedef struct YaapJitAttMeta {
	int16_t attlen;
	uint8_t attalignby;
	uint8_t nullable;
	uint8_t attisdropped;
} YaapJitAttMeta;

typedef struct YaapJitTargetMeta {
	int16_t att_index;
	uint16_t dst_col;
	uint8_t decode_kind;
	uint8_t _pad;
	uint16_t fixed_byte_len;
	int32_t numeric_prec;
	int32_t numeric_scale;
} YaapJitTargetMeta;

typedef struct YaapJitLayoutInfo {
	size_t pointer_size;
	uint16_t heap_hdr_ctid_offset;
	uint16_t heap_hdr_infomask2_offset;
	uint16_t heap_hdr_infomask_offset;
	uint16_t heap_hdr_hoff_offset;
	uint16_t heap_hdr_bits_offset;
	uint16_t heap_hasnull_mask;
	uint16_t heap_natts_mask;
	uint16_t validity_all_valid_offset;
	int32_t fast_numeric_scale;
	bool big_endian;
} YaapJitLayoutInfo;

typedef struct YaapJitRuntimeHelpers {
	void (*store_numeric64_fast)(const char *ptr, int64_t *dst);
	void (*store_numeric64_scaled)(const char *ptr,
								   int64_t *dst,
								   int32_t target_prec,
								   int32_t target_scale);
	void (*store_numeric128_scaled)(const char *ptr,
									void *dst,
									int32_t target_scale);
	void (*store_stringref_owned)(const char *ptr, void *dst, void *chunk_ptr);
	void (*store_nameref_owned)(const char *ptr, void *dst, void *chunk_ptr);
	void (*store_fixed_bytes)(const char *ptr,
							  void *dst,
							  void *chunk_ptr,
							  uint32_t len);
	void (*store_bpchar1_uint8)(const char *ptr, uint8_t *dst);
	size_t (*varsize_any)(const void *ptr);
} YaapJitRuntimeHelpers;

typedef struct YaapJitCompileRequest {
	uint32_t abi_version;
	const YaapJitLayoutInfo *layout;
	const YaapJitRuntimeHelpers *helpers;
	const YaapJitAttMeta *atts;
	int32_t natts;
	const YaapJitTargetMeta *targets;
	int32_t ntargets;
	int32_t last_att_index;
	bool want_batch;
	uint8_t opt_tier; /* YaapJitOptTier; default 1 = YAAP_JIT_OPT_LIGHT_O1 */
} YaapJitCompileRequest;

typedef struct YaapJitCompileResult {
	void *context;
	void *scalar_fn;
	void *batch_fn;
	uint64_t compile_ns;
	uint64_t engine_init_ns;
	uint64_t ir_build_ns;
	uint64_t opt_pass_ns;
	uint64_t codegen_link_ns;
} YaapJitCompileResult;

typedef struct YaapPicMicroCompileResult {
	void *context;
	YaapCompiledBatchKernelFn dense_nonnull_fn;
	YaapCompiledBatchKernelFn general_fn;
	uint64_t compile_ns;
	uint64_t engine_init_ns;
	uint64_t ir_build_ns;
	uint64_t opt_pass_ns;
	uint64_t codegen_link_ns;
} YaapPicMicroCompileResult;

typedef struct YaapAggJitCompileResult {
	void *context;
	YaapCompiledAggGatherFn gather_fn;
	YaapCompiledAggBatchPtrsFn batch_ptrs_fn;
	uint64_t compile_ns;
	uint64_t engine_init_ns;
	uint64_t ir_build_ns;
	uint64_t opt_pass_ns;
	uint64_t codegen_link_ns;
} YaapAggJitCompileResult;

typedef struct YaapJoinProbeJitCompileResult {
	void *context;
	YaapCompiledJoinHashBatchFn hash_batch_fn;
	YaapCompiledJoinMatchKeyFn match_key_fn;
	YaapCompiledJoinProbeBatchFn probe_batch_fn;
	uint64_t compile_ns;
	uint64_t engine_init_ns;
	uint64_t ir_build_ns;
	uint64_t opt_pass_ns;
	uint64_t codegen_link_ns;
} YaapJoinProbeJitCompileResult;

typedef struct YaapFusedPreAggCompileResult {
	void *context;
	YaapCompiledFusedPreAggFn dense_nonnull_fn;
	YaapCompiledFusedPreAggFn general_fn;
	uint64_t compile_ns;
	uint64_t engine_init_ns;
	uint64_t ir_build_ns;
	uint64_t opt_pass_ns;
	uint64_t codegen_link_ns;
} YaapFusedPreAggCompileResult;

typedef struct YaapTdcGroupCompileResult {
	void *context;
	YaapCompiledTdcHashBatchFn hash_batch_fn;
	YaapCompiledTdcMatchFn match_fn;
	YaapCompiledTdcScatterInitFn scatter_init_fn;
	uint64_t compile_ns;
	uint64_t engine_init_ns;
	uint64_t ir_build_ns;
	uint64_t opt_pass_ns;
	uint64_t codegen_link_ns;
} YaapTdcGroupCompileResult;

typedef struct YaapJoinRightGatherCompileResult {
	void *context;
	YaapCompiledJoinRightGatherFn gather_fn;
	uint64_t compile_ns;
	uint64_t engine_init_ns;
	uint64_t ir_build_ns;
	uint64_t opt_pass_ns;
	uint64_t codegen_link_ns;
} YaapJoinRightGatherCompileResult;

typedef struct YaapPrefixSortCompileResult {
	void *context;
	YaapCompiledTopNFilterEncodeFn topn_filter_encode_fn;
	YaapCompiledPrefixEncodeRowsFn prefix_encode_rows_fn;
	YaapCompiledSortRowCmpFn sort_row_cmp_fn;
	uint64_t compile_ns;
	uint64_t engine_init_ns;
	uint64_t ir_build_ns;
	uint64_t opt_pass_ns;
	uint64_t codegen_link_ns;
} YaapPrefixSortCompileResult;

typedef enum YaapJitObjKind {
	YAAP_JIT_OBJ_DEFORM       = 1,
	YAAP_JIT_OBJ_MICRO_KERNEL = 2,
	YAAP_JIT_OBJ_AGG          = 3,
	YAAP_JIT_OBJ_JOIN_PROBE   = 4,
	YAAP_JIT_OBJ_FUSED_PREAGG = 5,
	YAAP_JIT_OBJ_TDC_GROUP    = 6,
	YAAP_JIT_OBJ_JOIN_GATHER  = 7,
	YAAP_JIT_OBJ_PREFIX_SORT  = 8
} YaapJitObjKind;

typedef struct YaapJitObjCacheCallbacks {
	void *user_ctx;
	/* Returns 1 on HIT (fills out_bytes/out_len/out_lease), 0 on MISS. */
	int (*lookup)(void *user_ctx,
				  uint64_t key_hash,
				  uint32_t kind_tag,
				  const void **out_bytes,
				  size_t *out_len,
				  void **out_lease);
	/* Publishes newly emitted relocatable PIC object bytes to shared cache. */
	void (*store)(void *user_ctx,
				  uint64_t key_hash,
				  uint32_t kind_tag,
				  const void *bytes,
				  size_t len);
	/* Clears single-flight COMPILING slot if compilation fails. */
	void (*abort_compile)(void *user_ctx,
						  uint64_t key_hash,
						  uint32_t kind_tag);
	/* Releases temporary buffer returned by lookup(). */
	void (*release)(void *user_ctx, void *lease);
} YaapJitObjCacheCallbacks;

typedef struct YaapJitEngineStats {
	uint64_t lljit_init_count;
	uint64_t total_modules_compiled;
	uint64_t live_tracked_modules;
	uint64_t evicted_modules;
	uint64_t object_cache_hits;
	uint64_t object_cache_stores;
} YaapJitEngineStats;

typedef struct YaapJitProviderVTable {
	uint32_t abi_version;
	const char *backend_name;
	bool (*probe_available)(char *err_buf, size_t err_buf_len);
	bool (*compile_deform)(const YaapJitCompileRequest *req,
						   YaapJitCompileResult *out,
						   char *err_buf,
						   size_t err_buf_len);
	void (*release_context)(void *context);
	void (*shutdown)(void);
	/* Phase 0/1: PIC Expression & Filter+Projection micro-kernel */
	bool (*compile_pic_micro_kernel)(const YaapPicMicroProgramRequest *req,
									 YaapPicMicroCompileResult *out,
									 char *err_buf,
									 size_t err_buf_len);
	void (*get_engine_stats)(YaapJitEngineStats *out_stats);
	/* Phase 2: TupleDataLayout-specialized compiled aggregation */
	bool (*compile_agg_kernel)(const YaapAggJitRequest *req,
							   YaapAggJitCompileResult *out,
							   char *err_buf,
							   size_t err_buf_len);
	/* Phase 3: Composite-key & residual-predicate Hash Join Probe */
	bool (*compile_join_probe_kernel)(const YaapJoinProbeJitRequest *req,
									  YaapJoinProbeJitCompileResult *out,
									  char *err_buf,
									  size_t err_buf_len);
	/* Cross-process PIC relocatable object cache hook (optional; NULL disables) */
	void (*set_object_cache_callbacks)(const YaapJitObjCacheCallbacks *cbs);
	/* Step 2: Cross-operator fused [Filter?] -> [Projection?] -> L1 Pre-Agg */
	bool (*compile_fused_preagg_kernel)(const YaapFusedPreAggJitRequest *req,
										YaapFusedPreAggCompileResult *out,
										char *err_buf,
										size_t err_buf_len);
	/* Step 3B: TupleDataLayout multi-column Group Hash / Match / Scatter-Init */
	bool (*compile_tdc_group_kernel)(const YaapTdcGroupJitRequest *req,
									 YaapTdcGroupCompileResult *out,
									 char *err_buf,
									 size_t err_buf_len);
	/* Step 3C: Row-major prefetched Hash Join right-payload batch gather */
	bool (*compile_join_right_gather_kernel)(const YaapJoinRightGatherJitRequest *req,
											 YaapJoinRightGatherCompileResult *out,
											 char *err_buf,
											 size_t err_buf_len);
	/* Step 4C: Prefix-Sort & Top-N register-direct big-endian encoder + tiebreak */
	bool (*compile_prefix_sort_kernel)(const YaapPrefixSortJitRequest *req,
									   YaapPrefixSortCompileResult *out,
									   char *err_buf,
									   size_t err_buf_len);
} YaapJitProviderVTable;

typedef bool (*YaapJitProviderInitFn)(YaapJitProviderVTable *out_vtable,
									  char *err_buf,
									  size_t err_buf_len);

YAAP_JIT_EXPORT bool YaapJitProviderInit(YaapJitProviderVTable *out_vtable,
										 char *err_buf,
										 size_t err_buf_len);

/* Deterministic 64-bit FNV-1a request hashers shared between provider and host */
static inline uint64_t
yaap_jit_fnv1a_bytes(uint64_t h, const void *data, size_t len)
{
	const uint8_t *p = (const uint8_t *) data;
	for (size_t i = 0; i < len; ++i)
	{
		h ^= (uint64_t) p[i];
		h *= 1099511628211ULL;
	}
	return h;
}

static inline uint64_t
yaap_jit_fnv1a_u64(uint64_t h, uint64_t v)
{
	return yaap_jit_fnv1a_bytes(h, &v, sizeof(v));
}

static inline uint64_t
yaap_jit_hash_deform_request(const YaapJitCompileRequest *req)
{
	uint64_t h = 14695981039346656037ULL;
	h = yaap_jit_fnv1a_u64(h, YAAP_JIT_OBJ_DEFORM);
	h = yaap_jit_fnv1a_u64(h, req->abi_version);
	h = yaap_jit_fnv1a_u64(h, req->opt_tier);
	h = yaap_jit_fnv1a_u64(h, req->want_batch ? 1ULL : 0ULL);
	h = yaap_jit_fnv1a_u64(h, (uint64_t) req->natts);
	h = yaap_jit_fnv1a_u64(h, (uint64_t) req->ntargets);
	h = yaap_jit_fnv1a_u64(h, (uint64_t) req->last_att_index);
	if (req->layout != NULL)
	{
		/* Hash explicit logical fields rather than sizeof(*req->layout) so
		 * compiler alignment padding bytes can never perturb key_hash. */
		h = yaap_jit_fnv1a_u64(h, (uint64_t) req->layout->pointer_size);
		h = yaap_jit_fnv1a_u64(h, req->layout->heap_hdr_ctid_offset);
		h = yaap_jit_fnv1a_u64(h, req->layout->heap_hdr_infomask2_offset);
		h = yaap_jit_fnv1a_u64(h, req->layout->heap_hdr_infomask_offset);
		h = yaap_jit_fnv1a_u64(h, req->layout->heap_hdr_hoff_offset);
		h = yaap_jit_fnv1a_u64(h, req->layout->heap_hdr_bits_offset);
		h = yaap_jit_fnv1a_u64(h, req->layout->heap_hasnull_mask);
		h = yaap_jit_fnv1a_u64(h, req->layout->heap_natts_mask);
		h = yaap_jit_fnv1a_u64(h, req->layout->validity_all_valid_offset);
		h = yaap_jit_fnv1a_u64(h, (uint64_t) (uint32_t) req->layout->fast_numeric_scale);
		h = yaap_jit_fnv1a_u64(h, req->layout->big_endian ? 1ULL : 0ULL);
	}
	/* Deform .o is 100% PIC (external symbol relocations resolved per-process
	 * via ORC JITLink), so helper virtual addresses are NOT part of key_hash. */
	if (req->atts != NULL && req->natts > 0)
	{
		for (int32_t i = 0; i < req->natts; ++i)
		{
			const uint64_t packed_att =
				((uint64_t) (uint16_t) req->atts[i].attlen) |
				((uint64_t) req->atts[i].attalignby << 16) |
				((uint64_t) req->atts[i].nullable << 24) |
				((uint64_t) req->atts[i].attisdropped << 32);
			h = yaap_jit_fnv1a_u64(h, packed_att);
		}
	}
	if (req->targets != NULL && req->ntargets > 0)
	{
		for (int32_t i = 0; i < req->ntargets; ++i)
		{
			const uint64_t packed_t0 =
				((uint64_t) (uint16_t) req->targets[i].att_index) |
				((uint64_t) req->targets[i].dst_col << 16) |
				((uint64_t) req->targets[i].decode_kind << 32) |
				((uint64_t) req->targets[i].fixed_byte_len << 40);
			const uint64_t packed_t1 =
				((uint64_t) (uint32_t) req->targets[i].numeric_prec) |
				((uint64_t) (uint32_t) req->targets[i].numeric_scale << 32);
			h = yaap_jit_fnv1a_u64(h, packed_t0);
			h = yaap_jit_fnv1a_u64(h, packed_t1);
		}
	}
	return h == 0 ? 1ULL : h;
}

static inline uint64_t
yaap_jit_hash_micro_request(const YaapPicMicroProgramRequest *req)
{
	uint64_t h = 14695981039346656037ULL;
	h = yaap_jit_fnv1a_u64(h, YAAP_JIT_OBJ_MICRO_KERNEL);
	h = yaap_jit_fnv1a_u64(h, req->abi_version);
	h = yaap_jit_fnv1a_u64(h, req->opt_tier);
	h = yaap_jit_fnv1a_u64(h, req->compact_output);
	h = yaap_jit_fnv1a_u64(h, req->num_regs);
	h = yaap_jit_fnv1a_u64(h, req->num_in_cols);
	h = yaap_jit_fnv1a_u64(h, req->num_out_cols);
	h = yaap_jit_fnv1a_u64(h, req->num_insts);
	if (req->insts != NULL && req->num_insts > 0)
		h = yaap_jit_fnv1a_bytes(h, req->insts, (size_t) req->num_insts * sizeof(*req->insts));
	return h == 0 ? 1ULL : h;
}

static inline uint64_t
yaap_jit_hash_agg_request(const YaapAggJitRequest *req)
{
	uint64_t h = 14695981039346656037ULL;
	h = yaap_jit_fnv1a_u64(h, YAAP_JIT_OBJ_AGG);
	h = yaap_jit_fnv1a_u64(h, req->abi_version);
	h = yaap_jit_fnv1a_u64(h, req->opt_tier);
	h = yaap_jit_fnv1a_u64(h, req->row_width);
	h = yaap_jit_fnv1a_u64(h, req->agg_count);
	h = yaap_jit_fnv1a_u64(h, req->num_in_cols);
	if (req->aggs != NULL && req->agg_count > 0)
		h = yaap_jit_fnv1a_bytes(h, req->aggs, (size_t) req->agg_count * sizeof(*req->aggs));
	return h == 0 ? 1ULL : h;
}

static inline uint64_t
yaap_jit_hash_join_request(const YaapJoinProbeJitRequest *req)
{
	uint64_t h = 14695981039346656037ULL;
	h = yaap_jit_fnv1a_u64(h, YAAP_JIT_OBJ_JOIN_PROBE);
	h = yaap_jit_fnv1a_u64(h, req->abi_version);
	h = yaap_jit_fnv1a_u64(h, req->opt_tier);
	h = yaap_jit_fnv1a_u64(h, req->build_key_has_validity);
	h = yaap_jit_fnv1a_u64(h, req->build_row_has_validity);
	h = yaap_jit_fnv1a_u64(h, req->probe_mode);
	h = yaap_jit_fnv1a_u64(h, req->build_key_validity_offset);
	h = yaap_jit_fnv1a_u64(h, req->build_row_validity_offset);
	h = yaap_jit_fnv1a_u64(h, req->num_keys);
	h = yaap_jit_fnv1a_u64(h, req->num_filters);
	h = yaap_jit_fnv1a_u64(h, req->num_probe_cols);
	if (req->keys != NULL && req->num_keys > 0)
		h = yaap_jit_fnv1a_bytes(h, req->keys, (size_t) req->num_keys * sizeof(*req->keys));
	if (req->filters != NULL && req->num_filters > 0)
		h = yaap_jit_fnv1a_bytes(h, req->filters, (size_t) req->num_filters * sizeof(*req->filters));
	return h == 0 ? 1ULL : h;
}

static inline uint64_t
yaap_jit_hash_fused_preagg_request(const YaapFusedPreAggJitRequest *req)
{
	uint64_t h = 14695981039346656037ULL;
	h = yaap_jit_fnv1a_u64(h, YAAP_JIT_OBJ_FUSED_PREAGG);
	h = yaap_jit_fnv1a_u64(h, req->abi_version);
	h = yaap_jit_fnv1a_u64(h, req->opt_tier);
	h = yaap_jit_fnv1a_u64(h, req->mode);
	h = yaap_jit_fnv1a_u64(h, req->row_has_validity);
	h = yaap_jit_fnv1a_u64(h, req->check_perfect_key_nulls);
	h = yaap_jit_fnv1a_u64(h, req->row_width);
	h = yaap_jit_fnv1a_u64(h, req->row_validity_offset);
	h = yaap_jit_fnv1a_u64(h, req->num_regs);
	h = yaap_jit_fnv1a_u64(h, req->num_in_cols);
	h = yaap_jit_fnv1a_u64(h, req->num_out_cols);
	h = yaap_jit_fnv1a_u64(h, req->num_group_keys);
	h = yaap_jit_fnv1a_u64(h, req->num_aggs);
	h = yaap_jit_fnv1a_u64(h, req->num_insts);
	if (req->insts != NULL && req->num_insts > 0)
		h = yaap_jit_fnv1a_bytes(h, req->insts, (size_t) req->num_insts * sizeof(*req->insts));
	if (req->group_keys != NULL && req->num_group_keys > 0)
		h = yaap_jit_fnv1a_bytes(h, req->group_keys, (size_t) req->num_group_keys * sizeof(*req->group_keys));
	if (req->aggs != NULL && req->num_aggs > 0)
		h = yaap_jit_fnv1a_bytes(h, req->aggs, (size_t) req->num_aggs * sizeof(*req->aggs));
	return h == 0 ? 1ULL : h;
}

static inline uint64_t
yaap_jit_hash_tdc_group_request(const YaapTdcGroupJitRequest *req)
{
	uint64_t h = 14695981039346656037ULL;
	h = yaap_jit_fnv1a_u64(h, YAAP_JIT_OBJ_TDC_GROUP);
	h = yaap_jit_fnv1a_u64(h, req->abi_version);
	h = yaap_jit_fnv1a_u64(h, req->opt_tier);
	h = yaap_jit_fnv1a_u64(h, req->row_has_validity);
	h = yaap_jit_fnv1a_u64(h, req->can_scatter_init);
	h = yaap_jit_fnv1a_u64(h, req->row_width);
	h = yaap_jit_fnv1a_u64(h, req->row_validity_offset);
	h = yaap_jit_fnv1a_u64(h, req->num_cols);
	h = yaap_jit_fnv1a_u64(h, req->num_in_cols);
	h = yaap_jit_fnv1a_u64(h, req->num_agg_inits);
	if (req->cols != NULL && req->num_cols > 0)
		h = yaap_jit_fnv1a_bytes(h, req->cols, (size_t) req->num_cols * sizeof(*req->cols));
	if (req->agg_inits != NULL && req->num_agg_inits > 0)
		h = yaap_jit_fnv1a_bytes(h, req->agg_inits, (size_t) req->num_agg_inits * sizeof(*req->agg_inits));
	return h == 0 ? 1ULL : h;
}

static inline uint64_t
yaap_jit_hash_join_right_gather_request(const YaapJoinRightGatherJitRequest *req)
{
	uint64_t h = 14695981039346656037ULL;
	h = yaap_jit_fnv1a_u64(h, YAAP_JIT_OBJ_JOIN_GATHER);
	h = yaap_jit_fnv1a_u64(h, req->abi_version);
	h = yaap_jit_fnv1a_u64(h, req->opt_tier);
	h = yaap_jit_fnv1a_u64(h, req->num_cols);
	if (req->cols != NULL && req->num_cols > 0)
		h = yaap_jit_fnv1a_bytes(h, req->cols, (size_t) req->num_cols * sizeof(*req->cols));
	return h == 0 ? 1ULL : h;
}

static inline uint64_t
yaap_jit_hash_prefix_sort_request(const YaapPrefixSortJitRequest *req)
{
	uint64_t h = 14695981039346656037ULL;
	h = yaap_jit_fnv1a_u64(h, YAAP_JIT_OBJ_PREFIX_SORT);
	h = yaap_jit_fnv1a_u64(h, req->abi_version);
	h = yaap_jit_fnv1a_u64(h, req->opt_tier);
	h = yaap_jit_fnv1a_u64(h, req->n_words);
	h = yaap_jit_fnv1a_u64(h, req->row_has_validity);
	h = yaap_jit_fnv1a_u64(h, req->emit_topn_filter);
	h = yaap_jit_fnv1a_u64(h, req->emit_prefix_encode);
	h = yaap_jit_fnv1a_u64(h, req->emit_row_cmp);
	h = yaap_jit_fnv1a_u64(h, req->num_in_cols);
	h = yaap_jit_fnv1a_u64(h, req->row_width);
	h = yaap_jit_fnv1a_u64(h, req->row_validity_offset);
	h = yaap_jit_fnv1a_u64(h, req->num_prefix_keys);
	h = yaap_jit_fnv1a_u64(h, req->num_cmp_keys);
	if (req->prefix_keys != NULL && req->num_prefix_keys > 0)
		h = yaap_jit_fnv1a_bytes(h, req->prefix_keys,
								 (size_t) req->num_prefix_keys * sizeof(*req->prefix_keys));
	if (req->cmp_keys != NULL && req->num_cmp_keys > 0)
		h = yaap_jit_fnv1a_bytes(h, req->cmp_keys,
								 (size_t) req->num_cmp_keys * sizeof(*req->cmp_keys));
	return h == 0 ? 1ULL : h;
}

#ifdef __cplusplus
}
#endif

#endif /* PG_YAAP_JIT_PROVIDER_H */
