#ifndef PG_YAAP_JIT_PROVIDER_H
#define PG_YAAP_JIT_PROVIDER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "jit/yaap_jit_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

#define YAAP_JIT_PROVIDER_ABI_VERSION 2u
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
	uint64_t compile_ns;
	uint64_t engine_init_ns;
	uint64_t ir_build_ns;
	uint64_t opt_pass_ns;
	uint64_t codegen_link_ns;
} YaapJoinProbeJitCompileResult;

typedef struct YaapJitEngineStats {
	uint64_t lljit_init_count;
	uint64_t total_modules_compiled;
	uint64_t live_tracked_modules;
	uint64_t evicted_modules;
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
} YaapJitProviderVTable;

typedef bool (*YaapJitProviderInitFn)(YaapJitProviderVTable *out_vtable,
									  char *err_buf,
									  size_t err_buf_len);

YAAP_JIT_EXPORT bool YaapJitProviderInit(YaapJitProviderVTable *out_vtable,
										 char *err_buf,
										 size_t err_buf_len);

#ifdef __cplusplus
}
#endif

#endif /* PG_YAAP_JIT_PROVIDER_H */
