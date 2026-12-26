#ifndef PG_YAAP_JIT_PROVIDER_H
#define PG_YAAP_JIT_PROVIDER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define YAAP_JIT_PROVIDER_ABI_VERSION 4u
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

typedef enum YaapJitOptTier {
	YAAP_JIT_OPT_BASELINE_FAST = 0,
	YAAP_JIT_OPT_LIGHT_O1      = 1,
	YAAP_JIT_OPT_DEFAULT_O2    = 2,
	YAAP_JIT_OPT_AGGRESSIVE_O3 = 3
} YaapJitOptTier;

typedef enum YaapJitObjKindTag {
	YAAP_JIT_OBJ_NONE   = 0u,
	YAAP_JIT_OBJ_DEFORM = 1u
} YaapJitObjKindTag;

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
	uint16_t chunk_slot;
	uint16_t _pad2;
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
	void (*store_numeric64_fast)(const char *ptr,
								 int64_t *dst,
								 void *chunk_ptr,
								 uint16_t chunk_slot);
	void (*store_numeric64_scaled)(const char *ptr,
								   int64_t *dst,
								   int32_t target_prec,
								   int32_t target_scale,
								   void *chunk_ptr,
								   uint16_t chunk_slot);
	void (*store_numeric128_scaled)(const char *ptr,
									void *dst,
									int32_t target_scale,
									void *chunk_ptr,
									uint16_t chunk_slot);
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
	uint8_t opt_tier;
	bool bypass_obj_cache;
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
	bool obj_cache_hit;
} YaapJitCompileResult;

typedef struct YaapJitEngineStats {
	uint64_t lljit_init_count;
	uint64_t total_modules_compiled;
	uint64_t live_tracked_modules;
	uint64_t evicted_modules;
	uint64_t object_cache_hits;
	uint64_t object_cache_stores;
} YaapJitEngineStats;

/*
 * Cross-process Position-Independent Object (.o) Cache Callbacks:
 *   - key_data / key_len: padding-free canonical serialized request descriptor
 *     (including target triple/CPU/features) verified byte-for-byte on lookup
 *     to prevent hash-collision wrong-code execution across schemas.
 *   - lookup: returns true on exact descriptor hit and populates
 *     (*out_bytes, *out_len, *out_lease); on miss, may claim a single-flight
 *     compilation slot in shared memory.
 *   - release: frees any temporary local lease returned by lookup.
 *   - store: publishes canonical key bytes + relocatable PIC object bytes.
 *   - abort_compile: releases any single-flight compilation claim on error.
 */
typedef struct YaapJitObjCacheCallbacks {
	void *user_ctx;
	bool (*lookup)(void *user_ctx,
				   uint64_t key_hash,
				   uint32_t kind_tag,
				   const void *key_data,
				   size_t key_len,
				   const void **out_bytes,
				   size_t *out_len,
				   void **out_lease);
	void (*store)(void *user_ctx,
				  uint64_t key_hash,
				  uint32_t kind_tag,
				  const void *key_data,
				  size_t key_len,
				  const void *bytes,
				  size_t len);
	void (*release)(void *user_ctx, void *lease);
	void (*abort_compile)(void *user_ctx,
						  uint64_t key_hash,
						  uint32_t kind_tag,
						  const void *key_data,
						  size_t key_len);
} YaapJitObjCacheCallbacks;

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
	void (*get_engine_stats)(YaapJitEngineStats *out_stats);
	void (*set_object_cache_callbacks)(const YaapJitObjCacheCallbacks *cbs);
} YaapJitProviderVTable;

typedef bool (*YaapJitProviderInitFn)(YaapJitProviderVTable *out_vtable,
									  char *err_buf,
									  size_t err_buf_len);

YAAP_JIT_EXPORT bool YaapJitProviderInit(YaapJitProviderVTable *out_vtable,
										 char *err_buf,
										 size_t err_buf_len);

/* ---- Deterministic Padding-Immune Request Serialization & Hashing ---- */

static inline uint64_t
yaap_jit_splitmix64(uint64_t x)
{
	x ^= (x >> 30);
	x *= 0xbf58476d1ce4e5b9ULL;
	x ^= (x >> 27);
	x *= 0x94d049bb133111ebULL;
	x ^= (x >> 31);
	return x;
}

static inline uint64_t
yaap_jit_hash_bytes_seeded(const void *data, size_t len, uint64_t seed)
{
	const uint8_t *p = (const uint8_t *) data;
	uint64_t h = 14695981039346656037ULL ^ yaap_jit_splitmix64(seed);
	size_t i = 0;
	while (i + 8u <= len)
	{
		uint64_t w = 0;
		memcpy(&w, p + i, 8u);
		h = yaap_jit_splitmix64(h ^ w);
		i += 8u;
	}
	for (; i < len; ++i)
	{
		h ^= (uint64_t) p[i];
		h *= 1099511628211ULL;
	}
	return yaap_jit_splitmix64(h ^ (uint64_t) len);
}

/*
 * Serializes a YaapJitCompileRequest into a padding-free canonical byte stream.
 * Returns the exact number of bytes required; writes to out_buf only when
 * out_buf != NULL and the required length <= out_cap.
 */
static inline size_t
yaap_jit_serialize_deform_request(const YaapJitCompileRequest *req,
								  uint8_t *out_buf,
								  size_t out_cap)
{
	if (req == NULL)
		return 0u;

	const size_t n_atts = (req->atts != NULL && req->natts > 0) ? (size_t) req->natts : 0u;
	const size_t n_targets = (req->targets != NULL && req->ntargets > 0) ? (size_t) req->ntargets : 0u;
	const size_t layout_bytes = (req->layout != NULL) ? 29u : 0u;
	const size_t total = 19u + layout_bytes + (n_atts * 5u) + (n_targets * 17u);
	if (out_buf == NULL || total > out_cap)
		return total;

	uint8_t *dst = out_buf;
	#define YAAP_JIT_PUT_VAL(val) \
		do { memcpy(dst, &(val), sizeof(val)); dst += sizeof(val); } while (0)

	const uint32_t abi = req->abi_version;
	const uint8_t tier = req->opt_tier;
	const uint8_t batch = req->want_batch ? 1u : 0u;
	const int32_t natts = (int32_t) n_atts;
	const int32_t ntargets = (int32_t) n_targets;
	const int32_t last_att = req->last_att_index;
	const uint8_t has_layout = (req->layout != NULL) ? 1u : 0u;

	YAAP_JIT_PUT_VAL(abi);
	YAAP_JIT_PUT_VAL(tier);
	YAAP_JIT_PUT_VAL(batch);
	YAAP_JIT_PUT_VAL(natts);
	YAAP_JIT_PUT_VAL(ntargets);
	YAAP_JIT_PUT_VAL(last_att);
	YAAP_JIT_PUT_VAL(has_layout);

	if (req->layout != NULL)
	{
		const YaapJitLayoutInfo *l = req->layout;
		const uint64_t ptr_sz = (uint64_t) l->pointer_size;
		const uint8_t be = l->big_endian ? 1u : 0u;
		YAAP_JIT_PUT_VAL(ptr_sz);
		YAAP_JIT_PUT_VAL(l->heap_hdr_ctid_offset);
		YAAP_JIT_PUT_VAL(l->heap_hdr_infomask2_offset);
		YAAP_JIT_PUT_VAL(l->heap_hdr_infomask_offset);
		YAAP_JIT_PUT_VAL(l->heap_hdr_hoff_offset);
		YAAP_JIT_PUT_VAL(l->heap_hdr_bits_offset);
		YAAP_JIT_PUT_VAL(l->heap_hasnull_mask);
		YAAP_JIT_PUT_VAL(l->heap_natts_mask);
		YAAP_JIT_PUT_VAL(l->validity_all_valid_offset);
		YAAP_JIT_PUT_VAL(l->fast_numeric_scale);
		YAAP_JIT_PUT_VAL(be);
	}

	for (size_t i = 0; i < n_atts; ++i)
	{
		const YaapJitAttMeta *a = &req->atts[i];
		const uint8_t nullable = a->nullable ? 1u : 0u;
		const uint8_t dropped = a->attisdropped ? 1u : 0u;
		YAAP_JIT_PUT_VAL(a->attlen);
		YAAP_JIT_PUT_VAL(a->attalignby);
		YAAP_JIT_PUT_VAL(nullable);
		YAAP_JIT_PUT_VAL(dropped);
	}

	for (size_t i = 0; i < n_targets; ++i)
	{
		const YaapJitTargetMeta *t = &req->targets[i];
		YAAP_JIT_PUT_VAL(t->att_index);
		YAAP_JIT_PUT_VAL(t->dst_col);
		YAAP_JIT_PUT_VAL(t->decode_kind);
		YAAP_JIT_PUT_VAL(t->fixed_byte_len);
		YAAP_JIT_PUT_VAL(t->numeric_prec);
		YAAP_JIT_PUT_VAL(t->numeric_scale);
		YAAP_JIT_PUT_VAL(t->chunk_slot);
	}

	#undef YAAP_JIT_PUT_VAL
	return (size_t) (dst - out_buf);
}

static inline uint64_t
yaap_jit_hash_deform_request(const YaapJitCompileRequest *req)
{
	uint8_t stack_buf[512];
	const size_t need = yaap_jit_serialize_deform_request(req, stack_buf, sizeof(stack_buf));
	if (need == 0u)
		return 14695981039346656037ULL;
	if (need <= sizeof(stack_buf))
		return yaap_jit_hash_bytes_seeded(stack_buf, need, 0x594141504A495433ULL);

	/* Fallback incremental SplitMix64 hash when schema exceeds 512B stack buffer */
	uint64_t h = yaap_jit_splitmix64(0x594141504A495433ULL ^ (uint64_t) need);
	h = yaap_jit_splitmix64(h ^ req->abi_version);
	h = yaap_jit_splitmix64(h ^ ((uint64_t) req->opt_tier | ((uint64_t) (req->want_batch ? 1u : 0u) << 8)));
	h = yaap_jit_splitmix64(h ^ (uint64_t) (uint32_t) req->natts);
	h = yaap_jit_splitmix64(h ^ (uint64_t) (uint32_t) req->ntargets);
	h = yaap_jit_splitmix64(h ^ (uint64_t) (uint32_t) req->last_att_index);
	if (req->layout != NULL)
	{
		const YaapJitLayoutInfo *l = req->layout;
		h = yaap_jit_splitmix64(h ^ (uint64_t) l->pointer_size);
		h = yaap_jit_splitmix64(h ^ ((uint64_t) l->heap_hdr_ctid_offset |
									 ((uint64_t) l->heap_hdr_infomask2_offset << 16) |
									 ((uint64_t) l->heap_hdr_infomask_offset << 32) |
									 ((uint64_t) l->heap_hdr_hoff_offset << 48)));
		h = yaap_jit_splitmix64(h ^ ((uint64_t) l->heap_hdr_bits_offset |
									 ((uint64_t) l->heap_hasnull_mask << 16) |
									 ((uint64_t) l->heap_natts_mask << 32) |
									 ((uint64_t) l->validity_all_valid_offset << 48)));
		h = yaap_jit_splitmix64(h ^ ((uint64_t) (uint32_t) l->fast_numeric_scale |
									 ((uint64_t) (l->big_endian ? 1u : 0u) << 32)));
	}
	if (req->atts != NULL && req->natts > 0)
	{
		for (int32_t i = 0; i < req->natts; ++i)
		{
			const YaapJitAttMeta *a = &req->atts[i];
			const uint64_t packed =
				((uint64_t) (uint16_t) a->attlen) |
				((uint64_t) a->attalignby << 16) |
				((uint64_t) (a->nullable ? 1u : 0u) << 24) |
				((uint64_t) (a->attisdropped ? 1u : 0u) << 32);
			h = yaap_jit_splitmix64(h ^ packed);
		}
	}
	if (req->targets != NULL && req->ntargets > 0)
	{
		for (int32_t i = 0; i < req->ntargets; ++i)
		{
			const YaapJitTargetMeta *t = &req->targets[i];
			const uint64_t packed =
				((uint64_t) (uint16_t) t->att_index) |
				((uint64_t) t->dst_col << 16) |
				((uint64_t) t->decode_kind << 32) |
				((uint64_t) t->fixed_byte_len << 40);
			h = yaap_jit_splitmix64(h ^ packed);
			h = yaap_jit_splitmix64(h ^ (((uint64_t) (uint32_t) t->numeric_prec) |
										 ((uint64_t) (uint32_t) t->numeric_scale << 32)));
			h = yaap_jit_splitmix64(h ^ (uint64_t) t->chunk_slot);
		}
	}
	return h;
}

#ifdef __cplusplus
}
#endif

#endif /* PG_YAAP_JIT_PROVIDER_H */
