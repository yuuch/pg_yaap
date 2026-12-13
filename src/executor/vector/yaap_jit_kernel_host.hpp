#pragma once

/*
 * Process-wide JIT kernel host cache & adaptive compilation gate for
 * Phases 1, 2, 3, and 4 (strictly inside src/executor/vector/).
 */

#include "jit/yaap_jit_abi.h"
#include "vector/yaap_jit_provider.h"

#include <cstdint>

namespace pg_yaap {

/* Adaptive chunk threshold: first 4 chunks (8,192 rows) run on the C++
 * vectorized interpreter with 0 ms JIT compile overhead under pg_yaap.jit=auto. */
static constexpr uint32_t kAdaptiveJitChunkThreshold = 4u;

/* Returns true if JIT should compile on this chunk under current pg_yaap.jit GUC. */
bool pg_yaap_jit_should_compile_adaptive(uint32_t observed_chunks) noexcept;

/* Returns true if pg_yaap.jit != off. */
bool pg_yaap_jit_is_enabled() noexcept;

/* Shared provider vtable accessor (implemented in deform_jit_host.cpp). */
const YaapJitProviderVTable *pg_yaap_get_loaded_jit_provider() noexcept;

/* Non-loading fast check: true iff yaap_llvmjit provider is already dlopen'd in this process. */
bool pg_yaap_is_jit_provider_loaded() noexcept;

/* Phase 1: Lookup or compile a PIC Expression / Fused Filter+Projection kernel. */
bool pg_yaap_get_or_compile_micro_kernel(
	const YaapPicMicroProgramRequest *req,
	uint64_t structural_hash,
	bool cache_only,
	YaapCompiledBatchKernelFn *out_dense_fn,
	YaapCompiledBatchKernelFn *out_general_fn,
	uint64_t *out_compile_ns = nullptr);

/* Phase 2: Lookup or compile a TupleDataLayout-specialized aggregation kernel. */
bool pg_yaap_get_or_compile_agg_kernel(
	const YaapAggJitRequest *req,
	bool cache_only,
	YaapCompiledAggGatherFn *out_gather_fn,
	YaapCompiledAggBatchPtrsFn *out_batch_fn,
	uint64_t *out_compile_ns = nullptr);

/* Phase 3: Lookup or compile a composite-key / residual-filter Hash Join Probe kernel. */
bool pg_yaap_get_or_compile_join_probe_kernel(
	const YaapJoinProbeJitRequest *req,
	bool cache_only,
	YaapCompiledJoinHashBatchFn *out_hash_fn,
	YaapCompiledJoinMatchKeyFn *out_match_fn,
	uint64_t *out_compile_ns = nullptr,
	YaapCompiledJoinProbeBatchFn *out_probe_batch_fn = nullptr);

/* Step 2: Lookup or compile a cross-operator fused [Filter?] -> [Proj?] -> L1 Pre-Agg kernel. */
bool pg_yaap_get_or_compile_fused_preagg_kernel(
	const YaapFusedPreAggJitRequest *req,
	bool cache_only,
	YaapCompiledFusedPreAggFn *out_dense_fn,
	YaapCompiledFusedPreAggFn *out_general_fn,
	uint64_t *out_compile_ns = nullptr);

/* Step 3B: Lookup or compile a TupleDataLayout multi-column Group Hash / Match / Scatter-Init kernel. */
bool pg_yaap_get_or_compile_tdc_group_kernel(
	const YaapTdcGroupJitRequest *req,
	bool cache_only,
	YaapCompiledTdcHashBatchFn *out_hash_batch_fn,
	YaapCompiledTdcMatchFn *out_match_fn,
	YaapCompiledTdcScatterInitFn *out_scatter_init_fn,
	uint64_t *out_compile_ns = nullptr);

/* Step 3C: Lookup or compile a row-major prefetched Hash Join right-payload batch gather kernel. */
bool pg_yaap_get_or_compile_join_right_gather_kernel(
	const YaapJoinRightGatherJitRequest *req,
	bool cache_only,
	YaapCompiledJoinRightGatherFn *out_gather_fn,
	uint64_t *out_compile_ns = nullptr);

/* Step 4C: Lookup or compile a Prefix-Sort / Top-N encoder + tie-break kernel. */
bool pg_yaap_get_or_compile_prefix_sort_kernel(
	const YaapPrefixSortJitRequest *req,
	bool cache_only,
	YaapCompiledTopNFilterEncodeFn *out_topn_filter_fn,
	YaapCompiledPrefixEncodeRowsFn *out_prefix_encode_fn,
	YaapCompiledSortRowCmpFn *out_sort_row_cmp_fn,
	uint64_t *out_compile_ns = nullptr);

/* Evicts all Phase 1-3 cached ResourceTracker contexts (called on provider unload/exit). */
void pg_yaap_clear_compiled_kernel_caches() noexcept;

/* Trims per-family LRU kernel caches back down to kMaxKernelCacheEntries (256)
 * strictly at query boundaries when no operator holds active raw function pointers,
 * bumping pg_yaap_jit_kernel_cache_epoch() iff any cached kernel was evicted. */
void pg_yaap_trim_compiled_kernel_caches() noexcept;

/* Monotonic epoch bumped whenever compiled kernel caches are cleared or LRU-trimmed. */
uint64_t pg_yaap_jit_kernel_cache_epoch() noexcept;

}  // namespace pg_yaap
