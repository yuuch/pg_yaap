#include "vector/yaap_jit_kernel_host.hpp"
#include "vector/yaap_jit_shm_cache.hpp"
#include "postgres/compat/pg_yaap_guc.h"

extern "C" {
#include "postgres.h"
#include "miscadmin.h"
#include "utils/elog.h"
}

#include <algorithm>
#include <cstring>
#include <vector>

namespace pg_yaap {

namespace {

static constexpr size_t kMaxKernelCacheEntries = 256;

struct MicroCacheKey {
	uint64_t structural_hash = 0;
	uint8_t  opt_tier = 0;
	bool     compact_output = false;
	uint16_t num_regs = 0;
	uint16_t num_in_cols = 0;
	uint16_t num_out_cols = 0;
	std::vector<YaapMicroInstABI> insts;

	bool operator==(const MicroCacheKey &o) const noexcept
	{
		if (structural_hash != o.structural_hash ||
			opt_tier != o.opt_tier ||
			compact_output != o.compact_output ||
			num_regs != o.num_regs ||
			num_in_cols != o.num_in_cols ||
			num_out_cols != o.num_out_cols ||
			insts.size() != o.insts.size())
			return false;
		return insts.empty() ||
			   std::memcmp(insts.data(), o.insts.data(),
						   insts.size() * sizeof(YaapMicroInstABI)) == 0;
	}
};

struct MicroCacheEntry {
	MicroCacheKey key;
	void *context = nullptr;
	YaapCompiledBatchKernelFn dense_fn = nullptr;
	YaapCompiledBatchKernelFn general_fn = nullptr;
	uint64_t last_use_tick = 0;
};

struct AggCacheKey {
	uint8_t  opt_tier = 0;
	uint32_t row_width = 0;
	uint16_t num_in_cols = 0;
	std::vector<YaapAggJitDescABI> aggs;

	bool operator==(const AggCacheKey &o) const noexcept
	{
		if (opt_tier != o.opt_tier ||
			row_width != o.row_width ||
			num_in_cols != o.num_in_cols ||
			aggs.size() != o.aggs.size())
			return false;
		return aggs.empty() ||
			   std::memcmp(aggs.data(), o.aggs.data(),
						   aggs.size() * sizeof(YaapAggJitDescABI)) == 0;
	}
};

struct AggCacheEntry {
	AggCacheKey key;
	void *context = nullptr;
	YaapCompiledAggGatherFn gather_fn = nullptr;
	YaapCompiledAggBatchPtrsFn batch_fn = nullptr;
	uint64_t last_use_tick = 0;
};

struct JoinCacheKey {
	uint8_t  opt_tier = 0;
	uint8_t  build_key_has_validity = 0;
	uint8_t  build_row_has_validity = 0;
	uint8_t  probe_mode = 0;
	uint32_t build_key_validity_offset = 0;
	uint32_t build_row_validity_offset = 0;
	uint16_t num_probe_cols = 0;
	std::vector<YaapJoinKeyColABI> keys;
	std::vector<YaapJoinResidualFilterABI> filters;

	bool operator==(const JoinCacheKey &o) const noexcept
	{
		if (opt_tier != o.opt_tier ||
			build_key_has_validity != o.build_key_has_validity ||
			build_row_has_validity != o.build_row_has_validity ||
			probe_mode != o.probe_mode ||
			build_key_validity_offset != o.build_key_validity_offset ||
			build_row_validity_offset != o.build_row_validity_offset ||
			num_probe_cols != o.num_probe_cols ||
			keys.size() != o.keys.size() ||
			filters.size() != o.filters.size())
			return false;
		if (!keys.empty() &&
			std::memcmp(keys.data(), o.keys.data(), keys.size() * sizeof(YaapJoinKeyColABI)) != 0)
			return false;
		if (!filters.empty() &&
			std::memcmp(filters.data(), o.filters.data(),
						filters.size() * sizeof(YaapJoinResidualFilterABI)) != 0)
			return false;
		return true;
	}
};

struct JoinCacheEntry {
	JoinCacheKey key;
	void *context = nullptr;
	YaapCompiledJoinHashBatchFn hash_fn = nullptr;
	YaapCompiledJoinMatchKeyFn match_fn = nullptr;
	YaapCompiledJoinProbeBatchFn probe_batch_fn = nullptr;
	uint64_t last_use_tick = 0;
};

struct FusedPreAggCacheKey {
	uint64_t key_hash = 0;
	uint8_t  opt_tier = 0;
	uint8_t  mode = 0;
	uint8_t  row_has_validity = 0;
	uint8_t  check_perfect_key_nulls = 0;
	uint32_t row_width = 0;
	uint32_t row_validity_offset = 0;
	uint16_t num_regs = 0;
	uint16_t num_in_cols = 0;
	uint16_t num_out_cols = 0;
	std::vector<YaapMicroInstABI> insts;
	std::vector<YaapFusedGroupKeyABI> group_keys;
	std::vector<YaapFusedAggSlotABI> aggs;
};

struct FusedPreAggCacheEntry {
	FusedPreAggCacheKey key;
	void *context = nullptr;
	YaapCompiledFusedPreAggFn dense_fn = nullptr;
	YaapCompiledFusedPreAggFn general_fn = nullptr;
	uint64_t last_use_tick = 0;
};

struct TdcGroupCacheKey {
	uint64_t key_hash = 0;
	uint8_t  opt_tier = 0;
	uint8_t  row_has_validity = 0;
	uint8_t  can_scatter_init = 0;
	uint32_t row_width = 0;
	uint32_t row_validity_offset = 0;
	uint16_t num_in_cols = 0;
	std::vector<YaapTdcGroupColABI> cols;
	std::vector<YaapTdcAggInitABI> agg_inits;
};

struct TdcGroupCacheEntry {
	TdcGroupCacheKey key;
	void *context = nullptr;
	YaapCompiledTdcHashBatchFn hash_batch_fn = nullptr;
	YaapCompiledTdcMatchFn match_fn = nullptr;
	YaapCompiledTdcScatterInitFn scatter_init_fn = nullptr;
	uint64_t last_use_tick = 0;
};

struct JoinGatherCacheKey {
	uint64_t key_hash = 0;
	uint8_t  opt_tier = 0;
	std::vector<YaapJoinRightGatherColABI> cols;
};

struct JoinGatherCacheEntry {
	JoinGatherCacheKey key;
	void *context = nullptr;
	YaapCompiledJoinRightGatherFn gather_fn = nullptr;
	uint64_t last_use_tick = 0;
};

struct PrefixSortCacheKey {
	uint64_t key_hash = 0;
	uint8_t  opt_tier = 0;
	uint8_t  n_words = 0;
	uint8_t  row_has_validity = 0;
	uint8_t  emit_topn_filter = 0;
	uint8_t  emit_prefix_encode = 0;
	uint8_t  emit_row_cmp = 0;
	uint16_t num_in_cols = 0;
	uint32_t row_width = 0;
	uint32_t row_validity_offset = 0;
	std::vector<YaapPrefixKeyABI> prefix_keys;
	std::vector<YaapSortCmpKeyABI> cmp_keys;
};

struct PrefixSortCacheEntry {
	PrefixSortCacheKey key;
	void *context = nullptr;
	YaapCompiledTopNFilterEncodeFn topn_filter_fn = nullptr;
	YaapCompiledPrefixEncodeRowsFn prefix_encode_fn = nullptr;
	YaapCompiledSortRowCmpFn sort_row_cmp_fn = nullptr;
	uint64_t last_use_tick = 0;
};

static std::vector<MicroCacheEntry>       g_micro_cache;
static std::vector<AggCacheEntry>         g_agg_cache;
static std::vector<JoinCacheEntry>        g_join_cache;
static std::vector<FusedPreAggCacheEntry> g_fused_preagg_cache;
static std::vector<TdcGroupCacheEntry>    g_tdc_group_cache;
static std::vector<JoinGatherCacheEntry>  g_join_gather_cache;
static std::vector<PrefixSortCacheEntry>  g_prefix_sort_cache;
static uint64_t g_kernel_cache_tick = 0;
static uint64_t g_kernel_cache_epoch = 1;

template <typename EntryT>
static bool
TrimCacheToLimitAtQueryEnd(std::vector<EntryT> &cache, const YaapJitProviderVTable *vt) noexcept
{
	if (cache.size() <= kMaxKernelCacheEntries)
		return false;
	std::sort(cache.begin(), cache.end(),
		[](const EntryT &a, const EntryT &b) { return a.last_use_tick > b.last_use_tick; });
	while (cache.size() > kMaxKernelCacheEntries)
	{
		if (cache.back().context != nullptr && vt != nullptr && vt->release_context != nullptr)
			vt->release_context(cache.back().context);
		cache.pop_back();
	}
	return true;
}

template <typename EntryT>
static void
EvictLruIfFull(std::vector<EntryT> & /*cache*/, const YaapJitProviderVTable * /*vt*/) noexcept
{
	/* Never unmap executable ORC ResourceTrackers mid-query while active
	 * operators or static Local*JitSlot caches hold raw function pointers.
	 * Excess entries are trimmed back to kMaxKernelCacheEntries at query end
	 * via pg_yaap_trim_compiled_kernel_caches(). */
}

}  // namespace

bool
pg_yaap_jit_is_enabled() noexcept
{
	return pg_yaap_jit_mode != YAAP_JIT_OFF;
}

bool
pg_yaap_jit_should_compile_adaptive(uint32_t observed_chunks) noexcept
{
	if (pg_yaap_jit_mode == YAAP_JIT_OFF)
		return false;
	if (pg_yaap_jit_mode == YAAP_JIT_REQUIRED)
		return true;
	return observed_chunks >= kAdaptiveJitChunkThreshold;
}

bool
pg_yaap_get_or_compile_micro_kernel(
	const YaapPicMicroProgramRequest *req,
	uint64_t structural_hash,
	bool cache_only,
	YaapCompiledBatchKernelFn *out_dense_fn,
	YaapCompiledBatchKernelFn *out_general_fn,
	uint64_t *out_compile_ns)
{
	if (out_dense_fn != nullptr) *out_dense_fn = nullptr;
	if (out_general_fn != nullptr) *out_general_fn = nullptr;
	if (out_compile_ns != nullptr) *out_compile_ns = 0;
	if (req == nullptr || req->insts == nullptr || req->num_insts == 0)
		return false;

	/* Zero-allocation cache hit fast path */
	for (auto &e : g_micro_cache)
	{
		if (e.key.structural_hash == structural_hash &&
			e.key.opt_tier == req->opt_tier &&
			e.key.compact_output == req->compact_output &&
			e.key.num_regs == req->num_regs &&
			e.key.num_in_cols == req->num_in_cols &&
			e.key.num_out_cols == req->num_out_cols &&
			e.key.insts.size() == req->num_insts &&
			std::memcmp(e.key.insts.data(), req->insts,
						req->num_insts * sizeof(YaapMicroInstABI)) == 0)
		{
			e.last_use_tick = ++g_kernel_cache_tick;
			if (out_dense_fn != nullptr) *out_dense_fn = e.dense_fn;
			if (out_general_fn != nullptr) *out_general_fn = e.general_fn;
			return true;
		}
	}
	if (cache_only &&
	    (!pg_yaap_is_jit_provider_loaded() ||
	     !pg_yaap_jit_shm_cache_has_ready(yaap_jit_hash_micro_request(req), YAAP_JIT_OBJ_MICRO_KERNEL)))
		return false;

	MicroCacheKey key;
	key.structural_hash = structural_hash;
	key.opt_tier = req->opt_tier;
	key.compact_output = req->compact_output;
	key.num_regs = req->num_regs;
	key.num_in_cols = req->num_in_cols;
	key.num_out_cols = req->num_out_cols;
	key.insts.assign(req->insts, req->insts + req->num_insts);

	const YaapJitProviderVTable *vt = pg_yaap_get_loaded_jit_provider();
	if (vt == nullptr || vt->compile_pic_micro_kernel == nullptr)
		return false;

	YaapPicMicroCompileResult res{};
	char err_buf[256] = {0};
	if (!vt->compile_pic_micro_kernel(req, &res, err_buf, sizeof(err_buf)) ||
		res.dense_nonnull_fn == nullptr || res.general_fn == nullptr)
	{
		if (res.context != nullptr && vt->release_context != nullptr)
			vt->release_context(res.context);
		return false;
	}

	EvictLruIfFull(g_micro_cache, vt);
	g_micro_cache.push_back(MicroCacheEntry{
		std::move(key),
		res.context,
		res.dense_nonnull_fn,
		res.general_fn,
		++g_kernel_cache_tick
	});
	if (out_dense_fn != nullptr) *out_dense_fn = res.dense_nonnull_fn;
	if (out_general_fn != nullptr) *out_general_fn = res.general_fn;
	if (out_compile_ns != nullptr) *out_compile_ns = res.compile_ns;

	if (pg_yaap_trace_hooks)
		elog(LOG, "pg_yaap: expr/micro JIT compiled pid=%d insts=%u compile_ms=%.3f",
			 MyProcPid, req->num_insts, static_cast<double>(res.compile_ns) / 1e6);
	return true;
}

bool
pg_yaap_get_or_compile_agg_kernel(
	const YaapAggJitRequest *req,
	bool cache_only,
	YaapCompiledAggGatherFn *out_gather_fn,
	YaapCompiledAggBatchPtrsFn *out_batch_fn,
	uint64_t *out_compile_ns)
{
	if (out_gather_fn != nullptr) *out_gather_fn = nullptr;
	if (out_batch_fn != nullptr) *out_batch_fn = nullptr;
	if (out_compile_ns != nullptr) *out_compile_ns = 0;
	if (req == nullptr || req->aggs == nullptr || req->agg_count == 0)
		return false;

	/* Zero-allocation cache hit fast path */
	for (auto &e : g_agg_cache)
	{
		if (e.key.opt_tier == req->opt_tier &&
			e.key.row_width == req->row_width &&
			e.key.num_in_cols == req->num_in_cols &&
			e.key.aggs.size() == req->agg_count &&
			std::memcmp(e.key.aggs.data(), req->aggs,
						req->agg_count * sizeof(YaapAggJitDescABI)) == 0)
		{
			e.last_use_tick = ++g_kernel_cache_tick;
			if (out_gather_fn != nullptr) *out_gather_fn = e.gather_fn;
			if (out_batch_fn != nullptr) *out_batch_fn = e.batch_fn;
			return true;
		}
	}
	if (cache_only &&
	    (!pg_yaap_is_jit_provider_loaded() ||
	     !pg_yaap_jit_shm_cache_has_ready(yaap_jit_hash_agg_request(req), YAAP_JIT_OBJ_AGG)))
		return false;

	AggCacheKey key;
	key.opt_tier = req->opt_tier;
	key.row_width = req->row_width;
	key.num_in_cols = req->num_in_cols;
	key.aggs.assign(req->aggs, req->aggs + req->agg_count);

	const YaapJitProviderVTable *vt = pg_yaap_get_loaded_jit_provider();
	if (vt == nullptr || vt->compile_agg_kernel == nullptr)
		return false;

	YaapAggJitCompileResult res{};
	char err_buf[256] = {0};
	if (!vt->compile_agg_kernel(req, &res, err_buf, sizeof(err_buf)) ||
		res.gather_fn == nullptr || res.batch_ptrs_fn == nullptr)
	{
		if (res.context != nullptr && vt->release_context != nullptr)
			vt->release_context(res.context);
		return false;
	}

	EvictLruIfFull(g_agg_cache, vt);
	g_agg_cache.push_back(AggCacheEntry{
		std::move(key),
		res.context,
		res.gather_fn,
		res.batch_ptrs_fn,
		++g_kernel_cache_tick
	});
	if (out_gather_fn != nullptr) *out_gather_fn = res.gather_fn;
	if (out_batch_fn != nullptr) *out_batch_fn = res.batch_ptrs_fn;
	if (out_compile_ns != nullptr) *out_compile_ns = res.compile_ns;

	if (pg_yaap_trace_hooks)
		elog(LOG, "pg_yaap: agg JIT compiled pid=%d aggs=%u compile_ms=%.3f",
			 MyProcPid, req->agg_count, static_cast<double>(res.compile_ns) / 1e6);
	return true;
}

bool
pg_yaap_get_or_compile_join_probe_kernel(
	const YaapJoinProbeJitRequest *req,
	bool cache_only,
	YaapCompiledJoinHashBatchFn *out_hash_fn,
	YaapCompiledJoinMatchKeyFn *out_match_fn,
	uint64_t *out_compile_ns,
	YaapCompiledJoinProbeBatchFn *out_probe_batch_fn)
{
	if (out_hash_fn != nullptr) *out_hash_fn = nullptr;
	if (out_match_fn != nullptr) *out_match_fn = nullptr;
	if (out_compile_ns != nullptr) *out_compile_ns = 0;
	if (out_probe_batch_fn != nullptr) *out_probe_batch_fn = nullptr;
	if (req == nullptr || req->keys == nullptr || req->num_keys == 0)
		return false;

	/* Zero-allocation cache hit fast path */
	const size_t n_flt = (req->filters != nullptr) ? req->num_filters : 0u;
	for (auto &e : g_join_cache)
	{
		if (e.key.opt_tier == req->opt_tier &&
			e.key.build_key_has_validity == req->build_key_has_validity &&
			e.key.build_row_has_validity == req->build_row_has_validity &&
			e.key.probe_mode == req->probe_mode &&
			e.key.build_key_validity_offset == req->build_key_validity_offset &&
			e.key.build_row_validity_offset == req->build_row_validity_offset &&
			e.key.num_probe_cols == req->num_probe_cols &&
			e.key.keys.size() == req->num_keys &&
			e.key.filters.size() == n_flt &&
			std::memcmp(e.key.keys.data(), req->keys,
						req->num_keys * sizeof(YaapJoinKeyColABI)) == 0 &&
			(n_flt == 0 ||
			 std::memcmp(e.key.filters.data(), req->filters,
						 n_flt * sizeof(YaapJoinResidualFilterABI)) == 0))
		{
			e.last_use_tick = ++g_kernel_cache_tick;
			if (out_hash_fn != nullptr) *out_hash_fn = e.hash_fn;
			if (out_match_fn != nullptr) *out_match_fn = e.match_fn;
			if (out_probe_batch_fn != nullptr) *out_probe_batch_fn = e.probe_batch_fn;
			return true;
		}
	}
	if (cache_only &&
	    (!pg_yaap_is_jit_provider_loaded() ||
	     !pg_yaap_jit_shm_cache_has_ready(yaap_jit_hash_join_request(req), YAAP_JIT_OBJ_JOIN_PROBE)))
		return false;

	JoinCacheKey key;
	key.opt_tier = req->opt_tier;
	key.build_key_has_validity = req->build_key_has_validity;
	key.build_row_has_validity = req->build_row_has_validity;
	key.probe_mode = req->probe_mode;
	key.build_key_validity_offset = req->build_key_validity_offset;
	key.build_row_validity_offset = req->build_row_validity_offset;
	key.num_probe_cols = req->num_probe_cols;
	key.keys.assign(req->keys, req->keys + req->num_keys);
	if (req->filters != nullptr && req->num_filters > 0)
		key.filters.assign(req->filters, req->filters + req->num_filters);

	const YaapJitProviderVTable *vt = pg_yaap_get_loaded_jit_provider();
	if (vt == nullptr || vt->compile_join_probe_kernel == nullptr)
		return false;

	YaapJoinProbeJitCompileResult res{};
	char err_buf[256] = {0};
	if (!vt->compile_join_probe_kernel(req, &res, err_buf, sizeof(err_buf)) ||
		res.hash_batch_fn == nullptr || res.match_key_fn == nullptr)
	{
		if (res.context != nullptr && vt->release_context != nullptr)
			vt->release_context(res.context);
		return false;
	}

	EvictLruIfFull(g_join_cache, vt);
	g_join_cache.push_back(JoinCacheEntry{
		std::move(key),
		res.context,
		res.hash_batch_fn,
		res.match_key_fn,
		res.probe_batch_fn,
		++g_kernel_cache_tick
	});
	if (out_hash_fn != nullptr) *out_hash_fn = res.hash_batch_fn;
	if (out_match_fn != nullptr) *out_match_fn = res.match_key_fn;
	if (out_probe_batch_fn != nullptr) *out_probe_batch_fn = res.probe_batch_fn;
	if (out_compile_ns != nullptr) *out_compile_ns = res.compile_ns;

	if (pg_yaap_trace_hooks)
		elog(LOG, "pg_yaap: join probe JIT compiled pid=%d keys=%u filters=%u compile_ms=%.3f",
			 MyProcPid, req->num_keys, req->num_filters,
			 static_cast<double>(res.compile_ns) / 1e6);
	return true;
}

bool
pg_yaap_get_or_compile_fused_preagg_kernel(
	const YaapFusedPreAggJitRequest *req,
	bool cache_only,
	YaapCompiledFusedPreAggFn *out_dense_fn,
	YaapCompiledFusedPreAggFn *out_general_fn,
	uint64_t *out_compile_ns)
{
	if (out_dense_fn != nullptr) *out_dense_fn = nullptr;
	if (out_general_fn != nullptr) *out_general_fn = nullptr;
	if (out_compile_ns != nullptr) *out_compile_ns = 0;
	if (req == nullptr || req->aggs == nullptr || req->num_aggs == 0)
		return false;

	const uint64_t kh = yaap_jit_hash_fused_preagg_request(req);
	const size_t n_inst = (req->insts != nullptr) ? req->num_insts : 0u;
	const size_t n_gk = (req->group_keys != nullptr) ? req->num_group_keys : 0u;
	for (auto &e : g_fused_preagg_cache)
	{
		if (e.key.key_hash == kh &&
			e.key.opt_tier == req->opt_tier &&
			e.key.mode == req->mode &&
			e.key.row_has_validity == req->row_has_validity &&
			e.key.check_perfect_key_nulls == req->check_perfect_key_nulls &&
			e.key.row_width == req->row_width &&
			e.key.row_validity_offset == req->row_validity_offset &&
			e.key.num_regs == req->num_regs &&
			e.key.num_in_cols == req->num_in_cols &&
			e.key.num_out_cols == req->num_out_cols &&
			e.key.insts.size() == n_inst &&
			e.key.group_keys.size() == n_gk &&
			e.key.aggs.size() == req->num_aggs &&
			(n_inst == 0 ||
			 std::memcmp(e.key.insts.data(), req->insts, n_inst * sizeof(YaapMicroInstABI)) == 0) &&
			(n_gk == 0 ||
			 std::memcmp(e.key.group_keys.data(), req->group_keys, n_gk * sizeof(YaapFusedGroupKeyABI)) == 0) &&
			std::memcmp(e.key.aggs.data(), req->aggs, req->num_aggs * sizeof(YaapFusedAggSlotABI)) == 0)
		{
			e.last_use_tick = ++g_kernel_cache_tick;
			if (out_dense_fn != nullptr) *out_dense_fn = e.dense_fn;
			if (out_general_fn != nullptr) *out_general_fn = e.general_fn;
			return true;
		}
	}
	if (cache_only &&
	    (!pg_yaap_is_jit_provider_loaded() ||
	     !pg_yaap_jit_shm_cache_has_ready(kh, YAAP_JIT_OBJ_FUSED_PREAGG)))
		return false;

	const YaapJitProviderVTable *vt = pg_yaap_get_loaded_jit_provider();
	if (vt == nullptr || vt->compile_fused_preagg_kernel == nullptr)
		return false;

	YaapFusedPreAggCompileResult res{};
	char err_buf[256] = {0};
	if (!vt->compile_fused_preagg_kernel(req, &res, err_buf, sizeof(err_buf)) ||
		res.dense_nonnull_fn == nullptr || res.general_fn == nullptr)
	{
		if (res.context != nullptr && vt->release_context != nullptr)
			vt->release_context(res.context);
		return false;
	}

	FusedPreAggCacheKey key;
	key.key_hash = kh;
	key.opt_tier = req->opt_tier;
	key.mode = req->mode;
	key.row_has_validity = req->row_has_validity;
	key.check_perfect_key_nulls = req->check_perfect_key_nulls;
	key.row_width = req->row_width;
	key.row_validity_offset = req->row_validity_offset;
	key.num_regs = req->num_regs;
	key.num_in_cols = req->num_in_cols;
	key.num_out_cols = req->num_out_cols;
	if (n_inst > 0)
		key.insts.assign(req->insts, req->insts + n_inst);
	if (n_gk > 0)
		key.group_keys.assign(req->group_keys, req->group_keys + n_gk);
	key.aggs.assign(req->aggs, req->aggs + req->num_aggs);

	EvictLruIfFull(g_fused_preagg_cache, vt);
	g_fused_preagg_cache.push_back(FusedPreAggCacheEntry{
		std::move(key),
		res.context,
		res.dense_nonnull_fn,
		res.general_fn,
		++g_kernel_cache_tick
	});
	if (out_dense_fn != nullptr) *out_dense_fn = res.dense_nonnull_fn;
	if (out_general_fn != nullptr) *out_general_fn = res.general_fn;
	if (out_compile_ns != nullptr) *out_compile_ns = res.compile_ns;

	if (pg_yaap_trace_hooks)
		elog(LOG, "pg_yaap: fused preagg JIT compiled pid=%d mode=%u insts=%u keys=%u aggs=%u compile_ms=%.3f",
			 MyProcPid, req->mode, req->num_insts, req->num_group_keys, req->num_aggs,
			 static_cast<double>(res.compile_ns) / 1e6);
	return true;
}

bool
pg_yaap_get_or_compile_tdc_group_kernel(
	const YaapTdcGroupJitRequest *req,
	bool cache_only,
	YaapCompiledTdcHashBatchFn *out_hash_batch_fn,
	YaapCompiledTdcMatchFn *out_match_fn,
	YaapCompiledTdcScatterInitFn *out_scatter_init_fn,
	uint64_t *out_compile_ns)
{
	if (out_hash_batch_fn != nullptr) *out_hash_batch_fn = nullptr;
	if (out_match_fn != nullptr) *out_match_fn = nullptr;
	if (out_scatter_init_fn != nullptr) *out_scatter_init_fn = nullptr;
	if (out_compile_ns != nullptr) *out_compile_ns = 0;
	if (req == nullptr || req->cols == nullptr || req->num_cols == 0)
		return false;

	const uint64_t kh = yaap_jit_hash_tdc_group_request(req);
	const size_t n_ai = (req->agg_inits != nullptr) ? req->num_agg_inits : 0u;
	for (auto &e : g_tdc_group_cache)
	{
		if (e.key.key_hash == kh &&
			e.key.opt_tier == req->opt_tier &&
			e.key.row_has_validity == req->row_has_validity &&
			e.key.can_scatter_init == req->can_scatter_init &&
			e.key.row_width == req->row_width &&
			e.key.row_validity_offset == req->row_validity_offset &&
			e.key.num_in_cols == req->num_in_cols &&
			e.key.cols.size() == req->num_cols &&
			e.key.agg_inits.size() == n_ai &&
			std::memcmp(e.key.cols.data(), req->cols,
						req->num_cols * sizeof(YaapTdcGroupColABI)) == 0 &&
			(n_ai == 0 ||
			 std::memcmp(e.key.agg_inits.data(), req->agg_inits,
						 n_ai * sizeof(YaapTdcAggInitABI)) == 0))
		{
			e.last_use_tick = ++g_kernel_cache_tick;
			if (out_hash_batch_fn != nullptr) *out_hash_batch_fn = e.hash_batch_fn;
			if (out_match_fn != nullptr) *out_match_fn = e.match_fn;
			if (out_scatter_init_fn != nullptr) *out_scatter_init_fn = e.scatter_init_fn;
			return true;
		}
	}
	if (cache_only &&
	    (!pg_yaap_is_jit_provider_loaded() ||
	     !pg_yaap_jit_shm_cache_has_ready(kh, YAAP_JIT_OBJ_TDC_GROUP)))
		return false;

	const YaapJitProviderVTable *vt = pg_yaap_get_loaded_jit_provider();
	if (vt == nullptr || vt->compile_tdc_group_kernel == nullptr)
		return false;

	YaapTdcGroupCompileResult res{};
	char err_buf[256] = {0};
	if (!vt->compile_tdc_group_kernel(req, &res, err_buf, sizeof(err_buf)) ||
		res.hash_batch_fn == nullptr || res.match_fn == nullptr)
	{
		if (res.context != nullptr && vt->release_context != nullptr)
			vt->release_context(res.context);
		return false;
	}

	TdcGroupCacheKey key;
	key.key_hash = kh;
	key.opt_tier = req->opt_tier;
	key.row_has_validity = req->row_has_validity;
	key.can_scatter_init = req->can_scatter_init;
	key.row_width = req->row_width;
	key.row_validity_offset = req->row_validity_offset;
	key.num_in_cols = req->num_in_cols;
	key.cols.assign(req->cols, req->cols + req->num_cols);
	if (n_ai > 0)
		key.agg_inits.assign(req->agg_inits, req->agg_inits + n_ai);

	EvictLruIfFull(g_tdc_group_cache, vt);
	g_tdc_group_cache.push_back(TdcGroupCacheEntry{
		std::move(key),
		res.context,
		res.hash_batch_fn,
		res.match_fn,
		res.scatter_init_fn,
		++g_kernel_cache_tick
	});
	if (out_hash_batch_fn != nullptr) *out_hash_batch_fn = res.hash_batch_fn;
	if (out_match_fn != nullptr) *out_match_fn = res.match_fn;
	if (out_scatter_init_fn != nullptr) *out_scatter_init_fn = res.scatter_init_fn;
	if (out_compile_ns != nullptr) *out_compile_ns = res.compile_ns;

	if (pg_yaap_trace_hooks)
		elog(LOG, "pg_yaap: tdc group JIT compiled pid=%d cols=%u agg_inits=%u compile_ms=%.3f",
			 MyProcPid, req->num_cols, req->num_agg_inits,
			 static_cast<double>(res.compile_ns) / 1e6);
	return true;
}

bool
pg_yaap_get_or_compile_join_right_gather_kernel(
	const YaapJoinRightGatherJitRequest *req,
	bool cache_only,
	YaapCompiledJoinRightGatherFn *out_gather_fn,
	uint64_t *out_compile_ns)
{
	if (out_gather_fn != nullptr) *out_gather_fn = nullptr;
	if (out_compile_ns != nullptr) *out_compile_ns = 0;
	if (req == nullptr || req->cols == nullptr || req->num_cols == 0)
		return false;

	const uint64_t kh = yaap_jit_hash_join_right_gather_request(req);
	for (auto &e : g_join_gather_cache)
	{
		if (e.key.key_hash == kh &&
			e.key.opt_tier == req->opt_tier &&
			e.key.cols.size() == req->num_cols &&
			std::memcmp(e.key.cols.data(), req->cols,
						req->num_cols * sizeof(YaapJoinRightGatherColABI)) == 0)
		{
			e.last_use_tick = ++g_kernel_cache_tick;
			if (out_gather_fn != nullptr) *out_gather_fn = e.gather_fn;
			return true;
		}
	}
	if (cache_only &&
	    (!pg_yaap_is_jit_provider_loaded() ||
	     !pg_yaap_jit_shm_cache_has_ready(kh, YAAP_JIT_OBJ_JOIN_GATHER)))
		return false;

	const YaapJitProviderVTable *vt = pg_yaap_get_loaded_jit_provider();
	if (vt == nullptr || vt->compile_join_right_gather_kernel == nullptr)
		return false;

	YaapJoinRightGatherCompileResult res{};
	char err_buf[256] = {0};
	if (!vt->compile_join_right_gather_kernel(req, &res, err_buf, sizeof(err_buf)) ||
		res.gather_fn == nullptr)
	{
		if (res.context != nullptr && vt->release_context != nullptr)
			vt->release_context(res.context);
		return false;
	}

	JoinGatherCacheKey key;
	key.key_hash = kh;
	key.opt_tier = req->opt_tier;
	key.cols.assign(req->cols, req->cols + req->num_cols);

	EvictLruIfFull(g_join_gather_cache, vt);
	g_join_gather_cache.push_back(JoinGatherCacheEntry{
		std::move(key),
		res.context,
		res.gather_fn,
		++g_kernel_cache_tick
	});
	if (out_gather_fn != nullptr) *out_gather_fn = res.gather_fn;
	if (out_compile_ns != nullptr) *out_compile_ns = res.compile_ns;

	if (pg_yaap_trace_hooks)
		elog(LOG, "pg_yaap: join right gather JIT compiled pid=%d cols=%u compile_ms=%.3f",
			 MyProcPid, req->num_cols, static_cast<double>(res.compile_ns) / 1e6);
	return true;
}

bool
pg_yaap_get_or_compile_prefix_sort_kernel(
	const YaapPrefixSortJitRequest *req,
	bool cache_only,
	YaapCompiledTopNFilterEncodeFn *out_topn_filter_fn,
	YaapCompiledPrefixEncodeRowsFn *out_prefix_encode_fn,
	YaapCompiledSortRowCmpFn *out_sort_row_cmp_fn,
	uint64_t *out_compile_ns)
{
	if (out_topn_filter_fn != nullptr) *out_topn_filter_fn = nullptr;
	if (out_prefix_encode_fn != nullptr) *out_prefix_encode_fn = nullptr;
	if (out_sort_row_cmp_fn != nullptr) *out_sort_row_cmp_fn = nullptr;
	if (out_compile_ns != nullptr) *out_compile_ns = 0;
	if (req == nullptr ||
		(req->emit_topn_filter == 0 && req->emit_prefix_encode == 0 && req->emit_row_cmp == 0))
		return false;

	const uint64_t kh = yaap_jit_hash_prefix_sort_request(req);
	const size_t n_pk = (req->prefix_keys != nullptr) ? req->num_prefix_keys : 0u;
	const size_t n_ck = (req->cmp_keys != nullptr) ? req->num_cmp_keys : 0u;
	for (auto &e : g_prefix_sort_cache)
	{
		if (e.key.key_hash == kh &&
			e.key.opt_tier == req->opt_tier &&
			e.key.n_words == req->n_words &&
			e.key.row_has_validity == req->row_has_validity &&
			e.key.emit_topn_filter == req->emit_topn_filter &&
			e.key.emit_prefix_encode == req->emit_prefix_encode &&
			e.key.emit_row_cmp == req->emit_row_cmp &&
			e.key.num_in_cols == req->num_in_cols &&
			e.key.row_width == req->row_width &&
			e.key.row_validity_offset == req->row_validity_offset &&
			e.key.prefix_keys.size() == n_pk &&
			e.key.cmp_keys.size() == n_ck &&
			(n_pk == 0 ||
			 std::memcmp(e.key.prefix_keys.data(), req->prefix_keys,
						 n_pk * sizeof(YaapPrefixKeyABI)) == 0) &&
			(n_ck == 0 ||
			 std::memcmp(e.key.cmp_keys.data(), req->cmp_keys,
						 n_ck * sizeof(YaapSortCmpKeyABI)) == 0))
		{
			e.last_use_tick = ++g_kernel_cache_tick;
			if (out_topn_filter_fn != nullptr) *out_topn_filter_fn = e.topn_filter_fn;
			if (out_prefix_encode_fn != nullptr) *out_prefix_encode_fn = e.prefix_encode_fn;
			if (out_sort_row_cmp_fn != nullptr) *out_sort_row_cmp_fn = e.sort_row_cmp_fn;
			return true;
		}
	}
	if (cache_only &&
	    (!pg_yaap_is_jit_provider_loaded() ||
	     !pg_yaap_jit_shm_cache_has_ready(kh, YAAP_JIT_OBJ_PREFIX_SORT)))
		return false;

	const YaapJitProviderVTable *vt = pg_yaap_get_loaded_jit_provider();
	if (vt == nullptr || vt->compile_prefix_sort_kernel == nullptr)
		return false;

	YaapPrefixSortCompileResult res{};
	char err_buf[256] = {0};
	if (!vt->compile_prefix_sort_kernel(req, &res, err_buf, sizeof(err_buf)))
	{
		if (res.context != nullptr && vt->release_context != nullptr)
			vt->release_context(res.context);
		return false;
	}

	PrefixSortCacheKey key;
	key.key_hash = kh;
	key.opt_tier = req->opt_tier;
	key.n_words = req->n_words;
	key.row_has_validity = req->row_has_validity;
	key.emit_topn_filter = req->emit_topn_filter;
	key.emit_prefix_encode = req->emit_prefix_encode;
	key.emit_row_cmp = req->emit_row_cmp;
	key.num_in_cols = req->num_in_cols;
	key.row_width = req->row_width;
	key.row_validity_offset = req->row_validity_offset;
	if (n_pk > 0)
		key.prefix_keys.assign(req->prefix_keys, req->prefix_keys + n_pk);
	if (n_ck > 0)
		key.cmp_keys.assign(req->cmp_keys, req->cmp_keys + n_ck);

	EvictLruIfFull(g_prefix_sort_cache, vt);
	g_prefix_sort_cache.push_back(PrefixSortCacheEntry{
		std::move(key),
		res.context,
		res.topn_filter_encode_fn,
		res.prefix_encode_rows_fn,
		res.sort_row_cmp_fn,
		++g_kernel_cache_tick
	});
	if (out_topn_filter_fn != nullptr) *out_topn_filter_fn = res.topn_filter_encode_fn;
	if (out_prefix_encode_fn != nullptr) *out_prefix_encode_fn = res.prefix_encode_rows_fn;
	if (out_sort_row_cmp_fn != nullptr) *out_sort_row_cmp_fn = res.sort_row_cmp_fn;
	if (out_compile_ns != nullptr) *out_compile_ns = res.compile_ns;

	if (pg_yaap_trace_hooks)
		elog(LOG, "pg_yaap: prefix sort JIT compiled pid=%d words=%u pkeys=%u ckeys=%u compile_ms=%.3f",
			 MyProcPid, req->n_words, req->num_prefix_keys, req->num_cmp_keys,
			 static_cast<double>(res.compile_ns) / 1e6);
	return true;
}

void
pg_yaap_clear_compiled_kernel_caches() noexcept
{
	const YaapJitProviderVTable *vt =
		pg_yaap_is_jit_provider_loaded() ? pg_yaap_get_loaded_jit_provider() : nullptr;
	auto release_all = [&](auto &cache) {
		for (auto &e : cache)
		{
			if (e.context != nullptr && vt != nullptr && vt->release_context != nullptr)
				vt->release_context(e.context);
			e.context = nullptr;
		}
		cache.clear();
	};
	release_all(g_micro_cache);
	release_all(g_agg_cache);
	release_all(g_join_cache);
	release_all(g_fused_preagg_cache);
	release_all(g_tdc_group_cache);
	release_all(g_join_gather_cache);
	release_all(g_prefix_sort_cache);
	++g_kernel_cache_epoch;
}

void
pg_yaap_trim_compiled_kernel_caches() noexcept
{
	const YaapJitProviderVTable *vt =
		pg_yaap_is_jit_provider_loaded() ? pg_yaap_get_loaded_jit_provider() : nullptr;
	bool any_evicted = false;
	any_evicted |= TrimCacheToLimitAtQueryEnd(g_micro_cache, vt);
	any_evicted |= TrimCacheToLimitAtQueryEnd(g_agg_cache, vt);
	any_evicted |= TrimCacheToLimitAtQueryEnd(g_join_cache, vt);
	any_evicted |= TrimCacheToLimitAtQueryEnd(g_fused_preagg_cache, vt);
	any_evicted |= TrimCacheToLimitAtQueryEnd(g_tdc_group_cache, vt);
	any_evicted |= TrimCacheToLimitAtQueryEnd(g_join_gather_cache, vt);
	any_evicted |= TrimCacheToLimitAtQueryEnd(g_prefix_sort_cache, vt);
	if (any_evicted)
		++g_kernel_cache_epoch;
}

uint64_t
pg_yaap_jit_kernel_cache_epoch() noexcept
{
	return g_kernel_cache_epoch;
}

}  // namespace pg_yaap
