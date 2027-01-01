#include "common/exec_host_runtime.hpp"
#include "common/yaap_atomics.hpp"
#include "common/dsa_allocation.hpp"
#include "operators/join/hash_join_runtime_filter.hpp"
#include "operators/join/exec_hash_join_internal.hpp"

namespace pg_yaap::pipeline::hash_join_detail {

namespace {

void
FinalizeSingleRuntimeFilter(HashJoinRuntimeFilter *rf)
{
	if (rf == nullptr || YaapAtomicRead(&rf->ready) != 0)
		return;
	rf->empty_build = (rf->total_rows == 0) ? 1 : 0;
	rf->has_minmax = (rf->total_rows > 0) ? 1 : 0;
	rf->bloom_usable = (rf->total_rows > 0 &&
	                    ShmemPtrIsValid(rf->words_dp) &&
	                    rf->num_words > 0 &&
	                    rf->total_rows <= static_cast<uint64_t>(rf->num_words) * 24u) ? 1 : 0;
	YaapWriteBarrier();
	YaapAtomicWrite(&rf->ready, 1u);
}

}  // namespace

void
InitializeHashJoinRuntimeFilterStorage(ExecCtx &ctx, HashJoinRuntimeFilter *rf)
{
	if (rf == nullptr || ShmemPtrIsValid(rf->words_dp))
		return;
	const uint64_t est = std::max<uint64_t>(rf->estimated_rows, 1024u);
	/* Target ~16 bits/key (est / 4 uint64_t words), clamped to [2 KB, 8 MB]
	 * and capped at hard_limit / 16 so tight-memory queries never OOM. */
	uint64_t max_bytes = UINT64_C(8) * 1024 * 1024;
	if (ctx.control != nullptr && ShmemPtrIsValid(ctx.control->buffer_state_root))
	{
		const auto *budget = static_cast<const buffer::YaapBufferSharedState *>(
			YaapShmemGetAddress(ctx.dsa, ctx.control->buffer_state_root));
		if (budget != nullptr && budget->hard_limit > 0)
			max_bytes = std::min(max_bytes, budget->hard_limit / 16u);
	}
	const uint64_t max_words = max_bytes / sizeof(uint64_t);
	if (max_words < 256u)
		return;
	const uint64_t target_words = std::max<uint64_t>(256u, est / 4u);
	uint32_t words = 256u;
	while (words < target_words && static_cast<uint64_t>(words) * 2u <= max_words)
		words <<= 1;
	YaapShmemPtr words_dp = YaapDsaAllocate(
		ctx.dsa,
		static_cast<size_t>(words) * sizeof(uint64_t),
		kShmemAllocZero | kShmemAllocNoOom);
	if (!ShmemPtrIsValid(words_dp))
		return;
	rf->words_dp = words_dp;
	rf->num_words = words;
	rf->word_mask = words - 1u;
}

void
UpdateHashJoinBuildFiltersForChunk(ExecCtx &ctx,
                                   HashJoinGlobalSinkState &global,
                                   HashJoinLocalSinkState &local,
                                   const PipelineChunk &in)
{
	const uint16_t logical_n = in.logical_count();
	if (logical_n == 0 || local.build_key_layout == nullptr)
		return;

	if (global.n_runtime_filters > 0)
	{
		for (uint8_t rfi = 0;
		     rfi < global.n_runtime_filters && rfi < MAX_HASH_JOIN_RUNTIME_FILTERS;
		     ++rfi)
		{
			auto *rf = global.runtime_filters[rfi];
			const uint8_t kidx = global.runtime_filter_key_idx[rfi];
			if (rf == nullptr || kidx >= local.build_key_layout->column_count)
				continue;
			const auto &kcol = local.build_key_layout->columns[kidx];
			const uint16_t slot = kcol.src_col_idx;
			if (slot >= kDataChunkMaxSlots)
				continue;
			const bool encoded = in.is_constant(slot) || in.has_any_dictionary_on_slot(slot);
			const auto *vm = encoded ? nullptr : in.try_validity(slot);
			const bool has_nulls = !encoded && (vm != nullptr && !vm->all_valid);
			auto *words = ShmemPtrIsValid(rf->words_dp)
				? static_cast<YaapAtomicU64 *>(YaapShmemGetAddress(ctx.dsa, rf->words_dp))
				: nullptr;
			const uint32_t wmask = rf->word_mask;
			auto &lrfs = local.rf_states[rfi];
			int64_t lmin = lrfs.min_val;
			int64_t lmax = lrfs.max_val;
			uint64_t lrows = lrfs.rows;
			auto insert_rf = [&](int64_t v) {
				if (v < lmin) lmin = v;
				if (v > lmax) lmax = v;
				++lrows;
				if (words != nullptr)
				{
					const uint64_t h = RuntimeFilterHashKey(v);
					const uint32_t idx = static_cast<uint32_t>(h >> 32) & wmask;
					const uint64_t mask = RuntimeFilterWordMask(h);
					if ((YaapAtomicRead(&words[idx]) & mask) != mask)
						(void) YaapAtomicFetchOr(&words[idx], mask);
				}
			};
			auto insert_rf_col = [&](const auto *vals, auto &&getter) {
				for (uint16_t s = 0; s < logical_n; ++s)
				{
					const uint16_t r = in.physical_row(s);
					if (encoded ? in.is_null(slot, r) : (has_nulls && vm->row_is_null(r)))
						continue;
					insert_rf(static_cast<int64_t>(encoded ? getter(slot, r) : vals[r]));
				}
			};
			switch (kcol.kind)
			{
				case TdcColumnKind::UINT8:
					insert_rf_col(encoded ? nullptr : in.try_uint8_col(slot),
						[&](uint16_t cs, uint16_t cr) { return in.get_uint8(cs, cr); });
					break;
				case TdcColumnKind::INT16:
					insert_rf_col(encoded ? nullptr : in.try_int16_col(slot),
						[&](uint16_t cs, uint16_t cr) { return in.get_int16(cs, cr); });
					break;
				case TdcColumnKind::INT32:
					insert_rf_col(encoded ? nullptr : in.try_int32_col(slot),
						[&](uint16_t cs, uint16_t cr) { return in.get_int32(cs, cr); });
					break;
				case TdcColumnKind::UINT32:
					insert_rf_col(encoded ? nullptr : in.try_uint32_col(slot),
						[&](uint16_t cs, uint16_t cr) { return in.get_uint32(cs, cr); });
					break;
				case TdcColumnKind::INT64:
					insert_rf_col(encoded ? nullptr : in.try_int64_col(slot),
						[&](uint16_t cs, uint16_t cr) { return in.get_int64(cs, cr); });
					break;
				default:
					break;
			}
			lrfs.min_val = lmin;
			lrfs.max_val = lmax;
			lrfs.rows = lrows;
		}
	}

	if (global.payload != nullptr &&
	    global.payload->build_key_range_tracked != 0 &&
	    local.build_key_layout->column_count > 0)
	{
		const auto &kcol = local.build_key_layout->columns[0];
		const uint16_t slot = kcol.src_col_idx;
		if (slot < kDataChunkMaxSlots)
		{
			const auto *vm = in.try_validity(slot);
			const bool has_nulls = (vm != nullptr && !vm->all_valid);
			int64_t lmin = local.local_key_min;
			int64_t lmax = local.local_key_max;
			uint64_t lrows = local.local_non_null_key_rows;
			if (kcol.kind == TdcColumnKind::INT32)
			{
				const int32_t *vals = in.try_int32_col(slot);
				for (uint16_t s = 0; s < logical_n; ++s)
				{
					const uint16_t r = in.physical_row(s);
					if (has_nulls && vm->row_is_null(r))
						continue;
					const int64_t v = vals != nullptr ? vals[r] : in.get_int32(slot, r);
					if (v < lmin) lmin = v;
					if (v > lmax) lmax = v;
					++lrows;
				}
			}
			else if (kcol.kind == TdcColumnKind::INT64)
			{
				const int64_t *vals = in.try_int64_col(slot);
				for (uint16_t s = 0; s < logical_n; ++s)
				{
					const uint16_t r = in.physical_row(s);
					if (has_nulls && vm->row_is_null(r))
						continue;
					const int64_t v = vals != nullptr ? vals[r] : in.get_int64(slot, r);
					if (v < lmin) lmin = v;
					if (v > lmax) lmax = v;
					++lrows;
				}
			}
			local.local_key_min = lmin;
			local.local_key_max = lmax;
			local.local_non_null_key_rows = lrows;
		}
	}
}

void
PublishHashJoinLocalRuntimeFilters(HashJoinGlobalSinkState &global,
                                   HashJoinLocalSinkState &local)
{
	for (uint8_t rfi = 0;
	     rfi < global.n_runtime_filters && rfi < MAX_HASH_JOIN_RUNTIME_FILTERS;
	     ++rfi)
	{
		auto *rf = global.runtime_filters[rfi];
		auto &lrfs = local.rf_states[rfi];
		if (rf == nullptr || lrfs.published)
			continue;
		lrfs.published = true;
		if (lrfs.rows == 0)
			continue;
		YaapSpinLockAcquire(&rf->mutex);
		if (lrfs.min_val < rf->min_val)
			rf->min_val = lrfs.min_val;
		if (lrfs.max_val > rf->max_val)
			rf->max_val = lrfs.max_val;
		rf->total_rows += lrfs.rows;
		YaapSpinLockRelease(&rf->mutex);
	}
}

void
PublishHashJoinLocalKeyRange(HashJoinGlobalSinkState &global,
                             HashJoinLocalSinkState &local)
{
	if (global.payload == nullptr ||
	    global.payload->build_key_range_tracked == 0 ||
	    local.key_range_published)
		return;
	local.key_range_published = true;
	if (local.local_non_null_key_rows == 0)
		return;
	YaapRwLockAcquire(&global.payload->mutex, YaapRwLockMode::EXCLUSIVE);
	if (local.local_key_min < global.payload->build_key_min)
		global.payload->build_key_min = local.local_key_min;
	if (local.local_key_max > global.payload->build_key_max)
		global.payload->build_key_max = local.local_key_max;
	global.payload->build_non_null_key_rows += local.local_non_null_key_rows;
	YaapRwLockRelease(&global.payload->mutex);
}

void
FinalizeAllHashJoinRuntimeFilters(HashJoinGlobalSinkState &global)
{
	for (uint8_t rfi = 0;
	     rfi < global.n_runtime_filters && rfi < MAX_HASH_JOIN_RUNTIME_FILTERS;
	     ++rfi)
		FinalizeSingleRuntimeFilter(global.runtime_filters[rfi]);
}

}  // namespace pg_yaap::pipeline::hash_join_detail
