#pragma once

/*
 * Internal executor row-store header for Step 3B TupleDataLayout-specialized
 * PIC JIT group kernels (HashGroupBatch / MatchGroup / ScatterGroupOnly).
 */

#include "jit/yaap_jit_abi.h"
#include "jit/yaap_jit_abi_bridge.hpp"
#include "row_store/tuple_data_layout.hpp"
#include "vector/yaap_jit_kernel_host.hpp"

#include <cstdint>

namespace pg_yaap {
namespace pipeline {

static constexpr uint16_t kMaxTdcGroupJitCols = 16;
static constexpr uint16_t kMaxTdcGroupJitAggInits = 32;

struct LocalTdcGroupJitSlot {
	uint64_t                     epoch = 0;
	const TupleDataLayout       *layout_ptr = nullptr;
	uint32_t                     row_width = 0;
	uint16_t                     col_count = 0;
	uint16_t                     agg_count = 0;
	uint16_t                     num_in_cols = 0;
	uint16_t                     num_agg_inits = 0;
	uint8_t                      row_has_validity = 0;
	uint8_t                      can_scatter_init = 0;
	uint64_t                     sig_hash = 0;
	uint64_t                     observed_rows = 0;
	bool                         eligible = false;
	bool                         compile_failed = false;
	YaapCompiledTdcHashBatchFn   hash_batch_fn = nullptr;
	YaapCompiledTdcMatchFn       match_fn = nullptr;
	YaapCompiledTdcScatterInitFn scatter_init_fn = nullptr;
	uint16_t                     in_slots[kMaxTdcGroupJitCols]{};
	YaapTdcGroupColABI           cols[kMaxTdcGroupJitCols]{};
	YaapTdcAggInitABI            agg_inits[kMaxTdcGroupJitAggInits]{};
};

/*
 * Resolves (and adaptively compiles after kAdaptiveJitChunkThreshold logical
 * chunks) the TupleDataLayout multi-column Group Hash / Match / Scatter-Init
 * PIC JIT kernel slot. Pass batch_rows = 0 when probing an already-observed
 * chunk in AggregateHashTableFindOrInsertBatch so rows are not double-counted.
 */
LocalTdcGroupJitSlot *ResolveTdcGroupJitSlot(const TupleDataLayout *layout,
											 uint16_t batch_rows) noexcept;

}  // namespace pipeline
}  // namespace pg_yaap
