#pragma once

#include "common/exec_host_runtime.hpp"
#include "common/yaap_atomics.hpp"

/*
 * operators/sort_window/topn_shared_state.hpp
 *
 * Operator-private DSA-resident shared payload for ExecTopN (also read atomically
 * by ExecSeqScan when same-pipeline Top-N dynamic prefix pruning is attached).
 */

#include <cstdint>

namespace pg_yaap::pipeline {

struct TopNSharedPayload {
	YaapSharedRwLock           mutex;
	YaapAtomicU64 global_worst_w0;
	YaapShmemPtr      tdc_dp;
	YaapShmemPtr      tie_tdc_dp;
	YaapShmemPtr      sort_indices_dp;
	uint64_t         sort_indices_charged_bytes;
	bool             finalized;
	bool             with_ties;
	uint8_t          _pad[2];
	uint32_t         offset_rows;
};

}  // namespace pg_yaap::pipeline
