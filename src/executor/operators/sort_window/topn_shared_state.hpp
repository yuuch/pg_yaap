#pragma once

/*
 * operators/sort_window/topn_shared_state.hpp
 *
 * Operator-private DSA-resident shared payload for ExecTopN (also read atomically
 * by ExecSeqScan when same-pipeline Top-N dynamic prefix pruning is attached).
 */

extern "C" {
#include "postgres.h"
#include "port/atomics.h"
#include "storage/lwlock.h"
#include "utils/dsa.h"
}

#include <cstdint>

namespace pg_yaap::pipeline {

struct TopNSharedPayload {
	LWLock           mutex;
	pg_atomic_uint64 global_worst_w0;
	dsa_pointer      tdc_dp;
	dsa_pointer      tie_tdc_dp;
	dsa_pointer      sort_indices_dp;
	uint64_t         sort_indices_charged_bytes;
	bool             finalized;
	bool             with_ties;
	uint8_t          _pad[2];
	uint32_t         offset_rows;
};

}  // namespace pg_yaap::pipeline
