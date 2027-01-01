#pragma once

/*
 * runtime/runtime_filter_state.hpp
 *
 * Mutable shared-memory Runtime Filter (Bloom + Min/Max) state published by
 * PublishPlanImage, populated by ExecHashJoin, and probed by scan operators.
 */

#include <cstdint>

#include "common/exec_host_runtime.hpp"
#include "common/yaap_atomics.hpp"
#include "runtime/plan/runtime_filter_spec.hpp"

namespace pg_yaap::pipeline {

struct HashJoinRuntimeFilter {
	YaapSpinLock             mutex;
	YaapAtomicU32            ready;          /* 0 = building, 1 = finalized & readable */
	uint8_t                  empty_build;    /* 1 iff total_rows == 0 */
	uint8_t                  bloom_usable;   /* 1 iff words_dp valid & not saturated */
	uint8_t                  has_minmax;     /* 1 iff total_rows > 0 */
	yaap::core::PhysicalType key_phys;       /* canonical PhysicalType of join key */
	uint32_t                 num_words;      /* power of 2, 0 if bloom disabled */
	uint32_t                 word_mask;      /* num_words - 1 */
	uint64_t                 estimated_rows; /* optimizer build cardinality hint */
	uint64_t                 total_rows;     /* non-null build keys inserted */
	int64_t                  min_val;
	int64_t                  max_val;
	YaapShmemPtr             words_dp;       /* YaapAtomicU64[num_words] */
};

/* Resolved runtime attachment passed to scan AttachRuntimeFilter(). */
struct SeqScanRuntimeFilterDesc {
	YaapShmemPtr             filter_dp;    /* HashJoinRuntimeFilter * in shared memory */
	uint16_t                 attno;        /* 1-based attribute number */
	yaap::core::PhysicalType storage_phys; /* canonical PhysicalType storage bank */
	uint8_t                  _pad0;
};

}  // namespace pg_yaap::pipeline
