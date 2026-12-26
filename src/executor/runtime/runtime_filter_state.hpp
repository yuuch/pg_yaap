#pragma once

/*
 * runtime/runtime_filter_state.hpp
 *
 * Mutable DSA-resident Runtime Filter (Bloom + Min/Max) shared state published
 * by PublishPlanImage, populated by ExecHashJoin, and probed by scan operators.
 */

#include "postgres/compat/pg_yaap_postgres.h"

extern "C" {
#include "port/atomics.h"
#include "storage/s_lock.h"
#include "utils/dsa.h"
}

#include <cstdint>

#include "runtime/plan/runtime_filter_spec.hpp"

namespace pg_yaap::pipeline {

/*
 * Mutable DSA-resident runtime Bloom + Min/Max filter produced by an
 * ExecHashJoin build pipeline and consumed by an upstream scan operator.
 */
struct HashJoinRuntimeFilter {
	slock_t                  mutex;
	pg_atomic_uint32         ready;          /* 0 = building, 1 = finalized & readable */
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
	dsa_pointer              words_dp;       /* pg_atomic_uint64[num_words] */
};

/* Resolved runtime attachment passed to scan AttachRuntimeFilter(). */
struct SeqScanRuntimeFilterDesc {
	dsa_pointer              filter_dp;    /* HashJoinRuntimeFilter * in DSA */
	uint16_t                 attno;        /* 1-based PG attribute number */
	yaap::core::PhysicalType storage_phys; /* canonical PhysicalType storage bank */
	uint8_t                  _pad0;
};

}  // namespace pg_yaap::pipeline
