#pragma once

/*
 * runtime/plan/runtime_filter_state.hpp
 *
 * Cross-pipeline Runtime Filter (Bloom + Min/Max) specification and mutable
 * DSA-resident shared state published by PublishPlanImage, populated by
 * ExecHashJoin, and probed by upstream scan operators.
 */

#include "postgres/compat/pg_yaap_postgres.h"

extern "C" {
#include "port/atomics.h"
#include "storage/s_lock.h"
#include "utils/dsa.h"
}

#include <cstdint>

#include "types/logical_type.hpp"

namespace pg_yaap::pipeline {

static constexpr uint32_t MAX_SEQ_SCAN_RUNTIME_FILTERS = 4;
static constexpr uint32_t MAX_HASH_JOIN_RUNTIME_FILTERS = 2;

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

/* Declarative compile-time spec packed in CompiledPlanHeader::runtime_filters. */
struct RuntimeFilterSpec {
	yaap::core::PhysicalType key_phys;
	uint8_t                  _pad0[7];
	uint64_t                 estimated_rows;
};

static inline uint64_t
RuntimeFilterHashKey(int64_t key) noexcept
{
	uint64_t x = static_cast<uint64_t>(key);
	x ^= x >> 33;
	x *= UINT64_C(0xff51afd7ed558ccd);
	x ^= x >> 33;
	x *= UINT64_C(0xc4ceb9fe1a85ec53);
	x ^= x >> 33;
	return x;
}

static inline uint64_t
RuntimeFilterWordMask(uint64_t h) noexcept
{
	return (UINT64_C(1) << (h & 63u)) |
	       (UINT64_C(1) << ((h >> 6) & 63u)) |
	       (UINT64_C(1) << ((h >> 12) & 63u));
}

/* Resolved runtime attachment passed to scan AttachRuntimeFilter(). */
struct SeqScanRuntimeFilterDesc {
	dsa_pointer              filter_dp;    /* HashJoinRuntimeFilter * in DSA */
	uint16_t                 attno;        /* 1-based PG attribute number */
	yaap::core::PhysicalType storage_phys; /* canonical PhysicalType storage bank */
	uint8_t                  _pad0;
};

/* Immutable arena spec inside SeqScanOpBody / BitmapScanOpBody / IndexScanOpBody. */
struct SeqScanRuntimeFilterSpec {
	uint16_t                 filter_id;    /* index into CompiledPlanHeader::runtime_filters */
	uint16_t                 attno;        /* 1-based PG attribute number */
	yaap::core::PhysicalType storage_phys; /* canonical PhysicalType storage bank */
	uint8_t                  _pad0[3];
};

}  // namespace pg_yaap::pipeline
