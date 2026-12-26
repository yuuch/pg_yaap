#pragma once

/*
 * runtime/plan/runtime_filter_spec.hpp
 *
 * Host-neutral compile-time Runtime Filter (Bloom + Min/Max) POD specs and
 * pure hash/mask helpers packed inside CompiledPlanImage.
 */

#include <cstdint>

#include "types/logical_type.hpp"

namespace pg_yaap::pipeline {

static constexpr uint32_t MAX_SEQ_SCAN_RUNTIME_FILTERS = 4;
static constexpr uint32_t MAX_HASH_JOIN_RUNTIME_FILTERS = 2;

/* Declarative compile-time spec packed in CompiledPlanHeader::runtime_filters. */
struct RuntimeFilterSpec {
	yaap::core::PhysicalType key_phys;
	uint8_t                  _pad0[7];
	uint64_t                 estimated_rows;
};

/* Immutable arena spec inside SeqScanOpBody / BitmapScanOpBody / IndexScanOpBody. */
struct SeqScanRuntimeFilterSpec {
	uint16_t                 filter_id;    /* index into CompiledPlanHeader::runtime_filters */
	uint16_t                 attno;        /* 1-based PG attribute number */
	yaap::core::PhysicalType storage_phys; /* canonical PhysicalType storage bank */
	uint8_t                  _pad0[3];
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

}  // namespace pg_yaap::pipeline
