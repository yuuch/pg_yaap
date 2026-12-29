#pragma once

extern "C" {
#include "postgres.h"
}

#include "common/query_state.hpp"
#include "common/pipeline_types.hpp"

namespace pg_yaap {
namespace pipeline {

constexpr uint64_t kRuntimeDsmTocKey = 0x59414150;

bool CreateRuntimeDsm(PgYaapQueryState *state, const char **error_out);
void DestroyRuntimeDsm(PgYaapQueryState *state) noexcept;

/* Encapsulates external query-memory reservation + published-segment eviction
 * so pipeline tasks never inspect or evict shared segment arenas directly. */
void RuntimeAcquireExternalBytes(ExecCtx &ctx, uint64_t bytes, const char *what);
void RuntimeReleaseExternalBytes(ExecCtx &ctx, uint64_t bytes);
bool RuntimeOverSoftMemoryLimit(const ExecCtx &ctx);

/* Budget-tracked flat TupleDataCollection allocation/release using
 * TupleDataCollection::_pad[0] (kTdcFlagBudgetCharged) so segment-backed
 * or uncharged TDCs can never double-release or underflow accounting. */
dsa_pointer AllocateChargedTdc(ExecCtx &ctx,
                               uint32_t row_capacity,
                               uint32_t row_width,
                               dsa_pointer layout_dp,
                               uint32_t heap_capacity,
                               const char *what);
void FreeChargedTdc(ExecCtx &ctx, dsa_pointer tdc_dp);

}
}
