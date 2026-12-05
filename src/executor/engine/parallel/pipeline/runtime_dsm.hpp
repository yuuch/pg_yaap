#pragma once

extern "C" {
#include "postgres.h"
}

#include "parallel/pipeline/query_state.hpp"
#include "parallel/pipeline/types.hpp"

namespace pg_yaap {
namespace pipeline {

constexpr uint64_t kRuntimeDsmTocKey = 0x59414150;

bool CreateRuntimeDsm(PgYaapQueryState *state, const char **error_out);
void DestroyRuntimeDsm(PgYaapQueryState *state);

/* Encapsulates external query-memory reservation + published-segment eviction
 * so pipeline tasks never inspect or evict shared segment arenas directly. */
void RuntimeAcquireExternalBytes(ExecCtx &ctx, uint64_t bytes, const char *what);
void RuntimeReleaseExternalBytes(ExecCtx &ctx, uint64_t bytes);
bool RuntimeOverSoftMemoryLimit(const ExecCtx &ctx);

}
}
