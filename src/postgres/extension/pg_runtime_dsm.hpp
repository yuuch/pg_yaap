#pragma once

#include <cstdint>

#include "common/query_state.hpp"

namespace pg_yaap::pipeline {

inline constexpr uint64_t kRuntimeDsmTocKey = 0x59414150;

bool CreateRuntimeDsm(PgYaapQueryState *state, const char **error_out);
void DestroyRuntimeDsm(PgYaapQueryState *state) noexcept;

}  // namespace pg_yaap::pipeline
