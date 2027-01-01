#pragma once

#include "common/query_state.hpp"
#include "runtime/runtime_memory_budget.hpp"

namespace pg_yaap {
namespace pipeline {

constexpr uint64_t kRuntimeDsmTocKey = 0x59414150;

bool CreateRuntimeDsm(PgYaapQueryState *state, const char **error_out);
void DestroyRuntimeDsm(PgYaapQueryState *state) noexcept;

}  // namespace pipeline
}  // namespace pg_yaap
