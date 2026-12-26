#pragma once

/*
 * postgres/extension/plan_partition_locks.hpp
 *
 * Host-side relation and partition lock acquisition for FrozenCompiledPlan
 * physical scan stages. Kept in src/postgres/extension/ so src/executor/runtime/
 * remains free of PostgreSQL lock-manager (storage/lmgr.h) calls.
 */

#include "plan/compiled_plan_arena.hpp"

namespace pg_yaap {

void AcquireCompiledPlanPartitionLocks(const yaap::core::FrozenCompiledPlan &plan);

}  // namespace pg_yaap
