#pragma once

/*
 * postgres/extension/plan_partition_locks.hpp
 *
 * Host-side relation/partition pruning precomputation and lock acquisition for
 * FrozenCompiledPlan physical scan stages. Kept in src/postgres/extension/ so
 * src/executor/compiler/ and src/executor/runtime/ remain free of PostgreSQL
 * catalog/lock-manager callbacks and storage/lmgr.h calls.
 */

#include "compiler/pipeline_compiler.hpp"
#include "plan/compiled_plan_arena.hpp"

namespace pg_yaap {

bool PlanHasPartitionedTableScan(const yaap::PhysicalOperator *root) noexcept;

PrunedScanPartitionMap BuildPrunedScanPartitionMap(
	const yaap::PhysicalOperator *root,
	const yaap::core::TypeRegistry &reg,
	const yaap::core::RuntimeValueResolver *runtime_resolver = nullptr);

void AcquireCompiledPlanPartitionLocks(const yaap::core::FrozenCompiledPlan &plan);

}  // namespace pg_yaap
