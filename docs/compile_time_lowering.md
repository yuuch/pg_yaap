# Compile-Time Physical Plan Lowering (`CompiledPhysicalPlan`)

How `pg_yaap` lowers optimizer `PhysicalOperator` trees into a single relocatable `FrozenCompiledPlan` (`src/executor/compiler/`, `src/core/plan/compiled_plan_arena.hpp`, `src/executor/runtime/plan/`) and binds runtime parameters cleanly across cached plans.

## 1. Planning vs. Lowering & Lifecycle

| Dimension | `PhysicalPlanner` (`src/optimizer/physical/`) | `PipelineCompiler` (`src/executor/compiler/`) |
|---|---|---|
| Role | Algorithm, join/build side & access-path selection | Execution organization & memory layout |
| Joins / Aggs | Algorithm choice; `HashAggregate` vs `PerfectHashAggregate` | Hash/radix layout, 3-role Hybrid Hash Join, state offsets |
| Expressions | Type resolution & function binding | Register bank allocation & `ExprProgram` bytecode |
| Dataflow / Cost | Physical properties & cost estimation | `PipelineSpec[]`, `MetaPipelineSpec[]`, `EventSpec[]` |

Transient logical/physical IRs are discarded after `planner_hook`, leaving one flat 64B-aligned `FrozenCompiledPlan` per planned query. Each execution follows four steps:
1. **`RuntimeBinding`:** Populate `RuntimeParamTable` (`$1..$N`, snapshot `SQLValueFunction`), prune dynamic partitions, and acquire `AccessShareLock` on active leaves before `EnterParallelMode()`.
2. **`PublishPlanImage`:** Read bundle directly (1-process) or 1× aligned memcpy to DSA (parallel); allocate `MetaPipelineShmState[]`, `StageExecSlot[]`, and `SharedChannelState[]`.
3. **`AttachOperatorKernels`:** Symmetrically construct process-local `ExecOperator` trees in leader and bgworkers via `operator_factory.cpp` (separate OS address spaces preclude sharing C++ vtables).
4. **Execute:** Lazy operator-driven evaluation and explicit Event DAG scheduling. Adaptive choices (radix fanout, repartition depth, spill creation, K-way merge fan-in, task counts) are computed at runtime from `YaapBufferSharedState` budgets and actual worker count.

## 2. Orthogonal Identity Model

| ID | Scope | Compile-Time | Per-Execution DSA |
|---|---|---|---|
| `OperatorId` | Logical/physical operator (`HashJoin #3`) for `EXPLAIN (ANALYZE)` lineage | `OpSpec` | Aggregated view over owned stages |
| `StageId` | Pipeline stage (`HJ_BUILD` vs `HJ_PROBE`) | `OpStageSpec` | `StageExecSlot[stage_id]` |
| `SharedChannelId` | Cross-stage shared data/sync (hash directory, filter, spool) | `SharedChannelSpec` (producer/consumer refcounts) | `SharedChannelState[channel_id]` (`dsa_pointer payload_dp`, `remaining_consumers`) |

Exact consumer refcounts release shared hash tables, spools, and memory reservations when the last consumer finishes rather than waiting for `ExecutorEnd`.

## 3. `CompiledPlanArena` & `RelSlice<T>` Invariants

All immutable plan structs reside in a contiguous 64B-aligned in-memory buffer (`CompiledPlanArena`, same-binary IPC / `CachedPlan` image, not a cross-version disk format) addressed via 32-bit relative offsets (`RelSlice<T>`):

1. **Alignment:** Sub-allocations align to `max(alignof(T), 8)` (`alignof(T) <= 64`); parallel publish copies into a 64B-aligned DSA block.
2. **Relocatability (`static_assert`):** `T` must be `trivially_copyable`, `trivially_destructible`, `standard_layout`, and non-polymorphic (no raw pointers, STL, `dsa_pointer`, or `pg_atomic_*`).
3. **Bounds:** Checked 32-bit offset arithmetic (`<= UINT32_MAX`).
4. **Immutability:** `CompiledPlanArenaBuilder::Freeze()` seals the buffer read-only before publish.

## 4. Runtime Parameter Binding & Lazy SQL Semantics

`StepKind::LOAD_RUNTIME_PARAM` reads `EvalCtx::runtime_params[slot_idx]` under the exact `MaskFrame` short-circuit contract used by `CONST_*` steps and propagates `decimal_special::Note()` (`BPCHAR` slots normalize to the `STRING` bank). `RuntimeBinding` only marshals typed `ParamExternData` / `SQLValueFunction` values; casts, arithmetic, and checks remain in bytecode.

| Construct | Preserved Lazy Semantics |
|---|---|
| `PERCENTILE_CONT/DISC($1)` | Validated when groups exist (ungrouped empty input synthesizes 1 group; `GROUP BY` with 0 groups never errors). |
| `LIMIT $1` / `OFFSET $1` / `LIMIT 0` | Negative bounds error on stage activation; `LIMIT 0` short-circuits upstream pipelines. |
| `CASE` / `COALESCE` / `AND` / `OR` | Untaken branches never execute (`MaskFrame` selection vectors). |
| `VALUES ($1, 1/0, ...)` | Compiled without eager eval; evaluated lazily chunk-by-chunk in `ValuesScan`. |
| Dynamic partition pruning (`dt = $1`) | Static pruning in `planner_hook`; parameterized pruning + locking in `RuntimeBinding`. |
| Cursors / `ExecutorReScan` | Re-runs `RuntimeBinding` and resets runtime slots while `FrozenCompiledPlan` stays immutable. |

## 5. `CachedPlan` Invalidation & Fallback Rules

[`plan_invalidation_deps.cpp`](../src/postgres/extension/plan_invalidation_deps.cpp) records `PlannedStmt->relationOids` (base tables, views, partitioned roots, intermediate parents, statically surviving leaves) and `PlannedStmt->invalItems` (non-pinned `PROCOID`, `TYPEOID`, `COLLOID`). `search_path`, role, and DDL rollback rely on `CachedPlanSource` plus `YaapPlanTag` `MemoryContextRegisterResetCallback` cleanup (`optimizer_registry.cpp`).

- **No silent fallback:** Static capability and strict `NUMERIC` checks run before `OptimizerPlanBundle` registration; runtime errors always raise the PG SQLSTATE via `ereport(ERROR)`.
- **Layer & exception boundaries:** `src/core/` and `src/optimizer/` remain PG-free (`scripts/check_layer_deps.sh`); PG calls from C++ run under `InvokePgKernelCall` + RAII guards (`src/postgres/compat/pg_cpp_guard.hpp`).
