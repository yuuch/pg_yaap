# Compile-Time Physical Plan Lowering (`CompiledPhysicalPlan`)

This document specifies how `pg_yaap` lowers optimizer physical plans into a single persistent, relocatable `FrozenCompiledPlan` (`src/executor/compiler/`, `src/core/plan/compiled_plan_arena.hpp`, `src/executor/runtime/plan/`) and binds runtime parameters cleanly across executions and cached plans.

---

## 1. Architecture Overview: One Persistent Physical Plan

Physical planning (`src/optimizer/physical/`) and physical lowering (`src/executor/compiler/`) solve distinct problems and stay cleanly separated:

| Dimension | Physical Planning (`PhysicalPlanner`) | Physical Lowering (`PipelineCompiler`) |
|---|---|---|
| **Primary Responsibility** | Algorithm & access-path selection | Execution organization & memory layout |
| **Join Decisions** | Join algorithm & build/probe side selection | Hash table / radix tuple layout, key slots & 3-role Hybrid Hash Join stages |
| **Aggregate Decisions** | `HashAggregate` vs `PerfectHashAggregate` | State payload offsets & accumulator bindings |
| **Expressions** | Type resolution & function binding | Register bank allocation & `ExprProgram` bytecode |
| **Dataflow** | Physical properties (ordering, partitioning) | `PipelineSpec[]`, `MetaPipelineSpec[]`, explicit `EventSpec[]` DAG |
| **Cost Model** | Uses cardinality & cost estimation | Deterministic lowering over chosen algorithms |

Transient compile-time IRs are destroyed after lowering so only one persistent physical plan image survives per planned query:

```text
[Compile Once: planner_hook]
  LogicalOperator (relational algebra IR, transient)
    -> PhysicalOperator (physical planning IR, transient)
    -> PipelineCompiler (Physical Lowering & Pipeline Graph Construction)
    -> FrozenCompiledPlan (single persistent plan image stored in OptimizerPlanBundle)
         - OpSpec[] / OpStageSpec[]
         - FlatExprProgramDesc[] (with LOAD_RUNTIME_PARAM)
         - PipelineSpec[], MetaPipelineSpec[], EventSpec[]
         - SharedChannelSpec[] & RuntimeParamSpec[]

[Every Execution: Bind -> Publish -> Attach -> Execute]
  1. RuntimeBinding:
       Populate RuntimeParamTable ($1..$N, snapshot SQLValueFunction);
       resolve dynamic partition bitmaps and acquire AccessShareLock on active leaves.
  2. SharedStateInitialization (PublishPlanImage):
       Publish immutable plan image (direct bundle read for 1-process; 1x aligned memcpy to DSA for parallel);
       allocate MetaPipelineShmState[], StageExecSlot[], and SharedChannelState[].
  3. WorkerAttachment:
       Symmetric AttachOperatorKernels() in Leader and Background Workers via operator_factory.cpp.
  4. Execution:
       Lazy operator-driven expression evaluation & explicit Event DAG scheduling.
```

Because PostgreSQL parallel workers are separate OS processes with independent address spaces (ASLR) and private `MemoryContext` heaps, C++ objects with vtables cannot be shared directly. Keeping `FrozenCompiledPlan` as a flat, 64B-aligned, read-only byte image while reconstructing lightweight process-local `ExecOperator` kernels in both leader and workers matches PostgreSQL's multi-process execution model cleanly.

---

## 2. Orthogonal Identity & Runtime State Model

A single physical operator can span multiple execution stages across pipelines (for example, Hybrid Hash Join spans build sink, build-prep `OPERATOR_WORK`, streaming probe, and multi-wave `HASH_JOIN_SOURCE`; `HashAggregate` spans sink, combine, finalize, and output scan). The runtime separates **three orthogonal identifiers**:

| Identifier | Scope & Responsibility | Compile-Time Spec | Per-Execution DSA State |
|---|---|---|---|
| **`OperatorId`** | Logical/physical operator identity (`HashJoin #3`, `HashAggregate #5`) for `EXPLAIN (ANALYZE)` attribution and lineage. | `OpSpec` | Aggregated attribution view over owned stages |
| **`StageId`** | Concrete execution stage mounted inside a pipeline (`HJ_BUILD` vs `HJ_PROBE`). Owns task scheduling and stage-granular metrics. | `OpStageSpec` | `StageExecSlot[stage_id]` (`StageRuntimeStats`, stage flags) |
| **`SharedChannelId`** | Cross-stage shared data and synchronization state (join hash directory, aggregate directory, runtime Bloom/Min-Max filter, materialize/CTE spool). | `SharedChannelSpec` (producer/consumer reference counts, memory tag) | `SharedChannelState[channel_id]` (`dsa_pointer payload_dp`, `remaining_consumers`, lifecycle state) |

Recording exact consumer reference counts in `SharedChannelSpec` lets the runtime release shared hash tables, intermediate spools, and `YaapBufferSharedState` memory reservations as soon as the last consumer finishes, rather than holding memory until `ExecutorEnd`.

---

## 3. Compile-Time vs. Runtime Responsibility Boundary

| Compile Time (`FrozenCompiledPlan`) | Runtime (`Bind` / `Publish` / `Execute`) |
|---|---|
| `OpSpec` & `OpStageSpec` configurations | Runtime parameter values (`$1..$N`, `SQLValueFunction`) |
| `ColumnSchema` & `TupleDataLayout` byte offsets | Dynamic leaf partition pruning & `AccessShareLock` acquisition |
| `ExprProgram` register bytecode | `RuntimeParamTable` & runtime `LIMIT`/`OFFSET` resolution |
| `PipelineSpec[]`, `MetaPipelineSpec[]`, `EventSpec[]` | Concrete task counts, zero-task fast-forwards & early saturation |
| `SharedChannelSpec` protocols | Allocated `SharedChannelState` payloads in DSA |
| Parallel safety & placement constraints (`LEADER_ONLY`) | Actual launched worker count, Radix partition fanout, spill/repartition waves |

Adaptive runtime decisions—Radix Hash Join partition fanout, recursive repartitioning depth, `SharedFileSet` spill creation, K-way Merge Path fan-in, and task counts—remain dynamically computed from `YaapBufferSharedState` memory budgets and the actual worker count.

---

## 4. Relocatable Plan Image (`RelSlice<T>`) & `CompiledPlanArena`

All immutable plan structures live in a single contiguous 64-byte-aligned byte buffer (`CompiledPlanArena`, `src/core/plan/compiled_plan_arena.hpp`) addressed exclusively via 32-bit relative byte offsets (`RelSlice<T>`). `CompiledPlanArena` is an **in-memory, same-binary, same-host IPC and `CachedPlan` image** (not a cross-version on-disk format) enforcing four hard invariants:

1. **64-Byte Base Alignment & Strict Per-Object Alignment:** Every sub-allocation aligns to `std::max<size_t>(alignof(T), 8)` with `alignof(T) <= 64`, and parallel publication copies the frozen image into a 64B-aligned DSA block.
2. **Compile-Time Relocatability Gate (`static_assert`):** `RelSlice<T>` requires `T` to be `trivially_copyable`, `trivially_destructible`, `standard_layout`, and non-polymorphic. Raw pointers, STL containers, `dsa_pointer`, and `pg_atomic_*` are forbidden inside arena-resident structs.
3. **Checked 32-Bit Offset Arithmetic:** Every allocation guards against overflow and enforces `<= UINT32_MAX` bounds.
4. **Zero Mutable Fields & Freeze-Before-Publish:** `CompiledPlanArenaBuilder::Freeze()` seals the buffer into a read-only `FrozenCompiledPlan`. Once frozen and published to `OptimizerPlanBundle` or DSA, no mutation or reallocation is possible.

---

## 5. Parameter Binding vs. Lazy SQL Expression Evaluation

Parameter binding and expression evaluation are strictly separated so compile-time lowering never turns lazy SQL expressions into eager `ExecutorStart` evaluation:

- **`StepKind::LOAD_RUNTIME_PARAM`:** Reads `EvalCtx::runtime_params[slot_idx]` inside `ExprExecutor::ExecuteRange`, obeying the exact `MaskFrame` short-circuit contract used by `CONST_*` steps and propagating `decimal_special::Note()`. For `BPCHAR` parameters, `ExprCompiler` normalizes the slot to the `STRING` bank so multi-byte UTF-8 values safely widen single-byte `BPCHAR(1)` operands.
- **What `RuntimeBinding` does:** Marshals already-typed `ParamExternData` (`$1..$N`) from `ParamListInfo` and statement-snapshot `SQLValueFunction` values into `RuntimeParamTable`. All explicit casts, arithmetic, function calls, and range checks over `$1` stay inside compiled `ExprProgram` bytecode and execute only when rows reach that operator.

### Preserved Lazy PostgreSQL Semantics

| SQL Construct / Edge Case | Required Lazy Semantics |
|---|---|
| **`PERCENTILE_CONT($1)` / `PERCENTILE_DISC($1)`** | Validated inside aggregate output/initialization when groups exist (ungrouped aggregate on empty input synthesizes 1 group and validates `$1`; `GROUP BY` with 0 groups never raises a spurious error). |
| **`LIMIT $1` / `OFFSET $1` & `LIMIT 0`** | Negative bounds raise `ERRCODE_INVALID_ROW_COUNT_IN_LIMIT_CLAUSE` / `OFFSET` when the `Limit`/`TopN` stage activates; resolved `LIMIT 0` short-circuits upstream pipelines so child expressions never execute. |
| **`CASE WHEN` / `COALESCE` / `AND` / `OR`** | Kept behind `LOAD_RUNTIME_PARAM` and `ExprExecutor` `MaskFrame` selection vectors so untaken branches never evaluate. |
| **`VALUES ($1, 1 / 0, ...)`** | Compiled into `CompiledPlanArena` without evaluating at plan time or `ExecutorStart`; rows evaluate lazily chunk-by-chunk in `ValuesScan`. |
| **Dynamic Partition Pruning (`WHERE dt = $1`)** | Static constant pruning runs in `planner_hook`; parameterized filters prune active leaves during `RuntimeBinding` and acquire `AccessShareLock` before `EnterParallelMode()`. |
| **Cursors & `ExecutorReScan`** | Re-runs `RuntimeBinding` and resets `StageExecSlot[]` / `SharedChannelState[]` while keeping `FrozenCompiledPlan` immutable. |

---

## 6. `CachedPlan` Invalidation, Fallback Contract & Layer Compliance

Because `FrozenCompiledPlan` pre-compiles relation schemas, `TupleDataLayout`s, function bindings, type codecs, collations, and surviving partition lists, [`src/postgres/extension/plan_invalidation_deps.cpp`](../src/postgres/extension/plan_invalidation_deps.cpp) populates complete invalidation dependencies on `PlannedStmt`:

- **`PlannedStmt->relationOids`:** Every referenced base table, view, partitioned root, intermediate sub-partitioned parent, and statically surviving leaf partition (invalidates on `ALTER TABLE`, `ATTACH/DETACH PARTITION`, drops/rewrites).
- **`PlannedStmt->invalItems`:** Non-pinned functions (`PROCOID`), custom types/domains/enums (`TYPEOID`), and collations (`COLLOID`) across all lowered operators and synthesized expressions.
- **`search_path`, role & transactional DDL rollback:** Handled via PostgreSQL `CachedPlanSource` dependency tracking and `YaapPlanTag` `MemoryContextRegisterResetCallback` cleanup (`optimizer_registry.cpp`).

### Fallback & Layer Rules

- **Pre-registration fallback only:** Static plan-shape, capability, and strict `NUMERIC` generic-plan checks run before `OptimizerPlanBundle` registration. Once registered, runtime parameter errors (negative `LIMIT`, division by zero, cast overflow, invalid percentile fraction) raise the exact PostgreSQL SQLSTATE via `ereport(ERROR)` with zero silent fallback.
- **Layer boundaries & exception safety:** `src/core/` and `src/optimizer/` remain 100% PostgreSQL-free (`scripts/check_layer_deps.sh`); catalog lookups and parameter fetches across C++ frames run under `InvokePgKernelCall` + RAII guards (`src/postgres/compat/pg_cpp_guard.hpp`).
