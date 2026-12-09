# pg_yaap — Agent & Developer Skeleton

PostgreSQL extension (targeting **unmodified vanilla PostgreSQL 18+**) organized into a 4-module **Core + Optimizer + Executor + PostgreSQL Host** layout (`src/core/`, `src/optimizer/`, `src/executor/`, `src/postgres/`): a PG-independent C++17 core (`libyaap_core.a` with `DataChunk<2048>`, types, scalar/aggregate state kernels, `ExprProgram`/`ExprExecutor`/`ExprCompiler`), a PG-independent DuckDB-inspired C++17 optimizer (`libyaap_optimizer.a`), a parallel vectorized pipeline runtime (`src/executor/`), and a PostgreSQL host layer (`compat/`, `types/`, `functions/`, `catalog/`, `binding/`, and top-level `extension/` hooks for `shared_preload_libraries` or `LOAD 'pg_yaap'`).

---

## Execution Path

```text
PostgreSQL Parser -> pg_yaap_planner_hook (src/postgres/extension/)
  -> QueryBinder / TypeBinder / FunctionBinder (src/postgres/)
  -> LogicalPlanner::Normalize (decorrelation, src/optimizer/)
  -> LogicalOptimizer::Optimize (predicate pushdown, DP join order, CSE, src/optimizer/rules/)
  -> PhysicalPlanner::CreatePlan (YAAP PhysicalOperator tree)
  -> PlanCapabilityValidator (src/postgres/binding/) -> OptimizerPlanBundle
  -> pg_yaap_ExecutorStart -> CompileOptimizerPlan (PipelineCompiler, src/executor/compiler/)
  -> pg_yaap_ExecutorRun   -> pipeline::PgYaapPipelineRun (Event DAG + bgworkers)
```

The optimizer-owned `PhysicalOperator` tree (`OptimizerPlanBundle`) compiled directly into `FrozenCompiledPlan` via `PipelineCompiler` (`src/executor/compiler/`) is the **only supported path**.

### Architectural Constraints

- pg_yaap is a PostgreSQL-native analytical SQL engine, not a general-purpose embeddable execution engine.
- YAAP owns its entire optimization and execution pipeline. Supporting PostgreSQL-generated physical plans or third-party optimizer plans is explicitly a non-goal.
- The legacy Translator layer originated from the early architecture in which YAAP consumed PostgreSQL physical plans. It must be retired rather than preserved as a compatibility abstraction.
- PipelineCompiler must directly consume YAAP's own PhysicalOperator Tree and emit CompiledPhysicalPlan without constructing another intermediate physical operator tree.
- PostgreSQL-specific integration should remain isolated where practical for version compatibility, correctness, and testability.
- Do not introduce abstractions solely for hypothetical non-PostgreSQL hosts.
- Prefer concrete implementations over speculative extensibility.
- Preserve existing execution performance and PostgreSQL semantic compatibility throughout the refactoring.

---

## Core Invariants (Must Follow)

1. **Vanilla PostgreSQL 18+ only (NEVER modify PostgreSQL kernel code):**
   - `pg_yaap` MUST compile against and run on **unmodified upstream (vanilla) PostgreSQL 18+** purely as a loadable shared-library extension (`shared_preload_libraries = 'pg_yaap'` or `LOAD 'pg_yaap'`).
   - **Strictly forbidden:** patching, forking, or editing any PostgreSQL core source or header file, relying on unexported internal symbols, or requiring custom PostgreSQL compile flags.
   - Integrate exclusively via standard PostgreSQL extension mechanisms: `planner_hook`, `ProcessUtility_hook`, `ExplainOneQuery_hook`, `ExecutorStart/Run/Finish/End_hook`, `ExtensibleNode` / `CustomScan`, `ParallelContext` / `BackgroundWorker`, DSM/DSA/`SharedFileSet`, and installed `pg_config --includedir-server` headers (isolating PG version differences in `src/postgres/compat/pg_compat.h`).
2. **No silent fallback:** Non-`SELECT`, DDL, unsupported cursors (`SCROLL`/`HOLD`/`BACKWARD`/`REWIND`/`MARK`), `pg_yaap.enabled = off`, and unsupported plan shapes rejected by `QueryBinder` or `PlanCapabilityValidator` (`src/postgres/binding/`) stay on PostgreSQL **before** registration. Once an `OptimizerPlanBundle` / query state is registered, any failure raises `ereport(ERROR)` immediately — never fall back silently to PostgreSQL.
3. **Engine Core, Optimizer & PostgreSQL Host boundary (`src/core/`, `src/optimizer/` vs `src/postgres/`):**
   - `src/core/` (`libyaap_core.a`) owns `LogicalType`, `PhysicalType`, `TypeRegistry`, `FunctionRegistry`, `BoundFunction`, `DataChunk<2048>` (`vector/data_chunk.hpp`), `agg_state_kernels` (`functions/kernels/agg_state_kernels.hpp`), and `ExprProgram` / `ExprExecutor` / `ExprCompiler`. `src/optimizer/` (`libyaap_optimizer.a`) owns logical/physical planning, decorrelation, `StatsProvider`, `rules/`, and DP join ordering. Neither `src/core/` nor `src/optimizer/` may include PostgreSQL headers, `Oid`, `Datum`, `FuncExpr`, `OpExpr`, or `PG_VERSION_NUM` (enforced by `scripts/check_layer_deps.sh` / Meson `pg_yaap_layer_deps`).
   - `src/postgres/` owns PostgreSQL catalog/type/function binding (`TypeBinder`, `FunctionBinder`, `QueryBinder`, `PgStatsProvider`, `PlanCapabilityValidator`, `PgEdgeCodec`, `PgScalarFunction`), version/GUC/allocator/exception compatibility (`compat/`), and top-level extension hooks (`extension/`). `PG_VERSION_NUM` and `fmgroids.h` are restricted to lower `src/postgres/` (excluding `extension/`), and lower `src/postgres/` must not depend on `src/executor/`.
   - Keep optimizer structure, query-graph/DP join ordering, and rule responsibilities aligned with DuckDB; fix optimizer discrepancies in `src/optimizer/`, not via workarounds in `PipelineCompiler` or `EXPLAIN`.
4. **NUMERIC semantics:** Declared `NUMERIC(p, s)` preserves its `(p, s)` typmod; unconstrained `NUMERIC` defaults to `(18, 3)` (`kDefaultNumericPrecision = 18`, `kDefaultNumericScale = 3` / `DEFAULT_NUMERIC_SCALE = 3`, `LogicalType::Decimal(18, 3)`). Columns with `precision <= 18` use scaled `int64_t` on scan/expression hot paths with automatic runtime overflow promotion to 128-bit (`__int128` / `NumericWideInt`) in arithmetic; `SUM`/`AVG` accumulators use 128-bit integers internally; wider decimals (`precision > 18`, up to 38) use `INT128` / `Wide128` (interpreter-only, no LLVM deform JIT). Minor rounding differences vs PG exact `NUMERIC` are intentional. `EXTRACT()` follows PostgreSQL: it reports `second`/`epoch` with six decimals and the monotonic units (`year`, `epoch`) of an infinite date/timestamp as NUMERIC `±Infinity`. DECIMAL carries PostgreSQL's special NUMERIC values (`-Infinity`, `Infinity`, `NaN`) in both banks as integer codes just outside the finite range (`kDecimalInfinity`, `kDecimalNaN`, `src/core/types/decimal.hpp`), so the plain integer order is PostgreSQL's order: `MIN`/`MAX`, sorts, `GROUP BY`/`DISTINCT`, hash joins and comparisons need no special handling, while arithmetic, casts and `SUM`/`AVG` (as aggregates and as window functions) apply PostgreSQL's rules. A DECIMAL kernel takes its special-aware path only for a batch that may hold such a value, decided once per batch by the query-wide marker `decimal_special::Seen()` and the per-vector property `EvalBatchArena::DecimalMayHaveSpecial()`, which the producers of a vector maintain (the tuple deform, the kernels, aggregate and window outputs); the default is "may", and `DecimalWiden()` must be used wherever a 64-bit-bank DECIMAL is read in the 128-bit bank.
5. **C/C++ & hook boundary (`src/postgres/extension/`):**
   - Keep pure C hook files in `src/postgres/extension/` only (`pg_yaap.c`, `guc.c`, `state.c`); `src/core/`, `src/optimizer/`, lower `src/postgres/`, and `src/executor/` are C++17.
   - `ExecutorStart_hook` runs `prev_ExecutorStart` / `standard_ExecutorStart` first and **must early-out when `IsParallelWorker()` is true** (workers enter via `pipeline_worker_main.cpp`).
6. **Memory allocation & cross-process lifetime model:**
   - **Never use raw `new` / `delete` / `malloc` / `free`** for query-lifetime or cross-process state (except isolated non-PG resources such as `dlopen`/ORC JIT handles tracked by explicit proc-exit/query-end callbacks). All runtime memory belongs to one of three domains:
     1. **Backend `MemoryContext` (`src/executor/common/memory.hpp`)**: Allocate executor/host C++ objects and STL containers in explicit per-query or per-epoch contexts (`state->context`, `leader_mcxt`, `worker_mcxt`, `epoch_mcxt`) using `PgMemoryContextObject`, `PgMemoryContextAllocator<T>`, `PgVector<T>`, `PgUnorderedMap<...>`, and `AllocatePgShared<T>()`. Short-lived PG `FunctionCallInvoke` evaluations (`PgScalarFunction`) must execute inside a dedicated scratch `MemoryContext` that is periodically `MemoryContextReset()`'d so detoasted/varlena temporaries do not accumulate across batches.
     2. **Core host-pluggable allocator (`src/core/vector/data_chunk.hpp` + `src/postgres/compat/pg_chunk_allocator.hpp`)**: `src/core/` remains PG-free by routing 64B-aligned `DataChunk<2048>` column banks, `ChunkByteArena`, `ExprScratchBank`, `CoreHostObject`, and `CoreHostVector<T>` through `ChunkAllocatorOps`. `_PG_init` (`pg_yaap_init_host_adapter()`) and bgworker startup call `RegisterPgChunkAllocator()` to bind allocations to `MemoryContextAllocAligned` / `pfree` (with aligned C++ heap fallback in standalone core unit tests).
     3. **Cross-process shared memory (DSM / DSA + budgeted `YaapBufferSharedState`)**: Processes **never** share C++ objects, vtables, or `palloc` pointers. Fixed control blocks (`PipelineSharedControl`, `DsmTaskQueue`) live in query DSM (`shm_toc`); immutable static plan metadata (pipeline DAG, operator descriptors, schemas, layouts, compiled `ExprProgram`s) is packed into `CompiledPlanArena` (`FrozenCompiledPlan` using `RelOffset` / `RelSlice<T>`) and published as a single 64B-aligned DSA block (`PublishPlanImage`), while mutable per-execution shared channel payloads and runtime filters live in `dsa_area` referenced strictly by `dsa_pointer`; bulk operator buffers (`TupleDataCollection`, hash tables, sort/window/agg arenas) go through `YaapBufferSharedState` (`src/executor/buffer_manager/`) enforcing `pg_yaap.memory_limit` / `memory_soft_limit` with spill-to-`SharedFileSet`.
   - **Destructor vs. `MemoryContextDelete` ordering:** `PgVector` / `CoreHostVector` / `DataChunk` destructors call `pfree()`, which dereferences the chunk's owning `MemoryContext` header. Always destroy C++ containers **before** deleting their `MemoryContext` (e.g., declare `LeaderMemoryContextGuard` *before* containers so its destructor runs *after* theirs). Inside `PG_CATCH`, **never** `MemoryContextDelete` a child context if outer stack frames still hold C++ containers allocated from it — `PG_RE_THROW` longjmps over destructors anyway, and parent/transaction abort cleanup reclaims the context safely.
7. **C++ exceptions & PostgreSQL `ereport` / `siglongjmp` interop (`src/postgres/compat/pg_cpp_guard.hpp`):**
   - **Two hard rules:** (a) PostgreSQL `ereport(ERROR)` (`siglongjmp`) must **never** jump across active stack frames with non-trivial C++ destructors (`std::unique_ptr`, `PgVector`, `DataChunk`, RAII handles); (b) C++ exceptions must **never** escape across `extern "C"` hooks, bgworker entry points, or `PG_TRY` boundaries into PostgreSQL C frames.
   - **Calling PG C APIs from C++ (`InvokePgKernelCall` + RAII guards):** Wrap any PostgreSQL C call that may `ereport(ERROR)` (relcache/syscache lookups, `fmgr_info`, `FunctionCallInvoke`, coercions, catalog queries) inside `InvokePgKernelCall([&] { ... })` — an isolated `PG_TRY` frame with **zero** non-trivial C++ locals on stack. On `PG_CATCH`, it copies `ErrorData` into `TopMemoryContext`, runs `FlushErrorState()`, exits `PG_END_TRY()` to restore `PG_exception_stack`, and throws `PgKernelErrorException` so surrounding C++ frames and RAII wrappers (`ScopedRelation`, `ScopedSysCacheTuple`, `ScopedPgList`, `ScopedPallocPtr`) unwind cleanly.
   - **Crossing `extern "C"` / hook / worker boundaries (`InvokeWithCppToPgBridge`):** Wrap every C++ entry called from C or outer `PG_TRY` (`execute.cpp`, `optimizer_registry.cpp`, `pipeline_leader.cpp`, `pipeline_worker_main.cpp`) in `InvokeWithCppToPgBridge([&] { ... })`. It catches `PgKernelErrorException` (re-staging `ErrorData` into `ErrorContext` and calling `ReThrowError` via `ReThrowTopMemoryErrorData` to preserve the exact PG SQLSTATE, message, detail, hint, and cursor position), `yaap::core::CoreEvalError` (`MapCoreErrorToPgSqlState`), `std::bad_alloc` (`ERRCODE_OUT_OF_MEMORY`), `std::length_error` (`ERRCODE_PROGRAM_LIMIT_EXCEEDED`), and `std::exception`, invoking `ReThrowError` / `ereport(ERROR)` **strictly after** the `catch` clause (`__cxa_end_catch`) and all C++ locals have finished destructing.
   - **Outer `PG_TRY` / `PG_CATCH` teardown:** Keep only `volatile` / POD handles across outer `PG_TRY` blocks (in `pg_yaap.c`, `pipeline_leader.cpp`, `pipeline_worker_main.cpp`), and explicitly release non-`MemoryContext` resources (`SignalShutdownAndWait`, `DestroyRuntimeDsm`, `pg_yaap_proc_exit_release_jit_contexts`, `decimal_special::Detach`) under `HOLD_INTERRUPTS()` before `ReThrowError` / `PG_RE_THROW()`.

---

## Repository Skeleton

| Component | Path | Responsibility |
|---|---|---|
| Engine Core | `src/core/` | `libyaap_core.a`: `types/`, `util/`, `vector/` (PG-free `DataChunk<2048>` & pluggable `ChunkAllocatorOps`), `functions/` (`agg_state_kernels.hpp`, vectorized kernels), `expression/` (`EvalBatchArena` / `ExprProgram` / `ExprExecutor` / `ExprCompiler`) |
| Optimizer | `src/optimizer/` | `libyaap_optimizer.a`: logical/physical operators, binder/planner & decorrelation (`planner/`), `StatsProvider`, `rules/` (predicate pushdown, DP join order, CSE, limits, projections) |
| PostgreSQL Host & Hooks | `src/postgres/` | `compat/` (`pg_compat.h`, `pg_yaap_postgres.h`, `pg_yaap_guc.h`, `pg_cpp_guard.hpp`, `pg_chunk_allocator.hpp`), `types/` (`TypeBinder`, `PgEdgeCodec`), `functions/` (`FunctionBinder`, `PgScalarFunction`), `catalog/` (`PgStatsProvider`), `binding/` (`QueryBinder*`, `PlanCapabilityValidator`, `OptimizerPlanBundle`), and top-level `extension/` (`pg_yaap.c`, `guc.c`, `optimizer_registry.cpp`, `execute.cpp`, `state.c`) |
| Vector & Storage Runtime | `src/executor/` | `common/` (`memory`, `pipeline_types`, `query_state`, `cancel`), `vector/` (`pg_data_chunk.hpp`, tuple deform + optional `yaap_llvmjit` provider), `buffer_manager/` (`YaapBufferSharedState`, segment/page arenas, spill store), `row_store/` (`TupleDataLayout`, `TupleDataCollection`, `AggregateHashTable`) |
| Pipeline & Operator Runtime | `src/executor/` | `compiler/` (`PipelineCompiler`, direct `FrozenCompiledPlan` lowering, `yaap_recursive_executor`), `runtime/` (`PublishPlanImage` / Event DAG `TaskScheduler`, `DsmTaskQueue`, `PipelineLeader`, bgworker `main`), `operators/` (`scan/`, `filter_proj/`, `aggregate/`, `join/`, `sort_window/`, `sink/`) |
| Tests & Scripts | `tests/`, `scripts/` | Meson C++ unit tests & `pg_yaap_layer_deps` (`scripts/check_layer_deps.sh`), Python integration suites |

Detailed runtime & IPC design: `docs/pipeline_runtime.md` · GUC reference: `docs/configuration.md` · Testing guide: `docs/testing.md`.

---

## Build & Test

```bash
# Configure / compile / install (from PG build or standalone meson dir)
meson compile -C build
meson install -C build --only-changed
meson test -C build --print-errorlogs
```
