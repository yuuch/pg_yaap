# pg_yaap — Agent & Developer Skeleton

PostgreSQL extension (targeting PostgreSQL 18+) organized into a 4-module **Core + Optimizer + Executor + PostgreSQL Host** layout (`src/core/`, `src/optimizer/`, `src/executor/`, `src/postgres/`): a PG-independent C++17 core (`libyaap_core.a` with `DataChunk<2048>`, types, scalar/aggregate state kernels, `ExprProgram`/`ExprExecutor`/`ExprCompiler`), a PG-independent DuckDB-inspired C++17 optimizer (`libyaap_optimizer.a`), a parallel vectorized pipeline runtime (`src/executor/`), and a PostgreSQL host layer (`compat/`, `types/`, `functions/`, `catalog/`, `binding/`, and top-level `extension/` hooks for `shared_preload_libraries` or `LOAD 'pg_yaap'`).

---

## Execution Path

```text
PostgreSQL Parser -> pg_yaap_planner_hook (src/postgres/extension/)
  -> QueryBinder / TypeBinder / FunctionBinder (src/postgres/)
  -> LogicalPlanner::Normalize (decorrelation, src/optimizer/)
  -> LogicalOptimizer::Optimize (predicate pushdown, DP join order, CSE, src/optimizer/rules/)
  -> PhysicalPlanner::CreatePlan (YAAP PhysicalOperator tree)
  -> PlanCapabilityValidator (src/postgres/binding/) -> OptimizerPlanBundle
  -> pg_yaap_ExecutorStart -> BuildPipelineFromOptimizerPlan (yaap_opt_translator)
  -> pg_yaap_ExecutorRun   -> pipeline::PgYaapPipelineRun (Event DAG + bgworkers)
```

The optimizer-owned `PhysicalOperator` tree (`OptimizerPlanBundle`) lowered via `yaap_opt_translator` is the **only supported path**. Legacy PG-plan `translator.cpp` is not maintained for new features.

---

## Core Invariants (Must Follow)

1. **No silent fallback:** Non-`SELECT`, DDL, unsupported cursors (`SCROLL`/`HOLD`/`BACKWARD`/`REWIND`/`MARK`), `pg_yaap.enabled = off`, and unsupported plan shapes rejected by `QueryBinder` or `PlanCapabilityValidator` (`src/postgres/binding/`) stay on PostgreSQL **before** registration. Once an `OptimizerPlanBundle` / query state is registered, any failure raises `ereport(ERROR)` immediately — never fall back silently to PostgreSQL.
2. **Engine Core, Optimizer & PostgreSQL Host boundary (`src/core/`, `src/optimizer/` vs `src/postgres/`):**
   - `src/core/` (`libyaap_core.a`) owns `LogicalType`, `PhysicalType`, `TypeRegistry`, `FunctionRegistry`, `BoundFunction`, `DataChunk<2048>` (`vector/data_chunk.hpp`), `agg_state_kernels` (`functions/kernels/agg_state_kernels.hpp`), and `ExprProgram` / `ExprExecutor` / `ExprCompiler`. `src/optimizer/` (`libyaap_optimizer.a`) owns logical/physical planning, decorrelation, `StatsProvider`, `rules/`, and DP join ordering. Neither `src/core/` nor `src/optimizer/` may include PostgreSQL headers, `Oid`, `Datum`, `FuncExpr`, `OpExpr`, or `PG_VERSION_NUM` (enforced by `scripts/check_layer_deps.sh` / Meson `pg_yaap_layer_deps`).
   - `src/postgres/` owns PostgreSQL catalog/type/function binding (`TypeBinder`, `FunctionBinder`, `QueryBinder`, `PgStatsProvider`, `PlanCapabilityValidator`, `PgEdgeCodec`, `PgScalarFunction`), version compatibility (`compat/pg_compat.h` for PG 18+), and top-level extension hooks (`extension/`). `PG_VERSION_NUM` and `fmgroids.h` are restricted to lower `src/postgres/` (excluding `extension/`), and lower `src/postgres/` must not depend on `src/executor/`.
   - Keep optimizer structure, query-graph/DP join ordering, and rule responsibilities aligned with DuckDB; fix optimizer discrepancies in `src/optimizer/`, not via workarounds in `yaap_opt_translator` or `EXPLAIN`.
3. **NUMERIC semantics:** Declared `NUMERIC(p, s)` preserves its `(p, s)` typmod; unconstrained `NUMERIC` defaults to `(18, 3)` (`kDefaultNumericPrecision = 18`, `kDefaultNumericScale = 3` / `DEFAULT_NUMERIC_SCALE = 3`, `LogicalType::Decimal(18, 3)`). Columns with `precision <= 18` use scaled `int64_t` on scan/expression hot paths with automatic runtime overflow promotion to 128-bit (`__int128` / `NumericWideInt`) in arithmetic; `SUM`/`AVG` accumulators use 128-bit integers internally; wider decimals (`precision > 18`, up to 38) use `INT128` / `Wide128` (interpreter-only, no LLVM deform JIT). Minor rounding differences vs PG exact `NUMERIC` are intentional. `EXTRACT()` follows PostgreSQL: it reports `second`/`epoch` with six decimals and the monotonic units (`year`, `epoch`) of an infinite date/timestamp as NUMERIC `±Infinity`. DECIMAL carries PostgreSQL's special NUMERIC values (`-Infinity`, `Infinity`, `NaN`) in both banks as integer codes just outside the finite range (`kDecimalInfinity`, `kDecimalNaN`, `src/core/types/decimal.hpp`), so the plain integer order is PostgreSQL's order: `MIN`/`MAX`, sorts, `GROUP BY`/`DISTINCT`, hash joins and comparisons need no special handling, while arithmetic, casts and `SUM`/`AVG` (as aggregates and as window functions) apply PostgreSQL's rules. A DECIMAL kernel takes its special-aware path only for a batch that may hold such a value, decided once per batch by the query-wide marker `decimal_special::Seen()` and the per-vector property `EvalBatchArena::DecimalMayHaveSpecial()`, which the producers of a vector maintain (the tuple deform, the kernels, aggregate and window outputs); the default is "may", and `DecimalWiden()` must be used wherever a 64-bit-bank DECIMAL is read in the 128-bit bank.
4. **C/C++ & hook boundary (`src/postgres/extension/`):**
   - Keep pure C hook files in `src/postgres/extension/` only (`pg_yaap.c`, `state.c`); `src/core/`, `src/optimizer/`, lower `src/postgres/`, and `src/executor/` are C++17.
   - `ExecutorStart_hook` runs `prev_ExecutorStart` / `standard_ExecutorStart` first (unless optimizer-only `EState` is built by `pg_yaap_start_optimizer_executor`) and **must early-out when `IsParallelWorker()` is true** (workers enter via `pipeline_worker_main.cpp`).
   - Catch or guard C++ scopes with `PG_TRY`/`PG_CATCH` before `ereport(ERROR)` so DSA handles, LLVM JIT contexts, and `MemoryContext`-backed C++ objects do not leak on `longjmp`.
5. **Memory & cross-process state:**
   - Use `state->context` (per-query `MemoryContext`) and `PgMemoryContextAllocator` / `PgVector` / `PgUnorderedMap` — never raw `new`/`malloc` for query-lifetime state.
   - Processes never share C++ objects, virtual tables, or `palloc` pointers. Cross-process payloads live in query DSM/DSA (`dsa_pointer` offsets registered on descriptors in `pipeline_descriptor.cpp`, `one dsa_allocate0 per payload`).

---

## Repository Skeleton

| Component | Path | Responsibility |
|---|---|---|
| Engine Core | `src/core/` | `libyaap_core.a`: `types/`, `util/`, `vector/` (PG-free `DataChunk<2048>` & pluggable `ChunkAllocatorOps`), `functions/` (`agg_state_kernels.hpp`, vectorized kernels), `expression/` (`EvalBatchArena` / `ExprProgram` / `ExprExecutor` / `ExprCompiler`) |
| Optimizer | `src/optimizer/` | `libyaap_optimizer.a`: logical/physical operators, binder/planner & decorrelation (`planner/`), `StatsProvider`, `rules/` (predicate pushdown, DP join order, CSE, limits, projections) |
| PostgreSQL Host & Hooks | `src/postgres/` | `compat/` (`pg_compat.h`, `pg_yaap_postgres.h`), `types/` (`TypeBinder`, `PgEdgeCodec`), `functions/` (`FunctionBinder`, `PgScalarFunction`), `catalog/` (`PgStatsProvider`), `binding/` (`QueryBinder`, `PlanCapabilityValidator`, `OptimizerPlanBundle`), and top-level `extension/` (`_PG_init`, 12 GUCs, hooks, `optimizer_registry`, `execute.cpp`, `state.c`) |
| Vector & Storage Runtime | `src/executor/` | `common/` (`memory`, `pipeline_types`, `query_state`, `cancel`), `vector/` (PG `MemoryContext` `DataChunk` wrapper, tuple deform + LLVM JIT), `buffer_manager/` (`YaapBufferSharedState`, segment/page arenas, spill store), `row_store/` (`TupleDataLayout`, `TupleDataCollection`, `AggregateHashTable`) |
| Pipeline & Operator Runtime | `src/executor/` | `translator/` (`yaap_pipeline_init`, `yaap_opt_translator*`), `runtime/` (`MetaPipeline` / Event DAG `TaskScheduler`, `DsmTaskQueue`, `PipelineLeader`, bgworker `main`), `operators/` (`scan/`, `filter_proj/`, `aggregate/`, `join/`, `sort_window/`, `sink/`) |
| Tests & Scripts | `tests/`, `scripts/`, `sql/`, `expected/` | Meson C++ unit tests & `pg_yaap_layer_deps` (`scripts/check_layer_deps.sh`), `pg_regress` SQL fixtures, Python integration suites |

Detailed runtime & IPC design: `docs/pipeline_runtime.md` · GUC reference: `docs/configuration.md` · Testing guide: `docs/testing.md`.

---

## Build & Test

```bash
# Configure / compile / install (from PG build or standalone meson dir)
meson compile -C build
meson install -C build --only-changed
meson test -C build --print-errorlogs
```
