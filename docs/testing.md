# Testing Guide

`pg_yaap` includes Meson C++ unit/layer-dependency tests, standalone Python integration suites orchestrated by [`scripts/run_integration_tests.py`](../scripts/run_integration_tests.py), and release-qualification / differential fuzzing suites ([Release Qualification Guide](release_qualification.md)).

## 1. C++ Unit Tests & Layer Checks (Meson)

Defined in [`tests/meson.build`](../tests/meson.build):

```bash
meson test -C build --print-errorlogs
```

Included targets (**11 total** with JIT enabled; **10** when `-Djit=disabled`):
- `pg_yaap_core_unit` (`tests/yaap_core_unit.cpp`): core vector/type/expression kernels and optimizer unit checks.
- `pg_yaap_execution_trace_unit` (`tests/execution_trace_unit.cpp`): shared-memory trace buffers, overflow accounting, abnormal exit handling, and JSON export.
- `pg_yaap_pipeline_task_queue` (`tests/pipeline_task_queue.cpp`): cross-process `DsmTaskQueue` correctness using PostgreSQL atomics in `mmap` memory.
- `pg_yaap_pipeline_event_dag` (`tests/pipeline_event_dag.cpp`): `TaskScheduler` explicit Event DAG validation (cycles, bounds, duplicate-edge coalescing, shared-sink guard, multi-process fan-in/fan-out, and abort safety).
- `pg_yaap_data_chunk_vector_unit` (`tests/data_chunk_vector_unit.cpp`): `DataChunk` vector runtime and filter execution checks.
- `pg_yaap_compiled_plan_arena_unit` (`tests/compiled_plan_arena_unit.cpp`): `CompiledPlanArena` alignment, `RelSlice<T>` bounds, and freeze invariants.
- `pg_yaap_release_qual_core_compiler_unit` (`tests/release_qual_core_compiler_unit.cpp`): `FrozenCompiledPlan` relocation, multi-worker attach, `DataChunk<2048>` boundaries, and compiler/optimizer invariants.
- `pg_yaap_prefix_sort_unit` (`tests/prefix_sort_unit.cpp`): `PrefixSort` normalized key encoding, Radix/3-way Introsort, and `PrefixLoserTree` boundary checks.
- `pg_yaap_executor_infra_unit` (`tests/executor_infra_unit.cpp`): `TupleDataLayout` / `TupleDataCollection` and executor infrastructure unit checks.
- `pg_yaap_deform_pic_jit_unit` (`tests/deform_pic_jit_unit.cpp`, built when `yaap_llvmjit` is enabled): LLVM deform PIC JIT codegen and execution checks.
- `pg_yaap_layer_deps` (`scripts/check_layer_deps.sh`): enforces static dependency boundaries across `src/core/`, `src/optimizer/`, `src/executor/`, and `src/postgres/`.

Additional non-installed test/benchmark targets built alongside tests:
- `yaap_segment_selftest` (`tests/yaap_segment_selftest.cpp`): test-only PostgreSQL C module loaded by `tests/memory_runtime.py` to exercise shared segment and spill lifecycles without shipping test code in `pg_yaap.so`.
- `yaap_kernel_bench` and `yaap_decimal_special_bench`: kernel microbenchmarks (with and without special `NUMERIC` values).

## 2. Python Integration Suites

All Python integration suites use only the Python 3 standard library and `psql` subprocesses against a running PostgreSQL 18 instance.

### Environment Variables

| Variable | Default / Example | Description |
|---|---|---|
| `PSQL` | `/path/to/psql` | Path to the `psql` binary matching the target PostgreSQL install. |
| `YAAP_LIBRARY` | `/path/to/pg_yaap.so` (or `.dylib`) | Shared module path passed to `LOAD '...'`. |
| `YAAP_SELFTEST_LIBRARY` | `build/tests/yaap_segment_selftest.{so,dylib}` | Optional override path to the test-only `yaap_segment_selftest` module used by `tests/memory_runtime.py`. |
| `PGHOST`, `PGPORT`, `PGUSER`, `PGDATABASE` | `/tmp`, `55432`, `postgres`, `postgres` | Standard `libpq` connection parameters read by `psql`. |
| `YAAP_TEST_OUTPUT` | `artifacts/...` | Output directory for trace JSONs and regression artifacts. |
| `YAAP_TEST_MEMORY` | `64MB` | Overrides the tight shared-memory budget used by `tests/memory_runtime.py`. |

### Required Server Settings

Because several suites run `pg_yaap.parallel_max_workers = 12` (and `pipeline_scheduling.py --queue-pressure` requests 65 workers), start the PostgreSQL server with sufficient worker slots:

```bash
pg_ctl -D /path/to/data -l server.log -w start -o \
  "-p 55432 -k /tmp -c listen_addresses='' -c shared_buffers=256MB -c max_worker_processes=32 -c max_parallel_workers=12"
```

### Representative Suites and Coverage

| Script | Coverage | Notes / Flags |
|---|---|---|
| [`tests/jit_provider.py`](../tests/jit_provider.py) | Optional LLVM JIT provider loading, fallback on missing/broken provider, `pg_yaap.jit = required` errors | Supports `--broken-provider <path>` and `--expect-unavailable`. |
| [`tests/phase0_correctness.py`](../tests/phase0_correctness.py) | Core SQL correctness differential suite against PostgreSQL | Included in both `full` and `no-llvm` CI suites. |
| [`tests/core_host_adapter.py`](../tests/core_host_adapter.py) | Core/host type & expression adapter parity across types, casts, `CASE`/`COALESCE`/`NULLIF`, and joins | Uses `YAAP_LIBRARY`, `PSQL`, `PG*`. |
| [`tests/unified_sort_window_regression.py`](../tests/unified_sort_window_regression.py) | Unified `PrefixSort`, parallel `ExecOrder`, `ExecTopN`, `ExecWindow`, `ExecStreamingWindow`, and ordered-set aggregates | Compares results against PostgreSQL. |
| [`tests/hybrid_hash_join.py`](../tests/hybrid_hash_join.py) | Resumable INNER/SEMI/ANTI/LEFT Hybrid Hash Join across 1/4/12 workers, all/partial/no-resident batches, compound & string keys, chained hybrids, cancel-reuse | Uses `YAAP_LIBRARY`, `PSQL`, `PG*`. |
| [`tests/right_outer_hash_join.py`](../tests/right_outer_hash_join.py) | RIGHT / swapped LEFT outer joins, NULL extensions, spilled build segments, cancel-reuse | Uses `YAAP_LIBRARY`, `PSQL`, `PG*`. |
| [`tests/memory_runtime.py`](../tests/memory_runtime.py) | Segment selftest, aggregate, join, order-strings, residual joins, and independent branches under tight `64MB` vs `8GB` budgets across 4/12 workers | `YAAP_TEST_MEMORY` overrides budget; loads `yaap_segment_selftest`. |
| [`tests/pipeline_scheduling.py`](../tests/pipeline_scheduling.py) | Logical task identities and exactly-once completion across 1 and 4 workers | Pass `--queue-pressure` to exercise 65 workers against the 64-slot queue (`max_worker_processes >= 65` required). |
| [`tests/pipeline_stage_plans.py`](../tests/pipeline_stage_plans.py) | Operator stage plans (`COMBINE`/`FINALIZE`/`OPERATOR_WORK`) for hash agg, perfect-hash agg, join, cross-product, and independent branches | Compares results against PostgreSQL. |
| [`tests/execution_trace.py`](../tests/execution_trace.py) | Trace off/basic/detail, single/multi-worker, multi-pipeline deps, fan-in, security/permission errors, concurrent sessions, overhead check | Pass `--abnormal` for query cancel & `pg_terminate_backend`; pass `--tpch` when `public.lineitem` exists. |
| [`tests/pipeline_stage3_4.py`](../tests/pipeline_stage3_4.py) | Concurrent `ExecTopN` & `CrossProduct`, Materialize spill/reload, `EXPLAIN`/`EXPLAIN ANALYZE`/cursor boundaries, worker shortage degradation, leak checks | Standalone Stage 3–4 checks. |
| [`tests/query_routing.py`](../tests/query_routing.py) | `pg_yaap.routing_mode = auto` vs `force` admission heuristics and OLTP bypass behavior | Included in both `full` and `no-llvm` CI suites. |
| [`tests/cpp_pg_memory_exception_safety.py`](../tests/cpp_pg_memory_exception_safety.py) | C++ exception / PostgreSQL `ereport` (`siglongjmp`) firewall and `MemoryContext` lifetime safety | Included in both `full` and `no-llvm` CI suites. |
| [`tests/delim_reuse.py`](../tests/delim_reuse.py) | Correlated aggregate result equivalence vs PostgreSQL | Uses isolated schema. |
| [`tests/read_stream.py`](../tests/read_stream.py) | `ReadStream` heap scan with deleted tuples vs PostgreSQL | Uses isolated schema. |
| [`tests/decimal_special_values.py`](../tests/decimal_special_values.py) | NUMERIC `-Infinity` / `Infinity` / `NaN` against PostgreSQL in both DECIMAL banks: arithmetic, comparisons, casts, `EXTRACT`, `SUM`/`AVG`/`MIN`/`MAX`, `GROUP BY`/`DISTINCT`, joins, subqueries, window functions, spills under a tight budget; every planned query must show `Planner: YAAP optimizer` in `EXPLAIN` | 1 and 4 workers. |
| [`tests/tpch22_worker12.py`](../tests/tpch22_worker12.py) | Runs 22 TPC-H queries against a loaded TPC-H database | Requires external `QUERY_DIR` (`q1.sql`..`q22.sql`) and preloaded TPC-H tables (`PGDATABASE=tpch`). |

### Running the Full Integration Suite

```bash
export PSQL=/path/to/psql
export YAAP_LIBRARY=/path/to/pg_yaap.so
export PGHOST=/tmp PGPORT=55432 PGUSER=postgres PGDATABASE=postgres

# Run all 27 CI integration suites (pass --skip-jit-provider if no LLVM provider is configured)
python3 scripts/run_integration_tests.py --suite full

# Or run the 13-suite no-LLVM fallback subset
python3 scripts/run_integration_tests.py --suite no-llvm
```

## 3. GitHub Actions CI & Extended Verification

- **PR / Push CI ([`.github/workflows/pg_yaap-ci.yml`](../.github/workflows/pg_yaap-ci.yml)):** Installs Ubuntu 24.04 PGDG PostgreSQL 18 packages in two jobs:
  - **`build-llvm`**: Installs `postgresql-18` + `postgresql-18-jit`, builds `pg_yaap` + `yaap_llvmjit` (`-Dbuildtype=release -Ddebug=true -Djit=enabled`), runs all 11 Meson tests (`meson test -C build --print-errorlogs`), and executes `python3 scripts/run_integration_tests.py --suite full` (27 Python integration suites).
  - **`build-no-llvm`**: Installs `postgresql-18` without LLVM JIT, builds `pg_yaap` (`-Djit=disabled`), runs all 10 Meson tests, and executes `python3 scripts/run_integration_tests.py --suite no-llvm` (13 Python integration suites, including `jit_provider.py --expect-unavailable`).
- **Release Qualification & Nightly SQLsmith ([`docs/release_qualification.md`](release_qualification.md)):** Deterministic corpus, randomized TLP, MVCC, spill, fault injection, ASan+UBSan (`release-qualification.yml`), and twice-daily 16-shard SQLsmith differential fuzzing (`nightly-sqlsmith.yml`).
- **SQLLogicTest Differential Suite ([`.github/workflows/slt-differential.yml`](../.github/workflows/slt-differential.yml)):** Sharded differential execution against PostgreSQL 18 across RisingWave, DataFusion, DuckDB, and SQLite corpora (`core` 7-shard and `full` 20-shard profiles).
