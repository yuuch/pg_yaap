# Testing Guide

`pg_yaap` has Meson C++ unit/layer checks, Python integration suites ([`scripts/run_integration_tests.py`](../scripts/run_integration_tests.py)), and release-qualification / SQLsmith suites ([release_qualification.md](release_qualification.md)).

## 1. C++ Unit Tests & Layer Checks (Meson)

```bash
meson test -C build --print-errorlogs
```

Targets in [`tests/meson.build`](../tests/meson.build) (**11** C++ unit/layer-dep tests):
- `pg_yaap_core_unit` — core vector/type/expression kernels and optimizer checks
- `pg_yaap_execution_trace_unit` — trace ring buffers, overflow, abnormal exit, and JSON export
- `pg_yaap_pipeline_task_queue` — cross-process `DsmTaskQueue` in `mmap` memory
- `pg_yaap_pipeline_event_dag` — Event DAG validation, coalescing, shared-sink guard, abort safety
- `pg_yaap_data_chunk_vector_unit` — `DataChunk` vector runtime and filters
- `pg_yaap_compiled_plan_arena_unit` — `CompiledPlanArena` alignment, `RelSlice<T>` bounds, freeze invariants
- `pg_yaap_release_qual_core_compiler_unit` — `FrozenCompiledPlan` relocation, multi-worker attach, chunk boundaries
- `pg_yaap_prefix_sort_unit` — normalized key encoding, Radix/3-way Introsort, `PrefixLoserTree`
- `pg_yaap_executor_infra_unit` — `TupleDataLayout` / `TupleDataCollection` infrastructure
- `pg_yaap_deform_pic_jit_unit` *(JIT only)* — LLVM deform PIC JIT codegen and execution
- `pg_yaap_layer_deps` — `scripts/check_layer_deps.sh` static dependency enforcement

Non-installed helper/bench targets: `yaap_segment_selftest` (loaded by `tests/memory_runtime.py`), `yaap_kernel_bench`, and `yaap_decimal_special_bench`.

## 2. Python Integration Suites

Start PostgreSQL (15–19) with enough worker slots (several suites use 12 workers; `pipeline_scheduling.py --queue-pressure` needs `>= 65`):

```bash
pg_ctl -D /path/to/data -l server.log -w start -o \
  "-p 55432 -k /tmp -c listen_addresses='' -c shared_buffers=256MB -c max_worker_processes=32 -c max_parallel_workers=12"
```

| Env Var | Default / Example | Purpose |
|---|---|---|
| `PSQL` / `YAAP_LIBRARY` | `/path/to/psql`, `pg_yaap.{so,dylib}` | Target `psql` and shared module for `LOAD` |
| `YAAP_SELFTEST_LIBRARY` | `build/tests/yaap_segment_selftest.{so,dylib}` | Override for `tests/memory_runtime.py` |
| `PGHOST`, `PGPORT`, `PGUSER`, `PGDATABASE` | `/tmp`, `55432`, `postgres`, `postgres` | Standard `libpq` settings |
| `YAAP_TEST_OUTPUT` / `YAAP_TEST_MEMORY` | `artifacts/...` / `64MB` | Artifact dir / tight-memory override |

```bash
python3 scripts/run_integration_tests.py --suite full      # inventory + 2 unit + 29 integration + RQ smoke
python3 scripts/run_integration_tests.py --suite compat    # inventory + 2 unit + 14 compatibility suites
python3 scripts/run_integration_tests.py --suite unit      # inventory + 2 pure Python unit suites (no PG)
python3 scripts/run_integration_tests.py --suite rq-smoke  # inventory + Release Qualification smoke gate
python3 scripts/run_integration_tests.py --check-inventory # verify all top-level tests/*.py are registered
```

Key suites under `tests/`:
- **Correctness & semantics:** `phase0_correctness.py`, `core_host_adapter.py`, `decimal_special_values.py` (`±Inf`/`NaN` in both banks), `delim_reuse.py`, `read_stream.py`, `query_routing.py`, `cpp_pg_memory_exception_safety.py`, `force_routing_diff_regressions.py`.
- **Operators & memory:** `unified_sort_window_regression.py`, `hybrid_hash_join.py`, `right_outer_hash_join.py`, `index_bitmap_scan.py`, `memory_runtime.py` (`64MB` vs `8GB` budgets, requires `yaap_segment_selftest`).
- **Runtime, harness unit & tooling:** `jit_provider.py`, `pipeline_scheduling.py` (`--queue-pressure`), `pipeline_stage_plans.py`, `pipeline_stage3_4.py`, `execution_trace.py` (`--abnormal`, `--tpch`), `test_sqlsmith_diff_unit.py`, `test_rq_issue_reporter_unit.py`, `tpch22_worker12.py` (standalone, needs `QUERY_DIR` + `PGDATABASE=tpch`).

## 3. CI & Extended Verification

- **PR / Push ([`pg_yaap-ci.yml`](../.github/workflows/pg_yaap-ci.yml)):** Ubuntu 24.04 PGDG PostgreSQL 19 — `build-llvm` (`-Dbuildtype=release -Ddebug=true`, 11 Meson + `--suite full` unified Python unit, 29 integration suites, and Release Qualification smoke gate), `clang-build-check` (`-Dwerror=true`, 11 Meson + `--suite unit`), plus `pg-compat-matrix` (`-Dwerror=true`, 11 Meson + `--suite compat` + `shared_preload_libraries` smoke) across PG 15/18 on host/executor/test/build PRs and PG 15–18 on `main` pushes.
- **Release Qualification & Nightly SQLsmith:** [`release-qualification.yml`](../.github/workflows/release-qualification.yml) (daily scheduled & manual on PG 19: deterministic, TLP, MVCC, spill, fault injection, ASan+UBSan, with deduplicated issue reporting) and [`nightly-sqlsmith.yml`](../.github/workflows/nightly-sqlsmith.yml) (16-shard fuzzing on PG 19).
- **SQLLogicTest Differential ([`slt-differential.yml`](../.github/workflows/slt-differential.yml)):** Sharded differential runs against PG 19 across RisingWave, DataFusion, DuckDB, and SQLite corpora (`core` 7-shard / `full` 20-shard).
