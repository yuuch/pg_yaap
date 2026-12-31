# pg_yaap Release Qualification Guide

Correctness-and-reliability gate (no performance benchmarking) using native PostgreSQL (`pg_yaap.enabled = off`) as the oracle. Suites live under `tests/release_qualification/` plus `tests/release_qual_core_compiler_unit.cpp`.

## Modules

| Module | File | Coverage |
|---|---|---|
| `unit` | `tests/release_qual_core_compiler_unit.cpp` + Meson tests | `FrozenCompiledPlan` relocation, multi-worker attach, `DataChunk<2048>` boundaries, optimizer/agg/Event DAG/DSM queue invariants |
| `corpus` | `corpus/deterministic_corpus.py` | Boundary row counts (`0/1/2047/2048/2049/4097`), type extremes (`NaN`, `±Inf`, `-0.0`, `INT8`, `NUMERIC`), 3VL/`CASE`, TOAST/HOT, joins, windows, CTEs/recursive CTEs, SQLSTATE parity, expected fallbacks, mini TPC-H |
| `random` | `random_sql.py` | Seeded differential SQL + TLP metamorphic checks + mode invariance (`workers=1/2/4`, `jit=off/auto`) |
| `mvcc` | `test_mvcc_isolation.py` | Multi-session `READ COMMITTED`/`REPEATABLE READ`/`SERIALIZABLE`, uncommitted DML, `SAVEPOINT`, HOT/TOAST + `VACUUM` |
| `parallel_spill` | `test_parallel_spill_reliability.py` | Worker invariance (`1/2/4/8`), tight spill (`memory_limit=16` MB / 75% soft limit), temp-file cleanup, concurrent readers + writer |
| `fault_injection` | `test_fault_injection.py` | Div-by-zero, overflow, invalid cast, `statement_timeout`, `pg_cancel_backend`, `lock_timeout`, post-abort `ROLLBACK` recovery |
| `extension_stability` | `test_extension_stability.py` | `PREPARE`/`EXECUTE` (`force_generic_plan`) + DDL invalidation, non-superuser RLS fallback, repeated-run stability & log checks |
| `sanitizers` | `run_sanitizers.py` | Isolated `build-asan-ubsan` Meson build & C++ unit tests under ASan + UBSan |

## Running Locally

```bash
python3 -m tests.release_qualification.run_qualification --profile smoke
python3 -m tests.release_qualification.run_qualification --profile pr --minimize-failures
python3 -m tests.release_qualification.run_qualification \
  --profile release --seed 20261209 --minimize-failures --output-dir build/release_qualification_results
python3 -m tests.release_qualification.run_qualification --modules mvcc,fault_injection
```

## Classification & Artifacts

Each differential test runs `EXPLAIN (COSTS OFF)` and is classified as:
- **Pass:** `YAAP_PASS`, `EXPECTED_FALLBACK`
- **Fail (blocks gate):** `YAAP_WRONG_RESULT`, `YAAP_ERROR_MISMATCH`, `UNEXPECTED_FALLBACK` (declared supported in `tests/release_qualification/feature_manifest.json`), `FALLBACK_ERROR`, `CRASH`, `HANG`, `TIMEOUT`, `INVALID_TEST_CASE`

Outputs under `--output-dir`: `RELEASE_QUALIFICATION_REPORT.md`, `summary.json`, `junit.xml`, `failures/<case_id>/` (`repro.sql`, `case.json`, `postgres_log_tail.txt`), and `regressions/<case_id>.sql` (with `--minimize-failures`).

## Nightly SQLsmith Differential Fuzzing

[`.github/workflows/nightly-sqlsmith.yml`](../.github/workflows/nightly-sqlsmith.yml) runs twice daily (`10:15 UTC` / `16:15 UTC`, plus `workflow_dispatch`) streaming vanilla `anse1/sqlsmith --dry-run` mixed workloads (`SELECT`, `WITH`, `FOR UPDATE`, DML/`RETURNING`, `MERGE`, `TABLESAMPLE`, catalog queries) into [`tests/release_qualification/sqlsmith_diff.py`](../tests/release_qualification/sqlsmith_diff.py) inside rolled-back transactions against `pg_yaap.enabled = off` vs `on`.

| Matrix Group (`270 min`/shard, `16` shards) | Shards |
|---|---|
| Core Release (`force`, `strict`, `memory_limit=256`) | `force_strict_w1` (`jit=off`), `force_strict_w2`, `force_strict_w4`, `force_strict_w4_nojit` |
| Tight Spill (`force`, `memory_limit=16`) | `force_spill_strict_w1`, `force_spill_strict_w4`, `force_spill_bounded_w2`, `force_spill_bounded_w4` |
| Debug + Assertions (`debug`, `jit=off`) | `debug_strict_w2`, `debug_strict_w4_spill` (`16` MB), `debug_bounded_w2`, `debug_catalog_w2` |
| Bounded / Catalog / `auto` (`256` MB) | `force_bounded_w2`, `force_bounded_w4`, `force_catalog_release_w4`, `auto_strict_w4` |

Failures are minimized via `credativ/sqlreduce` (with built-in structural fallback), crashes capture `gdb` backtraces and restart the cluster, and [`scripts/report_sqlsmith_issues.py`](../scripts/report_sqlsmith_issues.py) files up to 10 deduplicated `sqlsmith` issues per run (fingerprint-tagged).

```bash
python3 -m tests.release_qualification.sqlsmith_diff \
  --sql-file path/to/mixed_queries.sql --routing-mode force --output-dir build/sqlsmith_local
```
