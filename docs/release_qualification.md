# pg_yaap Release Qualification Guide

This framework evaluates whether a `pg_yaap` commit meets correctness and reliability standards prior to release. It is strictly focused on **correctness and reliability** (no performance benchmarking) and uses PostgreSQL's native execution engine (`pg_yaap.enabled = off`) as the primary correctness oracle.

## Architecture & Modules

All qualification suites live under `tests/release_qualification/` alongside the C++ unit test `tests/release_qual_core_compiler_unit.cpp`:

| Module | File | Coverage |
| --- | --- | --- |
| `unit` | `tests/release_qual_core_compiler_unit.cpp` + existing Meson tests | `FrozenCompiledPlan` relocation & immutability, multi-worker attach, `DataChunk<2048>` boundaries (`0..2N+1`), optimizer rewrites, aggregate combine invariance, Event DAG, DSM task queue |
| `corpus` | `tests/release_qualification/corpus/deterministic_corpus.py` | Empty/1-row/chunk-boundary (`2047/2048/2049/4097`) tables, type extremes (`NaN`, `±Inf`, `-0.0`, `INT8` min/max, `NUMERIC(18,3)` & `(38,6)`), 3VL & `CASE` short-circuit, TOAST/HOT, wide tables, all join types, windows, CTEs/recursive CTEs, error SQLSTATE parity, expected fallbacks, mini TPC-H correctness queries |
| `random` | `tests/release_qualification/random_sql.py` | Seeded SQL differential generator + Ternary Logic Partitioning (TLP) metamorphic checks + execution-mode invariance (`workers=1 vs 4`, `jit=off vs auto`, `hash_join_partition_probe=off vs on`) |
| `mvcc` | `tests/release_qualification/test_mvcc_isolation.py` | Deterministic multi-session `READ COMMITTED`, `REPEATABLE READ`, `SERIALIZABLE`, uncommitted DML invisibility, `COMMIT`/`ROLLBACK`/`SAVEPOINT`, HOT/TOAST + `VACUUM` + multi-worker snapshot consistency |
| `parallel_spill` | `tests/release_qualification/test_parallel_spill_reliability.py` | Worker invariance (`1/2/4/8`), tight-budget Spill (`memory_limit=64`, `memory_soft_limit=1`) for Hash Join / Hash Aggregate / Sort, temp-file cleanup, concurrent readers + DML writer |
| `fault_injection` | `tests/release_qualification/test_fault_injection.py` | Disposable cluster fault injection: div-by-zero, int8 overflow, invalid cast, `statement_timeout`, active `pg_cancel_backend`, `lock_timeout`, same-session post-abort `ROLLBACK` recovery |
| `extension_stability` | `tests/release_qualification/test_extension_stability.py` | `PREPARE`/`EXECUTE`/`DEALLOCATE` (`force_generic_plan`) + DDL invalidation, non-superuser RLS fallback safety, repeated execution stability loop with temp-file & server-log checks |
| `sanitizers` | `tests/release_qualification/run_sanitizers.py` | Isolated `build-asan-ubsan` Meson build & C++ unit tests under AddressSanitizer + UndefinedBehaviorSanitizer |

## Running Locally

```bash
# 1. Fast Smoke profile (~15-30s)
python3 -m tests.release_qualification.run_qualification --profile smoke

# 2. PR Qualification profile
python3 -m tests.release_qualification.run_qualification --profile pr --minimize-failures

# 3. Full Release Qualification (includes ASan + UBSan)
python3 -m tests.release_qualification.run_qualification \
  --profile release \
  --seed 20261209 \
  --minimize-failures \
  --output-dir build/release_qualification_results

# 4. Run a single module
python3 -m tests.release_qualification.run_qualification --modules mvcc,fault_injection
```

## Execution Path Classification (10-Category Taxonomy)

Every SQL differential test is checked with `EXPLAIN (COSTS OFF)` under YAAP and classified into one of:

- **Passing**: `YAAP_PASS`, `EXPECTED_FALLBACK`
- **Failing (blocks Release Gate)**: `YAAP_WRONG_RESULT`, `YAAP_ERROR_MISMATCH`, `UNEXPECTED_FALLBACK`, `FALLBACK_ERROR`, `CRASH`, `HANG`, `TIMEOUT`, `INVALID_TEST_CASE`

An unexpected fallback on a feature declared supported in `tests/release_qualification/feature_manifest.json` fails the Release Gate rather than silently passing via PostgreSQL fallback.

## Artifacts & Failure Triage

Each run writes to `--output-dir`:
- `RELEASE_QUALIFICATION_REPORT.md` — human-readable report & Release Gate verdict (`PASS` / `FAIL` / `INCOMPLETE`)
- `summary.json` — machine-readable results and metadata
- `junit.xml` — JUnit XML for GitHub Actions / CI dashboards
- `failures/<case_id>/` — standalone `repro.sql`, `case.json`, and `postgres_log_tail.txt`
- `regressions/<case_id>.sql` — auto-minimized SQL regression cases (when `--minimize-failures` is enabled)
