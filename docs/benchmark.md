# Benchmark Methodology & Records

This document records the controlled environment, shared PostgreSQL server configuration, engine parameters, known correctness/stability caveats, and results for the TPC-H (SF10 / SF100) and TPC-DS (SF10 / SF100) benchmarks referenced in the README.

---

## 1. Hardware & Software Environment

| Component | Value |
|---|---|
| **Host** | MacBook Pro (`Mac16,8`), Apple M4 Pro (14 cores: 10 Performance + 4 Efficiency) |
| **System RAM** | 24 GB unified memory |
| **Storage format** | Native PostgreSQL UTF8 heap relations (`tpch` SF10 ~13 GB, `lineitem` 59,986,052 rows; `tpch100g` SF100 ~125 GB, `lineitem` 600,037,902 rows / 86 GB, `ANALYZE`d, no secondary indexes) |
| **PostgreSQL version** | `18.3` (compiled with Meson `-Dbuildtype=release -Dllvm=enabled`) |
| **`pg_yaap` build** | Meson `-Dbuildtype=release` (`-O3`), commit `8ea2c59` (merged as `1d4bf59` on `main`) |
| **`pg_duckdb` build** | `pg_duckdb` tag **`v1.2.2`** (commit `4e921ff`, bundled **DuckDB `v2.0.1`**), compiled cleanly against PG `18.3` with `-O3` |

---

## 2. Controlled Configuration & Methodology

All three engines (`pg_yaap`, `pg_duckdb v1.2.2`, and `PostgreSQL 18.3`) ran on the **same PostgreSQL `18.3` instance and database** with identical server parameters:

```text
-c shared_buffers=4GB
-c max_parallel_workers=12
-c max_parallel_workers_per_gather=12
-c max_worker_processes=64
-c io_method=worker
-c io_workers=32
-c effective_io_concurrency=64
-c io_combine_limit=128kB
-c shared_preload_libraries=pg_duckdb
```

### Per-Engine Session Settings

- **`PostgreSQL 18.3` (native parallel):**
  ```sql
  SET pg_yaap.enabled = off;
  SET duckdb.force_execution = false;
  SET max_parallel_workers_per_gather = 12;
  SET jit = on;
  ```
- **`pg_duckdb v1.2.2` (DuckDB `v2.0.1`):**
  ```sql
  SET pg_yaap.enabled = off;
  SET duckdb.force_execution = true;
  SET duckdb.max_memory = 8192;                 -- 8 GB, aligned with pg_yaap.memory_limit
  SET duckdb.threads = -1;                      -- all 14 CPU cores (tuned)
  SET duckdb.max_workers_per_postgres_scan = 8; -- decoupled from threads_for_postgres_scan
  SET duckdb.threads_for_postgres_scan = 2;     -- keeps GlobalProcessLock contention low
  ```
  *(Note: Raising `threads_for_postgres_scan` above `2` regresses multi-table join queries due to `GlobalProcessLock` contention every 32 tuples; raising `max_workers_per_postgres_scan` to `8` while keeping `threads_for_postgres_scan = 2` improves SF10 total runtime from `73.46 s` at default `2/2` down to `63.28 s`.)*
- **`pg_yaap`:**
  ```sql
  LOAD 'pg_yaap';
  SET duckdb.force_execution = false;
  SET pg_yaap.enabled = on;
  SET pg_yaap.parallel_max_workers = 12;
  SET pg_yaap.memory_limit = '8GB';
  SET pg_yaap.memory_soft_limit = -1;
  SET pg_yaap.trace_enabled = off;
  ```

> **Memory limit semantics:** `pg_yaap.memory_limit = 8GB` caps **shared pipeline-breaker payloads** in DSA (and `pg_yaap.dsa_memory_limit = -1` permits up to `payload + min(payload / 2, 4 GiB)` in DSA segments). It is **not** a whole-query RSS cap — `shared_buffers` (4 GB), PostgreSQL backend/worker private `MemoryContext`s, LLVM JIT state, and OS file caches are outside `pg_yaap.memory_limit`. See [docs/configuration.md](configuration.md).

### Execution & Timeout Policy

- **SF10 (`tpch`, UTF8)**: 1 unmeasured 22-query warmup pass, followed by an interleaved sweep (`yaap` → `duckdb` → `pg` per query) with **`30 s` `statement_timeout`** (`+8 s` client termination watchdog); `pg_yaap` SF10 numbers were subsequently re-measured on the identical host/config (`warm2`, `22/22` pass, `0` diffs vs baseline) after the pipeline/vectorization optimization (`f193ee3`).
- **SF100 (`tpch100g`, UTF8, 125 GB)**: Interleaved sweep (`yaap` → `duckdb` → `pg` per query) with **`100 s` `statement_timeout`** (without OS cache purge; exceeds 24 GB RAM and 4 GB `shared_buffers`). PostgreSQL `Q09` initially hit `pgsql_tmp` disk exhaustion when only 35 GiB remained free before artifact cleanup and was re-run cleanly with 166 GiB free, hitting `statement_timeout` at `100 s` (`101.78 s` wall); `pg_yaap` SF100 numbers were subsequently re-measured on the identical host/config (`tpch100g`, `22/22` pass, `22/22` row-for-row match) after the pipeline/vectorization optimization (`f193ee3`).

---

## 3. Correctness Verification & Known Issues

- **SF10**: `pg_yaap` completed `22/22` with `0` timeouts and matched `pg_duckdb v1.2.2` (`22/22`) and `PostgreSQL 18.3` (`19/19` completed queries) row-for-row.
- **SF100**: `pg_yaap` completed `22/22` with `0` timeouts and matched `pg_duckdb v1.2.2` (`22/22`) and `PostgreSQL 18.3` (`16/16` completed queries) row-for-row.
  - *Resolved during SF100 verification*: (1) `SUM_NUMERIC`/`AVG_NUMERIC` accumulators were upgraded to 128-bit `NumericWideInt` with runtime overflow promotion on 64-bit projection arithmetic, eliminating the SF100 Q1 `N|O` `sum_charge` overflow (`11016932248183.655467` exact match to all 20 digits in `15.14 s`); (2) an earlier `SIGBUS` in `dsa_free` on SF100 Q21 caused by PostgreSQL's `dsa.c::make_new_segment()` odd-sized segment pagemap overflow (upstream PG commit `4da2afd01f938af35c1a52bbf6bc40baa52462f6`) was mitigated extension-side via `YaapDsaSafeAllocBytes` + a `512 MiB` single-array cap in `HashJoinBatch` (`61.45 s`, `100/100` rows match `pg_duckdb`).

---

## 4. Controlled Summary Results

### SF10 (`tpch`, `30 s` timeout cap)

| Query | `pg_yaap` SQL (`ms`) | `pg_yaap` Wall (`ms`) | `pg_duckdb v1.2.2` SQL (`ms`) | `PostgreSQL 18.3` SQL (`ms`) | Output Match (`YAAP vs pg_duckdb / PG`) |
|---:|---:|---:|---:|---:|:---:|
| Q01 | 608.20 | 617.00 | 5907.60 | 2777.15 | MATCH / MATCH |
| Q02 | 426.95 | 434.00 | 1223.41 | 30000.00 (30 s timeout) | MATCH / TIMEOUT |
| Q03 | 746.68 | 754.00 | 3110.27 | 1894.64 | MATCH / MATCH |
| Q04 | 901.61 | 908.00 | 2857.68 | 1927.72 | MATCH / MATCH |
| Q05 | 766.46 | 774.00 | 4239.14 | 984.45 | MATCH / MATCH |
| Q06 | 453.75 | 460.00 | 723.94 | 588.99 | MATCH / MATCH |
| Q07 | 643.15 | 652.00 | 2335.16 | 1005.42 | MATCH / MATCH |
| Q08 | 930.29 | 937.00 | 4419.35 | 2751.04 | MATCH / MATCH |
| Q09 | 1229.08 | 1237.00 | 5623.62 | 13479.51 | MATCH / MATCH |
| Q10 | 882.17 | 891.00 | 1694.32 | 1860.77 | MATCH / MATCH |
| Q11 | 215.97 | 223.00 | 1013.30 | 345.89 | MATCH / MATCH |
| Q12 | 724.87 | 732.00 | 1523.20 | 1582.47 | MATCH / MATCH |
| Q13 | 994.57 | 1001.00 | 1020.14 | 5273.99 | MATCH / MATCH |
| Q14 | 568.96 | 576.00 | 773.20 | 816.56 | MATCH / MATCH |
| Q15 | 530.27 | 544.00 | 1458.56 | 1819.98 | MATCH / MATCH |
| Q16 | 301.19 | 338.00 | 457.00 | 672.83 | MATCH / MATCH |
| Q17 | 504.13 | 512.00 | 6629.09 | 30000.00 (30 s timeout) | MATCH / TIMEOUT |
| Q18 | 1305.19 | 1313.00 | 7050.59 | 12481.03 | MATCH / MATCH |
| Q19 | 560.61 | 569.00 | 1089.36 | 822.79 | MATCH / MATCH |
| Q20 | 618.75 | 628.00 | 1313.15 | 30000.00 (30 s timeout) | MATCH / TIMEOUT |
| Q21 | 2353.77 | 2361.00 | 8002.62 | 4506.55 | MATCH / MATCH |
| Q22 | 317.85 | 325.00 | 811.33 | 403.94 | MATCH / MATCH |
| **Total (Completed SQL)** | **16584.46** (`22/22`) | **16786.00** | **63276.03** (`22/22`) | **55995.72** (`19/22`) | `22/22` / `19/19` |
| **Total (timeout = `30 s`)** | **16584.46** (`16.58 s`) | — | **63276.03** (`63.28 s`) | **145995.72+** (`146.00 s+`) | `3 × 30 s` PG timeouts (`Q02, Q17, Q20`) |

### SF100 (`tpch100g`, UTF8, `100 s` timeout cap)

| Query | `pg_yaap` SQL (`ms`) | `pg_yaap` Wall (`ms`) | `pg_duckdb v1.2.2` SQL (`ms`) | `PostgreSQL 18.3` SQL (`ms`) | Notes |
|---:|---:|---:|---:|---:|---|
| Q01 | 15043.03 | 15056.00 | 57623.46 | 25375.80 | Exact match (`128-bit` accumulator) |
| Q02 | 3976.47 | 3988.00 | 9764.70 | 100000.00 (100 s timeout) |  |
| Q03 | 19040.87 | 19051.00 | 28650.60 | 41686.89 |  |
| Q04 | 20187.46 | 20199.00 | 39081.07 | 44138.88 |  |
| Q05 | 18809.85 | 18821.00 | 43512.65 | 36595.09 |  |
| Q06 | 14727.14 | 14738.00 | 15658.20 | 15807.24 |  |
| Q07 | 19460.90 | 19470.00 | 23946.10 | 29010.25 |  |
| Q08 | 19162.60 | 19173.00 | 48841.61 | 22802.48 |  |
| Q09 | 32621.07 | 32632.00 | 57898.25 | 100000.00 (100 s timeout) |  |
| Q10 | 20097.15 | 20111.00 | 23093.17 | 37245.43 |  |
| Q11 | 5061.35 | 5071.00 | 9205.58 | 5689.96 |  |
| Q12 | 18279.52 | 18291.00 | 24001.05 | 33884.58 |  |
| Q13 | 13779.88 | 13792.00 | 8513.74 | 57559.12 |  |
| Q14 | 15320.07 | 15331.00 | 17329.96 | 18080.71 |  |
| Q15 | 15364.29 | 15384.00 | 30697.64 | 55684.14 |  |
| Q16 | 3880.80 | 3918.00 | 4421.45 | 29330.27 |  |
| Q17 | 15213.50 | 15223.00 | 66678.21 | 100000.00 (100 s timeout) |  |
| Q18 | 28166.44 | 28176.00 | 70196.38 | 100000.00 (100 s timeout) |  |
| Q19 | 15438.97 | 15449.00 | 16420.02 | 27094.08 |  |
| Q20 | 17622.89 | 17650.00 | 19694.47 | 100000.00 (100 s timeout) |  |
| Q21 | 55094.72 | 55106.00 | 85322.46 | 100000.00 (100 s timeout) | `100/100` rows match `pg_duckdb` |
| Q22 | 5063.30 | 5078.00 | 9604.27 | 21412.84 |  |
| **Total (Completed SQL)** | **391412.24** (`22/22`) | **391708.00** | **710155.04** (`22/22`) | **501397.76** (`16/22`) | `22/22` exact match; `1.81×` vs `pg_duckdb v1.2.2`; `2.10×` vs PG on PG's 16 completed (`238.72 s` vs `501.40 s`) |
| **Total (timeout = `100 s`)** | **391412.24** (`391.41 s`) | — | **710155.04** (`710.16 s`) | **1101397.76+** (`1,101.40 s+`) | `2.81×+` vs PG (`6 × 100 s` timeouts: `Q02, Q09, Q17, Q18, Q20, Q21`) |

---

## 5. TPC-DS (SF10 & SF100)

All **99 official TPC-DS queries (103 SQL statements)** (with `q14a/b`, `q23a/b`, `q24a/b`, and `q39a/b` executed as separate statements) were run on the same Apple M4 Pro host and PostgreSQL `18.3` build (`UTF8` heap tables, `shared_buffers=4GB`, `max_parallel_workers=12`, `io_method=worker`, `io_workers=16`, `effective_io_concurrency=64`).

### Setup

- **`pg_yaap` (`-Dbuildtype=release`, `-O3`):** `12` workers, `pg_yaap.memory_limit = '4GB'` (SF10) / `'8GB'` (SF100), `statement_timeout = 120s` (SF10) / `180s` (SF100).
- **`pg_duckdb v1.2.2` (DuckDB `v2.0.1`):** default scan configuration (`duckdb.max_memory = 4096` MB, `duckdb.threads = -1`, `duckdb.max_workers_per_postgres_scan = 2`, `duckdb.threads_for_postgres_scan = 2`), `statement_timeout = 60s` (SF10) / `180s` (SF100).
- **Databases:** SF10 `~20 GB` (`tpcds`); SF100 `~107 GB` (`tpcds`, `0` indexes, `ANALYZE`d).

### Summary

| Scale | Engine | Completed | Timeout / Fail | Shared Completed | All 103 Total | Notes |
|---|---|---:|---:|---:|---:|---|
| **SF10** | `pg_yaap` | **103 / 103** | 0 | **191.51 s** (`100`) | **204.46 s** | `75` exact + `27` close numeric match (`1` no ref: `q95`); **`1.59×`** total / **`2.21×`** geomean (`82/100` faster) |
| **SF10** | `pg_duckdb v1.2.2` | 100 / 103 | 1 TO / 2 Err | 304.62 s (`100`) | — | `q95` timed out (`60 s`); `q02`, `q59` failed with `Invalid Filter: __internal_tablefilter_selectivity_optional` |
| **SF100** | `pg_yaap` | **103 / 103** | 0 | **1,535.66 s** (`98`) | **1,818.64 s** | `70` exact + `28` close numeric match (`5` no `pg_duckdb` ref); **`1.55×`** total / **`1.77×`** geomean (`90/98` faster) |
| **SF100** | `pg_duckdb v1.2.2` | 98 / 103 | 3 TO / 2 Err | 2,384.36 s (`98`) | — | `q23a`, `q23b`, `q95` timed out (`180 s`); `q02`, `q59` failed with `Invalid Filter` |

> **Verification notes:** Every query executed through `pg_yaap`'s optimizer + parallel pipeline path with zero crashes, OOMs, or PostgreSQL fallbacks. `close` matches reflect intentional scale-2 / 128-bit `NUMERIC` and float rounding differences versus exact PostgreSQL/DuckDB decimals (and on `q21`, `q73`, `q78`, `q83`, `pg_yaap` matched PostgreSQL integer-division semantics rather than DuckDB's floating-point division).

*(For historical Q18 Execution Trace details, see [docs/execution_trace.md](execution_trace.md) and [docs/tpch_sf10_q18_trace.json](tpch_sf10_q18_trace.json).)*
