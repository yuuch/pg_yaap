# Benchmark Results

Project-run results on unindexed, analyzed PostgreSQL UTF-8 heap tables. These are not audited TPC results, and results from different platforms should not be compared across machines.

## Results Overview

### Aliyun ECS — TPC-H SF100

| Cache state | `pg_yaap` | `pg_duckdb` | Suite speedup | Per-query geometric mean |
|---|---:|---:|---:|---:|
| Warm | **50.80 s** | 806.50 s | **15.88×** | 11.40× |
| Cold start | **414.91 s** | 1,072.03 s | **2.58×** | 6.10× |

Both engines completed all 22 queries in each run on the same dataset and PostgreSQL server configuration, using independently selected engine parameters with different memory-limit semantics. All eight tables were prewarmed for warm runs; cold-start runs cleared PostgreSQL and host caches before the sequence. See the [full report](tpch-sf100-aliyun-ecs.md) for per-query results.

### Aliyun ECS — TPC-DS SF100

| Engine | Completed | Total (DB / Wall) | Excl. `Q67` (102 stmts) | Details |
|---|---:|---:|---:|---|
| **`pg_yaap v0.0.7`** | **103 / 103** | **373.06 s** / 374.23 s | **273.04 s** | [Results](tpcds-sf100-aliyun-ecs.md) |

Measured on an AMD EPYC 9T34 (64 physical cores, 256 GB RAM, PostgreSQL `18.7`, `io_method=worker`, `io_workers=8`, `pg_yaap.parallel_max_workers=56`, `pg_yaap.memory_limit='64GB'`, `pg_yaap.numeric_mode='bounded'`, `runs=1` with no warmup pass). All 25 tables (`107 GB` main relations, `108 GB` `PGDATA`) were prewarmed into `136GB shared_buffers`. `pg_duckdb` was not run on TPC-DS SF100.

### Apple M4 Pro — TPC-H SF10 and TPC-DS SF10

| Suite | `pg_yaap` | `pg_duckdb` | Native PostgreSQL | Speedup vs `pg_duckdb` | Details |
|---|---:|---:|---:|---:|---|
| TPC-H SF10 | **7.39 s** (`8dc2be5`, `w=12`, 22/22; historical `9dc8889`: 8.80 s) | 58.47 s (best2: 57.80 s) | 146.00 s+ (19/22; 3 × 30 s timeout) | **7.91×** | [Results](tpch-sf10.md) |
| TPC-DS SF10 | **49.65 s** (`f1d4143`, Pass 2, 100 common); 51.02 s (103 total; best 50.14 s) | 304.62 s (100 common; 1 timeout, 2 errors) | — | **6.14×** | [Results](tpcds-sf10.md) |

Both Apple M4 Pro suites use independently tuned warm-cache configurations (PostgreSQL server and engine settings differ between `pg_yaap` and the earlier `pg_duckdb v1.2.2` runs). Under identical PostgreSQL settings (`4GB` shared buffers and 12 workers), TPC-H SF10 takes 13.12 s on `pg_yaap` and 62.16 s on `pg_duckdb` (4.74×). TPC-DS SF10 compares the 100 mutually completed statements; `pg_yaap` completed all 103 statements. SF100 results on Apple M4 Pro (24 GB unified memory) are omitted because the dataset exceeds RAM and is dominated by disk I/O.

## Test Environments

### Aliyun ECS — TPC-H SF100

| Component | Configuration |
|---|---|
| CPU | AMD EPYC 9T34, 64 guest-visible CPUs |
| Memory | 243 GiB |
| PostgreSQL | 18.7 |
| YAAP | Benchmark image `v0.0.4`, commit `73fda70`; recorded ACR image digest `sha256:d385b963b384c20c824f7f931b6357595af93ff40ac4cb91586904f5172bc750` |
| DuckDB | 2.0.1; the pg_duckdb extension version was not recorded |
| Storage | Native unindexed PostgreSQL heap; approximately 129 GiB PGDATA |
| Shared buffers / I/O method | 136 GB / `sync` |
| Dataset | TPC-H SF100, a logical scale factor |

### Aliyun ECS — TPC-DS SF100

| Component | Configuration |
|---|---|
| CPU | AMD EPYC 9T34, 64 physical cores (2 × 32, no SMT) |
| Memory | 256 GB |
| PostgreSQL | 18.7 |
| YAAP | Image `v0.0.7` (`sha256:e806ea6a6f61fe08d3d7b12b9217c565bbc922744cefb3b60f30a9c760a99b8a`, `yaap_jit=true`) |
| Storage | Native unindexed PostgreSQL heap; `107 GB` main relations / `108 GB` `PGDATA` |
| Shared buffers / I/O method | 136 GB / `worker` (`io_workers=8`) |
| Dataset | TPC-DS SF100, 99 queries / 103 SQL statements (`tpcgen-cli 4.0.0`) |

## Notes

- Suite speedup is `sum(pg_duckdb query times) / sum(pg_yaap query times)` over mutually completed statements; data loading, prewarming, and server startup are excluded.
- Query completion in a timing run does not by itself establish result-set correctness. Differential correctness testing is documented in [Testing](../testing.md).
- `pg_yaap.memory_limit` budgets shared operator payloads only, not whole-query RSS; see the [configuration reference](../configuration.md).
- See also the recorded [Q18 execution trace JSON](../traces/tpch_sf10_q18_trace.json) ([execution tracing](../execution_trace.md)).
