# Benchmark Suite Index & Methodology

These project-run benchmarks use unindexed, analyzed PostgreSQL UTF-8 heap tables. They are not audited TPC results. Results from different platforms should not be compared as if they were measured on the same machine.

## Results Overview

### Aliyun ECS — TPC-H SF100

| Cache state | `pg_yaap` | `pg_duckdb` | Suite speedup | Per-query geometric mean |
|---|---:|---:|---:|---:|
| Warm | **50.80 s** | 806.50 s | **15.88×** | 11.40× |
| Cold start | **414.91 s** | 1,072.03 s | **2.58×** | 6.10× |

Both engines completed all 22 queries in each run. The engines share the dataset and PostgreSQL server configuration, but use independently selected engine parameters with different memory-limit semantics. All eight main table forks were explicitly prewarmed for the warm runs. Cold-start runs clear PostgreSQL and host caches before the sequence; later queries may benefit from earlier reads. The benchmark times query execution, not startup, data loading, or prewarming. See the [full report](tpch-sf100-aliyun-ecs.md) for configuration, tuning, per-query results, and reproduction limitations.

### Apple M4 Pro — TPC-H SF10 and TPC-DS

| Suite | `pg_yaap` | `pg_duckdb` | Native PostgreSQL | Speedup vs `pg_duckdb` | Details |
|---|---:|---:|---:|---:|---|
| TPC-H SF10 | **7.39 s** (`8dc2be5`, `w=12`, 22/22; historical `9dc8889`: 8.80 s) | 58.47 s (best2: 57.80 s) | 146.00 s+ (19/22; 3 × 30 s timeout) | **7.91×** | [Results](tpch-sf10.md); historical tuning: [`pg_yaap`](pg_yaap_tpch_sf10_tuning.md), [`pg_duckdb`](pg_duckdb_tpch_sf10_tuning.md) |
| TPC-DS SF10 | **191.51 s** (100 common); 204.46 s (103 total) | 304.62 s (100 common; 1 timeout, 2 errors) | — | **1.59×** | [Results](tpcds-sf10.md) |
| TPC-DS SF100 | **1,535.66 s** (98 common); 1,818.64 s (103 total) | 2,384.36 s (98 common; 3 timeouts, 2 errors) | — | **1.55×** | [Results](tpcds-sf100.md) |

TPC-H SF10 uses independently tuned engine configurations and warm-cache measurements. The PostgreSQL and engine settings differ between engines. Under identical PostgreSQL settings (`4GB` shared buffers and 12 workers), YAAP takes 13.12 s and pg_duckdb takes 62.16 s, a 4.74× speedup. TPC-DS uses the same PostgreSQL server settings for both engines; the comparisons above use only mutually completed statements. YAAP completed all 103 statements at each scale.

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

The recorded image used a private-network ACR address; its public availability and equivalence to any GHCR image have not been established. The [report](tpch-sf100-aliyun-ecs.md) records the configuration and reproduction procedure.

### Apple M4 Pro — TPC-H SF10 and TPC-DS

| Component | Configuration |
|---|---|
| Host | MacBook Pro (`Mac16,8`), Apple M4 Pro (10 performance + 4 efficiency cores) |
| Memory | 24 GB unified memory |
| PostgreSQL | 18.3, built with Meson `-Dbuildtype=release -Dllvm=enabled` |
| YAAP | Release build (`-O3`); commits `8ea2c59` / `1d4bf59` / `f193ee3` (SF100 and TPC-DS), `9dc8889` (tuned SF10) |
| pg_duckdb | Tag `v1.2.2`, commit `4e921ff`, bundled DuckDB `v2.0.1`; built against PostgreSQL 18.3 with `-O3` |
| Storage | Native unindexed PostgreSQL heap |
| Datasets | TPC-H SF10, TPC-DS SF10 and SF100 |

The PostgreSQL build option `-Dllvm=enabled` above is the historical **PostgreSQL source build** configuration; it is not a current pg_yaap Meson option.

## Measurement and Speedup

Suite time is the sum of measured query elapsed times. Speedup is calculated as:

`sum(pg_duckdb query times) / sum(pg_yaap query times)`

For suites with incomplete results, the main comparison uses the same set of successfully completed queries. The geometric mean is calculated from per-query speedups, not from the ratio of arithmetic means. Timeout-capped totals are reported separately as lower bounds when applicable; a ratio involving a timeout is not necessarily itself a lower bound. Data loading, explicit prewarming, and server startup are not included in query-suite timings unless otherwise stated.

### Query Completion and Correctness

A successful benchmark query indicates that it completed without a reported SQL error or timeout. The timing script alone does not establish result-set correctness for this SF100 run. Result correctness is assessed separately using differential tests against native PostgreSQL; see [Testing](../testing.md) for available coverage and procedures.

## Methodology and Configuration

1. **TPC-H SF10:** Independently tuned engine configurations on the same host and dataset, with different PostgreSQL and engine settings. Updated `pg_yaap` (`8dc2be5`, PR #261) uses `16GB shared_buffers` (all 8 tables prewarmed via `pg_prewarm`), `io_workers=3`, and 12 workers; previously measured `pg_duckdb` uses `512MB shared_buffers`, `io_method=sync`, and 14 scan workers. The PostgreSQL baseline uses the controlled `4GB` / 12-worker server configuration and a 30-second timeout. See [TPC-H SF10](tpch-sf10.md).
2. **TPC-H SF100:** PostgreSQL 18.7 with `136GB shared_buffers`, `io_method=sync`, single-engine hook isolation and a 300-second timeout. YAAP uses 56 workers and a 64GB shared payload budget; pg_duckdb uses `threads=64`, `scan_workers=16`, `scan_threads=16` and a 48 GiB memory setting. See the [ECS report](tpch-sf100-aliyun-ecs.md).
3. **TPC-DS SF10 / SF100:** A shared PostgreSQL 18.3 configuration with `shared_buffers=4GB`, `max_parallel_workers=12`, `max_worker_processes=64`, `io_method=worker`, `effective_io_concurrency=64` and `io_combine_limit=128kB`.

`pg_yaap.memory_limit` is a budget for shared operator payloads, not a whole-query RSS limit. Shared buffers, process-private memory, JIT state, and OS caches are outside this budget. See the [configuration reference](../configuration.md).

## Historical Benchmarks

The earlier [TPC-H SF100 report](tpch-sf100.md) and all detailed reports preserve historical results and tuning records. The recorded Q18 execution trace is available as [JSON](../traces/tpch_sf10_q18_trace.json); see [execution tracing](../execution_trace.md) for context.
