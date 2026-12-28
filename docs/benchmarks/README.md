# Benchmark Results

Project-run results on unindexed, analyzed PostgreSQL UTF-8 heap tables. These are not audited TPC results, and results from different platforms should not be compared across machines.

## Results Overview

### Aliyun ECS — TPC-H SF100

| Cache state | `pg_yaap` | `pg_duckdb` | Suite speedup | Per-query geometric mean |
|---|---:|---:|---:|---:|
| Warm | **50.80 s** | 806.50 s | **15.88×** | 11.40× |
| Cold start | **414.91 s** | 1,072.03 s | **2.58×** | 6.10× |

Both engines completed all 22 queries in each run on the same dataset and PostgreSQL server configuration, using independently selected engine parameters with different memory-limit semantics. All eight tables were prewarmed for warm runs; cold-start runs cleared PostgreSQL and host caches before the sequence. See the [full report](tpch-sf100-aliyun-ecs.md) for per-query results.

### Apple M4 Pro — TPC-H SF10 and TPC-DS

| Suite | `pg_yaap` | `pg_duckdb` | Native PostgreSQL | Speedup vs `pg_duckdb` | Details |
|---|---:|---:|---:|---:|---|
| TPC-H SF10 | **7.39 s** (`8dc2be5`, `w=12`, 22/22; historical `9dc8889`: 8.80 s) | 58.47 s (best2: 57.80 s) | 146.00 s+ (19/22; 3 × 30 s timeout) | **7.91×** | [Results](tpch-sf10.md) |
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

## Notes

- Suite speedup is `sum(pg_duckdb query times) / sum(pg_yaap query times)` over mutually completed statements; data loading, prewarming, and server startup are excluded.
- Query completion in a timing run does not by itself establish result-set correctness. Differential correctness testing is documented in [Testing](../testing.md).
- `pg_yaap.memory_limit` budgets shared operator payloads only, not whole-query RSS; see the [configuration reference](../configuration.md).
- See also the earlier [Apple M4 Pro TPC-H SF100 report](tpch-sf100.md) and the recorded [Q18 execution trace JSON](../traces/tpch_sf10_q18_trace.json) ([execution tracing](../execution_trace.md)).
