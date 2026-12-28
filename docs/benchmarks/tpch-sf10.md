# TPC-H SF10 (`tpch`, ~13 GB)

> Back to [Benchmark Index](README.md) · Historical tuning logs (`9dc8889`): [`pg_yaap` Tuning](pg_yaap_tpch_sf10_tuning.md) · [`pg_duckdb` Tuning](pg_duckdb_tpch_sf10_tuning.md)

## Methodology & Configurations

Dataset: `tpch` SF10 native PostgreSQL UTF8 heap (`lineitem` ~60M rows, 8 tables totaling `13 GB` / `1,677,706` blocks, zero secondary indexes, `ANALYZE`d) on **Apple M4 Pro (10 P-cores + 4 E-cores, 24 GB RAM)** and PostgreSQL `18.3`.

**Independently tuned comparison:** `pg_yaap` (updated at `8dc2be5`, PR #261, `-Dbuildtype=release`, `-O3`, `yaap_llvmjit` enabled) and previously measured `pg_duckdb v1.2.2` (DuckDB `v2.0.1`) report warm-cache totals under each engine's **independently tuned configuration** — PostgreSQL server and engine parameters are **not identical** across the two engines:

- **`pg_yaap` (`7.39 s` prewarmed `w=12`, PR #261; earlier post-fix run: `7.36 s`; historical `9dc8889`: `8.80 s` `warm2` / `8.41 s` `best2`):**
  `shared_buffers=16GB` (all 8 tables / `1,677,706` blocks explicitly prewarmed via `pg_prewarm(oid, 'buffer')`), `max_parallel_workers=16`, `max_parallel_workers_per_gather=16`, `max_worker_processes=64`, `io_method=worker`, `io_workers=3`, `io_combine_limit=1MB`, `effective_io_concurrency=128`, `pg_yaap.parallel_max_workers=12`, `pg_yaap.memory_limit='8GB'`, `pg_yaap.numeric_mode='bounded'`, `warmup + 2 runs` via `docker/tpch/run_tpch.sh --yaap-only`.
  - Fixing `LogicalOptimizer::Optimize` to run `FILTER_PUSHDOWN` when `shape.has_join_conditions` is true (without requiring a top-level `WHERE` / `LOGICAL_FILTER`) reduced Q13 from `845.02 ms` (`w=12` pre-fix) to `465.44 ms` (`458.66 ms` in the earlier post-fix run), unlocking vectorized `SeqScan` filtering for `o_comment NOT LIKE '%special%requests%'` and `EAGER_AGGREGATION` on `orders` (exact match with native PostgreSQL).
- **`pg_duckdb v1.2.2` (`58.47 s` `warm2` / `57.80 s` `best2`, previously measured on the same host):**
  `shared_buffers=512MB`, `max_parallel_workers=32`, `max_worker_processes=96`, `io_method=sync`, `duckdb.max_memory=12288`, `duckdb.threads=10`, `duckdb.max_workers_per_postgres_scan=14`, `duckdb.threads_for_postgres_scan=2`, `preserve_insertion_order=false`, `scheduler_process_partial=true` ([pg_duckdb_tpch_sf10_tuning.md](pg_duckdb_tpch_sf10_tuning.md)).
- *Controlled same-server historical baseline (`9dc8889`, `4GB shared_buffers`, `12` workers, `io_workers=32`):* `pg_yaap 13.12 s` vs `pg_duckdb 62.16 s` (`4.74×`). `PostgreSQL 18.3` below uses that same `4GB SB / 12w` controlled server baseline with a **`30 s` `statement_timeout`** (`3 × 30 s` timeouts on `Q02, Q17, Q20`).

---

## Visual Comparison (Historical `9dc8889` Snapshot)

> Note: the SVG charts below reflect the historical `9dc8889` run (`8.80 s` vs `58.47 s` / `146.00 s+`). See the table below for the updated `7.39 s` `pg_yaap` measurements.

![TPC-H SF10 total runtime comparison (historical 9dc8889)](../../imgs/sf10_total.svg)

![TPC-H SF10 per-query runtime comparison (historical 9dc8889)](../../imgs/comparison.svg)

---

## Per-Query Results (`ms`)

| Query | `pg_yaap` (`8dc2be5`, `w=12`, `ms`) | `pg_duckdb v1.2.2` (`warm2`, `ms`) | `PostgreSQL 18.3` SQL (`ms`) | Historical `pg_yaap` (`9dc8889`, `ms`) |
|---:|---:|---:|---:|---:|
| Q01 | 422.64 | 5937.15 | 2777.15 | 503.28 |
| Q02 | 119.59 | 1190.97 | 30000.00 (30 s timeout) | 74.92 |
| Q03 | 353.52 | 2670.21 | 1894.64 | 397.38 |
| Q04 | 281.69 | 2668.23 | 1927.72 | 324.46 |
| Q05 | 320.96 | 4093.57 | 984.45 | 366.50 |
| Q06 | 292.28 | 523.09 | 588.99 | 343.57 |
| Q07 | 335.80 | 2165.08 | 1005.42 | 369.77 |
| Q08 | 292.84 | 4257.57 | 2751.04 | 303.70 |
| Q09 | 516.77 | 5500.14 | 13479.51 | 592.57 |
| Q10 | 402.57 | 1573.82 | 1860.77 | 463.87 |
| Q11 | 95.17 | 976.47 | 345.89 | 50.89 |
| Q12 | 338.46 | 1305.38 | 1582.47 | 568.91 |
| Q13 | 465.44 | 850.06 | 5273.99 | 400.61 |
| Q14 | 273.86 | 597.00 | 816.56 | 298.62 |
| Q15 | 280.69 | 867.41 | 1819.98 | 273.22 |
| Q16 | 207.60 | 460.95 | 672.83 | 199.33 |
| Q17 | 226.04 | 6242.09 | 30000.00 (30 s timeout) | 223.68 |
| Q18 | 543.13 | 6381.68 | 12481.03 | 1189.72 |
| Q19 | 328.86 | 958.75 | 822.79 | 431.49 |
| Q20 | 424.24 | 1113.23 | 30000.00 (30 s timeout) | 408.54 |
| Q21 | 728.33 | 7385.06 | 4506.55 | 868.32 |
| Q22 | 144.14 | 753.97 | 403.94 | 141.86 |
| **Total (Completed SQL)** | **7394.62** (`7.39 s`, `22/22`) | **58471.91** (`58.47 s`, `22/22`) | **55995.72** (`19/22`) | **8795.23** (`8.80 s`, `22/22`) |
| **Comparison vs `pg_duckdb` / PG (`30 s` cap)** | **`7.91×`** vs `pg_duckdb` (`warm2`) | `57797.09` (`57.80 s` `best2`) | `145995.72+` (`146.00 s+`, `3 × 30 s` TO) | `8412.05` (`8.41 s` `best2`, `6.65×` `warm2`) |

> Note: On the updated `tpch-heap-sf10` dataset, `Q11` returns `0` rows due to the dataset's `0.0001` threshold; `Q13` was re-verified for exact row-for-row match against native PostgreSQL.

## Worker Parallelism Sweep (`tpch-heap-sf10`, pre-fix `2e43295`, `ms`)

| Config | `w=7` | `w=8` | `w=10` | `w=12` | `w=14` | `w=12` (post-fix `8dc2be5`) |
|---|---:|---:|---:|---:|---:|---:|
| Total (`22/22`) | 10,167.67 | 9,447.38 | 8,247.26 | 7,748.99 | 7,850.89 | **7,360.86 / 7,394.62** |
| Q13 | 1,045.49 | 1,076.72 | 869.00 | 845.02 | 780.94 | **458.66 / 465.44** |
