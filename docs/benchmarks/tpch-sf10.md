# TPC-H SF10 (`tpch`, ~13 GB)

> Historical benchmark: several `pg_yaap` GUCs shown below (`worker_pool_enabled`, `leader_participation`, `trace_execution_path`, `memory_soft_limit`) have since been removed from current `pg_yaap` versions. The original configuration is retained solely to describe the measured revision.

> Back to [Benchmark Index](README.md) · Tuning logs: [`pg_yaap` Tuning](pg_yaap_tpch_sf10_tuning.md) · [`pg_duckdb` Tuning](pg_duckdb_tpch_sf10_tuning.md)

## Methodology & Configurations

Dataset: `tpch` SF10 native PostgreSQL UTF8 heap (`lineitem` 59,986,052 rows, ~13 GB, zero secondary indexes, `ANALYZE`d) on **Apple M4 Pro (10 P-cores + 4 E-cores, 24 GB RAM)** and PostgreSQL `18.3`.

**Independently tuned comparison:** `pg_yaap` (`9dc8889`) and `pg_duckdb v1.2.2` (DuckDB `v2.0.1`) report `warm2` totals under each engine's **independently tuned configuration** — PostgreSQL server and engine parameters are **not identical** across the two engines:

- **`pg_yaap` (`8.80 s` `warm2` / `8.41 s` `best2` / `8.21 s` peak sweep):**
  `shared_buffers=12GB`, `max_parallel_workers=12`, `io_method=worker`, `io_workers=3`, `io_combine_limit=1MB`, `effective_io_concurrency=128`, `pg_yaap.parallel_max_workers=7`, `pg_yaap.leader_participation=on`, `pg_yaap.worker_pool_enabled=on`, `pg_yaap.memory_limit='8GB'`, `pg_yaap.trace_execution_path=off` ([pg_yaap_tpch_sf10_tuning.md](pg_yaap_tpch_sf10_tuning.md)).
- **`pg_duckdb v1.2.2` (`58.47 s` `warm2` / `57.80 s` `best2`):**
  `shared_buffers=512MB`, `max_parallel_workers=32`, `max_worker_processes=96`, `io_method=sync`, `duckdb.max_memory=12288`, `duckdb.threads=10`, `duckdb.max_workers_per_postgres_scan=14`, `duckdb.threads_for_postgres_scan=2`, `preserve_insertion_order=false`, `scheduler_process_partial=true` ([pg_duckdb_tpch_sf10_tuning.md](pg_duckdb_tpch_sf10_tuning.md)).
- *Controlled same-server baseline (`4GB shared_buffers`, `12` workers, `io_workers=32`):* `pg_yaap 13.12 s` vs `pg_duckdb 62.16 s` (`4.74×`). `PostgreSQL 18.3` below uses that same `4GB SB / 12w` controlled server baseline with a **`30 s` `statement_timeout`** (`3 × 30 s` timeouts on `Q02, Q17, Q20`).

---

## Visual Comparison

![TPC-H SF10 total runtime comparison](../../imgs/sf10_total.svg)

![TPC-H SF10 per-query runtime comparison](../../imgs/comparison.svg)

---

## Per-Query Results (`ms`)

| Query | `pg_yaap` (`warm2`, `ms`) | `pg_duckdb v1.2.2` (`warm2`, `ms`) | `PostgreSQL 18.3` SQL (`ms`) | Output Match (`YAAP vs pg_duckdb / PG`) |
|---:|---:|---:|---:|:---:|
| Q01 | 503.28 | 5937.15 | 2777.15 | MATCH / MATCH |
| Q02 | 74.92 | 1190.97 | 30000.00 (30 s timeout) | MATCH / TIMEOUT |
| Q03 | 397.38 | 2670.21 | 1894.64 | MATCH / MATCH |
| Q04 | 324.46 | 2668.23 | 1927.72 | MATCH / MATCH |
| Q05 | 366.50 | 4093.57 | 984.45 | MATCH / MATCH |
| Q06 | 343.57 | 523.09 | 588.99 | MATCH / MATCH |
| Q07 | 369.77 | 2165.08 | 1005.42 | MATCH / MATCH |
| Q08 | 303.70 | 4257.57 | 2751.04 | MATCH / MATCH |
| Q09 | 592.57 | 5500.14 | 13479.51 | MATCH / MATCH |
| Q10 | 463.87 | 1573.82 | 1860.77 | MATCH / MATCH |
| Q11 | 50.89 | 976.47 | 345.89 | MATCH / MATCH |
| Q12 | 568.91 | 1305.38 | 1582.47 | MATCH / MATCH |
| Q13 | 400.61 | 850.06 | 5273.99 | MATCH / MATCH |
| Q14 | 298.62 | 597.00 | 816.56 | MATCH / MATCH |
| Q15 | 273.22 | 867.41 | 1819.98 | MATCH / MATCH |
| Q16 | 199.33 | 460.95 | 672.83 | MATCH / MATCH |
| Q17 | 223.68 | 6242.09 | 30000.00 (30 s timeout) | MATCH / TIMEOUT |
| Q18 | 1189.72 | 6381.68 | 12481.03 | MATCH / MATCH |
| Q19 | 431.49 | 958.75 | 822.79 | MATCH / MATCH |
| Q20 | 408.54 | 1113.23 | 30000.00 (30 s timeout) | MATCH / TIMEOUT |
| Q21 | 868.32 | 7385.06 | 4506.55 | MATCH / MATCH |
| Q22 | 141.86 | 753.97 | 403.94 | MATCH / MATCH |
| **Total (`warm2` / Completed SQL)** | **8795.23** (`8.80 s`, `22/22`) | **58471.91** (`58.47 s`, `22/22`) | **55995.72** (`19/22`) | `22/22` / `19/19` |
| **Total (`best2` / timeout = `30 s`)** | **8412.05** (`8.41 s`, **`6.87×`**) | **57797.09** (`57.80 s`) | **145995.72+** (`146.00 s+`) | **`6.65×`** (`warm2` vs `pg_duckdb`); `3 × 30 s` PG timeouts |
