# TPC-H SF100 (`tpch100g`, ~125 GB)

> Back to [Benchmark Index](README.md)

## Controlled Configuration & Methodology

All three engines (`pg_yaap`, `pg_duckdb v1.2.2`, and `PostgreSQL 18.3`) ran on the **same Apple M4 Pro (14 cores, 24 GB RAM)** and **PostgreSQL `18.3` server configuration** over `tpch100g` (`~125 GB` native UTF8 heap, `lineitem` `600,037,902` rows / `86 GB`, zero secondary indexes, `ANALYZE`d):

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

- **`pg_yaap`:** `12` workers, `pg_yaap.memory_limit = '8GB'`, `statement_timeout = 100s` (`22/22` re-measured after `f193ee3`).
- **`pg_duckdb v1.2.2` (DuckDB `v2.0.1`):** `duckdb.max_memory = 8192`, `duckdb.threads = -1`, `duckdb.max_workers_per_postgres_scan = 8`, `duckdb.threads_for_postgres_scan = 2`, `statement_timeout = 100s`.
- **`PostgreSQL 18.3` (native parallel):** `max_parallel_workers_per_gather = 12`, `jit = on`, `statement_timeout = 100s` (`6 × 100 s` timeouts: `Q02, Q09, Q17, Q18, Q20, Q21`).

> **Correctness & SF100 notes:** `pg_yaap` completed `22/22` with `0` timeouts and matched `pg_duckdb v1.2.2` (`22/22`) and `PostgreSQL 18.3` (`16/16`) row-for-row. `SUM_NUMERIC`/`AVG_NUMERIC` accumulators use 128-bit `NumericWideInt` with runtime overflow promotion on 64-bit projection arithmetic (matching Q1 `sum_charge = 11016932248183.655467` to all 20 digits); large join arrays are guarded by `YaapDsaSafeAllocBytes` + a `512 MiB` single-array cap in `HashJoinBatch` (`Q21`).

---

## Visual Comparison

![TPC-H SF100 per-query runtime comparison](../../imgs/comparison-sf100.svg)

---

## Per-Query Results (`ms`, `100 s` timeout cap)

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
| **Total (Completed SQL)** | **391412.24** (`22/22`) | **391708.00** | **710155.04** (`22/22`) | **501397.76** (`16/22`) | `22/22` exact match; **`1.81×`** vs `pg_duckdb v1.2.2`; `2.10×` vs PG on PG's 16 completed (`238.72 s` vs `501.40 s`) |
| **Total (timeout = `100 s`)** | **391412.24** (`391.41 s`) | — | **710155.04** (`710.16 s`) | **1101397.76+** (`1,101.40 s+`) | `2.81×+` vs PG (`6 × 100 s` timeouts) |
