# TPC-DS SF10 (`tpcds`, ~20 GB, 103 SQL Statements)

> Back to [Benchmark Index](README.md) · See also [TPC-DS SF100](tpcds-sf100.md)

## Controlled Configuration & Methodology

All **99 official TPC-DS queries (103 SQL statements)** (with `q14a/b`, `q23a/b`, `q24a/b`, and `q39a/b` executed as separate statements) ran on the same **Apple M4 Pro (14 cores, 24 GB RAM)** and **PostgreSQL `18.3` instance** (`UTF8` native heap, `~20 GB`, zero secondary indexes, `ANALYZE`d):

- **Shared PG server:** `shared_buffers=4GB`, `max_parallel_workers=12`, `io_method=worker`, `io_workers=16`, `effective_io_concurrency=64`.
- **`pg_yaap` (`-Dbuildtype=release`, `-O3`):** `12` workers, `pg_yaap.memory_limit = '4GB'`, `statement_timeout = 120s`.
- **`pg_duckdb v1.2.2` (DuckDB `v2.0.1`):** default scan configuration (`duckdb.max_memory = 4096`, `duckdb.threads = -1`, `duckdb.max_workers_per_postgres_scan = 2`, `duckdb.threads_for_postgres_scan = 2`), `statement_timeout = 60s`.

---

## Summary

| Engine | Completed | Timeout / Fail | Shared Completed (`100`) | All 103 Total | Notes |
|---|---:|---:|---:|---:|---|
| **`pg_yaap`** | **103 / 103** | 0 | **191.51 s** | **204.46 s** | `75` exact + `27` close numeric match (`1` no ref: `q95`); **`1.59×`** total / **`2.21×`** geomean (`82/100` faster) |
| **`pg_duckdb v1.2.2`** | 100 / 103 | 1 TO / 2 Err | 304.62 s | — | `q95` timed out (`60 s`); `q02`, `q59` failed with `Invalid Filter: __internal_tablefilter_selectivity_optional` |

> **Verification notes:** Every query executed through `pg_yaap`'s optimizer + parallel pipeline path with zero crashes, OOMs, or PostgreSQL fallbacks. `close` matches reflect intentional scale-2 / 128-bit `NUMERIC` and float rounding differences versus exact PostgreSQL/DuckDB decimals (and on `q21`, `q73`, `q78`, `q83`, `pg_yaap` matched PostgreSQL integer-division semantics rather than DuckDB's floating-point division).

---

## Visual Comparison

![TPC-DS SF10 and SF100 total runtime comparison](../../imgs/tpcds_total.svg)

![TPC-DS SF10 per-query runtime comparison](../../imgs/tpcds_sf10_comparison.svg)
