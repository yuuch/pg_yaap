# TPC-DS SF100 (`tpcds`, ~107 GB, 103 SQL Statements)

> Back to [Benchmark Index](README.md) · See also [TPC-DS SF10](tpcds-sf10.md)

## Controlled Configuration & Methodology

All **99 official TPC-DS queries (103 SQL statements)** (with `q14a/b`, `q23a/b`, `q24a/b`, and `q39a/b` executed as separate statements) ran on the same **Apple M4 Pro (14 cores, 24 GB RAM)** and **PostgreSQL `18.3` instance** (`UTF8` native heap, `~107 GB`, zero secondary indexes, `ANALYZE`d):

- **Shared PG server:** `shared_buffers=4GB`, `max_parallel_workers=12`, `io_method=worker`, `io_workers=16`, `effective_io_concurrency=64`.
- **`pg_yaap` (`-Dbuildtype=release`, `-O3`):** `12` workers, `pg_yaap.memory_limit = '8GB'`, `statement_timeout = 180s`.
- **`pg_duckdb v1.2.2` (DuckDB `v2.0.1`):** default scan configuration (`duckdb.max_memory = 4096`, `duckdb.threads = -1`, `duckdb.max_workers_per_postgres_scan = 2`, `duckdb.threads_for_postgres_scan = 2`), `statement_timeout = 180s`.

---

## Summary

| Engine | Completed | Timeout / Fail | Shared Completed (`98`) | All 103 Total | Notes |
|---|---:|---:|---:|---:|---|
| **`pg_yaap`** | **103 / 103** | 0 | **1,535.66 s** | **1,818.64 s** | `70` exact + `28` close numeric match (`5` no `pg_duckdb` ref); **`1.55×`** total / **`1.77×`** geomean (`90/98` faster) |
| **`pg_duckdb v1.2.2`** | 98 / 103 | 3 TO / 2 Err | 2,384.36 s | — | `q23a`, `q23b`, `q95` timed out (`180 s`); `q02`, `q59` failed with `Invalid Filter: __internal_tablefilter_selectivity_optional` |

> **Verification notes:** Every query executed through `pg_yaap`'s optimizer + parallel pipeline path with zero crashes, OOMs, or PostgreSQL fallbacks. `close` matches reflect intentional scale-2 / 128-bit `NUMERIC` and float rounding differences versus exact PostgreSQL/DuckDB decimals (and on `q21`, `q73`, `q78`, `q83`, `pg_yaap` matched PostgreSQL integer-division semantics rather than DuckDB's floating-point division).

---

## Visual Comparison

![TPC-DS SF10 and SF100 total runtime comparison](../../imgs/tpcds_total.svg)

![TPC-DS SF100 per-query runtime comparison](../../imgs/tpcds_sf100_comparison.svg)
