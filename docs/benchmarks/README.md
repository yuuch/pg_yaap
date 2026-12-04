# Benchmark Suite Index & Methodology

**TPC-H SF10 and TPC-DS (SF10 / SF100)** run on **Apple M4 Pro (14 cores: 10 Performance + 4 Efficiency, 24 GB unified RAM)** against PostgreSQL `18.3` (`-Dbuildtype=release -Dllvm=enabled`); **TPC-H SF100** runs on **Aliyun ECS (`AMD EPYC 9T34` 64 physical cores, `243 GiB` RAM, NVMe)** against PostgreSQL `18.7` (`v0.0.4` Docker image). All datasets use unindexed native UTF8 PostgreSQL heap tables (no primary, foreign, or secondary indexes; `ANALYZE`d).

---

## Results Overview

| Suite | `pg_yaap` | `pg_duckdb v1.2.2` | `PostgreSQL 18.3` | Speedup vs `pg_duckdb` | Methodology & Details |
|---|---:|---:|---:|---:|---|
| **TPC-H SF10** (`~13 GB`, `22/22`) | **8.80 s** (`best2: 8.41 s`) | 58.47 s (`best2: 57.80 s`) | 146.00 s+ (`19/22`, `3×30s` TO) | **`6.65×`** | Gemini Neon best-tuned per engine (non-identical PG/engine params) · [tpch-sf10.md](tpch-sf10.md) · Tuning: [`pg_yaap`](../pg_yaap_tpch_sf10_tuning.md) / [`pg_duckdb`](../pg_duckdb_tpch_sf10_tuning.md) |
| **TPC-H SF100** (`~129 GiB`, `22/22`, ECS 64C) | **50.80 s** (warm) / **414.91 s** (cold) | 806.50 s (warm) / 1,072.03 s (cold) | — | **`15.88×`** warm / **`2.58×`** cold | Aliyun ECS (`AMD EPYC 9T34` 64C, `243 GiB` RAM, PG `18.7`, `136GB` SB, `300s` cap) · [tpch-sf100-aliyun-ecs.md](tpch-sf100-aliyun-ecs.md) |
| **TPC-DS SF10** (`~20 GB`, `103/103`) | **191.51 s** (`100`) / **204.46 s** (`103`) | 304.62 s (`100`, `1` TO / `2` Err) | — | **`1.59×`** | Controlled same-server PG `18.3` (`4GB SB`, `12w`, worker AIO) · [tpcds-sf10.md](tpcds-sf10.md) |
| **TPC-DS SF100** (`~107 GB`, `103/103`) | **1,535.66 s** (`98`) / **1,818.64 s** (`103`) | 2,384.36 s (`98`, `3` TO / `2` Err) | — | **`1.55×`** | Controlled same-server PG `18.3` (`4GB SB`, `12w`, worker AIO) · [tpcds-sf100.md](tpcds-sf100.md) |

---

## Hardware & Software Environment

| Component | Details |
|---|---|
| **Host** | MacBook Pro (`Mac16,8`), Apple M4 Pro (10 P-cores + 4 E-cores, 24 GB unified memory) |
| **Storage Format** | Unindexed native PostgreSQL UTF8 heap relations (`ANALYZE`d, zero primary/foreign/secondary indexes) |
| **PostgreSQL** | `18.3` (compiled with Meson `-Dbuildtype=release -Dllvm=enabled`) |
| **`pg_yaap`** | Meson `-Dbuildtype=release` (`-O3`); `8ea2c59`/`1d4bf59`/`f193ee3` (SF100 & TPC-DS), `9dc8889` (SF10 tuned) |
| **`pg_duckdb`** | Tag **`v1.2.2`** (commit `4e921ff`, bundled **DuckDB `v2.0.1`**), compiled against PG `18.3` with `-O3` |

---

## Methodology Split

1. **TPC-H SF10 ([tpch-sf10.md](tpch-sf10.md)):** Compares `pg_yaap` (`8.80 s` `warm2`) and `pg_duckdb v1.2.2` (`58.47 s` `warm2`) under each engine's **best configuration tuned by Gemini Neon** on the same host and `tpch` dataset — **PostgreSQL server and engine parameters differ across engines** so neither is penalized by the other's suboptimal server defaults (e.g., `pg_yaap` prefers `12GB shared_buffers + io_workers=3` matching 10 P-cores, whereas `pg_duckdb` prefers `512MB shared_buffers + io_method=sync + 14 scan workers`). Under identical `4GB SB / 12w` server parameters, `pg_yaap` runs in `13.12 s` vs `pg_duckdb 62.16 s` (`4.74×`). `PostgreSQL 18.3` uses the controlled `4GB SB / 12w` baseline (`30 s` timeout cap).
2. **TPC-H SF100 ([tpch-sf100-aliyun-ecs.md](tpch-sf100-aliyun-ecs.md)):** Executed on **Aliyun ECS (`AMD EPYC 9T34` 64 physical cores, `243 GiB` RAM, NVMe)** over **unindexed native UTF8 heap tables (no primary/foreign/secondary indexes)** inside PostgreSQL `18.7` (`v0.0.4` image) with `136GB shared_buffers`, `io_method=sync`, strict single-engine hook isolation, and `300s` timeout across **Cold** (OS page cache evicted, no `pg_prewarm`) and **Warm** (all 8 tables `pg_prewarm`ed) passes (`pg_yaap` `56` workers / `64GB`; tuned `pg_duckdb` `64/16/16` / `48 GiB`).
3. **TPC-DS SF10 / SF100:** Run on Apple M4 Pro under a **shared controlled PostgreSQL 18.3 server configuration** (`shared_buffers=4GB`, `max_parallel_workers=12`, `max_worker_processes=64`, `io_method=worker`, `effective_io_concurrency=64`, `io_combine_limit=128kB`).

> **Memory limit semantics:** `pg_yaap.memory_limit` caps **shared pipeline-breaker payloads** in DSA (and `pg_yaap.dsa_memory_limit = -1` permits up to `payload + min(payload / 2, 4 GiB)` in DSA segments). It is **not** a whole-query RSS cap — `shared_buffers`, backend/worker private `MemoryContext`s, LLVM JIT state, and OS file caches sit outside `pg_yaap.memory_limit`. See [configuration.md](../configuration.md).

*(For Q18 execution trace details, see [execution_trace.md](../execution_trace.md) and [tpch_sf10_q18_trace.json](../tpch_sf10_q18_trace.json).)*
