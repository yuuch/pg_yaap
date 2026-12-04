# pg_yaap

<p align="center">
  <img src="imgs/logo.png" alt="pg_yaap logo" width="380"/>
</p>

<p align="center">
  <strong>Modern OLAP. Native PostgreSQL Storage.</strong><br/>
  A PostgreSQL extension with its own query optimizer and vectorized execution engine, built for analytical workloads on native PostgreSQL storage.
</p>

<p align="center">
  <a href="https://github.com/yuuch/pg_yaap/actions/workflows/pg_yaap-ci.yml"><img src="https://github.com/yuuch/pg_yaap/actions/workflows/pg_yaap-ci.yml/badge.svg" alt="CI"/></a>
  <img src="https://img.shields.io/badge/PostgreSQL-18.3-336791" alt="PostgreSQL 18.3"/>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue" alt="License Apache-2.0"/></a>
  <img src="https://img.shields.io/badge/Status-Experimental-orange" alt="Experimental"/>
</p>

<p align="center">
  <a href="README.zh.md">中文</a> ·
  <a href="#overview">Overview</a> ·
  <a href="#build--quick-start">Quick Start</a> ·
  <a href="#key-features">Key Features</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#benchmark">Benchmark</a> ·
  <a href="#execution-in-action">Execution in Action</a> ·
  <a href="#status--limitations">Limitations</a> ·
  <a href="#documentation">Documentation</a>
</p>

<p align="center">
  <picture>
    <source
      media="(prefers-color-scheme: dark)"
      srcset="imgs/benchmark_snapshot_dark.svg"
    />
    <source
      media="(prefers-color-scheme: light)"
      srcset="imgs/benchmark_snapshot_light.svg"
    />
    <img
      src="imgs/benchmark_snapshot_light.svg"
      width="760"
      alt="TPC-H SF10 (Apple M4 Pro): 8.8s (22/22, independently tuned) vs pg_duckdb v1.2.2 58.5s (6.65×); TPC-H SF100 (Aliyun ECS 64-core EPYC / 243 GiB RAM): 50.8s warm (22/22) vs pg_duckdb 806.5s (15.88×; cold: 414.9s vs 1,072.0s). TPC-DS SF10 (100 shared completed statements): 191.5s vs 304.6s (1.59×; pg_yaap all 103/103 in 204.5s); SF100 (98 shared completed statements): 1,535.7s vs 2,384.4s (1.55×; pg_yaap all 103/103 in 1,818.6s)."
    />
  </picture>
</p>

<p align="center">
  <sub>
    <a href="docs/benchmarks/README.md">Benchmark methodology</a> ·
    <a href="docs/benchmarks/tpch-sf10.md">TPC-H SF10</a> ·
    <a href="docs/benchmarks/tpch-sf100-aliyun-ecs.md">TPC-H SF100 (ECS)</a> ·
    <a href="docs/benchmarks/tpcds-sf10.md">TPC-DS SF10</a> ·
    <a href="docs/benchmarks/tpcds-sf100.md">TPC-DS SF100</a>
  </sub>
</p>

## Overview

`pg_yaap` (Yet Another Analytical Processing system) accelerates analytical queries inside PostgreSQL using its own optimizer, vectorized engine, and multi-process pipeline runtime — without forking PostgreSQL or changing its storage format.

PostgreSQL retains parsing, catalogs, native heap storage, MVCC, and client protocol; YAAP takes over optimization and execution for admitted analytical queries.

## Why pg_yaap?

Analyze PostgreSQL native heap tables without maintaining a separate analytical database, columnar replica, or ETL pipeline. YAAP combines its own optimizer and vectorized pipeline engine with PostgreSQL’s multi-process execution and shared-memory infrastructure.

## Build & Quick Start

### Docker Quick Start (PostgreSQL 18 + pg_yaap + pg_duckdb TPC-H)

Pull the Ubuntu 24.04 multi-arch image (`x86_64` & `aarch64` — Docker automatically selects your host architecture) from GitHub Container Registry and run a 3-way TPC-H comparison (`PG 18` -> `pg_yaap` -> `pg_duckdb`, or pass `--yaap-only`):

```bash
docker pull ghcr.io/yuuch/pg_yaap:latest
docker run --rm --shm-size=2g ghcr.io/yuuch/pg_yaap:latest tpch --sf 1
```

Full Docker & TPC-H runner options: [docs/docker.md](docs/docker.md).

### Build from Source


Requires **PostgreSQL 18.x** (`18.3` tested, server headers and `pg_config`; `-Dllvm=enabled` recommended), **C++17**, **Meson**, **Ninja**, and matching **LLVM**:

```bash
meson setup build -Dpg_config=/path/to/pg_config -Dbuildtype=release
meson compile -C build
meson install -C build
```

Offline Linux builds: [docs/offline-linux-build.md](docs/offline-linux-build.md).

### Standalone Quick Start

Use a regular persistent table (`TEMP TABLE` buffers are invisible to parallel workers):

```sql
LOAD 'pg_yaap';

CREATE TABLE orders_demo (o_orderkey bigint, o_region char(1), o_totalprice numeric(15,2), o_orderdate date);
INSERT INTO orders_demo
SELECT i, CASE i % 4 WHEN 0 THEN 'N' WHEN 1 THEN 'S' WHEN 2 THEN 'E' ELSE 'W' END,
       ((i % 1000) * 1.25)::numeric(15,2), date '2024-01-01' + (i % 365)
FROM generate_series(1, 200000) AS i;
ANALYZE orders_demo;

SET pg_yaap.enabled = on;
SET pg_yaap.parallel_max_workers = 4;

-- Confirm planner takeover (rows are optimizer estimates):
EXPLAIN
SELECT o_region, count(*) AS order_cnt, sum(o_totalprice) AS total_revenue
FROM orders_demo
WHERE o_orderdate >= date '2024-07-01'
GROUP BY o_region
ORDER BY o_region;

-- Execute via YAAP; server LOG emits "pg_yaap_path: path=pipeline detail=yaap_pipeline":
SET pg_yaap.trace_execution_path = on;
SELECT o_region, count(*) AS order_cnt, sum(o_totalprice) AS total_revenue
FROM orders_demo
WHERE o_orderdate >= date '2024-07-01'
GROUP BY o_region
ORDER BY o_region;

-- Switch back to native PostgreSQL:
SET pg_yaap.enabled = off;
```

Example `EXPLAIN` output (`rows` are optimizer estimates):

```text
 Planner: YAAP optimizer
 YAAP Physical Plan: 
 ORDER_BY [rows=4, keys=1]
 `- PROJECTION [rows=4, exprs=3]
    `- HASH_GROUP_BY [rows=4, groups=1, aggs=2]
       |- PROJECTION [rows=40000, exprs=2]
       |  `- TABLE_SCAN [rows=40000, table=orders_demo, filters=1]
```

### Common Configuration

| GUC | Default | Description |
|---|---|---|
| `pg_yaap.enabled` | `on` | Enable YAAP |
| `pg_yaap.parallel_max_workers` | `4` | Max workers per query |
| `pg_yaap.worker_pool_enabled` | `on` | Reuse background workers |
| `pg_yaap.leader_participation` | `off` | Let the leader participate in execution |
| `pg_yaap.memory_limit` | `256MB` | Shared operator payload budget (`MB`, `>= 64MB`) |

Full GUC reference: [docs/configuration.md](docs/configuration.md).

## Key Features

- **Independent Query Optimizer:** Subquery decorrelation, common subplan / CTE reuse, predicate pushdown, and cost-based DP join ordering ([details](docs/pipeline_runtime.md)).
- **Vectorized Execution:** Columnar `DataChunk` batches, vectorized expression evaluation, and zero-copy in-place filtering/projection ([details](docs/pipeline_runtime.md)).
- **Parallel Pipeline Runtime:** Event DAG (`RUN / COMBINE / FINALIZE`) scheduling across dynamic background workers via shared memory, with an enabled-by-default worker pool and optional leader participation ([details](docs/pipeline_runtime.md)).
- **Optimized Analytical Operators:** Adaptive radix-partitioned Hybrid Hash Join, runtime Bloom filters, and hash / perfect-hash aggregation ([details](docs/pipeline_runtime.md)).
- **Larger-than-memory Execution:** Memory-aware pipeline breakers, partitioning, recursive repartitioning, and disk spilling ([details](docs/configuration.md)).
- **Native Heap Scan Optimization:** PostgreSQL `ReadStream` prefetching and LLVM JIT tuple deformation ([details](docs/pipeline_runtime.md)).
- **Built-in Execution Tracing:** Lock-free per-process timelines exported to Chrome Trace / Perfetto JSON ([details](docs/execution_trace.md)).

## Architecture

![pg_yaap system architecture](imgs/arch.png)

1. **Query Optimization:** The planner hook routes admitted analytical `SELECT` queries through YAAP's logical and physical optimizer.
2. **Pipeline Construction:** The executor hook splits the physical plan at blocking operators into Event DAG pipelines in shared memory.
3. **Parallel Execution:** A Leader coordinates workers scanning native heap tables and processing vectorized batches.
4. **Result Delivery:** Output batches materialize back into PostgreSQL tuple slots via the native protocol.

Scheduler details and worker coordination: [docs/pipeline_runtime.md](docs/pipeline_runtime.md).

## Benchmark

See the top snapshot card above; full methodology, charts, and per-query breakdowns live under [docs/benchmarks/](docs/benchmarks/README.md):

- **TPC-H SF10 & TPC-DS (SF10 / SF100):** Executed on **Apple M4 Pro (14 cores: 10 P-cores + 4 E-cores, 24 GB RAM)** against PostgreSQL `18.3` `UTF8` native heap tables without secondary indexes.
  - **TPC-H SF10:** Compares each engine under **independently tuned configurations** (`pg_yaap` `12GB SB / io=3 / 7w` vs `pg_duckdb v1.2.2` `512MB SB / sync / 14w`; under identical `4GB SB / 12w` server settings, `pg_yaap` runs in `13.12 s` vs `pg_duckdb 62.16 s` (**4.74×**)). Figures are **warm-cache (`warm2`)** results; see [tpch-sf10.md](docs/benchmarks/tpch-sf10.md).
  - **TPC-DS (SF10 / SF100):** Controlled runs sharing the **same PostgreSQL 18.3 server configuration** (`4GB shared_buffers`, `12` workers, worker AIO). `pg_yaap.memory_limit` caps shared DSA breaker payloads rather than process RSS or `shared_buffers` ([docs/configuration.md](docs/configuration.md)).
- **TPC-H SF100 (`~129 GiB`):** Executed on a publicly reproducible **Aliyun ECS (`AMD EPYC 9T34` 64 physical cores, `243 GiB` RAM, NVMe, PostgreSQL `18.7`, Docker image `v0.0.4`)** over **unindexed native PostgreSQL UTF8 heap tables (zero primary, foreign, or secondary indexes — pure seq-scan workload; see [`docker/tpch/schema.sql`](docker/tpch/schema.sql))** using [`scripts/bench_sf100_4pass.sh`](scripts/bench_sf100_4pass.sh) across **Cold** (OS page cache evicted via `posix_fadvise` + `drop_caches`, no `pg_prewarm`) and **Warm** (all 8 tables `pg_prewarm`ed into `136GB shared_buffers`) passes with strict single-engine hook isolation (`io_method=sync`, `300s` timeout; `pg_yaap` `56` workers / `64GB`, tuned `pg_duckdb` `threads=64 / scan_workers=16 / scan_threads=16 / 48GiB`). See [tpch-sf100-aliyun-ecs.md](docs/benchmarks/tpch-sf100-aliyun-ecs.md).

| Suite | `pg_yaap` | `pg_duckdb` | `PostgreSQL 18.3` | Detailed Breakdown & Charts |
|---|---:|---:|---:|---|
| **TPC-H SF10** (`22/22`, M4 Pro) | **8.8 s** | 58.5 s (`v1.2.2`) | 146.0 s+ (`19/22`, `3×30s` TO) | [tpch-sf10.md](docs/benchmarks/tpch-sf10.md) (`6.65×`; tuning: [`pg_yaap`](docs/pg_yaap_tpch_sf10_tuning.md) / [`pg_duckdb`](docs/pg_duckdb_tpch_sf10_tuning.md)) |
| **TPC-H SF100** (`22/22`, ECS 64C) | **50.8 s** (warm) / **414.9 s** (cold) | 806.5 s (warm) / 1,072.0 s (cold) | — | [tpch-sf100-aliyun-ecs.md](docs/benchmarks/tpch-sf100-aliyun-ecs.md) (**`15.88×`** warm / **`2.58×`** cold; geomean **`11.40×`** / **`6.10×`**) |
| **TPC-DS SF10** (`103/103`, M4 Pro) | **191.5 s** (`100`) / **204.5 s** (`103`) | 304.6 s (`100`, `1` TO / `2` Err) | — | [tpcds-sf10.md](docs/benchmarks/tpcds-sf10.md) (`1.59×` total / `2.21×` geomean) |
| **TPC-DS SF100** (`103/103`, M4 Pro) | **1,535.7 s** (`98`) / **1,818.6 s** (`103`) | 2,384.4 s (`98`, `3` TO / `2` Err) | — | [tpcds-sf100.md](docs/benchmarks/tpcds-sf100.md) (`1.55×` total / `1.77×` geomean) |

## Execution in Action

Real trace of TPC-H SF10 Q18 captured by YAAP's tracing system: **12 workers**, **8 pipelines**, **`1.287 s` query time**, **`0` dropped events**, and `RUN / COMBINE / FINALIZE` stages across parallel workers.

![Parallel execution trace of TPC-H SF10 Q18](imgs/execution_trace_q18.svg)

Raw trace JSON: [docs/tpch_sf10_q18_trace.json](docs/tpch_sf10_q18_trace.json) · Stage walkthrough and trace usage: [docs/execution_trace.md](docs/execution_trace.md)

## Status & Limitations

`pg_yaap` is an **experimental extension**—not a storage engine, OLTP accelerator, or PostgreSQL fork.

- **Supported:** Analytical `SELECT` over native heap tables (`INNER`/`LEFT`/`RIGHT`/`FULL OUTER`/`SEMI`/`ANTI`/`MARK`/`SINGLE` joins, cross products, subquery decorrelation, CTE reuse, hash/perfect-hash aggregation, `DISTINCT`, `ROLLUP`/`GROUPING SETS`, window functions, set operations (`UNION`/`UNION ALL`/`INTERSECT`/`EXCEPT`), top-N, sort, filter, projection).
- **Numeric precision:** Hot scan and expression paths encode `NUMERIC` as scaled `int64` with automatic runtime promotion to 128-bit (`__int128`) on expression overflow and 128-bit `SUM`/`AVG` accumulators (up to 38 digits); arbitrary-precision `NUMERIC` beyond 128-bit or `NaN`/`Infinity` is not supported.
- **Execution limits:** Single-threaded final `ORDER BY`, and no `TEMP TABLE` worker access.
- **Unsupported:** `EXPLAIN ANALYZE`, special cursors (`SCROLL`/`HOLD`/`BACKWARD`/`REWIND`/`MARK`), and DML.
- **No silent fallback:** Before admission, non-`SELECT`, DDL, unsupported cursors, `pg_yaap.enabled = off`, and unsupported shapes stay on PostgreSQL. Once registered, runtime failures raise `ereport(ERROR)` instead of falling back silently.

## Roadmap

Areas for future work, without committed delivery dates:

- PostgreSQL version support and SQL correctness coverage.
- Linux x86_64 and ARM64 performance validation.
- Concurrent analytical workloads, resource management, observability, and stability.

## Testing

```bash
meson test -C build --print-errorlogs
```

Python suite, environment variables, and CI details: [docs/testing.md](docs/testing.md).

## Documentation

- **Core Architecture:** [AGENTS.md](AGENTS.md) · [Pipeline Runtime](docs/pipeline_runtime.md) ([diagram](imgs/pipeline_runtime.svg))
- **Usage & Validation:** [Configuration](docs/configuration.md) · [Docker & TPC-H](docs/docker.md) · [Benchmarks](docs/benchmarks/README.md) ([TPC-H SF10](docs/benchmarks/tpch-sf10.md) / [SF100 (ECS)](docs/benchmarks/tpch-sf100-aliyun-ecs.md) · [TPC-DS SF10](docs/benchmarks/tpcds-sf10.md) / [SF100](docs/benchmarks/tpcds-sf100.md)) · [SF10 Tuning: pg_yaap](docs/pg_yaap_tpch_sf10_tuning.md) / [pg_duckdb](docs/pg_duckdb_tpch_sf10_tuning.md) · [Execution Tracing](docs/execution_trace.md) · [Testing](docs/testing.md) · [Offline Linux Build](docs/offline-linux-build.md)

## Acknowledgements & License

Thanks to **PostgreSQL** for its hooks and storage/IPC infrastructure, and to **DuckDB** for optimization and vectorized execution inspiration. Licensed under **Apache License 2.0** ([LICENSE](LICENSE)).
