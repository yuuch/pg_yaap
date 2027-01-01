<p align="center">
  <img src="imgs/logo.png" alt="pg_yaap logo" width="240" />
</p>

<h1 align="center">pg_yaap</h1>

<p align="center"><sub>YET ANOTHER ANALYTICAL PROCESSING ENGINE</sub></p>

<h2 align="center">Yet another. Unlike any other.</h2>

<p align="center">
  A standalone analytical query engine for PostgreSQL — own optimizer, multi-process vectorized execution, native heap storage.
</p>

<p align="center">
  <a href="https://github.com/yuuch/pg_yaap/actions/workflows/pg_yaap-ci.yml"><img src="https://github.com/yuuch/pg_yaap/actions/workflows/pg_yaap-ci.yml/badge.svg" alt="CI" /></a>
  <img src="https://img.shields.io/badge/PostgreSQL-15--19-336791" alt="PostgreSQL 15–19" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue" alt="Apache License 2.0" /></a>
  <img src="https://img.shields.io/badge/Status-Experimental-orange" alt="Experimental" />
</p>

<p align="center">
  <a href="README.zh.md">中文</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#compatibility">Compatibility</a> ·
  <a href="#documentation">Docs</a>
</p>

<p align="center">
  <strong>15.88×</strong> TPC-H SF100 warm vs pg_duckdb (22/22) · <strong>373.06 s</strong> TPC-DS SF100 (103/103, v0.0.7)
</p>
<p align="center">
  <sub>No ETL · No columnar replicas · No storage changes · No PostgreSQL fork</sub>
</p>

## Why pg_yaap

PostgreSQL's row-at-a-time executor is built for OLTP, not analytical scans, joins, and aggregations. pg_yaap runs as an extension on your existing heap tables — no data migration, no schema changes, no fork — and replaces analytical planning and execution with a vectorized, multi-process engine.

## Benchmarks

Project-run results on native PostgreSQL heap tables (not audited TPC results; completion alone does not establish result equivalence).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="imgs/benchmark_snapshot_dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="imgs/benchmark_snapshot_light.svg" />
    <img src="imgs/benchmark_snapshot_light.svg" width="820" alt="TPC-H SF100: pg_yaap 50.80 s warm / 414.91 s cold vs pg_duckdb 806.50 s warm / 1072.03 s cold (22/22 queries)." />
  </picture>
</p>

| Benchmark | Hardware / PG | pg_yaap | pg_duckdb | Speedup |
|---|---|---:|---:|---:|
| **TPC-H SF100** (warm, 22/22) | EPYC 9T34 64 vCPU, 243 GiB, PG 18.7 | **50.80 s** | 806.50 s | **15.88×** |
| **TPC-H SF100** (cold, 22/22) | EPYC 9T34 64 vCPU, 243 GiB, PG 18.7 | **414.91 s** | 1072.03 s | **2.58×** |
| **TPC-DS SF100** (warm, 103/103) | EPYC 9T34 64C, 256 GB, PG 18.7 | **373.06 s** | — | — |
| **TPC-H SF10** (warm, 22/22) | Apple M4 Pro 14C, 24 GB, PG 18.3 | **7.39 s** | 58.47 s | **7.91×** |
| **TPC-DS SF10** (warm, 100/103) | Apple M4 Pro 14C, 24 GB, PG 18.3 | **49.65 s** | 304.62 s | **6.14×** |

<sub>TPC-H SF100 (~129 GiB PGDATA): same PG config, independently tuned engine settings (memory limits differ); warm prewarmed all 8 tables, cold cleared PG/OS caches before the sequence. TPC-DS SF100 (v0.0.7, 108 GB PGDATA, `io_workers=8`, `parallel_max_workers=56`, `memory_limit='64GB'`, `numeric_mode='bounded'`): `runs=1`, prewarmed, pg_yaap only (excl. Q67: 273.04 s). M4 Pro: independently tuned warm configs (under identical PG settings, TPC-H SF10 is 13.12 s vs 62.16 s = 4.74×); TPC-DS SF10 compares the 100 mutually completed queries (pg_yaap completed all 103 in 51.02 s).</sub>

Reports: [TPC-H SF100](docs/benchmarks/tpch-sf100-aliyun-ecs.md) · [TPC-DS SF100](docs/benchmarks/tpcds-sf100-aliyun-ecs.md) · [All results](docs/benchmarks/README.md)

## Quick Start

### Docker

```bash
# 3-way TPC-H comparison: PG 19 + pg_yaap + pg_duckdb (replace `tpch` with `tpcds` for TPC-DS)
docker run --rm --shm-size=2g ghcr.io/yuuch/pg_yaap:latest tpch --sf 1

# Lightweight PG 19 + pg_yaap server
docker run -d --name pg_yaap --shm-size=2g -p 5432:5432 ghcr.io/yuuch/pg_yaap:slim
```

See the [Docker guide](docs/docker.md) for persistence and tuning.

### Prebuilt Release (Linux)

Tarballs for PostgreSQL 15–19 (`x86_64` / `aarch64`, single `pg_yaap.so` with static LLVM JIT) are on GitHub Releases:

```bash
tar -xzf pg_yaap-<version>-pg<15..19>-linux-<arch>.tar.gz
cd pg_yaap-<version>-pg<15..19>-linux-<arch>
./install.sh --pg-config "$(command -v pg_config)"
```

### Build from Source

Requires PostgreSQL 15–19 dev headers, `pg_config`, LLVM (`llvm-config`), a C++20 compiler, Meson, and Ninja. Pass `-Dllvm_config=/path/to/llvm-config-XX` to match PostgreSQL's LLVM major version when linking dynamically, or use `-Dllvm_link_static=true`. See [meson_options.txt](meson_options.txt).

```bash
meson setup build -Dpg_config="$(command -v pg_config)" -Dbuildtype=release
meson compile -C build && meson install -C build
```

### Usage

```sql
LOAD 'pg_yaap';
SET pg_yaap.enabled = on;
SET pg_yaap.parallel_max_workers = 4;

-- Assumes TPC-H `lineitem` is loaded; use EXPLAIN / EXPLAIN ANALYZE to verify takeover.
SELECT l_returnflag, SUM(l_extendedprice * (1 - l_discount)) AS revenue
FROM lineitem GROUP BY l_returnflag;

SET pg_yaap.enabled = off; -- switch back to native PostgreSQL
```

Requires privileges to `LOAD` and free background worker slots. Full standalone example: [docs/quick-start.md](docs/quick-start.md).

## Architecture

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="imgs/architecture_dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="imgs/architecture_light.svg" />
    <img src="imgs/architecture_light.svg" alt="YAAP optimizer and multi-process execution on PostgreSQL infrastructure" width="820" />
  </picture>
</p>

Eligible queries enter via `planner_hook`, are optimized and executed on PostgreSQL parallel workers over DSM/DSA shared memory, and return through standard PostgreSQL interfaces — leaving heap storage untouched.

- **Optimizer** — logical/physical planning, exact `DPhyp` join ordering, predicate pushdown, subquery decorrelation, CTE reuse.
- **Vectorized execution** — columnar batches, vectorized expressions, selection vectors, built-in LLVM JIT tuple deform.
- **Parallel pipeline runtime** — explicit event DAG, reusable workers, `ReadStream` heap & B-tree/bitmap scans.
- **Operators & spilling** — radix hybrid hash join, range join, runtime Bloom/Min-Max/Top-N filters, hash/perfect-hash agg, parallel `PrefixSort`, streaming windows, disk spill.
- **Observability** — `EXPLAIN ANALYZE` operator stats and Chrome Trace / Perfetto timelines.

Details: [Pipeline Runtime](docs/pipeline_runtime.md).

<details>
<summary><strong>Execution trace example (TPC-H SF10 Q18, 12 workers, 1.287 s)</strong></summary>

<p align="center"><img src="imgs/execution_trace_q18.svg" alt="Recorded TPC-H SF10 Q18 execution timeline" width="820" /></p>
<p><a href="docs/traces/tpch_sf10_q18_trace.json">Trace JSON</a> · <a href="https://ui.perfetto.dev/">Perfetto UI</a> · <a href="docs/execution_trace.md">Tracing docs</a></p>

</details>

## Compatibility

Experimental, single source tree for **PostgreSQL 15–19**, focused on analytical `SELECT` over native heap tables. Unsupported queries stay on PostgreSQL before admission; errors after admission are raised directly.

| | Summary |
|---|---|
| ✅ **Supported** | All joins (incl. `SEMI`/`ANTI`/`MARK`/`SINGLE`, range), `LATERAL`/correlated subqueries, recursive & non-recursive CTEs, set ops, `ROLLUP`/`CUBE`/`GROUPING SETS`, `DISTINCT`/ordered-set aggs, streaming windows (`ROWS`/`RANGE`/`GROUPS`), `DISTINCT ON`, `TABLESAMPLE`, prepared statements, `EXPLAIN ANALYZE`, heap/index/bitmap scans, populated matviews, partitioned/inherited tables with pruning, PG 18+ virtual generated columns, temp tables, core types (numeric, deterministic text, temporal, `uuid`, `bytea`, enums, 1D arrays) |
| ⚠️ **Limited** | `NUMERIC` incl. `NaN`/`±Infinity` (`p≤18` uses 64-bit fixed-point + JIT; `p=19..38, s≤18` uses 128-bit interpreter; `strict` default executes unconstrained/wide/exact-division `NUMERIC` via arbitrary-precision `VARNUMERIC`, while `bounded` maps unconstrained `NUMERIC` to `DECIMAL(18,3)`), leader-only temp tables, forward-only cursors materialize on first fetch, exact `DPhyp` up to 24 relations (greedy beyond), no `SEARCH`/`CYCLE` in recursive CTEs, memory limit covers shared operator payloads only |
| ❌ **PostgreSQL** | DML (`INSERT`/`UPDATE`/`DELETE`/`MERGE`), DDL/utility queries, data-modifying CTEs, `FOR UPDATE`/`SHARE`, RLS/`security_barrier` views, FDWs/non-heap AMs, unpopulated matviews, sequences & MVCC system columns, `VOLATILE`/`PARALLEL UNSAFE`/SRFs, `SCROLL`/`HOLD` cursors, constrained domains, 2D `ARRAY_AGG`, non-deterministic ICU collations for hash/group/order |

Full matrix: [docs/compatibility.md](docs/compatibility.md).

## Documentation

[Docker](docs/docker.md) · [Quick Start](docs/quick-start.md) · [Configuration](docs/configuration.md) · [Compatibility](docs/compatibility.md) · [Pipeline Runtime](docs/pipeline_runtime.md) · [Benchmarks](docs/benchmarks/README.md) · [Tracing](docs/execution_trace.md) · [Testing](docs/testing.md) · [Release Qualification](docs/release_qualification.md)

## Contributing & License

Run tests with `meson test -C build --print-errorlogs` (see [Testing](docs/testing.md)). Bug reports should include PG/pg_yaap versions, OS/arch, minimal SQL, settings, plan, and expected vs actual output.

Built on PostgreSQL's hooks, storage, and IPC; inspired by DuckDB's optimizer and vectorized execution. Licensed under [Apache License 2.0](LICENSE).
