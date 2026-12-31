<p align="center">
  <img src="imgs/logo.png" alt="pg_yaap logo" width="280" />
</p>

<h1 align="center">pg_yaap</h1>

<p align="center"><sub>YET ANOTHER ANALYTICAL PROCESSING ENGINE</sub></p>

<h2 align="center">Yet another. Unlike any other.</h2>

<p align="center">
  A standalone analytical query engine for PostgreSQL — its own optimizer,
  multi-process vectorized execution, native heap storage.
</p>

<p align="center">
  <a href="https://github.com/yuuch/pg_yaap/actions/workflows/pg_yaap-ci.yml"><img src="https://github.com/yuuch/pg_yaap/actions/workflows/pg_yaap-ci.yml/badge.svg" alt="CI" /></a>
  <img src="https://img.shields.io/badge/PostgreSQL-15--19-336791" alt="PostgreSQL 15–19" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue" alt="Apache License 2.0" /></a>
  <img src="https://img.shields.io/badge/Status-Experimental-orange" alt="Experimental" />
</p>

<p align="center">
  <a href="README.zh.md">中文</a> ·
  <a href="#why-pg_yaap">Why</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#compatibility">Compatibility</a> ·
  <a href="#documentation">Docs</a>
</p>

<p align="center">
  <strong>15.88×</strong> on TPC-H SF100 (warm) vs pg_duckdb (22/22) · <strong>373.06 s</strong> on TPC-DS SF100 (103/103, pg_yaap v0.0.7)
</p>
<p align="center">
  <sub>No ETL · No columnar replicas · No storage changes · No separate database · No PostgreSQL fork</sub>
</p>

## Why pg_yaap

**Same data. A whole new engine.** PostgreSQL's executor processes rows one at a time — a design that serves transactional workloads well but leaves an order of magnitude of performance unrealized on analytical scans, joins, and aggregations. pg_yaap adds a dedicated analytical engine to PostgreSQL:

- **An order of magnitude on analytics.** On native heap tables, TPC-H SF100 completes 15.88× faster (warm) than pg_duckdb on the same server; TPC-H SF10 finishes in 7.39 s vs 58.47 s on an Apple M4 Pro.
- **Nothing moves.** pg_yaap is an extension that scans your existing heap tables directly, in parallel. Data, schema, backups, and tooling stay exactly where they are.

## Benchmarks

These are project-run results on native PostgreSQL heap tables. They are not audited TPC results, and query completion alone does not establish result-set correctness.

### TPC-H SF100 — Aliyun ECS

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="imgs/benchmark_snapshot_dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="imgs/benchmark_snapshot_light.svg" />
    <img src="imgs/benchmark_snapshot_light.svg" width="840" alt="TPC-H SF100 on native PostgreSQL heap tables: pg_yaap 50.80 seconds warm and 414.91 seconds cold; pg_duckdb 806.50 seconds warm and 1072.03 seconds cold. Speedups: 15.88x warm and 2.58x cold. Both engines completed all 22 queries." />
  </picture>
</p>

| Cache state | pg_yaap | pg_duckdb | Speedup |
|---|---:|---:|---:|
| Warm | **50.80 s** | 806.50 s | **15.88×** |
| Cold start | **414.91 s** | 1072.03 s | **2.58×** |

AMD EPYC 9T34, 64 guest-visible CPUs, 243 GiB RAM, PostgreSQL 18.7, and approximately 129 GiB of PGDATA. SF100 denotes the TPC-H scale factor, not the heap size. Both engines completed all 22 queries in both conditions on the same dataset and server configuration with independently selected engine parameters; their memory limits have different semantics. All eight tables were explicitly prewarmed for warm runs. For cold-start runs PostgreSQL and OS caches were cleared before the sequence; later queries can benefit from earlier reads.

[Full SF100 report](docs/benchmarks/tpch-sf100-aliyun-ecs.md) · [All results](docs/benchmarks/README.md)

### TPC-DS SF100 — Aliyun ECS

| Engine | Completed | Total (DB / Wall) | Excl. `Q67` (102 stmts) |
|---|---:|---:|---:|
| **pg_yaap `v0.0.7`** | **103 / 103** | **373.06 s** / 374.23 s | **273.04 s** |

AMD EPYC 9T34, 64 physical cores, 256 GB RAM, PostgreSQL 18.7, `io_method=worker` (`io_workers=8`), `pg_yaap.parallel_max_workers=56`, `memory_limit='64GB'`, `numeric_mode='bounded'`, and 107 GB of main heap tables (108 GB PGDATA) explicitly prewarmed into `136GB shared_buffers` (`runs=1`, no warmup pass; `pg_yaap` only, no `pg_duckdb` comparison).

[Full TPC-DS SF100 report](docs/benchmarks/tpcds-sf100-aliyun-ecs.md) · [All results](docs/benchmarks/README.md)

<details>
<summary><strong>More results — Apple M4 Pro</strong></summary>

14-core Apple M4 Pro, 24 GB unified memory, PostgreSQL 18.3.

| Benchmark | pg_yaap | pg_duckdb | Speedup |
|---|---:|---:|---:|
| TPC-H SF10 | **7.39 s** | 58.47 s | **7.91×** |
| TPC-DS SF10 | **49.65 s** | 304.62 s | **6.14×** |

Both suites use independently tuned warm-cache configurations (PostgreSQL server and engine settings differ between engines). Under identical PostgreSQL server settings, TPC-H SF10 takes 13.12 s on pg_yaap and 62.16 s on pg_duckdb (4.74×). TPC-DS SF10 compares the 100 mutually completed statements (pg_yaap Pass 2 at `f1d4143`; all 103 statements completed in 51.02 s, best 50.14 s). The [benchmark index](docs/benchmarks/README.md) preserves native PostgreSQL baselines and per-query timings.

</details>

## Quick Start

### Try with Docker

Multi-architecture Docker images are available in two variants: `:latest` (PostgreSQL 19, `pg_yaap`, `pg_duckdb`, `tpcgen-cli`, and TPC-H / TPC-DS runners) and `:slim` (pure PostgreSQL 19 + `pg_yaap`):

```bash
# Run a one-shot 3-way TPC-H comparison (use `tpcds` for TPC-DS)
docker run --rm --shm-size=2g \
  ghcr.io/yuuch/pg_yaap:latest tpch --sf 1

# Or run a lightweight PostgreSQL 19 + pg_yaap server
docker run -d --name pg_yaap --shm-size=2g -p 5432:5432 \
  ghcr.io/yuuch/pg_yaap:slim
```

This streams the dataset directly into PostgreSQL heap tables and runs a three-way comparison.

See the [Docker guide](docs/docker.md) for persistent data, configuration, and benchmark options. `latest` is for trying the project, not reproducing a historical benchmark.

### Build from Source

Requires PostgreSQL 15–19 development headers, `pg_config`, LLVM (`llvm-config`), a C++20 compiler, Meson, and Ninja. When PostgreSQL is built with LLVM and you link LLVM dynamically (the default), pass `-Dllvm_config=/path/to/llvm-config-XX` matching PostgreSQL's LLVM major version (or use `-Dllvm_link_static=true`). Portable prebuilt Linux tarballs (`x86_64` / `aarch64` for PostgreSQL 15–19, with statically linked LLVM JIT built into `pg_yaap.so`) are also published on GitHub Releases.

```bash
meson setup build -Dpg_config="$(command -v pg_config)" \
  -Dbuildtype=release
meson compile -C build
meson install -C build
```

See [build options](meson_options.txt).

### Run an Analytical Query

After installing pg_yaap, enable it for the current session:

```sql
LOAD 'pg_yaap';
SET pg_yaap.enabled = on;
SET pg_yaap.parallel_max_workers = 4;
```

`LOAD` requires appropriate PostgreSQL privileges. Parallel execution also requires available background worker slots. This example assumes that the TPC-H `lineitem` table has already been loaded; it is not a built-in PostgreSQL table:

```sql
SELECT l_returnflag,
       SUM(l_extendedprice * (1 - l_discount)) AS revenue
FROM lineitem
GROUP BY l_returnflag;
```

Use `EXPLAIN` or `EXPLAIN ANALYZE` to inspect the selected plan and per-operator execution statistics. To switch back to native PostgreSQL, run `SET pg_yaap.enabled = off;`. See the [standalone example](docs/quick-start.md) for table creation, sample data, and execution-path verification.

## Architecture

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="imgs/architecture_dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="imgs/architecture_light.svg" />
    <img src="imgs/architecture_light.svg" alt="YAAP optimizer and multi-process execution on PostgreSQL infrastructure" width="840" />
  </picture>
</p>

YAAP replaces analytical optimization and execution while retaining PostgreSQL's storage infrastructure. For eligible queries, the planner hook invokes YAAP's optimizer; its physical plan is transformed into pipelines with execution dependencies. A leader coordinates PostgreSQL worker processes, shared memory supports parallel operators and intermediate state, and results return through PostgreSQL's existing interfaces. The storage format remains the native heap.

What's inside:

- **Independent query optimizer** — logical and physical optimization, cost-based join ordering (exact `DPhyp`), predicate pushdown, subquery decorrelation, CTE reuse.
- **Vectorized execution** — in-memory columnar batches, vectorized expressions, selection-based filtering.
- **PostgreSQL-native parallel runtime** — explicit event DAG, multi-process pipelines, DSM/DSA shared state, reusable workers.
- **Analytical operators** — radix-partitioned hybrid hash joins, inequality range joins, runtime Bloom/Min-Max/Top-N filters, hash and perfect-hash aggregation, prefix-sorted parallel sorting (local runs + parallel K-way Merge Path), streaming window execution.
- **Larger-than-memory processing** — memory-aware partitioning and disk spilling for supported operators.
- **Native heap & index access** — PostgreSQL `ReadStream` heap scans, B-tree index / bitmap heap scans, built-in LLVM JIT tuple deformation.
- **Execution observability** — `EXPLAIN ANALYZE` per-operator statistics and per-process timelines exported to Chrome Trace / Perfetto.

See [Pipeline Runtime](docs/pipeline_runtime.md) for scheduler, operator, and shared-memory details.

<details>
<summary><strong>See YAAP's parallel execution in action</strong></summary>

<p>A recorded TPC-H SF10 Q18 execution shows 12 workers, 8 pipelines, and RUN / COMBINE / FINALIZE stages. Query time: 1.287 seconds.</p>
<p align="center"><img src="imgs/execution_trace_q18.svg" alt="Recorded TPC-H SF10 Q18 execution timeline" width="840" /></p>
<p><a href="docs/traces/tpch_sf10_q18_trace.json">Raw trace JSON</a> · <a href="https://ui.perfetto.dev/">Perfetto UI</a> · <a href="docs/execution_trace.md">Tracing documentation</a>. Download the JSON and import it into Perfetto to inspect it.</p>

</details>

## Compatibility

**pg_yaap is experimental software**, focused on analytical `SELECT` workloads over native PostgreSQL heap tables across **PostgreSQL 15–19** from a single source tree. It does not replace PostgreSQL's storage, transaction, or security infrastructure. Unsupported queries remain on native PostgreSQL before admission, and execution errors on admitted queries are raised directly.

Three limits are worth knowing up front:

- **`NUMERIC` precision.** Declared `NUMERIC(p, s)` is supported up to precision 38 and scale 18, including `NaN` and `±Infinity`. By default (`pg_yaap.numeric_mode = 'strict'`), unconstrained `NUMERIC` and expressions prone to fixed-scale truncation or overflow stay on PostgreSQL; `'bounded'` mode admits unconstrained `NUMERIC` as `(18, 3)` with bounded rounding.
- **Session temp tables** automatically execute leader-only (single-process), and some final stages — such as the last ordered-output merge — remain serial.
- **Forward-only cursors** (`DECLARE ... CURSOR` / `FETCH n`) materialize the full result on the first bounded fetch rather than streaming incrementally.

| | Summary |
|---|---|
| ✅ **Supported** | All join types (incl. `SEMI`/`ANTI`/`MARK`/`SINGLE` and range joins), `LATERAL` and correlated subqueries, recursive and non-recursive CTEs, `UNION`/`INTERSECT`/`EXCEPT`, `ROLLUP`/`CUBE`/`GROUPING SETS`, general/`DISTINCT`/ordered-set aggregates, streaming window functions with `ROWS`/`RANGE`/`GROUPS` frames, `DISTINCT ON`, `TABLESAMPLE`, prepared statements, `EXPLAIN ANALYZE`, heap/index/bitmap scans, populated materialized views, partitioned and inherited tables with pruning, PostgreSQL 18+ virtual generated columns, session temp tables, and the core type set (numeric, text with deterministic collations, temporal, `uuid`, `bytea`, enums, 1D arrays) |
| ⚠️ **Limited** | `NUMERIC` bounded as above (precision 19–38 decimals run interpreter-only, without JIT deform), leader-only temp-table execution, exact `DPhyp` join enumeration up to 24 relations (greedy beyond), `WITH RECURSIVE` without `SEARCH`/`CYCLE`, memory accounting that covers shared operator payloads only |
| ❌ **Stays on PostgreSQL** | `INSERT`/`UPDATE`/`DELETE`/`MERGE`, DDL and utility statements wrapping queries, data-modifying CTEs, `FOR UPDATE`/`FOR SHARE` locks, RLS and `security_barrier` views, FDWs and non-heap access methods, unpopulated materialized views, sequences and MVCC system columns, `VOLATILE`/`PARALLEL UNSAFE` functions and set-returning functions, `SCROLL`/`WITH HOLD` cursors, constrained domains, nested 2D `ARRAY_AGG`, and non-deterministic ICU collations for hashing/grouping/ordering |

The full support matrix, execution notes, and admission semantics: [docs/compatibility.md](docs/compatibility.md).

## Documentation

| Area | Documents |
|---|---|
| Getting started | [Docker](docs/docker.md), [Quick Start](docs/quick-start.md) |
| Configuration | [Configuration reference](docs/configuration.md) |
| Compatibility | [SQL support matrix & limitations](docs/compatibility.md) |
| Architecture | [Pipeline runtime](docs/pipeline_runtime.md) |
| Performance | [Benchmarks](docs/benchmarks/README.md), [TPC-H SF100](docs/benchmarks/tpch-sf100-aliyun-ecs.md), [TPC-DS SF100](docs/benchmarks/tpcds-sf100-aliyun-ecs.md) |
| Observability | [Execution tracing](docs/execution_trace.md) |
| Development | [Testing](docs/testing.md), [Release qualification](docs/release_qualification.md) |

## Contributing

```bash
meson test -C build --print-errorlogs
```

See [Testing](docs/testing.md) for suites, requirements, and CI details. Bug reports, reproducible correctness issues, benchmark results, and technical discussions are welcome. For query issues, include PostgreSQL and pg_yaap versions, OS and CPU architecture, minimal schema and SQL, relevant settings and plan, and expected and actual results.

## Acknowledgements & License

Thanks to PostgreSQL for its hooks and storage and IPC infrastructure, and to DuckDB for optimization and vectorized execution inspiration. Licensed under [Apache License 2.0](LICENSE).
