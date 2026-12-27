# pg_yaap

<p align="center">
  <img src="imgs/logo.png" alt="pg_yaap logo" width="320" />
</p>

<p align="center">
  <strong>Blazing-fast OLAP. Native PostgreSQL.</strong>
  <br />
  An independent query optimizer and multi-process
  vectorized execution engine for PostgreSQL.
</p>

<p align="center">
  <a href="https://github.com/yuuch/pg_yaap/actions/workflows/pg_yaap-ci.yml"><img src="https://github.com/yuuch/pg_yaap/actions/workflows/pg_yaap-ci.yml/badge.svg" alt="CI" /></a>
  <img src="https://img.shields.io/badge/PostgreSQL-18.x-336791" alt="PostgreSQL 18.x" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue" alt="Apache License 2.0" /></a>
  <img src="https://img.shields.io/badge/Status-Experimental-orange" alt="Experimental" />
</p>

<p align="center">
  <a href="README.zh.md">中文</a> · <a href="#overview">Overview</a> · <a href="#quick-start">Quick Start</a> · <a href="#architecture">Architecture</a> · <a href="#benchmarks">Benchmarks</a> · <a href="#status--limitations">Limitations</a> · <a href="#documentation">Docs</a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="imgs/benchmark_snapshot_dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="imgs/benchmark_snapshot_light.svg" />
    <img src="imgs/benchmark_snapshot_light.svg" width="840" alt="TPC-H SF100 on native PostgreSQL heap tables: pg_yaap 50.80 seconds warm and 414.91 seconds cold; pg_duckdb 806.50 seconds warm and 1072.03 seconds cold. Speedups: 15.88x warm and 2.58x cold. Both engines completed all 22 queries." />
  </picture>
</p>

<p align="center"><strong>50.80 s warm · 15.88× speedup</strong> · <strong>414.91 s cold · 2.58× speedup</strong></p>
<p align="center"><sub>Aliyun ECS · AMD EPYC 9T34 · 64 guest-visible CPUs · 243 GiB RAM · PostgreSQL 18.7. Both engines completed all 22 queries. Independently configured engine parameters.</sub></p>
<p align="center"><a href="docs/benchmarks/tpch-sf100-aliyun-ecs.md">Full SF100 Results</a> · <a href="docs/benchmarks/README.md">Benchmark Methodology</a> · <a href="scripts/bench_sf100_4pass.sh">Reproduction Script</a></p>

## Overview

pg_yaap is a high-performance OLAP query engine built around PostgreSQL's native multi-process architecture.

**Keep your data. Keep your database. Accelerate your analytics.**

- **No ETL** — analyze existing PostgreSQL data directly.
- **No Columnar Replicas** — no additional analytical copies to maintain.
- **No Storage Changes** — retain native PostgreSQL heap tables.
- **No Separate Database** — analytics within PostgreSQL.
- **No PostgreSQL Fork** — deploy as an extension.

Just PostgreSQL, with a modern analytical query engine.

## Quick Start

### Try with Docker

Multi-architecture Docker images are available in two variants: `:latest` (PostgreSQL 18, `pg_yaap`, `pg_duckdb`, `tpcgen-cli`, and TPC-H / TPC-DS runners) and `:slim` (pure PostgreSQL 18 + `pg_yaap`):

```bash
# Run a one-shot 3-way TPC-H comparison (use `tpcds` for TPC-DS)
docker run --rm --shm-size=2g \
  ghcr.io/yuuch/pg_yaap:latest tpch --sf 1

# Or run a lightweight PostgreSQL 18 + pg_yaap server
docker run -d --name pg_yaap --shm-size=2g -p 5432:5432 \
  ghcr.io/yuuch/pg_yaap:slim
```

This streams the dataset directly into PostgreSQL heap tables and runs a three-way comparison.

See the [Docker guide](docs/docker.md) for persistent data, configuration, and benchmark options. `latest` is for trying the project, not reproducing a historical benchmark.

### Build from Source

Requires PostgreSQL 18 development headers, `pg_config`, a C++20 compiler, Meson, and Ninja. LLVM is required to explicitly enable the optional JIT provider.

```bash
meson setup build -Dpg_config="$(command -v pg_config)" \
  -Dbuildtype=release -Djit=auto
meson compile -C build
meson install -C build
```

See [build options](meson_options.txt) and the [offline build guide](docs/offline-linux-build.md).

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

## Key Features

- **Independent query optimizer:** logical and physical optimization, cost-based join ordering, predicate pushdown, subquery decorrelation, and CTE reuse.
- **Vectorized execution:** in-memory columnar batches, vectorized expressions, and selection-based filtering.
- **PostgreSQL-native parallel runtime:** multi-process pipelines, DSM/DSA, event dependencies, and reusable workers.
- **Analytical operators:** partitioned Hybrid Hash Joins, range joins, runtime Bloom/Min-Max/Top-N filters, hash and perfect-hash aggregation, prefix-sorted parallel sorting (local runs + K-way Merge Path), and streaming window execution.
- **Larger-than-memory processing:** memory-aware partitioning and disk spilling for supported operators.
- **Native heap & index scanning:** PostgreSQL `ReadStream` heap scans, B-tree index / bitmap heap scans, and optional LLVM JIT tuple deformation.
- **Execution observability:** `EXPLAIN ANALYZE` per-operator statistics and per-process timelines exported to Chrome Trace / Perfetto.

## Architecture

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="imgs/architecture_dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="imgs/architecture_light.svg" />
    <img src="imgs/architecture_light.svg" alt="YAAP optimizer and multi-process execution on PostgreSQL infrastructure" width="840" />
  </picture>
</p>

YAAP replaces analytical optimization and execution while retaining PostgreSQL's storage infrastructure. For eligible queries, the planner hook invokes YAAP's optimizer; its physical plan is transformed into pipelines with execution dependencies. A leader coordinates PostgreSQL worker processes, shared memory supports parallel operators and intermediate state, and results return through PostgreSQL's existing interfaces. The storage format remains the native heap.

See [Pipeline Runtime](docs/pipeline_runtime.md) for scheduler, operator, and shared-memory details.

<details>
<summary><strong>See YAAP's parallel execution in action</strong></summary>

<p>A recorded TPC-H SF10 Q18 execution shows 12 workers, 8 pipelines, and RUN / COMBINE / FINALIZE stages. Query time: 1.287 seconds.</p>
<p align="center"><img src="imgs/execution_trace_q18.svg" alt="Recorded TPC-H SF10 Q18 execution timeline" width="840" /></p>
<p><a href="docs/traces/tpch_sf10_q18_trace.json">Raw trace JSON</a> · <a href="https://ui.perfetto.dev/">Perfetto UI</a> · <a href="docs/execution_trace.md">Tracing documentation</a>. Download the JSON and import it into Perfetto to inspect it.</p>

</details>

## Benchmarks

These project-run results use native PostgreSQL heap tables; they are not audited TPC results.

### TPC-H SF100 — Aliyun ECS

AMD EPYC 9T34, 64 guest-visible CPUs, 243 GiB RAM, PostgreSQL 18.7, and approximately 129 GiB of PGDATA. SF100 denotes the TPC-H scale factor, not the heap size.

| Cache state | pg_yaap | pg_duckdb | Speedup |
|---|---:|---:|---:|
| Warm | **50.80 s** | 806.50 s | **15.88×** |
| Cold start | **414.91 s** | 1072.03 s | **2.58×** |

Both engines completed all 22 queries in both conditions. They used the same dataset and server configuration with independently selected engine parameters; their memory limits have different semantics. All eight tables were explicitly prewarmed for warm runs. For cold-start runs PostgreSQL and OS caches were cleared before the sequence; later queries can benefit from earlier reads. Completion does not establish result-set correctness. See the [full report](docs/benchmarks/tpch-sf100-aliyun-ecs.md) and [reproduction script](scripts/bench_sf100_4pass.sh).

### Additional Results — Apple M4 Pro

14-core Apple M4 Pro, 24 GB unified memory, PostgreSQL 18.3.

| Benchmark | pg_yaap | pg_duckdb | Speedup |
|---|---:|---:|---:|
| TPC-H SF10 | **8.80 s** | 58.47 s | **6.65×** |
| TPC-DS SF10 | **191.51 s** | 304.62 s | **1.59×** |
| TPC-DS SF100 | **1535.66 s** | 2384.36 s | **1.55×** |

TPC-H SF10 uses independently tuned configurations and warm-cache measurements. Under identical PostgreSQL server settings it takes 13.12 s on pg_yaap and 62.16 s on pg_duckdb (4.74×). TPC-DS compares mutually completed statements: 100 at SF10 and 98 at SF100; YAAP completed all 103 statements at both scales. The [benchmark index](docs/benchmarks/README.md) preserves native PostgreSQL baselines, full-suite timings, historical results and configurations.

## Status & Limitations

**pg_yaap is experimental software**, built for analytical `SELECT` workloads on native PostgreSQL heap tables. It does not replace PostgreSQL's storage, transaction, or security infrastructure. Documented tests cover PostgreSQL 18.3 and 18.7; not every 18.x patch release has been validated.

### Supported

| Area | Supported capabilities |
|---|---|
| **Queries & planning** | `SELECT` (including `FROM`-less `SELECT` and `VALUES`), non-`security_barrier` views, prepared statements (`$1` custom and generic plans), `EXPLAIN` and `EXPLAIN ANALYZE` (with per-operator rows, calls, and timing) |
| **Joins & subqueries** | `INNER`, `LEFT`, `RIGHT`, `FULL OUTER`, `CROSS`, `SEMI`, `ANTI`, `MARK`, and `SINGLE` joins (with runtime cardinality checks), plus inequality range joins; `LATERAL` subqueries; correlated and multi-level nested subqueries (`EXISTS`, `IN`, `ANY`/`ALL`, scalar subqueries, `ARRAY(SELECT ...)`) |
| **CTEs & set operations** | Non-recursive `WITH` CTEs (with CTE reuse), `WITH RECURSIVE` (`UNION` and `UNION ALL`), `UNION`, `INTERSECT`, and `EXCEPT` (`DISTINCT` and `ALL`) |
| **Aggregations & grouping** | `GROUP BY`, `ROLLUP`, `CUBE`, `GROUPING SETS`, `GROUP BY DISTINCT`, bare `HAVING`, aggregate `FILTER (WHERE ...)`, general and multi-`DISTINCT` aggregates, `SUM`/`COUNT`/`AVG`/`MIN`/`MAX`/`BOOL_*`/`BIT_*`/`STDDEV_*`/`VAR_*`/`STRING_AGG`/`ARRAY_AGG`, ordered-set aggregates (`PERCENTILE_CONT`, `PERCENTILE_DISC`, `MODE`) |
| **Window functions** | `ROW_NUMBER`, `RANK`, `DENSE_RANK`, `LAG`/`LEAD`, `FIRST_VALUE`/`LAST_VALUE`/`NTH_VALUE`, `NTILE`, `PERCENT_RANK`, `CUME_DIST`, and aggregate window functions; `ROWS`, `RANGE` (including offset and forward frames), and `GROUPS` frames; `EXCLUDE` modes; window `FILTER (WHERE ...)` |
| **Clauses & expressions** | `DISTINCT`, `DISTINCT ON`, `ORDER BY`, `LIMIT` (including `0`, `NULL`/`ALL`), `OFFSET`, `FETCH FIRST ... WITH TIES`, `TABLESAMPLE SYSTEM \| BERNOULLI` (with constant `REPEATABLE`), `GREATEST`/`LEAST`, `SQLValueFunction` (e.g. `CURRENT_DATE`, `CURRENT_TIMESTAMP`), `RowExpr`/`RowCompareExpr`, dynamic `ArrayExpr` and `= ANY(array)` |
| **Tables & storage** | Native PostgreSQL heap tables (sequential, B-tree index, and bitmap heap scans), populated materialized views, declarative partitioned and inherited tables (with static and dynamic partition pruning and parallel multi-partition scan), PostgreSQL 18 `VIRTUAL` and `STORED` generated columns, session `TEMP TABLE`s |
| **Data types & collations** | `bool`, `int2`/`int4`/`int8`/`oid`, `float4`/`float8`, `numeric` (up to precision 38, scale ≤ 18, including `NaN` and `±Infinity`), `text`/`varchar`/`char(n)` (`bpchar` trailing-space semantics, deterministic collations including collation-aware `MIN`/`MAX`/`ORDER BY`), `date`/`time`/`timetz`/`timestamp`/`timestamptz`/`interval`, `uuid`, `bytea`, enums, and 1D arrays |

### Execution & numeric notes

- **Bounded `NUMERIC` precision & `pg_yaap.numeric_mode`:** Declared `NUMERIC(p, s)` is supported up to `precision <= 38` and `0 <= scale <= 18`, including PostgreSQL `NaN`, `Infinity`, and `-Infinity`. By default (`pg_yaap.numeric_mode = 'strict'`), unconstrained `NUMERIC` and expressions that could suffer fixed-scale truncation or overflow stay on native PostgreSQL. Setting `pg_yaap.numeric_mode = 'bounded'` admits unconstrained `NUMERIC` with a default of `(18, 3)` and allows bounded rounding. Columns with `precision <= 18` use scaled `int64` on hot paths (with automatic 128-bit overflow promotion in arithmetic), `SUM`/`AVG` use 128-bit accumulators, and wider decimals (precision 19–38) use 128-bit storage (interpreter-only, no LLVM deform JIT).
- **Parallelism & serial phases:** Session `TEMP TABLE`s automatically execute in single-process leader-only mode (PostgreSQL parallel workers cannot access session-local temporary buffers). `ORDER BY` sorts local runs and executes K-way Merge Path in parallel, while final ordered output emission remains a single ordered stream; unpartitioned windows with `ORDER BY` stream over parallel `ORDER BY`, whereas unpartitioned windows without `ORDER BY` run single-threaded on a single partition.
- **Join enumeration, cursors & memory accounting:** Cost-based join ordering uses exact `DPhyp` up to 24 relations within a 10,000-pair evaluation budget and falls back to greedy enumeration beyond that. Forward-only cursors (`DECLARE ... CURSOR` / `FETCH n`) materialize the full query result into a `Tuplestore` (spilling past `work_mem`) on the first bounded fetch rather than streaming incrementally. `pg_yaap.memory_limit` and `pg_yaap.global_memory_limit` budget shared operator breaker payloads; per-process private `MemoryContext`s and optional LLVM JIT state (bounded separately by an 8 MiB shared `.o` cache ring and 64-entry L1 cache) sit outside breaker budgets.
- **`WITH RECURSIVE` boundaries:** `UNION` and `UNION ALL` recursive CTEs are supported; `SEARCH`/`CYCLE` clauses and correlated recursive CTEs (referencing outer `LATERAL` columns) remain on PostgreSQL.
- **General coverage:** SQL coverage is focused on analytical workloads and is not exhaustive across all PostgreSQL-specific extensions, uncommon data types, and user-defined functions. MVCC snapshots, concurrent writes, permissions, and worker lifecycle should still be evaluated for the target workload.

### Unsupported (handled by PostgreSQL)

Queries in the following categories are not admitted to YAAP and execute on native PostgreSQL:

- **DML, DDL, utility queries & row locks:** `INSERT`, `UPDATE`, `DELETE`, `MERGE`, DDL, utility statements wrapping queries (`CREATE TABLE AS`, `CREATE MATERIALIZED VIEW`, `COPY (SELECT ...)`), data-modifying CTEs, and `FOR UPDATE` / `FOR SHARE` row locking.
- **Security policies:** Row-level security (`RLS`) and `security_barrier` views.
- **Non-heap relations & MVCC system columns:** Non-heap table access methods, foreign tables (FDWs), unpopulated materialized views, sequences, and MVCC system columns (`xmin`, `xmax`, `cmin`, `cmax`).
- **Functions & SRFs:** `VOLATILE` and `PARALLEL UNSAFE` / `PARALLEL RESTRICTED` functions; general set-returning functions (`SRF`, `FROM func(...)`, `LATERAL unnest(...)`).
- **Special cursor options:** `SCROLL`, `NO SCROLL`, `INSENSITIVE`, `ASENSITIVE`, `WITH HOLD`, `BINARY`, `FAST_PLAN`, and `BACKWARD` / `REWIND` / `MARK-RESTORE` scan modes.
- **Unbounded types, large non-inner join graphs & collations:** Arbitrary-precision `NUMERIC` (`precision > 38`, `scale > 18`, or negative scale; plus unconstrained `NUMERIC` under the default `pg_yaap.numeric_mode = 'strict'`), constrained domains (`CoerceToDomain`), nested/2D `ARRAY_AGG`, reorderable join graphs exceeding 63 relations that contain non-`INNER` joins, and hashing, grouping, distinct, joining, or ordering on non-deterministic ICU collations.

### Query admission and error handling

Unsupported queries remain on native PostgreSQL **before** admission. Once YAAP accepts a query, execution errors are raised immediately rather than silently restarting on PostgreSQL. As experimental software, query admission and completion do not guarantee result-set equivalence with PostgreSQL across all edge cases; differential and randomized testing remain ongoing (see [Roadmap](#roadmap)). To bypass YAAP for subsequent query planning and cached prepared-plan executions in a session (already-open cursor portals finish on the plan bound when opened), run `SET pg_yaap.enabled = off;`.

## Roadmap

Current areas of development include correctness and SQL compatibility, differential and randomized testing, cancellation and worker lifecycle, larger-than-memory robustness, CPU and NUMA locality, concurrent analytics and resource management, and cross-platform testing and reproducible releases. No delivery dates are implied.

## Documentation

| Area | Documents |
|---|---|
| Getting started | [Docker](docs/docker.md), [Quick Start](docs/quick-start.md) |
| Configuration | [Configuration reference](docs/configuration.md) |
| Architecture | [Pipeline runtime](docs/pipeline_runtime.md) |
| Performance | [Benchmarks](docs/benchmarks/README.md), [TPC-H SF100](docs/benchmarks/tpch-sf100-aliyun-ecs.md) |
| Observability | [Execution tracing](docs/execution_trace.md) |
| Development | [Testing](docs/testing.md), [Release qualification](docs/release_qualification.md), [Offline builds](docs/offline-linux-build.md) |

## Contributing

```bash
meson test -C build --print-errorlogs
```

See [Testing](docs/testing.md) for suites, requirements, and CI details. Bug reports, reproducible correctness issues, benchmark results, and technical discussions are welcome. For query issues, include PostgreSQL and pg_yaap versions, OS and CPU architecture, minimal schema and SQL, relevant settings and plan, and expected and actual results.

## Acknowledgements & License

Thanks to PostgreSQL for its hooks and storage and IPC infrastructure, and to DuckDB for optimization and vectorized execution inspiration. Licensed under [Apache License 2.0](LICENSE).
