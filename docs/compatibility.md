# Compatibility & Limitations

> Back to [README](../README.md)

pg_yaap is experimental software, built for analytical `SELECT` workloads on native PostgreSQL heap tables across **PostgreSQL 15–19** from a single source tree. It does not replace PostgreSQL's storage, transaction, or security infrastructure. CI covers PostgreSQL 15–19 (with prebuilt Linux tarballs for PG 15–19 on `x86_64` and `aarch64`, and PostgreSQL 19 as the default Docker/primary CI version); documented benchmark runs also cover PostgreSQL 18.3 and 18.7. Not every minor patch release has been validated.

## Supported

| Area | Supported capabilities |
|---|---|
| **Queries & planning** | `SELECT` (including `FROM`-less `SELECT` and `VALUES`), non-`security_barrier` views, prepared statements (`$1` custom and generic plans), `EXPLAIN` and `EXPLAIN ANALYZE` (with per-operator rows, calls, and timing) |
| **Joins & subqueries** | `INNER`, `LEFT`, `RIGHT`, `FULL OUTER`, `CROSS`, `SEMI`, `ANTI`, `MARK`, and `SINGLE` joins (with runtime cardinality checks), plus inequality range joins; `LATERAL` subqueries; correlated and multi-level nested subqueries (`EXISTS`, `IN`, `ANY`/`ALL`, scalar subqueries, `ARRAY(SELECT ...)`) |
| **CTEs & set operations** | Non-recursive `WITH` CTEs (with CTE reuse), `WITH RECURSIVE` (`UNION` and `UNION ALL`), `UNION`, `INTERSECT`, and `EXCEPT` (`DISTINCT` and `ALL`) |
| **Aggregations & grouping** | `GROUP BY`, `ROLLUP`, `CUBE`, `GROUPING SETS`, `GROUP BY DISTINCT`, bare `HAVING`, aggregate `FILTER (WHERE ...)`, general and multi-`DISTINCT` aggregates, `SUM`/`COUNT`/`AVG`/`MIN`/`MAX`/`BOOL_*`/`BIT_*`/`STDDEV_*`/`VAR_*`/`STRING_AGG`/`ARRAY_AGG`, ordered-set aggregates (`PERCENTILE_CONT`, `PERCENTILE_DISC`, `MODE`) |
| **Window functions** | `ROW_NUMBER`, `RANK`, `DENSE_RANK`, `LAG`/`LEAD`, `FIRST_VALUE`/`LAST_VALUE`/`NTH_VALUE`, `NTILE`, `PERCENT_RANK`, `CUME_DIST`, and aggregate window functions; `ROWS`, `RANGE` (including offset and forward frames), and `GROUPS` frames; `EXCLUDE` modes; window `FILTER (WHERE ...)` |
| **Clauses & expressions** | `DISTINCT`, `DISTINCT ON`, `ORDER BY`, `LIMIT` (including `0`, `NULL`/`ALL`), `OFFSET`, `FETCH FIRST ... WITH TIES`, `TABLESAMPLE SYSTEM \| BERNOULLI` (with constant `REPEATABLE`), `GREATEST`/`LEAST`, `SQLValueFunction` (e.g. `CURRENT_DATE`, `CURRENT_TIMESTAMP`), `RowExpr`/`RowCompareExpr`, dynamic `ArrayExpr` and `= ANY(array)` |
| **Tables & storage** | Native PostgreSQL heap tables (sequential, B-tree index, and bitmap heap scans), populated materialized views, declarative partitioned and inherited tables (with static and dynamic partition pruning and parallel multi-partition scan), PostgreSQL 18+ `VIRTUAL` and `STORED` generated columns, session `TEMP TABLE`s |
| **Data types & collations** | `bool`, `int2`/`int4`/`int8`/`oid`, `float4`/`float8`, `numeric` (up to precision 38, scale ≤ 18, including `NaN` and `±Infinity`), `text`/`varchar`/`char(n)` (`bpchar` trailing-space semantics, deterministic collations including collation-aware `MIN`/`MAX`/`ORDER BY`), `date`/`time`/`timetz`/`timestamp`/`timestamptz`/`interval`, `uuid`, `bytea`, enums, and 1D arrays |

## Execution & numeric notes

- **Bounded `NUMERIC` precision & `pg_yaap.numeric_mode`:** Declared `NUMERIC(p, s)` is supported up to `precision <= 38` and `0 <= scale <= 18`, including PostgreSQL `NaN`, `Infinity`, and `-Infinity`. By default (`pg_yaap.numeric_mode = 'strict'`), unconstrained `NUMERIC` and expressions that could suffer fixed-scale truncation or overflow stay on native PostgreSQL. Setting `pg_yaap.numeric_mode = 'bounded'` admits unconstrained `NUMERIC` with a default of `(18, 3)` and allows bounded rounding. Columns with `precision <= 18` use scaled `int64` on hot paths (with automatic 128-bit overflow promotion in arithmetic), `SUM`/`AVG` use 128-bit accumulators, and wider decimals (precision 19–38) use 128-bit storage (interpreter-only, no LLVM deform JIT).
- **Parallelism & serial phases:** Session `TEMP TABLE`s automatically execute in single-process leader-only mode (PostgreSQL parallel workers cannot access session-local temporary buffers). `ORDER BY` sorts local runs and executes K-way Merge Path in parallel, while final ordered output emission remains a single ordered stream; unpartitioned windows with `ORDER BY` stream over parallel `ORDER BY`, whereas unpartitioned windows without `ORDER BY` run single-threaded on a single partition.
- **Join enumeration, cursors & memory accounting:** Cost-based join ordering uses exact `DPhyp` up to 24 relations within a 10,000-pair evaluation budget and falls back to greedy enumeration beyond that. Forward-only cursors (`DECLARE ... CURSOR` / `FETCH n`) materialize the full query result into a `Tuplestore` (spilling past `work_mem`) on the first bounded fetch rather than streaming incrementally. `pg_yaap.memory_limit` and `pg_yaap.global_memory_limit` budget shared operator breaker payloads; per-process private `MemoryContext`s and optional LLVM JIT state (bounded separately by an 8 MiB shared `.o` cache ring and 64-entry L1 cache) sit outside breaker budgets.
- **`WITH RECURSIVE` boundaries:** `UNION` and `UNION ALL` recursive CTEs are supported; `SEARCH`/`CYCLE` clauses and correlated recursive CTEs (referencing outer `LATERAL` columns) remain on PostgreSQL.
- **General coverage:** SQL coverage is focused on analytical workloads and is not exhaustive across all PostgreSQL-specific extensions, uncommon data types, and user-defined functions. MVCC snapshots, concurrent writes, permissions, and worker lifecycle should still be evaluated for the target workload.

## Unsupported (handled by PostgreSQL)

Queries in the following categories are not admitted to YAAP and execute on native PostgreSQL:

- **DML, DDL, utility queries & row locks:** `INSERT`, `UPDATE`, `DELETE`, `MERGE`, DDL, utility statements wrapping queries (`CREATE TABLE AS`, `CREATE MATERIALIZED VIEW`, `COPY (SELECT ...)`), data-modifying CTEs, and `FOR UPDATE` / `FOR SHARE` row locking.
- **Security policies:** Row-level security (`RLS`) and `security_barrier` views.
- **Non-heap relations & MVCC system columns:** Non-heap table access methods, foreign tables (FDWs), unpopulated materialized views, sequences, and MVCC system columns (`xmin`, `xmax`, `cmin`, `cmax`).
- **Functions & SRFs:** `VOLATILE` and `PARALLEL UNSAFE` / `PARALLEL RESTRICTED` functions; general set-returning functions (`SRF`, `FROM func(...)`, `LATERAL unnest(...)`).
- **Special cursor options:** `SCROLL`, `NO SCROLL`, `INSENSITIVE`, `ASENSITIVE`, `WITH HOLD`, `BINARY`, `FAST_PLAN`, and `BACKWARD` / `REWIND` / `MARK-RESTORE` scan modes.
- **Unbounded types, large non-inner join graphs & collations:** Arbitrary-precision `NUMERIC` (`precision > 38`, `scale > 18`, or negative scale; plus unconstrained `NUMERIC` under the default `pg_yaap.numeric_mode = 'strict'`), constrained domains (`CoerceToDomain`), nested/2D `ARRAY_AGG`, reorderable join graphs exceeding 63 relations that contain non-`INNER` joins, and hashing, grouping, distinct, joining, or ordering on non-deterministic ICU collations.

## Query admission and error handling

Unsupported queries remain on native PostgreSQL **before** admission. Once YAAP accepts a query, execution errors are raised directly. As experimental software, query admission and completion do not guarantee result-set equivalence with PostgreSQL across all edge cases; differential and randomized testing remain ongoing. To bypass YAAP for subsequent query planning and cached prepared-plan executions in a session (already-open cursor portals finish on the plan bound when opened), run `SET pg_yaap.enabled = off;`.
