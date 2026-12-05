# Standalone Quick Start

This example creates and queries a persistent PostgreSQL table. It assumes pg_yaap has already been installed for the running PostgreSQL server. `LOAD` requires a database role allowed to load the library (normally a superuser). YAAP uses PostgreSQL parallel workers; `shared_preload_libraries` is not required for this session example. The server must have enough free worker slots; changing server settings such as `max_worker_processes` requires administrator access and may require a restart. See the [configuration reference](configuration.md).

Use a persistent table: temporary-table buffers are not visible to parallel workers. Run the following in a fresh database or schema (the example creates `orders_demo`):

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

The `EXPLAIN` plan indicates whether the YAAP optimizer was selected. The execution-path message is written to the PostgreSQL server log, so viewing it may require access to that log. If the query is not admitted, it remains on PostgreSQL; after YAAP accepts a query, execution failures are reported as errors.

## Common Configuration

| Setting | Default | Description |
|---|---|---|
| `pg_yaap.enabled` | `on` | Enable YAAP for eligible queries |
| `pg_yaap.parallel_max_workers` | `4` | Maximum workers requested per query |
| `pg_yaap.max_workers` | `32` | Instance-wide YAAP background worker limit; reload the server configuration to change it |
| `pg_yaap.leader_participation` | `off` | Allow the leader to participate in execution |
| `pg_yaap.memory_limit` | `256MB` | Shared operator payload budget; not a whole-query or process RSS limit |

See the [configuration reference](configuration.md) for the full list and details. LLVM tuple-deformation JIT is optional: with the default `yaap.jit = auto`, unavailable JIT uses the generic deformer; `yaap.jit = required` instead raises an error when JIT is unavailable.
