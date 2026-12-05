# Configuration Reference

All `pg_yaap` runtime GUCs are registered in [`src/extension/pg_yaap.c`](../src/extension/pg_yaap.c) inside `_PG_init()`.

## Complete GUC Reference

| Name | Type | Default | Range / Constraint | Unit | Context | Description |
|---|---|---|---|---|---|---|
| `pg_yaap.enabled` | `bool` | `on` | `on` / `off` | — | `PGC_USERSET` | Master switch for YAAP planner, EXPLAIN, and executor hooks. |
| `pg_yaap.parallel_max_workers` | `int` | `4` | `0`–`1024` | workers | `PGC_USERSET` | Maximum dynamic PostgreSQL background workers requested per query (`>= 1` required at execution). |
| `pg_yaap.max_workers` | `int` | `32` | `0`–`1024` | workers | `PGC_SIGHUP` | Instance-wide YAAP background worker limit. |
| `pg_yaap.jit_deform` | `bool` | `on` | `on` / `off` | — | `PGC_USERSET` | Enables LLVM JIT heap tuple deformation into `DataChunk` columns. |
| `pg_yaap.hash_join_partition_probe` | `bool` | `on` | `on` / `off` | — | `PGC_USERSET` | Uses radix-partitioned Hybrid Hash Join when running with multiple workers; `off` uses the non-hybrid probe path. |
| `pg_yaap.memory_limit` | `int` | `256` (`256MB`) | `64`–`INT_MAX / 1024` | MB | `PGC_USERSET` | Hard shared budget for operator breaker payloads in DSA (not whole-query RSS). |
| `pg_yaap.memory_soft_limit` | `int` | `-1` | `-1`–`INT_MAX / 1024` | MB | `PGC_USERSET` | Soft threshold that triggers operator spilling; `-1` uses 75% of `pg_yaap.memory_limit`. |
| `pg_yaap.dsa_memory_limit` | `int` | `-1` | `-1` or `>= memory_limit` | MB | `PGC_USERSET` | Ceiling on active PostgreSQL DSA segment capacity; `-1` uses `payload + min(payload / 2, 4 GiB) - external_control`. |
| `pg_yaap.trace_enabled` | `bool` | `off` | `on` / `off` | — | `PGC_USERSET` | Enables lightweight per-process Layer 1 Execution Trace recording. |
| `pg_yaap.trace_buffer_mb` | `int` | `1` (`1MB`) | `1`–`16` | MB | `PGC_USERSET` | Per-process trace ring capacity (leader and each worker; query total capped at 64 MB and `<= 50%` of `dsa_limit`). |
| `pg_yaap.trace_output_dir` | `string` | `""` | Absolute server path, no `..`, `< MAXPGPATH - 96` | — | `PGC_SUSET` | Server-side directory for exported Perfetto Chrome Trace JSON files (requires superuser or `pg_write_server_files`). |
| `pg_yaap.trace_hooks` | `bool` | `off` | `on` / `off` | — | `PGC_USERSET` | Emits `LOG`-level diagnostic traces on hook entry, admission, and plan lowering. |
| `pg_yaap.trace_execution_path` | `bool` | `off` | `on` / `off` | — | `PGC_USERSET` | Emits one low-noise `LOG` line per executed query summarizing dispatch path. |

## Memory & Server Settings Interaction

- **`pg_yaap.memory_limit` vs. `pg_yaap.dsa_memory_limit` vs. RSS:** `pg_yaap.memory_limit` caps shared pipeline-breaker payloads (`> 1 GiB` single allocations automatically use PG's `DSA_ALLOC_HUGE`); `pg_yaap.dsa_memory_limit` caps total active DSA segment capacity. Worker-private `MemoryContext`s, LLVM JIT state, `shared_buffers`, and OS caches are outside both limits.
- **Worker limits:** YAAP workers share the instance-wide `pg_yaap.max_workers` quota and PostgreSQL's overall `max_worker_processes` slots with other background workers. They do not consume `max_parallel_workers`. When slots are unavailable, a query can run with fewer workers or on its leader. If a leader is killed between registering a worker and recording its PID, the affected YAAP quota slot is conservatively retained until PostgreSQL restarts; PID reuse can also delay recovery.
- **`shared_buffers` & `io_method`:** Heap scans consume PostgreSQL's native Buffer Manager and `ReadStream` API and honor standard PG I/O GUCs (`io_method`, `effective_io_concurrency`, `io_combine_limit`, `io_max_concurrency`).
