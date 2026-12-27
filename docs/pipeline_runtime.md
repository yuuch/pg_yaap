# Pipeline Runtime Architecture

![Internal pipeline runtime architecture](../imgs/pipeline_runtime.svg)

`src/executor/` (`compiler/`, `runtime/`, `operators/`, `buffer_manager/`, `row_store/`, `vector/`) compiles optimizer physical plans (`yaap::PhysicalOperator`) directly into a 64-byte-aligned, relocatable `FrozenCompiledPlan` (`CompiledPhysicalPlan`, see [compile_time_lowering.md](compile_time_lowering.md)) and executes them across PostgreSQL processes.

**Hook chaining:** For queries admitted to YAAP, `pg_yaap_ExecutorRun` preserves the direct zero-copy `DestReceiver` streaming fast path when no prior `ExecutorRun_hook` is installed, and automatically chains through `prev_ExecutorRun -> standard_ExecutorRun -> yaap_plan_exec_custom_scan` whenever an earlier extension (such as `pg_stat_statements`, `auto_explain`, or `pgaudit`) installed an `ExecutorRun_hook` ahead of `pg_yaap`.

---

## Pipelines, MetaPipelines & Explicit Event DAG

The runtime follows a DuckDB-inspired multi-process pipeline architecture with clean separation of responsibilities:

- **Pipeline (`PipelineSpec`):** A single streaming dataflow (`Source -> MidOp(s) -> Sink`) operating on `DataChunk<2048>` batches. Pipeline breakers (`HashJoin` build, `HashAggregate`, `Order`, `TopN`, `Window`, `Materialize`) split the physical plan into producer and consumer pipelines.
- **MetaPipeline (`MetaPipelineSpec`):** Groups all producer pipelines that share the same logical sink (for example, `UNION ALL` branches feeding a common sink, or a primary `HashJoin` probe pipeline plus its child `HASH_JOIN_SOURCE` pipelines). Shared DSA state (`MetaPipelineShmState`) enforces three invariants across processes:
  1. **Dense local-slot leasing (`MetaSlotLeaseGuard`):** Producer tasks atomically lease exclusive `[0, slot_capacity)` slots mapped to `ExecCtx::task_index`, preventing local-registry collisions across concurrent pipelines and allowing `SINK_COMBINE` to scan only the dense `[0, used_slot_count)` range.
  2. **Early saturation propagation (`sink_saturated`):** When `LIMIT` or `LeaderOutputSession` saturates early without an upstream barrier, pending sibling pipelines in the same `MetaPipeline` are skipped cleanly.
  3. **Single-finalize guarantee (`finalized_once`):** `SINK_COMBINE` waits for all member `PIPELINE_RUN` events, and `SINK_FINALIZE` executes at most once per epoch.
- **Explicit Event DAG (`EventSpec[]`):** `PipelineGraphBuilder` compiles an explicit acyclic event graph validated via Kahn's topological sort at compile time. Events are no longer tied to a fixed 3-events-per-pipeline formula; each `EventSpec` carries an explicit `EventAction`:
  - `PIPELINE_RUN` — stream chunks through `Source -> MidOp(s) -> Sink` and seal local state in `FinishLocalSink()`
  - `OPERATOR_WORK` — execute operator-owned multi-wave preparation, pinning, build, merge, or repartition work inside worker tasks
  - `SINK_COMBINE` — merge producer local states (for example, partitioned aggregate combine or local sorted-run registration)
  - `SINK_FINALIZE` — single-execution sink completion
  - `BARRIER` — explicit synchronization point between events
- **Zero-heavy-scheduler rule:** `TaskScheduler` performs only O(1) metadata transitions and task enqueueing inside scheduling critical sections. Heavy computation and I/O (batch selection, segment pinning, hash-table construction, recursive repartitioning, external merge) always run inside worker tasks.

---

## Process & Cross-Process State Ownership

The PostgreSQL query backend acts as **Leader** (`worker_index = -1`), launching parallel workers per query via PostgreSQL's `ParallelContext`. Workers share `max_parallel_workers` and `max_worker_processes` capacity with standard PostgreSQL parallel queries and automatically inherit the transaction snapshot and session environment. Each worker attaches YAAP DSM/DSA, reconstructs process-local `ExecOperator` trees symmetrically from the published `FrozenCompiledPlan` image (`AttachOperatorKernels`), and drains tasks until query shutdown. When running in leader-only mode (`pg_yaap.parallel_max_workers = 0`, session `TEMP TABLE`s, or when no background worker slots are available), the leader executes tasks directly.

| State | Storage / Scope |
|---|---|
| `PipelineSharedControl` & `DsmTaskQueue` | DSM (`shm_toc` keys `0xD8...`) |
| `FrozenCompiledPlan` image, `MetaPipelineShmState`, Event DAG counters, `StageExecSlot[]`, `SharedChannelState[]`, shared breaker payloads & segmented TDCs | DSA (`dsa_pointer` published on `SharedChannelState`) |
| Spilled partitions / sorted runs | Query-scoped `SharedFileSet` |
| `ExecOperator`, `ExecCtx`, `DataChunk`, local sinks | Process-private (`ExecCtx::mcxt`) |

**Cross-process rule:** `Global*State` and `ExecOperator` objects are process-local wrappers, never shared C++ objects. Cross-process data is always resolved via `SharedChannelState` DSA handles (`src/executor/runtime/shared_channel_state.hpp`), never `palloc` or STL pointers.

---

## Global Task Queue & Execution Loop

- **`DsmTaskQueue`:** Single bounded lock-free ring in DSM protected by 64-bit CAS cursors and per-cell atomic sequence barriers (`pg_atomic_write_membarrier_u64` / `pg_atomic_read_membarrier_u64`). Each slot holds a 24-byte POD `TaskDescriptor` (`pipeline_id`, `event_id`, `partition_id`, `task_index`, `stage_op_idx`, `generation`, `action`, `op_work_kind`, `stage_role`, `flags`). Any idle worker claims any ready task; `task_index` identifies the logical slot independently of `worker_index`.
- **Whole-task execution & iterative chunk push:** A worker runs a claimed `PIPELINE_RUN` task from first chunk to EOF using an iterative `PushChunkThroughPipeline` loop (with explicit backtracking stack for multi-output operators), then seals and publishes process-local state in `FinishLocalSink()`.
- **Error propagation:** Workers signal shutdown through shared DSM state while PostgreSQL parallel message queues deliver errors and diagnostics back to the leader.

---

## Core Operators

- **Scans (`ExecSeqScan`, `ExecIndexScan`, `ExecBitmapHeapScan`):** Parallel atomic block pool over PostgreSQL's native Buffer Manager and `ReadStream` API (`SO_ALLOW_STRAT`), B-tree index scans and bitmap heap scans for selective access paths, optional dynamically loaded LLVM JIT tuple deformation (`yaap_llvmjit`, controlled by `pg_yaap.jit`), and pushed runtime Bloom/Min-Max/TopN filters.
- **Joins (`ExecHashJoin` / `ExecHashJoinProbe` / `ExecHashJoinSource`, `ExecRangeJoin`, `ExecCrossProduct`):**
  - Supports `INNER`, `LEFT`, `RIGHT`, `FULL OUTER`, `SEMI`, `ANTI`, `MARK`, and `SINGLE` joins.
  - Multi-worker equality joins use a 3-role radix-partitioned **Hybrid Hash Join** (`HASH_JOIN` build sink + `OPERATOR_WORK` build prep -> streaming `HASH_JOIN_PROBE` mid-operator -> multi-wave `HASH_JOIN_SOURCE` child source pipeline in the same `MetaPipeline`) with memory-bounded batches, recursive repartitioning on oversized partitions, `SharedFileSet` spill/prefetch, and runtime Bloom + Min/Max filter pushdown.
  - Inequality joins use `ExecRangeJoin`; cartesian joins use `ExecCrossProduct`.
- **Aggregation (`ExecHashAggregate`, `ExecPerfectHashAggregate`):** Partitioned parallel hash aggregation with partition-owned `SINK_COMBINE` tasks, direct-mapped perfect-hash aggregation for small dense integer keys, 128-bit `SUM`/`AVG` accumulators, `GROUPING SETS`/`ROLLUP`/`CUBE`, multi-`DISTINCT`, `FILTER`, and ordered-set aggregates (`PERCENTILE_CONT`/`DISC` via `O(N)` selection, `MODE`, `STRING_AGG`/`ARRAY_AGG`).
- **Unified Sort, Top-N & Window (`PrefixSort`, `ExecOrder`, `ExecTopN`, `ExecWindow`, `ExecStreamingWindow`):**
  - Shared `row_store/prefix_sort` provides runtime-adaptive 16B/24B/32B order-preserving normalized sort keys (MSD Radix sort + 3-way fat-partition Introsort) with exact PostgreSQL `NULL`/`DESC`/collation/`NUMERIC` special-value semantics.
  - `ExecOrder` builds lock-free parallel local sorted runs with payload reordering, spills to `SharedFileSet` under memory pressure, performs parallel K-way Merge Path + `PrefixLoserTree` merging (`OPERATOR_WORK`), and streams ordered output chunks in a single ordered emission wave.
  - `ExecTopN` uses a 16-byte prefix max-heap with deferred non-key materialization, slot reuse + lazy string compaction, cross-process atomic `global_worst_w0` pruning, optional scan bound filter pushdown, runtime `LIMIT $1`/`OFFSET $2`, and `WITH TIES` support (up to `65536` kept rows).
  - `ExecWindow` uses `PrefixSort` for partitioned windows, while unpartitioned `ORDER BY` windows lower to parallel `ExecOrder -> ExecStreamingWindow`.
- **Limit & Output (`ExecLimit`, `OutputSink` + `LeaderOutputSession`):** Parallel zero-copy `ExecLimit`, direct zero-copy emission when the leader runs `SinkChunk`, and bounded DSA ring-buffer streaming when background workers produce output chunks.
