# pg_yaap Execution Trace & Cross-Platform Profiling

`pg_yaap` includes a lightweight, pure user-space **Execution Trace & Profiling** subsystem that works identically on **Linux and macOS** without OS-level profiling privileges (`perf`, `ftrace`, `eBPF`, or `xctrace`/Instruments) and exports directly to [Perfetto UI](https://ui.perfetto.dev/) Chrome Trace JSON (`format_version = 2`).

---

## Architecture

```text
Leader                Worker 0          Worker 1          ...
  |                      |                 |
  v                      v                 v
Trace Buffer          Trace Buffer      Trace Buffer   (DSA, cache-line isolated)
  |                      |                 |
  +----------------------+-----------------+
                         |  (collected after all workers reach BGWH_STOPPED)
                         v
              Offline Attribution & Collector
              (64 KiB streaming writer, O(1) memory)
                         |
                         v
                Chrome Trace JSON v2
                         |
                         v
                    Perfetto UI
```

### Key Design Decisions

1. **Three-Level GUC (`pg_yaap.trace_mode = off | basic | detail`)**:
   - `off` (default): Zero buffer allocation, zero clock reads, zero events, zero file I/O.
   - `basic`: Pipeline/Task/Leader/Worker timeline with **Wall Time** (`CLOCK_MONOTONIC`), **Thread CPU Time** (`CLOCK_THREAD_CPUTIME_ID`, exported as Perfetto `tts`/`tdur` + `cpu_time_ns`/`off_cpu_time_ns`/`on_cpu_pct`), and per-process **`getrusage(RUSAGE_SELF)`** resource counters (user/sys CPU, voluntary/involuntary context switches, minor/major page faults).
   - `detail`: Everything in `basic`, plus explicit coarse-grained **Wait Events** (`spill_write`, `spill_read`, `spill_prefetch`, `memory_evict`, `segment_reload`, `memory_reservation_backoff`, `lwlock_contended`, `output_ring_backpressure`, `epoch_barrier`) and offline per-pipeline exclusive time attribution.
   - Controlled via two process-local pointers (`g_yaap_trace_local` and `g_yaap_trace_detail_local`) so `off` and `basic` skip `detail` probes with a single null-pointer check.

2. **Per-Process, Single-Writer, Lock-Free Append-Only Buffers**:
   - The leader allocates one cache-line-aligned `YaapTraceBufferHeader` and one fixed-capacity `YaapTraceEvent[]` array (64-byte cache-line-aligned POD records) per participating process inside the query's DSA area (`PipelineSharedControl::trace_root`).
   - Allocation uses `DSA_ALLOC_ZERO | DSA_ALLOC_NO_OOM` with a 64 MB / 50%-of-`dsa_limit_bytes` safety cap, degrading gracefully on OOM without failing SQL execution.
   - Hot-path writes perform zero locks, zero CAS, zero heap allocations, zero string formatting, and zero file I/O.

3. **Asymmetric Clock Sampling & `siglongjmp`-Safe Offline Attribution**:
   - Instant events (`ph: "i"`) read only `CLOCK_MONOTONIC`. Duration and Wait events (`ph: "X"`) read `CLOCK_MONOTONIC` + `CLOCK_THREAD_CPUTIME_ID`.
   - `YaapLWLockAcquireTraced` uses a conditional-acquire fast path (`LWLockConditionalAcquire`) so uncontended locks incur zero clock reads and emit zero trace events.
   - Wait probes use plain stack POD structs with no mutable runtime nesting stack, ensuring full safety across PostgreSQL `ereport(ERROR)` / `siglongjmp`. Nested waits (such as `MEMORY_EVICT` calling `SPILL_WRITE`, or `SEGMENT_RELOAD` calling `SPILL_READ`) are attributed exclusively offline during JSON export, preserving the exact per-pipeline invariant:
     `compute_cpu_ns + wait_cpu_ns + sum(wait_off_cpu_by_kind_ns) + unattributed_off_cpu_ns == task_wall_ns`.

4. **Layer Boundary Isolation**:
   - Low-level probe primitives live in `src/executor/common/trace_probe.hpp` (zero dependency on `runtime/`, `operators/`, or `compiler/`), enabling `buffer_manager/` and `operators/` instrumentation while keeping `scripts/check_layer_deps.sh` clean.

---

## GUC Configuration

| GUC | Type | Default | Context | Description |
|---|---|---|---|---|
| `pg_yaap.trace_mode` | `enum` (`off` \| `basic` \| `detail`) | `off` | `PGC_USERSET` | Execution Trace & Profiling mode for the session. |
| `pg_yaap.trace_buffer_mb` | `int` (MB) | `1MB` (`1`–`16`) | `PGC_USERSET` | Per-process trace buffer size (each worker and the leader gets its own buffer; total per-query trace memory is bounded at 64 MB and <= 50% of `dsa_limit_bytes`). |
| `pg_yaap.trace_output_dir` | `string` | `""` | `PGC_SUSET` | Absolute server-side directory where trace JSON files are written. Must not contain `..`. Export also checks `superuser()` or `pg_write_server_files` membership at runtime. |

---

## Usage

### 1. Enable Tracing in a PostgreSQL Session

```sql
-- Superuser configures the server output directory (or set in postgresql.conf)
SET pg_yaap.trace_output_dir = '/tmp/yaap_traces';

-- Enable basic (timeline + CPU + rusage) or detail (+ spill/eviction/lock waits)
SET pg_yaap.trace_mode = 'detail';
SET pg_yaap.trace_buffer_mb = 2;

-- Run any OLAP query
SELECT l_returnflag, l_linestatus, sum(l_extendedprice * (1 - l_discount)), count(*)
FROM lineitem
WHERE l_shipdate <= date '1998-09-02'
GROUP BY l_returnflag, l_linestatus
ORDER BY l_returnflag, l_linestatus;
```

After the query completes, `pg_yaap` prints a `NOTICE` with the generated file path, mode, and wall/CPU/export timings:

```text
NOTICE:  pg_yaap[trace] file=/tmp/yaap_traces/yaap_trace_41384_177742926577665_51465639397000.json mode=detail status=complete events=173 dropped=0 query_ms=51.556 cpu_ms=148.210 export_ms=0.142
```

Files are created exclusively (`O_CREAT | O_EXCL`, mode `0600`) with unique names (`yaap_trace_<leader_pid>_<execution_id>_<origin_ns>.json`) so concurrent sessions never collide.

### 2. Import into Perfetto UI

1. Open [https://ui.perfetto.dev/](https://ui.perfetto.dev/) in your browser.
2. Click **"Open trace file"** in the left sidebar (or drag-and-drop the `.json` file onto the page).
3. Inspect the tracks in deterministic order:
   - **YAAP Pipeline Scheduler**: One track per pipeline (`Pipeline N: <SOURCE> -> <SINK>`) showing `Pipeline Ready`, `Pipeline Schedule`, `Event Schedule`, `Event Finish`, and `Pipeline Finish` markers.
   - **YAAP Leader (pid ...)** (or **YAAP Leader + Worker X (pid ...)** when `leader_participation = on`):
     - `Leader Query` (`tid=100`): `Query Execute`, `Output Emit`, and leader-side wait intervals.
     - `Leader Wait` (`tid=101`): `Leader Wait Workers Ready` and `Leader Wait Event DAG` intervals.
   - **YAAP Worker 0..N-1 (pid ...)**:
     - `Execution` (`tid=0`): `Worker Start`, `Pipeline P / RUN|COMBINE|FINALIZE / Task T`, nested `Wait: ...` spans (in `detail` mode), and `Worker Exit`.
     - `Idle` (`tid=1`): `Worker Idle` intervals spent waiting for ready tasks.
     - `Scheduler` (`tid=2`): `Enqueue` and `Dequeue` instant markers.
4. Click any duration slice to inspect **Wall duration**, **Thread duration (`tdur`)**, `cpu_time_ns`, `off_cpu_time_ns`, and `on_cpu_pct`, or inspect the top-level `yaap_trace.processes` and `yaap_trace.pipelines` JSON summaries.

---

## Recorded Event Types

| Event | Mode | Phase | Track | Description |
|---|---|---|---|---|
| `QUERY_EXECUTE` | `basic`+ | `X` | Leader / Leader Query | Overall query execution (excludes JSON export). |
| `OUTPUT_EMIT` | `basic`+ | `X` | Leader / Leader Query | Final `OutputSink` tuple emission to client. |
| `LEADER_WAIT` | `basic`+ | `X` | Leader / Leader Wait | Leader waiting for worker startup or Event DAG completion. |
| `WORKER_START` | `basic`+ | `i` | Worker / Execution | Worker attached and initialized. |
| `WORKER_EXIT` | `basic`+ | `i` | Worker / Execution | Worker exiting loop (`abnormal: true/false`). |
| `WORKER_IDLE` | `basic`+ | `X` | Worker / Idle | Worker blocked in `WaitLatch` waiting for tasks. |
| `PIPELINE_READY` | `basic`+ | `i` | Scheduler / Pipeline N | Pipeline dependencies satisfied. |
| `PIPELINE_SCHEDULE` | `basic`+ | `i` | Scheduler / Pipeline N | Pipeline `RUN` task cohort scheduled. |
| `PIPELINE_FINISH` | `basic`+ | `i` | Scheduler / Pipeline N | Pipeline `FINALIZE` completed. |
| `EVENT_SCHEDULE` | `basic`+ | `i` | Scheduler / Pipeline N | Event DAG node (`RUN`/`COMBINE`/`FINALIZE`) activated. |
| `EVENT_FINISH` | `basic`+ | `i` | Scheduler / Pipeline N | Event DAG node finished. |
| `TASK_ENQUEUE` | `basic`+ | `i` | Worker / Scheduler | `TaskDescriptor` pushed to `DsmTaskQueue`. |
| `TASK_DEQUEUE` | `basic`+ | `i` | Worker / Scheduler | `TaskDescriptor` popped from `DsmTaskQueue`. |
| `TASK_EXECUTE` | `basic`+ | `X` | Worker / Execution | Actual execution interval of one task (`RUN`/`COMBINE`/`FINALIZE`). |
| `WAIT_EVENT` | `detail` | `X` | Worker / Execution (or Leader Query) | Coarse-grained wait interval (`spill_write`, `spill_read`, `spill_prefetch`, `memory_evict`, `segment_reload`, `memory_reservation_backoff`, `lwlock_contended`, `output_ring_backpressure`, `epoch_barrier`). |

---

## Error & Abnormal Exit Semantics

- **Query cancellation / SQL error**: Leader shuts down workers, collects whatever events were published before the abort, exports a trace marked `"complete": false`, and re-throws the original PostgreSQL error untouched.
- **Abrupt worker termination (`SIGKILL` / `pg_terminate_backend`)**: Because workers publish events with a write barrier before advancing `event_count`, all events recorded prior to termination remain intact. The leader detects the non-`FINALIZED` buffer state, increments `abnormal_processes`, and marks `"complete": false`.
- **Trace export failure**: Caught internally and downgraded to a `WARNING`; never fails a completed SQL query or masks a query error.
