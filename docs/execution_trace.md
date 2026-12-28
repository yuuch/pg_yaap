# pg_yaap Execution Trace & Cross-Platform Profiling

Pure user-space execution tracing for **Linux and macOS** (no `perf`, `ftrace`, `eBPF`, or `xctrace` required), exported as [Perfetto UI](https://ui.perfetto.dev/) Chrome Trace JSON (`format_version = 2`).

## Design

- **Three-level GUC (`pg_yaap.trace_mode = off | basic | detail`):**
  - `off` (default): zero allocation, zero clock reads, zero I/O.
  - `basic` (`1 MB`/process): pipeline/task/leader/worker timeline with Wall Time (`CLOCK_MONOTONIC`), Thread CPU Time (`CLOCK_THREAD_CPUTIME_ID` → `tts`/`tdur`, `cpu_time_ns`, `off_cpu_time_ns`, `on_cpu_pct`), and per-process `getrusage(RUSAGE_SELF)`.
  - `detail` (`4 MB`/process): adds coarse-grained wait spans (`spill_write`, `spill_read`, `spill_prefetch`, `memory_evict`, `segment_reload`, `memory_reservation_backoff`, `lwlock_contended`, `output_ring_backpressure`, `epoch_barrier`) and offline exclusive-time attribution.
  - Gated by two process-local pointers (`g_yaap_trace_local`, `g_yaap_trace_detail_local`) so disabled modes pay a single null check.
- **Lock-free per-process DSA buffers:** One cache-line-aligned `YaapTraceBufferHeader` + fixed-capacity 64-byte POD `YaapTraceEvent[]` array per process (`PipelineSharedControl::trace_root`), allocated with `DSA_ALLOC_ZERO | DSA_ALLOC_NO_OOM` and capped at `min(64 MB, 50% of dsa_limit_bytes)`. Hot path uses zero locks, CAS, heap allocations, formatting, or I/O.
- **Asymmetric clocks & `siglongjmp`-safe offline attribution:** Instant events (`ph: "i"`) read only `CLOCK_MONOTONIC`; duration/wait events (`ph: "X"`) also read `CLOCK_THREAD_CPUTIME_ID`. `YaapLWLockAcquireTraced` fast-paths uncontended locks via `LWLockConditionalAcquire`. Wait probes use plain stack POD structs (safe across `ereport(ERROR)` / `siglongjmp`); nested waits are resolved offline during 64 KiB streaming JSON export, preserving:
  `compute_cpu_ns + wait_cpu_ns + sum(wait_off_cpu_by_kind_ns) + unattributed_off_cpu_ns == task_wall_ns`.
- **Layer isolation:** Probes live in `src/executor/common/trace_probe.hpp` with zero dependencies on `runtime/`, `operators/`, or `compiler/`.

## Configuration & Usage

Full GUC constraints (`pg_yaap.trace_mode`, `pg_yaap.trace_output_dir`) are documented in [configuration.md](configuration.md). `trace_output_dir` must be an absolute path without `..` and requires `superuser()` or `pg_write_server_files`.

```sql
SET pg_yaap.trace_output_dir = '/tmp/yaap_traces';
SET pg_yaap.trace_mode = 'detail';
SELECT l_returnflag, sum(l_extendedprice * (1 - l_discount)), count(*)
FROM lineitem GROUP BY l_returnflag;
```

Upon completion, a `NOTICE` reports the uniquely created (`O_CREAT | O_EXCL`, mode `0600`) file `yaap_trace_<leader_pid>_<execution_id>_<origin_ns>.json`:

```text
NOTICE:  pg_yaap[trace] file=/tmp/yaap_traces/yaap_trace_41384_177742926577665_51465639397000.json mode=detail status=complete events=173 dropped=0 query_ms=51.556 cpu_ms=148.210 export_ms=0.142
```

Open the JSON in [https://ui.perfetto.dev/](https://ui.perfetto.dev/) to inspect tracks:
- **YAAP Pipeline Scheduler:** `Pipeline N: <SOURCE> -> <SINK>` lifecycle markers.
- **YAAP Leader (pid ...):** `Leader Query` (`tid=100`: `Query Execute`, `Output Emit`, waits) and `Leader Wait` (`tid=101`: worker startup & Event DAG waits).
- **YAAP Worker 0..N-1 (pid ...):** `Execution` (`tid=0`: `Worker Start`, task spans, nested `Wait:` spans, `Worker Exit`), `Idle` (`tid=1`: `WaitLatch`), and `Scheduler` (`tid=2`: enqueue/dequeue markers).
- Top-level `yaap_trace.processes` and `yaap_trace.pipelines` hold summarized counters.

## Recorded Events

| Event | Mode | Phase | Track | Description |
|---|---|---|---|---|
| `QUERY_EXECUTE` / `OUTPUT_EMIT` | `basic`+ | `X` | Leader Query | Query wall time (excl. export) and `OutputSink` emission |
| `LEADER_WAIT` | `basic`+ | `X` | Leader Wait | Leader waiting for worker startup or Event DAG completion |
| `WORKER_START` / `WORKER_EXIT` | `basic`+ | `i` | Worker Execution | Worker attach and exit (`abnormal: true/false`) |
| `WORKER_IDLE` | `basic`+ | `X` | Worker Idle | Blocked in `WaitLatch` waiting for tasks |
| `PIPELINE_READY` / `SCHEDULE` / `FINISH` | `basic`+ | `i` | Pipeline N | Pipeline dependency, `RUN` scheduling, and `FINALIZE` markers |
| `EVENT_SCHEDULE` / `EVENT_FINISH` | `basic`+ | `i` | Pipeline N | Event DAG node activation and completion |
| `TASK_ENQUEUE` / `TASK_DEQUEUE` | `basic`+ | `i` | Worker Scheduler | `TaskDescriptor` queue push/pop |
| `TASK_EXECUTE` | `basic`+ | `X` | Worker Execution | Task execution (`RUN`/`OPERATOR_WORK`/`COMBINE`/`FINALIZE`) |
| `WAIT_EVENT` | `detail` | `X` | Execution / Leader Query | Coarse-grained spill, eviction, lock, backpressure, or barrier wait |

## Error & Abnormal Exit Semantics

- **Cancel / SQL error:** Workers shut down, published events are exported with `"complete": false`, and the original PG error is re-thrown untouched.
- **Abrupt worker death (`SIGKILL` / `pg_terminate_backend`):** Write barrier precedes `event_count` updates so prior events stay intact; non-`FINALIZED` buffers increment `abnormal_processes` and set `"complete": false`.
- **Export failure:** Downgraded to `WARNING`; never fails a completed SQL query or masks a query error.
