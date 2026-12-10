# YAAP 跨平台 Trace & Profiling 演进方案（收敛至 `DETAIL` 级）

## 1. 目标与边界

本方案在现有 Layer 1 Execution Trace（`src/executor/runtime/execution_trace.{hpp,cpp}`）基础上，演进出一套**纯用户态、零外部依赖、Linux 与 macOS 完全一致**的跨平台性能剖析体系，能力边界严格收敛至 **`DETAIL` 级**：

- **不做 `SYSTEM` 层（OS 内核态采集）**：不引入 `ftrace`、`perf`、`eBPF`、`xctrace` / Instruments 导出转换器，不依赖 Perfetto C++ SDK，不需要 root 或系统级 Profiling 权限。
- **复用并演进现有 Trace 基础设施**：不另起炉灶新建一套 `src/executor/profiling/` 缓冲与导出框架，直接在现有无锁 per-process DSA Trace Buffer 和流式 Chrome Trace JSON 导出器上演进。
- **单一开关 GUC**：彻底移除旧的布尔开关 `pg_yaap.trace_enabled`（不保留兼容别名），统一收敛为单一枚举开关 **`pg_yaap.trace_mode = off | basic | detail`**。

---

## 2. 模式分级与配置（GUC）

### 2.1 三级模式定义

| 模式 | 采集范围 | 运行时开销目标 | 跨平台性 |
| :--- | :--- | :--- | :--- |
| `off`（默认） | 不分配 Trace DSA 缓冲，不调任何时钟/系统调用，不写文件；热路径仅 1 次进程本地空指针判断 | 0% | Linux / macOS |
| `basic` | 现有调度与 Task 生命周期事件 + Duration 事件采集线程级 CPU Time（`CLOCK_THREAD_CPUTIME_ID`）+ 每进程 `getrusage` 上下文切换/缺页统计 + 按 Pipeline / Worker 汇总 Wall / CPU / Off-CPU | < 2% | Linux / macOS |
| `detail` | `basic` 全量能力 + 粗粒度显式等待埋点（Spill I/O、内存驱逐/回载、竞争态 `LWLock`、输出环反压、Epoch 屏障）+ 导出期离线互斥等待归因与 `Unattributed Off-CPU` 计算 | < 5% | Linux / macOS |

### 2.2 GUC 变更清单

删除 `pg_yaap.trace_enabled`，保留并配合其余两个已有配置项：

| GUC 名称 | 类型 | 默认值 | 取值范围 | Context | 说明 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `pg_yaap.trace_mode` | `enum` | `'off'` | `'off'`, `'basic'`, `'detail'` | `PGC_USERSET` | 控制当前会话的 Execution Trace 与 Profiling 级别 |
| `pg_yaap.trace_buffer_mb` | `int` (MB) | `1MB` | `1` – `16` | `PGC_USERSET` | 每个参与进程（Leader + 各 Worker）独占的 DSA 事件缓冲大小（整查询硬上限仍为 64 MB 且 `<= 50% dsa_limit_bytes`） |
| `pg_yaap.trace_output_dir` | `string` | `""` | 绝对路径，禁含 `..` | `PGC_SUSET` | 服务端导出 Chrome Trace JSON 文件的目录（运行时仍校验 `superuser()` 或 `pg_write_server_files`） |

> **代码清理边界说明**：
> - `PipelineSharedControl::trace_enabled`（`pg_atomic_uint32`）更名为 `PipelineSharedControl::trace_mode`（存储 `YaapTraceMode`：`0 = OFF`, `1 = BASIC`, `2 = DETAIL`）。
> - `src/optimizer/trace_logger.cpp` 中的 `g_trace_enabled_fn` 与 `src/executor/operators/scan/exec_seq_scan_read_stream.hpp` 中的 `state.trace_enabled`（实际对应 `pg_yaap.trace_execution_path` 日志开关）与 Execution Trace 无关，保持不动。

---

## 3. 模块分层与文件组织（严格遵守 `check_layer_deps.sh`）

当前仓库 `scripts/check_layer_deps.sh` 第 94–97 行存在硬性架构约束：

> `src/executor/` 下层模块（`common/`、`vector/`、`buffer_manager/`、`row_store/`）**禁止** `#include` 上层目录（`operators/`、`runtime/`、`compiler/`）。

而 `DETAIL` 模式的 Spill I/O 和 Segment 驱逐/回载埋点恰恰位于 `src/executor/buffer_manager/`（`yaap_spill_store.cpp`、`yaap_shared_segment_arena.cpp`）。为了**零破坏现有分层依赖检查**，将 Trace 代码拆分为“下层探针头 + 上层运行时管理与导出”两层：

```text
src/executor/
├── common/
│   └── trace_probe.hpp              # 零上层依赖：枚举、POD 事件结构、时钟采样、进程本地双指针、RAII / Wait 探针内联 API
└── runtime/
    ├── execution_trace.hpp          # Query 生命周期接口（Init / Attach / Detach / CollectAndExport），包含 common/trace_probe.hpp
    ├── execution_trace.cpp          # DSA 缓冲分配、进程挂载/卸载、getrusage 累计、事件写入实现
    └── execution_trace_export.cpp   # O(1) 流式 Chrome Trace JSON 导出、离线嵌套等待去重归因与 Pipeline 统计汇总
```

### 双指针零开销门控（`BASIC` 不为 `DETAIL` 买单）

在 `trace_probe.hpp` 中维护两个进程本地静态指针：

- `extern YaapTraceLocalState *g_yaap_trace_local;`：`basic` 或 `detail` 激活时非空；`off` 时为 `nullptr`。
- `extern YaapTraceLocalState *g_yaap_trace_detail_local;`：**仅 `detail` 激活时非空**；`off` 和 `basic` 时均为 `nullptr`。

这样 `DETAIL` 专属等待埋点通过 `if (unlikely(g_yaap_trace_detail_local != nullptr))` 门控，在 `OFF` 和 `BASIC` 模式下都退化为单次空指针判断，无需解引用结构体字段。

---

## 4. 跨平台时钟、进程统计与数据结构设计

### 4.1 选择性双时钟采样策略

Linux 与 macOS 均原生支持 `clock_gettime(CLOCK_MONOTONIC)` 与 `clock_gettime(CLOCK_THREAD_CPUTIME_ID)`，但两者的调用成本不同：

- `CLOCK_MONOTONIC`：走 vDSO / `commpage`，约 15–30 ns。
- `CLOCK_THREAD_CPUTIME_ID`：macOS 底层调 Mach `thread_info(THREAD_BASIC_INFO)`，部分 Linux 环境走系统调用，单次约 200–600 ns。

因此采取**非对称采样规则**：

1. **Instant 事件（`ph: "i"`）**：如 `PIPELINE_READY/SCHEDULE/FINISH`、`EVENT_SCHEDULE/FINISH`、`TASK_ENQUEUE/DEQUEUE`、`WORKER_START/EXIT`，**仅调用 `CLOCK_MONOTONIC`**，不读线程 CPU 时钟。
2. **Duration 区间事件（`ph: "X"`）**：`QUERY_EXECUTE`、`TASK_EXECUTE`、`OUTPUT_EMIT`、`LEADER_WAIT`、`WORKER_IDLE` 以及 `DETAIL` 模式下的 `WAIT_*` 事件，在 `Begin` 和 `End` 各采一次 `{wall_ns, cpu_ns}`。
3. **容错回退**：若极端环境下 `clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) != 0`，记录 `cpu_clock_available = 0`，将 `cpu_duration_ns` 置 `0` 并在导出 JSON 元数据中标记 `"cpu_time_available": false`，绝不影响查询执行。

### 4.2 每进程 `getrusage(RUSAGE_SELF)` 低成本补盲

不做 OS 调度跟踪时，`Unattributed Off-CPU` 无法直接区分“OS CPU 抢占”与“缺页/内核阻塞”。在 `Attach` 和 `Detach` 时各调用一次跨平台的 `getrusage(RUSAGE_SELF)`（整条查询每进程仅 2 次调用，总开销 < 1 µs），累加以下差值到 `YaapTraceBufferHeader`：

- `voluntary_ctxt_switches`（`ru_nvcsw`：主动让出 CPU 次数，如 I/O、Latch、锁睡眠）
- `involuntary_ctxt_switches`（`ru_nivcsw`：**被动抢占次数**——判断 CPU 超卖/OS 抢占的直接证据）
- `minor_page_faults`（`ru_minflt`：软缺页）与 `major_page_faults`（`ru_majflt`：硬缺页磁盘读）
- `rusage_user_ns` / `rusage_sys_ns`（进程级 User / Kernel CPU 时间拆分，辅助判断内核态开销占比）

> **`leader_participates` 多槽切换特殊处理**：
> 在 `pipeline_leader.cpp` 中，当 `leader_participates == true` 时，Leader 进程（`MyProcPid`）会先挂载到 `Slot 0`（记录 `QUERY_EXECUTE` 起点与 `LEADER_WAIT`），在 Epoch 执行期切换到 `Slot(leader_exec_idx)`（作为 Worker 执行 Task），结束后再切回 `Slot 0` 收尾。
> - 每个 Slot 仅在首次 `UNUSED -> ACTIVE` 时初始化 `cpu_origin_ns`；
> - 每次 `Attach -> Detach` 窗口只将该时间段内的 `getrusage` **增量累加（`+=`）** 到当前挂载的 Slot 上。由于同一时刻 Leader 只挂载在一个 Slot 上，各 Slot 的 `getrusage` 增量在时间上严格互斥、不丢不重。

### 4.3 共享内存二进制结构（`YAAP_TRACE_FORMAT_VERSION = 2`）

```cpp
/* 56 字节或对齐至 64 字节（恰好 1 条 Cache Line，消除跨行写入） */
struct alignas(64) YaapTraceEvent {
    uint64_t timestamp_ns;      /* 相对 shared->origin_ns 的单调墙钟起点 */
    uint64_t duration_ns;       /* 墙钟耗时（Instant 事件为 0） */
    uint64_t cpu_timestamp_ns;  /* 相对本 Slot cpu_origin_ns 的线程 CPU 起点 */
    uint64_t cpu_duration_ns;   /* 线程 On-CPU 耗时（Instant 事件为 0） */
    uint64_t arg;               /* 紧凑业务参数（Task 信息 / Wait 字节数与子类型） */
    uint32_t event_type;        /* YaapTraceEventType */
    uint32_t category;          /* YaapTraceCategory */
    uint32_t pipeline_id;       /* 自动继承当前活跃 Task 的 pipeline_id 或显式传入 */
    uint32_t task_id;           /* 自动继承当前活跃 Task 的 task_id 或显式传入 */
    uint32_t wait_kind;         /* YaapTraceWaitKind（非 WAIT 事件为 0） */
    uint32_t flags;             /* 预留标志位（如是否有有效 cpu_ns、是否嵌套等） */
};
static_assert(sizeof(YaapTraceEvent) == 64, "YaapTraceEvent fits in one 64B cache line");
```

**容量核算**：默认 `pg_yaap.trace_buffer_mb = 1MB` 时，每个 Worker 可容纳 **16,384 条** 64B 事件（复杂 12-Worker 查询如 TPC-H SF10 Q18 全程总事件仅 ~1,800 条，单 Worker 约 150 条，余量超过 100 倍；重度 Spill 查询也可通过 `trace_buffer_mb = 4..16` 容纳最多 26 万条/进程）。

### 4.4 Task 上下文自动透传（免侵入下层函数签名）

在 `YaapTraceLocalState` 中维护当前进程正在执行的上下文：

```cpp
uint32_t current_pipeline_id = YAAP_TRACE_INVALID_ID;
uint32_t current_task_id     = YAAP_TRACE_INVALID_ID;
uint32_t current_event_id    = YAAP_TRACE_INVALID_ID;
```

`ExecuteSinglePoppedTask`（`epoch_task_loop.hpp`）在 `TASK_EXECUTE` 开始时写入这三个字段，在正常结束及 `PG_CATCH` 分支中复位。这样 `YaapSpillStore::WriteBlock`、`YaapSharedSegmentArenaEvictPublished`、`LWLock` 等底层函数触发 `WAIT_EVENT` 时，**无需修改 10+ 层算子与缓冲池函数签名传参**，即可自动关联到所属的 `pipeline_id` 与 `task_id`。

---

## 5. `DETAIL` 模式 Wait Instrumentation 设计

### 5.1 埋点筛选原则（只埋粗粒度高价值等待，避开高频热路径）

1. **严禁埋点的热路径**（避免观测开销反客为主）：
   - 逐 Tuple / 逐 `DataChunk` 的表达式或算子循环；
   - `SeqScan` 逐个 8KB Page 的 `table_scan_getnextslot` / Buffer Pin（10GB 表扫描上百万次调用，采 `CLOCK_THREAD_CPUTIME_ID` 会引入数百毫秒失真）；
   - 自旋锁 `SpinLockAcquire`；
   - **未发生竞争的 `LWLock`**（见下方 5.2 条件加锁快路径）。
2. **已有事件覆盖、不重复埋点**：
   - Worker 队列空闲等待已有 `WORKER_IDLE`；
   - Leader 等待 Worker 启动和 DAG 完成已有 `LEADER_WAIT`；
   - `COMBINE` / `FINALIZE` 算子阶段本身已有 `TASK_EXECUTE` 的 `task_kind` 区分。

### 5.2 `DETAIL` 等待类型清单（`YaapTraceWaitKind`）

新增 `YaapTraceEventType::WAIT_EVENT = 15`（`ph: "X"`），细分子类型如下：

| Category | `YaapTraceWaitKind` | 精确代码位置 | `arg` 记录内容 | 触发机制与开销控制 |
| :--- | :--- | :--- | :--- | :--- |
| `IO` | `SPILL_WRITE` | `YaapSpillStore::WriteBlock` (`yaap_spill_store.cpp`) | 写入字节数 (`header + payload`) | 每次写 256KB / 1MB Segment 块触发一次，频次低、I/O 信号极强 |
| `IO` | `SPILL_READ` | `YaapSpillStore::ReadBlock` (`yaap_spill_store.cpp`) | 读取字节数 (`header + payload`) | 每次回读落盘块触发一次 |
| `IO` | `SPILL_PREFETCH` | `YaapSpillStore::PrefetchBlock` (`yaap_spill_store.cpp`) | 预取字节数 | 记录 `F_RDADVISE` / `POSIX_FADV_WILLNEED` 系统调用阻塞耗时 |
| `MEMORY` | `MEMORY_EVICT` | `YaapSharedSegmentArenaEvictPublished` (`yaap_shared_segment_arena.cpp`) | 实际驱逐释放字节数 | 仅在触发内存压力驱逐慢路径时进入 |
| `MEMORY` | `SEGMENT_RELOAD` | `YaapSharedSegmentReload` (`yaap_shared_segment_arena.cpp`) | 回载 Segment 字节数 | 包含分配缓冲与内部 `SPILL_READ`（离线归因自动扣减内部嵌套的 `SPILL_READ`） |
| `MEMORY` | `MEMORY_RESERVATION_BACKOFF` | `RuntimeAcquireExternalBytes` (`runtime_dsm.cpp`) | 请求预约字节数 | 仅当驱逐返回 `freed == 0` 被迫 `pg_usleep(200L)` 退避等待时记录 |
| `SYNC` | `LWLOCK_CONTENDED` | 封装 `YaapLWLockAcquireTraced(lock, mode, site_id)`，替换 `output_sink.cpp`、`exec_hash_aggregate*.cpp`、`exec_hash_join.cpp`、`exec_order.cpp`、`exec_top_n.cpp`、`exec_cross_product.cpp` 中的 `LWLockAcquire` | `site_id`（标识具体算子锁点） | **零开销快路径**：`detail` 开启时先调 `LWLockConditionalAcquire(lock, mode)`；若立即成功（无竞争），**不读时钟、不写事件**；仅当返回 `false`（真实锁竞争）才计时并调阻塞 `LWLockAcquire` |
| `SYNC` | `OUTPUT_RING_BACKPRESSURE` | `AcquireFreeSlot` (`output_sink.cpp:410`) | 当前 `slot_count` | 仅当输出环满（`free_count == 0`）、Worker 阻塞在 `WaitLatch` 等待 Leader 消费时触发 |
| `SYNC` | `EPOCH_BARRIER` | `EpochRunnerImpl::RunPreparedPlan` (`pipeline_leader.cpp:818`) | `epoch_counter` | 多 Epoch（如 Recursive CTE / Materialized Stage）切换时 Leader 等待 `workers_in_epoch == 0` |

### 5.3 PostgreSQL `siglongjmp`（`ereport(ERROR)`）异常安全设计

在 PG 扩展中，`FileWrite`、`FileRead`、`BufFileWrite`、`LWLockAcquire`、`WaitLatch` 均可能触发 `ereport(ERROR)` 并通过 `siglongjmp` 直接跳过栈上 C++ 对象的析构函数。为此制定两条硬约束：

1. **热路径不维护可变“运行期嵌套扣减栈”**：`YaapTraceWaitScope` 为纯栈上 POD 结构（无堆内存、无全局链表指针）。即便内部 PG 函数 `ereport(ERROR)` 跳过 `YaapTraceWaitEnd`，也只是少记这一条未完成的 Wait 事件，不会泄漏内存或污染后续状态；外层 `ExecuteSinglePoppedTask` 的 `PG_CATCH` 会兜底闭合 `TASK_EXECUTE`（标记 `FAILED` / `CANCELLED`）并清理 `current_pipeline_id/task_id`。
2. **嵌套去重全部放到导出期离线完成**：运行期只管追加原始 `[timestamp_ns, timestamp_ns + duration_ns]` 区间。

---

## 6. 离线嵌套去重、时间归因与 Perfetto 呈现

### 6.1 Perfetto UI 视觉呈现增强

1. **原生 On-CPU / Off-CPU 双层条（`tts` + `tdur`）**：
   Chrome Trace Event JSON 规范中，当 `ph: "X"` 事件同时带有 `ts`/`dur`（微秒墙钟）和单调递增的 `tts`/`tdur`（微秒线程 CPU 时间）时，Perfetto UI 会在同一个 Slice 条内以深浅双色直观画出 **On-CPU 占比 vs Off-CPU 空白**，并在选中面板直接展示 `Wall Duration` 与 `Thread Duration`。同时在 `args` 中输出精确纳秒字段：`wall_time_ns`、`cpu_time_ns`、`off_cpu_time_ns`、`on_cpu_pct`。
2. **嵌套火焰栈自动折叠**：
   将 Worker 侧在 `TASK_EXECUTE` 期间触发的所有 `WAIT_EVENT` 输出到与 `TASK_EXECUTE` 相同的 `(pid, tid=0)` Execution 轨道上。由于时间区间天然满足父子包含关系（如 `TASK_EXECUTE` -> `MEMORY_EVICT` -> `SPILL_WRITE`），Perfetto 会自动将它们渲染为上下堆叠的子火焰块，一眼看清某个 Task 慢在哪一次落盘或哪一把锁。
3. **修复 `leader_participates` 下的 Perfetto Track 冲突**：
   当前代码中，当 `leader_participates == true` 时，`Slot 0`（Leader 控制槽）和 `Slot(leader_exec_idx)`（Leader 执行槽）共用同一个 OS `MyProcPid`，导致两者的 `process_name` 和 `tid=0/1` 轨道命名互相覆盖。本次将 `Slot 0` 的控制轨道固定到独立 `tid`（如 `tid=100: "Leader Query"`、`tid=101: "Leader Wait"`），当 Leader 兼任 Worker 时，同一进程面板下清晰并列 `Leader Query`、`Leader Wait`、`Worker Execution (tid=0)`、`Worker Idle (tid=1)`、`Scheduler (tid=2)`，不再重名覆盖。

### 6.2 导出期离线互斥时间归因算法

Leader 在 `YaapTraceWriteChromeJsonToFd` 中（所有 Worker 已 `BGWH_STOPPED` 后），按 Slot 扫描事件数组计算精确归因，无需修改热路径：

对每条 `TASK_EXECUTE` 事件 $T$（区间 $[s_T, e_T]$，墙钟 $W_T$，CPU $C_T$）：

1. 收集同一 Slot 中所有落在 $[s_T, e_T]$ 内的 `WAIT_EVENT` 子事件集合 $\{w_1, \dots, w_k\}$。
2. 按区间包含关系构建轻量树（同一线程上的同步等待区间严格嵌套、不交叉），对每个等待事件 $w_i$ 计算其**互斥（Exclusive）耗时**：
   $$\text{excl\_wall}(w_i) = \text{wall}(w_i) - \sum_{w_j \in \text{children}(w_i)} \text{wall}(w_j)$$
   $$\text{excl\_cpu}(w_i) = \text{cpu}(w_i) - \sum_{w_j \in \text{children}(w_i)} \text{cpu}(w_j)$$
   $$\text{excl\_off\_cpu}(w_i) = \max\bigl(0,\; \text{excl\_wall}(w_i) - \text{excl\_cpu}(w_i)\bigr)$$
3. 得到该 Task 的完整时间分解（各项之和恒等于 `task_wall_ns`）：
   - **`compute_cpu_ns`（非等待区间纯计算 CPU）**：$\max(0, C_T - \sum_i \text{excl\_cpu}(w_i))$
   - **`wait_cpu_ns`（等待区间内的 CPU，如内核拷贝/系统调用）**：$\sum_i \text{excl\_cpu}(w_i)$
   - **`attributed_wait_off_cpu_ns`（按 `WaitKind` 分类的已归因 Off-CPU 等待）**：$\sum_i \text{excl\_off\_cpu}(w_i)$
   - **`unattributed_off_cpu_ns`（未归因 Off-CPU）**：
     $$\max\Bigl(0,\; (W_T - C_T) - \sum_i \text{excl\_off\_cpu}(w_i)\Bigr)$$
     （对应 OS 调度抢占、PG `ReadStream` 内部未埋点的表页同步读或 Buffer 锁、缺页中断等；可结合同 JSON 中导出的 `involuntary_ctxt_switches` 与 `major_page_faults` 直接交叉印证）。

### 6.3 导出 JSON 顶层结构扩展（`yaap_trace` 对象）

在保持 `traceEvents` 完全兼容 Perfetto / Chrome Trace Viewer 的前提下，`yaap_trace` 元数据块扩展如下：

```json
{
  "displayTimeUnit": "ms",
  "yaap_trace": {
    "format_version": 2,
    "trace_mode": "detail",
    "cpu_time_available": true,
    "execution_id": 83111912144897,
    "complete": true,
    "leader_pid": 19351,
    "worker_count": 4,
    "query_duration_ns": 512340000,
    "query_cpu_ns": 1420110000,
    "buffer_capacity_per_process": 16384,
    "total_events": 412,
    "dropped_events": 0,
    "abnormal_processes": 0,
    "processes": [
      {
        "slot": 1,
        "role": "worker",
        "worker_id": 0,
        "os_pid": 19355,
        "task_wall_ns": 480000000,
        "task_cpu_ns": 360000000,
        "idle_wall_ns": 18000000,
        "rusage": {
          "user_ns": 325000000,
          "sys_ns": 35000000,
          "voluntary_ctxt_switches": 42,
          "involuntary_ctxt_switches": 11,
          "minor_page_faults": 512,
          "major_page_faults": 0
        }
      }
    ],
    "pipelines": [
      {
        "pipeline_id": 0,
        "description": "SEQ_SCAN -> HASH_AGGREGATE",
        "task_count": 17,
        "task_wall_ns": 1920000000,
        "task_cpu_ns": 1410000000,
        "on_cpu_pct": 73.44,
        "compute_cpu_ns": 1350000000,
        "wait_cpu_ns": 60000000,
        "wait_off_cpu_by_kind_ns": {
          "spill_write": 290000000,
          "lwlock_contended": 45000000
        },
        "unattributed_off_cpu_ns": 175000000
      }
    ]
  },
  "traceEvents": [ ... ]
}
```

---

## 7. 分步实施与验证计划

1. **Step 1：GUC 切换与 `BASIC` 级 CPU Time + `getrusage` 落地**
   - 移除 `pg_yaap.trace_enabled`，注册 `pg_yaap.trace_mode`（`off` / `basic` / `detail`）。
   - 抽出 `src/executor/common/trace_probe.hpp`，升级 `YaapTraceEvent`（v2, 64B）与 `YaapTraceBufferHeader`（含 `getrusage` 增量字段）。
   - Duration 事件接入 `CLOCK_THREAD_CPUTIME_ID`，导出 Perfetto `tts`/`tdur`、每进程 `rusage`、每 Pipeline Wall/CPU/On-CPU% 统计，并修复 `leader_participates` 下的 `tid` 冲突。
2. **Step 2：`DETAIL` 级 Wait Instrumentation 与离线互斥归因**
   - 接入 `YaapSpillStore`（`SPILL_WRITE`/`READ`/`PREFETCH`）、`YaapSharedSegmentArena`（`MEMORY_EVICT`/`SEGMENT_RELOAD`）、`RuntimeAcquireExternalBytes`（`MEMORY_RESERVATION_BACKOFF`）、`YaapLWLockAcquireTraced`（`LWLOCK_CONTENDED` 条件快路径）、`OutputSink`（`OUTPUT_RING_BACKPRESSURE`）与 `EPOCH_BARRIER`。
   - 在 `execution_trace_export.cpp` 实现嵌套等待离线互斥扣减与 `unattributed_off_cpu_ns` 汇总。
3. **Step 3：测试与文档同步**
   - `./scripts/check_layer_deps.sh` 全绿验证。
   - 扩展 `tests/execution_trace_unit.cpp`：覆盖 `off`/`basic`/`detail` 三态门控、`cpu_ns` 采样、嵌套 Wait 互斥归因数学不变量（`compute_cpu + wait_cpu + sum(wait_off_cpu) + unattributed_off_cpu == task_wall`）、异常退出及缓冲溢出。
   - 更新并扩展 `tests/execution_trace.py`：全量迁移至 `pg_yaap.trace_mode`，新增受控 Spill + 锁竞争下的 `detail` 归因端到端校验，以及 `off` vs `basic` vs `detail` 三档开销对比。
   - 更新 `docs/execution_trace.md` 与 `docs/configuration.md`。
