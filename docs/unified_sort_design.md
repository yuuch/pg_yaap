# pg_yaap 统一排序子系统设计方案（Unified Sort Subsystem）

> 分支：`feat/unified-sort`
> 适用范围：`row_store/prefix_sort`、`ExecOrder`、`ExecTopN`、`ExecWindow`、`LIST_AGG`

## 1. 背景与现状诊断

当前 `pg_yaap` 的排序相关路径分散在四个位置，各自存在结构性瓶颈：

| 算子 / 路径 | 当前实现 | 核心瓶颈 |
|---|---|---|
| `ExecOrder` (`exec_order.cpp`) | Sink 阶段全 worker 争用单一 `LWLock` 写入全局 `YaapSegmentedTdc`；`Finalize` 阶段单线程调用 `std::sort` 或 PG `tuplesort_begin_heap`（逐行打包为 `bytea` + 单线程外排） | 1. 写入串行化，无局部 Run；<br>2. 比较器每次按列循环解析 `TupleDataLayout` + 行指针解引用，Cache Miss 严重；<br>3. 外部排序退化为 PG 单线程 `tuplesort` 且伴随整行 `bytea` 拷贝与解包；<br>4. 排序后未对 payload 重排，发射阶段按 `indices[]` 随机 gather；<br>5. 完全无法利用多核并行归并。 |
| `ExecTopN` (`exec_top_n.cpp`) | 本地维护 `PgVector<uint32_t>` 堆；每次候选行先 `AppendSingleRow` 写入 `TupleDataCollection` 再比较；被淘汰行永不回收；仅当 `!has_runtime_param && !with_ties && keep_rows <= 4096` 时启用 | 1. 淘汰行先拷贝整行（含字符串）导致内存膨胀与写放大；<br>2. 堆比较每次解引用 TDC 行数据；<br>3. 无跨 worker 全局阈值剪枝；<br>4. `LIMIT $1`、`WITH TIES`、`4096 < K <= 65536` 全部回退到全量 `ExecOrder`。 |
| `ExecWindow` (`exec_window.cpp`) | 无论是否存在 `PARTITION BY`，都在单个 `Finalize` 中对全表做基于 row-index 的 `std::sort` | 1. 无前缀排序加速；<br>2. `n_partition_keys == 0` 的纯 `ORDER BY` 窗口无法复用并行排序流式执行。 |
| `LIST_AGG` (`tuple_data_ops_list_agg.cpp`) | `STRING_AGG` / `ARRAY_AGG` / `PERCENTILE_CONT` / `PERCENTILE_DISC` 对每组行做 `std::sort` | 1. 仅按单/多列做解引用比较；<br>2. `PERCENTILE_*` 实际只需 `O(N)` 选择（`std::nth_element`），无需 `O(N log N)` 全排。 |

### 1.1 参考引擎核心思路与 `pg_yaap` 适配原则

综合 DuckDB（Normalized Sort Key + Radix/LSD + External SortedRun + Parallel Merge Path）与 Velox（Runtime Adaptive PrefixSort + 3-way Fat-Partition Introsort + Prefix TopN Heap）的成熟经验，结合 `pg_yaap` 的架构硬约束：

1. **PostgreSQL 18+ 多进程模型（非线程）**：跨进程共享状态只能通过 DSM / DSA / `YaapSharedSegmentArena`（`dsa_pointer` + 跨进程偏移），绝不能在共享结构中存放进程私有指针或 `std::mutex`。
2. **内存分配规范**：查询生命周期对象使用 `PgMemoryContextObject` / `PgVector<T>` / `PgMemoryContextAllocator<T>` / `CoreHostVector<T>`；跨进程持久化状态使用 DSA / `YaapSharedSegmentArena`；禁止裸 `new`/`delete`/`malloc`/`free`。
3. **`siglongjmp` 异常安全**：任何可能触发 PG `ereport(ERROR)` 的 C API（如 `PrepareSortSupportFromOrderingOp`、`varstr_cmp`）在栈上存在非平凡 C++ 对象时，必须通过 `InvokePgKernelCall` 包装。
4. **4 层目录边界**：`src/core/` 与 `src/optimizer/` 保持 100% PG-free；共享排序内核置于 `src/executor/row_store/`，允许依赖 PG 头文件（`postgres.h`、`utils/sortsupport.h`、`utils/varlena.h`）。
5. **输出有序性约束**：`OutputSink` 是无 `batch_index` 重排的环形缓冲流，因此 `ExecOrder` 发射波次保持单流有序发射（`max_concurrency = 1`），而局部 Run 排序与 K-way Merge Path 分区归并均通过 `SINK_COMBINE` 和 `HasMultiWaveSource`（`OPERATOR_WORK`）完全并行化。

---

## 2. 总体架构与模块划分

```
                ┌────────────────────────────────────────────┐
                │   Module 1: row_store/prefix_sort          │
                │  - PrefixSortPlan (运行时自适应前缀布局)      │
                │  - PrefixSortEntry<1|2|3> (16B / 24B / 32B)│
                │  - Radix (MSD) + 3-Way Fat-Partition QSort │
                │  - PrefixLoserTree / MergePath 二分定位      │
                └──────┬──────────┬──────────┬──────────┬────┘
                       │          │          │          │
        ┌──────────────▼──┐  ┌────▼─────┐  ┌─▼──────┐  ┌▼────────────┐
        │ Module 2        │  │ Module 3 │  │Module 4│  │ Module 5    │
        │ ExecOrder       │  │ ExecTopN │  │Window  │  │ LIST_AGG    │
        │ 并行 Local Run  │  │ 16B 前缀堆│  │前缀排序 │  │ nth_element │
        │ Payload Reorder │  │ 延迟拷贝  │  │流式窗口 │  │ 前缀排序     │
        │ K-way MergePath │  │ 全局阈值  │  │(PR 3)  │  │             │
        └─────────────────┘  └──────────┘  └────────┘  └─────────────┘
```

---

## 3. Module 1：`src/executor/row_store/prefix_sort.{hpp,cpp}`

### 3.1 行引用与前缀条目布局

为同时兼容 `TupleDataCollection`（单段 32-bit 行号）与 `YaapSegmentedTdc`（分段 `seg_id + row_in_seg`），定义统一 8 字节行引用：

```cpp
struct SortRowRef {
    uint32_t seg_id;      // 单段 TDC 时为 0
    uint32_t row_in_seg;  // 段内行号（或单段行号）
};
static_assert(sizeof(SortRowRef) == 8);

template <size_t NWords>
struct PrefixSortEntry {
    uint64_t   words[NWords]; // 大端无符号序：直接按 words[0], words[1]... 比较
    SortRowRef ref;
};

using SortEntry16 = PrefixSortEntry<1>; // 16B：8B 前缀 + 8B ref
using SortEntry24 = PrefixSortEntry<2>; // 24B：16B 前缀 + 8B ref
using SortEntry32 = PrefixSortEntry<3>; // 32B：24B 前缀 + 8B ref
```

### 3.2 类型规范化编码（Order-Preserving Unsigned Encoding）

所有键编码为无符号大端字节序列，确保 `uint64_t` 整数比较严格等价于 PostgreSQL 语义：

| `TdcColumnKind` / 特殊标志 | 编码字节数 | 正序（ASC）变换规则 |
|---|---|---|
| `UINT8` / `kTdcColFlagIsSingleByteChar` | 1B | 原值 |
| `INT16` | 2B | `uint16_t(v) ^ 0x8000` |
| `INT32` | 4B | `uint32_t(v) ^ 0x80000000U` |
| `UINT32` | 4B | 原值 |
| `INT64` | 8B | `uint64_t(v) ^ 0x8000000000000000ULL` |
| `INT128` (`DECIMAL` 128-bit) | 16B | 高 64 位翻转符号位，低 64 位原样。`decimal.hpp` 中 `-Inf=INT128_MIN`, `+Inf=INT128_MAX-1`, `NaN=INT128_MAX`，有符号序已严格匹配 PG 语义（`-Inf < finite < +Inf < NaN`） |
| `INT64` (`DECIMAL` 64-bit) | 8B | 翻转符号位。`-Inf=INT64_MIN+1`, `+Inf=INT64_MAX-2`, `NaN=INT64_MAX-1`，同样直接匹配 PG 序 |
| `FLOAT32` | 4B | 规范化 `-0.0 -> +0.0`、`NaN -> 0x7FC00000`（PG 中 `NaN > +Inf`）；若符号位为 1 则按位取反 `~bits`，否则翻转符号位 `bits ^ 0x80000000U` |
| `FLOAT64` | 8B | 同理，规范化 `-0.0 -> +0.0`、`NaN -> 0x7FF8000000000000ULL`；负数 `~bits`，非负数 `bits ^ (1ULL<<63)` |
| `kTdcColFlagIsInterval` (16B) | 16B | 调用 `IntervalToSpan128(time, day, month)` 得到有符号 128-bit 微秒跨度，再按 `INT128` 翻转符号位编码 |
| `kTdcColFlagIsTimetz` (12B) | 12B | `t = time + zone * 1000000LL`（8B 翻转符号位）拼接 `zone`（4B 翻转符号位） |
| `STRING_REF` (C/POSIX / `BYTEA`) | 变长（按前缀预算截断） | `TdcStringRef` 内联前 4B/12B 直接拷贝，超出部分按指针读取；若为 `BPCHAR`（`kTdcColFlagTrimsTrailingSpaces`）先裁剪尾随空格 `' '`；按前缀预算不足位补 `0x00`；若长度完全落入预算且无裁剪歧义（含长度/终止区分），标记为完全规范化，否则标记 `needs_tiebreak = true` |
| `STRING_REF` (非 C Collation) | 8B | 通过 PG `SortSupport`（`PrepareSortSupportFromOrderingOp` / `abbrev_converter`）生成 8B 缩写键（经 `InvokePgKernelCall` 保护）；若 collation 不支持缩写则跳过前缀并置 `needs_tiebreak = true` |

**NULL 与 DESC 规则**：
- 若运行时观测到该列存在 NULL（`has_null`），前置 1 字节 NULL 标记：
  - `NULLS FIRST`：`NULL -> 0x00`, `NOT NULL -> 0x01`
  - `NULLS LAST`：`NOT NULL -> 0x00`, `NULL -> 0x01`
- 若运行时该列无 NULL（`!has_null`），省去 1 字节 NULL 标记，最大化前缀有效位宽。
- `DESC`：对非 NULL 编码字节全部按位取反（`~byte`）；NULL 行负载字节置 `0x00`（保证同为 NULL 时前缀一致）。

### 3.3 运行时自适应前缀规划（`PrefixSortPlan`）

参考 Velox `PrefixSortLayout`：
1. 在编码前扫描（或利用 chunk 统计）确认每个排序键的 `has_null` 及字符串列实际最大长度 `max_str_len`。
2. 根据总编码字节数自适应选择模板宽度：
   - `<= 8B` → `SortEntry16`（`NWords = 1`）
   - `<= 16B` → `SortEntry24`（`NWords = 2`）
   - `<= 24B` 或含变长截断/多列溢出 → `SortEntry32`（`NWords = 3`）
3. `is_fully_normalized`：当所有排序键都完整无损地编码进 `words[0..NWords-1]` 时为 `true`，排序与归并**完全不需要回调行比较器**（零随机行访问）。
4. 当 `is_fully_normalized == false` 时，仅在前 `NWords` 个 64-bit 字完全相等时回退到精确行比较器 `ExactRowCompare(lhs.ref, rhs.ref)`（从第一个未完全规范化的列 `tiebreak_start_key` 开始比较）。

### 3.4 排序内核算法（`PrefixSortKernel::Sort`）

1. **O(N) 预扫描（Presorted & Constant-Prefix Check）**：
   - 单遍扫描检测是否已正序（直接返回）或严格逆序（直接 `std::reverse`，处理 `is_fully_normalized` 时零比较）。
   - 同时计算相邻元素的 bitwise OR diff（`diff_mask`），若某前缀字节全相同则在 Radix 分桶中跳过。
2. **主排序分派**：
   - **`NWords == 1 && is_fully_normalized && n >= 256`**：8-bit MSD Radix Sort（`ska_sort` 风格，跳过恒定高字节，小桶 `< 64` 切插入排序），时间复杂度近 `O(N)`。
   - **其他情况（多字前缀 / 需 tiebreak）**：Bentley-McIlroy 3-way Fat-Partition Introsort（三路划分对高重复键聚集极为友好，深度超限 `2 * log2(N)` 切 heapsort，小区间 `<= 24` 切插入排序）。
3. **仅按前缀排序（无回退）与带回退比较统一模板化**：通过 `if constexpr` 消除热循环分支开销。

---

## 4. Module 2：`ExecOrder` 并行本地排序 + 外部 K-way Merge Path（PR 2）

### 4.1 架构演进

彻底移除 `TdcExternalSorter`、PG `tuplesort_begin_heap` 桥接及单锁全局写入：

1. **Sink 阶段（完全无锁并行）**：
   - 每个 worker 维护本地 `RunBuilder`（`TupleDataCollection` / `YaapSegmentedTdc` 本地段），无锁追加输入 chunk。
   - 当本地内存达到预算（`work_mem / n_workers` 估算）时，触发 **Local Run Flush**：
     1. 用 `PrefixSortKernel` 对当前本地批次排序；
     2. **Payload Reorder**：按排好序的 `SortRowRef` 顺序将行重排为连续紧凑的 Sorted Run（归并及发射时 100% 顺序访存）；
     3. 若超出内存总预算，将 Sorted Run（含规范化前缀数组 + 紧凑 payload 段）溢写到 PG 临时文件（`BufFileCreateTemp` / 共享 `SharedFileSet`）；否则直接注册到共享 `YaapSharedSegmentArena`。
2. **SINK_COMBINE 阶段（多线程并行）**：
   - 每个 worker 将残余本地数据 Flush 为最后一个已排序且 Payload-Reordered 的 `SortedRun`，原子登记到全局 `OrderSharedPayload` 的 Run 列表中。
3. **Source 阶段（`HasMultiWaveSource` 两波次执行）**：
   - **Wave 0（并行 Merge Path 分区归并，`OPERATOR_WORK`，`max_concurrency = n_workers`）**：
     - 当 Run 数量 `R == 1`：跳过归并，直接进入 Wave 1 顺序发射。
     - 当 `R > 1`：采用滑动窗口多路归并（若 `R > max_fan_in`，先分层合并至 `<= max_fan_in` 路）；利用 **K-way Merge Path 二分定位** 将总输出划分为 `P` 个互不重叠的有序区间 `[rank_start, rank_end)`，由各 worker 并行使用 `PrefixLoserTree` 归并写出有序输出段（前缀优先比较，仅前缀相等时 tiebreak）。
   - **Wave 1（有序流式发射，`max_concurrency = 1`）**：
     - 严格满足 `OutputSink` 单流有序约束，按分区序号顺序扫描已归并好的紧凑 payload 段，零随机 gather 批量填充 `PipelineChunk` 发射。

---

## 5. Module 3：`ExecTopN` 全面升级（PR 1）

### 5.1 核心数据结构与算法优化

1. **16 字节前缀堆（`TopNHeapEntry`）**：
   ```cpp
   struct TopNHeapEntry {
       uint64_t prefix_w0; // 首 8B 规范化前缀（ASC/DESC + NULL 已编码）
       uint32_t slot_id;   // 本地行槽位编号
       uint32_t _pad;
   };
   ```
   - 堆顶维护当前最差元素（max-heap）。新行到来时先计算 8 字节 `prefix_w0`（纯寄存器/栈上操作，**零拷贝**）：
     - 若 `prefix_w0 > heap[0].prefix_w0`：直接丢弃，不碰 payload 列、不触碰 TDC！
     - 若 `prefix_w0 == heap[0].prefix_w0` 且 `!is_fully_normalized_8b`：直接就地比较输入 chunk 的当前行与 `heap[0]` 对应行，输则直接丢弃。
2. **延迟非键拷贝 + 槽位复用 + 惰性字符串压缩**：
   - 仅当候选行确定进入 Top-K 时，才执行整行物化。
   - 堆满（`size == K`）替换堆顶时，直接**覆盖复用**被淘汰行的 `slot_id` 对应定长行槽位，避免 TDC 行数无限增长。
   - 变长字符串区域维护 `dead_string_bytes` 计数；当 `dead_string_bytes > max(64KB, live_string_bytes * 2)` 时触发惰性压缩（仅拷贝当前堆中存活 K 行的字符串到新块并回收旧块）。
3. **跨进程原子全局阈值剪枝（`global_worst_w0`）**：
   - 在 `TopNSharedPayload`（DSA 共享内存）中增加 `pg_atomic_uint64 global_worst_w0`（初始化为 `UINT64_MAX`）。
   - 每个 worker 在本地堆满且堆顶 `prefix_w0` 下降时，通过 CAS（`pg_atomic_compare_exchange_u64`）尝试收紧 `global_worst_w0`。
   - 后续输入行若 `prefix_w0 > pg_atomic_read_u64(&payload->global_worst_w0)`，在任何本地堆操作之前即可直接剪枝丢弃（`WITH TIES` 模式下仅严格大于 `>` 时剪枝，保留等于 `==` 的并列行）。
4. **放宽 `ExecTopN` 适用范围**：
   - `keep_rows` 上限从 `4096` 提升至 `65536`（`kMaxTopNKeepRows = 65536`）。
   - 支持 **`LIMIT $1` / `OFFSET $2` 运行时参数**：`TopNSharedPayload` 支持在执行期解析参数得到实际 `limit_rows` / `offset_rows`；若运行期参数超过 `65536` 或为 `NULL`（无界），由编译器/运行时优雅处理。
   - 支持 **`WITH TIES`**：堆满时保留与当前第 K 名排序键完全相等的并列行（存放在 `tie_slots` 旁路列表；每当堆顶变严格更优时清空 `tie_slots`）。
5. **下推 `ExecSeqScan` Bound Runtime Filter（可选增量优化）**：
   - 当 TopN 首排序键为可比较的标量列且与下层 Scan 列直接对应时，可将全局最差值作为动态单边边界下推给 Scan 过滤。

---

## 6. Module 4：`ExecWindow` 与 `LIST_AGG` 升级（PR 1 & PR 3）

### 6.1 `ExecWindow`（PR 1）
- 在 `exec_window.cpp` 中替换原 `std::sort(indices, ...)` 为 `PrefixSortKernel::Sort`（排序键为 `partition_keys + order_keys`），复用 `PrefixSortPlan` 与自适应 16B/24B/32B 前缀条目。
- 复用 `SortEntry` 的已编码前缀在窗口分区边界切分与 `RANGE`/`PEER` 判定时提供快速不等短路。

### 6.2 `LIST_AGG`（PR 1）
- **`PERCENTILE_DISC` / `PERCENTILE_CONT`**：将 `tuple_data_ops_list_agg.cpp` 中的 `std::sort` 替换为基于前缀或值数组的 `std::nth_element`（对插值需要相邻两元素时对右半区再取 `std::min_element`），将单组复杂度从 `O(N log N)` 降至 `O(N)`。
- **`STRING_AGG(... ORDER BY ...)` / `ARRAY_AGG(... ORDER BY ...)`**：当组内元素数超过阈值（如 `>= 32`）时切换为 `PrefixSortKernel::Sort`，避免逐行解引用 TDC 比较。

### 6.3 流式窗口快路径（PR 3）
- 当窗口算子 `n_partition_keys == 0` 且存在 `ORDER BY` 时，编译器可下推为 `ExecOrder`（并行排序）→ `STREAMING_WINDOW` 流式计算，避免单进程 `Window` 全量物化排序。

---

## 7. 分阶段 PR 计划与验证矩阵

| 阶段 | 范围 | 验收标准 |
|---|---|---|
| **PR 1（当前实施）** | 1. `src/executor/row_store/prefix_sort.{hpp,cpp}` + 独立 C++ 模糊/边界单元测试；<br>2. `ExecTopN` 全面升级（16B 前缀堆、延迟拷贝、槽位复用+压缩、`global_worst_w0`、`<=65536`、运行时参数、`WITH TIES`）；<br>3. `ExecWindow` 前缀排序接入；<br>4. `LIST_AGG` `PERCENTILE_*` `nth_element` + `STRING_AGG`/`ARRAY_AGG` 前缀排序。 | `meson compile -C build` 零警告通过；`meson test -C build --print-errorlogs` 全部通过（含 `pg_yaap_layer_deps` 与新增 `pg_yaap_prefix_sort_unit`）；TopN/Window/Ordered-Agg 集成测试与 PG 结果 100% 一致。 |
| **PR 2** | `ExecOrder` 并行无锁 Local Run、Payload Reorder、Spill、`SINK_COMBINE` 并行局部排序、`HasMultiWaveSource` K-way Merge Path + `PrefixLoserTree`；移除 `TdcExternalSorter` 与 PG `tuplesort` 桥接。 | 全量排序单元测试 + 内存/溢写边界测试 + 多 worker 并发测试 + TPC-H/TPC-DS 排序查询正确性与性能回归对比。 |
| **PR 3** | `n_partition_keys == 0` 流式窗口快路径（`ORDER` + `STREAMING_WINDOW`）。 | 窗口帧（`ROWS`/`RANGE`/`GROUPS`）回归测试全通过。 |
