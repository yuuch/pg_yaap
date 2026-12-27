# `pg_yaap` TPC-H SF10 (PostgreSQL 18.3 Heap) 系统调优记录

> 历史基准记录：文中的 `pg_yaap.worker_pool_enabled`、`pg_yaap.leader_participation`、`pg_yaap.memory_soft_limit` 与 `pg_yaap.trace_execution_path` 等旧 GUC 均已在后续版本中删除；历史测量和当时的配置仅保留用于对照参考，现行 GUC 请参见[配置参考](../configuration.md)。


本文档记录 `pg_yaap`（提交 [`9dc8889`](https://github.com/yuuch/pg_yaap/commit/9dc8889)）在 Apple Silicon M4 Pro（**10 P-core + 4 E-core / 24 GB 统一内存**）平台上的 PostgreSQL 18.3 原生 Heap 表（TPC-H SF10）系统参数调优过程、参数敏感度规律、诊断踩坑与最终推荐配置。

---

## 1. 测试环境与数据集特征

| 维度 | 配置 / 观测值 |
|---|---|
| **主机硬件** | MacBook Pro (`Mac16,8`)，Apple M4 Pro（**14 核 = 10 P-core + 4 E-core**），**24 GB** 统一内存 |
| **PostgreSQL / `pg_yaap`** | PostgreSQL `18.3`（`-Dbuildtype=release -Dllvm=enabled`），端口 `55444` 独立 APFS CoW 克隆，`shared_preload_libraries = pg_yaap` |
| **正确性与调度校验** | 全量 22 条均通过 `EXPLAIN` 验证走 **`Planner: YAAP optimizer`**，全部 `22/22 EXACT` 校验通过，1 轮 `trace_execution_path=on` 审计 `22/22 yaap_pipeline`、0 fallback、0 PG 日志错误、`0/0 Swap` |
| **数据集 (`tpch`) 各表大小** | `lineitem` = **8,790.1 MiB** (~8.58 GiB)、`orders` = **2,041.2 MiB** (~1.99 GiB)、`partsupp` = **1,367.6 MiB** (~1.34 GiB)、`part` = `320.3 MiB`、`customer` = `281.1 MiB`、`supplier` = `17.7 MiB`、`region/nation` < `0.1 MiB`（合计约 **12.8 GiB**） |

---

## 2. 端到端全量 22 查询成果对比

| 引擎 / 配置 | PG 服务端参数 | 引擎会话参数 | `cold/p0` (`ms`) | `warm1` (`ms`) | `warm2` (`ms`) | `best2` (`ms`) | 相对 `Y0` 提速 |
|---|---|---|---:|---:|---:|---:|---:|
| **`Y0_baseline` (`trace=on`)** | `4GB \| worker \| io=32 \| 128kB \| eic=64` | `12w, leader=off, pool=on, 8GB, trace=on` | 19,663.15 | 14,674.69 | 13,696.61 | 13,489.18 | — |
| **`Y0_baseline_clean` (`trace=off`)** | `4GB \| worker \| io=32 \| 128kB \| eic=64` | `12w, leader=off, pool=on, 8GB, trace=off` | 17,076.05 | 13,405.50 | **13,118.60** | **12,539.23** | `1.00×` |
| **阶段 1：适配 P 核 (`w=6, trace=off`)** | `4GB \| worker \| io=32 \| 128kB \| eic=64` | `6w, leader=off, pool=on, 8GB, trace=off` | — | 12,509.23 | 12,517.03 | 12,352.69 | `1.05×` |
| **阶段 2：优化 `io_workers=4`** | `4GB \| worker \| io=4 \| 128kB \| eic=64` | `7w, leader=on, pool=on, 8GB, trace=on` | 12,828.82 | 11,048.28 | 11,976.58 | 10,858.36 | `1.15×` |
| **阶段 3：`12GB sb + io_workers=3`** | `12GB \| worker \| io=3 \| 1MB \| eic=128` | `7w, leader=on, pool=on, 8GB, trace=off`（首轮全量） | 13,507.48 | 8,735.41 | **8,208.38** | **8,181.64** | **`1.60×`** |
| **`Y_best`（最终双基线确认）** | `12GB \| worker \| io=3 \| 1MB \| eic=128` | `7w, leader=on, pool=on, 8GB, trace=off` | **12,428.49** | **9,006.94** | **8,795.23** | **8,412.05** | **`1.49×`** |
| `pg_duckdb v1.2.2` Tier 1 最优 | `4GB \| mpw=12 \| worker \| io=32` | `8GB, 10th, 6w, 2t + ord/sched` | 62,893.89 | 62,935.52 | 62,162.09 | 61,933.38 | `pg_yaap` 快 **`7.07×`** |
| `pg_duckdb v1.2.2` Tier 2 极限 | `512MB \| mpw=32 \| sync \| 128kB` | `12GB, 10th, 14w, 2t + ord/sched` | 58,895.71 | 58,228.32 | 58,471.91 | 57,797.09 | `pg_yaap` 快 **`6.65×`** |

> 即使在 **cold（冷 `shared_buffers` 首跑）** 状态，`Y_best` 的 `12.43 s` 也已经快于优化前 `Y0_baseline_clean` 的热跑成绩（`13.12 s`）。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../imgs/pg_yaap_sf10_tuning_dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../../imgs/pg_yaap_sf10_tuning_light.svg" />
    <img src="../../imgs/pg_yaap_sf10_tuning_light.svg" width="760" alt="pg_yaap TPC-H SF10 tuning progression, io_workers and shared_buffers curves, and per-query comparison" />
  </picture>
</p>

---

## 3. 核心参数调优规律与实测数据

### 3.1 执行 Worker 数与 Apple Silicon P 核配比（Sweep 1 & 1b）

固定基准服务端（`4GB | worker | io_workers=32 | 128kB`，`memory_limit=8GB, trace_execution_path=on`）扫描全量 22 查询：

| `parallel_max_workers` | `leader_participation` | 实际执行进程数 | `p0` (`ms`) | `p1` (`ms`) | `best2` (`ms`) | 说明 |
|---:|---|---:|---:|---:|---:|---|
| `4` | `off` | `4` bgw | 15,087.23 | 15,356.33 | 14,966.57 | 并行度不足，`Q01=818ms`、`Q12=1008ms` |
| `5` | `off` | `5` bgw | 13,456.80 | 13,814.90 | 13,412.01 | `Q01=701ms` |
| **`6`** | `off` | `6` bgw | 12,498.71 | 12,620.86 | **12,415.51** | 关闭 `trace` 为 **`12,352.69 ms`**（`Q16: 367->250ms`） |
| `6` | `on` | `5` pool + `1` leader | 12,938.20 | 12,778.24 | 12,610.93 | 复用 1 个会话进程充当第 6 执行槽位 |
| `7` | `off` | `7` bgw | 12,781.70 | 12,930.77 | 12,592.98 | `Q01` 降至 `545ms` |
| **`7`** | **`on`** | **`6` pool + `1` leader** | 12,909.01 | 12,859.33 | **12,533.32** | 兼顾 `Q01` 扫描带宽与 Join 协调开销 |
| `8` | `off` | `8` bgw | 13,048.53 | 13,060.29 | 12,752.93 | — |
| `9` | `off` | `9` bgw | 13,513.72 | 13,241.91 | 12,813.98 | — |
| `10` | `off` / `on` | `10` | 13,900.14 | 13,882.91 | 13,280.53 / 13,210.17 | 叠加 `32 io_workers` 出现调度抢占 |
| `12` | `off` / `on` | `12` | 14,085.64 | 14,113.48 | 13,445.69 / 13,201.36 | `Q03/Q08/Q18` 多表流水线切换开销上升 |
| `13` | `off` | `13` | 13,814.37 | 14,372.84 | 13,234.14 | 开始占用 E-core |
| `14` | `off` | `14` | 14,280.57 | 14,428.76 | 13,748.17 | 全 4 颗 E-core 拖慢并行栅栏 |

其他会话参数验证（在 `w=6, leader=off` 下）：
- **`pg_yaap.worker_pool_enabled = off`**：从 `12,415.51 ms` 暴跌至 **`14,788.76 ms`**（**`+2.37s`**），证明持久后台 Worker 池对短中查询极其关键。
- **`pg_yaap.memory_limit`**：`4GB` 为 `12,967.84 ms`（Q18 从 `935ms` 慢到 `1,331ms`），**`8GB`** 最优（`12,415.51 ms`），`12GB` 为 `12,610.60 ms`。

### 3.2 `shared_buffers` 容积与 PG `BAS_BULKREAD` 命中（Sweep 3c）

固定 `io_method=worker, io_workers=4, io_combine_limit=128kB, w=7, leader=on, trace=off`，各档运行 3 轮全量 22 查询：

| `shared_buffers` | `NBuffers / 4`（`BAS_BULKREAD` 阈值） | `p0` (`ms`) | `p1` (`ms`) | `p2` (`ms`) | `best2` (`ms`) | 3 轮 `Pageins` / `Swap` | 常驻行为分析 |
|---:|---:|---:|---:|---:|---:|---|---|
| `1GB` | `256 MB` | 13,365.58 | 10,382.59 | 10,332.13 | 10,263.57 | 13,377 / `0/0` | `lineitem/orders/partsupp` 均走 `256KB` 环缓冲，依赖 OS 页缓存 |
| `4GB` | `1,024 MB` | 11,106.56 | 10,364.94 | 10,487.20 | 10,168.91 | 5,275 / `0/0` | `part` (`320M`)/`customer` (`281M`) 常驻，但 `orders`/`partsupp` 仍环形淘汰 |
| `6GB` | `1,536 MB` | 11,484.26 | 9,987.29 | 10,269.46 | 9,756.52 | 6,683 / `0/0` | 越过 **`partsupp` (`1,368 MiB`)** 阈值！ |
| `8GB` | `2,048 MB` | 13,491.94 | 9,731.02 | 9,287.73 | 9,209.00 | 21,783 / `0/0` | 触及 **`orders` (`2,041 MiB`)** 边界，`Q02: 215->69ms, Q11: 112->47ms` |
| `9GB` | `2,304 MB` | 13,615.62 | 9,653.87 | 9,311.54 | 9,249.75 | 19,539 / `0/0` | `orders` 稳定绕过 `BAS_BULKREAD` |
| `10GB` | `2,560 MB` | 13,591.44 | 9,680.06 | 9,487.78 | 9,326.62 | 56,819 / `59/0` | — |
| **`12GB`** | **`3,072 MB`** | 13,908.89 | 9,682.51 | **9,244.53** | **9,139.50** | 56,776 (`p2` 仅 **209**) / `0/0` | **最甜点**：`orders`+`partsupp`+`part`+`customer` 全常驻，且剩余空间保住 `8.6GB lineitem` OS 页缓存 |
| `14GB` | `3,584 MB` | 13,650.22 | 9,620.69 | 9,268.34 | 9,166.96 | 26,261 (`p2` **834**) / `0/0` | 逼近 24 GB 边界；`lineitem (8.8GB)` 仍 `> 3.5GB` 无法绕过 `BAS_BULKREAD`，多占的 `2GB` 挤压 OS 页缓存 |

> **关键机理**：`lineitem`（`8.58 GiB`）远超单机 24 GB RAM 下合理 `shared_buffers` 的四分之一（即便是 `14GB`，`NBuffers/4 = 3.5 GB < 8.58 GB`），所以 `lineitem` 始终走 PG `BAS_BULKREAD` + OS 页缓存。因此最优策略不是盲目把 `shared_buffers` 拉到 `14GB+`，而是选 **`12GB`**——让 `orders (2.04GB)` 与 `partsupp (1.34GB)` 完全常驻 `shared_buffers` 彻底零 `pread`，同时给 macOS 文件页缓存留足容下 `lineitem` 的空间。

### 3.3 PostgreSQL 18 异步 I/O 与 P 核正交适配（Sweep 4a & 4b）

固定 `shared_buffers=12GB, w=7, leader=on, trace=off`，各档干净重启并跑 3 轮：

| I/O 配置 (`12GB shared_buffers`) | `p0` (`ms`) | `p1` (`ms`) | `p2` (`ms`) | `best2` (`ms`) | 总进程 (`7 exec + io`) vs 10 P-core |
|---|---:|---:|---:|---:|---|
| `sync \| 128kB \| eic=64` | 14,335.81 | 9,855.17 | 9,548.66 | 9,449.35 | 同步 `pread`（无独立 I/O worker 进程） |
| `sync \| 1MB \| eic=64` | 14,272.56 | 9,702.10 | 9,411.80 | 9,312.16 | 同步合并大页读略快于 `128kB` |
| `worker \| io=1 \| 128kB \| eic=64` | 14,187.24 | 9,530.59 | 9,057.55 | 9,023.75 | `7 + 1 = 8` 进程（I/O worker 吞吐不足） |
| `worker \| io=2 \| 128kB \| eic=64` | 13,439.57 | 9,199.00 | 8,799.01 | 8,778.05 | `7 + 2 = 9` 进程 |
| **`worker \| io=3 \| 128kB \| eic=64`** | 13,053.39 | 8,991.36 | **8,678.77** | **8,614.61** | **`7 + 3 = 10`（精确对齐 10 颗 P-core！）** |
| `worker \| io=4 \| 128kB \| eic=64` | 13,784.18 | 9,747.78 | 9,309.30 | 9,265.23 | `7 + 4 = 11`（开始抢占/溢出到 E-core，`+650ms`） |
| `worker \| io=6 \| 128kB \| eic=64` | 14,358.11 | 10,216.37 | 9,711.19 | 9,633.30 | `7 + 6 = 13` |
| `worker \| io=8 \| 128kB \| eic=64` | 14,088.01 | 10,745.15 | 10,046.19 | 10,006.74 | `7 + 8 = 15` |
| `worker \| io=16 \| 128kB \| eic=64` | 14,554.66 | 11,747.25 | 11,042.38 | 10,891.49 | `7 + 16 = 23` |
| `worker \| io=32 \| 128kB \| eic=64` | 15,053.84 | 12,283.25 | 11,453.95 | 11,359.15 | `7 + 32 = 39`（相比 `io=3` 慢 **`+2.74s`**！） |
| `worker \| io=3 \| 128kB \| eic=128` | 13,598.42 | 8,913.35 | 8,443.45 | **8,180.57** | 提高预读深度 (`effective_io_concurrency=128`) 再降 `~430ms` |
| `worker \| io=3 \| 512kB \| eic=128` | 13,708.78 | 8,998.37 | 8,351.25 | 8,187.05 | — |
| **`worker \| io=3 \| 1MB \| eic=128`** | 13,507.48 | **8,735.41** | **8,208.38** | **8,181.64** | **`1MB` 批合并 + `eic=128` 实现最低单轮 `8.21s`** |
| `worker \| io=3 \| 512kB \| eic=256` | 13,722.29 | 9,665.81 | 13,579.49 | 9,511.29 | `eic=256` 预读队列过深导致 `pg_in` 抖动 |

**为什么 PG 18 `io_workers = 3` 比 `io_method = sync` 还快 ~`0.8–1.1s`（同时又比 `io_workers = 32` 快 `2.74s`）？**
- **`pg_yaap` 与 `pg_duckdb` 的截然相反结论**：`pg_duckdb` 在 `io_method=sync` 下更快，而 **`pg_yaap` 在 `io_method=worker` (`io_workers=3, 1MB, eic=128`) 下快出 `1.13s`**（`8,181ms` vs `9,312ms`）。原因在于 `pg_yaap` 使用 PG 18 原生 `ReadStream` 批量异步管线直接喂给每台 LLVM JIT `SeqScan` worker，当 `io_workers=3` 时正好占满除 7 个执行 worker 之外剩余的 **3 颗 P-core**（`7 + 3 = 10`），实现“异步 `ReadStream` I/O 与计算向量化并行重叠”且不引发 E-core 调度开销；而默认 `io_workers=32` 会在 M4 Pro 上多挂 29 个 I/O 进程引发剧烈的核间切换与内存/调度竞争。
- 在 `Sweep 4b` 重新以 `io_workers=3` 复扫 `w=6..12` 也验证了 `w=8/9/10/12` 会因超过 10 P-core 及增大各 worker 私有哈希表开销而退化回 `8.75s..10.96s`（尤其 `Q18` 从 `0.87s` 涨回 `1.8~2.1s`）。

---

## 4. 重要踩坑记录：`trace_execution_path = on` 对全量性能的隐藏影响

排查过程中发现：在被测历史提交 `9dc8889` 中，开启 `pg_yaap.trace_execution_path = on` 时，原 `physical_hash_join.cpp` 会对每次 2048 行的 `HashJoin` probe 调用输出 `elog(LOG, "pg_yaap hashjoin enter ...")` 和 `payload ready`，PostgreSQL 同时会将整条 SQL `STATEMENT:` 写入 `pg.log`（该旧 GUC 现已移除，路径诊断改由标准 `DEBUG1` 控制）。
- 长时间压测中仅 `pg.log` 就膨胀到了 **3.42 GB**（162 万行 `STATEMENT`），在 24 GB 内存上抢占了 APFS 文件页缓存，把 `lineitem` 挤出缓存导致热跑回退到 20s–45s；
- 即便从空日志跑单轮 `Y_best` 审计（`final_Y_best_audit`），打开 `trace_execution_path = on` 仍使 22 条总耗时从 **`8,795.23 ms`** 直接升至 **`12,564.94 ms`**（`+3.77s`，`Q09` 从 `592ms` 涨至 `2,069ms`）。
- 因此生产与性能评测务必保持默认 **`pg_yaap.trace_execution_path = off`**（仅在审计调度路径时单独开启一轮）。

---

## 5. 全量 22 条逐查询优化前后对比（`ms`）

| Query | `Y0_baseline_clean` (`warm2`) | `Y0_baseline_clean` (`best2`) | `Y_best` (`warm1`) | `Y_best` (`warm2`) | `Y_best` (`best2`) | 最佳单轮 (`8.21s` 轮) | 提速 (`Y0_b2 / Yb_b2`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| Q01 | 509.91 | 509.91 | 526.20 | 503.28 | 503.28 | 495.82 | `1.01×` |
| Q02 | 257.94 | 257.94 | 80.32 | 74.92 | **74.92** | 68.37 | **`3.44×`** |
| Q03 | 692.69 | 692.69 | 439.07 | 397.38 | **397.38** | 397.02 | **`1.74×`** |
| Q04 | 705.53 | 633.61 | 369.71 | 324.46 | **324.46** | 319.24 | **`1.95×`** |
| Q05 | 691.99 | 587.42 | 391.82 | 366.50 | **366.50** | 363.84 | **`1.60×`** |
| Q06 | 482.97 | 482.97 | 380.47 | 343.57 | **343.57** | 330.97 | **`1.41×`** |
| Q07 | 627.36 | 627.36 | 411.87 | 369.77 | **369.77** | 359.29 | **`1.70×`** |
| Q08 | 747.48 | 577.62 | 348.71 | 303.70 | **303.70** | 292.18 | **`1.90×`** |
| Q09 | 794.51 | 794.51 | 624.59 | 592.57 | **592.57** | 590.90 | **`1.34×`** |
| Q10 | 725.61 | 693.65 | 481.93 | 463.87 | **463.87** | 427.09 | **`1.50×`** |
| Q11 | 109.25 | 109.25 | 52.26 | 50.89 | **50.89** | 47.15 | **`2.15×`** |
| Q12 | 657.38 | 657.38 | 577.37 | 568.91 | **568.91** | 534.85 | **`1.16×`** |
| Q13 | 398.55 | 374.93 | 391.46 | 400.61 | 391.46 | 391.00 | `0.96×` |
| Q14 | 523.46 | 523.46 | 337.47 | 298.62 | **298.62** | 291.91 | **`1.75×`** |
| Q15 | 489.35 | 489.35 | 311.88 | 273.22 | **273.22** | 277.13 | **`1.79×`** |
| Q16 | 206.44 | 206.44 | 198.01 | 199.33 | 198.01 | 196.03 | `1.04×` |
| Q17 | 450.91 | 450.91 | 276.44 | 223.68 | **223.68** | 230.97 | **`2.02×`** |
| Q18 | 937.61 | 879.89 | 898.58 | 1,189.72 | 898.58 | 869.40 | `0.98×` |
| Q19 | 560.06 | 560.06 | 458.20 | 431.49 | **431.49** | 447.58 | **`1.30×`** |
| Q20 | 633.97 | 633.97 | 340.04 | 408.54 | **340.04** | 293.75 | **`1.86×`** |
| Q21 | 1,668.41 | 1,618.80 | 981.75 | 868.32 | **868.32** | 861.28 | **`1.86×`** |
| Q22 | 247.24 | 177.11 | 128.80 | 141.86 | **128.80** | 122.60 | **`1.38×`** |
| **Total** | **13,118.60** | **12,539.23** | **9,006.94** | **8,795.23** | **8,412.05** | **8,208.38** | **`1.49×`** |

---

## 6. 历史被测版本参数记录（提交 `9dc8889`，Apple Silicon 10P+4E, 24 GB RAM）

> 注：以下 `SET` 语句为当时测得 `8.80 s` 的历史配置；当前版本已移除 `leader_participation`、`worker_pool_enabled`、`memory_soft_limit` 与 `trace_execution_path`，仅需设置 `pg_yaap.parallel_max_workers` 与 `pg_yaap.memory_limit`。

```text
# PostgreSQL 服务端启动参数
-c shared_preload_libraries=pg_yaap
-c shared_buffers=12GB
-c max_parallel_workers=12
-c max_worker_processes=64
-c io_method=worker
-c io_workers=3
-c io_combine_limit=1MB
-c effective_io_concurrency=128
```

```sql
-- pg_yaap 会话参数 (6 pool workers + 1 leader + 3 io_workers = 10 P-cores)
SET pg_yaap.enabled = on;
SET pg_yaap.parallel_max_workers = 7;
SET pg_yaap.leader_participation = on;
SET pg_yaap.worker_pool_enabled = on;
SET pg_yaap.memory_limit = '8GB';
SET pg_yaap.memory_soft_limit = -1;
SET pg_yaap.trace_execution_path = off;
```
