# `pg_duckdb` TPC-H SF10 (PostgreSQL 18.3 Heap) 系统调优记录

本文档记录 `pg_duckdb v1.2.2`（内置 DuckDB `v2.0.1`）在 Apple Silicon 平台上的 PostgreSQL 18.3 原生 Heap 表（TPC-H SF10）系统参数调优过程、敏感度测试数据、最终推荐配置与源码级瓶颈分析。

---

## 1. 测试环境与基线约束

| 维度 | 配置 |
|---|---|
| **主机与架构** | MacBook Pro (`Mac16,8`)，Apple M4 Pro（**14 核 = 10 P-core + 4 E-core**），**24 GB** 统一内存 |
| **PostgreSQL** | `18.3`（Meson `-Dbuildtype=release -Dllvm=enabled`），端口 `55443` 独立 APFS CoW 克隆实例 |
| **扩展版本** | `pg_duckdb v1.2.2`（DuckDB `v2.0.1`），通过 `shared_preload_libraries = pg_duckdb` 加载 |
| **数据集** | `tpch`（SF10 UTF-8 PostgreSQL Heap，约 `13 GB`，`lineitem` 约 `59,986,052` 行，无二级索引，已 `ANALYZE`） |
| **正确性与执行路径校验** | 全量 22 条全部走 `Custom Scan (DuckDBScan)`；逐行/高精度校验 `22/22` 匹配参考输出；所有测试期间 `Swapins = 0` / `Swapouts = 0`、`pg.log` 零错误 |
| **完整原始数据** | [`/Users/chenyunwen/proj/postgres/bench-instance/results/pg_duckdb_sf10_tuning_summary.json`](/Users/chenyunwen/proj/postgres/bench-instance/results/pg_duckdb_sf10_tuning_summary.json) |

### 分层调优口径

1. **Tier 1（同 PG 服务端基线）**：固定与 [`benchmark.md`](benchmark.md) / `pg_yaap` 一致的 PG 服务端参数：`shared_buffers=4GB, max_parallel_workers=12, max_worker_processes=64, io_method=worker, io_workers=32, effective_io_concurrency=64, io_combine_limit=128kB`，仅调优 `duckdb.*` GUC、DuckDB 内部参数与会话级 PG GUC。
2. **Tier 2（全栈 PG + DuckDB 极限）**：放开 PG 服务端进程池、I/O 模式与 `shared_buffers` 配比，测出本机上限。

---

## 2. 全量 22 查询端到端汇总

| 配置 | PG 服务端参数 | `pg_duckdb` & DuckDB 参数 | `cold/p0` (`ms`) | `warm1` (`ms`) | `warm2` (`ms`) | `best2` (`ms`) | 持久单会话 (`ms`) | 相对 `B0` 提速 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **`B0_default`** | Tier 1 (`4GB\|12w\|worker\|32\|128kB`) | `max_memory=4096, threads=-1, w=2, t=2` | — | 72,153.16 | **72,286.32** | **71,079.12** | — | `1.00×` |
| **`B1_doc`** | Tier 1 (`4GB\|12w\|worker\|32\|128kB`) | `max_memory=8192, threads=-1, w=8, t=2` | — | 64,878.63 | **64,368.00** | **63,634.53** | — | `1.12×` |
| **`T1_best`** | Tier 1 (`4GB\|12w\|worker\|32\|128kB`) | `max_memory=8192, threads=10, w=6, t=2` + `preserve_insertion_order=false` + `scheduler_process_partial=true` | 62,893.89 | 62,935.52 | **62,162.09** | **61,933.38** | 62,293.64 | `1.16×` |
| **`T2_ceiling`** | Tier 2 (`512MB\|32w\|sync\|128kB`) | `max_memory=12288, threads=10, w=14, t=2` + `preserve_insertion_order=false` + `scheduler_process_partial=true` | 58,895.71 | 58,228.32 | **58,471.91** | **57,797.09** | **57,531.18** | `1.24×` |
| **`T2_ceiling` (清闲复测)** | Tier 2 (`512MB\|32w\|sync\|128kB`) | 同 `T2_ceiling`（主机 `load=1.60` 复测） | 60,625.54 | **58,325.11** | 61,335.98 | **58,261.47** | 61,894.07 | `1.22×` |
| **`pg_yaap 9dc8889` 参考** | Tier 1 (`4GB\|12w\|worker\|32\|128kB`) | `12w, 8GB, worker_pool=on` | 23,133.47 | 14,370.38 | **13,825.53** | **13,321.94** | — | 领先 `T2` **`4.23×`–`4.34×`** |

> 缩写：`w` = `duckdb.max_workers_per_postgres_scan`，`t` = `duckdb.threads_for_postgres_scan`。`best2` 为最后两轮温跑逐条取最小值之和。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../imgs/pg_duckdb_sf10_tuning_dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../imgs/pg_duckdb_sf10_tuning_light.svg" />
    <img src="../imgs/pg_duckdb_sf10_tuning_light.svg" width="760" alt="pg_duckdb TPC-H SF10 tuning progression, parameter sensitivity curves, and per-query breakdown" />
  </picture>
</p>

---

## 3. 参数微调敏感度实验（7 查询代表子集）

代表子集：`Q1, Q3, Q9, Q12, Q17, Q18, Q21`（约占 SF10 全量耗时的 60%，覆盖单表大扫描、多表 Hash Join、高选择率过滤、相关子查询与 3 次 `lineitem` 自连接）。每组跑 2 轮取 `pass1` 与 `best2`。

### 3.1 `duckdb.threads_for_postgres_scan`（最陡峭的唯一甜点）

固定 `max_memory=8192, threads=-1, w=4`：

| `threads_for_postgres_scan` | `pass0` (`ms`) | `pass1` (`ms`) | `best2` (`ms`) | 关键单查询现象 |
|---:|---:|---:|---:|---|
| `1` | 59,708.65 | 59,671.36 | **59,561.96** | `Q1=12.3s`, `Q21=11.9s`（走单线程 `ScanSingleTuple`，在全局锁内逐行转换） |
| **`2`** | 42,038.11 | 40,154.77 | **40,147.17** | **全局最优点**（前一批同配 `w=4, t=2` 为 `38,242.14 ms`） |
| `3` | 42,903.54 | 43,908.86 | 42,638.27 | `Q1` 降至 `4.82s`，但 `Q3/Q17/Q21` 因锁争用明显倒退 |
| `4` | 50,998.63 | 50,607.66 | 50,067.33 | `Q21` 涨至 `13.52s`，`Q18` 涨至 `9.96s` |
| `6` | 59,862.54 | 59,833.32 | 59,288.23 | `Q21` 涨至 `16.08s` |
| `8` | 60,903.72 | 60,703.21 | 60,305.33 | 锁争用严重饱和（即使 `w=8, t=4` 也仍为 `48,201.86 ms`） |

### 3.2 `duckdb.max_workers_per_postgres_scan`（与 PG 进程池的联动）

对比 Tier 1（`max_parallel_workers=12`, 默认 DuckDB 参数）与 Tier 2（`max_parallel_workers=32`, 已加 `ord+sched`）：

| `w` | Tier 1 (`mpw=12`) `pass1` / `best2` (`ms`) | Tier 2 (`mpw=32, ord+sched`) `pass1` / `best2` (`ms`) | 典型特征 |
|---:|---|---|---|
| `0` | 76,724.52 / 76,427.58 | — | PG 单进程扫描，`Q1=13.3s`, `Q21=16.4s` |
| `2` | 42,765.83 / 42,209.96 | — | 默认值，`Q12=2.62s` 明显偏慢 |
| `4` | **38,721.52 / 38,242.14** | 37,945.71 / 37,324.65 | `mpw=12` 下最稳（多表并发不饿死大表） |
| `6` | 39,900.14 / 38,626.78 | — | `Q12` 降至 `1.63s`，兼顾多表并发 |
| `8` | 41,577.86 / 39,766.70 | 37,687.26 / 37,404.47 | `mpw=12` 下 `Q18` 波动加大（`7.2~8.2s`） |
| `10` | 38,996.36 / 38,333.50 | 38,683.91 / 37,835.69 | `Q12` 压到 `1.50~1.55s` |
| `12` | 40,814.35 / 39,938.84 | 37,675.56 / 37,635.86 | `mpw=12` 时 `Q18` 涨至 `9.11s`（总池满额抢占） |
| **`14`** | — | **37,455.69 / 37,266.87** | `mpw=32` 解锁后最稳（两轮仅差 `2.8ms`） |

### 3.3 `duckdb.threads`（M4 Pro 10 P-core vs 14 核）

固定 `max_memory=8192, w=4, t=2`：

| `duckdb.threads` | `pass0` (`ms`) | `pass1` (`ms`) | `best2` (`ms`) | 说明 |
|---:|---:|---:|---:|---|
| `4` | 39,638.67 | 39,349.18 | 38,423.78 | 消费端略慢但竞争极低 |
| `6` | 39,985.65 | 40,246.74 | 39,245.94 | — |
| `8` | 40,505.02 | 41,098.75 | 40,192.38 | — |
| **`10`** | 39,318.25 | **38,712.10** | **38,165.07** | **对齐 10 颗 P-core，两轮均稳且快** |
| `12` | 37,902.22 | 42,010.85 | 37,902.22 | 触发内存压缩抖动（`comp=+101,787` 页） |
| `-1` (14 核) | 40,201.47 | 40,066.71 | 39,501.56 | 纳入 4 颗 E-core 拖慢并行同步栅栏 |

### 3.4 DuckDB 内存、内部参数与会话 PG GUC

| 实验分组 | 设置 | `pass0` / `pass1` (`ms`) | `best2` (`ms`) | 结论 |
|---|---|---|---:|---|
| `max_memory` (`th=12, w=4, t=2`) | `4096 MB` | 39,502.18 / 39,686.50 | 39,428.01 | 相比 `8192 MB` 略慢 |
| `max_memory` (`th=12, w=4, t=2`) | `12288 MB` | 39,716.81 / 39,254.97 | 38,665.36 | `8GB` 已足够 SF10 无溢出 |
| `max_memory` (`th=12, w=4, t=2`) | `16384 MB` | 39,928.85 / 39,741.37 | 39,235.32 | 挤压 OS 缓存，无额外收益 |
| 基准对照 (`th=10, w=4, t=2`) | 无 `raw_query` | 40,960.39 / 40,244.32 | 40,161.85 | 对照组 |
| **`preserve_insertion_order`** | `SET preserve_insertion_order=false` | 39,225.76 / 39,668.06 | **38,836.55** | 省去无 `ORDER BY` 算子保序栅栏 |
| **Allocator 后台回收** | `allocator_background_threads=true; flush=512MB; bulk=1GB` | 40,427.72 / 39,199.47 | 39,041.83 | 叠加到 `ord+sched` 后与无它持平（`37.30s` vs `37.29s`） |
| **`scheduler_process_partial`** | **`SET scheduler_process_partial=true`** | 38,043.83 / 38,167.74 | **38,009.02** | **显著降低 `Q18/Q21` 调度饥饿与抖动** |
| **组合 (`T1_w4_ord_sched`)** | `ord=false + sched_partial=true` (`w=4`) | 38,071.71 / **37,286.02** | **37,286.02** | `w=6` 为 `37,364.60`（且 `Q12` 快 `~250ms`） |
| PG `jit=off` | `SET jit=off` | 39,482.62 / 40,955.41 | 39,482.62 | **负向**：`Q12` PG 侧过滤略变慢 |
| PG `work_mem=256MB` | `SET work_mem='256MB'` | 40,481.41 / 40,192.95 | 39,179.08 | 扫表几乎不依赖 PG 侧排序/哈希内存 |

### 3.5 Tier 2 PG 服务端参数（I/O 模式与 `shared_buffers` 配比）

在 `max_parallel_workers=32, max_worker_processes=96, threads=10, t=2, ord=false, sched_partial=true` 下测试服务端组合：

| 服务端配置 | `w` / `mem` | `last` (`ms`) | `best2` (`ms`) | `vm_stat` 压缩页增量 | 结论 |
|---|---|---:|---:|---:|---|
| `4GB \| worker \| 32 \| 128kB` | `14` / `8192` | 37,455.69 | 37,266.87 | +3,884 | 基线 `worker` 异步 I/O |
| `4GB \| worker \| 8 \| 1MB` | `14` / `8192` | 38,005.71 | 38,004.15 | +4,709 | 减少 `io_workers` 反而变慢 |
| `4GB \| worker \| 32 \| 1MB` | `14` / `8192` | 37,964.94 | 37,771.64 | +31,571 | `io_combine_limit=1MB` 无收益 |
| **`4GB \| sync \| 128kB`** | `14` / `8192` | **35,983.39** | **35,527.43** | -4,476 | **热页下 `io_method=sync` 省去 worker IPC，直降 `1.74s`** |
| `4GB \| sync \| 1MB` | `14` / `8192` | 35,800.04 | 35,723.53 | +3,385 | `128kB` 略优 |
| `14GB \| sync \| 128kB` | `14` / `4096` | 36,839.34 | 35,754.97 | **+76,267** | 24GB 内存触发严重页压缩，反慢 |
| `8GB \| sync \| 128kB` | `14` / `6144` | 35,223.01 | 35,141.35 | **+96,848** | 同理存在内存压缩开销 |
| `1GB \| sync \| 128kB` | `14` / `12288` | 35,116.07 | 34,865.66 | -2,443 | 减少双缓存，释放 OS 页缓存与 DuckDB 内存 |
| **`512MB \| sync \| 128kB`** | **`14` / `12288`** | **34,445.78** | **34,269.70** | **-586** | **全量最佳配比（零压力）** |

---

## 4. 全量 22 条逐查询耗时明细（`ms`）

| Query | `B0_default` (`warm2`) | `B1_doc` (`warm2`) | `T1_best` (`warm2`) | `T2_ceiling` (`warm2`) | `T2` 复测 (`warm1`) | `T2` 复测 (`best2`) |
|---:|---:|---:|---:|---:|---:|---:|
| Q01 | 6,023.64 | 5,929.29 | 5,797.48 | 5,937.15 | 5,857.25 | 5,850.60 |
| Q02 | 1,123.38 | 1,178.17 | 1,164.45 | 1,190.97 | 1,191.26 | 1,180.39 |
| Q03 | 2,971.79 | 2,747.22 | 2,696.11 | 2,670.21 | 2,448.15 | 2,448.15 |
| Q04 | 3,029.05 | 2,883.84 | 2,849.51 | 2,668.23 | 2,688.70 | 2,652.16 |
| Q05 | 4,477.66 | 4,194.23 | 4,126.95 | 4,093.57 | 4,020.03 | 4,020.03 |
| Q06 | 1,863.38 | 730.36 | 865.69 | 523.09 | 510.46 | 510.46 |
| Q07 | 2,836.69 | 2,497.01 | 2,204.68 | 2,165.08 | 2,108.51 | 2,108.51 |
| Q08 | 4,694.97 | 4,390.31 | 4,354.02 | 4,257.57 | 4,230.56 | 4,230.56 |
| Q09 | 5,588.85 | 5,717.50 | 5,522.99 | 5,500.14 | 5,468.72 | 5,468.72 |
| Q10 | 2,376.16 | 1,755.18 | 1,752.04 | 1,573.82 | 1,531.22 | 1,531.22 |
| Q11 | 953.97 | 1,049.04 | 974.23 | 976.47 | 965.00 | 965.00 |
| Q12 | 2,436.86 | 1,525.32 | 1,661.12 | 1,305.38 | 1,349.96 | 1,349.96 |
| Q13 | 1,369.02 | 854.25 | 865.27 | 850.06 | 855.47 | 855.47 |
| Q14 | 1,453.55 | 820.86 | 871.38 | 597.00 | 589.14 | 589.14 |
| Q15 | 2,618.62 | 1,558.03 | 1,371.76 | 867.41 | 850.18 | 850.18 |
| Q16 | 508.58 | 456.30 | 453.26 | 460.95 | 418.05 | 418.05 |
| Q17 | 6,588.66 | 6,713.33 | 6,570.77 | 6,242.09 | 6,142.36 | 6,142.36 |
| Q18 | 7,434.92 | 7,230.15 | 6,921.81 | 6,381.68 | 6,598.73 | 6,598.73 |
| Q19 | 2,783.09 | 1,089.56 | 1,107.89 | 958.75 | 967.65 | 967.65 |
| Q20 | 2,133.31 | 1,213.41 | 1,233.05 | 1,113.23 | 1,148.39 | 1,138.80 |
| Q21 | 8,188.78 | 9,019.08 | 7,964.34 | 7,385.06 | 7,617.56 | 7,617.56 |
| Q22 | 831.38 | 815.56 | 833.27 | 753.97 | 767.76 | 767.76 |
| **Total** | **72,286.32** | **64,368.00** | **62,162.09** | **58,471.91** | **58,325.11** | **58,261.47** |

---

## 5. 架构级天花板根因分析

1. **`GlobalProcessLock` + `LOCAL_STATE_SLOT_BATCH_SIZE = 32` 锁总线（[postgres_scan.cpp](file:///Users/chenyunwen/proj/pg_duckdb/src/scan/postgres_scan.cpp#L591-L631)）**
   - 当 `threads_for_postgres_scan > 1` 时，每个消费线程每读 `32` 个 `MinimalTuple` 就必须获取进程全局 `std::recursive_mutex`（`GlobalProcessLock`），经 `shm_mq` 读取并 `memcpy` 到局部缓冲，然后再解锁转成 DuckDB `DataChunk`。因此只要 `t >= 3`，多表并发扫描（`Q17/Q18/Q21`）会因频繁跨表跨线程抢同一把全局锁而剧烈退化；而 `t=1` 又会触发 `ScanSingleTuple`，把整块 2048 行的 `SlotGetAllAttrs` 与类型转换都压在锁内单线程跑完，同样慢到 `~60s`。
2. **PG `ParallelWorkerNumber` 总池抢占（[postgres_table_reader.cpp](file:///Users/chenyunwen/proj/pg_duckdb/src/scan/postgres_table_reader.cpp#L207-L219)）**
   - 每个 `Pgduckdb Postgres Scan` 都会为自己起一个独立 PG 执行器与 `min(duckdb_max_workers_per_postgres_scan, max_parallel_workers)` 个并行 worker。开启 `duckdb.log_pg_explain = on` 实测 Q18 可见：`customer` 先拿走 `8` 个 worker，在 `max_parallel_workers=12` 下直接导致随后的 6000 万行 `lineitem` 扫描只分到 `4` 个 worker。只有把 PG `max_parallel_workers` 提至 `32`，高 scan worker 并发才能真正生效。
3. **`io_method=sync` 与小 `shared_buffers` 在 `pg_duckdb` 上的反向收益**
   - 由于 `pg_duckdb` 的扫描热路径瓶颈主要在并行 PG worker -> `shm_mq` 跨进程传最小元组与锁转换，在数据集完全进 OS Page Cache 后，PG 18 的 `io_method=worker` 反而给每次 read batch 增加了与 `io_worker` 进程的 IPC 往返（不如 `sync` 直接 `pread` 快）；同时把 `shared_buffers` 从 `4GB~14GB` 降到 `512MB`，可避免 PG Buffer Pool 与 OS Page Cache + DuckDB 内存池争抢 24 GB 物理内存而触发 macOS 页面压缩。

---

## 6. 推荐复现配置

> **顺序要求（[pgduckdb_guc.cpp](file:///Users/chenyunwen/proj/pg_duckdb/src/pgduckdb_guc.cpp#L35-L42)）**：所有 `duckdb.max_memory` / `duckdb.threads` 等带有 `GucCheckDuckDBNotInitdHook` 的 PG GUC **必须在触发 `DuckDBManager::Initialize()` 之前（即在调用任何 `duckdb.raw_query()` 或 DuckDB 查询之前）完成 `SET`**。

```sql
-- 1. PG 服务端启动参数 (Tier 2 Ceiling)
-- -c shared_preload_libraries=pg_duckdb -c shared_buffers=512MB
-- -c max_parallel_workers=32 -c max_parallel_workers_per_gather=32 -c max_worker_processes=96
-- -c io_method=sync -c effective_io_concurrency=64 -c io_combine_limit=128kB

-- 2. 会话前置参数 (必须在初始化 DuckDB 前设置)
SET duckdb.force_execution = true;
SET duckdb.max_memory = 12288;
SET duckdb.threads = 10;
SET duckdb.max_workers_per_postgres_scan = 14;
SET duckdb.threads_for_postgres_scan = 2;

-- 3. DuckDB 引擎内部调优参数 (在此处自动初始化 DuckDB)
SELECT duckdb.raw_query('SET preserve_insertion_order=false');
SELECT duckdb.raw_query('SET scheduler_process_partial=true');
```
