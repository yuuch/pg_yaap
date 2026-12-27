# TPC-H SF=100 阿里云 ECS（64 个来宾可见 CPU / 243 GiB RAM）四趟对比测试报告

> [English report](tpch-sf100-aliyun-ecs.md) · 返回 [Benchmark Index](README.md) · 一键复现脚本：[`scripts/bench_sf100_4pass.sh`](../../scripts/bench_sf100_4pass.sh)

本报告记录阿里云 ECS 上使用同一套镜像与 `TPC-H SF=100` 数据集的四趟测试、参数探索和 22 条查询成绩。该测试由项目自行进行，并非经过审计的 TPC 结果。计时脚本的 PASS 仅表示未报告 SQL 错误或超时，不证明结果集正确。

---

## 1. 硬件、镜像与数据集环境

### 1.1 宿主机规格（阿里云 ECS）

| 项目 | 配置详情 |
|---|---|
| **CPU** | `AMD EPYC 9T34 64-Core Processor`（来宾系统报告 2 Sockets × 32 核，`Thread(s) per core: 1`，共 **64 个来宾可见 CPU**，NUMA Node0: `0-31` / Node1: `32-63`） |
| **内存** | Linux 可见 `243 GiB`（`261,541,588,992` bytes），`Swap: 0B` |
| **磁盘** | `/dev/nvme0n1p3`（`ext4`，总容量 `492G`，导数前可用 `468G`，`SF=100` 落盘后整目录已用 `134G` / 剩余 `339G`） |
| **操作系统 & Docker** | `Alibaba Cloud Linux 4` · `Docker 24.0.9` |

### 1.2 容器镜像与组件

- **容器镜像**：
  - GHCR 多架构镜像：`ghcr.io/yuuch/pg_yaap:main`
  - 阿里云 ACR 镜像（本次实测使用 `cn-shanghai` VPC 内网地址）：`crpi-9ia94hsbbkz1szy1.cn-shanghai.personal.cr.aliyuncs.com/yaap/pg_yaap:v0.0.4`（Digest: `sha256:d385b963b384c20c824f7f931b6357595af93ff40ac4cb91586904f5172bc750`，对应仓库提交 `73fda70` / tag `v0.0.4`）
- **PostgreSQL**：`18.7`（Ubuntu 24.04 PGDG）
- **`pg_yaap`**：`pg_yaap.so` + 独立解耦 LLVM deform JIT provider `yaap_llvmjit.so`（`libLLVM.so.19.1`），`yaap_jit_available() = t`
- **DuckDB & `pg_duckdb`**：DuckDB `v2.0.1 (Cyanoptera)` + `pg_duckdb`

### 1.3 TPC-H SF=100 数据规模（纯堆表、无任何索引）

> **无索引说明**：按照 [`docker/tpch/schema.sql`](../../docker/tpch/schema.sql)，TPC-H 全部 8 张业务表均为 **PostgreSQL 原生 UTF8 堆表（Heap），不建任何主键索引、外键索引或二级索引**（仅 `VACUUM ANALYZE` 更新统计信息与可见性映射），全部扫描与连接均基于全表顺序扫描完成。

通过镜像内置 `load-tpch --sf 100` 一次性生成并导入（总耗时 `2258s`，`PGDATA` 占用约 `129.08 GiB`）：

| 表名 | 行数 | 表体积（估算/预热观察） |
|---|---:|---:|
| `lineitem` | 600,037,902 | `88 GB`（`11,552,592` blocks） |
| `orders` | 150,000,000 | `20 GB` |
| `partsupp` | 80,000,000 | `13 GB` |
| `part` | 20,000,000 | `3.2 GB` |
| `customer` | 15,000,000 | `2.8 GB` |
| `supplier` | 1,000,000 | `173 MB` |
| `nation` | 25 | `8192 bytes` |
| `region` | 5 | `8192 bytes` |

---

## 2. 测试方法与过程设计

整个压测由 [`scripts/bench_sf100_4pass.sh`](../../scripts/bench_sf100_4pass.sh) 自动串联执行：**仅导入一次数据**，四趟共用同一份宿主 `PGDATA`，但每一趟在**全新 `--rm` 容器**中独立启停 PostgreSQL。

### 2.1 插件与 Hook 严格隔离（避免 Hook 冲突）

`pg_yaap` 与 `pg_duckdb` 均通过 PostgreSQL planner/executor hook 接管执行路径。为确保任一趟完全不受另一扩展残留干扰：

1. **切换预清理（`prepare_exclusive_engine`）**：每次切引擎前，先在“另一扩展”自身 preload 环境下执行 `DROP EXTENSION IF EXISTS <other> CASCADE;`，确保对象与扩展注册彻底卸载。
2. **独占预加载**：通过 `/opt/pg_yaap/tpch/write_pg_conf.sh` 重写 `yaap.conf`，使 `shared_preload_libraries` **仅包含当前被测引擎**（`'pg_yaap'` 或 `'pg_duckdb'`）。
3. **运行时强断言**：每趟连接数据库后先校验 `SHOW shared_preload_libraries;` 与 `pg_extension`，确认对手扩展在 `pg_extension` 中的计数严格为 `0`，否则立即报错终止。

### 2.2 冷启动（Cold）控制流程

仅重启 PostgreSQL 只会清空 PG 自身的 `shared_buffers`，Linux 内核 `buff/cache` 仍会缓存此前导数或预热读进来的 129 GB 数据页。脚本在每趟 `cold_*` 启动前执行两级清缓存：

1. **干净停库**：执行 `pg_ctl -m fast -w stop`，确保无脏页或活跃进程持有映射。
2. **驱逐 `PGDATA` 页缓存**：在独立准备容器内遍历全部 `PGDATA` 文件（`1496 ~ 1511` 个文件，共 `129.08 GiB`），逐文件执行 `fsync + posix_fadvise(..., POSIX_FADV_DONTNEED)`。
3. **宿主机内核全清**：执行 `sync && echo 3 > /proc/sys/vm/drop_caches`。
4. **冷态确认与零预热**：启动前实测主机内存 `free = 241 GiB`、`buff/cache` 被压至 **`258 ~ 260 MiB`**；启动后**不调用 `pg_prewarm`**，并将 Q01 `EXPLAIN` 验证延后至 Q22 结束后再执行，尽量减少 Q01 前的数据预读；缓存清理效果取决于宿主机权限。

### 2.3 全库预热（Warm）流程

在 `warm_yaap` 与 `warm_duckdb` 轮次中，启动 PG 后对上述 **8 张 TPC-H 业务表全部执行 `pg_prewarm(tbl, 'buffer', 'main')`** 装入 `shared_buffers = 136GB`（`136GB > 127.2 GiB` 表总大小；未记录逐页驻留率验证），并提前执行 Q01 `EXPLAIN` 验证走对计划：
- `warm_yaap`：`Planner: YAAP optimizer` · `Deform Method: LLVM JIT` · `JIT Provider: yaap_llvmjit`
- `warm_duckdb`：先 `SET duckdb.force_execution = false;` 完成 `pg_prewarm`（其中 `lineitem` 88 GB 预热耗时约 `47.3s ~ 48.9s`），再切回 `SET duckdb.force_execution = true;` 验证 `Custom Scan (DuckDBScan)` + `Pgduckdb Postgres Scan`。

---

## 3. `pg_duckdb` 选定参数探索过程

### 3.1 问题发现（`180s` 超时与冷云盘带宽）

初始按通用保守参数（`180s` 超时、`DUCKDB_THREADS=48` / `scan_workers=16` / `scan_threads=12`）起跑时发现两个问题：
1. 在这台 ECS 上，**`cold_yaap` Q01 耗时 `243.09 s`**（冷盘读取 88 GB `lineitem` 吞吐约 `~362 MB/s`），因此原 `DUCKDB_TIMEOUT=180s` 对冷启动测试可能不足。
2. `pg_duckdb` 启用多维并发参数（`duckdb.threads`、`duckdb.max_workers_per_postgres_scan`、`duckdb.threads_for_postgres_scan`），不同 CPU 架构下需重新摸索选定。

### 3.2 `log_pg_explain` 瓶颈剖析

在预热好的容器中开启 `SET duckdb.log_pg_explain = on;` 与 `EXPLAIN ANALYZE` 观察 Q01（`threads=60, scan_workers=16, scan_threads=16`，执行 `46.57s`）：
- 底层 PG 侧开启了 **`16 PARALLEL WORKER(S)`** 执行 `Parallel Seq Scan on lineitem`；
- DuckDB 算子累计线程时间中：**`Table Scan (lineitem, 591,599,349 rows)` 占 `707.19s`**，`Hash Group By` 占 `24.21s`，两层 `Projection` 合计 `11.48s`。这些是累计线程时间而非查询墙钟时间。扫描路径、tuple 转换、同步、执行计划和并行效率可能都有影响，需要进一步剖析才能判断各自的贡献。

### 3.3 Q01 参数扫档实验（`lineitem` 已 `pg_prewarm` 进 `136GB shared_buffers`）

在保持 `shared_buffers=136GB`、`io_method=sync`、`duckdb.max_memory=49152`（48 GiB）下对 Q01 做系统性扫档：

**主扫档（13 组连续对比）：**

| 排名 | `duckdb.threads` | `max_workers_per_postgres_scan` | `threads_for_postgres_scan` | Q01 耗时 | 现象说明 |
|---:|---:|---:|---:|---:|---|
| **#1（选定）** | **64** | **16** | **16** | **`45.82 s`** *(第二轮预热后复测曾达 `40.91 s`)* | 本次 Q01 扫描中最快 |
| #2 | 64 | 48 | 16 | `47.85 s` | 增大 PG scan worker 无额外收益 |
| #3 | 64 | 8 | 16 | `48.11 s` | Q01 测量值 |
| #4 | 64 | 32 | 16 | `49.05 s` | — |
| #5 | 32 | 16 | 16 | `49.48 s` | DuckDB 计算线程减半略慢 |
| #6 | 64 | 64 | 16 | `50.76 s` | 耗时增加；原因尚未验证 |
| #7 | 64 | 16 | 8 | `51.19 s` | Q01 测量值 |
| #8 | 32 | 32 | 32 | `51.67 s` | — |
| #9 | 64 | 64 | 32 | `52.92 s` | 耗时增加；原因尚未验证 |
| #10 | 64 | 64 | 48 | `55.28 s` | 同上，继续退化 |
| #11 | 64 | 64 | 64 | `55.29 s` | 同上 |
| #12 | 64 | 16 | 4 | `65.63 s` | Q01 测量值 |
| 失败 | 64 | 0 | 16 | `Query cancelled (>180s)` | 未在 180 秒内完成 |

*(另在首轮中还验证了 `threads=48, scan_workers=16, scan_threads=12 -> 49.15 s`，以及 `threads=60, scan_workers=16` 下 `scan_threads=12/16/24/32 -> 50.22s / 48.51s / 49.13s / 51.54s`，在这些 Q01 测试中 `16 / 16` 表现较好。)*

最终将 `pg_duckdb` 选定定为 **`64 / 16 / 16`**，并将两引擎的 `statement_timeout` 统一调整为 **`300s`** 重跑 `cold_duckdb` 与 `warm_duckdb`。

---

## 4. 最终选定配置汇总

| 配置项 | `pg_yaap`（Cold & Warm） | `pg_duckdb`（Cold & Warm） |
|---|---|---|
| **`shared_buffers`** | `136GB` | `136GB` |
| **`io_method`** | `sync` | `sync` |
| **`--shm-size`** | `96g` | `96g` |
| **`shared_preload_libraries`** | `'pg_yaap'` *(排他)* | `'pg_duckdb'` *(排他)* |
| **执行线程 / Workers** | `pg_yaap.parallel_max_workers = 56`<br>`pg_yaap.leader_participation = on` *(注：`v0.0.4` 历史参数，后续版本已移除)* | `duckdb.threads = 64`<br>`duckdb.max_workers_per_postgres_scan = 16`<br>`duckdb.threads_for_postgres_scan = 16` |
| **工作内存上限** | `pg_yaap.memory_limit = '64GB'` | `duckdb.max_memory = 49152` *(48 GiB)* |
| **执行开关 / JIT** | `pg_yaap.enabled = on` · `pg_yaap.jit = 'auto'` | `duckdb.force_execution = true` |
| **`statement_timeout`** | `300s` | `300s` |

---

## 5. 最终四趟全量成绩（TPC-H SF=100，单位：`ms`）

四趟均在 `300s` 超时上限内 **`22 / 22` 全部通过（0 超时、0 报错）**：

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../imgs/tpch_sf100_ecs_dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../../imgs/tpch_sf100_ecs_light.svg" />
    <img src="../../imgs/tpch_sf100_ecs_light.svg" width="760" alt="TPC-H SF=100 阿里云 ECS 64核 EPYC 22条查询四趟耗时柱状图（Warm: 50.80s vs 806.50s 15.88×；Cold: 414.91s vs 1072.03s 2.58×）" />
  </picture>
</p>

| Query | `cold_yaap` (ms) | `warm_yaap` (ms) | `cold_duckdb` (ms) | `warm_duckdb` (ms) | Cold 加速比 (`D/Y`) | Warm 加速比 (`D/Y`) |
|---|---:|---:|---:|---:|---:|---:|
| Q01 | 243,093.44 | 1,811.46 | 243,315.67 | 49,140.46 | 1.00× | 27.13× |
| Q02 | 46,341.11 | 640.77 | 51,470.51 | 12,800.07 | 1.11× | 19.98× |
| Q03 | 66,963.01 | 2,982.82 | 90,538.24 | 31,888.53 | 1.35× | 10.69× |
| Q04 | 2,993.00 | 2,075.93 | 37,541.40 | 41,187.29 | 12.54× | 19.84× |
| Q05 | 3,184.84 | 2,218.84 | 52,586.43 | 53,876.67 | 16.51× | 24.28× |
| Q06 | 1,835.07 | 1,015.99 | 5,126.38 | 4,053.60 | 2.79× | 3.99× |
| Q07 | 3,324.57 | 2,342.74 | 24,664.41 | 28,774.90 | 7.42× | 12.28× |
| Q08 | 2,769.79 | 1,843.88 | 55,623.58 | 60,983.24 | 20.08× | 33.07× |
| Q09 | 4,943.53 | 4,484.73 | 63,805.51 | 71,959.36 | 12.91× | 16.05× |
| Q10 | 3,834.62 | 2,781.48 | 14,647.72 | 15,460.20 | 3.82× | 5.56× |
| Q11 | 744.73 | 731.98 | 12,398.97 | 12,276.46 | 16.65× | 16.77× |
| Q12 | 2,673.72 | 2,165.26 | 16,660.69 | 16,120.06 | 6.23× | 7.44× |
| Q13 | 4,942.21 | 5,334.25 | 11,513.28 | 11,811.16 | 2.33× | 2.21× |
| Q14 | 2,426.19 | 1,541.71 | 6,098.33 | 5,022.51 | 2.51× | 3.26× |
| Q15 | 2,350.83 | 1,724.25 | 8,272.67 | 6,372.15 | 3.52× | 3.70× |
| Q16 | 1,969.12 | 1,960.87 | 6,306.13 | 6,495.67 | 3.20× | 3.31× |
| Q17 | 1,831.49 | 875.24 | 98,106.36 | 99,281.89 | 53.57× | **113.43×** |
| Q18 | 5,566.54 | 5,233.42 | 104,055.36 | 106,288.86 | 18.69× | 20.31× |
| Q19 | 2,240.71 | 1,608.36 | 7,537.78 | 7,928.83 | 3.36× | 4.93× |
| Q20 | 2,586.73 | 1,585.33 | 12,184.78 | 12,184.67 | 4.71× | 7.69× |
| Q21 | 7,434.25 | 5,035.11 | 136,926.77 | 139,367.65 | 18.42× | 27.68× |
| Q22 | 856.33 | 802.75 | 12,644.30 | 13,229.32 | 14.77× | 16.48× |
| **PASS** | **22 / 22** | **22 / 22** | **22 / 22** | **22 / 22** | — | — |
| **TOTAL** | **414.91 s** | **50.80 s** | **1,072.03 s** | **806.50 s** | **2.58×** *(几何均值 **6.10×**)* | **15.88×** *(几何均值 **11.40×**)* |

### 关键结论

1. **全预热（Warm）对比**：`pg_yaap` 跑完 22 条总计仅 **`50.80 s`**，相比选定配置下的 `pg_duckdb`（`806.50 s`）**端到端总耗时快 `15.88×`**（单条几何平均快 **`11.40×`**）。其中多表关联/子查询优势极为显著：**Q17（`113.43×`）**、**Q08（`33.07×`）**、**Q21（`27.68×`）**、**Q01（`27.13×`）**、**Q05（`24.28×`）**。
2. **冷启动（Cold）特征**：
   - 前 3 条查询（Q01–Q03）把 `lineitem` / `partsupp` / `orders` 共 ~121 GB 主表首次从云盘拉入内存，`pg_yaap` 前 3 条耗费 `356.40 s`（占整轮 `414.91 s` 的 **`85.9%`**）；Q01 两者耗时接近，与共享存储 I/O 瓶颈的可能性一致，耗时几乎打平（`243.09 s` vs `243.32 s`）。
   - 从 **Q04–Q22** 起数据逐渐在缓冲中命中，`pg_yaap` 仅需 **`58.51 s`**，而 `pg_duckdb` 仍需 **`686.70 s`**（慢 **`11.74×`**）。
3. **扫描路径观察**：Q01 的 profile 显示 PostgreSQL 扫描路径累计算子时间较高。扫描集成、tuple 转换、同步、执行计划和并行效率均可能有影响，仍需进一步剖析；尤其不能仅据此推断 Q17 的差异原因。

---

## 6. 复现方式

> **警告**：只在专用测试机和隔离的 PostgreSQL 数据目录上运行。脚本会重启 PostgreSQL、通过 `DROP EXTENSION ... CASCADE` 改变扩展状态、清除宿主机文件系统缓存、初始化或导入数据并清空临时目录；部分容器使用 `seccomp=unconfined`。切勿指向生产数据目录或共享生产服务器。冷缓存操作需要宿主机权限；无权限时应报告实际清理方式。

实测使用的 ACR 镜像 digest 记录于上文；未验证其公开可获取性，也未证明它与 GHCR 镜像一致。以下 `main` 是可变开发版本，不是原始二进制的固定引用。完整结果集差分校验未由本次计时脚本建立。

[`scripts/bench_sf100_4pass.sh`](../../scripts/bench_sf100_4pass.sh) 已内置上述全部选定配置为默认值，可在专用 Linux x86_64 + Docker 测试机上按下述方式运行。参考环境为 64 个来宾可见 CPU 和 256 GiB 级内存；导入有额外临时空间开销，脚本在可用空间低于 280 GiB 时提示警告。运行过程可复现，历史镜像的公开可访问性及与 GHCR 镜像的一致性尚未核实，故不能保证复现原始二进制或成绩：

```bash
IMAGE=ghcr.io/yuuch/pg_yaap:main BASE_DIR="$PWD/yaap_sf100_bench" ./scripts/bench_sf100_4pass.sh
```

完整显式参数等价于：

```bash
IMAGE=ghcr.io/yuuch/pg_yaap:main \
BASE_DIR=/root/yaap_sf100_bench \
PG_SHARED_BUFFERS=136GB \
SHM_SIZE=96g \
PG_MAX_WORKER_PROCESSES=128 \
PG_MAX_PARALLEL_WORKERS=96 \
PG_IO_METHOD=sync \
YAAP_WORKERS=56 \
YAAP_MEMORY_LIMIT=64GB \
YAAP_JIT=auto \
YAAP_TIMEOUT=300s \
DUCKDB_THREADS=64 \
DUCKDB_SCAN_WORKERS=16 \
DUCKDB_SCAN_THREADS=16 \
DUCKDB_MEMORY_MB=49152 \
DUCKDB_TIMEOUT=300s \
./scripts/bench_sf100_4pass.sh
```

*(国内阿里云环境可将 `IMAGE` 替换为 `crpi-9ia94hsbbkz1szy1.cn-shanghai.personal.cr.aliyuncs.com/yaap/pg_yaap:v0.0.4` 或对应同地域 VPC 内网地址；若数据集已提前导入完毕，追加 `SKIP_LOAD=1` 即可跳过导数阶段。)*
