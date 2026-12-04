# pg_yaap

<p align="center">
  <img src="imgs/logo.png" alt="pg_yaap logo" width="380"/>
</p>

<p align="center">
  <strong>Modern OLAP. Native PostgreSQL Storage.</strong><br/>
  一个基于 PostgreSQL 原生存储构建的扩展：自带查询优化器与向量化执行引擎，专注分析型工作负载。
</p>

<p align="center">
  <a href="https://github.com/yuuch/pg_yaap/actions/workflows/pg_yaap-ci.yml"><img src="https://github.com/yuuch/pg_yaap/actions/workflows/pg_yaap-ci.yml/badge.svg" alt="CI"/></a>
  <img src="https://img.shields.io/badge/PostgreSQL-18.3-336791" alt="PostgreSQL 18.3"/>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue" alt="License Apache-2.0"/></a>
  <img src="https://img.shields.io/badge/Status-Experimental-orange" alt="Experimental"/>
</p>

<p align="center">
  <a href="README.md">English</a> ·
  <a href="#概览">概览</a> ·
  <a href="#核心特性">核心特性</a> ·
  <a href="#系统架构">系统架构</a> ·
  <a href="#基准测试">基准测试</a> ·
  <a href="#execution-in-action">运行追踪</a> ·
  <a href="#构建与快速开始">快速开始</a> ·
  <a href="#状态与限制">状态与限制</a> ·
  <a href="#文档导航">文档导航</a>
</p>

<p align="center">
  <picture>
    <source
      media="(prefers-color-scheme: dark)"
      srcset="imgs/benchmark_snapshot_dark.svg"
    />
    <source
      media="(prefers-color-scheme: light)"
      srcset="imgs/benchmark_snapshot_light.svg"
    />
    <img
      src="imgs/benchmark_snapshot_light.svg"
      width="760"
      alt="TPC-H SF10（Apple M4 Pro）: 8.8秒（22/22，分别调优配置）vs pg_duckdb v1.2.2 58.5秒（6.65×）；TPC-H SF100（阿里云 ECS 64核 EPYC / 243 GiB 内存）: Warm 50.8秒（22/22）vs pg_duckdb 806.5秒（15.88×；Cold: 414.9秒 vs 1,072.0秒）。TPC-DS SF10（100条共同完成语句）: 191.5秒 vs 304.6秒（1.59×；pg_yaap 全量 103/103 耗时 204.5秒）；SF100（98条共同完成语句）: 1,535.7秒 vs 2,384.4秒（1.55×；pg_yaap 全量 103/103 耗时 1,818.6秒）。"
    />
  </picture>
</p>

<p align="center">
  <sub>
    <a href="docs/benchmarks/README.md">基准方法与总览</a> ·
    <a href="docs/benchmarks/tpch-sf10.md">TPC-H SF10</a> ·
    <a href="docs/benchmarks/tpch-sf100-aliyun-ecs.md">TPC-H SF100 (ECS)</a> ·
    <a href="docs/benchmarks/tpcds-sf10.md">TPC-DS SF10</a> ·
    <a href="docs/benchmarks/tpcds-sf100.md">TPC-DS SF100</a>
  </sub>
</p>

## 概览

`pg_yaap`（Yet Another Analytical Processing system）在保持 PostgreSQL 原生存储与事务架构不变的前提下，通过hook优化器、向量化引擎及多进程 Pipeline 运行时加速分析查询，无需 Fork PostgreSQL。

PostgreSQL 保留解析、Catalog、原生堆表存储、MVCC 与客户端协议；YAAP 接管受支持分析查询的优化与执行。

## 为什么选择 pg_yaap？

直接分析 PostgreSQL 原生堆表，无需维护独立分析数据库、列存副本或 ETL 流程。YAAP 将独立优化器和向量化 Pipeline 引擎与 PostgreSQL 的多进程执行模型和共享内存基础设施结合起来。

## 构建与快速开始

### Docker 快速体验（PostgreSQL 18 + pg_yaap + pg_duckdb TPC-H）

从 GitHub Container Registry 拉取基于 Ubuntu 24.04 的多架构镜像（支持 `x86_64` 与 `aarch64`，`docker pull` 会根据宿主机架构自动选择，无需手动区分），一键生成并运行三方 TPC-H 隔离对比（原生 PG 18 -> `pg_yaap` -> `pg_duckdb`，单跑可加 `--yaap-only`）：

```bash
docker pull ghcr.io/yuuch/pg_yaap:latest
docker run --rm --shm-size=2g ghcr.io/yuuch/pg_yaap:latest tpch --sf 1
```

完整容器用法与参数说明见 [docs/docker.md](docs/docker.md)。

### 从源码构建


需要 **PostgreSQL 18.x**（已验证 `18.3`，含服务端头文件与 `pg_config`，建议 `-Dllvm=enabled`）、**C++17**、**Meson**、**Ninja** 与对应 **LLVM**：

```bash
meson setup build -Dpg_config=/path/to/pg_config -Dbuildtype=release
meson compile -C build
meson install -C build
```

离线 Linux 构建：[docs/offline-linux-build.md](docs/offline-linux-build.md)。

### 独立可运行快速开始

使用常规持久化表执行（后台并行 worker 无法访问 `TEMP TABLE` 会话缓冲区）：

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

-- 确认 Planner 已接管（rows 为优化器估算值）：
EXPLAIN
SELECT o_region, count(*) AS order_cnt, sum(o_totalprice) AS total_revenue
FROM orders_demo
WHERE o_orderdate >= date '2024-07-01'
GROUP BY o_region
ORDER BY o_region;

-- 通过 YAAP 执行；服务端 LOG 记录 "pg_yaap_path: path=pipeline detail=yaap_pipeline"：
SET pg_yaap.trace_execution_path = on;
SELECT o_region, count(*) AS order_cnt, sum(o_totalprice) AS total_revenue
FROM orders_demo
WHERE o_orderdate >= date '2024-07-01'
GROUP BY o_region
ORDER BY o_region;

-- 关闭 YAAP，切换回原生 PostgreSQL：
SET pg_yaap.enabled = off;
```

预期 `EXPLAIN` 输出（`rows` 为优化器估计行数）：

```text
 Planner: YAAP optimizer
 YAAP Physical Plan: 
 ORDER_BY [rows=4, keys=1]
 `- PROJECTION [rows=4, exprs=3]
    `- HASH_GROUP_BY [rows=4, groups=1, aggs=2]
       |- PROJECTION [rows=40000, exprs=2]
       |  `- TABLE_SCAN [rows=40000, table=orders_demo, filters=1]
```

### 常用配置

| GUC | 默认值 | 说明 |
|---|---|---|
| `pg_yaap.enabled` | `on` | 启用或关闭 YAAP |
| `pg_yaap.parallel_max_workers` | `4` | 单查询最大 worker 数 |
| `pg_yaap.worker_pool_enabled` | `on` | 复用后台 worker |
| `pg_yaap.leader_participation` | `off` | 允许 leader 参与执行 |
| `pg_yaap.memory_limit` | `256MB` | 共享算子载荷预算（`MB`，`>= 64MB`） |

完整配置见 [docs/configuration.md](docs/configuration.md)。

## 核心特性

- **独立查询优化器：** 子查询去相关、公共子计划 / CTE 复用、谓词下推与基于代价的 DP Join 重排序（[详见](docs/pipeline_runtime.md)）。
- **向量化执行：** 列式 `DataChunk` 批次、向量化表达式求值，支持零拷贝原地过滤与投影（[详见](docs/pipeline_runtime.md)）。
- **并行 Pipeline 运行时：** 基于 Event DAG 调度 `RUN / COMBINE / FINALIZE`，由 worker 与共享内存协同执行，默认启用 worker 池并支持 leader 参与（[详见](docs/pipeline_runtime.md)）。
- **优化的分析算子：** 自适应 Radix 分区 Hybrid Hash Join、Runtime Bloom Filter 与 Hash / Perfect-Hash 聚合（[详见](docs/pipeline_runtime.md)）。
- **超内存执行：** 内存感知阻塞算子、分区处理、递归再分区与磁盘落盘（[详见](docs/configuration.md)）。
- **原生堆表扫描优化：** PostgreSQL `ReadStream` 预取集成与 LLVM JIT 元组解码（[详见](docs/pipeline_runtime.md)）。
- **内置执行追踪：** 无锁采集每进程时间线并导出 Chrome Trace / Perfetto JSON（[详见](docs/execution_trace.md)）。

## 系统架构

![pg_yaap 系统架构](imgs/arch.png)

1. **查询优化：** Planner Hook 将受支持分析型 `SELECT` 路由至 YAAP 逻辑与物理优化器。
2. **Pipeline 构建：** Executor Hook 按阻塞算子将计划拆分为共享内存支撑的 Event DAG Pipeline。
3. **并行执行：** Leader 协调 worker 扫描原生堆表并推进向量化批次。
4. **结果返回：** 输出批次物化回 PostgreSQL 元组槽位并经原生协议返回。

调度细节与 worker 协同见 [docs/pipeline_runtime.md](docs/pipeline_runtime.md)。

## 基准测试

核心总览见页面顶部卡片；完整测试条件、图表与逐条明细已拆分至 [docs/benchmarks/](docs/benchmarks/README.md)：

- **TPC-H SF10 与 TPC-DS（SF10 / SF100）：** 在 **Apple M4 Pro（14 核：10 P-core + 4 E-core，24 GB 内存）** 与 PostgreSQL `18.3` `UTF8` 原生无索引堆表上完成。
  - **TPC-H SF10：** 采用 **分别调优的配置**进行对比（`pg_yaap` `12GB SB / io=3 / 7w` vs `pg_duckdb v1.2.2` `512MB SB / sync / 14w`；若固定同一套 `4GB SB / 12w` 服务端配置，结果为 `pg_yaap 13.12 s` vs `pg_duckdb 62.16 s`（**4.74×**））。SF10 数据为**热缓存（`warm2`）**结果，详见[测试方法](docs/benchmarks/tpch-sf10.md)。
  - **TPC-DS（SF10 / SF100）：** 共用**同一套 PostgreSQL 18.3 服务端配置**（`shared_buffers=4GB`、`max_parallel_workers=12`、worker AIO）。`pg_yaap.memory_limit` 限制 DSA 共享 breaker 载荷，而非进程 RSS 或 `shared_buffers`（[docs/configuration.md](docs/configuration.md)）。
- **TPC-H SF100（`~129 GiB`）：** 迁移至公开可复现的 **阿里云 ECS（`AMD EPYC 9T34` 64 物理核、`243 GiB` 内存、NVMe、PostgreSQL `18.7`、Docker 镜像 `v0.0.4`）** 运行 [`scripts/bench_sf100_4pass.sh`](scripts/bench_sf100_4pass.sh)，避免 24 GB 本机 I/O 瓶颈。全部 8 张 TPC-H 业务表均采用 **纯原生 UTF8 堆表、无任何索引（不建主键、外键或二级索引，见 [`docker/tpch/schema.sql`](docker/tpch/schema.sql)）**；两引擎严格做扩展/Hook 排他隔离（`io_method=sync`、`300s` 超时），覆盖 **真冷缓存 Cold**（`posix_fadvise` + `drop_caches` 清缓存，不做 `pg_prewarm`）与 **全预热 Warm**（8 表全部 `pg_prewarm` 进 `136GB shared_buffers`；`pg_yaap` `56 workers / 64GB`，调优 `pg_duckdb` `threads=64 / scan_workers=16 / scan_threads=16 / 48GiB`）。详见 [tpch-sf100-aliyun-ecs.md](docs/benchmarks/tpch-sf100-aliyun-ecs.md)。

| 套件 | `pg_yaap` | `pg_duckdb` | `PostgreSQL 18.3` | 详细报告与图表 |
|---|---:|---:|---:|---|
| **TPC-H SF10**（`22/22`，M4 Pro） | **8.8 s** | 58.5 s（`v1.2.2`） | 146.0 s+（`19/22`，`3×30s` 超时） | [tpch-sf10.md](docs/benchmarks/tpch-sf10.md)（**`6.65×`**；调优：[`pg_yaap`](docs/pg_yaap_tpch_sf10_tuning.md) / [`pg_duckdb`](docs/pg_duckdb_tpch_sf10_tuning.md)） |
| **TPC-H SF100**（`22/22`，ECS 64核） | **50.8 s**（Warm）/ **414.9 s**（Cold） | 806.5 s（Warm）/ 1,072.0 s（Cold） | — | [tpch-sf100-aliyun-ecs.md](docs/benchmarks/tpch-sf100-aliyun-ecs.md)（Warm **`15.88×`** / Cold **`2.58×`**；几何均值 **`11.40×`** / **`6.10×`**） |
| **TPC-DS SF10**（`103/103`，M4 Pro） | **191.5 s**（`100`） / **204.5 s**（`103`） | 304.6 s（`100`，`1` 超时 / `2` 报错） | — | [tpcds-sf10.md](docs/benchmarks/tpcds-sf10.md)（总耗时 **`1.59×`** / 几何均值 `2.21×`） |
| **TPC-DS SF100**（`103/103`，M4 Pro） | **1,535.7 s**（`98`） / **1,818.6 s**（`103`） | 2,384.4 s（`98`，`3` 超时 / `2` 报错） | — | [tpcds-sf100.md](docs/benchmarks/tpcds-sf100.md)（总耗时 **`1.55×`** / 几何均值 `1.77×`） |

## Execution in Action

基于 YAAP 内置追踪采集的 TPC-H SF10 Q18 真实执行时间线：**12 workers**、**8 条 Pipeline**、**`1.287 s` 查询耗时**、**`0` 丢事件**及 `RUN / COMBINE / FINALIZE` 阶段。

![Parallel execution trace of TPC-H SF10 Q18](imgs/execution_trace_q18.svg)

原始 Trace：[docs/tpch_sf10_q18_trace.json](docs/tpch_sf10_q18_trace.json) · 阶段拆解与使用方法：[docs/execution_trace.md](docs/execution_trace.md)

## 状态与限制

`pg_yaap` 目前为**实验阶段扩展**，不替换 PostgreSQL 存储层、不加速通用 OLTP、也不维护 PostgreSQL Fork。

- **已支持：** 原生堆表分析型 `SELECT`（`INNER`/`LEFT`/`RIGHT`/`FULL OUTER`/`SEMI`/`ANTI`/`MARK`/`SINGLE` Join、笛卡尔积、子查询去相关、CTE 复用、Hash / Perfect-Hash 聚合、`DISTINCT`、`ROLLUP`/`GROUPING SETS`、窗口函数、集合运算（`UNION`/`UNION ALL`/`INTERSECT`/`EXCEPT`）、Top-N、排序、过滤与投影）。
- **数值精度：** 扫描与表达式热路径采用定标 `int64` 编码，算术溢出时运行期自动升级为 128-bit（`__int128`），`SUM`/`AVG` 累加器固定使用 128-bit（最高支持 38 位十进制精度）；暂不支持超过 128-bit 的任意精度 `NUMERIC` 以及 `NaN`/`Infinity`。
- **执行限制：** 最终 `ORDER BY` 为单线程 `tuplesort`；`TEMP TABLE` 无法跨 worker 访问。
- **不支持：** `EXPLAIN ANALYZE`、特殊游标（`SCROLL`/`HOLD`/`BACKWARD`/`REWIND`/`MARK`）及 DML。
- **无静默回退：** 非 `SELECT`、DDL、受限游标、`pg_yaap.enabled = off` 及不支持形状在接管前交还 PostgreSQL；一旦注册计划，运行时错误直接抛出 `ereport(ERROR)`。

## 未来方向

以下为未来工作方向，不承诺交付时间：

- PostgreSQL 跨版本支持，以及 SQL 兼容性与正确性覆盖。
- Linux x86_64 和 ARM64 性能验证。
- 并发分析负载、资源管理、可观测性与稳定性。

## 测试

```bash
meson test -C build --print-errorlogs
```

Python 集成测试、环境变量与 CI 见 [docs/testing.md](docs/testing.md)。

## 文档导航

- **核心骨架：** [AGENTS.md](AGENTS.md) · [Pipeline Runtime](docs/pipeline_runtime.md)（[内部架构图](imgs/pipeline_runtime.svg)）
- **使用与验证：** [配置文档](docs/configuration.md) · [Docker 与 TPC-H](docs/docker.md) · [基准测试总览](docs/benchmarks/README.md)（[TPC-H SF10](docs/benchmarks/tpch-sf10.md) / [SF100 (ECS)](docs/benchmarks/tpch-sf100-aliyun-ecs.md) · [TPC-DS SF10](docs/benchmarks/tpcds-sf10.md) / [SF100](docs/benchmarks/tpcds-sf100.md)） · [SF10 调优：pg_yaap](docs/pg_yaap_tpch_sf10_tuning.md) / [pg_duckdb](docs/pg_duckdb_tpch_sf10_tuning.md) · [执行追踪](docs/execution_trace.md) · [测试指南](docs/testing.md) · [离线 Linux 构建](docs/offline-linux-build.md)

## 致谢与协议

感谢 **PostgreSQL** 提供 Hook 与存储/IPC 基础，感谢 **DuckDB** 在优化器与向量化执行上的设计启发。基于 **Apache License 2.0** 开源（[LICENSE](LICENSE)）。
