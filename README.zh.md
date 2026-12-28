# pg_yaap

<p align="center">
  <img src="imgs/logo.png" alt="pg_yaap logo" width="320" />
</p>

<p align="center">
  <strong>原生 PostgreSQL，极速 OLAP。</strong>
  <br />
  为 PostgreSQL 打造的独立查询优化器与多进程向量化执行引擎。
</p>

<p align="center">
  <a href="https://github.com/yuuch/pg_yaap/actions/workflows/pg_yaap-ci.yml"><img src="https://github.com/yuuch/pg_yaap/actions/workflows/pg_yaap-ci.yml/badge.svg" alt="CI" /></a>
  <img src="https://img.shields.io/badge/PostgreSQL-18.x-336791" alt="PostgreSQL 18.x" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue" alt="Apache License 2.0" /></a>
  <img src="https://img.shields.io/badge/Status-Experimental-orange" alt="Experimental" />
</p>

<p align="center">
  <a href="README.md">English</a> ·
  <a href="#概览">概览</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="#系统架构">系统架构</a> ·
  <a href="#基准测试">基准测试</a> ·
  <a href="#状态与限制">状态与限制</a> ·
  <a href="#文档导航">文档导航</a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="imgs/benchmark_snapshot_dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="imgs/benchmark_snapshot_light.svg" />
    <img src="imgs/benchmark_snapshot_light.svg" width="840" alt="TPC-H SF100：pg_yaap 完成 22 条查询，热缓存耗时 50.80 秒、冷启动耗时 414.91 秒；pg_duckdb 分别为 806.50 秒和 1072.03 秒。" />
  </picture>
</p>

<p align="center"><strong>热缓存 50.80 秒 · 15.88× 加速</strong> · <strong>冷启动 414.91 秒 · 2.58× 加速</strong></p>
<p align="center"><sub>AMD EPYC 9T34 · 64 个客户机可见 CPU · 243 GiB 内存 · PostgreSQL 18.7</sub></p>
<p align="center"><a href="docs/benchmarks/tpch-sf100-aliyun-ecs.zh.md">完整测试结果</a> · <a href="docs/benchmarks/README.md">测试方法</a> · <a href="scripts/bench_sf100_4pass.sh">复现脚本</a></p>

## 概览

pg_yaap 是基于 PostgreSQL 原生多进程架构构建的高性能 OLAP 查询引擎。

**数据不动，数据库不换，分析全面提速。**

- **无需 ETL** —— 直接分析现有 PostgreSQL 数据。
- **无需列存副本** —— 不必维护额外的分析数据副本。
- **无需修改存储** —— 保留 PostgreSQL 原生堆表。
- **无需独立分析库** —— 在 PostgreSQL 内完成分析查询。
- **无需 Fork PostgreSQL** —— 以扩展形式部署。

保留原生 PostgreSQL，赋予它现代 OLAP 能力。

## 快速开始

### 使用 Docker 体验

提供两种多架构（`amd64` / `arm64`）镜像变体：`:latest`（PostgreSQL 18、`pg_yaap`、`pg_duckdb`、`tpcgen-cli` 与 TPC-H / TPC-DS 基准脚本）和 `:slim`（纯 PostgreSQL 18 + `pg_yaap`）：

```bash
# 运行一键三引擎 TPC-H 对比（将 `tpch` 换为 `tpcds` 可运行 TPC-DS）
docker run --rm --shm-size=2g \
  ghcr.io/yuuch/pg_yaap:latest tpch --sf 1

# 或直接启动轻量级 PostgreSQL 18 + pg_yaap 服务端
docker run -d --name pg_yaap --shm-size=2g -p 5432:5432 \
  ghcr.io/yuuch/pg_yaap:slim
```

持久化数据、参数配置与更大数据集见 [Docker 指南](docs/docker.md)。`latest` 用于快速体验，不保证复现历史基准所用版本。

### 从源码构建

需要 PostgreSQL 18 开发头文件和 `pg_config`、C++20 编译器、Meson 与 Ninja。显式启用可选 JIT provider 时还需要 LLVM 开发库。

```bash
meson setup build \
  -Dpg_config="$(command -v pg_config)" \
  -Dbuildtype=release \
  -Djit=auto
meson compile -C build
meson install -C build
```

参见 [构建选项](meson_options.txt)和[离线构建指南](docs/offline-linux-build.md)。

### 执行分析查询

安装后，在当前会话中加载扩展库并启用 YAAP：

```sql
LOAD 'pg_yaap';
SET pg_yaap.enabled = on;
SET pg_yaap.parallel_max_workers = 4;
```

`LOAD` 需要相应的 PostgreSQL 权限；并行执行还需要可用的后台 worker 槽位。以下示例假定已加载 TPC-H 数据集，`lineitem` 并非 PostgreSQL 自带表：

```sql
SELECT l_returnflag,
       SUM(l_extendedprice * (1 - l_discount))
FROM lineitem
GROUP BY l_returnflag;
```

使用 `EXPLAIN` 或 `EXPLAIN ANALYZE` 检查查询是否由 YAAP 规划并查看逐算子执行统计；运行 `SET pg_yaap.enabled = off;` 可切换回原生 PostgreSQL。完整的建表、示例数据和执行路径验证见[独立示例](docs/quick-start.md)。

## 核心特性

- **独立优化器：** 逻辑与物理优化、基于代价的 Join 排序、谓词下推、子查询去相关和 CTE 复用。
- **向量化执行：** 内存中的列式批次、向量化表达式与选择向量过滤。
- **多进程 Pipeline 运行时：** 显式 Event DAG、MetaPipeline、DSM/DSA 共享状态与 PostgreSQL 并行 worker。
- **并行分析算子：** Radix 分区 Hybrid Hash Join、范围连接（Range Join）、运行时 Bloom/Min-Max/Top-N 过滤、Hash/Perfect-Hash 聚合、基于 `PrefixSort` 的并行排序（本地有序 Run + 并行 K-way Merge Path）以及流式窗口路径。
- **超内存处理：** 支持的算子可进行内存感知分区和磁盘落盘。
- **原生堆表与索引扫描：** PostgreSQL `ReadStream` 堆表扫描、B-tree 索引/位图堆扫描，以及可选 LLVM JIT 元组解码。
- **执行可观测性：** 支持 `EXPLAIN ANALYZE` 逐算子统计，以及可导出至 Chrome Trace / Perfetto 的每进程执行时间线。

## 系统架构

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="imgs/architecture_dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="imgs/architecture_light.svg" />
    <img src="imgs/architecture_light.svg" alt="YAAP 优化器和多进程执行引擎使用 PostgreSQL 原生存储基础设施" width="840" />
  </picture>
</p>

YAAP 接管符合条件的分析查询的优化与执行，通过 PostgreSQL 多进程和共享内存基础设施运行向量化 Pipeline，并通过 PostgreSQL 现有执行接口与客户端协议返回结果。实现细节见 [Pipeline Runtime](docs/pipeline_runtime.md)。

<details>
<summary><strong>查看 YAAP 多进程 Pipeline 的真实执行时间线</strong></summary>

<p>这条 TPC-H SF10 Q18 执行记录包含 12 个 worker、8 条 Pipeline 和 RUN / COMBINE / FINALIZE 阶段，查询耗时 1.287 秒。</p>

<p align="center"><img src="imgs/execution_trace_q18.svg" alt="TPC-H SF10 Q18 多进程执行时间线" width="840" /></p>

<p><a href="docs/traces/tpch_sf10_q18_trace.json">原始 Trace JSON</a> · <a href="https://ui.perfetto.dev/">Perfetto UI</a> · <a href="docs/execution_trace.md">追踪文档</a></p>

<p>如需使用 Perfetto，请先下载 JSON 再导入查看。</p>

</details>

## 基准测试

以下测试均使用 PostgreSQL 原生堆表，由项目自行执行，未经 TPC 审计。

### TPC-H SF100 — 阿里云 ECS

AMD EPYC 9T34、64 个客户机可见 CPU、243 GiB 内存、PostgreSQL 18.7。

| 缓存状态 | pg_yaap | pg_duckdb | 加速比 |
|---|---:|---:|---:|
| 热缓存 | **50.80s** | 806.50s | **15.88×** |
| 冷启动 | **414.91s** | 1072.03s | **2.58×** |

两种条件下两个引擎均完成全部 22 条查询。两者使用同一 PostgreSQL 数据集和服务端配置，分别选择引擎参数；内存限制的含义并不相同。热缓存测试显式预热全部 8 张表；冷启动在查询序列前清理缓存，后续查询可以利用之前加载的数据。完成查询不等同于验证结果集正确性。

[完整结果与调优方法](docs/benchmarks/tpch-sf100-aliyun-ecs.zh.md)

### 其他基准 — Apple M4 Pro

14 核 Apple M4 Pro、24 GB 统一内存、PostgreSQL 18.3。

| 基准 | pg_yaap | pg_duckdb | 加速比 |
|---|---:|---:|---:|
| TPC-H SF10 | **7.39s** | 58.47s | **7.91×** |
| TPC-DS SF10 | **191.51s** | 304.62s | **1.59×** |
| TPC-DS SF100 | **1535.66s** | 2384.36s | **1.55×** |

TPC-H SF10 使用分别调优的热缓存配置；相同 PostgreSQL 服务端设置下，YAAP 为 13.12s，pg_duckdb 为 62.16s（4.74×）。TPC-DS 仅比较双方共同完成的语句：SF10 为 100 条、SF100 为 98 条；YAAP 在两个规模下均完成全部 103 条。

原生 PostgreSQL 基线、全量结果、配置和逐查询数据见[基准测试索引](docs/benchmarks/README.md)。套件耗时是逐查询执行耗时之和，除非另有说明，不包括数据导入和预热。

## 状态与限制

**pg_yaap 处于实验阶段**，面向原生 PostgreSQL 堆表上的分析型 `SELECT` 负载，不替代 PostgreSQL 的存储、事务或安全基础设施。文档中的测试使用过 PostgreSQL 18.3 和 18.7，并未验证所有 18.x 补丁版本。

### 支持范围

| 领域 | 支持能力 |
|---|---|
| **查询与规划** | `SELECT`（含无 `FROM` 的 `SELECT` 与 `VALUES`）、非 `security_barrier` 视图、预编译语句（`$1` custom 与 generic 计划）、`EXPLAIN` 与 `EXPLAIN ANALYZE`（含逐算子行数、调用次数与耗时统计） |
| **Join 与子查询** | `INNER`、`LEFT`、`RIGHT`、`FULL OUTER`、`CROSS`、`SEMI`、`ANTI`、`MARK` 与 `SINGLE` Join（含运行时基数校验），以及不等值范围连接（Range Join）；`LATERAL` 子查询；相关及多层嵌套子查询（`EXISTS`、`IN`、`ANY`/`ALL`、标量子查询、`ARRAY(SELECT ...)`） |
| **CTE 与集合操作** | 非递归 `WITH` CTE（支持 CTE 复用）、`WITH RECURSIVE`（`UNION` 与 `UNION ALL`）、`UNION`、`INTERSECT`、`EXCEPT`（`DISTINCT` 与 `ALL`） |
| **聚合与分组** | `GROUP BY`、`ROLLUP`、`CUBE`、`GROUPING SETS`、`GROUP BY DISTINCT`、裸 `HAVING`、聚合 `FILTER (WHERE ...)`、通用及多列 `DISTINCT` 聚合、`SUM`/`COUNT`/`AVG`/`MIN`/`MAX`/`BOOL_*`/`BIT_*`/`STDDEV_*`/`VAR_*`/`STRING_AGG`/`ARRAY_AGG`，以及有序集聚合（`PERCENTILE_CONT`、`PERCENTILE_DISC`、`MODE`） |
| **窗口函数** | `ROW_NUMBER`、`RANK`、`DENSE_RANK`、`LAG`/`LEAD`、`FIRST_VALUE`/`LAST_VALUE`/`NTH_VALUE`、`NTILE`、`PERCENT_RANK`、`CUME_DIST` 及聚合窗口函数；`ROWS`、`RANGE`（含偏移与前向帧）与 `GROUPS` 帧；`EXCLUDE` 模式；窗口 `FILTER (WHERE ...)` |
| **子句与表达式** | `DISTINCT`、`DISTINCT ON`、`ORDER BY`、`LIMIT`（含 `0`、`NULL`/`ALL`）、`OFFSET`、`FETCH FIRST ... WITH TIES`、`TABLESAMPLE SYSTEM \| BERNOULLI`（含常量 `REPEATABLE`）、`GREATEST`/`LEAST`、`SQLValueFunction`（如 `CURRENT_DATE`、`CURRENT_TIMESTAMP`）、`RowExpr`/`RowCompareExpr`、动态 `ArrayExpr` 与 `= ANY(array)` |
| **表与存储** | PostgreSQL 原生堆表（顺序扫描、B-tree 索引扫描与位图堆扫描）、已填充的物化视图、声明式分区表与继承表（支持静态与动态分区裁剪及多分区并行扫描）、PostgreSQL 18 `VIRTUAL` 与 `STORED` 生成列、会话 `TEMP TABLE` |
| **数据类型与排序规则** | `bool`、`int2`/`int4`/`int8`/`oid`、`float4`/`float8`、`numeric`（精度最高 38 位、小数位 ≤ 18，支持 `NaN` 与 `±Infinity`）、`text`/`varchar`/`char(n)`（支持 `bpchar` 尾部空格语义及确定性排序规则下的 `MIN`/`MAX`/`ORDER BY`）、`date`/`time`/`timetz`/`timestamp`/`timestamptz`/`interval`、`uuid`、`bytea`、枚举类型及一维数组 |

### 数值与执行说明

- **定界 `NUMERIC` 精度与 `pg_yaap.numeric_mode`：** 支持 `precision <= 38` 且 `0 <= scale <= 18` 的 `NUMERIC(p, s)`，并支持 PostgreSQL 的 `NaN`、`Infinity` 与 `-Infinity`。默认模式 `pg_yaap.numeric_mode = 'strict'` 下，未指定精度的无约束 `NUMERIC` 以及可能出现固定小数位截断或溢出的表达式会保留给原生 PostgreSQL 执行；显式设置 `pg_yaap.numeric_mode = 'bounded'` 后，无约束 `NUMERIC` 才按默认 `(18, 3)` 接入并允许有界舍入。`precision <= 18` 在热路径使用定标 `int64`（算术溢出时自动升级至 128 位），`SUM`/`AVG` 使用 128 位累加器，更宽的小数（精度 19–38）使用 128 位存储（仅解释执行，不启用 LLVM deform JIT）。
- **并行与串行阶段：** 会话 `TEMP TABLE` 会自动以单进程 leader-only 模式执行（PostgreSQL 并行 worker 无法访问会话级临时表缓冲区）。`ORDER BY` 的本地有序 Run 构建与 K-way Merge Path 归并均已并行化，仅最终有序输出发射保持单流有序；无 `PARTITION BY` 但带 `ORDER BY` 的窗口函数会下推为并行排序后的流式窗口，而既无 `PARTITION BY` 也无 `ORDER BY` 的窗口在单分区上单线程执行。
- **Join 枚举、游标与内存记账边界：** 代价化 Join 排序在关系数 `<= 24` 且连通子图对预算 `<= 10,000` 内使用精确 `DPhyp`，超出预算时自动回退至贪心枚举。前向游标（`DECLARE ... CURSOR` / `FETCH n`）在首次有界拉取时会将完整结果集物化至 `Tuplestore`（超出 `work_mem` 落盘），而非按批增量流式计算。`pg_yaap.memory_limit` 与 `pg_yaap.global_memory_limit` 仅约束共享算子 breaker 载荷；进程私有 `MemoryContext` 与可选 LLVM JIT 状态（由 8 MiB 共享 `.o` 缓存环与 64 项 L1 缓存独立限额）不计入该预算。
- **`WITH RECURSIVE` 边界：** 支持 `UNION` 与 `UNION ALL` 递归 CTE；带 `SEARCH`/`CYCLE` 子句的递归 CTE 及引用外层 `LATERAL` 列的相关递归 CTE 交由原生 PostgreSQL 执行。
- **覆盖范围说明：** SQL 能力面向分析型查询，并不完整覆盖所有 PostgreSQL 扩展特性、冷门数据类型和用户定义函数；目标负载的 MVCC 快照、并发写入、权限与 worker 生命周期仍需实际评估。

### 不支持（由原生 PostgreSQL 执行）

以下查询不会被 YAAP 接入，直接在原生 PostgreSQL 上执行：

- **DML、DDL、包装查询的 Utility 语句与行锁：** `INSERT`、`UPDATE`、`DELETE`、`MERGE`、DDL、内部包含查询的 Utility 语句（如 `CREATE TABLE AS`、`CREATE MATERIALIZED VIEW`、`COPY (SELECT ...)`）、数据修改型 CTE，以及 `FOR UPDATE` / `FOR SHARE` 行级锁。
- **安全策略：** 行级安全策略（`RLS`）与 `security_barrier` 视图。
- **非堆表与 MVCC 系统列：** 非堆表存储引擎（Table AM）、外部表（FDW）、未填充的物化视图、序列，以及 MVCC 系统列（`xmin`、`xmax`、`cmin`、`cmax`）。
- **函数与表值函数（SRF）：** `VOLATILE` 与 `PARALLEL UNSAFE` / `PARALLEL RESTRICTED` 函数；通用集合返回函数（`SRF`、`FROM func(...)`、`LATERAL unnest(...)`）。
- **特殊游标选项：** `SCROLL`、`NO SCROLL`、`INSENSITIVE`、`ASENSITIVE`、`WITH HOLD`、`BINARY`、`FAST_PLAN`，以及 `BACKWARD` / `REWIND` / `MARK-RESTORE` 扫描模式。
- **超界类型、超大规模非内连接图与排序规则：** 任意精度 `NUMERIC`（`precision > 38`、`scale > 18` 或负 scale，以及默认 `pg_yaap.numeric_mode = 'strict'` 下的无约束 `NUMERIC`）、带约束的域类型（`CoerceToDomain`）、嵌套二维 `ARRAY_AGG`、超过 63 个关系且包含非 `INNER` Join 的可重排连接图，以及基于非确定性 ICU 排序规则的哈希、分组、去重、Join 与排序。

### 查询接入与错误处理

不在接入范围内的查询会在接入**之前**保留给原生 PostgreSQL；查询一旦被 YAAP 接管，运行时错误会直接上报，不会静默回退到 PostgreSQL 重新执行。作为实验阶段软件，查询被接入并执行完成本身并不保证在所有边界场景下均与 PostgreSQL 结果集完全等价，差分与随机化正确性验证仍在持续推进（见[未来方向](#未来方向)）。如需在当前会话后续规划及缓存预编译计划执行中绕过 YAAP（已打开的游标 Portal 仍按打开时绑定的计划执行完毕），可执行 `SET pg_yaap.enabled = off;`。

## 未来方向

当前开发重点包括：SQL 兼容性与差分/随机化正确性验证、取消与 worker 生命周期稳定性、超内存（larger-than-memory）落盘健壮性、CPU 与 NUMA 局部性、并发分析负载与资源管理，以及跨平台测试与可复现发布。不代表具体交付日期承诺。

## 文档导航

| 领域 | 文档 |
|---|---|
| 入门 | [Docker](docs/docker.md)、[快速开始](docs/quick-start.md) |
| 配置 | [配置参考](docs/configuration.md) |
| 架构 | [Pipeline Runtime](docs/pipeline_runtime.md) |
| 性能 | [基准测试](docs/benchmarks/README.md)、[TPC-H SF100](docs/benchmarks/tpch-sf100-aliyun-ecs.zh.md) |
| 可观测性 | [执行追踪](docs/execution_trace.md) |
| 开发 | [测试](docs/testing.md)、[发布验证](docs/release_qualification.md)、[离线构建](docs/offline-linux-build.md) |

## 参与贡献

欢迎提交缺陷、正确性问题、基准结果和技术讨论。本地运行现有测试：

```bash
meson test -C build --print-errorlogs
```

测试套件和环境要求见[测试指南](docs/testing.md)。报告问题时请提供 PostgreSQL 和 YAAP 版本、相关配置以及最小可复现 SQL。

## 致谢与协议

YAAP 基于 PostgreSQL 的存储和共享内存基础设施，并从 DuckDB 等现代分析引擎获得设计启发。项目采用 [Apache License 2.0](LICENSE)。
