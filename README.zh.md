<p align="center">
  <img src="imgs/logo.png" alt="pg_yaap logo" width="280" />
</p>

<h1 align="center">pg_yaap</h1>

<p align="center"><sub>YET ANOTHER ANALYTICAL PROCESSING ENGINE</sub></p>

<h2 align="center">不止于又一个。</h2>

<p align="center">
  面向 PostgreSQL 的独立分析查询引擎——自带优化器、多进程向量化执行，直连原生堆表。
</p>

<p align="center">
  <a href="https://github.com/yuuch/pg_yaap/actions/workflows/pg_yaap-ci.yml"><img src="https://github.com/yuuch/pg_yaap/actions/workflows/pg_yaap-ci.yml/badge.svg" alt="CI" /></a>
  <img src="https://img.shields.io/badge/PostgreSQL-15--19-336791" alt="PostgreSQL 15–19" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue" alt="Apache License 2.0" /></a>
  <img src="https://img.shields.io/badge/Status-Experimental-orange" alt="Experimental" />
</p>

<p align="center">
  <a href="README.md">English</a> ·
  <a href="#为什么选择-pg_yaap">为什么</a> ·
  <a href="#基准测试">基准测试</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="#系统架构">系统架构</a> ·
  <a href="#兼容性">兼容性</a> ·
  <a href="#文档导航">文档导航</a>
</p>

<p align="center">
  TPC-H SF100 热缓存较 pg_duckdb 快 <strong>15.88×</strong>（22/22） · TPC-DS SF100 全量 103 条 <strong>373.06 s</strong>（pg_yaap v0.0.7）
</p>
<p align="center">
  <sub>无需 ETL · 无需列存副本 · 不改存储 · 不另建分析库 · 不 Fork PostgreSQL</sub>
</p>

## 为什么选择 pg_yaap

**数据不动，换掉引擎。** PostgreSQL 执行器按行处理元组，这套模型很适合事务负载，但一到分析型的扫描、连接和聚合，往往还有约一个数量级的性能空间。pg_yaap 给 PostgreSQL 配上了一套独立的分析引擎：

- **分析查询快一个数量级。** 同样跑在原生堆表上，TPC-H SF100 热缓存比 pg_duckdb 快 15.88×；Apple M4 Pro 上 TPC-H SF10 耗时 7.39 s，对比 pg_duckdb 的 58.47 s。
- **零迁移。** 以扩展形态直接并行扫描现有堆表，数据、表结构、备份和周边工具链都不用动。

## 基准测试

以下数据均由项目方在原生 PostgreSQL 堆表上实测，非 TPC 审计结果；查询跑完本身也不代表结果集已逐行校验一致。

### TPC-H SF100 — 阿里云 ECS

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="imgs/benchmark_snapshot_dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="imgs/benchmark_snapshot_light.svg" />
    <img src="imgs/benchmark_snapshot_light.svg" width="840" alt="TPC-H SF100：pg_yaap 完成 22 条查询，热缓存耗时 50.80 秒、冷启动耗时 414.91 秒；pg_duckdb 分别为 806.50 秒和 1072.03 秒。" />
  </picture>
</p>

| 缓存状态 | pg_yaap | pg_duckdb | 加速比 |
|---|---:|---:|---:|
| 热缓存 | **50.80 s** | 806.50 s | **15.88×** |
| 冷启动 | **414.91 s** | 1072.03 s | **2.58×** |

测试机为 AMD EPYC 9T34（64 vCPU、243 GiB 内存），PostgreSQL 18.7，PGDATA 约 129 GiB（SF100 是 TPC-H 规模因子，不是堆表体积）。冷热两轮中双方都跑完了全部 22 条查询：数据集和 PostgreSQL 服务端配置一致，引擎参数各自调优，两者内存上限的语义不同。热缓存轮次提前预热了全部 8 张表；冷启动轮次在查询序列开始前清空 PostgreSQL 与系统缓存，后续查询仍可能命中前面读过的页。

[完整 SF100 报告](docs/benchmarks/tpch-sf100-aliyun-ecs.zh.md) · [全部结果](docs/benchmarks/README.md)

### TPC-DS SF100 — 阿里云 ECS

| 引擎 | 完成数 | 总耗时（DB / Wall） | 不含 `Q67`（102 条） |
|---|---:|---:|---:|
| **pg_yaap `v0.0.7`** | **103 / 103** | **373.06 s** / 374.23 s | **273.04 s** |

测试机为 AMD EPYC 9T34（64 物理核、256 GB 内存），PostgreSQL 18.7，`io_method=worker`（`io_workers=8`），`pg_yaap.parallel_max_workers=56`，`memory_limit='64GB'`，`numeric_mode='bounded'`，25 张表共 107 GB 主表数据（108 GB PGDATA）全部预热进 `136GB shared_buffers`（`runs=1`，无 warmup 轮次；仅测 `pg_yaap`，未跑 `pg_duckdb` 对比）。

[完整 TPC-DS SF100 报告](docs/benchmarks/tpcds-sf100-aliyun-ecs.md) · [全部结果](docs/benchmarks/README.md)

<details>
<summary><strong>更多结果 — Apple M4 Pro</strong></summary>

14 核 Apple M4 Pro、24 GB 统一内存、PostgreSQL 18.3。

| 基准 | pg_yaap | pg_duckdb | 加速比 |
|---|---:|---:|---:|
| TPC-H SF10 | **7.39 s** | 58.47 s | **7.91×** |
| TPC-DS SF10 | **49.65 s** | 304.62 s | **6.14×** |

两组测试均使用双方各自调优后的热缓存配置（PostgreSQL 服务端与引擎参数不同）。如果固定相同的 PostgreSQL 服务端参数，TPC-H SF10 下 pg_yaap 为 13.12 s，pg_duckdb 为 62.16 s（4.74×）。TPC-DS SF10 只对比双方都跑完的 100 条语句（pg_yaap `f1d4143` 第 2 轮耗时；全部 103 条总耗时 51.02 s，单条最优之和 50.14 s）。原生 PostgreSQL 基线和逐查询明细见[基准测试索引](docs/benchmarks/README.md)。

</details>

## 快速开始

### 使用 Docker 体验

提供两个多架构（`amd64` / `arm64`）镜像：`:latest`（PostgreSQL 19、`pg_yaap`、`pg_duckdb`、`tpcgen-cli` 和 TPC-H / TPC-DS 运行工具）与 `:slim`（仅 PostgreSQL 19 + `pg_yaap`）：

```bash
# 一键运行三引擎 TPC-H 对比（把 `tpch` 换成 `tpcds` 可跑 TPC-DS）
docker run --rm --shm-size=2g \
  ghcr.io/yuuch/pg_yaap:latest tpch --sf 1

# 或者直接起一个轻量的 PostgreSQL 19 + pg_yaap 实例
docker run -d --name pg_yaap --shm-size=2g -p 5432:5432 \
  ghcr.io/yuuch/pg_yaap:slim
```

命令会生成数据并直接写入 PostgreSQL 原生堆表，随后依次对比三个引擎。

数据持久化、参数调整和更大规模数据集见 [Docker 指南](docs/docker.md)。`latest` 镜像仅用于快速体验，不对应历史基准测试时的固定版本。

### 从源码构建

需要 PostgreSQL 15–19 开发头文件、`pg_config`、LLVM 开发库（`llvm-config`）、支持 C++20 的编译器、Meson 和 Ninja。若 PostgreSQL 启用了 LLVM 且使用默认的动态链接方式，请通过 `-Dllvm_config=/path/to/llvm-config-XX` 指定与 PostgreSQL 匹配的 LLVM 主版本（或使用 `-Dllvm_link_static=true`）。GitHub Releases 也提供面向 PostgreSQL 15–19 的便携式 Linux 预编译包（`x86_64` / `aarch64`，将 LLVM JIT 静态链接进单个 `pg_yaap.so`）。

```bash
meson setup build \
  -Dpg_config="$(command -v pg_config)" \
  -Dbuildtype=release
meson compile -C build
meson install -C build
```

更多选项见[构建选项](meson_options.txt)。

### 执行分析查询

安装完成后，在会话中加载扩展并开启：

```sql
LOAD 'pg_yaap';
SET pg_yaap.enabled = on;
SET pg_yaap.parallel_max_workers = 4;
```

执行 `LOAD` 需要相应权限；并行执行时，实例里也要有空闲的后台 worker 槽位。下面的示例假设已经导入了 TPC-H 数据（`lineitem` 不是 PostgreSQL 内置表）：

```sql
SELECT l_returnflag,
       SUM(l_extendedprice * (1 - l_discount)) AS revenue
FROM lineitem
GROUP BY l_returnflag;
```

用 `EXPLAIN` 或 `EXPLAIN ANALYZE` 可以确认是否命中 pg_yaap 计划，并查看各算子统计；执行 `SET pg_yaap.enabled = off;` 即可切回原生 PostgreSQL。完整的建表、造数和验证步骤见[快速开始示例](docs/quick-start.md)。

## 系统架构

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="imgs/architecture_dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="imgs/architecture_light.svg" />
    <img src="imgs/architecture_light.svg" alt="pg_yaap 优化器和多进程执行引擎使用 PostgreSQL 原生存储基础设施" width="840" />
  </picture>
</p>

pg_yaap 接管符合条件的分析查询的优化与执行：向量化 Pipeline 跑在 PostgreSQL 原生的多进程和共享内存上，结果沿用原有执行接口和客户端协议返回，底层存储依然是堆表。

核心组成：

- **独立优化器**：逻辑与物理优化、基于代价的 Join 重排（精确 `DPhyp`）、谓词下推、子查询去相关与 CTE 复用。
- **向量化执行**：内存列式批次、向量化表达式求值与基于选择向量的过滤。
- **多进程 Pipeline 运行时**：显式事件 DAG、DSM/DSA 共享状态与可复用的 PostgreSQL 并行 worker。
- **并行分析算子**：Radix 分区 Hybrid Hash Join、不等值范围连接、运行时 Bloom / Min-Max / Top-N 过滤、Hash / Perfect-Hash 聚合、基于 `PrefixSort` 的并行排序（本地有序 Run + 并行 K-way Merge Path），以及流式窗口。
- **超内存处理**：相关算子支持内存感知分区与溢出落盘。
- **原生堆表与索引访问**：基于 PostgreSQL `ReadStream` 的堆表扫描、B-tree 索引/位图堆扫描，以及内置的 LLVM JIT 元组解码。
- **可观测性**：`EXPLAIN ANALYZE` 算子级统计，以及可导出为 Chrome Trace / Perfetto 的分进程时间线。

调度器、算子与共享内存设计详见 [Pipeline Runtime](docs/pipeline_runtime.md)。

<details>
<summary><strong>查看 pg_yaap 多进程 Pipeline 的真实执行时间线</strong></summary>

<p>这是一次 TPC-H SF10 Q18 的真实执行记录：12 个 worker、8 条 Pipeline，涵盖 RUN / COMBINE / FINALIZE 阶段，总耗时 1.287 s。</p>

<p align="center"><img src="imgs/execution_trace_q18.svg" alt="TPC-H SF10 Q18 多进程执行时间线" width="840" /></p>

<p><a href="docs/traces/tpch_sf10_q18_trace.json">原始 Trace JSON</a> · <a href="https://ui.perfetto.dev/">Perfetto UI</a> · <a href="docs/execution_trace.md">追踪文档</a>。下载 JSON 后导入 Perfetto 即可交互查看。</p>

</details>

## 兼容性

**pg_yaap 仍处于实验阶段**，以单一源码树兼容 **PostgreSQL 15–19**，专注原生 PostgreSQL 堆表上的分析型 `SELECT` 查询，不替代 PostgreSQL 的存储、事务或安全机制。不支持的查询会在接入前直接交给原生 PostgreSQL，已接入查询在执行中出错时会直接报错。

先说明三个常见限制：

- **`NUMERIC` 精度。** 支持 `precision <= 38`、`scale <= 18` 的 `NUMERIC(p, s)`（含 `NaN` 和 `±Infinity`）。默认 `pg_yaap.numeric_mode = 'strict'` 下，无约束 `NUMERIC` 以及可能发生固定小数位截断或溢出的表达式仍走原生 PostgreSQL；切换到 `'bounded'` 后，无约束 `NUMERIC` 会按 `(18, 3)` 处理并允许有界舍入。
- **会话临时表**自动退化为 leader 单进程执行；少数收尾阶段（如最终有序输出）仍为串行。
- **前向游标**（`DECLARE ... CURSOR` / `FETCH n`）会在首次拉取时一次性物化全部结果，不支持按批流式输出。

| | 摘要 |
|---|---|
| ✅ **支持** | 全部 Join 类型（含 `SEMI`/`ANTI`/`MARK`/`SINGLE` 与范围连接）、`LATERAL` 与相关子查询、递归/非递归 CTE、`UNION`/`INTERSECT`/`EXCEPT`、`ROLLUP`/`CUBE`/`GROUPING SETS`、常规/`DISTINCT`/有序集聚合、带 `ROWS`/`RANGE`/`GROUPS` 帧的流式窗口函数、`DISTINCT ON`、`TABLESAMPLE`、预编译语句、`EXPLAIN ANALYZE`、堆表/索引/位图扫描、已填充物化视图、带分区裁剪的分区表与继承表、PostgreSQL 18+ 虚拟生成列、会话临时表，以及常见类型（numeric、确定性排序规则的文本、日期时间、`uuid`、`bytea`、枚举、一维数组） |
| ⚠️ **有限制** | `NUMERIC` 有上述精度限制（19–38 位仅走解释执行，无 JIT deform）、临时表仅单进程执行、精确 `DPhyp` Join 枚举上限 24 张表（超出后切为贪心）、`WITH RECURSIVE` 不支持 `SEARCH`/`CYCLE`、内存预算仅统计共享算子载荷 |
| ❌ **走 PostgreSQL** | `INSERT`/`UPDATE`/`DELETE`/`MERGE`、含查询的 DDL/Utility 语句、数据修改型 CTE、`FOR UPDATE`/`FOR SHARE` 行锁、RLS 与 `security_barrier` 视图、FDW 与非堆表存储引擎、未填充物化视图、序列与 MVCC 系统列、`VOLATILE`/`PARALLEL UNSAFE` 函数及集合返回函数、`SCROLL`/`WITH HOLD` 游标、带约束域类型、嵌套二维 `ARRAY_AGG`，以及基于非确定性 ICU 排序规则的哈希、分组和排序 |

完整支持矩阵与边界说明见 [docs/compatibility.zh.md](docs/compatibility.zh.md)。

## 文档导航

| 领域 | 文档 |
|---|---|
| 入门 | [Docker](docs/docker.md)、[快速开始](docs/quick-start.md) |
| 配置 | [配置参考](docs/configuration.md) |
| 兼容性 | [SQL 支持矩阵与限制](docs/compatibility.zh.md) |
| 架构 | [Pipeline Runtime](docs/pipeline_runtime.md) |
| 性能 | [基准测试](docs/benchmarks/README.md)、[TPC-H SF100](docs/benchmarks/tpch-sf100-aliyun-ecs.zh.md)、[TPC-DS SF100](docs/benchmarks/tpcds-sf100-aliyun-ecs.md) |
| 可观测性 | [执行追踪](docs/execution_trace.md) |
| 开发 | [测试](docs/testing.md)、[发布验证](docs/release_qualification.md) |

## 参与贡献

```bash
meson test -C build --print-errorlogs
```

测试集说明与环境要求见[测试指南](docs/testing.md)。欢迎反馈 Bug、可复现的正确性问题、测试数据或参与技术讨论；提交查询问题时，麻烦附上 PostgreSQL 与 pg_yaap 版本、系统与 CPU 架构、最小建表与 SQL、相关参数与执行计划，以及预期和实际结果。

## 致谢与协议

pg_yaap 构建在 PostgreSQL 的 Hook、存储和共享内存基础设施之上，并在优化器与向量化执行设计上受惠于 DuckDB。采用 [Apache License 2.0](LICENSE) 协议开源。
