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

运行 TPC-H SF1，对比原生 PostgreSQL、pg_yaap 和 pg_duckdb：

```bash
docker run --rm --shm-size=2g \
  ghcr.io/yuuch/pg_yaap:latest \
  tpch --sf 1
```

其他选项和更大数据集见 [Docker 指南](docs/docker.md)。`latest` 用于快速体验，不保证复现历史基准所用版本。

### 从源码构建

需要 PostgreSQL 18 开发头文件和 `pg_config`、C++17 编译器、Meson 与 Ninja。显式启用可选 JIT provider 时还需要 LLVM 开发库。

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

使用 `EXPLAIN` 检查查询是否由 YAAP 规划；运行 `SET pg_yaap.enabled = off;` 可切换回原生 PostgreSQL。完整的建表、示例数据和执行路径验证见[独立示例](docs/quick-start.md)。

## 核心特性

- **独立优化器：** 基于代价的 Join 排序、谓词下推、子查询去相关和 CTE 复用。
- **向量化执行：** 内存中的列式批次、向量化表达式和分析算子。
- **多进程 Pipeline 运行时：** 事件驱动调度、PostgreSQL worker 和共享执行状态。
- **并行分析算子：** Radix 分区 Hash Join、运行时 Bloom Filter、Hash 聚合及支持的并行排序路径。
- **超内存处理：** 支持的算子可进行内存感知分区和磁盘落盘。
- **原生堆表扫描优化：** PostgreSQL ReadStream 集成与可选 LLVM JIT 元组解码。
- **执行可观测性：** 每进程执行时间线，可导出至 Chrome Trace / Perfetto。

实现细节见 [Pipeline Runtime 文档](docs/pipeline_runtime.md)。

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

<p><a href="docs/tpch_sf10_q18_trace.json">原始 Trace JSON</a> · <a href="https://ui.perfetto.dev/">Perfetto UI</a> · <a href="docs/execution_trace.md">追踪文档</a></p>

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
| TPC-H SF10 | **8.80s** | 58.47s | **6.65×** |
| TPC-DS SF10 | **191.51s** | 304.62s | **1.59×** |
| TPC-DS SF100 | **1535.66s** | 2384.36s | **1.55×** |

TPC-H SF10 使用分别调优的热缓存配置；相同 PostgreSQL 服务端设置下，YAAP 为 13.12s，pg_duckdb 为 62.16s（4.74×）。TPC-DS 仅比较双方共同完成的语句：SF10 为 100 条、SF100 为 98 条；YAAP 在两个规模下均完成全部 103 条。

原生 PostgreSQL 基线、全量结果、配置和逐查询数据见[基准测试索引](docs/benchmarks/README.md)。套件耗时是逐查询执行耗时之和，除非另有说明，不包括数据导入和预热。

## 状态与限制

**pg_yaap 处于实验阶段。**它面向原生堆表上的分析型 SELECT，不替代 PostgreSQL 存储或事务处理基础设施。文档中的测试使用过 PostgreSQL 18.3 和 18.7，并未验证所有 18.x 补丁版本。

### 当前能力

支持的分析查询包括 Join、聚合、子查询、CTE、窗口函数、分组集、集合操作、排序、过滤与投影；SQL 支持并不完整。

### 当前限制

- 优化数值路径不完整支持任意精度 NUMERIC；不支持 NUMERIC NaN 与 Infinity。
- 最终 ORDER BY 存在单线程阶段；并行 worker 无法访问会话临时表缓冲区。
- YAAP 不执行 EXPLAIN ANALYZE、部分特殊游标和 DML。
- PostgreSQL 特有功能、数据类型、排序规则和用户定义函数的支持有限；涉及行级安全策略的查询不被接入。

不在接入范围内的查询可继续使用原生 PostgreSQL；查询一旦被 YAAP 接管，运行时错误直接报告，不会静默重新交给 PostgreSQL 执行。

<details>
<summary>支持范围与数值边界</summary>

支持的 Join 类型包括 INNER、LEFT、RIGHT、FULL OUTER、SEMI、ANTI、MARK 和 SINGLE；支持的操作还包括 DISTINCT、ROLLUP、GROUPING SETS、UNION、INTERSECT、EXCEPT 和 Top-N。NUMERIC 热路径使用定标 int64，算术溢出时可升级为 128 位；SUM / AVG 使用 128 位累加器，十进制精度最高 38 位，超过该范围的任意精度不可用。特殊游标限制包括 SCROLL、HOLD、BACKWARD、REWIND 和 MARK。

</details>

## 未来方向

- 扩展 PostgreSQL SQL 兼容性和差分正确性测试。
- 改进取消、资源清理和执行稳定性。
- 探索 NUMA 局部性与多核扩展性。
- 评估并发分析负载与资源管理。
- 扩展 PostgreSQL 版本支持并改进可复现发布。

## 文档导航

| 领域 | 文档 |
|---|---|
| 入门 | [快速开始](docs/quick-start.md)、[Docker](docs/docker.md) |
| 配置 | [配置参考](docs/configuration.md) |
| 架构 | [Pipeline Runtime](docs/pipeline_runtime.md) |
| 性能 | [基准测试](docs/benchmarks/README.md) |
| 可观测性 | [执行追踪](docs/execution_trace.md) |
| 开发 | [测试](docs/testing.md)、[离线构建](docs/offline-linux-build.md) |

## 参与贡献

欢迎提交缺陷、正确性问题、基准结果和技术讨论。本地运行现有测试：

```bash
meson test -C build --print-errorlogs
```

测试套件和环境要求见[测试指南](docs/testing.md)。报告问题时请提供 PostgreSQL 和 YAAP 版本、相关配置以及最小可复现 SQL。

## 致谢与协议

YAAP 基于 PostgreSQL 的存储和共享内存基础设施，并从 DuckDB 等现代分析引擎获得设计启发。项目采用 [Apache License 2.0](LICENSE)。
