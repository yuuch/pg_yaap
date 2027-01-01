<p align="center">
  <img src="imgs/logo.png" alt="pg_yaap logo" width="240" />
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
  <a href="#基准测试">基准测试</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="#系统架构">系统架构</a> ·
  <a href="#兼容性">兼容性</a> ·
  <a href="#文档导航">文档导航</a>
</p>

<p align="center">
  TPC-H SF100 热缓存较 pg_duckdb 快 <strong>15.88×</strong>（22/22） · TPC-DS SF100 <strong>373.06 s</strong>（103/103，v0.0.7）
</p>
<p align="center">
  <sub>无需 ETL · 无需列存副本 · 不改存储 · 不 Fork PostgreSQL</sub>
</p>

## 为什么选择 pg_yaap

PostgreSQL 的逐行执行器面向 OLTP，在分析型扫描、连接和聚合上开销较大。pg_yaap 以扩展形态直连现有堆表——不搬数据、不改表结构、不 Fork 内核——用多进程向量化引擎接管分析查询的优化与执行。

## 基准测试

项目方在原生 PostgreSQL 堆表上的实测数据（非 TPC 审计结果；查询完成本身不代表结果集已逐行校验一致）。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="imgs/benchmark_snapshot_dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="imgs/benchmark_snapshot_light.svg" />
    <img src="imgs/benchmark_snapshot_light.svg" width="820" alt="TPC-H SF100：pg_yaap 热缓存 50.80 s / 冷启动 414.91 s，pg_duckdb 热缓存 806.50 s / 冷启动 1072.03 s（22/22）。" />
  </picture>
</p>

| 基准 | 环境 / PG | pg_yaap | pg_duckdb | 加速比 |
|---|---|---:|---:|---:|
| **TPC-H SF100**（热缓存，22/22） | EPYC 9T34 64 vCPU, 243 GiB, PG 18.7 | **50.80 s** | 806.50 s | **15.88×** |
| **TPC-H SF100**（冷启动，22/22） | EPYC 9T34 64 vCPU, 243 GiB, PG 18.7 | **414.91 s** | 1072.03 s | **2.58×** |
| **TPC-DS SF100**（热缓存，103/103） | EPYC 9T34 64C, 256 GB, PG 18.7 | **373.06 s** | — | — |
| **TPC-H SF10**（热缓存，22/22） | Apple M4 Pro 14C, 24 GB, PG 18.3 | **7.39 s** | 58.47 s | **7.91×** |
| **TPC-DS SF10**（热缓存，100/103） | Apple M4 Pro 14C, 24 GB, PG 18.3 | **49.65 s** | 304.62 s | **6.14×** |

<sub>TPC-H SF100（约 129 GiB PGDATA）：PG 配置一致、引擎参数各自调优（内存上限语义不同）；热缓存预热全部 8 张表，冷启动在序列前清空 PG 与 OS 缓存。TPC-DS SF100（v0.0.7，108 GB PGDATA，`io_workers=8`、`parallel_max_workers=56`、`memory_limit='64GB'`、`numeric_mode='bounded'`）：`runs=1`、预热、仅测 pg_yaap（不含 Q67 为 273.04 s）。M4 Pro：双方各自调优的热缓存配置（固定相同 PG 配置时 TPC-H SF10 为 13.12 s vs 62.16 s = 4.74×）；TPC-DS SF10 对比双方均完成的 100 条（pg_yaap 跑完全部 103 条耗时 51.02 s）。</sub>

报告：[TPC-H SF100](docs/benchmarks/tpch-sf100-aliyun-ecs.zh.md) · [TPC-DS SF100](docs/benchmarks/tpcds-sf100-aliyun-ecs.md) · [全部结果](docs/benchmarks/README.md)

## 快速开始

### Docker

```bash
# 三引擎 TPC-H 对比：PG 19 + pg_yaap + pg_duckdb（换成 `tpcds` 跑 TPC-DS）
docker run --rm --shm-size=2g ghcr.io/yuuch/pg_yaap:latest tpch --sf 1

# 轻量 PG 19 + pg_yaap 实例
docker run -d --name pg_yaap --shm-size=2g -p 5432:5432 ghcr.io/yuuch/pg_yaap:slim
```

持久化与调优见 [Docker 指南](docs/docker.md)。

### 预编译包（Linux）

GitHub Releases 提供 PostgreSQL 15–19（`x86_64` / `aarch64`）便携包，内置静态链接 LLVM JIT 的单一 `pg_yaap.so`：

```bash
tar -xzf pg_yaap-<version>-pg<15..19>-linux-<arch>.tar.gz
cd pg_yaap-<version>-pg<15..19>-linux-<arch>
./install.sh --pg-config "$(command -v pg_config)"
```

### 从源码构建

需要 PostgreSQL 15–19 开发头文件、`pg_config`、LLVM（`llvm-config`）、C++20 编译器、Meson 和 Ninja。动态链接 LLVM 时请用 `-Dllvm_config=/path/to/llvm-config-XX` 匹配 PostgreSQL 的 LLVM 主版本，或改用 `-Dllvm_link_static=true`。选项见 [meson_options.txt](meson_options.txt)。

```bash
meson setup build -Dpg_config="$(command -v pg_config)" -Dbuildtype=release
meson compile -C build && meson install -C build
```

### 使用示例

```sql
LOAD 'pg_yaap';
SET pg_yaap.enabled = on;
SET pg_yaap.parallel_max_workers = 4;

-- 假设已导入 TPC-H `lineitem`；用 EXPLAIN / EXPLAIN ANALYZE 确认是否接管。
SELECT l_returnflag, SUM(l_extendedprice * (1 - l_discount)) AS revenue
FROM lineitem GROUP BY l_returnflag;

SET pg_yaap.enabled = off; -- 切回原生 PostgreSQL
```

需要 `LOAD` 权限及空闲后台 worker 槽位。完整独立示例见 [docs/quick-start.md](docs/quick-start.md)。

## 系统架构

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="imgs/architecture_dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="imgs/architecture_light.svg" />
    <img src="imgs/architecture_light.svg" alt="pg_yaap 优化器和多进程执行引擎使用 PostgreSQL 原生存储基础设施" width="820" />
  </picture>
</p>

符合条件的查询通过 `planner_hook` 进入 YAAP 优化器，在 PostgreSQL 并行 worker 上基于 DSM/DSA 共享内存执行向量化 Pipeline，结果经原生接口返回，底层仍是堆表。

- **优化器**：逻辑/物理规划、精确 `DPhyp` Join 重排、谓词下推、子查询去相关、CTE 复用。
- **向量化执行**：列式批次、向量化表达式、选择向量过滤、内置 LLVM JIT 元组解码。
- **并行运行时**：显式事件 DAG、可复用 worker、`ReadStream` 堆表及 B-tree/位图扫描。
- **算子与落盘**：Radix Hybrid Hash Join、范围连接、运行时 Bloom/Min-Max/Top-N 过滤、Hash/Perfect-Hash 聚合、并行 `PrefixSort`、流式窗口、溢出落盘。
- **可观测性**：`EXPLAIN ANALYZE` 算子统计与 Chrome Trace / Perfetto 时间线。

详见 [Pipeline Runtime](docs/pipeline_runtime.md)。

<details>
<summary><strong>执行时间线示例（TPC-H SF10 Q18，12 worker，1.287 s）</strong></summary>

<p align="center"><img src="imgs/execution_trace_q18.svg" alt="TPC-H SF10 Q18 多进程执行时间线" width="820" /></p>
<p><a href="docs/traces/tpch_sf10_q18_trace.json">Trace JSON</a> · <a href="https://ui.perfetto.dev/">Perfetto UI</a> · <a href="docs/execution_trace.md">追踪文档</a></p>

</details>

## 兼容性

实验阶段，单一源码树支持 **PostgreSQL 15–19**，专注原生堆表上的分析型 `SELECT`。不支持的查询在接入前交给 PostgreSQL；接入后出错直接报错。

| | 摘要 |
|---|---|
| ✅ **支持** | 全部 Join（含 `SEMI`/`ANTI`/`MARK`/`SINGLE`、范围连接）、`LATERAL`/相关子查询、递归与非递归 CTE、集合运算、`ROLLUP`/`CUBE`/`GROUPING SETS`、`DISTINCT`/有序集聚合、流式窗口（`ROWS`/`RANGE`/`GROUPS`）、`DISTINCT ON`、`TABLESAMPLE`、预编译语句、`EXPLAIN ANALYZE`、堆表/索引/位图扫描、已填充物化视图、分区/继承表与裁剪、PG 18+ 虚拟生成列、临时表、常见类型（numeric、确定性文本、日期时间、`uuid`、`bytea`、枚举、一维数组） |
| ⚠️ **有限制** | `NUMERIC` 含 `NaN`/`±Infinity`（`p≤18` 走 64 位定点 + JIT，`p=19..38, s≤18` 走 128 位解释执行；默认 `strict` 下无约束/超宽/精确除法走任意精度 `VARNUMERIC`，`bounded` 下无约束 `NUMERIC` 按 `DECIMAL(18,3)` 定点加速）、临时表仅 leader 单进程、前向游标首次拉取物化、`DPhyp` 超过 24 张表切贪心、递归 CTE 不支持 `SEARCH`/`CYCLE`、内存预算仅计共享算子载荷 |
| ❌ **走 PG** | DML（`INSERT`/`UPDATE`/`DELETE`/`MERGE`）、含查询 DDL/Utility、数据修改 CTE、`FOR UPDATE`/`SHARE`、RLS/`security_barrier` 视图、FDW/非堆表引擎、未填充物化视图、序列与 MVCC 系统列、`VOLATILE`/`PARALLEL UNSAFE`/SRF、`SCROLL`/`HOLD` 游标、带约束域、二维 `ARRAY_AGG`、非确定性 ICU 排序规则的哈希/分组/排序 |

完整矩阵：[docs/compatibility.zh.md](docs/compatibility.zh.md)。

## 文档导航

[Docker](docs/docker.md) · [快速开始](docs/quick-start.md) · [配置参考](docs/configuration.md) · [兼容性](docs/compatibility.zh.md) · [Pipeline Runtime](docs/pipeline_runtime.md) · [基准测试](docs/benchmarks/README.md) · [执行追踪](docs/execution_trace.md) · [测试](docs/testing.md) · [发布验证](docs/release_qualification.md)

## 参与贡献与协议

运行测试：`meson test -C build --print-errorlogs`（见[测试指南](docs/testing.md)）。提 Bug 请附 PG/pg_yaap 版本、系统/架构、最小 SQL、参数、执行计划及预期与实际结果。

基于 PostgreSQL 的 Hook、存储与 IPC，受惠于 DuckDB 的优化器与向量化执行设计。采用 [Apache License 2.0](LICENSE) 开源。
