# `pg_yaap` TPC-H SF10 (PostgreSQL 18.3 Heap) Historical Tuning Log

> 历史基准记录（提交 [`9dc8889`](https://github.com/yuuch/pg_yaap/commit/9dc8889)）：文中的 `worker_pool_enabled`、`leader_participation`、`memory_soft_limit` 与 `trace_execution_path` 已在后续版本移除，现行 GUC 请参见[配置参考](../configuration.md)。逐查询成绩见 [tpch-sf10.md](tpch-sf10.md)。

## 环境

- **硬件 / PG：** Apple M4 Pro（10 P-core + 4 E-core，24 GB 统一内存），PostgreSQL `18.3`（`-Dbuildtype=release -Dllvm=enabled`），`shared_preload_libraries = pg_yaap`。
- **数据集：** `tpch` SF10 原生 UTF-8 Heap（约 `12.8 GiB`：`lineitem` `8.58 GiB`、`orders` `1.99 GiB`、`partsupp` `1.34 GiB`、`part` `320 MiB`、`customer` `281 MiB`、`supplier` `17.7 MiB`），无二级索引，已 `ANALYZE`。
- **校验：** `22/22 EXACT` 匹配、全部走 `Planner: YAAP optimizer` / `yaap_pipeline`，0 fallback，0 PG 日志错误，`0/0 Swap`。

## 调优进展汇总

| 阶段 / 配置 | PG 服务端 | `pg_yaap` 会话参数 | `cold/p0` (`ms`) | `warm1` (`ms`) | `warm2` (`ms`) | `best2` (`ms`) | 相对 `Y0` |
|---|---|---|---:|---:|---:|---:|---:|
| `Y0_baseline` (`trace=on`) | `4GB \| worker \| io=32 \| 128kB \| eic=64` | `12w, leader=off, pool=on, 8GB, trace=on` | 19,663.15 | 14,674.69 | 13,696.61 | 13,489.18 | — |
| `Y0_baseline_clean` | `4GB \| worker \| io=32 \| 128kB \| eic=64` | `12w, leader=off, pool=on, 8GB, trace=off` | 17,076.05 | 13,405.50 | 13,118.60 | 12,539.23 | `1.00×` |
| 阶段 1：对齐 P 核 | `4GB \| worker \| io=32 \| 128kB \| eic=64` | `6w, leader=off, pool=on, 8GB, trace=off` | — | 12,509.23 | 12,517.03 | 12,352.69 | `1.05×` |
| 阶段 2：`io_workers=4` | `4GB \| worker \| io=4 \| 128kB \| eic=64` | `7w, leader=on, pool=on, 8GB, trace=on` | 12,828.82 | 11,048.28 | 11,976.58 | 10,858.36 | `1.15×` |
| 阶段 3：`12GB sb + io=3`（峰值轮） | `12GB \| worker \| io=3 \| 1MB \| eic=128` | `7w, leader=on, pool=on, 8GB, trace=off` | 13,507.48 | 8,735.41 | **8,208.38** | **8,181.64** | **`1.60×`** |
| **`Y_best`（最终确认）** | `12GB \| worker \| io=3 \| 1MB \| eic=128` | `7w, leader=on, pool=on, 8GB, trace=off` | **12,428.49** | **9,006.94** | **8,795.23** | **8,412.05** | **`1.49×`** |
| `pg_duckdb v1.2.2` Tier 1 最优 | `4GB \| mpw=12 \| worker \| io=32` | `8GB, 10th, 6w, 2t + ord/sched` | 62,893.89 | 62,935.52 | 62,162.09 | 61,933.38 | `pg_yaap` 快 `7.07×` |
| `pg_duckdb v1.2.2` Tier 2 极限 | `512MB \| mpw=32 \| sync \| 128kB` | `12GB, 10th, 14w, 2t + ord/sched` | 58,895.71 | 58,228.32 | 58,471.91 | 57,797.09 | `pg_yaap` 快 `6.65×` |

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../imgs/pg_yaap_sf10_tuning_dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../../imgs/pg_yaap_sf10_tuning_light.svg" />
    <img src="../../imgs/pg_yaap_sf10_tuning_light.svg" width="760" alt="pg_yaap TPC-H SF10 tuning progression, io_workers and shared_buffers curves, and per-query comparison" />
  </picture>
</p>

## 关键调优规律

- **执行 worker 与 P 核匹配：** 固定 `4GB | worker | io=32` 时，`w=6`（`12,352.69 ms`）与 `w=7, leader=on`（`12,533.32 ms`）优于 `w=4`（`14,966.57 ms`）和 `w=12..14`（`13.2s..13.7s`，E-core 拖慢栅栏）。`memory_limit=8GB` 最优（`4GB`: `12,967.84 ms`；`12GB`: `12,610.60 ms`）；历史上关闭 `worker_pool_enabled` 会退化 `+2.37s`（`14,788.76 ms`）。
- **`shared_buffers` 与 `BAS_BULKREAD` 阈值（`NBuffers / 4`）：** 在 `io_workers=4` 下，`1GB -> 10.26s`、`6GB -> 9.76s`（越过 `partsupp` `1.34 GiB`）、`8GB -> 9.21s`（越过 `orders` `1.99 GiB`）、**`12GB -> 9.14s`**（最甜点：常驻 `orders/partsupp/part/customer`，同时给 `8.58 GiB` `lineitem` 留出 OS 页缓存）。继续增至 `14GB` 无收益（`9.17s`），因为 `NBuffers/4 = 3.5 GB` 仍低于 `lineitem`。
- **PG 18 异步 I/O 与核数正交对齐（`12GB sb, w=7`）：** 与 `pg_duckdb` 相反，`pg_yaap` 的 `ReadStream` 批量管线在 `io_method=worker` 下明显快于 `sync`（`9,449ms` / `9,312ms`）：`io_workers=3` 时总进程 `7 exec + 3 io = 10` 恰好对齐 10 颗 P-core（`best2 = 8,614.61 ms`），而默认 `io_workers=32` 退化 `+2.74s`（`11,359.15 ms`）。叠加 `io_combine_limit=1MB, effective_io_concurrency=128` 达到峰值单轮 **`8,208.38 ms`**（`best2 = 8,181.64 ms`）；`eic=256` 则因预读过深回退至 `9.51s`。
- **历史日志陷阱：** 被测提交 `9dc8889` 中 `trace_execution_path = on` 会对每次 2048 行 probe 输出 `elog(LOG)` 并膨胀 `pg.log`（曾达 `3.42 GB`），即使空日志单轮审计也会使总耗时从 `8.80s` 升至 `12.56s`（`+3.77s`）。该 GUC 现已移除，路径诊断改由 `DEBUG1` 控制。

## 历史最终配置（提交 `9dc8889`）

```text
# PG 服务端参数
-c shared_preload_libraries=pg_yaap -c shared_buffers=12GB
-c max_parallel_workers=12 -c max_worker_processes=64
-c io_method=worker -c io_workers=3 -c io_combine_limit=1MB -c effective_io_concurrency=128
```

当前版本仅需设置 `pg_yaap.parallel_max_workers` 与 `pg_yaap.memory_limit`（原 `8.80s` 运行还使用了已移除的 `leader_participation=on`、`worker_pool_enabled=on`、`memory_soft_limit=-1`、`trace_execution_path=off`）。
