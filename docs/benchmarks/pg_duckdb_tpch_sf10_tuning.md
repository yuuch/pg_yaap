# `pg_duckdb` TPC-H SF10 (PostgreSQL 18.3 Heap) Historical Tuning Log

> 历史基准记录：文中引用的 `pg_yaap` `worker_pool` 等旧参数已从当前版本移除。逐查询成绩见 [tpch-sf10.md](tpch-sf10.md)。

## 环境与口径

- **硬件 / PG：** Apple M4 Pro（10 P-core + 4 E-core，24 GB 统一内存），PostgreSQL `18.3`（`-Dbuildtype=release -Dllvm=enabled`），`pg_duckdb v1.2.2`（DuckDB `v2.0.1`），`tpch` SF10 无二级索引 UTF-8 Heap（约 `13 GB`，已 `ANALYZE`）。
- **校验：** `22/22` 走 `Custom Scan (DuckDBScan)` 且匹配参考输出，`Swap = 0/0`，`pg.log` 零错误。
- **分层口径：** **Tier 1** 固定同 PG 基线（`4GB | mpw=12 | worker | io=32 | 128kB`），仅调 `duckdb.*` / DuckDB 内部参数；**Tier 2** 放开 PG 进程池、I/O 模式与 `shared_buffers`。

## 端到端汇总

| 配置 | PG 服务端 | `pg_duckdb` & DuckDB 参数 | `cold/p0` (`ms`) | `warm1` (`ms`) | `warm2` (`ms`) | `best2` (`ms`) | 相对 `B0` |
|---|---|---|---:|---:|---:|---:|---:|
| `B0_default` | Tier 1 | `max_memory=4096, threads=-1, w=2, t=2` | — | 72,153.16 | 72,286.32 | 71,079.12 | `1.00×` |
| `B1_doc` | Tier 1 | `max_memory=8192, threads=-1, w=8, t=2` | — | 64,878.63 | 64,368.00 | 63,634.53 | `1.12×` |
| `T1_best` | Tier 1 | `max_memory=8192, threads=10, w=6, t=2` + `ord=false` + `sched_partial=true` | 62,893.89 | 62,935.52 | 62,162.09 | 61,933.38 | `1.16×` |
| **`T2_ceiling`** | Tier 2 (`512MB\|32w\|sync\|128kB`) | `max_memory=12288, threads=10, w=14, t=2` + `ord=false` + `sched_partial=true` | 58,895.71 | 58,228.32 | **58,471.91** | **57,797.09** | `1.24×` |
| `pg_yaap 9dc8889` 参考 | Tier 1 | `12w, 8GB, worker_pool=on` | 23,133.47 | 14,370.38 | 13,825.53 | 13,321.94 | 快于 `T2` `4.34×` |

> 缩写：`w` = `duckdb.max_workers_per_postgres_scan`，`t` = `duckdb.threads_for_postgres_scan`，`ord=false` = `preserve_insertion_order=false`，`sched_partial=true` = `scheduler_process_partial=true`。`T2_ceiling` 清闲主机复测：`warm1 = 58,325.11 ms`、`best2 = 58,261.47 ms`。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../imgs/pg_duckdb_sf10_tuning_dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../../imgs/pg_duckdb_sf10_tuning_light.svg" />
    <img src="../../imgs/pg_duckdb_sf10_tuning_light.svg" width="760" alt="pg_duckdb TPC-H SF10 tuning progression, parameter sensitivity curves, and per-query breakdown" />
  </picture>
</p>

## 关键敏感度结论（7 查询子集：`Q1,Q3,Q9,Q12,Q17,Q18,Q21`）

- **`threads_for_postgres_scan = 2` 是唯一甜点：** `t=1` 走单线程 `ScanSingleTuple` 全局锁内转换（`59.56s`），`t=2` 最优（`38.24s..40.15s`），`t=3/4/6/8` 因全局锁争用回退至 `42.6s -> 50.1s -> 59.3s -> 60.3s`。
- **`max_workers_per_postgres_scan` 受 `max_parallel_workers` 制约：** `mpw=12` 时 `w=4..6` 最稳（`38.2s..38.6s`），更高 `w` 会导致小表先占光 worker（如 Q18 `customer` 占 8 个、`lineitem` 仅剩 4 个）；抬高 `mpw=32` 后 `w=14` 达到 `37.27s`。
- **`duckdb.threads = 10`：** 精确对齐 10 颗 P-core（`38.17s`）；`-1`（14 核）引入 4 颗 E-core 拖慢栅栏（`39.50s`），`12` 触发页面压缩抖动。
- **DuckDB 内部开关与 PG 会话项：** `preserve_insertion_order=false`（`38.84s`）与 `scheduler_process_partial=true`（`38.01s`）组合降至 `37.29s`；`allocator_background_threads` 无叠加收益；`max_memory` 超过 `8GB`（Tier 1）无收益；PG `jit=off` 略负向，`work_mem=256MB` 无明显影响。
- **Tier 2 服务端：** 热页下 `io_method=sync` 比 `worker` 省去 IPC 往返（子集 `37.27s -> 35.53s`）；`shared_buffers` 从 `14GB/8GB` 降至 `512MB` 避免双缓存与 macOS 页面压缩，子集进一步降至 **`34.27s`**（`vm_stat` 压缩页 `-586`）。

## 架构瓶颈根因

1. **`GlobalProcessLock` + 32 行微批（`postgres_scan.cpp`）：** `t > 1` 时每 32 个 `MinimalTuple` 都要竞争进程全局递归互斥锁；`t = 1` 则把整块 `SlotGetAllAttrs` 与类型转换压在锁内单线程执行。
2. **PG 并行 worker 池抢占（`postgres_table_reader.cpp`）：** 每个扫描算子独立申请 `min(max_workers_per_postgres_scan, max_parallel_workers)` 个 worker，低 `mpw` 下大表易被饿死。
3. **热页 `sync` + 小 `shared_buffers`：** 瓶颈在跨进程 `shm_mq` 元组拷贝与锁争用，不在异步 I/O。

## 推荐复现配置（Tier 2）

> `duckdb.max_memory` / `duckdb.threads` 等带初始化检查的 GUC 必须在首次触发 DuckDB 初始化（如 `duckdb.raw_query()`）**之前**设置。

```sql
-- PG 服务端: -c shared_preload_libraries=pg_duckdb -c shared_buffers=512MB
--   -c max_parallel_workers=32 -c max_parallel_workers_per_gather=32 -c max_worker_processes=96
--   -c io_method=sync -c effective_io_concurrency=64 -c io_combine_limit=128kB
SET duckdb.force_execution = true;
SET duckdb.max_memory = 12288;
SET duckdb.threads = 10;
SET duckdb.max_workers_per_postgres_scan = 14;
SET duckdb.threads_for_postgres_scan = 2;
SELECT duckdb.raw_query('SET preserve_insertion_order=false');
SELECT duckdb.raw_query('SET scheduler_process_partial=true');
```
