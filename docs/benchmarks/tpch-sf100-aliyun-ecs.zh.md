# TPC-H SF100 阿里云 ECS 四趟对比测试报告

> [English report](tpch-sf100-aliyun-ecs.md) · 返回 [Benchmark Index](README.md) · 复现脚本：[`scripts/bench_sf100_4pass.sh`](../../scripts/bench_sf100_4pass.sh)

项目自测报告（非 TPC 审计结果），在同一份无二级索引的 PostgreSQL 原生 UTF-8 堆表上对比 `pg_yaap` 与 `pg_duckdb`。四趟均在 `300s` 超时内完成 `22/22`；脚本 PASS 仅表示无报错/超时，不验证结果集正确性。

| 缓存状态 | `pg_yaap` | `pg_duckdb` | 总耗时加速比 | 逐查询几何均值 |
|---|---:|---:|---:|---:|
| 热缓存（Warm） | **50.80 s** | 806.50 s | **15.88×** | 11.40× |
| 冷启动（Cold） | **414.91 s** | 1,072.03 s | **2.58×** | 6.10× |

总耗时加速比为 `sum(pg_duckdb) / sum(pg_yaap)`，不含启动、导数与显式预热。

## 环境与数据集

- **宿主机：** 阿里云 ECS，`AMD EPYC 9T34`（2 × 32 核，单线程/核，64 个来宾可见 CPU，NUMA `0-31` / `32-63`），`243 GiB` RAM，`Swap: 0B`，Alibaba Cloud Linux 4，Docker `24.0.9`，ext4 NVMe（`492G` 总量，导数后剩余 `339G`）。
- **镜像与组件：** `crpi-9ia94hsbbkz1szy1.cn-shanghai.personal.cr.aliyuncs.com/yaap/pg_yaap:v0.0.4`（`sha256:d385b963b384c20c824f7f931b6357595af93ff40ac4cb91586904f5172bc750`，提交 `73fda70` / tag `v0.0.4`；VPC 内网 ACR 地址，未核实公开可访问性及与 GHCR `main` 一致性）。PostgreSQL `18.7`，`yaap_llvmjit.so`（LLVM `19.1`，`yaap_jit_available() = t`），DuckDB `v2.0.1` + `pg_duckdb`（扩展版本未记录）。
- **数据集（[`docker/tpch/schema.sql`](../../docker/tpch/schema.sql)，`load-tpch --sf 100`，`2258s`，`PGDATA` 约 `129.08 GiB`，无任何索引，仅 `VACUUM ANALYZE`）：** `lineitem` `600,037,902` 行（`88 GB` / `11,552,592` blocks）、`orders` `150M`（`20 GB`）、`partsupp` `80M`（`13 GB`）、`part` `20M`（`3.2 GB`）、`customer` `15M`（`2.8 GB`）、`supplier` `1M`（`173 MB`）、`nation` `25`（`8 KB`）、`region` `5`（`8 KB`）。

## 方法与配置

四趟共享同一份 `PGDATA`，每趟在全新 `--rm` 容器内启停 PG；切换前用 `DROP EXTENSION ... CASCADE` 卸载对手扩展，并断言 `shared_preload_libraries` 与 `pg_extension` 仅含当前引擎。

- **冷启动：** `pg_ctl -m fast -w stop` → 对 `PGDATA` 全部文件执行 `fsync + POSIX_FADV_DONTNEED` → `sync && echo 3 > /proc/sys/vm/drop_caches`（实测 `buff/cache` 降至 `258–260 MiB`）。不执行 `pg_prewarm`，Q01 `EXPLAIN` 延后至 Q22 后；后续查询仍可能命中前面读取的页面，清缓存效果取决于宿主机权限。
- **全预热：** 对 8 张表执行 `pg_prewarm(tbl, 'buffer', 'main')` 装入 `136GB shared_buffers`（未记录驻留率审计）。Q01 `EXPLAIN` 确认分别走 `Planner: YAAP optimizer` + `yaap_llvmjit` 或 `Custom Scan (DuckDBScan)`（未逐条检查 22 条计划）。

| 配置项 | `pg_yaap`（Cold & Warm） | `pg_duckdb`（Cold & Warm） |
|---|---|---|
| 共享 PG 参数 | `shared_buffers=136GB`、`io_method=sync`、`--shm-size=96g`、`statement_timeout=300s` | 同左 |
| 并发参数 | `parallel_max_workers=56`（`v0.0.4` 含已移除的 `leader_participation=on`） | `threads=64`、`max_workers_per_postgres_scan=16`、`threads_for_postgres_scan=16` |
| 内存限制 | `pg_yaap.memory_limit='64GB'`（共享算子载荷预算） | `duckdb.max_memory=49152`（48 GiB，语义不同） |
| 模式开关 | `pg_yaap.enabled=on`、`pg_yaap.jit=auto` | `duckdb.force_execution=true` |

### `pg_duckdb` Q01 扫档（`shared_buffers=136GB`, `io_method=sync`, `max_memory=49152`）

初始 `180s` 超时低于冷盘 Q01 耗时（`243.09 s`），遂统一调至 `300s`。`60/16/16` 下 Q01（`46.57 s`）开启 16 个 PG 并行扫描 worker，累计线程时间为 `Table Scan 707.19s`、`Hash Group By 24.21s`、`Projection 11.48s`（非墙钟耗时）。扫档选出 `64/16/16`（仅基于 Q01，不保证全局最优）：

| 排名 | `threads` | `scan_workers` | `scan_threads` | Q01 耗时 |
|---:|---:|---:|---:|---:|
| **#1（选定）** | **64** | **16** | **16** | **`45.82 s`** *(复测 `40.91 s`)* |
| #2 | 64 | 48 | 16 | `47.85 s` |
| #3 | 64 | 8 | 16 | `48.11 s` |
| #4 | 64 | 32 | 16 | `49.05 s` |
| #5 | 32 | 16 | 16 | `49.48 s` |
| #6 | 64 | 64 | 16 | `50.76 s` |
| #7 | 64 | 16 | 8 | `51.19 s` |
| #8 | 32 | 32 | 32 | `51.67 s` |
| #9 | 64 | 64 | 32 | `52.92 s` |
| #10 | 64 | 64 | 48 | `55.28 s` |
| #11 | 64 | 64 | 64 | `55.29 s` |
| #12 | 64 | 16 | 4 | `65.63 s` |
| 超时 | 64 | 0 | 16 | `> 180 s` |

首轮补充点：`48/16/12` → `49.15 s`；`60/16` 搭配 `scan_threads=12/16/24/32` → `50.22 / 48.51 / 49.13 / 51.54 s`。

## 全量 22 条查询成绩（`ms`）

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../imgs/tpch_sf100_ecs_dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../../imgs/tpch_sf100_ecs_light.svg" />
    <img src="../../imgs/tpch_sf100_ecs_light.svg" width="760" alt="TPC-H SF=100 阿里云 ECS 64核 EPYC 22条查询四趟耗时柱状图（Warm: 50.80s vs 806.50s 15.88×；Cold: 414.91s vs 1072.03s 2.58×）" />
  </picture>
</p>

| Query | `cold_yaap` | `warm_yaap` | `cold_duckdb` | `warm_duckdb` | Cold (`D/Y`) | Warm (`D/Y`) |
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
| **PASS** | **22/22** | **22/22** | **22/22** | **22/22** | — | — |
| **TOTAL** | **414.91 s** | **50.80 s** | **1,072.03 s** | **806.50 s** | **2.58×** *(几何均值 **6.10×**)* | **15.88×** *(几何均值 **11.40×**)* |

## 关键结论与局限

- **全预热（Warm）：** `pg_yaap` `50.80 s` vs `pg_duckdb` `806.50 s`（**`15.88×`**，几何均值 `11.40×`），突出查询包括 Q17（`113.43×`）、Q08（`33.07×`）、Q21（`27.68×`）、Q01（`27.13×`）、Q05（`24.28×`）。
- **冷启动（Cold）：** Q01 两者均约 `243 s`（共享磁盘 I/O 瓶颈）；Q01–Q03 占 `pg_yaap` 冷启动总耗时的 `85.9%`（`356.40 s`），Q04–Q22 则为 `58.51 s` vs `686.70 s`（`11.74×`）。
- **剖析局限：** Q01 profile 中扫描路径累计算子时间高，但扫描集成、元组转换、同步、执行计划与并行效率各自占比需进一步剖析，不能仅据此推断 Q17 差异原因；仓库未保留四份原始 JSON 日志，脚本亦未做结果集正确性校验（差分测试见[测试指南](../testing.md)）。

## 复现方式

> **警告：** 仅在专用测试机和隔离 `PGDATA` 上运行。脚本会重启 PG、执行 `DROP EXTENSION ... CASCADE`、清理宿主机页缓存、初始化/导数并清空临时目录；部分容器使用 `seccomp=unconfined`（可用空间低于 `280 GiB` 会警告）。

上述参数均为 [`scripts/bench_sf100_4pass.sh`](../../scripts/bench_sf100_4pass.sh) 默认值（复用已有数据时追加 `SKIP_LOAD=1`；`main` 为可变开发镜像，不保证复现历史 `v0.0.4` 二进制）：

```bash
IMAGE=ghcr.io/yuuch/pg_yaap:main BASE_DIR="$PWD/yaap_sf100_bench" ./scripts/bench_sf100_4pass.sh
```
