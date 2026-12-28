# TPC-H SF100 on Aliyun ECS: Native PostgreSQL Heap Benchmark

[中文报告](tpch-sf100-aliyun-ecs.zh.md) · [Benchmark index](README.md) · [Four-pass script](../../scripts/bench_sf100_4pass.sh)

Project-run comparison of `pg_yaap` and `pg_duckdb` on the same unindexed native PostgreSQL UTF8 heap dataset (not an audited TPC result). All four runs completed 22/22 queries within a `300s` per-statement timeout; completion does not verify result-set equivalence.

| Cache state | `pg_yaap` | `pg_duckdb` | Suite speedup | Per-query geomean |
|---|---:|---:|---:|---:|
| Warm | **50.80 s** | 806.50 s | **15.88×** | 11.40× |
| Cold start | **414.91 s** | 1,072.03 s | **2.58×** | 6.10× |

Suite speedup is `sum(pg_duckdb) / sum(pg_yaap)`; startup, loading, and explicit prewarming are excluded.

## Environment & Dataset

- **Host:** Aliyun ECS, `AMD EPYC 9T34` (64 guest-visible CPUs, 2 × 32 cores, 1 thread/core), `243 GiB` RAM, `0 B` swap, Alibaba Cloud Linux 4, Docker `24.0.9`, ext4 NVMe (`492G` total, `339G` free post-load).
- **Image / Engines:** `crpi-9ia94hsbbkz1szy1.cn-shanghai.personal.cr.aliyuncs.com/yaap/pg_yaap:v0.0.4` (`sha256:d385b963b384c20c824f7f931b6357595af93ff40ac4cb91586904f5172bc750`, commit `73fda70` / tag `v0.0.4`; private ACR address, public access and equivalence to mutable GHCR `main` unverified). PostgreSQL `18.7`, `yaap_llvmjit.so` (LLVM `19.1`, `yaap_jit_available() = true`), DuckDB `v2.0.1` + `pg_duckdb` (extension version not recorded).
- **Dataset (`load-tpch --sf 100`, `2,258 s`, ~`129.08 GiB` PGDATA, zero indexes, `VACUUM ANALYZE`):** `lineitem` 600,037,902 rows (`88 GB`, `11,552,592` blocks), `orders` 150M (`20 GB`), `partsupp` 80M (`13 GB`), `part` 20M (`3.2 GB`), `customer` 15M (`2.8 GB`), `supplier` 1M (`173 MB`), `nation` 25 (`8 KB`), `region` 5 (`8 KB`).

## Methodology & Configuration

Each of the four passes starts PostgreSQL in a fresh disposable container over the shared `PGDATA`, drops the other extension with `DROP EXTENSION ... CASCADE`, and preloads only the measured engine.

- **Cold start:** Stop PG, `fsync` + `POSIX_FADV_DONTNEED` all `PGDATA` files, then `sync && echo 3 > /proc/sys/vm/drop_caches` (`buff/cache` reduced to `258–260 MiB`). No prewarming; Q01 `EXPLAIN` deferred until after Q22. Later queries may benefit from pages cached by earlier queries; eviction depends on host privileges.
- **Warm:** Explicitly `pg_prewarm(tbl, 'buffer', 'main')` all 8 tables into `136GB` `shared_buffers` (no page-residency audit recorded). Q01 `EXPLAIN` confirmed the YAAP optimizer + LLVM JIT or `DuckDBScan` respectively (not every query's plan was checked).

| Setting | `pg_yaap` (Cold & Warm) | `pg_duckdb` (Cold & Warm) |
|---|---|---|
| Shared PG | `shared_buffers=136GB`, `io_method=sync`, `--shm-size=96g`, `statement_timeout=300s` | Same |
| Concurrency | `parallel_max_workers=56` (`leader_participation=on` in `v0.0.4`, later removed) | `threads=64`, `max_workers_per_postgres_scan=16`, `threads_for_postgres_scan=16` |
| Memory limit | `pg_yaap.memory_limit='64GB'` (shared payload budget) | `duckdb.max_memory=49152` (48 GiB; different semantics) |
| Mode | `pg_yaap.enabled=on`, `pg_yaap.jit=auto` | `duckdb.force_execution=true` |

### `pg_duckdb` Q01 Parameter Sweep (`shared_buffers=136GB`, `io_method=sync`, `max_memory=49152`)

The initial `180s` timeout was too short for cold Q01 (`243.09 s` on YAAP). At `60/16/16` (`46.57 s`), Q01 reported 16 parallel PG scan workers and cumulative thread times of `707.19 s` Table Scan, `24.21 s` Hash Group By, and `11.48 s` Projections (not wall-clock). The sweep selected `64/16/16` (not proven workload-optimal):

| Rank | `threads` | `scan_workers` | `scan_threads` | Q01 time |
|---:|---:|---:|---:|---:|
| **#1 (selected)** | **64** | **16** | **16** | **`45.82 s`** *(repeat: `40.91 s`)* |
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
| Timeout | 64 | 0 | 16 | `> 180 s` |

Other initial points: `48/16/12` → `49.15 s`; `60/16` with `scan_threads=12/16/24/32` → `50.22 / 48.51 / 49.13 / 51.54 s`.

## Complete Query Results (`ms`)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../imgs/tpch_sf100_ecs_dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../../imgs/tpch_sf100_ecs_light.svg" />
    <img src="../../imgs/tpch_sf100_ecs_light.svg" width="760" alt="TPC-H SF100 Aliyun ECS 64-core EPYC per-query four-pass runtime comparison (Warm: 50.80s vs 806.50s 15.88x; Cold: 414.91s vs 1072.03s 2.58x)" />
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
| **TOTAL** | **414.91 s** | **50.80 s** | **1,072.03 s** | **806.50 s** | **2.58×** *(geo **6.10×**)* | **15.88×** *(geo **11.40×**)* |

## Observations & Limitations

- Cold Q01 took ~`243 s` on both engines (storage I/O bound); Q01–Q03 represent `85.9%` of YAAP's cold total (`356.40 s`), while Q04–Q22 took `58.51 s` on YAAP vs `686.70 s` on `pg_duckdb` (`11.74×`).
- Q01's `pg_duckdb` profile shows high cumulative scan time, though isolating scan integration, tuple conversion, synchronization, plan differences, and parallelism requires further profiling; Q17's ratio alone does not establish cause.
- The original four raw JSON logs are not checked into the repo. The runner does not verify result sets, check every query's engine, or guard against unchecked exit status / missing timing lines parsed as zero; see [testing](../testing.md) for differential correctness suites.

## Reproduction

> **Warning:** Dedicated test host and isolated `PGDATA` only. The script restarts PG, runs `DROP EXTENSION ... CASCADE`, may drop host caches, initializes/imports data, clears its temp dir, and uses `seccomp=unconfined` for some containers (warns below `280 GiB` free).

All recorded settings are defaults in [`scripts/bench_sf100_4pass.sh`](../../scripts/bench_sf100_4pass.sh) (append `SKIP_LOAD=1` to reuse existing data; `main` is mutable and not the historical binary):

```bash
IMAGE=ghcr.io/yuuch/pg_yaap:main BASE_DIR="$PWD/yaap_sf100_bench" ./scripts/bench_sf100_4pass.sh
```
