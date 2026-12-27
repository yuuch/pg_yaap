# TPC-H SF100 on Aliyun ECS: Native PostgreSQL Heap Benchmark

[中文报告](tpch-sf100-aliyun-ecs.zh.md) · [Benchmark index](README.md) · [Four-pass script](../../scripts/bench_sf100_4pass.sh)

## 1. Executive Summary

This project-run benchmark compares pg_yaap and pg_duckdb on the same native PostgreSQL heap dataset. It is not an audited TPC result. The four runs each reported 22 completed queries within the 300-second per-statement timeout. Completion is not result-set verification.

| Cache state | pg_yaap | pg_duckdb | Suite speedup | Per-query geometric mean |
|---|---:|---:|---:|---:|
| Warm | 50.80 s | 806.50 s | 15.88× | 11.40× |
| Cold start | 414.91 s | 1,072.03 s | 2.58× | 6.10× |

Suite speedup is the ratio of sums of query elapsed times; the geometric mean uses the per-query ratios. Startup, loading and explicit prewarming are excluded.

## 2. Hardware and Software Environment

The Aliyun ECS guest reported an AMD EPYC 9T34 with 64 visible CPUs, two sockets of 32 cores and one thread per core, 243 GiB RAM and no swap. The host ran Alibaba Cloud Linux 4 and Docker 24.0.9; the ext4 NVMe volume had 492G total and 468G available before loading.

The tested ACR image was `crpi-9ia94hsbbkz1szy1.cn-shanghai.personal.cr.aliyuncs.com/yaap/pg_yaap:v0.0.4`, digest `sha256:d385b963b384c20c824f7f931b6357595af93ff40ac4cb91586904f5172bc750`, associated with commit `73fda70` and tag `v0.0.4`. Its public availability has not been established, and equivalence to the mutable GHCR `main` tag has not been verified. The image used PostgreSQL 18.7, DuckDB v2.0.1 and pg_duckdb (extension version not recorded). `yaap_llvmjit.so` used LLVM 19.1 and `yaap_jit_available()` returned true.

## 3. Dataset and Storage Layout

All eight TPC-H tables were unindexed native PostgreSQL UTF8 heaps, loaded once with `load-tpch --sf 100` and analyzed. SF100 is the logical scale factor, not a heap-size claim. Loading took 2,258 s; PGDATA occupied about 129.08 GiB. The volume had 339G free after loading.

| Table | Rows | Approximate table size / observed blocks |
|---|---:|---:|
| lineitem | 600,037,902 | 88 GB / 11,552,592 blocks |
| orders | 150,000,000 | 20 GB |
| partsupp | 80,000,000 | 13 GB |
| part | 20,000,000 | 3.2 GB |
| customer | 15,000,000 | 2.8 GB |
| supplier | 1,000,000 | 173 MB |
| nation | 25 | 8,192 bytes |
| region | 5 | 8,192 bytes |

## 4. Benchmark Methodology

The four passes shared the same PGDATA, each starting PostgreSQL in a fresh disposable container. The runner removed the other extension with `DROP EXTENSION ... CASCADE`, preloaded only the measured engine, and checked extension isolation. It checked the selected engine's Q01 plan, not every query's plan.

For cold starts, PostgreSQL was stopped, PGDATA files were synced and advised with `POSIX_FADV_DONTNEED`, and the host ran `sync` and `drop_caches`; reported host cache was 258–260 MiB before startup. No explicit prewarming was performed and Q01 EXPLAIN was deferred until after Q22. Subsequent queries can benefit from pages read by earlier queries; cache eviction depends on host privileges.

For warm runs, all eight main table forks were explicitly prewarmed into 136GB of shared buffers. The record does not include a page-residency measurement. Warm Q01 EXPLAIN showed the YAAP optimizer and LLVM JIT provider, or DuckDB's custom scan respectively.

## 5. Engine Configuration and Tuning

Both engines used `shared_buffers=136GB`, `io_method=sync`, `--shm-size=96g`, and `statement_timeout=300s`, with independently selected engine parameters. YAAP used 56 workers, leader participation (note: the `pg_yaap.leader_participation` GUC present in `v0.0.4` has since been removed), `pg_yaap.memory_limit=64GB` and `pg_yaap.jit=auto`; pg_duckdb used 64 threads, 16 PostgreSQL scan workers, 16 scan threads and `duckdb.max_memory=49152` (48 GiB). These memory limits have different semantics and are not directly equivalent.

The initial 180 s timeout was too short for the 243.09 s cold YAAP Q01. A Q01 parameter sweep then selected 64/16/16; it does not establish a workload-wide optimum. For `threads=60, scan_workers=16, scan_threads=16`, Q01 took 46.57 s. The profile reported 16 PostgreSQL parallel scan workers, 707.19 s cumulative Table Scan thread time, 24.21 s cumulative Hash Group By time and 11.48 s across two projections. These are cumulative thread times, not query wall-clock durations.

The warm Q01 sweep held `shared_buffers=136GB`, `io_method=sync`, and `duckdb.max_memory=49152`:

| Rank | `duckdb.threads` | `max_workers_per_postgres_scan` | `threads_for_postgres_scan` | Q01 time |
|---:|---:|---:|---:|---:|
| **#1 (selected)** | **64** | **16** | **16** | **`45.82 s`** |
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
| Timeout | 64 | 0 | 16 | `Query cancelled (>180s)` |

A repeat of the selected configuration after another warmup measured 40.91 s. Additional initial measurements were 49.15 s at 48/16/12, and 50.22 / 48.51 / 49.13 / 51.54 s at 60/16 with scan threads 12 / 16 / 24 / 32 respectively. The chosen 64/16/16 configuration and 300 s timeout were used for the final pg_duckdb passes.

## 6. Complete Query Results

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../imgs/tpch_sf100_ecs_dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../../imgs/tpch_sf100_ecs_light.svg" />
    <img src="../../imgs/tpch_sf100_ecs_light.svg" width="760" alt="TPC-H SF100 Aliyun ECS 64-core EPYC per-query four-pass runtime comparison (Warm: 50.80s vs 806.50s 15.88x; Cold: 414.91s vs 1072.03s 2.58x)" />
  </picture>
</p>

Times are milliseconds except the totals. D/Y is the pg_duckdb time divided by the YAAP time.

| Query | `cold_yaap` (ms) | `warm_yaap` (ms) | `cold_duckdb` (ms) | `warm_duckdb` (ms) | Cold speedup (`D/Y`) | Warm speedup (`D/Y`) |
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
| **TOTAL** | **414.91 s** | **50.80 s** | **1,072.03 s** | **806.50 s** | **2.58×** *(geomean **6.10×**)* | **15.88×** *(geomean **11.40×**)* |


## 7. Observations and Limitations

Cold Q01 took approximately 243 s on both engines, consistent with a shared storage I/O bottleneck; after prewarming it took 1.81 s on YAAP and 49.14 s on pg_duckdb. The first three queries account for approximately 85.9% of YAAP's cold-start suite time. The remaining 19 took 58.51 s on YAAP and 686.70 s on pg_duckdb. Storage I/O can mask engine differences.

The Q01 profile shows substantial cumulative time in the PostgreSQL table-scan path. Scan integration, tuple conversion, synchronization, plan differences and parallel efficiency are possible contributors, requiring further profiling. In particular, the Q17 ratio alone does not establish its cause.

A PASS indicates completion without a reported SQL error or timeout; the timing script alone does not establish result-set correctness for this run. Differential correctness testing is separate; see [testing](../testing.md). The runner's output parsing also has limitations, including unchecked process exit status and potentially treating a missing timing line as zero; inspect the script before relying on a new run.

## 8. Reproduction

> **Warning**
>
> Run the four-pass benchmark only on a dedicated test machine with an isolated PostgreSQL data directory. The runner restarts PostgreSQL, changes extension state with `DROP EXTENSION ... CASCADE`, may evict host filesystem caches, initializes or imports data, clears its temporary directory and uses `seccomp=unconfined` for some containers. Do not use a production data directory or a shared production server.

The reference environment is Linux x86_64, 64 guest-visible CPUs, 256 GiB-class RAM, Docker and host privileges for the documented cold-cache procedure. Data generation and loading require additional temporary disk space beyond the approximately 129 GiB final PGDATA; the script warns below 280 GiB free. If host cache eviction cannot run, report the actual cache-clearing procedure.

The following tests the current development image; `main` is mutable and is not a reproduction of the recorded binary:

```bash
IMAGE=ghcr.io/yuuch/pg_yaap:main \
BASE_DIR="$PWD/yaap_sf100_bench" \
./scripts/bench_sf100_4pass.sh
```

The ACR digest above identifies the recorded image, but its public access and equivalence to a public GHCR digest are unverified. Exact binary reproducibility is therefore not established. The original explicit configuration and tuning record remain in the [Chinese report](tpch-sf100-aliyun-ecs.zh.md).

## 9. Raw Results and Validation

The per-query table above records the available timings; the original four raw JSON logs were not found in the repository. Successful execution is not a correctness comparison. The runner also does not independently validate result sets or establish the actual execution engine for all 22 queries.
