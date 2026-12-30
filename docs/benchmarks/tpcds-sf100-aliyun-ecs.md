# TPC-DS SF100 — Aliyun ECS (`tpcds`, 103 SQL Statements)

> Back to [Benchmark Results](README.md)

Project-run benchmark on unindexed, analyzed PostgreSQL `18.7` UTF-8 heap tables. These are not audited TPC results, and query completion alone does not establish result-set correctness.

| Metric | Value |
|---|---|
| Engine | `pg_yaap v0.0.7` (`yaap_jit=true`, LLVM JIT enabled) |
| Completed | **103 / 103** statements (0 errors, 0 timeouts; `300s` `statement_timeout`) |
| Total query time (DB / Wall) | **373.06 s** (`373,057.05 ms`) / `374.23 s` (`374,230.29 ms`) |
| Total excluding `Q67` (102 statements) | **273.04 s** (`273,035.75 ms`) |
| Dataset size | `107 GB` main relations (`13,969,180` blocks, 25 tables), `108 GB` `PGDATA`, loaded via `tpcgen-cli 4.0.0` (`--jobs 16`) |
| Prewarm | All 25 tables prewarmed into `136GB shared_buffers` via `pg_prewarm` (`29 s`) |

## Environment & Configuration

- **Host:** Aliyun ECS, `AMD EPYC 9T34` (2 × 32 physical cores, 1 thread/core, 64 guest-visible CPUs, NUMA `0-31` / `32-63`), `256 GB` RAM (`247 GiB` OS-visible), `0B` swap, Alibaba Cloud Linux 4, Docker `24.0.9`, `492G` NVMe ext4.
- **Image:** `crpi-9ia94hsbbkz1szy1.cn-shanghai.personal.cr.aliyuncs.com/yaap/pg_yaap:v0.0.7` (`sha256:e806ea6a6f61fe08d3d7b12b9217c565bbc922744cefb3b60f30a9c760a99b8a`, PostgreSQL `18.7`, `tpcgen-cli 4.0.0`).
- **PostgreSQL & `pg_yaap` settings:** `shared_buffers=136GB`, `max_worker_processes=96`, `max_parallel_workers=64`, `io_method=worker`, `io_workers=8`, `--shm-size=96g`, `pg_yaap.parallel_max_workers=56`, `pg_yaap.memory_limit='64GB'`, `pg_yaap.numeric_mode='bounded'`, `runs=1` (no separate warmup pass; data fully prewarmed in `shared_buffers`).
- **Note:** This run is `pg_yaap` only (`pg_duckdb` was not run on TPC-DS SF100). A `v0.0.7` TPC-H SF100 prewarmed `runs=1` check on the same host also completed `22/22` in `56.25 s` (no warmup pass, `io_method=worker`, `130G` `PGDATA`).

## Bottleneck Note (`Q67` & `Q51`)

Follow-up `EXPLAIN (ANALYZE)` scaling checks (`w=8` / `16` / `56`) on the same host showed a contention bug in `v0.0.7`:

- **`Q67`** regressed from `48.67 s` (`w=8`) and `50.65 s` (`w=16`) to **`98.80 s`** (`w=56`) — nearly `27%` of the `373.06 s` suite total — due to `EvictCompletedGlobalHashAggPartitions` calling `YaapSharedSegmentArenaReleaseFreePayloads` on every `Combine` step (`O(N_free)` linear scan under a single global `SpinLock`), even when resident bytes were well under the `64GB` limit.
- **`Q51`** plateaued at `36.74 s` (`w=8`) / `32.45 s` (`w=16`) / `33.09 s` (`w=56`) due to the same `Combine` spinlock contention in `P6`/`P11`, plus repeated large `ORDER` passes over `26M+` rows.

The segment-arena freelist scan bug is fixed separately on `HEAD`; the numbers below remain the unmodified **`v0.0.7`** measurements.

## Per-Query Results (`v0.0.7`, `w=56`, `ms`)

| Query | Rows | `pg_yaap` (`ms`) | Wall (`ms`) | Query | Rows | `pg_yaap` (`ms`) | Wall (`ms`) |
|---|---:|---:|---:|---|---:|---:|---:|
| `Q01` | 100 | 871.45 | 877.82 | `Q51` | 100 | 34,611.50 | 34,619.35 |
| `Q02` | 2,513 | 1,375.75 | 1,385.95 | `Q52` | 100 | 453.24 | 460.25 |
| `Q03` | 100 | 532.02 | 539.55 | `Q53` | 100 | 467.37 | 473.99 |
| `Q04` | 100 | 15,142.07 | 15,150.26 | `Q54` | 10 | 13,312.11 | 13,318.62 |
| `Q05` | 100 | 3,182.08 | 3,214.00 | `Q55` | 100 | 467.43 | 475.82 |
| `Q06` | 52 | 2,152.62 | 2,158.85 | `Q56` | 100 | 862.06 | 869.52 |
| `Q07` | 100 | 712.28 | 718.73 | `Q57` | 100 | 3,159.13 | 3,166.29 |
| `Q08` | 10 | 755.07 | 761.70 | `Q58` | 100 | 1,193.50 | 1,200.81 |
| `Q09` | 1 | 985.17 | 991.48 | `Q59` | 100 | 1,906.37 | 1,914.53 |
| `Q10` | 100 | 913.95 | 920.26 | `Q60` | 100 | 1,153.39 | 1,161.14 |
| `Q11` | 100 | 10,396.50 | 10,403.38 | `Q61` | 1 | 74.34 | 81.93 |
| `Q12` | 100 | 727.33 | 735.78 | `Q62` | 100 | 429.14 | 435.88 |
| `Q13` | 1 | 585.80 | 593.31 | `Q63` | 100 | 477.73 | 485.13 |
| `Q14a` | 100 | 5,040.91 | 5,048.58 | `Q64` | 311 | 3,759.56 | 3,769.08 |
| `Q14b` | 100 | 10,353.69 | 10,360.97 | `Q65` | 100 | 2,824.70 | 2,832.31 |
| `Q15` | 100 | 1,125.15 | 1,131.90 | `Q66` | 15 | 1,150.31 | 1,158.46 |
| `Q16` | 1 | 722.56 | 728.81 | `Q67` | 100 | 100,021.30 | 100,029.26 |
| `Q17` | 43 | 1,518.06 | 1,524.62 | `Q68` | 100 | 691.31 | 698.61 |
| `Q18` | 100 | 1,752.56 | 1,759.88 | `Q69` | 100 | 838.38 | 844.64 |
| `Q19` | 100 | 598.18 | 606.23 | `Q70` | 20 | 953.96 | 960.27 |
| `Q20` | 100 | 793.50 | 801.36 | `Q71` | 69,886 | 2,378.96 | 2,536.13 |
| `Q21` | 100 | 528.30 | 535.77 | `Q72` | 100 | 3,470.40 | 3,476.48 |
| `Q22` | 100 | 2,042.09 | 2,049.72 | `Q73` | 133 | 439.06 | 446.47 |
| `Q23a` | 1 | 15,565.38 | 15,572.70 | `Q74` | 100 | 9,351.56 | 9,358.96 |
| `Q23b` | 25 | 16,459.30 | 16,466.28 | `Q75` | 100 | 4,894.42 | 4,900.84 |
| `Q24a` | 13 | 1,160.94 | 1,168.35 | `Q76` | 100 | 2,105.29 | 2,111.64 |
| `Q24b` | 1 | 1,045.20 | 1,051.65 | `Q77` | 100 | 1,029.27 | 1,036.44 |
| `Q25` | 13 | 1,342.06 | 1,348.63 | `Q78` | 100 | 8,189.48 | 8,197.00 |
| `Q26` | 100 | 618.22 | 624.89 | `Q79` | 100 | 1,192.41 | 1,200.40 |
| `Q27` | 100 | 869.14 | 875.84 | `Q80` | 100 | 2,381.18 | 2,388.46 |
| `Q28` | 1 | 3,162.68 | 3,168.99 | `Q81` | 100 | 1,356.22 | 1,364.50 |
| `Q29` | 27 | 1,201.67 | 1,209.26 | `Q82` | 18 | 726.25 | 734.20 |
| `Q30` | 100 | 1,274.69 | 1,282.00 | `Q83` | 100 | 461.85 | 469.23 |
| `Q31` | 275 | 2,332.78 | 2,339.85 | `Q84` | 100 | 267.29 | 274.86 |
| `Q32` | 1 | 573.11 | 579.28 | `Q85` | 71 | 767.55 | 774.62 |
| `Q33` | 100 | 1,282.22 | 1,288.38 | `Q86` | 100 | 701.53 | 709.09 |
| `Q34` | 12,953 | 642.62 | 678.93 | `Q87` | 1 | 6,898.21 | 6,905.32 |
| `Q35` | 100 | 3,210.84 | 3,217.18 | `Q88` | 1 | 2,001.26 | 2,008.25 |
| `Q36` | 100 | 795.00 | 801.61 | `Q89` | 100 | 1,903.33 | 1,909.96 |
| `Q37` | 5 | 634.04 | 640.30 | `Q90` | 1 | 370.99 | 377.07 |
| `Q38` | 1 | 8,310.74 | 8,317.33 | `Q91` | 30 | 447.54 | 454.67 |
| `Q39a` | 5,212 | 1,629.01 | 1,653.54 | `Q92` | 1 | 415.95 | 422.97 |
| `Q39b` | 132 | 1,656.66 | 1,663.54 | `Q93` | 100 | 750.21 | 757.23 |
| `Q40` | 100 | 1,856.18 | 1,864.05 | `Q94` | 1 | 562.24 | 569.43 |
| `Q41` | 100 | 90.04 | 97.80 | `Q95` | 1 | 4,444.46 | 4,451.66 |
| `Q42` | 11 | 438.72 | 445.14 | `Q96` | 1 | 366.19 | 373.90 |
| `Q43` | 100 | 639.41 | 646.26 | `Q97` | 1 | 4,114.42 | 4,121.72 |
| `Q44` | 0 | 711.25 | 717.97 | `Q98` | 30,573 | 954.82 | 1,176.05 |
| `Q45` | 100 | 1,793.26 | 1,799.25 | `Q99` | 100 | 620.91 | 628.40 |
| `Q46` | 100 | 1,327.48 | 1,335.07 | | | | |
| `Q47` | 100 | 3,913.42 | 3,921.03 | | | | |
| `Q48` | 1 | 625.85 | 632.25 | | | | |
| `Q49` | 100 | 1,084.06 | 1,090.45 | | | | |
| `Q50` | 100 | 1,633.91 | 1,641.74 | | | | |
| **Total (103/103)** | — | **373,057.05** (`373.06 s`) | **374,230.29** (`374.23 s`) | | | | |
