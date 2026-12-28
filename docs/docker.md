# Docker & Benchmark Quick Start

Multi-architecture (`linux/amd64`, `linux/arm64`) Ubuntu 24.04 images are published to GHCR (and mirrored for `amd64` to CNB when `CNB_TOKEN` is configured) by [`.github/workflows/release.yml`](../.github/workflows/release.yml) in two variants:

- **Full (`:latest`, `:main`, `:vX.Y.Z`):** PostgreSQL 18 (`io_method=worker`), release `pg_yaap` (with optional LLVM JIT), `tpcgen-cli`, TPC-H (`22` queries) & TPC-DS (`99` queries / `103` statements) runners, and `pg_duckdb` (`latest`) for 3-way comparison.
- **Slim (`:slim`, `:main-slim`, `:vX.Y.Z-slim`):** Pure PostgreSQL 18 + `pg_yaap` (no benchmark tools or `pg_duckdb`).

```bash
docker pull ghcr.io/yuuch/pg_yaap:latest   # full benchmark image
docker pull ghcr.io/yuuch/pg_yaap:slim     # pure runtime image
```

## One-Command Benchmarks

`tpch` and `tpcds` stream CSV from `tpcgen-cli --stdout` via parallel `COPY` pipes into native PG heap tables, then compare **PG 18** → **`pg_yaap`** (`--numeric-mode bounded`) → **`pg_duckdb`** with isolated restarts:

```bash
# 3-way comparison (use `tpcds` for TPC-DS)
docker run --rm --shm-size=2g ghcr.io/yuuch/pg_yaap:latest tpch --sf 1

# pg_yaap only (no restarts/comparison)
docker run --rm --shm-size=2g ghcr.io/yuuch/pg_yaap:latest tpcds --sf 1 --queries 1,3,7,14,42 --yaap-only
```

Persist loaded data for `SF >= 10` by mounting `/var/lib/postgresql/data` (subsequent runs auto-skip loading; `load-tpch` / `load-tpcds` preload without running queries):

```bash
docker volume create pg_yaap_tpch_data
docker run --rm --shm-size=4g -v pg_yaap_tpch_data:/var/lib/postgresql/data \
  ghcr.io/yuuch/pg_yaap:latest tpch --sf 10 --workers 12 --memory-limit 4GB
docker run --rm --shm-size=4g -v pg_yaap_tpcds_data:/var/lib/postgresql/data \
  ghcr.io/yuuch/pg_yaap:latest load-tpcds --sf 10 --jobs 8
```

> **Tip:** `--shm-size=2g`+ enables `posix` DSM (`/dev/shm`); if omitted (`64MB` default), the entrypoint falls back to `dynamic_shared_memory_type = mmap`.

## Persistent Server Mode

```bash
# Pure PostgreSQL 18 + pg_yaap server
docker run -d --name pg_yaap --shm-size=2g -p 5432:5432 \
  -e POSTGRES_PASSWORD=postgres ghcr.io/yuuch/pg_yaap:slim

# Full image with TPC-H SF=1 preloaded (also supports AUTO_TPCDS_SF)
docker run -d --name pg_yaap_tpch --shm-size=2g -p 5432:5432 \
  -e POSTGRES_PASSWORD=postgres -e AUTO_TPCH_SF=1 ghcr.io/yuuch/pg_yaap:latest

docker exec -it pg_yaap_tpch pg_yaap_tpch --sf 1 --yaap-only
docker exec -it pg_yaap_tpch pg_yaap_load_tpch --sf 0.1 --force
psql -h localhost -U postgres -d tpch
```

*(3-way restart comparison with `pg_duckdb` requires `docker run ... tpch` / `tpcds`, not `docker exec`.)*

## `pg_yaap_tpch` & `pg_yaap_tpcds` Options

| Option | Default | Description |
|---|---|---|
| `--sf <N>` | `1` | Scale factor (`0.01`, `0.1`, `1`, `10`, ...) |
| `--jobs <N>` | `min(nproc, 8)` | Parallel `tpcgen-cli` → `COPY` pipe streams |
| `--reload` / `--skip-load` | off | Force reload or skip data check/load |
| `--query-dir <dir>` | built-in | (`tpcds` only) Override `q01.sql..q99.sql` directory |
| `--workers <N>` | `min(nproc, 12)` | Workers across engines (`pg_yaap.parallel_max_workers`, PG gather, `duckdb.threads`) |
| `--memory-limit <size>` | auto | Engine memory limit (e.g. `1GB`, `4GB`) |
| `--numeric-mode <mode>` | `bounded` | `pg_yaap.numeric_mode` (`bounded` \| `strict`) |
| `--queries <spec>` | `all` | List/ranges (e.g. `1,6,18`, `1-10`, `14a,23b`) |
| `--runs <N>` / `--warmup` | `1` / off | Timed runs (min reported) and optional warmup for `pg_yaap` / `pg_duckdb` |
| `--timeout` / `--duckdb-timeout` / `--pg-timeout` | `120s` / same / `30s` | Per-query `statement_timeout` |
| `--compare` / `--yaap-only` | `--compare` | 3-way isolated comparison vs `pg_yaap` only (`--compare-all`/`--compare-pg`/`--no-compare`/`--no-compare-pg` aliases) |
| `--explain` / `--trace` | off | Print `EXPLAIN` or enable `client_min_messages = debug1` |
| `--output-dir <dir>` | unset | Save per-query outputs and `summary.json` |

## Local Build Options

| Target / Build Arg | Default | Description |
|---|---|---|
| `--target runtime` | `final` | Pure PG 18 + `pg_yaap` slim image |
| `WITH_TPCH` / `WITH_TPCDS` / `WITH_PG_DUCKDB` | `1` | Toggle optional components (`0` or `1`) |
| `TPCGEN_VERSION` / `PG_DUCKDB_VERSION` | `4.0.0` / `latest` | `tpcgen-cli` crate / `pg_duckdb` release tag |
| `YAAP_MARCH` | arch default | Target `-Dmarch=...` flag (e.g. `native`) |

```bash
docker build --target runtime -t pg_yaap:slim .
docker build --build-arg WITH_TPCDS=0 --build-arg WITH_PG_DUCKDB=0 -t pg_yaap:tpch-only .
```
