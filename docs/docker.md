# Docker & TPC-H Quick Start

Prebuilt multi-architecture (**`x86_64`** / Docker `linux/amd64` and **`aarch64`** / Docker `linux/arm64`) Ubuntu 24.04 images are published to GitHub Container Registry (**GHCR**) via [`.github/workflows/docker-ghcr.yml`](../.github/workflows/docker-ghcr.yml).

Users do **not** need to select an architecture manually: Docker automatically pulls the matching `x86_64` or `aarch64` image for your host machine from the same multi-arch tag.

Each image includes:
- **Ubuntu 24.04 (Noble)**
- **PostgreSQL 18** (latest PGDG `postgresql-18` release)
- **`pg_yaap`** compiled in release mode (`-O3`, LLVM JIT enabled) and preloaded via `shared_preload_libraries = 'pg_yaap'`
- **Latest DuckDB CLI** with the `tpch` extension pre-installed for offline data generation
- Built-in TPC-H schema, 22 PostgreSQL-compatible queries (`q1.sql`–`q22.sql`), and runner scripts (`pg_yaap_load_tpch`, `pg_yaap_tpch`)

---

## 1. Pull the Image

```bash
docker pull ghcr.io/yuuch/pg_yaap:latest
```

---

## 2. One-Command TPC-H Benchmark

Generate TPC-H data with DuckDB, load it into PostgreSQL 18, and run all 22 queries using both `pg_yaap` and native PostgreSQL 18 (printing a side-by-side ASCII comparison table at the end):

```bash
# Default SF=1, all 22 queries with pg_yaap vs PG 18 ASCII summary table
docker run --rm --shm-size=2g ghcr.io/yuuch/pg_yaap:latest tpch --sf 1

# Run pg_yaap only (skip native PG 18 comparison)
docker run --rm --shm-size=2g ghcr.io/yuuch/pg_yaap:latest tpch --sf 1 --no-compare-pg
```

### Persist Data Across Runs (Recommended for SF >= 10)

Mount a volume to `/var/lib/postgresql/data` so the generated TPC-H database is loaded only once:

```bash
docker volume create pg_yaap_tpch_data

# First run generates SF=10 via DuckDB, loads PostgreSQL, and runs all 22 queries
docker run --rm --shm-size=4g \
  -v pg_yaap_tpch_data:/var/lib/postgresql/data \
  ghcr.io/yuuch/pg_yaap:latest \
  tpch --sf 10 --workers 12 --memory-limit 4GB

# Subsequent runs skip data generation automatically
docker run --rm --shm-size=4g \
  -v pg_yaap_tpch_data:/var/lib/postgresql/data \
  ghcr.io/yuuch/pg_yaap:latest \
  tpch --sf 10 --workers 12 --memory-limit 4GB --queries 1,3,9,18,21
```

> **Tip (`--shm-size`):** Passing `--shm-size=2g` (or larger) allows PostgreSQL to use in-memory `posix` dynamic shared memory (`/dev/shm`). If you omit `--shm-size` (Docker defaults `/dev/shm` to `64MB`), the entrypoint automatically falls back to `dynamic_shared_memory_type = mmap` so queries still run without `/dev/shm` errors.

---

## 3. Run as a Persistent PostgreSQL Server

Start PostgreSQL 18 with `pg_yaap` enabled (optionally preloading TPC-H on startup via `AUTO_TPCH_SF`):

```bash
docker run -d --name pg_yaap --shm-size=2g \
  -p 5432:5432 \
  -e POSTGRES_PASSWORD=postgres \
  -e AUTO_TPCH_SF=1 \
  ghcr.io/yuuch/pg_yaap:latest
```

Then run TPC-H benchmarks or connect with `psql` at any time:

```bash
# Run all 22 queries inside the running container
docker exec -it pg_yaap pg_yaap_tpch --sf 1 --compare-pg

# Or only load / reload data at a different scale factor
docker exec -it pg_yaap pg_yaap_load_tpch --sf 0.1 --force

# Or connect interactively
psql -h localhost -U postgres -d tpch
```

---

## 4. `pg_yaap_tpch` Options

| Option | Default | Description |
|---|---|---|
| `--sf <N>` | `1` | TPC-H scale factor (`0.01`, `0.1`, `1`, `10`, ...) |
| `--reload` | off | Force regenerate & reload TPC-H tables |
| `--skip-load` | off | Skip automatic data check/load |
| `--workers <N>` | `min(nproc, 12)` | `pg_yaap.parallel_max_workers` |
| `--memory-limit <size>` | auto | `pg_yaap.memory_limit` (e.g. `1GB`, `4GB`) |
| `--queries <spec>` | `all` | Query list/ranges, e.g. `1,6,18` or `1-10` |
| `--runs <N>` | `1` | Timed runs per query (reports best time) |
| `--warmup` | off | Run 1 unmeasured warmup pass before timed runs |
| `--timeout <dur>` | `120s` | Per-query `statement_timeout` for `pg_yaap` |
| `--pg-timeout <dur>` | `30s` | Per-query `statement_timeout` for native PG 18 comparison |
| `--compare-pg` | on | Compare against native PG 18 and show ASCII comparison table |
| `--no-compare-pg` | off | Run `pg_yaap` only (`--yaap-only`) |
| `--explain` | off | Print `EXPLAIN` (`YAAP Physical Plan`) before each query |
| `--trace` | off | Enable `pg_yaap.trace_execution_path = on` |
| `--output-dir <dir>` | unset | Save per-query outputs and `summary.json` |

---

## 5. Build Locally

```bash
docker build -t pg_yaap:local .
docker run --rm --shm-size=2g pg_yaap:local tpch --sf 0.1 --compare-pg
```

To pin a specific DuckDB release or compiler `-march` target:

```bash
docker build \
  --build-arg DUCKDB_VERSION=v2.0.1 \
  --build-arg YAAP_MARCH=native \
  -t pg_yaap:local .
```
