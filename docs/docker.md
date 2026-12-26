# Docker & Benchmark Quick Start

Prebuilt multi-architecture (**`x86_64`** / Docker `linux/amd64` and **`aarch64`** / Docker `linux/arm64`) Ubuntu 24.04 images are published to GitHub Container Registry (**GHCR**) via [`.github/workflows/docker-ghcr.yml`](../.github/workflows/docker-ghcr.yml).

Users do **not** need to select an architecture manually: Docker automatically pulls the matching `x86_64` or `aarch64` image for your host machine from the same multi-arch tag.

Two image variants are published:

- **Full benchmark image (`:latest`, `:main`, `:vX.Y.Z`)**:
  - **Ubuntu 24.04 (Noble)** + **PostgreSQL 18** (`io_method = 'worker'` enabled by default)
  - **`pg_yaap`** compiled in release mode (`-O3`, optional LLVM JIT enabled)
  - **`tpcgen-cli`** (`tpcgen-rs`) for parallel zero-temp-disk CSV pipe streaming directly into PostgreSQL native heap tables
  - Built-in **TPC-H** (`docker/tpch`, 22 queries) and **TPC-DS** (`docker/tpcds`, 99 queries / 103 statements) schemas, loaders, and benchmark runners
  - **`pg_duckdb`** (`PG_DUCKDB_VERSION=latest`) for 3-way isolated comparison (active by default)
  - **`pg_mooncake`** (`PG_MOONCAKE_VERSION=v0.3`, prebuilt with its bundled `pg_duckdb` fork under `/opt/pg_yaap/ext_bundles/pg_mooncake`; switch cleanly via `pg_yaap_switch_ext pg_mooncake`)
- **Slim runtime image (`:slim`, `:main-slim`, `:vX.Y.Z-slim`)**:
  - Pure **Ubuntu 24.04 + PostgreSQL 18 + `pg_yaap`** (no `tpcgen-cli`, `pg_duckdb`, `pg_mooncake`, `python3`, TPC-H, or TPC-DS)

---

## 1. Pull the Image

```bash
# Full image (PostgreSQL 18 + pg_yaap + TPC-H/TPC-DS + tpcgen-cli + pg_duckdb)
docker pull ghcr.io/yuuch/pg_yaap:latest

# Slim runtime image (PostgreSQL 18 + pg_yaap only)
docker pull ghcr.io/yuuch/pg_yaap:slim
```

---

## 2. One-Command TPC-H / TPC-DS Benchmarks

Both `tpch` and `tpcds` stream CSV directly from `tpcgen-cli --stdout` into PostgreSQL native heap tables via parallel `COPY` pipes (zero intermediate staging files), then run across **native PostgreSQL 18**, **`pg_yaap`** (default `--numeric-mode bounded`), and **`pg_duckdb`** with isolated PostgreSQL restarts between engines (sharing one unified PostgreSQL server configuration with `io_method = 'worker'`):

1. **PostgreSQL 18** (`shared_preload_libraries = ''`)
2. Restart -> **`pg_yaap`** (`shared_preload_libraries = 'pg_yaap'`)
3. Restart -> **`pg_duckdb`** (`shared_preload_libraries = 'pg_duckdb'`)

```bash
# TPC-H SF=1, 3-way comparison (PG 18 -> pg_yaap -> pg_duckdb) with ASCII summary table
docker run --rm --shm-size=2g ghcr.io/yuuch/pg_yaap:latest tpch --sf 1

# TPC-H pg_yaap only without restarting or comparing
docker run --rm --shm-size=2g ghcr.io/yuuch/pg_yaap:latest tpch --sf 1 --yaap-only

# TPC-DS SF=1 (subset or all 103 statements)
docker run --rm --shm-size=2g ghcr.io/yuuch/pg_yaap:latest tpcds --sf 1 --queries 1,3,7,14,42
docker run --rm --shm-size=2g ghcr.io/yuuch/pg_yaap:latest tpcds --sf 1 --yaap-only
```

### Persist Data Across Runs (Recommended for SF >= 10)

Mount a volume to `/var/lib/postgresql/data` so the generated dataset is loaded only once:

```bash
docker volume create pg_yaap_tpch_data

# First run streams SF=10 via tpcgen-cli directly into PG heap tables, then compares all 3 engines
docker run --rm --shm-size=4g \
  -v pg_yaap_tpch_data:/var/lib/postgresql/data \
  ghcr.io/yuuch/pg_yaap:latest \
  tpch --sf 10 --workers 12 --memory-limit 4GB

# Subsequent runs skip data loading automatically
docker run --rm --shm-size=4g \
  -v pg_yaap_tpch_data:/var/lib/postgresql/data \
  ghcr.io/yuuch/pg_yaap:latest \
  tpch --sf 10 --workers 12 --memory-limit 4GB --queries 1,3,9,18,21
```

You can also pre-load without running queries via `load-tpch` or `load-tpcds`:

```bash
docker run --rm --shm-size=4g \
  -v pg_yaap_tpcds_data:/var/lib/postgresql/data \
  ghcr.io/yuuch/pg_yaap:latest \
  load-tpcds --sf 10 --jobs 8
```

> **Tip (`--shm-size`):** Passing `--shm-size=2g` (or larger) allows PostgreSQL to use in-memory `posix` dynamic shared memory (`/dev/shm`). If you omit `--shm-size` (Docker defaults `/dev/shm` to `64MB`), the entrypoint automatically falls back to `dynamic_shared_memory_type = mmap` so queries still run without `/dev/shm` errors.

---

## 3. Run as a Persistent PostgreSQL Server

Start PostgreSQL 18 with `pg_yaap` enabled (using either `:slim` for pure server deployment, or `:latest` optionally preloading TPC-H / TPC-DS on startup via `AUTO_TPCH_SF` / `AUTO_TPCDS_SF`):

```bash
# Pure PostgreSQL 18 + pg_yaap server
docker run -d --name pg_yaap --shm-size=2g \
  -p 5432:5432 \
  -e POSTGRES_PASSWORD=postgres \
  ghcr.io/yuuch/pg_yaap:slim

# Server with TPC-H SF=1 preloaded automatically
docker run -d --name pg_yaap_tpch --shm-size=2g \
  -p 5432:5432 \
  -e POSTGRES_PASSWORD=postgres \
  -e AUTO_TPCH_SF=1 \
  ghcr.io/yuuch/pg_yaap:latest
```

Then run benchmarks or connect with `psql` at any time on the full image:

```bash
# Run pg_yaap only (or pg_yaap vs PG 18) inside the running container
# (3-way restart comparison with pg_duckdb requires `docker run ... tpch` / `tpcds`)
docker exec -it pg_yaap_tpch pg_yaap_tpch --sf 1 --yaap-only

# Or only load / reload data at a different scale factor
docker exec -it pg_yaap_tpch pg_yaap_load_tpch --sf 0.1 --force

# Or connect interactively
psql -h localhost -U postgres -d tpch
```

---

## 4. `pg_yaap_tpch` & `pg_yaap_tpcds` Options

| Option | Default | Description |
|---|---|---|
| `--sf <N>` | `1` | Scale factor (`0.01`, `0.1`, `1`, `10`, ...) |
| `--jobs <N>` | `min(nproc, 8)` | Parallel `tpcgen-cli` -> `COPY` pipe streams |
| `--reload` | off | Force regenerate & reload tables |
| `--skip-load` | off | Skip automatic data check/load |
| `--query-dir <dir>` | built-in `queries/` | (`tpcds` only) Override `q01.sql..q99.sql` query directory |
| `--workers <N>` | `min(nproc, 12)` | Execution workers across engines (`pg_yaap.parallel_max_workers`, PG gather workers, `duckdb.threads`) |
| `--memory-limit <size>` | auto | Engine memory limit (e.g. `1GB`, `4GB`) mapped to `pg_yaap.memory_limit` and `duckdb.max_memory` |
| `--numeric-mode <mode>` | `bounded` | `pg_yaap.numeric_mode` policy (`bounded` or `strict`) |
| `--queries <spec>` | `all` | Query list/ranges, e.g. `1,6,18` or `1-10` (and `14a,23b` for TPC-DS) |
| `--runs <N>` | `1` | Timed runs per query for `pg_yaap` / `pg_duckdb` (reports min time) |
| `--warmup` | off | Run 1 unmeasured warmup pass for `pg_yaap` / `pg_duckdb` before timed runs |
| `--timeout <dur>` | `120s` | Per-query `statement_timeout` for `pg_yaap` |
| `--duckdb-timeout <dur>` | same as `--timeout` | Per-query `statement_timeout` for `pg_duckdb` |
| `--pg-timeout <dur>` | `30s` | Per-query `statement_timeout` for native PG 18 |
| `--compare` | on | Compare `PG 18` -> `pg_yaap` -> `pg_duckdb` with isolated restarts (`--compare-all` / `--compare-pg` aliases) |
| `--yaap-only` | off | Run `pg_yaap` only without restarts or comparisons (`--no-compare` / `--no-compare-pg` aliases) |
| `--explain` | off | Print `EXPLAIN` (`YAAP Physical Plan`) before each query |
| `--trace` | off | Enable `client_min_messages = debug1` |
| `--output-dir <dir>` | unset | Save per-query outputs and `summary.json` |

---

## 5. Build Locally (Optional Components)

`Dockerfile` supports independent optional build switches (`0` or `1`) and a slim `runtime` target:

| Build Argument / Target | Default | Description |
|---|---|---|
| `--target runtime` | (full `final`) | Build only pure PostgreSQL 18 + `pg_yaap` runtime image |
| `WITH_TPCH` | `1` | Include `tpcgen-cli`, TPC-H schema/queries, `pg_yaap_load_tpch`, `pg_yaap_tpch` |
| `WITH_TPCDS` | `1` | Include `tpcgen-cli`, TPC-DS schema/queries, `pg_yaap_load_tpcds`, `pg_yaap_tpcds` |
| `WITH_PG_DUCKDB` | `1` | Include upstream `pg_duckdb` extension (archived under `/opt/pg_yaap/ext_bundles/pg_duckdb`, active by default) |
| `WITH_PG_MOONCAKE` | `1` | Build & archive `pg_mooncake` + its bundled `pg_duckdb` fork under `/opt/pg_yaap/ext_bundles/pg_mooncake` (switch via `pg_yaap_switch_ext`) |
| `TPCGEN_VERSION` | `4.0.0` | `tpcgen-cli` crate version compiled from crates.io |
| `PG_DUCKDB_VERSION` | `latest` | Upstream `pg_duckdb` GitHub release tag |
| `PG_MOONCAKE_VERSION` | `v0.3` | `Mooncake-Labs/pg_mooncake` Git tag built from source |
| `YAAP_MARCH` | arch default | Target `-Dmarch=...` compiler flag (e.g. `native`) |

```bash
# Full image (TPC-H + TPC-DS + tpcgen-cli + pg_duckdb + pg_mooncake)
docker build -t pg_yaap:local .

# Slim pure PG 18 + pg_yaap runtime image
docker build --target runtime -t pg_yaap:slim .

# TPC-H only without TPC-DS, pg_duckdb, or pg_mooncake
docker build \
  --build-arg WITH_TPCH=1 \
  --build-arg WITH_TPCDS=0 \
  --build-arg WITH_PG_DUCKDB=0 \
  --build-arg WITH_PG_MOONCAKE=0 \
  -t pg_yaap:tpch-only .

# Switch between upstream pg_duckdb and pg_mooncake inside a full container (run as root, then restart PG)
pg_yaap_switch_ext pg_mooncake
pg_yaap_switch_ext pg_duckdb
pg_yaap_switch_ext status
```
