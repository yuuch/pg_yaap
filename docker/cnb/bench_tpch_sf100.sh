#!/usr/bin/env bash
set -euo pipefail

CMD="all"
if (($# > 0)) && [[ "${1}" != -* ]]; then
  CMD="$1"
  shift
fi

SF="${TPCH_SF:-100}"
PGDATA_ARG="${PGDATA:-}"
WORKERS_ARG="${YAAP_WORKERS:-}"
MEMORY_LIMIT_ARG="${YAAP_MEMORY_LIMIT:-}"
SHARED_BUFFERS_ARG="${PG_SHARED_BUFFERS:-}"
LOAD_JOBS_ARG="${LOAD_JOBS:-}"
RUNS_ARG=""
TIMEOUT="${YAAP_TIMEOUT:-180s}"
PG_TIMEOUT="${PG_TIMEOUT:-60s}"
QUERIES="all"
NUMERIC_MODE="${YAAP_NUMERIC_MODE:-bounded}"
OUTPUT_DIR="/workspace/cnb_results"
FORCE_DISK=0

usage() {
  cat <<'EOF'
Usage: bench_tpch_sf100.sh [load|yaap|compare|all] [options]

CNB cloud-native dev helper for large-memory TPC-H benchmarking (default: SF=100)
on Ubuntu 24.04 + PostgreSQL 19 + pg_yaap (+ pg_duckdb).

Subcommands:
  load               Stream/load TPC-H data into PGDATA via tpcgen-cli (one-time)
  yaap               Run pg_yaap-only warmup + multi-run timed pass (--skip-load)
  compare            Run 3-way restart comparison: PG 19 vs pg_yaap vs pg_duckdb
  all                Run load -> yaap -> compare sequentially (default)

Options:
  --sf <N>                 TPC-H scale factor (default: 100)
  --pgdata <dir>           PostgreSQL data directory (default: auto-picks largest mount
                           among /workspace and /tmp as <mount>/pgdata_tpch_sf<N>)
  --workers <N>            pg_yaap.parallel_max_workers (default: auto-scaled)
  --memory-limit <size>    pg_yaap.memory_limit (default: auto-scaled by container RAM)
  --shared-buffers <size>  PG shared_buffers (default: auto-scaled, leaves OS Page Cache)
  --load-jobs <N>          Parallel tpcgen-cli/COPY streams (default: auto-scaled)
  --runs <N>               Timed runs per query (default: 3 for yaap, 1 for compare)
  --timeout <dur>          statement_timeout for pg_yaap/pg_duckdb (default: 180s)
  --pg-timeout <dur>       statement_timeout for native PostgreSQL 19 (default: 60s)
  --queries <spec>         Query subset, e.g. '1,3,9' or '1-10' or 'all' (default: all)
  --numeric-mode <mode>    bounded | strict (default: bounded)
  --output-dir <dir>       Result output base directory (default: /workspace/cnb_results)
  --force-disk             Skip free-disk space guard before loading
  -h, --help               Show this help message
EOF
}

while (($#)); do
  case "$1" in
    --sf)              SF="${2:?--sf requires a value}"; shift 2 ;;
    --pgdata)          PGDATA_ARG="${2:?--pgdata requires a value}"; shift 2 ;;
    --workers)         WORKERS_ARG="${2:?--workers requires a value}"; shift 2 ;;
    --memory-limit)    MEMORY_LIMIT_ARG="${2:?--memory-limit requires a value}"; shift 2 ;;
    --shared-buffers)  SHARED_BUFFERS_ARG="${2:?--shared-buffers requires a value}"; shift 2 ;;
    --load-jobs)       LOAD_JOBS_ARG="${2:?--load-jobs requires a value}"; shift 2 ;;
    --runs)            RUNS_ARG="${2:?--runs requires a value}"; shift 2 ;;
    --timeout)         TIMEOUT="${2:?--timeout requires a value}"; shift 2 ;;
    --pg-timeout)      PG_TIMEOUT="${2:?--pg-timeout requires a value}"; shift 2 ;;
    --queries)         QUERIES="${2:?--queries requires a value}"; shift 2 ;;
    --numeric-mode)    NUMERIC_MODE="${2:?--numeric-mode requires a value}"; shift 2 ;;
    --output-dir)      OUTPUT_DIR="${2:?--output-dir requires a value}"; shift 2 ;;
    --force-disk)      FORCE_DISK=1; shift ;;
    -h|--help)         usage; exit 0 ;;
    *)                 echo "[cnb] Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case "$CMD" in
  load|yaap|compare|all) ;;
  -h|--help|help) usage; exit 0 ;;
  *)
    echo "[cnb] Unknown subcommand: $CMD (expected load | yaap | compare | all)" >&2
    usage >&2
    exit 2
    ;;
esac

if [[ ! -x /opt/pg_yaap/bin/entrypoint.sh ]]; then
  cat >&2 <<'EOF'
[cnb] ERROR: /opt/pg_yaap/bin/entrypoint.sh not found.
You appear to be running in a fallback/generic container rather than the pg_yaap image.
Recommended options:
  1. Run GitHub Action "Release pg_yaap" (release.yml) with publish_release=true (or push a v* tag)
     to publish and mirror docker.cnb.cool/yuuchlab/pg_yaap:latest, then rebuild this CNB workspace.
  2. Or launch via Docker-in-Docker (`services: docker` is enabled in .cnb.yml):
     docker run --rm --shm-size=16g \
       -v /workspace/pgdata_sf100:/var/lib/postgresql/data \
       -v /workspace/cnb_results:/results \
       docker.cnb.cool/yuuchlab/pg_yaap:latest \
       tpch --sf 100 --workers 32 --memory-limit 32GB --warmup --output-dir /results/sf100
EOF
  exit 1
fi

detect_cpus() {
  local c
  c=$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)
  if ((c < 1)); then c=1; fi
  echo "$c"
}

detect_mem_gib() {
  local raw=""
  if [[ -r /sys/fs/cgroup/memory.max ]]; then
    raw=$(cat /sys/fs/cgroup/memory.max || true)
    if [[ "$raw" =~ ^[0-9]+$ ]]; then
      echo $((raw / 1024 / 1024 / 1024))
      return 0
    fi
  fi
  if [[ -r /proc/meminfo ]]; then
    awk '/^MemTotal:/ { printf "%d\n", $2 / 1024 / 1024; exit }' /proc/meminfo
    return 0
  fi
  if command -v sysctl >/dev/null 2>&1; then
    raw=$(sysctl -n hw.memsize 2>/dev/null || true)
    if [[ "$raw" =~ ^[0-9]+$ ]]; then
      echo $((raw / 1024 / 1024 / 1024))
      return 0
    fi
  fi
  echo 4
}

nearest_existing_dir() {
  local p="$1"
  while [[ ! -d "$p" && "$p" != "/" ]]; do
    p=$(dirname "$p")
  done
  echo "$p"
}

mount_avail_kb() {
  local p
  p=$(nearest_existing_dir "$1")
  df -Pk "$p" 2>/dev/null | awk 'NR==2 {print $4}' || echo 0
}

pick_best_pgdata_root() {
  local best_root="/tmp"
  local best_kb=0
  local cand kb
  for cand in /workspace /tmp; do
    [[ -d "$cand" ]] || continue
    kb=$(mount_avail_kb "$cand")
    if [[ "$kb" =~ ^[0-9]+$ ]] && ((kb > best_kb)); then
      best_kb="$kb"
      best_root="$cand"
    fi
  done
  echo "$best_root"
}

CPUS=$(detect_cpus)
MEM_GIB=$(detect_mem_gib)

if [[ -n "$SHARED_BUFFERS_ARG" ]]; then
  SHARED_BUFFERS="$SHARED_BUFFERS_ARG"
elif ((MEM_GIB >= 96)); then
  SHARED_BUFFERS="16GB"
elif ((MEM_GIB >= 48)); then
  SHARED_BUFFERS="8GB"
elif ((MEM_GIB >= 24)); then
  SHARED_BUFFERS="4GB"
else
  SHARED_BUFFERS="2GB"
fi

if [[ -n "$MEMORY_LIMIT_ARG" ]]; then
  MEMORY_LIMIT="$MEMORY_LIMIT_ARG"
elif ((MEM_GIB >= 96)); then
  MEMORY_LIMIT="32GB"
elif ((MEM_GIB >= 48)); then
  MEMORY_LIMIT="16GB"
elif ((MEM_GIB >= 24)); then
  MEMORY_LIMIT="8GB"
else
  MEMORY_LIMIT="4GB"
fi

if ((CPUS >= 48)); then
  DEF_WORKERS=32
  DEF_LOAD_JOBS=24
  MAX_WORKER_PROCS="${PG_MAX_WORKER_PROCESSES:-96}"
  MAX_PARALLEL_WORKERS="${PG_MAX_PARALLEL_WORKERS:-64}"
  IO_WORKERS="${PG_IO_WORKERS:-16}"
elif ((CPUS >= 24)); then
  DEF_WORKERS=16
  DEF_LOAD_JOBS=12
  MAX_WORKER_PROCS="${PG_MAX_WORKER_PROCESSES:-64}"
  MAX_PARALLEL_WORKERS="${PG_MAX_PARALLEL_WORKERS:-32}"
  IO_WORKERS="${PG_IO_WORKERS:-12}"
else
  DEF_WORKERS=$((CPUS > 12 ? 12 : CPUS))
  DEF_LOAD_JOBS=$((CPUS > 8 ? 8 : CPUS))
  MAX_WORKER_PROCS="${PG_MAX_WORKER_PROCESSES:-64}"
  MAX_PARALLEL_WORKERS="${PG_MAX_PARALLEL_WORKERS:-32}"
  IO_WORKERS="${PG_IO_WORKERS:-8}"
fi

WORKERS="${WORKERS_ARG:-$DEF_WORKERS}"
LOAD_JOBS="${LOAD_JOBS_ARG:-$DEF_LOAD_JOBS}"
YAAP_RUNS="${RUNS_ARG:-3}"
COMPARE_RUNS="${RUNS_ARG:-1}"

if [[ -z "${PG_DSM_TYPE:-}" ]]; then
  shm_kb=$(mount_avail_kb /dev/shm)
  if [[ "$shm_kb" =~ ^[0-9]+$ ]] && ((shm_kb >= 16777216)); then
    PG_DSM_TYPE="posix"
  else
    PG_DSM_TYPE="mmap"
  fi
fi

if [[ -n "$PGDATA_ARG" ]]; then
  PGDATA="$PGDATA_ARG"
else
  BEST_ROOT=$(pick_best_pgdata_root)
  PGDATA="${BEST_ROOT}/pgdata_tpch_sf${SF}"
fi

export PGDATA
export PG_SHARED_BUFFERS="$SHARED_BUFFERS"
export PG_MAX_WORKER_PROCESSES="$MAX_WORKER_PROCS"
export PG_MAX_PARALLEL_WORKERS="$MAX_PARALLEL_WORKERS"
export PG_IO_WORKERS="$IO_WORKERS"
export PG_DSM_TYPE
export YAAP_MEMORY_LIMIT="$MEMORY_LIMIT"
export YAAP_WORKERS="$WORKERS"
export YAAP_NUMERIC_MODE="$NUMERIC_MODE"
export LOAD_JOBS

echo "=== CNB TPC-H Benchmark Config ==="
echo "  cmd=${CMD}  sf=${SF}  cpus=${CPUS}  ram=${MEM_GIB}GiB"
echo "  PGDATA=${PGDATA}  PG_DSM_TYPE=${PG_DSM_TYPE}"
echo "  PG_SHARED_BUFFERS=${PG_SHARED_BUFFERS}  PG_IO_WORKERS=${PG_IO_WORKERS}"
echo "  PG_MAX_WORKER_PROCESSES=${PG_MAX_WORKER_PROCESSES}  PG_MAX_PARALLEL_WORKERS=${PG_MAX_PARALLEL_WORKERS}"
echo "  YAAP_WORKERS=${YAAP_WORKERS}  YAAP_MEMORY_LIMIT=${YAAP_MEMORY_LIMIT}  YAAP_NUMERIC_MODE=${YAAP_NUMERIC_MODE}  LOAD_JOBS=${LOAD_JOBS}"
echo "  OUTPUT_DIR=${OUTPUT_DIR}"

check_disk_before_load() {
  if [[ -s "${PGDATA}/PG_VERSION" ]] || ((FORCE_DISK != 0)); then
    return 0
  fi
  local avail_kb avail_gib req_gib mount_dir
  mount_dir=$(nearest_existing_dir "$PGDATA")
  avail_kb=$(mount_avail_kb "$mount_dir")
  avail_gib=$((avail_kb / 1024 / 1024))
  req_gib=$(awk -v sf="$SF" 'BEGIN { req = sf * 1.6; printf "%d\n", (req == int(req) ? int(req) : int(req) + 1) }')
  if ((avail_gib < req_gib)); then
    cat >&2 <<EOF
[cnb] ERROR: Insufficient free disk space on ${mount_dir} for TPC-H SF=${SF}.
  Available: ~${avail_gib} GiB (required: >= ${req_gib} GiB for PG heap + WAL + ANALYZE)
$(df -h "$mount_dir" 2>/dev/null || true)

Suggestions:
  - Pass a smaller scale factor, e.g. --sf 50 or --sf 30
  - Point --pgdata to a larger mount point
  - Pass --force-disk to bypass this check
EOF
    exit 1
  fi
}

prepare_dir_for_postgres() {
  local dir="$1"
  mkdir -p "$dir"
  if [[ "$(id -u)" -eq 0 ]] && id postgres >/dev/null 2>&1; then
    chown -R postgres:postgres "$dir"
  fi
}

run_load() {
  check_disk_before_load
  prepare_dir_for_postgres "$PGDATA"
  echo "=== [CNB] Loading TPC-H SF=${SF} into ${PGDATA} (jobs=${LOAD_JOBS}) ==="
  /opt/pg_yaap/bin/entrypoint.sh load-tpch --sf "$SF" --jobs "$LOAD_JOBS"
}

run_yaap() {
  if [[ ! -s "${PGDATA}/PG_VERSION" ]]; then
    echo "[cnb] ERROR: PGDATA (${PGDATA}) is not initialized; run '$0 load --sf ${SF}' or '$0 all --sf ${SF}' first." >&2
    exit 1
  fi
  local out_dir="${OUTPUT_DIR}/yaap_sf${SF}_w${WORKERS}"
  prepare_dir_for_postgres "$out_dir"
  echo "=== [CNB] Running pg_yaap-only TPC-H SF=${SF} (workers=${WORKERS}, mem=${MEMORY_LIMIT}, runs=${YAAP_RUNS}) ==="
  /opt/pg_yaap/bin/entrypoint.sh tpch \
    --sf "$SF" \
    --skip-load \
    --yaap-only \
    --workers "$WORKERS" \
    --memory-limit "$MEMORY_LIMIT" \
    --numeric-mode "$NUMERIC_MODE" \
    --queries "$QUERIES" \
    --runs "$YAAP_RUNS" \
    --warmup \
    --timeout "$TIMEOUT" \
    --output-dir "$out_dir"
  echo "=== [CNB] pg_yaap results saved in: ${out_dir} ==="
}

run_compare() {
  if [[ ! -s "${PGDATA}/PG_VERSION" ]]; then
    echo "[cnb] ERROR: PGDATA (${PGDATA}) is not initialized; run '$0 load --sf ${SF}' or '$0 all --sf ${SF}' first." >&2
    exit 1
  fi
  local out_dir="${OUTPUT_DIR}/compare_sf${SF}_w${WORKERS}"
  prepare_dir_for_postgres "$out_dir"
  echo "=== [CNB] Running 3-way comparison TPC-H SF=${SF} (workers=${WORKERS}, mem=${MEMORY_LIMIT}, runs=${COMPARE_RUNS}) ==="
  /opt/pg_yaap/bin/entrypoint.sh tpch \
    --sf "$SF" \
    --skip-load \
    --compare \
    --workers "$WORKERS" \
    --memory-limit "$MEMORY_LIMIT" \
    --numeric-mode "$NUMERIC_MODE" \
    --queries "$QUERIES" \
    --runs "$COMPARE_RUNS" \
    --warmup \
    --pg-timeout "$PG_TIMEOUT" \
    --timeout "$TIMEOUT" \
    --output-dir "$out_dir"
  echo "=== [CNB] 3-way comparison results saved in: ${out_dir} ==="
}

case "$CMD" in
  load)
    run_load
    ;;
  yaap)
    run_yaap
    ;;
  compare)
    run_compare
    ;;
  all)
    run_load
    run_yaap
    run_compare
    ;;
esac
