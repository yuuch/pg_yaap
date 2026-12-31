#!/usr/bin/env bash
set -euo pipefail

# Write unified PostgreSQL server configuration (${PGDATA}/yaap.conf) for:
#   pg        -> native PostgreSQL 18 (no extension preloaded)
#   pg_yaap   -> PostgreSQL 18 + shared_preload_libraries='pg_yaap'
#   pg_duckdb -> PostgreSQL 18 + shared_preload_libraries='pg_duckdb'
#
# All engine modes share the exact same PostgreSQL server parameters, including
# async I/O (io_method = 'worker').

PGDATA="${1:?PGDATA directory required}"
MODE="${2:-pg_yaap}"
WORKERS_OVERRIDE="${3:-}"
MEM_LIMIT_OVERRIDE="${4:-}"
NUMERIC_MODE_OVERRIDE="${5:-}"
PGPORT="${PGPORT:-5432}"

detect_total_mem_mb() {
  local cgroup_max=""
  if [[ -r /sys/fs/cgroup/memory.max ]]; then
    cgroup_max=$(cat /sys/fs/cgroup/memory.max)
    if [[ "$cgroup_max" =~ ^[0-9]+$ ]]; then
      echo $((cgroup_max / 1024 / 1024))
      return 0
    fi
  fi
  if [[ -r /proc/meminfo ]]; then
    awk '/^MemTotal:/ { printf "%d\n", $2 / 1024; exit }' /proc/meminfo
    return 0
  fi
  echo 4096
}

detect_default_workers() {
  local cpus
  cpus=$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)
  if ((cpus > 12)); then
    echo 12
  elif ((cpus < 1)); then
    echo 1
  else
    echo "$cpus"
  fi
}

detect_dsm_type() {
  if [[ -n "${PG_DSM_TYPE:-}" ]]; then
    echo "$PG_DSM_TYPE"
    return 0
  fi
  local shm_avail_kb=0
  if [[ -d /dev/shm ]]; then
    shm_avail_kb=$(df -Pk /dev/shm 2>/dev/null | awk 'NR==2 {print $4}' || echo 0)
  fi
  if [[ "$shm_avail_kb" =~ ^[0-9]+$ ]] && ((shm_avail_kb >= 1048576)); then
    echo "posix"
  else
    echo "mmap"
  fi
}

detect_pg_major() {
  local ver=""
  if [[ -r "${PGDATA}/PG_VERSION" ]]; then
    ver=$(tr -d '[:space:]' < "${PGDATA}/PG_VERSION")
  fi
  if [[ -z "$ver" && -n "${PG_MAJOR:-}" ]]; then
    ver="${PG_MAJOR}"
  fi
  if [[ -z "$ver" ]] && command -v postgres >/dev/null 2>&1; then
    ver=$(postgres --version 2>/dev/null | sed -nE 's/.*PostgreSQL\) ([0-9]+).*/\1/p')
  fi
  if [[ "$ver" =~ ^[0-9]+$ ]]; then
    echo "$ver"
    return 0
  fi
  echo 0
}

mem_mb=$(detect_total_mem_mb)
workers="${WORKERS_OVERRIDE:-${YAAP_WORKERS:-$(detect_default_workers)}}"
dsm_type=$(detect_dsm_type)
pg_major=$(detect_pg_major)
io_workers="${PG_IO_WORKERS:-8}"
yaap_numeric_mode="${NUMERIC_MODE_OVERRIDE:-${YAAP_NUMERIC_MODE:-}}"

if [[ -n "$yaap_numeric_mode" && "$yaap_numeric_mode" != "strict" && "$yaap_numeric_mode" != "bounded" ]]; then
  echo "Unknown YAAP numeric_mode: $yaap_numeric_mode (expected strict | bounded)" >&2
  exit 2
fi

if [[ -n "${PG_SHARED_BUFFERS:-}" ]]; then
  shared_buffers="$PG_SHARED_BUFFERS"
elif ((mem_mb <= 2048)); then
  shared_buffers="256MB"
elif ((mem_mb <= 4096)); then
  shared_buffers="512MB"
elif ((mem_mb <= 8192)); then
  shared_buffers="1GB"
else
  shared_buffers="2GB"
fi

if [[ -n "$MEM_LIMIT_OVERRIDE" ]]; then
  yaap_mem="$MEM_LIMIT_OVERRIDE"
elif [[ -n "${YAAP_MEMORY_LIMIT:-}" ]]; then
  yaap_mem="$YAAP_MEMORY_LIMIT"
elif ((mem_mb <= 2048)); then
  yaap_mem="512MB"
elif ((mem_mb <= 4096)); then
  yaap_mem="1GB"
elif ((mem_mb <= 8192)); then
  yaap_mem="2GB"
else
  yaap_mem="4GB"
fi

case "$MODE" in
  pg)
    preload=""
    ;;
  pg_yaap)
    preload="pg_yaap"
    ;;
  pg_duckdb)
    preload="pg_duckdb"
    ;;
  *)
    echo "Unknown mode for write_pg_conf.sh: $MODE (expected pg | pg_yaap | pg_duckdb)" >&2
    exit 2
    ;;
esac

if [[ "$dsm_type" == "mmap" && -z "${PG_DSM_TYPE:-}" && "$MODE" == "pg_yaap" ]]; then
  echo "[pg_yaap] /dev/shm < 1GiB; using dynamic_shared_memory_type=mmap (pass --shm-size=2g for posix shm)" >&2
fi

{
  cat <<EOF
listen_addresses = '*'
port = ${PGPORT}
shared_preload_libraries = '${preload}'
shared_buffers = '${shared_buffers}'
max_worker_processes = ${PG_MAX_WORKER_PROCESSES:-64}
max_parallel_workers = ${PG_MAX_PARALLEL_WORKERS:-32}
max_parallel_workers_per_gather = ${workers}
dynamic_shared_memory_type = '${dsm_type}'
EOF
  if ((pg_major >= 19)); then
    cat <<EOF
io_method = 'worker'
io_min_workers = $((io_workers < 2 ? io_workers : 2))
io_max_workers = ${io_workers}
EOF
  elif ((pg_major == 18)); then
    cat <<EOF
io_method = 'worker'
io_workers = ${io_workers}
EOF
  fi
  if [[ "$MODE" == "pg_yaap" ]]; then
    cat <<EOF
pg_yaap.enabled = on
pg_yaap.parallel_max_workers = ${workers}
pg_yaap.memory_limit = '${yaap_mem}'
EOF
    if [[ -n "$yaap_numeric_mode" ]]; then
      echo "pg_yaap.numeric_mode = '${yaap_numeric_mode}'"
    fi
  fi
} > "${PGDATA}/yaap.conf"

if ! grep -qF "include_if_exists = 'yaap.conf'" "${PGDATA}/postgresql.conf"; then
  printf "\ninclude_if_exists = 'yaap.conf'\n" >> "${PGDATA}/postgresql.conf"
fi
