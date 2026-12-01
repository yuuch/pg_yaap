#!/usr/bin/env bash
set -euo pipefail

PG_MAJOR="${PG_MAJOR:-18}"
PGDATA="${PGDATA:-/var/lib/postgresql/data}"
POSTGRES_USER="${POSTGRES_USER:-postgres}"
POSTGRES_DB="${POSTGRES_DB:-postgres}"
POSTGRES_PASSWORD="${POSTGRES_PASSWORD:-}"
POSTGRES_HOST_AUTH_METHOD="${POSTGRES_HOST_AUTH_METHOD:-}"
PGPORT="${PGPORT:-5432}"

# Drop privileges to postgres when invoked as root
if [[ "$(id -u)" -eq 0 ]]; then
  mkdir -p /var/run/postgresql "$PGDATA"
  chown -R postgres:postgres /var/run/postgresql "$PGDATA"
  if [[ -d /opt/duckdb ]]; then
    chmod -R a+rX /opt/duckdb
  fi
  exec gosu postgres "$0" "$@"
fi

export HOME="${HOME:-/var/lib/postgresql}"
export PATH="/usr/lib/postgresql/${PG_MAJOR}/bin:${PATH}"

usage() {
  cat <<'EOF'
pg_yaap Docker Image (Ubuntu 24.04 + PostgreSQL 18 + pg_yaap + DuckDB)

Usage:
  docker run [docker-opts] <image> [command] [args...]

Commands:
  postgres | serve             Start PostgreSQL 18 with pg_yaap preloaded (default)
  tpch [options]               Init/start PostgreSQL, generate & load TPC-H via DuckDB,
                               and run all 22 TPC-H queries with pg_yaap
  load-tpch [options]          Generate & load TPC-H data into PGDATA without running queries
  help                         Show this help message
  <any other command>          Execute arbitrary command (e.g., bash, psql, duckdb)

Environment variables:
  POSTGRES_USER                Superuser name (default: postgres)
  POSTGRES_PASSWORD            Superuser password (empty = trust auth for local/benchmark use)
  POSTGRES_DB                  Default database (default: postgres)
  PGDATA                       PostgreSQL data directory (default: /var/lib/postgresql/data)
  PG_SHARED_BUFFERS            PostgreSQL shared_buffers (default: auto-sized)
  PG_MAX_WORKER_PROCESSES      PostgreSQL max_worker_processes (default: 64)
  PG_MAX_PARALLEL_WORKERS      PostgreSQL max_parallel_workers (default: 32)
  PG_DSM_TYPE                  dynamic_shared_memory_type (auto: posix if /dev/shm>=1G else mmap)
  YAAP_WORKERS                 pg_yaap.parallel_max_workers (default: min(nproc, 12))
  YAAP_MEMORY_LIMIT            pg_yaap.memory_limit (default: auto-sized)
  AUTO_TPCH_SF                 If set in server mode (e.g. 1), auto-load TPC-H on startup

Examples:
  # One-shot TPC-H SF=1 benchmark with pg_yaap:
  docker run --rm --shm-size=2g <image> tpch --sf 1

  # Compare pg_yaap vs native PostgreSQL 18 on TPC-H SF=1:
  docker run --rm --shm-size=2g <image> tpch --sf 1 --compare-pg

  # Run persistent PostgreSQL server with pg_yaap and load TPC-H SF=1 on startup:
  docker run -d --name pg_yaap --shm-size=2g -p 5432:5432 -e AUTO_TPCH_SF=1 <image>
EOF
}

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
  cpus=$(nproc 2>/dev/null || echo 4)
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

write_yaap_conf() {
  local mem_mb workers dsm_type shared_buffers yaap_mem
  mem_mb=$(detect_total_mem_mb)
  workers="${YAAP_WORKERS:-$(detect_default_workers)}"
  dsm_type=$(detect_dsm_type)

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

  if [[ -n "${YAAP_MEMORY_LIMIT:-}" ]]; then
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

  if [[ "$dsm_type" == "mmap" && -z "${PG_DSM_TYPE:-}" ]]; then
    echo "[pg_yaap] /dev/shm < 1GiB; using dynamic_shared_memory_type=mmap (pass --shm-size=2g for posix shm)" >&2
  fi

  cat > "${PGDATA}/yaap.conf" <<EOF
listen_addresses = '*'
port = ${PGPORT}
shared_preload_libraries = 'pg_yaap'
shared_buffers = '${shared_buffers}'
max_worker_processes = ${PG_MAX_WORKER_PROCESSES:-64}
max_parallel_workers = ${PG_MAX_PARALLEL_WORKERS:-32}
max_parallel_workers_per_gather = ${workers}
dynamic_shared_memory_type = '${dsm_type}'
io_method = 'worker'
io_workers = 8
pg_yaap.enabled = on
pg_yaap.parallel_max_workers = ${workers}
pg_yaap.memory_limit = '${yaap_mem}'
EOF

  if ! grep -qF "include_if_exists = 'yaap.conf'" "${PGDATA}/postgresql.conf"; then
    printf "\ninclude_if_exists = 'yaap.conf'\n" >> "${PGDATA}/postgresql.conf"
  fi
}

ensure_initialized() {
  if [[ -s "${PGDATA}/PG_VERSION" ]]; then
    write_yaap_conf
    return 0
  fi

  local auth_method
  if [[ -n "$POSTGRES_HOST_AUTH_METHOD" ]]; then
    auth_method="$POSTGRES_HOST_AUTH_METHOD"
  elif [[ -n "$POSTGRES_PASSWORD" ]]; then
    auth_method="scram-sha-256"
  else
    auth_method="trust"
    echo "[pg_yaap] POSTGRES_PASSWORD is not set; initializing with local/host trust authentication." >&2
  fi

  local pwfile=""
  local initdb_args=(-D "$PGDATA" -U "$POSTGRES_USER" --encoding=UTF8 --locale=C.UTF-8 --auth-local=trust --auth-host="$auth_method")
  if [[ -n "$POSTGRES_PASSWORD" ]]; then
    pwfile=$(mktemp)
    printf '%s\n' "$POSTGRES_PASSWORD" > "$pwfile"
    initdb_args+=(--pwfile="$pwfile")
  fi

  initdb "${initdb_args[@]}"
  if [[ -n "$pwfile" ]]; then
    rm -f "$pwfile"
  fi

  {
    echo "host all all 0.0.0.0/0 ${auth_method}"
    echo "host all all ::0/0 ${auth_method}"
  } >> "${PGDATA}/pg_hba.conf"

  write_yaap_conf

  # Bootstrap default database and extension
  pg_ctl -D "$PGDATA" -o "-c listen_addresses='' -k /var/run/postgresql -p ${PGPORT}" -w start
  if [[ "$POSTGRES_DB" != "postgres" ]]; then
    psql -v ON_ERROR_STOP=1 -h /var/run/postgresql -p "$PGPORT" -U "$POSTGRES_USER" -d postgres \
      -c "CREATE DATABASE \"${POSTGRES_DB}\";"
  fi
  psql -v ON_ERROR_STOP=1 -h /var/run/postgresql -p "$PGPORT" -U "$POSTGRES_USER" -d "$POSTGRES_DB" \
    -c "CREATE EXTENSION IF NOT EXISTS pg_yaap;"
  pg_ctl -D "$PGDATA" -m fast -w stop
}

cmd="${1:-postgres}"
case "$cmd" in
  help|--help|-h)
    usage
    exit 0
    ;;
  postgres|serve)
    if [[ $# -gt 0 ]]; then
      shift
    fi
    ensure_initialized
    if [[ -n "${AUTO_TPCH_SF:-}" ]]; then
      pg_ctl -D "$PGDATA" -o "-c listen_addresses='' -k /var/run/postgresql -p ${PGPORT}" -w start
      /opt/pg_yaap/tpch/gen_load_tpch.sh --sf "${AUTO_TPCH_SF}" --host /var/run/postgresql --port "$PGPORT" --user "$POSTGRES_USER"
      pg_ctl -D "$PGDATA" -m fast -w stop
    fi
    exec postgres -D "$PGDATA" "$@"
    ;;
  tpch|run-tpch|bench)
    shift
    ensure_initialized
    pg_ctl -D "$PGDATA" -l "${PGDATA}/postgresql.log" -w start
    cleanup_pg() {
      local rc=$?
      if [[ "$rc" -ne 0 && -f "${PGDATA}/postgresql.log" ]]; then
        echo "=== PostgreSQL log tail ===" >&2
        tail -n 60 "${PGDATA}/postgresql.log" >&2 || true
      fi
      pg_ctl -D "$PGDATA" -m fast -w stop >/dev/null 2>&1 || true
    }
    trap cleanup_pg EXIT
    /opt/pg_yaap/tpch/run_tpch.sh --host /var/run/postgresql --port "$PGPORT" --user "$POSTGRES_USER" "$@"
    ;;
  load-tpch)
    shift
    ensure_initialized
    pg_ctl -D "$PGDATA" -l "${PGDATA}/postgresql.log" -w start
    trap 'pg_ctl -D "$PGDATA" -m fast -w stop >/dev/null 2>&1 || true' EXIT
    /opt/pg_yaap/tpch/gen_load_tpch.sh --host /var/run/postgresql --port "$PGPORT" --user "$POSTGRES_USER" "$@"
    ;;
  *)
    exec "$@"
    ;;
esac
