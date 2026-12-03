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
pg_yaap Docker Image (Ubuntu 24.04 + PostgreSQL 18 + pg_yaap + pg_duckdb + DuckDB)

Usage:
  docker run [docker-opts] <image> [command] [args...]

Commands:
  postgres | serve             Start PostgreSQL 18 with pg_yaap preloaded (default)
  tpch [options]               Init/start PostgreSQL, generate & load TPC-H via DuckDB,
                               and run TPC-H benchmark (default: 3-way restart comparison
                               of PG 18 -> pg_yaap -> pg_duckdb; use --yaap-only for pg_yaap only)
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
  PG_IO_WORKERS                PostgreSQL async I/O workers when io_method=worker (default: 8)
  PG_DSM_TYPE                  dynamic_shared_memory_type (auto: posix if /dev/shm>=1G else mmap)
  YAAP_WORKERS                 pg_yaap.parallel_max_workers (default: min(nproc, 12))
  YAAP_MEMORY_LIMIT            pg_yaap.memory_limit (default: auto-sized)
  AUTO_TPCH_SF                 If set in server mode (e.g. 1), auto-load TPC-H on startup

Examples:
  # One-shot TPC-H SF=1 3-way comparison (PG 18 vs pg_yaap vs pg_duckdb):
  docker run --rm --shm-size=2g <image> tpch --sf 1

  # Run pg_yaap only on TPC-H SF=1:
  docker run --rm --shm-size=2g <image> tpch --sf 1 --yaap-only

  # Run persistent PostgreSQL server with pg_yaap and load TPC-H SF=1 on startup:
  docker run -d --name pg_yaap --shm-size=2g -p 5432:5432 -e AUTO_TPCH_SF=1 <image>
EOF
}

write_yaap_conf() {
  local mode="${1:-pg_yaap}"
  /opt/pg_yaap/tpch/write_pg_conf.sh "$PGDATA" "$mode"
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
    /opt/pg_yaap/tpch/run_tpch.sh --pgdata "$PGDATA" --host /var/run/postgresql --port "$PGPORT" --user "$POSTGRES_USER" "$@"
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
