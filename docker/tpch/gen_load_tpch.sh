#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

SF="${TPCH_SF:-1}"
DB_NAME="${PGDATABASE:-tpch}"
PG_HOST="${PGHOST:-/var/run/postgresql}"
PG_PORT="${PGPORT:-5432}"
PG_USER="${PGUSER:-${POSTGRES_USER:-postgres}}"
WORK_DIR="${TPCH_WORK_DIR:-/tmp/yaap-tpch-gen}"
KEEP_DUCKDB=""
FORCE=0
SKIP_ANALYZE=0

usage() {
  cat <<'EOF'
Usage: pg_yaap_load_tpch [options]

Generate TPC-H data using DuckDB (CALL dbgen) and load it into PostgreSQL.

Options:
  --sf <N>               TPC-H scale factor (default: 1; supports e.g. 0.01, 0.1, 1, 10)
  --db <name>            Target PostgreSQL database (default: tpch)
  --host <host>          PostgreSQL host / socket dir (default: /var/run/postgresql)
  --port <port>          PostgreSQL port (default: 5432)
  --user <user>          PostgreSQL user (default: postgres)
  --work-dir <dir>       Temp working directory for DuckDB/CSV staging
  --keep-duckdb <path>   Keep generated DuckDB database file at <path>
  --force                Drop/recreate TPC-H tables even if already loaded at same SF
  --skip-analyze         Skip VACUUM ANALYZE after loading
  -h, --help             Show this help message
EOF
}

while (($#)); do
  case "$1" in
    --sf)          SF="${2:?--sf requires a value}"; shift 2 ;;
    --db)          DB_NAME="${2:?--db requires a value}"; shift 2 ;;
    --host)        PG_HOST="${2:?--host requires a value}"; shift 2 ;;
    --port)        PG_PORT="${2:?--port requires a value}"; shift 2 ;;
    --user)        PG_USER="${2:?--user requires a value}"; shift 2 ;;
    --work-dir)    WORK_DIR="${2:?--work-dir requires a value}"; shift 2 ;;
    --keep-duckdb) KEEP_DUCKDB="${2:?--keep-duckdb requires a path}"; shift 2 ;;
    --force)       FORCE=1; shift ;;
    --skip-analyze) SKIP_ANALYZE=1; shift ;;
    -h|--help)     usage; exit 0 ;;
    *)             echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

command -v duckdb >/dev/null || { echo "duckdb CLI not found in PATH" >&2; exit 1; }
command -v psql >/dev/null || { echo "psql not found in PATH" >&2; exit 1; }

if [[ ! "$SF" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
  echo "Invalid scale factor: $SF" >&2
  exit 2
fi

PSQL_ADMIN=(psql -X -v ON_ERROR_STOP=1 -h "$PG_HOST" -p "$PG_PORT" -U "$PG_USER" -d postgres)
PSQL_DB=(psql -X -v ON_ERROR_STOP=1 -h "$PG_HOST" -p "$PG_PORT" -U "$PG_USER" -d "$DB_NAME")

run_duckdb() {
  if [[ -d "${DUCKDB_HOME:-/opt/duckdb}/.duckdb" ]]; then
    HOME="${DUCKDB_HOME:-/opt/duckdb}" duckdb "$@"
  else
    duckdb "$@"
  fi
}

# Create database if missing
db_exists=$("${PSQL_ADMIN[@]}" -q -At -v db="$DB_NAME" <<'SQL'
SET pg_yaap.enabled = off;
SELECT 1 FROM pg_database WHERE datname = :'db';
SQL
)
db_exists=$(printf '%s\n' "$db_exists" | tail -n1)
if [[ "$db_exists" != "1" ]]; then
  echo "[tpch] Creating database '${DB_NAME}'..."
  "${PSQL_ADMIN[@]}" -c "CREATE DATABASE \"${DB_NAME//\"/\"\"}\";"
fi

"${PSQL_DB[@]}" -c "CREATE EXTENSION IF NOT EXISTS pg_yaap;" >/dev/null

# Check if already loaded at requested SF
if [[ "$FORCE" -eq 0 ]]; then
  has_meta=$("${PSQL_DB[@]}" -q -At <<'SQL' 2>/dev/null || echo "f"
SET pg_yaap.enabled = off;
SELECT (to_regclass('public._yaap_tpch_meta') IS NOT NULL AND to_regclass('public.lineitem') IS NOT NULL);
SQL
)
  has_meta=$(printf '%s\n' "$has_meta" | tail -n1)
  loaded_sf=""
  if [[ "$has_meta" == "t" ]]; then
    loaded_sf=$("${PSQL_DB[@]}" -q -At <<'SQL' 2>/dev/null || true
SET pg_yaap.enabled = off;
SELECT COALESCE((SELECT sf FROM _yaap_tpch_meta WHERE id = 1), '');
SQL
)
    loaded_sf=$(printf '%s\n' "$loaded_sf" | tail -n1)
  fi
  if [[ "$loaded_sf" == "$SF" ]]; then
    has_rows=$("${PSQL_DB[@]}" -q -At <<'SQL' 2>/dev/null || echo "0"
SET pg_yaap.enabled = off;
SELECT count(*) FROM (SELECT 1 FROM lineitem LIMIT 1) t;
SQL
)
    has_rows=$(printf '%s\n' "$has_rows" | tail -n1)
    if [[ "$has_rows" == "1" ]]; then
      echo "[tpch] Database '${DB_NAME}' already loaded with TPC-H SF=${SF} (pass --force to reload)."
      exit 0
    fi
  fi
fi

mkdir -p "$WORK_DIR"
duckdb_file="${KEEP_DUCKDB:-${WORK_DIR}/tpch_sf${SF}.duckdb}"
rm -f "$duckdb_file" "${duckdb_file}.wal"

cleanup() {
  rm -f "${WORK_DIR}"/*.csv 2>/dev/null || true
  if [[ -z "$KEEP_DUCKDB" ]]; then
    rm -f "$duckdb_file" "${duckdb_file}.wal" 2>/dev/null || true
  fi
}
trap cleanup EXIT

t_start=$(date +%s)
echo "[tpch] Generating TPC-H SF=${SF} via DuckDB ($(duckdb --version | head -n1))..."
if ! run_duckdb "$duckdb_file" -c "LOAD tpch; CALL dbgen(sf = ${SF});" 2>/dev/null; then
  run_duckdb "$duckdb_file" -c "INSTALL tpch; LOAD tpch; CALL dbgen(sf = ${SF});"
fi

echo "[tpch] Creating PostgreSQL TPC-H tables in '${DB_NAME}'..."
"${PSQL_DB[@]}" -f "${script_dir}/schema.sql" >/dev/null

tables=(region nation part supplier partsupp customer orders lineitem)
for tbl in "${tables[@]}"; do
  csv_file="${WORK_DIR}/${tbl}.csv"
  echo "[tpch] Loading ${tbl}..."
  run_duckdb -readonly "$duckdb_file" -c "COPY ${tbl} TO '${csv_file}' (FORMAT csv, DELIMITER '|', HEADER false);"
  "${PSQL_DB[@]}" >/dev/null <<SQL
SET synchronous_commit = off;
\copy ${tbl} FROM '${csv_file}' WITH (FORMAT csv, DELIMITER '|')
SQL
  rm -f "$csv_file"
done

"${PSQL_DB[@]}" -v sf="$SF" >/dev/null <<'SQL'
INSERT INTO _yaap_tpch_meta (id, sf)
VALUES (1, :'sf')
ON CONFLICT (id) DO UPDATE SET sf = EXCLUDED.sf, loaded_at = now();
SQL

if [[ "$SKIP_ANALYZE" -eq 0 ]]; then
  echo "[tpch] Running VACUUM ANALYZE..."
  "${PSQL_DB[@]}" -c "VACUUM ANALYZE;" >/dev/null
fi

t_end=$(date +%s)
echo "[tpch] Row counts in '${DB_NAME}' (loaded in $((t_end - t_start))s):"
"${PSQL_DB[@]}" <<'SQL'
SET pg_yaap.enabled = off;
SELECT 'region' AS table_name, count(*) AS rows FROM region
UNION ALL SELECT 'nation', count(*) FROM nation
UNION ALL SELECT 'part', count(*) FROM part
UNION ALL SELECT 'supplier', count(*) FROM supplier
UNION ALL SELECT 'partsupp', count(*) FROM partsupp
UNION ALL SELECT 'customer', count(*) FROM customer
UNION ALL SELECT 'orders', count(*) FROM orders
UNION ALL SELECT 'lineitem', count(*) FROM lineitem;
SQL
