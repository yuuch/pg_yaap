#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

SHARD=""
PG_BIN="/usr/lib/postgresql/18/bin"
YAAP_LIB=""
RUNNER_BIN=""
WORK_DIR="/tmp/slt_diff_work"
JOBS="4"
TIMEOUT_MS="10000"
BASE_PORT="55456"
YAAP_PORT="55464"

usage() {
  cat <<EOF
Usage: $0 --shard <name> --yaap-lib <path> --runner-bin <path> [options]

Shards:
  risingwave
  datafusion
  duckdb_0 .. duckdb_3
  sqlite_core
  sqlite_index_0 .. sqlite_index_4
  sqlite_random_0 .. sqlite_random_11

Options:
  --pg-bin <dir>        PostgreSQL 18 bin directory (default: /usr/lib/postgresql/18/bin)
  --work-dir <dir>      Scratch directory for PG data dirs, corpus checkout, logs (default: /tmp/slt_diff_work)
  --jobs <N>            Concurrent SLT file workers (default: 4)
  --timeout-ms <ms>     Per-statement watchdog timeout in ms (default: 10000)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --shard) SHARD="$2"; shift 2 ;;
    --pg-bin) PG_BIN="$2"; shift 2 ;;
    --yaap-lib) YAAP_LIB="$2"; shift 2 ;;
    --runner-bin) RUNNER_BIN="$2"; shift 2 ;;
    --work-dir) WORK_DIR="$2"; shift 2 ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --timeout-ms) TIMEOUT_MS="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ -z "$SHARD" || -z "$YAAP_LIB" || -z "$RUNNER_BIN" ]]; then
  echo "Error: --shard, --yaap-lib, and --runner-bin are required." >&2
  usage
  exit 2
fi

YAAP_LIB="$(cd "$(dirname "$YAAP_LIB")" && pwd)/$(basename "$YAAP_LIB")"
RUNNER_BIN="$(cd "$(dirname "$RUNNER_BIN")" && pwd)/$(basename "$RUNNER_BIN")"
if [[ ! -f "$YAAP_LIB" ]]; then
  echo "Error: pg_yaap library not found: $YAAP_LIB" >&2
  exit 1
fi
if [[ ! -x "$RUNNER_BIN" ]]; then
  echo "Error: sqllogictest runner not executable: $RUNNER_BIN" >&2
  exit 1
fi

# shellcheck source=../tests/slt_diff/corpus_pins.env
source "$REPO_ROOT/tests/slt_diff/corpus_pins.env"

mkdir -p "$WORK_DIR"
BASE_PGDATA="$WORK_DIR/pg_base"
YAAP_PGDATA="$WORK_DIR/pg_yaap"
CORPUS_DIR="$WORK_DIR/corpus"
OUT_DIR="$WORK_DIR/out_${SHARD}"
FAILURE_DIR="$OUT_DIR/failures"
LOG_FILE="$OUT_DIR/diff_${SHARD}.log"

mkdir -p "$OUT_DIR"

cleanup() {
  set +e
  if [[ -d "$YAAP_PGDATA" ]]; then
    "$PG_BIN/pg_ctl" -D "$YAAP_PGDATA" -m immediate stop >/dev/null 2>&1 || true
  fi
  if [[ -d "$BASE_PGDATA" ]]; then
    "$PG_BIN/pg_ctl" -D "$BASE_PGDATA" -m immediate stop >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

init_and_start_pg() {
  local data_dir="$1"
  local port="$2"
  local extra_conf="$3"
  local log_path="$4"

  rm -rf "$data_dir"
  "$PG_BIN/initdb" -D "$data_dir" -U postgres --auth=trust --encoding=UTF8 --locale=C >/dev/null

  cat >> "$data_dir/postgresql.conf" <<EOF
listen_addresses = '127.0.0.1'
port = ${port}
unix_socket_directories = '${data_dir}'
max_connections = 100
shared_buffers = 256MB
work_mem = 16MB
fsync = off
synchronous_commit = off
full_page_writes = off
log_min_messages = warning
lc_messages = 'C'
timezone = 'UTC'
datestyle = 'ISO, MDY'
intervalstyle = 'postgres'
extra_float_digits = 0
${extra_conf}
EOF

  "$PG_BIN/pg_ctl" -D "$data_dir" -l "$log_path" -w -t 30 start >/dev/null
  "$PG_BIN/pg_isready" -h 127.0.0.1 -p "$port" -U postgres >/dev/null
}

sparse_checkout_corpus() {
  local name="$1"
  local repo="$2"
  local sha="$3"
  local sparse_path="$4"
  local dest="$CORPUS_DIR/$name"

  rm -rf "$dest"
  mkdir -p "$dest"
  git -C "$dest" init -q
  git -C "$dest" remote add origin "$repo"
  git -C "$dest" sparse-checkout init --cone
  git -C "$dest" sparse-checkout set "$sparse_path"
  git -C "$dest" fetch --depth 1 --filter=blob:none origin "$sha"
  git -C "$dest" checkout -q FETCH_HEAD
}

PG_VER_LABEL="$("$PG_BIN/pg_config" --version 2>/dev/null || echo "PostgreSQL")"
echo "[SLT-DIFF] Booting Vanilla ${PG_VER_LABEL} (port ${BASE_PORT}) and pg_yaap (port ${YAAP_PORT})..."
init_and_start_pg "$BASE_PGDATA" "$BASE_PORT" "" "$OUT_DIR/pg_base.log"
init_and_start_pg "$YAAP_PGDATA" "$YAAP_PORT" "shared_preload_libraries = '${YAAP_LIB}'
pg_yaap.enabled = on
pg_yaap.routing_mode = 'force'
pg_yaap.verify_optimizer = on
max_worker_processes = 40
max_parallel_workers = 32" "$OUT_DIR/pg_yaap.log"

if grep -Eq 'invalid value for parameter "pg_yaap\.|unrecognized configuration parameter "pg_yaap\.' "$OUT_DIR/pg_yaap.log"; then
  echo "Error: pg_yaap startup logged invalid/unrecognized GUC parameter:" >&2
  grep -E 'pg_yaap\.' "$OUT_DIR/pg_yaap.log" >&2 || true
  exit 1
fi

ACTUAL_ROUTING="$("$PG_BIN/psql" -h 127.0.0.1 -p "$YAAP_PORT" -U postgres -d postgres -Atqc "SHOW pg_yaap.routing_mode;")"
ACTUAL_VERIFY="$("$PG_BIN/psql" -h 127.0.0.1 -p "$YAAP_PORT" -U postgres -d postgres -Atqc "SHOW pg_yaap.verify_optimizer;")"
if [[ "$ACTUAL_ROUTING" != "force" || "$ACTUAL_VERIFY" != "on" ]]; then
  echo "Error: unexpected pg_yaap GUC state (routing_mode='${ACTUAL_ROUTING}', verify_optimizer='${ACTUAL_VERIFY}')" >&2
  exit 1
fi

DIALECT="standard"
PART_ARGS=()
GLOB_ARGS=()

case "$SHARD" in
  risingwave)
    sparse_checkout_corpus "risingwave" "$RISINGWAVE_REPO" "$RISINGWAVE_SHA" "$RISINGWAVE_SPARSE_PATH"
    DIALECT="standard"
    GLOB_ARGS=("$CORPUS_DIR/risingwave/e2e_test/batch/**/*.slt")
    ;;
  datafusion)
    sparse_checkout_corpus "datafusion" "$DATAFUSION_REPO" "$DATAFUSION_SHA" "$DATAFUSION_SPARSE_PATH"
    DIALECT="standard"
    GLOB_ARGS=("$CORPUS_DIR/datafusion/datafusion/sqllogictest/test_files/**/*.slt")
    ;;
  duckdb_[0-3])
    PART_ID="${SHARD#duckdb_}"
    sparse_checkout_corpus "duckdb" "$DUCKDB_REPO" "$DUCKDB_SHA" "$DUCKDB_SPARSE_PATH"
    DIALECT="duckdb"
    PART_ARGS=(--partition-count 4 --partition-id "$PART_ID")
    GLOB_ARGS=("$CORPUS_DIR/duckdb/test/sql/**/*.test")
    ;;
  sqlite_core)
    sparse_checkout_corpus "sqlite" "$SQLITE_REPO" "$SQLITE_SHA" "$SQLITE_SPARSE_PATH"
    DIALECT="sqlite"
    GLOB_ARGS=(
      "$CORPUS_DIR/sqlite/test/select*.test"
      "$CORPUS_DIR/sqlite/test/evidence/*.test"
    )
    ;;
  sqlite_index_[0-4])
    PART_ID="${SHARD#sqlite_index_}"
    sparse_checkout_corpus "sqlite" "$SQLITE_REPO" "$SQLITE_SHA" "$SQLITE_SPARSE_PATH"
    DIALECT="sqlite"
    PART_ARGS=(--partition-count 5 --partition-id "$PART_ID")
    GLOB_ARGS=("$CORPUS_DIR/sqlite/test/index/**/*.test")
    ;;
  sqlite_random_[0-9]|sqlite_random_1[0-1])
    PART_ID="${SHARD#sqlite_random_}"
    sparse_checkout_corpus "sqlite" "$SQLITE_REPO" "$SQLITE_SHA" "$SQLITE_SPARSE_PATH"
    DIALECT="sqlite"
    PART_ARGS=(--partition-count 12 --partition-id "$PART_ID")
    GLOB_ARGS=("$CORPUS_DIR/sqlite/test/random/**/*.test")
    ;;
  *)
    echo "Error: unknown shard '$SHARD'" >&2
    usage
    exit 2
    ;;
esac

echo "[SLT-DIFF] Running shard '${SHARD}' (dialect=${DIALECT}, jobs=${JOBS}, timeout=${TIMEOUT_MS}ms)..."
set +e
"$RUNNER_BIN" \
  --diff \
  --host 127.0.0.1 \
  --port "$BASE_PORT" \
  --target-host 127.0.0.1 \
  --target-port "$YAAP_PORT" \
  --user postgres \
  --db postgres \
  --dialect "$DIALECT" \
  --jobs "$JOBS" \
  --statement-timeout-ms "$TIMEOUT_MS" \
  --ignore-decimal-trailing-zeros \
  --exclude-file "$REPO_ROOT/tests/slt_diff/exclude_list.txt" \
  --dump-failures "$FAILURE_DIR" \
  --color never \
  "${PART_ARGS[@]}" \
  "${GLOB_ARGS[@]}" 2>&1 | tee "$LOG_FILE"
STATUS="${PIPESTATUS[0]}"
set -e

if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
  {
    echo "### SLT Differential Shard: \`${SHARD}\`"
    echo '```text'
    grep -E "^(Elapsed:|Queries Matched:|YaapPlan Execution Coverage:|Result:)" "$LOG_FILE" || tail -n 15 "$LOG_FILE"
    echo '```'
  } >> "$GITHUB_STEP_SUMMARY"
fi

exit "$STATUS"
