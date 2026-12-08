#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Reproducible TPC-H SF=100 Benchmark Suite (4 Isolated Passes)
#   1. cold_yaap   : Cold OS page cache + empty shared_buffers (no pg_prewarm)
#   2. warm_yaap   : Full 8-table pg_prewarm into shared_buffers
#   3. cold_duckdb : Cold OS page cache + empty shared_buffers (no pg_prewarm)
#   4. warm_duckdb : Full 8-table pg_prewarm into shared_buffers
#
# Target Reference Hardware: 64 vCPU / 256 GiB RAM / 512 GiB Disk
# Isolation Guarantee:
#   - Every pass starts a dedicated container (--rm) and cleanly stops PG on exit.
#   - shared_preload_libraries contains ONLY the engine under test.
#   - pg_extension verifies the competing extension is completely absent (0 rows).
#   - Before each Cold pass, PG is stopped and OS page cache is evicted via
#     host drop_caches (if permitted) + posix_fadvise(POSIX_FADV_DONTNEED).
#
# Quick Usage:
#   # Default (GHCR multi-arch image):
#   ./scripts/bench_sf100_4pass.sh
#
#   # Using Aliyun ACR mirror image in China regions:
#   IMAGE=crpi-9ia94hsbbkz1szy1.cn-shanghai.personal.cr.aliyuncs.com/yaap/pg_yaap:v0.0.4 \
#     ./scripts/bench_sf100_4pass.sh
# ==============================================================================

IMAGE="${IMAGE:-ghcr.io/yuuch/pg_yaap:main}"
TPCH_SF="${TPCH_SF:-100}"

BASE_DIR="${BASE_DIR:-$PWD/yaap_sf100_bench}"
PGDATA_HOST="${PGDATA_HOST:-$BASE_DIR/pgdata}"
TMP_DIR="${TMP_DIR:-$BASE_DIR/tpch-tmp}"
LOG_DIR="${LOG_DIR:-$BASE_DIR/logs}"

# Memory & PostgreSQL settings tuned for 256 GiB RAM + 512 GiB Disk + 64 vCPU
# Entire TPC-H SF=100 dataset on disk is ~129 GiB (~127.2 GiB tables), so
# 136GB shared_buffers holds 100% of all 8 tables while leaving ~120 GiB headroom.
PG_SHARED_BUFFERS="${PG_SHARED_BUFFERS:-136GB}"
SHM_SIZE="${SHM_SIZE:-96g}"
PG_MAX_WORKER_PROCESSES="${PG_MAX_WORKER_PROCESSES:-128}"
PG_MAX_PARALLEL_WORKERS="${PG_MAX_PARALLEL_WORKERS:-96}"
PG_IO_METHOD="${PG_IO_METHOD:-sync}"

# pg_yaap parameters (tuned for 64-core EPYC / 256 GiB class server)
YAAP_WORKERS="${YAAP_WORKERS:-56}"
YAAP_MEMORY_LIMIT="${YAAP_MEMORY_LIMIT:-64GB}"
YAAP_JIT="${YAAP_JIT:-auto}"
YAAP_TIMEOUT="${YAAP_TIMEOUT:-300s}"

# pg_duckdb parameters (sweet spot from Q01 sweep on 64-core EPYC 9T34: 64 / 16 / 16)
DUCKDB_THREADS="${DUCKDB_THREADS:-64}"
DUCKDB_SCAN_WORKERS="${DUCKDB_SCAN_WORKERS:-16}"
DUCKDB_SCAN_THREADS="${DUCKDB_SCAN_THREADS:-16}"
DUCKDB_MEMORY_MB="${DUCKDB_MEMORY_MB:-49152}"   # 48 GiB
DUCKDB_TIMEOUT="${DUCKDB_TIMEOUT:-300s}"

LOAD_SHM_SIZE="${LOAD_SHM_SIZE:-48g}"
LOAD_SHARED_BUFFERS="${LOAD_SHARED_BUFFERS:-32GB}"
LOAD_YAAP_MEMORY="${LOAD_YAAP_MEMORY:-16GB}"

# Pass selection (default runs all 4 passes in isolated order)
PASSES="${PASSES:-cold_yaap warm_yaap cold_duckdb warm_duckdb}"
SKIP_LOAD="${SKIP_LOAD:-0}"

mkdir -p "$BASE_DIR" "$PGDATA_HOST" "$TMP_DIR" "$LOG_DIR"
chmod 1777 "$TMP_DIR" "$LOG_DIR"

RUN_TS="$(date +%Y%m%d_%H%M%S)"
MASTER_LOG="${LOG_DIR}/bench_sf${TPCH_SF}_${RUN_TS}.log"
SUMMARY_FILE="${LOG_DIR}/summary_sf${TPCH_SF}_${RUN_TS}.txt"

log() {
  printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$MASTER_LOG"
}

check_host_resources() {
  log "=== Host Hardware & Environment ==="
  {
    echo "Hostname : $(hostname)"
    echo "Kernel   : $(uname -a)"
    echo "vCPUs    : $(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo unknown)"
    if command -v free >/dev/null 2>&1; then free -h; fi
    df -Th "$BASE_DIR" 2>/dev/null || df -h "$BASE_DIR"
    echo "Image    : $IMAGE"
    echo "SF       : $TPCH_SF"
    echo "PGDATA   : $PGDATA_HOST"
    echo "Config   : shared_buffers=${PG_SHARED_BUFFERS}, shm=${SHM_SIZE}, io_method=${PG_IO_METHOD}"
    echo "pg_yaap  : workers=${YAAP_WORKERS}, mem=${YAAP_MEMORY_LIMIT}, jit=${YAAP_JIT}, timeout=${YAAP_TIMEOUT}"
    echo "pg_duckdb: threads=${DUCKDB_THREADS}, scan_workers=${DUCKDB_SCAN_WORKERS}, scan_threads=${DUCKDB_SCAN_THREADS}, max_memory=${DUCKDB_MEMORY_MB}MB, timeout=${DUCKDB_TIMEOUT}"
  } | tee -a "$MASTER_LOG"

  if [[ "$TPCH_SF" == "100" && ! -s "${PGDATA_HOST}/PG_VERSION" ]]; then
    local avail_kb
    avail_kb=$(df -Pk "$BASE_DIR" | awk 'NR==2 {print $4}')
    if [[ "$avail_kb" =~ ^[0-9]+$ ]] && (( avail_kb < 280 * 1024 * 1024 )); then
      log "WARNING: Available disk under ${BASE_DIR} is $((avail_kb / 1024 / 1024)) GiB (< 280 GiB). SF=100 loading peaks around ~260 GiB before temporary DuckDB/CSV cleanup."
    fi
  fi
}

cleanup_containers() {
  local name
  for name in pg_yaap_sf100_load pg_yaap_sf100_prep pg_yaap_sf100_cold_yaap pg_yaap_sf100_warm_yaap pg_yaap_sf100_cold_duckdb pg_yaap_sf100_warm_duckdb; do
    docker rm -f "$name" >/dev/null 2>&1 || true
  done
}
trap cleanup_containers EXIT

ensure_tpch_loaded() {
  if [[ "$SKIP_LOAD" == "1" && -s "${PGDATA_HOST}/PG_VERSION" ]]; then
    log "SKIP_LOAD=1 set and PGDATA exists; skipping load-tpch."
    return 0
  fi

  log "=== Step 0: Ensuring TPC-H SF=${TPCH_SF} is loaded into ${PGDATA_HOST} ==="
  cleanup_containers
  docker run --rm --name pg_yaap_sf100_load \
    --shm-size="$LOAD_SHM_SIZE" \
    --security-opt seccomp=unconfined \
    -v "${PGDATA_HOST}:/var/lib/postgresql/data" \
    -v "${TMP_DIR}:/tmp/yaap-tpch-gen" \
    -e PG_SHARED_BUFFERS="$LOAD_SHARED_BUFFERS" \
    -e YAAP_MEMORY_LIMIT="$LOAD_YAAP_MEMORY" \
    -e PG_MAX_WORKER_PROCESSES="$PG_MAX_WORKER_PROCESSES" \
    -e PG_MAX_PARALLEL_WORKERS="$PG_MAX_PARALLEL_WORKERS" \
    "$IMAGE" \
    load-tpch --sf "$TPCH_SF" 2>&1 | tee -a "$MASTER_LOG"

  # Ensure temporary load artifacts never linger on the 512G disk
  rm -rf "${TMP_DIR:?}/"*
  (df -Th "$BASE_DIR" 2>/dev/null || df -h "$BASE_DIR") | tee -a "$MASTER_LOG"
}

drop_all_caches() {
  local label="$1"
  log "[$label] Stopping any residual PG and clearing OS page cache..."
  docker run --rm -i --name pg_yaap_sf100_prep \
    --entrypoint bash \
    --security-opt seccomp=unconfined \
    -v "${PGDATA_HOST}:/var/lib/postgresql/data" \
    "$IMAGE" -s <<'DROP_OUTER' 2>&1 | tee -a "$MASTER_LOG"
set -euo pipefail
PGDATA=/var/lib/postgresql/data
if [[ -f "${PGDATA}/postmaster.pid" ]]; then
  gosu postgres /usr/lib/postgresql/18/bin/pg_ctl -D "${PGDATA}" -m fast -w stop >/dev/null 2>&1 || true
  rm -f "${PGDATA}/postmaster.pid"
fi
python3 - "$PGDATA" <<'PYEOF'
import ctypes, os, sys, time
pgdata = sys.argv[1]
libc = ctypes.CDLL("libc.so.6")
cnt, tot_bytes, t0 = 0, 0, time.monotonic()
for root, _, files in os.walk(pgdata):
    for fn in files:
        p = os.path.join(root, fn)
        try:
            st = os.lstat(p)
            if not os.path.isfile(p) or os.path.islink(p):
                continue
            fd = os.open(p, os.O_RDONLY)
            try:
                os.fsync(fd)
                rc = libc.posix_fadvise(fd, ctypes.c_longlong(0), ctypes.c_longlong(0), ctypes.c_int(4))
                if rc == 0:
                    cnt += 1
                    tot_bytes += st.st_size
            finally:
                os.close(fd)
        except Exception:
            pass
print(f"[cold] posix_fadvise(DONTNEED) evicted {cnt} files ({tot_bytes/1024**3:.2f} GiB) in {time.monotonic()-t0:.1f}s")
PYEOF
DROP_OUTER

  if [[ "$(id -u)" -eq 0 ]]; then
    sync
    echo 3 > /proc/sys/vm/drop_caches
    log "[$label] Host /proc/sys/vm/drop_caches=3 executed."
  elif sudo -n true >/dev/null 2>&1; then
    sync
    echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null
    log "[$label] Host sudo -n drop_caches=3 executed."
  else
    log "[$label] Note: no passwordless sudo for /proc/sys/vm/drop_caches; PGDATA page cache was evicted via posix_fadvise(DONTNEED)."
  fi
  if command -v free >/dev/null 2>&1; then
    free -h | tee -a "$MASTER_LOG"
  fi
}

prepare_exclusive_engine() {
  local target_engine="$1"   # pg_yaap | pg_duckdb
  local other_engine
  if [[ "$target_engine" == "pg_yaap" ]]; then
    other_engine="pg_duckdb"
  else
    other_engine="pg_yaap"
  fi

  log "[prep] Isolating extension state for ${target_engine} (ensuring ${other_engine} is completely removed)..."
  docker run --rm -i --name pg_yaap_sf100_prep \
    --shm-size=4g \
    --security-opt seccomp=unconfined \
    --entrypoint bash \
    -v "${PGDATA_HOST}:/var/lib/postgresql/data" \
    -e TARGET_ENGINE="$target_engine" \
    -e OTHER_ENGINE="$other_engine" \
    -e PG_SHARED_BUFFERS="2GB" \
    -e YAAP_MEMORY_LIMIT="1GB" \
    -e PG_MAX_WORKER_PROCESSES="$PG_MAX_WORKER_PROCESSES" \
    -e PG_MAX_PARALLEL_WORKERS="$PG_MAX_PARALLEL_WORKERS" \
    "$IMAGE" -s <<'PREP_OUTER' 2>&1 | tee -a "$MASTER_LOG"
set -euo pipefail
PGDATA=/var/lib/postgresql/data
rm -f "${PGDATA}/postmaster.pid"
mkdir -p /var/run/postgresql
chown -R postgres:postgres /var/run/postgresql "${PGDATA}"

exec gosu postgres bash -s <<'PG_PREP'
set -euo pipefail
export PATH="/usr/lib/postgresql/18/bin:${PATH}"
PGDATA=/var/lib/postgresql/data
write_conf=/opt/pg_yaap/tpch/write_pg_conf.sh
psql_cmd=(psql -X -v ON_ERROR_STOP=1 -h /var/run/postgresql -p 5432 -U postgres -d tpch)
target_engine="$TARGET_ENGINE"
other_engine="$OTHER_ENGINE"

stop_pg() {
  pg_ctl -D "$PGDATA" -m fast -w stop >/dev/null 2>&1 || true
}
trap stop_pg EXIT

# 1) Boot under other_engine preload first so DROP EXTENSION CASCADE runs cleanly if other_engine is installed.
"$write_conf" "$PGDATA" "$other_engine" 4 1GB
pg_ctl -D "$PGDATA" -o "-c listen_addresses='' -k /var/run/postgresql -p 5432" -w start >/dev/null
"${psql_cmd[@]}" -c "DROP EXTENSION IF EXISTS ${other_engine} CASCADE;" >/dev/null
stop_pg

# 2) Switch shared_preload_libraries exclusively to target_engine, install target_engine, verify, and stop cleanly.
"$write_conf" "$PGDATA" "$target_engine" 4 1GB
pg_ctl -D "$PGDATA" -o "-c listen_addresses='' -k /var/run/postgresql -p 5432" -w start >/dev/null
"${psql_cmd[@]}" -c "DROP EXTENSION IF EXISTS ${other_engine} CASCADE; CREATE EXTENSION IF NOT EXISTS ${target_engine};" >/dev/null
remaining=$("${psql_cmd[@]}" -qAt -c "SELECT count(*) FROM pg_extension WHERE extname = '${other_engine}';")
if [[ "$remaining" != "0" ]]; then
  echo "ERROR: ${other_engine} still present in pg_extension!" >&2
  exit 1
fi
preload=$("${psql_cmd[@]}" -qAt -c "SHOW shared_preload_libraries;")
echo "[prep] verified shared_preload_libraries='${preload}', ${other_engine} count=${remaining}"
stop_pg
PG_PREP
PREP_OUTER
}

run_pass() {
  local pass_name="$1"   # cold_yaap | warm_yaap | cold_duckdb | warm_duckdb
  local engine mode workers mem_arg pass_log json_out
  case "$pass_name" in
    cold_yaap)   engine="pg_yaap";   mode="cold"; workers="$YAAP_WORKERS";   mem_arg="$YAAP_MEMORY_LIMIT" ;;
    warm_yaap)   engine="pg_yaap";   mode="warm"; workers="$YAAP_WORKERS";   mem_arg="$YAAP_MEMORY_LIMIT" ;;
    cold_duckdb) engine="pg_duckdb"; mode="cold"; workers="$DUCKDB_THREADS"; mem_arg="$YAAP_MEMORY_LIMIT" ;;
    warm_duckdb) engine="pg_duckdb"; mode="warm"; workers="$DUCKDB_THREADS"; mem_arg="$YAAP_MEMORY_LIMIT" ;;
    *) echo "Unknown pass: $pass_name" >&2; exit 2 ;;
  esac

  pass_log="${LOG_DIR}/${pass_name}_sf${TPCH_SF}_${RUN_TS}.log"
  json_out="${LOG_DIR}/${pass_name}.json"

  log ""
  log "======================================================================"
  log "=== Starting Pass: ${pass_name} (engine=${engine}, mode=${mode}) ==="
  log "======================================================================"

  prepare_exclusive_engine "$engine"
  if [[ "$mode" == "cold" ]]; then
    drop_all_caches "$pass_name"
  fi

  docker run --rm -i --name "pg_yaap_sf100_${pass_name}" \
    --shm-size="$SHM_SIZE" \
    --security-opt seccomp=unconfined \
    -v "${PGDATA_HOST}:/var/lib/postgresql/data" \
    -v "${LOG_DIR}:/bench_logs" \
    -e PASS_NAME="$pass_name" \
    -e ENGINE="$engine" \
    -e CACHE_MODE="$mode" \
    -e PG_SHARED_BUFFERS="$PG_SHARED_BUFFERS" \
    -e PG_IO_METHOD="$PG_IO_METHOD" \
    -e PG_MAX_WORKER_PROCESSES="$PG_MAX_WORKER_PROCESSES" \
    -e PG_MAX_PARALLEL_WORKERS="$PG_MAX_PARALLEL_WORKERS" \
    -e YAAP_WORKERS="$YAAP_WORKERS" \
    -e YAAP_MEMORY_LIMIT="$YAAP_MEMORY_LIMIT" \
    -e YAAP_JIT="$YAAP_JIT" \
    -e YAAP_TIMEOUT="$YAAP_TIMEOUT" \
    -e DUCKDB_THREADS="$DUCKDB_THREADS" \
    -e DUCKDB_SCAN_WORKERS="$DUCKDB_SCAN_WORKERS" \
    -e DUCKDB_SCAN_THREADS="$DUCKDB_SCAN_THREADS" \
    -e DUCKDB_MEMORY_MB="$DUCKDB_MEMORY_MB" \
    -e DUCKDB_TIMEOUT="$DUCKDB_TIMEOUT" \
    -e WORKERS_ARG="$workers" \
    -e MEM_ARG="$mem_arg" \
    "$IMAGE" \
    bash -s <<'OUTER' 2>&1 | tee "$pass_log" | tee -a "$MASTER_LOG"
set -euo pipefail
PGDATA="${PGDATA:-/var/lib/postgresql/data}"
rm -f "${PGDATA}/postmaster.pid"

python3 -u - "$PGDATA" <<'PYEOF'
import atexit
import json
import os
import re
import signal
import subprocess
import sys
import time

pgdata = sys.argv[1]
pass_name = os.environ["PASS_NAME"]
engine = os.environ["ENGINE"]
cache_mode = os.environ["CACHE_MODE"]
io_method = os.environ["PG_IO_METHOD"]
workers_arg = os.environ["WORKERS_ARG"]
mem_arg = os.environ["MEM_ARG"]

write_conf = "/opt/pg_yaap/tpch/write_pg_conf.sh"
psql_base = ["stdbuf", "-oL", "-eL", "psql", "-X", "-h", "/var/run/postgresql", "-p", "5432", "-U", "postgres", "-d", "tpch"]
time_re = re.compile(r"Time:\s+([0-9.]+)\s+ms")


def parse_timeout_ms(t):
    m = re.match(r"^\s*([0-9]+)\s*s\s*$", t, re.I)
    return float(m.group(1)) * 1000.0 if m else 180000.0


def stop_pg():
    subprocess.run(["pg_ctl", "-D", pgdata, "-m", "fast", "-w", "stop"],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)


atexit.register(stop_pg)
for sig in (signal.SIGINT, signal.SIGTERM):
    signal.signal(sig, lambda *_: sys.exit(130))


subprocess.run([write_conf, pgdata, engine, workers_arg, mem_arg], check=True)
subprocess.run(
    ["pg_ctl", "-D", pgdata, "-l", f"{pgdata}/bench_{pass_name}.log",
     "-o", f"-c io_method={io_method} -c listen_addresses='' -k /var/run/postgresql -p 5432",
     "-w", "start"],
    check=True,
)

# Verify strict single-engine hook isolation inside running PG instance
preload = subprocess.check_output([*psql_base, "-qAt", "-c", "SHOW shared_preload_libraries;"], text=True).strip()
exts = subprocess.check_output(
    [*psql_base, "-qAt", "-c",
     "SELECT extname FROM pg_extension WHERE extname IN ('pg_yaap', 'pg_duckdb') ORDER BY extname;"],
    text=True,
).strip().splitlines()
print(f"[{pass_name}] shared_buffers={os.environ['PG_SHARED_BUFFERS']}, shared_preload_libraries='{preload}', installed_extensions={exts}", flush=True)
other_ext = "pg_duckdb" if engine == "pg_yaap" else "pg_yaap"
if preload != engine or other_ext in exts or engine not in exts:
    raise RuntimeError(f"Hook isolation check failed! preload={preload}, exts={exts}, expected only {engine}")

if engine == "pg_yaap":
    jit_state = subprocess.check_output([*psql_base, "-qAt", "-c", "SELECT yaap_jit_available();"], text=True).strip()
    print(f"[{pass_name}] yaap_jit_available() = {jit_state}", flush=True)

if cache_mode == "warm":
    prefix = "SET duckdb.force_execution = false; " if engine == "pg_duckdb" else ""
    subprocess.run([*psql_base, "-v", "ON_ERROR_STOP=1", "-c",
                    f"{prefix}CREATE EXTENSION IF NOT EXISTS pg_prewarm;"], check=True)
    for tbl in ["region", "nation", "supplier", "customer", "part", "partsupp", "orders", "lineitem"]:
        t0 = time.monotonic()
        print(f"[{pass_name}] prewarm {tbl} ...", end=" ", flush=True)
        out = subprocess.check_output(
            [*psql_base, "-qAt", "-v", "ON_ERROR_STOP=1", "-c",
             f"{prefix}SELECT pg_size_pretty(pg_relation_size('{tbl}')), pg_prewarm('{tbl}', 'buffer', 'main');"],
            text=True,
        ).strip().splitlines()[-1]
        print(f"done ({out}, {time.monotonic()-t0:.1f}s)", flush=True)
else:
    print(f"[{pass_name}] Cold cache mode: skipping pg_prewarm.", flush=True)


def prep_duckdb_q15(qsql):
    out = []
    for stmt in [s.strip() for s in qsql.split(";") if s.strip()]:
        u = stmt.upper()
        if "CREATE VIEW" in u or "DROP VIEW" in u:
            out.extend(["SET duckdb.force_execution = false;", stmt + ";", "SET duckdb.force_execution = true;"])
        else:
            out.append(stmt + ";")
    return "\n".join(out)


if engine == "pg_yaap":
    timeout = os.environ["YAAP_TIMEOUT"]
    setup_cmds = [
        f"SET statement_timeout = '{timeout}';",
        "SET pg_yaap.enabled = on;",
        f"SET pg_yaap.parallel_max_workers = {os.environ['YAAP_WORKERS']};",
        "SET pg_yaap.leader_participation = on;",
        f"SET pg_yaap.memory_limit = '{os.environ['YAAP_MEMORY_LIMIT']}';",
        f"SET pg_yaap.jit = '{os.environ['YAAP_JIT']}';",
    ]
else:
    timeout = os.environ["DUCKDB_TIMEOUT"]
    setup_cmds = [
        f"SET statement_timeout = '{timeout}';",
        "SET duckdb.force_execution = true;",
        f"SET duckdb.max_memory = {os.environ['DUCKDB_MEMORY_MB']};",
        f"SET duckdb.threads = {os.environ['DUCKDB_THREADS']};",
        f"SET duckdb.max_workers_per_postgres_scan = {os.environ['DUCKDB_SCAN_WORKERS']};",
        f"SET duckdb.threads_for_postgres_scan = {os.environ['DUCKDB_SCAN_THREADS']};",
    ]

# Verify Q01 plan only in warm mode beforehand (in cold mode check after Q22 so Q01 starts truly cold)
if cache_mode == "warm":
    print(f"\n=== [{pass_name}] Checking Q01 EXPLAIN ===", flush=True)
    q1_sql = open("/opt/pg_yaap/tpch/queries/q1.sql").read().strip()
    subprocess.run([*psql_base, "-v", "ON_ERROR_STOP=1"],
                   input="\n".join([*setup_cmds, f"EXPLAIN {q1_sql}"]) + "\n",
                   text=True, check=True)

print(f"\n=== [{pass_name}] Running Q01..Q22 (timeout={timeout}) ===", flush=True)
lines = [
    r"\set ON_ERROR_STOP 1",
    r"\pset pager off",
    r"\pset format unaligned",
    r"\pset tuples_only on",
    r"\pset footer off",
    *setup_cmds,
    r"\unset ON_ERROR_STOP",
    r"\timing on",
]
for q in range(1, 23):
    qsql = open(f"/opt/pg_yaap/tpch/queries/q{q}.sql").read()
    lines.append(f"\\echo __QSTART_{q}__")
    lines.append(prep_duckdb_q15(qsql) if (engine == "pg_duckdb" and q == 15) else qsql.strip())
    lines.append(f"\\echo __QEND_{q}__")

proc = subprocess.Popen(
    psql_base,
    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    text=True, bufsize=1,
)
assert proc.stdin is not None and proc.stdout is not None
proc.stdin.write("\n".join(lines) + "\n")
proc.stdin.close()

res = {}
cap_ms = parse_timeout_ms(timeout)
cur_q, buf = None, []
for raw_line in proc.stdout:
    s = raw_line.strip()
    if s.startswith("__QSTART_"):
        cur_q = int(s[9:-2])
        buf = []
        print(f"[{pass_name}] running Q{cur_q:02d} ...", end=" ", flush=True)
    elif s.startswith("__QEND_") and cur_q is not None:
        blk = "\n".join(buf)
        low = blk.lower()
        if "statement timeout" in low or "query cancelled" in low or "canceling statement" in low:
            res[cur_q] = ("TIMEOUT", cap_ms)
        elif "ERROR:" in blk:
            err_line = next((ln for ln in blk.splitlines() if "ERROR:" in ln), "ERROR")
            res[cur_q] = ("ERR", 0.0)
            print(f"ERR ({err_line}) |", end=" ", flush=True)
        else:
            ms = sum(float(x) for x in time_re.findall(blk))
            res[cur_q] = ("PASS", ms)
        print(f"{res[cur_q][0]} {res[cur_q][1]:.2f} ms", flush=True)
        cur_q = None
    elif cur_q is not None:
        buf.append(raw_line)
proc.wait()

if cache_mode == "cold":
    print(f"\n=== [{pass_name}] Post-run Q01 EXPLAIN verification ===", flush=True)
    q1_sql = open("/opt/pg_yaap/tpch/queries/q1.sql").read().strip()
    subprocess.run([*psql_base, "-v", "ON_ERROR_STOP=1"],
                   input="\n".join([*setup_cmds, f"EXPLAIN {q1_sql}"]) + "\n",
                   text=True, check=False)

total_ms = 0.0
passed = 0
print(f"\n[{pass_name}] Query | Status  | Time (ms)   | Time (s)", flush=True)
print("-" * 56, flush=True)
for q in range(1, 23):
    st, ms = res.get(q, ("ERR", 0.0))
    if st in ("PASS", "TIMEOUT"):
        total_ms += ms
    if st == "PASS":
        passed += 1
    print(f"[{pass_name}] Q{q:02d}   | {st:<7} | {ms:11.2f} | {ms/1000.0:8.3f}", flush=True)
print("-" * 56, flush=True)
print(f"[{pass_name}] PASS={passed}/22 | TOTAL={total_ms:.2f} ms ({total_ms/1000.0:.2f} s)", flush=True)

payload = {
    "pass": pass_name,
    "engine": engine,
    "cache_mode": cache_mode,
    "passed": passed,
    "total_ms": total_ms,
    "queries": {str(q): {"status": res.get(q, ("ERR", 0.0))[0], "ms": res.get(q, ("ERR", 0.0))[1]} for q in range(1, 23)},
}
with open(f"/bench_logs/{pass_name}.json", "w") as f:
    json.dump(payload, f, indent=2)
PYEOF
OUTER
}

print_combined_summary() {
  python3 - "$LOG_DIR" "$SUMMARY_FILE" <<'PYEOF'
import json, os, sys

log_dir, summary_file = sys.argv[1], sys.argv[2]
order = ["cold_yaap", "warm_yaap", "cold_duckdb", "warm_duckdb"]
data = {}
for p in order:
    fp = os.path.join(log_dir, f"{p}.json")
    if os.path.isfile(fp):
        with open(fp) as f:
            data[p] = json.load(f)

if not data:
    print("No pass JSON results found.")
    sys.exit(0)

def fmt(p, q):
    if p not in data:
        return "     N/A"
    info = data[p]["queries"][str(q)]
    st, ms = info["status"], info["ms"]
    if st == "PASS":
        return f"{ms:10.2f}"
    if st == "TIMEOUT":
        return f">{ms:.0f}(TO)"
    return f"{st:>10}"

lines = []
lines.append("Query | cold_yaap(ms) | warm_yaap(ms) | cold_duckdb(ms) | warm_duckdb(ms) | Cold(D/Y) | Warm(D/Y)")
lines.append("-" * 101)
for q in range(1, 23):
    cy = data.get("cold_yaap", {}).get("queries", {}).get(str(q))
    wy = data.get("warm_yaap", {}).get("queries", {}).get(str(q))
    cd = data.get("cold_duckdb", {}).get("queries", {}).get(str(q))
    wd = data.get("warm_duckdb", {}).get("queries", {}).get(str(q))
    rc = f"{cd['ms']/cy['ms']:8.2f}x" if (cy and cd and cy["status"]=="PASS" and cy["ms"]>0 and cd["status"] in ("PASS","TIMEOUT")) else "        -"
    rw = f"{wd['ms']/wy['ms']:8.2f}x" if (wy and wd and wy["status"]=="PASS" and wy["ms"]>0 and wd["status"] in ("PASS","TIMEOUT")) else "        -"
    lines.append(f"Q{q:02d}   | {fmt('cold_yaap', q):>13} | {fmt('warm_yaap', q):>13} | {fmt('cold_duckdb', q):>15} | {fmt('warm_duckdb', q):>15} | {rc:>9} | {rw:>9}")

lines.append("-" * 101)
def tot_str(p):
    if p not in data:
        return "     N/A"
    return f"{data[p]['total_ms']/1000.0:7.2f}s({data[p]['passed']}/22)"

cy_t = data.get("cold_yaap", {}).get("total_ms", 0.0)
wy_t = data.get("warm_yaap", {}).get("total_ms", 0.0)
cd_t = data.get("cold_duckdb", {}).get("total_ms", 0.0)
wd_t = data.get("warm_duckdb", {}).get("total_ms", 0.0)
rc_t = f"{cd_t/cy_t:8.2f}x" if (cy_t > 0 and cd_t > 0) else "        -"
rw_t = f"{wd_t/wy_t:8.2f}x" if (wy_t > 0 and wd_t > 0) else "        -"
lines.append(f"TOTAL | {tot_str('cold_yaap'):>13} | {tot_str('warm_yaap'):>13} | {tot_str('cold_duckdb'):>15} | {tot_str('warm_duckdb'):>15} | {rc_t:>9} | {rw_t:>9}")

out = "\n".join(lines)
print("\n" + out)
with open(summary_file, "w") as f:
    f.write(out + "\n")
PYEOF
}

check_host_resources
ensure_tpch_loaded

for p in $PASSES; do
  run_pass "$p"
done

# Leave PGDATA in clean pg_yaap state after completion
prepare_exclusive_engine "pg_yaap"
print_combined_summary | tee -a "$MASTER_LOG"
log "Done! Logs: ${MASTER_LOG}, Summary: ${SUMMARY_FILE}"
