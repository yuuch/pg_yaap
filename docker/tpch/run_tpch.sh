#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

SF="${TPCH_SF:-1}"
DB_NAME="${PGDATABASE:-tpch}"
PG_HOST="${PGHOST:-/var/run/postgresql}"
PG_PORT="${PGPORT:-5432}"
PG_USER="${PGUSER:-${POSTGRES_USER:-postgres}}"
PGDATA_DIR="${PGDATA:-}"
WORKERS="${YAAP_WORKERS:-}"
MEMORY_LIMIT="${YAAP_MEMORY_LIMIT:-}"
NUMERIC_MODE="${YAAP_NUMERIC_MODE:-bounded}"
LOAD_JOBS="${LOAD_JOBS:-}"
QUERIES="all"
RUNS=1
WARMUP=0
TIMEOUT="120s"
PG_TIMEOUT="30s"
DUCKDB_TIMEOUT=""
COMPARE=1
TRACE=0
EXPLAIN=0
RELOAD=0
SKIP_LOAD=0
OUTPUT_DIR=""

usage() {
  cat <<'EOF'
Usage: pg_yaap_tpch [options]

Stream/load TPC-H via tpcgen-cli (if needed) and benchmark TPC-H queries.
In default compare mode with --pgdata (used by `docker run ... tpch`), runs a
3-way restart comparison using identical PostgreSQL server settings (with
io_method=worker enabled):
  1) Native PostgreSQL 19  (no extension preloaded)
  2) Restart -> pg_yaap    (shared_preload_libraries = 'pg_yaap')
  3) Restart -> pg_duckdb  (shared_preload_libraries = 'pg_duckdb')

Use --yaap-only to benchmark pg_yaap alone without restarting/comparing.

Options:
  --sf <N>                 TPC-H scale factor (default: 1)
  --jobs <N>               Parallel load streams passed to pg_yaap_load_tpch
  --reload                 Force regenerate and reload TPC-H tables before running
  --skip-load              Skip automatic data check/load (assume DB is ready)
  --db <name>              Target database (default: tpch)
  --host <host>            PostgreSQL host / socket dir (default: /var/run/postgresql)
  --port <port>            PostgreSQL port (default: 5432)
  --user <user>            PostgreSQL user (default: postgres)
  --pgdata <dir>           Managed PGDATA directory for clean engine restarts
  --workers <N>            Execution workers (default: min(nproc, 12))
  --memory-limit <size>    Engine memory limit (e.g. 1GB, 4GB; default: server setting)
  --numeric-mode <mode>    pg_yaap.numeric_mode: bounded | strict (default: bounded)
  --queries <spec>         Query list or ranges, e.g. '1,3,6' or '1-10' or 'all' (default: all)
  --runs <N>               Timed runs per query for pg_yaap/pg_duckdb (default: 1)
  --warmup                 Run 1 unmeasured warmup pass for pg_yaap/pg_duckdb
  --timeout <dur>          statement_timeout for pg_yaap (default: 120s)
  --duckdb-timeout <dur>   statement_timeout for pg_duckdb (default: same as --timeout)
  --pg-timeout <dur>       statement_timeout for native PostgreSQL 19 (default: 30s)
  --compare                Compare PG 19 vs pg_yaap vs pg_duckdb (default: on)
  --compare-all            Alias for --compare
  --compare-pg             Alias for --compare
  --yaap-only              Run pg_yaap only without comparison
  --no-compare             Alias for --yaap-only
  --no-compare-pg          Alias for --yaap-only
  --trace                  Enable client_min_messages = debug1
  --explain                Print YAAP EXPLAIN plan before executing each query
  --output-dir <dir>       Write per-query outputs and summary.json into <dir>
  -h, --help               Show this help message
EOF
}

while (($#)); do
  case "$1" in
    --sf)             SF="${2:?--sf requires a value}"; shift 2 ;;
    --jobs)           LOAD_JOBS="${2:?--jobs requires a value}"; shift 2 ;;
    --reload)         RELOAD=1; shift ;;
    --skip-load)      SKIP_LOAD=1; shift ;;
    --db)             DB_NAME="${2:?--db requires a value}"; shift 2 ;;
    --host)           PG_HOST="${2:?--host requires a value}"; shift 2 ;;
    --port)           PG_PORT="${2:?--port requires a value}"; shift 2 ;;
    --user)           PG_USER="${2:?--user requires a value}"; shift 2 ;;
    --pgdata)         PGDATA_DIR="${2:?--pgdata requires a value}"; shift 2 ;;
    --workers)        WORKERS="${2:?--workers requires a value}"; shift 2 ;;
    --memory-limit)   MEMORY_LIMIT="${2:?--memory-limit requires a value}"; shift 2 ;;
    --numeric-mode)   NUMERIC_MODE="${2:?--numeric-mode requires a value}"; shift 2 ;;
    --queries)        QUERIES="${2:?--queries requires a value}"; shift 2 ;;
    --runs)           RUNS="${2:?--runs requires a value}"; shift 2 ;;
    --warmup)         WARMUP=1; shift ;;
    --timeout)        TIMEOUT="${2:?--timeout requires a value}"; shift 2 ;;
    --duckdb-timeout) DUCKDB_TIMEOUT="${2:?--duckdb-timeout requires a value}"; shift 2 ;;
    --pg-timeout)     PG_TIMEOUT="${2:?--pg-timeout requires a value}"; shift 2 ;;
    --compare|--compare-all|--compare-pg) COMPARE=1; shift ;;
    --no-compare|--no-compare-pg|--yaap-only) COMPARE=0; shift ;;
    --trace)          TRACE=1; shift ;;
    --explain)        EXPLAIN=1; shift ;;
    --output-dir)     OUTPUT_DIR="${2:?--output-dir requires a value}"; shift 2 ;;
    -h|--help)        usage; exit 0 ;;
    *)                echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ "$NUMERIC_MODE" != "bounded" && "$NUMERIC_MODE" != "strict" ]]; then
  echo "Invalid --numeric-mode: $NUMERIC_MODE (expected bounded | strict)" >&2
  exit 2
fi

if [[ -z "$DUCKDB_TIMEOUT" ]]; then
  DUCKDB_TIMEOUT="$TIMEOUT"
fi

if [[ -z "$WORKERS" ]]; then
  cpus=$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)
  if ((cpus > 12)); then WORKERS=12; elif ((cpus < 1)); then WORKERS=1; else WORKERS="$cpus"; fi
fi

if [[ "$SKIP_LOAD" -eq 0 ]]; then
  load_args=(--sf "$SF" --db "$DB_NAME" --host "$PG_HOST" --port "$PG_PORT" --user "$PG_USER")
  if [[ -n "$LOAD_JOBS" ]]; then
    load_args+=(--jobs "$LOAD_JOBS")
  fi
  if [[ "$RELOAD" -eq 1 ]]; then
    load_args+=(--force)
  fi
  "${script_dir}/gen_load_tpch.sh" "${load_args[@]}"
fi

exec python3 - \
  --script-dir "$script_dir" \
  --query-dir "${script_dir}/queries" \
  --db "$DB_NAME" \
  --host "$PG_HOST" \
  --port "$PG_PORT" \
  --user "$PG_USER" \
  --pgdata "$PGDATA_DIR" \
  --sf "$SF" \
  --workers "$WORKERS" \
  --memory-limit "$MEMORY_LIMIT" \
  --numeric-mode "$NUMERIC_MODE" \
  --queries "$QUERIES" \
  --runs "$RUNS" \
  --warmup "$WARMUP" \
  --timeout "$TIMEOUT" \
  --duckdb-timeout "$DUCKDB_TIMEOUT" \
  --pg-timeout "$PG_TIMEOUT" \
  --compare "$COMPARE" \
  --trace "$TRACE" \
  --explain "$EXPLAIN" \
  --output-dir "$OUTPUT_DIR" <<'PYEOF'
import argparse
import json
import os
import re
import subprocess
import sys
import time
from decimal import Decimal, InvalidOperation
from pathlib import Path

TIME_RE = re.compile(r"^Time:\s+([0-9]+(?:\.[0-9]+)?)\s+ms\b", re.MULTILINE)


def parse_queries(spec: str) -> list[int]:
    if spec.strip().lower() == "all":
        return list(range(1, 23))
    out: list[int] = []
    seen = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a_s, b_s = part.split("-", 1)
            a, b = int(a_s), int(b_s)
            step = 1 if a <= b else -1
            for q in range(a, b + step, step):
                if not (1 <= q <= 22):
                    raise ValueError(f"Query number out of range 1..22: {q}")
                if q not in seen:
                    seen.add(q)
                    out.append(q)
        else:
            q = int(part)
            if not (1 <= q <= 22):
                raise ValueError(f"Query number out of range 1..22: {q}")
            if q not in seen:
                seen.add(q)
                out.append(q)
    if not out:
        raise ValueError(f"No valid queries parsed from: {spec}")
    return out


def parse_timeout_ms(timeout_str: str) -> float:
    m = re.match(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*(ms|s|min|m|h)?\s*$", timeout_str, re.I)
    if not m:
        return 30000.0
    val = float(m.group(1))
    unit = (m.group(2) or "ms").lower()
    mult = {"ms": 1.0, "s": 1000.0, "m": 60000.0, "min": 60000.0, "h": 3600000.0}[unit]
    return val * mult


def parse_timeout_seconds(timeout_str: str) -> float:
    return max(parse_timeout_ms(timeout_str) / 1000.0 + 15.0, 30.0)


def parse_memory_limit_mb(limit_str: str) -> int | None:
    if not limit_str:
        return None
    m = re.match(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*(kb|kib|mb|mib|gb|gib|tb|tib)?\s*$", limit_str, re.I)
    if not m:
        return None
    val = float(m.group(1))
    unit = (m.group(2) or "mb").lower()
    if unit in ("kb", "kib"):
        return max(1, int(val / 1024))
    if unit in ("mb", "mib"):
        return max(1, int(val))
    if unit in ("gb", "gib"):
        return max(1, int(val * 1024))
    if unit in ("tb", "tib"):
        return max(1, int(val * 1024 * 1024))
    return None


def format_ascii_table(headers: list[str], rows: list[list[str]], alignments: list[str], footer: list[str] | None = None) -> str:
    all_rows = [headers] + rows + ([footer] if footer else [])
    widths = [max(len(str(r[i])) for r in all_rows) for i in range(len(headers))]
    sep = "+" + "+".join("-" * (w + 2) for w in widths) + "+"

    def fmt_row(row: list[str]) -> str:
        cells = []
        for i, val in enumerate(row):
            s = str(val)
            cells.append(f" {s:>{widths[i]}} " if alignments[i] == "r" else f" {s:<{widths[i]}} ")
        return "|" + "|".join(cells) + "|"

    out = [sep, fmt_row(headers), sep]
    for r in rows:
        out.append(fmt_row(r))
    if footer is not None:
        out.append(sep)
        out.append(fmt_row(footer))
    out.append(sep)
    return "\n".join(out)


def extract_result_lines(stdout: str) -> list[str]:
    lines = []
    in_result = False
    for line in stdout.splitlines():
        if line == "__YAAP_RESULT_BEGIN__":
            in_result = True
            continue
        if line == "__YAAP_RESULT_END__":
            in_result = False
            continue
        if in_result:
            if TIME_RE.match(line):
                continue
            if re.match(r"^(CREATE VIEW|DROP VIEW|SET|LOAD)$", line.strip()):
                continue
            lines.append(line)
    return lines


def parse_num(s: str) -> Decimal | None:
    if s == "":
        return None
    try:
        return Decimal(s.strip())
    except InvalidOperation:
        return None


def compare_rows(yaap_rows: list[str], ref_rows: list[str]) -> str:
    if yaap_rows == ref_rows:
        return "EXACT"
    if len(yaap_rows) != len(ref_rows):
        return f"DIFF({len(yaap_rows)}/{len(ref_rows)})"
    all_close = True
    for yr, rr in zip(yaap_rows, ref_rows):
        y_cells = yr.split("|")
        r_cells = rr.split("|")
        if len(y_cells) != len(r_cells):
            all_close = False
            break
        for yc, rc in zip(y_cells, r_cells):
            if yc.strip() == rc.strip():
                continue
            yn, rn = parse_num(yc), parse_num(rc)
            if yn is not None and rn is not None:
                diff = abs(float(yn) - float(rn))
                scale = max(abs(float(yn)), abs(float(rn)), 1.0)
                if diff <= 0.05 or diff / scale <= 1e-4:
                    continue
            all_close = False
            break
        if not all_close:
            break
    return "CLOSE" if all_close else f"ROWS({len(yaap_rows)})"


def run_psql(base_cmd: list[str], sql: str, watchdog_sec: float) -> tuple[str, float, float, list[str], str, str]:
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            base_cmd,
            input=sql,
            capture_output=True,
            text=True,
            timeout=watchdog_sec,
        )
    except subprocess.TimeoutExpired as exc:
        wall_ms = (time.monotonic() - t0) * 1000.0
        out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return "TIMEOUT", 0.0, wall_ms, [], out, err

    wall_ms = (time.monotonic() - t0) * 1000.0
    if proc.returncode != 0:
        status = "TIMEOUT" if "statement timeout" in proc.stderr.lower() else "FAIL"
        return status, 0.0, wall_ms, [], proc.stdout, proc.stderr

    m_block = re.search(r"__YAAP_RESULT_BEGIN__\n(.*?)__YAAP_RESULT_END__", proc.stdout, re.S)
    block = m_block.group(1) if m_block else proc.stdout
    sql_ms = sum(float(x) for x in TIME_RE.findall(block))
    rows = extract_result_lines(proc.stdout)
    return "PASS", sql_ms, wall_ms, rows, proc.stdout, proc.stderr


def prepare_duckdb_query_sql(qnum: int, qsql: str) -> str:
    if qnum != 15:
        return qsql.strip()
    # Wrap Q15 CREATE/DROP VIEW DDL with duckdb.force_execution = false
    lines = []
    for stmt in [s.strip() for s in qsql.split(";") if s.strip()]:
        upper = stmt.upper()
        if "CREATE VIEW" in upper or "DROP VIEW" in upper:
            lines.append("SET duckdb.force_execution = false;")
            lines.append(stmt + ";")
            lines.append("SET duckdb.force_execution = true;")
        else:
            lines.append(stmt + ";")
    return "\n".join(lines)


def build_sql(
    engine: str,
    qnum: int,
    query_sql: str,
    *,
    workers: int,
    memory_limit: str,
    numeric_mode: str,
    timeout: str,
    trace: bool,
    unaligned: bool,
    preload_pg_yaap: bool,
) -> str:
    lines: list[str] = []
    if engine == "pg_yaap":
        if not preload_pg_yaap:
            lines.append("LOAD 'pg_yaap';")
        lines.append(f"SET statement_timeout = '{timeout}';")
        lines.append("SET pg_yaap.enabled = on;")
        lines.append(f"SET pg_yaap.numeric_mode = '{numeric_mode}';")
        lines.append(f"SET pg_yaap.parallel_max_workers = {workers};")
        if memory_limit:
            lines.append(f"SET pg_yaap.memory_limit = '{memory_limit}';")
        if trace:
            lines.append("SET client_min_messages = debug1;")
        body = query_sql.strip()
    elif engine == "pg":
        lines.append(f"SET statement_timeout = '{timeout}';")
        if not preload_pg_yaap:
            pass
        else:
            lines.append("SET pg_yaap.enabled = off;")
        lines.append(f"SET max_parallel_workers_per_gather = {workers};")
        lines.append("SET jit = on;")
        body = query_sql.strip()
    elif engine == "pg_duckdb":
        lines.append(f"SET statement_timeout = '{timeout}';")
        lines.append("SET duckdb.force_execution = true;")
        mem_mb = parse_memory_limit_mb(memory_limit)
        if mem_mb is not None:
            lines.append(f"SET duckdb.max_memory = {mem_mb};")
        lines.append(f"SET duckdb.threads = {workers};")
        lines.append(f"SET duckdb.max_workers_per_postgres_scan = {workers};")
        body = prepare_duckdb_query_sql(qnum, query_sql)
    else:
        raise ValueError(f"Unsupported engine: {engine}")

    if unaligned:
        lines.append("\\pset format unaligned")
        lines.append("\\pset tuples_only on")
        lines.append("\\pset footer off")
    lines.append("\\timing on")
    lines.append("\\echo __YAAP_RESULT_BEGIN__")
    lines.append(body)
    lines.append("\\echo __YAAP_RESULT_END__")
    return "\n".join(lines) + "\n"


def has_pg_duckdb_installed() -> bool:
    try:
        sharedir = subprocess.check_output(["pg_config", "--sharedir"], text=True).strip()
        return (Path(sharedir) / "extension" / "pg_duckdb.control").exists()
    except Exception:
        return False


def find_write_pg_conf(script_dir: Path) -> str:
    for cand in (
        Path("/opt/pg_yaap/bin/write_pg_conf.sh"),
        script_dir.parent / "common" / "write_pg_conf.sh",
        script_dir / "write_pg_conf.sh",
    ):
        if cand.is_file():
            return str(cand)
    return "/opt/pg_yaap/bin/write_pg_conf.sh"


def restart_pg(script_dir: Path, pgdata: Path, mode: str, workers: int, memory_limit: str, numeric_mode: str = "") -> None:
    cmd = [find_write_pg_conf(script_dir), str(pgdata), mode, str(workers), memory_limit]
    if mode == "pg_yaap" and numeric_mode:
        cmd.append(numeric_mode)
    subprocess.run(cmd, check=True)
    subprocess.run(
        ["pg_ctl", "-D", str(pgdata), "-l", str(pgdata / "postgresql.log"), "-w", "restart"],
        check=True,
    )


def pg_extension_exists(base_cmd: list[str], extname: str) -> bool:
    proc = subprocess.run(
        [*base_cmd, "-At", "-c", f"SELECT 1 FROM pg_extension WHERE extname = '{extname}';"],
        capture_output=True,
        text=True,
    )
    return proc.returncode == 0 and proc.stdout.strip() == "1"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--script-dir", required=True)
    p.add_argument("--query-dir", required=True)
    p.add_argument("--db", required=True)
    p.add_argument("--host", required=True)
    p.add_argument("--port", required=True)
    p.add_argument("--user", required=True)
    p.add_argument("--pgdata", default="")
    p.add_argument("--sf", required=True)
    p.add_argument("--workers", type=int, required=True)
    p.add_argument("--memory-limit", default="")
    p.add_argument("--numeric-mode", default="bounded")
    p.add_argument("--queries", default="all")
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--warmup", type=int, default=0)
    p.add_argument("--timeout", default="120s")
    p.add_argument("--duckdb-timeout", default="120s")
    p.add_argument("--pg-timeout", default="30s")
    p.add_argument("--compare", type=int, default=1)
    p.add_argument("--trace", type=int, default=0)
    p.add_argument("--explain", type=int, default=0)
    p.add_argument("--output-dir", default="")
    args = p.parse_args()

    qnums = parse_queries(args.queries)
    script_dir = Path(args.script_dir)
    qdir = Path(args.query_dir)
    pgdata = Path(args.pgdata) if args.pgdata else None
    out_dir = Path(args.output_dir) if args.output_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    base_cmd = [
        "psql", "-X",
        "-h", args.host,
        "-p", args.port,
        "-U", args.user,
        "-d", args.db,
        "-v", "ON_ERROR_STOP=1",
        "-P", "pager=off",
    ]
    yaap_watchdog_sec = parse_timeout_seconds(args.timeout)
    duckdb_watchdog_sec = parse_timeout_seconds(args.duckdb_timeout)
    pg_watchdog_sec = parse_timeout_seconds(args.pg_timeout)
    pg_cap_ms = parse_timeout_ms(args.pg_timeout)
    duckdb_cap_ms = parse_timeout_ms(args.duckdb_timeout)

    managed_restart = pgdata is not None and (pgdata / "PG_VERSION").exists()
    duckdb_avail = has_pg_duckdb_installed()
    run_duckdb = bool(args.compare) and managed_restart and duckdb_avail
    run_pg = bool(args.compare)

    if args.compare and not run_duckdb:
        if not managed_restart:
            print(
                "[tpch] Note: running without --pgdata (external/PID-1 server); "
                "comparing pg_yaap vs PostgreSQL 19 only (use 'docker run ... tpch' for 3-way restart comparison with pg_duckdb).",
                flush=True,
            )
        elif not duckdb_avail:
            print("[tpch] Note: pg_duckdb extension not installed; comparing pg_yaap vs PostgreSQL 19 only.", flush=True)

    mode_desc = (
        f"compare=PG19->pg_yaap->pg_duckdb (timeout={args.timeout}, duckdb_timeout={args.duckdb_timeout}, pg_timeout={args.pg_timeout})"
        if run_duckdb
        else (f"compare=pg_yaap+PG19 (timeout={args.timeout}, pg_timeout={args.pg_timeout})" if run_pg else "yaap_only")
    )
    print(
        f"[tpch] Running {len(qnums)} TPC-H queries on db='{args.db}' (SF={args.sf}, "
        f"workers={args.workers}, memory_limit={args.memory_limit or 'default'}, "
        f"numeric_mode={args.numeric_mode}, runs={args.runs}, warmup={bool(args.warmup)}, {mode_desc})",
        flush=True,
    )

    qsql_map = {q: (qdir / f"q{q}.sql").read_text() for q in qnums}
    pg_res: dict[int, dict] = {}
    yaap_res: dict[int, dict] = {}
    duck_res: dict[int, dict] = {}

    if run_pg and managed_restart:
        assert pgdata is not None
        # Ensure no stale pg_duckdb extension/event-trigger remains before PG/YAAP passes
        if pg_extension_exists(base_cmd, "pg_duckdb"):
            print("[tpch] Cleaning up existing pg_duckdb extension before PG/YAAP passes...", flush=True)
            restart_pg(script_dir, pgdata, "pg_duckdb", args.workers, args.memory_limit)
            subprocess.run([*base_cmd, "-c", "DROP EXTENSION IF EXISTS pg_duckdb CASCADE;"], check=True)

        # Phase 1: Native PostgreSQL 19 (isolated preload='')
        print("\n[tpch] === Phase 1/3: Native PostgreSQL 19 (restart, shared_preload_libraries='') ===", flush=True)
        restart_pg(script_dir, pgdata, "pg", args.workers, args.memory_limit)
        for q in qnums:
            sql = build_sql(
                "pg", q, qsql_map[q],
                workers=args.workers, memory_limit=args.memory_limit, numeric_mode=args.numeric_mode, timeout=args.pg_timeout,
                trace=False, unaligned=True, preload_pg_yaap=False,
            )
            st, sql_ms, _, rows, out, err = run_psql(base_cmd, sql, pg_watchdog_sec)
            if out_dir:
                (out_dir / f"q{q}.pg.out").write_text(out)
                (out_dir / f"q{q}.pg.err").write_text(err)
            pg_sql_ms = round(pg_cap_ms if st == "TIMEOUT" else sql_ms, 2)
            pg_res[q] = {"status": st, "sql_ms": pg_sql_ms, "rows": rows}
            disp = f"{pg_sql_ms:.2f} ms" if st == "PASS" else (f">{pg_cap_ms:.2f} ms (TIMEOUT)" if st == "TIMEOUT" else st)
            print(f"[PG 19] Q{q:02d}: {disp}", flush=True)

        # Phase 2: pg_yaap (isolated preload='pg_yaap')
        print("\n[tpch] === Phase 2/3: pg_yaap (restart, shared_preload_libraries='pg_yaap') ===", flush=True)
        restart_pg(script_dir, pgdata, "pg_yaap", args.workers, args.memory_limit, args.numeric_mode)
        subprocess.run([*base_cmd, "-c", "CREATE EXTENSION IF NOT EXISTS pg_yaap;"], check=True)

    # Run pg_yaap (Phase 2 in 3-way mode, or sole phase in --yaap-only / external mode)
    if args.warmup:
        print("[pg_yaap] Warmup pass...", flush=True)
        for q in qnums:
            sql = build_sql(
                "pg_yaap", q, qsql_map[q],
                workers=args.workers, memory_limit=args.memory_limit, numeric_mode=args.numeric_mode, timeout=args.timeout,
                trace=False, unaligned=True, preload_pg_yaap=managed_restart,
            )
            run_psql(base_cmd, sql, yaap_watchdog_sec)

    any_yaap_failure = False
    for q in qnums:
        if args.explain and "CREATE VIEW" not in qsql_map[q].upper():
            exp_sql = (
                ("" if managed_restart else "LOAD 'pg_yaap'; ")
                + "SET pg_yaap.enabled = on; "
                + f"SET pg_yaap.numeric_mode = '{args.numeric_mode}'; "
                + f"SET pg_yaap.parallel_max_workers = {args.workers}; "
                + (f"SET pg_yaap.memory_limit = '{args.memory_limit}'; " if args.memory_limit else "")
            )
            proc = subprocess.run(base_cmd, input=exp_sql + "EXPLAIN\n" + qsql_map[q], capture_output=True, text=True)
            print(f"\n=== EXPLAIN Q{q:02d} ===", flush=True)
            print(proc.stdout.strip() or proc.stderr.strip(), flush=True)

        times: list[float] = []
        walls: list[float] = []
        st = "PASS"
        rows_out: list[str] = []
        last_out, last_err = "", ""
        for _ in range(args.runs):
            sql = build_sql(
                "pg_yaap", q, qsql_map[q],
                workers=args.workers, memory_limit=args.memory_limit, numeric_mode=args.numeric_mode, timeout=args.timeout,
                trace=bool(args.trace), unaligned=bool(args.compare), preload_pg_yaap=managed_restart,
            )
            st, sql_ms, wall_ms, rows, out, err = run_psql(base_cmd, sql, yaap_watchdog_sec)
            last_out, last_err = out, err
            if st != "PASS":
                any_yaap_failure = True
                break
            times.append(sql_ms)
            walls.append(wall_ms)
            rows_out = rows

        if out_dir:
            (out_dir / f"q{q}.yaap.out").write_text(last_out)
            (out_dir / f"q{q}.yaap.err").write_text(last_err)

        yaap_sql_ms = round(min(times), 2) if times else 0.0
        yaap_wall_ms = round(min(walls), 2) if walls else 0.0
        if args.compare:
            row_cnt = len(rows_out)
        else:
            m_cnt = re.search(r"^\((\d+)\s+rows?\)$", "\n".join(rows_out), re.M)
            row_cnt = int(m_cnt.group(1)) if m_cnt else len(rows_out)

        yaap_res[q] = {
            "status": st,
            "sql_ms": yaap_sql_ms,
            "wall_ms": yaap_wall_ms,
            "rows": rows_out,
            "row_count": row_cnt,
        }
        disp = f"{yaap_sql_ms:.2f} ms (wall {yaap_wall_ms:.2f} ms)" if st == "PASS" else st
        print(f"[pg_yaap] Q{q:02d}: {disp}", flush=True)
        if st != "PASS" and last_err.strip():
            print(f"  [Q{q:02d} error] {last_err.strip().splitlines()[-1]}", file=sys.stderr)

    # Non-managed fallback PG comparison (e.g. docker exec against PID-1 server)
    if run_pg and not managed_restart:
        for q in qnums:
            sql = build_sql(
                "pg", q, qsql_map[q],
                workers=args.workers, memory_limit=args.memory_limit, numeric_mode=args.numeric_mode, timeout=args.pg_timeout,
                trace=False, unaligned=True, preload_pg_yaap=True,
            )
            st, sql_ms, _, rows, out, err = run_psql(base_cmd, sql, pg_watchdog_sec)
            if out_dir:
                (out_dir / f"q{q}.pg.out").write_text(out)
                (out_dir / f"q{q}.pg.err").write_text(err)
            pg_sql_ms = round(pg_cap_ms if st == "TIMEOUT" else sql_ms, 2)
            pg_res[q] = {"status": st, "sql_ms": pg_sql_ms, "rows": rows}
            disp = f"{pg_sql_ms:.2f} ms" if st == "PASS" else (f">{pg_cap_ms:.2f} ms (TIMEOUT)" if st == "TIMEOUT" else st)
            print(f"[PG 19] Q{q:02d}: {disp}", flush=True)

    # Phase 3: pg_duckdb (isolated preload='pg_duckdb')
    if run_duckdb:
        assert pgdata is not None
        print("\n[tpch] === Phase 3/3: pg_duckdb (restart, shared_preload_libraries='pg_duckdb') ===", flush=True)
        restart_pg(script_dir, pgdata, "pg_duckdb", args.workers, args.memory_limit)
        try:
            subprocess.run([*base_cmd, "-c", "CREATE EXTENSION IF NOT EXISTS pg_duckdb;"], check=True)
            if args.warmup:
                print("[pg_duckdb] Warmup pass...", flush=True)
                for q in qnums:
                    sql = build_sql(
                        "pg_duckdb", q, qsql_map[q],
                        workers=args.workers, memory_limit=args.memory_limit, numeric_mode=args.numeric_mode, timeout=args.duckdb_timeout,
                        trace=False, unaligned=True, preload_pg_yaap=False,
                    )
                    run_psql(base_cmd, sql, duckdb_watchdog_sec)

            for q in qnums:
                d_times: list[float] = []
                d_walls: list[float] = []
                d_st = "PASS"
                d_rows: list[str] = []
                d_out, d_err = "", ""
                for _ in range(args.runs):
                    sql = build_sql(
                        "pg_duckdb", q, qsql_map[q],
                        workers=args.workers, memory_limit=args.memory_limit, numeric_mode=args.numeric_mode, timeout=args.duckdb_timeout,
                        trace=False, unaligned=True, preload_pg_yaap=False,
                    )
                    d_st, sql_ms, wall_ms, rows, out, err = run_psql(base_cmd, sql, duckdb_watchdog_sec)
                    d_out, d_err = out, err
                    if d_st != "PASS":
                        break
                    d_times.append(sql_ms)
                    d_walls.append(wall_ms)
                    d_rows = rows
                if out_dir:
                    (out_dir / f"q{q}.duckdb.out").write_text(d_out)
                    (out_dir / f"q{q}.duckdb.err").write_text(d_err)
                d_sql_ms = round(duckdb_cap_ms if d_st == "TIMEOUT" else (min(d_times) if d_times else 0.0), 2)
                duck_res[q] = {"status": d_st, "sql_ms": d_sql_ms, "rows": d_rows}
                disp = f"{d_sql_ms:.2f} ms" if d_st == "PASS" else (f">{duckdb_cap_ms:.2f} ms (TIMEOUT)" if d_st == "TIMEOUT" else d_st)
                print(f"[pg_duckdb] Q{q:02d}: {disp}", flush=True)
                if d_st != "PASS" and d_err.strip():
                    print(f"  [pg_duckdb Q{q:02d} error] {d_err.strip().splitlines()[-1]}", file=sys.stderr)
        finally:
            subprocess.run([*base_cmd, "-c", "DROP EXTENSION IF EXISTS pg_duckdb CASCADE;"], check=False)
            # Restore yaap.conf to pg_yaap so persisted PGDATA starts cleanly next time
            subprocess.run(
                [find_write_pg_conf(script_dir), str(pgdata), "pg_yaap", str(args.workers), args.memory_limit],
                check=False,
            )

    print()
    summary = []
    yaap_passed = sum(1 for q in qnums if yaap_res[q]["status"] == "PASS")
    yaap_total_ms = sum(yaap_res[q]["sql_ms"] for q in qnums if yaap_res[q]["status"] == "PASS")

    if run_duckdb:
        duck_passed = sum(1 for q in qnums if duck_res[q]["status"] == "PASS")
        duck_timeouts = sum(1 for q in qnums if duck_res[q]["status"] == "TIMEOUT")
        duck_total_cap_ms = sum(duck_res[q]["sql_ms"] for q in qnums if duck_res[q]["status"] in ("PASS", "TIMEOUT"))
        pg_passed = sum(1 for q in qnums if pg_res[q]["status"] == "PASS")
        pg_timeouts = sum(1 for q in qnums if pg_res[q]["status"] == "TIMEOUT")
        pg_total_cap_ms = sum(pg_res[q]["sql_ms"] for q in qnums if pg_res[q]["status"] in ("PASS", "TIMEOUT"))

        table_rows = []
        for q in qnums:
            yr = yaap_res[q]
            dr = duck_res[q]
            pr = pg_res[q]
            y_str = f"{yr['sql_ms']:.2f}" if yr["status"] == "PASS" else yr["status"]
            d_str = f"{dr['sql_ms']:.2f}" if dr["status"] == "PASS" else (f"{dr['sql_ms']:.2f} (TO)" if dr["status"] == "TIMEOUT" else dr["status"])
            p_str = f"{pr['sql_ms']:.2f}" if pr["status"] == "PASS" else (f"{pr['sql_ms']:.2f} (TO)" if pr["status"] == "TIMEOUT" else pr["status"])

            if yr["status"] == "PASS" and dr["status"] == "PASS" and yr["sql_ms"] > 0:
                vs_duck = f"{dr['sql_ms'] / yr['sql_ms']:.2f}x"
            elif yr["status"] == "PASS" and dr["status"] == "TIMEOUT" and yr["sql_ms"] > 0:
                vs_duck = f">{dr['sql_ms'] / yr['sql_ms']:.2f}x"
            else:
                vs_duck = "-"

            if yr["status"] == "PASS" and pr["status"] == "PASS" and yr["sql_ms"] > 0:
                vs_pg = f"{pr['sql_ms'] / yr['sql_ms']:.2f}x"
            elif yr["status"] == "PASS" and pr["status"] == "TIMEOUT" and yr["sql_ms"] > 0:
                vs_pg = f">{pr['sql_ms'] / yr['sql_ms']:.2f}x"
            else:
                vs_pg = "-"

            if yr["status"] != "PASS":
                match_str = f"YAAP {yr['status']}"
            elif pr["status"] == "PASS":
                match_str = compare_rows(yr["rows"], pr["rows"])
            elif dr["status"] == "PASS":
                match_str = compare_rows(yr["rows"], dr["rows"]) + " (vs Duck)"
            else:
                match_str = f"ROWS({yr['row_count']})"

            table_rows.append([f"Q{q:02d}", y_str, d_str, p_str, vs_duck, vs_pg, match_str])
            summary.append({
                "query": q,
                "yaap_status": yr["status"],
                "yaap_sql_ms": yr["sql_ms"],
                "yaap_wall_ms": yr["wall_ms"],
                "duckdb_status": dr["status"],
                "duckdb_sql_ms": dr["sql_ms"],
                "pg_status": pr["status"],
                "pg_sql_ms": pr["sql_ms"],
                "vs_duckdb": vs_duck,
                "vs_pg": vs_pg,
                "match": match_str,
                "rows": yr["row_count"],
            })

        shared_duck_y = sum(yaap_res[q]["sql_ms"] for q in qnums if yaap_res[q]["status"] == "PASS" and duck_res[q]["status"] == "PASS")
        shared_duck_d = sum(duck_res[q]["sql_ms"] for q in qnums if yaap_res[q]["status"] == "PASS" and duck_res[q]["status"] == "PASS")
        shared_pg_y = sum(yaap_res[q]["sql_ms"] for q in qnums if yaap_res[q]["status"] == "PASS" and pg_res[q]["status"] == "PASS")
        shared_pg_p = sum(pg_res[q]["sql_ms"] for q in qnums if yaap_res[q]["status"] == "PASS" and pg_res[q]["status"] == "PASS")

        tot_vs_duck = f"{shared_duck_d / shared_duck_y:.2f}x" if shared_duck_y > 0 else "-"
        tot_vs_pg = f"{shared_pg_p / shared_pg_y:.2f}x" if shared_pg_y > 0 else "-"
        duck_disp = f"{duck_total_cap_ms:.2f}+" if duck_timeouts > 0 else f"{duck_total_cap_ms:.2f}"
        pg_disp = f"{pg_total_cap_ms:.2f}+" if pg_timeouts > 0 else f"{pg_total_cap_ms:.2f}"

        footer = [
            "TOTAL",
            f"{yaap_total_ms:.2f}",
            duck_disp,
            pg_disp,
            tot_vs_duck,
            tot_vs_pg,
            f"Y:{yaap_passed}/{len(qnums)} D:{duck_passed}/{len(qnums)} P:{pg_passed}/{len(qnums)}",
        ]
        print(format_ascii_table(
            ["Query", "pg_yaap (ms)", "pg_duckdb (ms)", "PG 19 (ms)", "vs DuckDB", "vs PG 19", "Match"],
            table_rows,
            ["l", "r", "r", "r", "r", "r", "l"],
            footer=footer,
        ))
        if pg_timeouts > 0 or duck_timeouts > 0:
            print(
                f"Note: TOTAL ratios use shared completed queries "
                f"(vs DuckDB on {duck_passed}/{len(qnums)}: {tot_vs_duck}, "
                f"vs PG 19 on {pg_passed}/{len(qnums)}: {tot_vs_pg})."
            )
    elif run_pg:
        pg_passed = sum(1 for q in qnums if pg_res[q]["status"] == "PASS")
        pg_timeouts = sum(1 for q in qnums if pg_res[q]["status"] == "TIMEOUT")
        pg_total_cap_ms = sum(pg_res[q]["sql_ms"] for q in qnums if pg_res[q]["status"] in ("PASS", "TIMEOUT"))
        both_yaap = sum(yaap_res[q]["sql_ms"] for q in qnums if yaap_res[q]["status"] == "PASS" and pg_res[q]["status"] == "PASS")
        both_pg = sum(pg_res[q]["sql_ms"] for q in qnums if yaap_res[q]["status"] == "PASS" and pg_res[q]["status"] == "PASS")
        total_speedup = (pg_total_cap_ms / yaap_total_ms) if yaap_total_ms > 0 else 0.0
        total_speedup_str = (f">{total_speedup:.2f}x" if pg_timeouts > 0 else f"{total_speedup:.2f}x") if yaap_passed == len(qnums) else "-"

        table_rows = []
        for q in qnums:
            yr = yaap_res[q]
            pr = pg_res[q]
            y_str = f"{yr['sql_ms']:.2f}" if yr["status"] == "PASS" else yr["status"]
            p_str = f"{pr['sql_ms']:.2f}" if pr["status"] == "PASS" else (f"{pr['sql_ms']:.2f} (TO)" if pr["status"] == "TIMEOUT" else pr["status"])
            if yr["status"] != "PASS":
                match_str, speedup_str = f"YAAP {yr['status']}", "-"
            elif pr["status"] == "TIMEOUT":
                speedup_str = f">{pr['sql_ms'] / yr['sql_ms']:.2f}x" if yr["sql_ms"] > 0 else "-"
                match_str = "PG TIMEOUT"
            elif pr["status"] != "PASS":
                match_str, speedup_str = f"PG {pr['status']}", "-"
            else:
                speedup_str = f"{pr['sql_ms'] / yr['sql_ms']:.2f}x" if yr["sql_ms"] > 0 else "-"
                match_str = compare_rows(yr["rows"], pr["rows"])
            table_rows.append([f"Q{q:02d}", y_str, p_str, speedup_str, match_str])
            summary.append({
                "query": q,
                "yaap_status": yr["status"],
                "yaap_sql_ms": yr["sql_ms"],
                "yaap_wall_ms": yr["wall_ms"],
                "pg_status": pr["status"],
                "pg_sql_ms": pr["sql_ms"],
                "speedup": speedup_str,
                "match": match_str,
                "rows": yr["row_count"],
            })

        pg_total_disp = f"{pg_total_cap_ms:.2f}+" if pg_timeouts > 0 else f"{pg_total_cap_ms:.2f}"
        footer = [
            "TOTAL",
            f"{yaap_total_ms:.2f}",
            pg_total_disp,
            total_speedup_str,
            f"YAAP {yaap_passed}/{len(qnums)}, PG {pg_passed}/{len(qnums)}",
        ]
        print(format_ascii_table(
            ["Query", "pg_yaap (ms)", "PG 19 (ms)", "Speedup", "Status / Match"],
            table_rows,
            ["l", "r", "r", "r", "l"],
            footer=footer,
        ))
        if pg_timeouts > 0 and both_yaap > 0:
            print(
                f"Note: {pg_timeouts} PG query(s) hit --pg-timeout={args.pg_timeout} "
                f"(counted at cap in TOTAL); shared completed speedup ({pg_passed}/{len(qnums)}): {both_pg / both_yaap:.2f}x"
            )
    else:
        yaap_wall_total_ms = sum(yaap_res[q]["wall_ms"] for q in qnums if yaap_res[q]["status"] == "PASS")
        table_rows = []
        for q in qnums:
            yr = yaap_res[q]
            table_rows.append([
                f"Q{q:02d}",
                yr["status"],
                f"{yr['sql_ms']:.2f}" if yr["status"] == "PASS" else "-",
                f"{yr['wall_ms']:.2f}",
                str(yr["row_count"]),
            ])
            summary.append({
                "query": q,
                "yaap_status": yr["status"],
                "yaap_sql_ms": yr["sql_ms"],
                "yaap_wall_ms": yr["wall_ms"],
                "rows": yr["row_count"],
            })
        footer = ["TOTAL", f"{yaap_passed}/{len(qnums)}", f"{yaap_total_ms:.2f}", f"{yaap_wall_total_ms:.2f}", "-"]
        print(format_ascii_table(
            ["Query", "Status", "pg_yaap (ms)", "Wall (ms)", "Rows"],
            table_rows,
            ["l", "l", "r", "r", "r"],
            footer=footer,
        ))

    if out_dir:
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(f"[tpch] Saved summary to {out_dir / 'summary.json'}")

    return 1 if any_yaap_failure else 0


if __name__ == "__main__":
    raise SystemExit(main())
PYEOF
