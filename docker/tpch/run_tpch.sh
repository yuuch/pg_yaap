#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

SF="${TPCH_SF:-1}"
DB_NAME="${PGDATABASE:-tpch}"
PG_HOST="${PGHOST:-/var/run/postgresql}"
PG_PORT="${PGPORT:-5432}"
PG_USER="${PGUSER:-${POSTGRES_USER:-postgres}}"
WORKERS="${YAAP_WORKERS:-}"
MEMORY_LIMIT="${YAAP_MEMORY_LIMIT:-}"
QUERIES="all"
RUNS=1
WARMUP=0
TIMEOUT="120s"
PG_TIMEOUT="30s"
COMPARE_PG=1
TRACE=0
EXPLAIN=0
RELOAD=0
SKIP_LOAD=0
OUTPUT_DIR=""

usage() {
  cat <<'EOF'
Usage: pg_yaap_tpch [options]

Generate/load TPC-H via DuckDB (if needed) and run TPC-H queries with pg_yaap.

Options:
  --sf <N>               TPC-H scale factor (default: 1)
  --reload               Force regenerate and reload TPC-H tables before running
  --skip-load            Skip automatic data check/load (assume DB is ready)
  --db <name>            Target database (default: tpch)
  --host <host>          PostgreSQL host / socket dir (default: /var/run/postgresql)
  --port <port>          PostgreSQL port (default: 5432)
  --user <user>          PostgreSQL user (default: postgres)
  --workers <N>          pg_yaap.parallel_max_workers (default: min(nproc, 12))
  --memory-limit <size>  pg_yaap.memory_limit (e.g. 1GB, 4GB; default: server setting)
  --queries <spec>       Query list or ranges, e.g. '1,3,6' or '1-10' or 'all' (default: all)
  --runs <N>             Timed runs per query (default: 1)
  --warmup               Run 1 unmeasured warmup pass before timed runs
  --timeout <dur>        statement_timeout for pg_yaap queries (default: 120s)
  --pg-timeout <dur>     statement_timeout for PG comparison queries (default: 30s)
  --compare-pg           Compare against native PostgreSQL (default: on)
  --no-compare-pg        Run pg_yaap only without native PostgreSQL comparison
  --yaap-only            Alias for --no-compare-pg
  --trace                Enable pg_yaap.trace_execution_path = on
  --explain              Print YAAP EXPLAIN plan before executing each query
  --output-dir <dir>     Write per-query outputs and summary.json into <dir>
  -h, --help             Show this help message
EOF
}

while (($#)); do
  case "$1" in
    --sf)           SF="${2:?--sf requires a value}"; shift 2 ;;
    --reload)       RELOAD=1; shift ;;
    --skip-load)    SKIP_LOAD=1; shift ;;
    --db)           DB_NAME="${2:?--db requires a value}"; shift 2 ;;
    --host)         PG_HOST="${2:?--host requires a value}"; shift 2 ;;
    --port)         PG_PORT="${2:?--port requires a value}"; shift 2 ;;
    --user)         PG_USER="${2:?--user requires a value}"; shift 2 ;;
    --workers)      WORKERS="${2:?--workers requires a value}"; shift 2 ;;
    --memory-limit) MEMORY_LIMIT="${2:?--memory-limit requires a value}"; shift 2 ;;
    --queries)      QUERIES="${2:?--queries requires a value}"; shift 2 ;;
    --runs)         RUNS="${2:?--runs requires a value}"; shift 2 ;;
    --warmup)       WARMUP=1; shift ;;
    --timeout)      TIMEOUT="${2:?--timeout requires a value}"; shift 2 ;;
    --pg-timeout)   PG_TIMEOUT="${2:?--pg-timeout requires a value}"; shift 2 ;;
    --compare-pg)   COMPARE_PG=1; shift ;;
    --no-compare-pg|--yaap-only) COMPARE_PG=0; shift ;;
    --trace)        TRACE=1; shift ;;
    --explain)      EXPLAIN=1; shift ;;
    --output-dir)   OUTPUT_DIR="${2:?--output-dir requires a value}"; shift 2 ;;
    -h|--help)      usage; exit 0 ;;
    *)              echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "$WORKERS" ]]; then
  cpus=$(nproc 2>/dev/null || echo 4)
  if ((cpus > 12)); then WORKERS=12; elif ((cpus < 1)); then WORKERS=1; else WORKERS="$cpus"; fi
fi

if [[ "$SKIP_LOAD" -eq 0 ]]; then
  load_args=(--sf "$SF" --db "$DB_NAME" --host "$PG_HOST" --port "$PG_PORT" --user "$PG_USER")
  if [[ "$RELOAD" -eq 1 ]]; then
    load_args+=(--force)
  fi
  "${script_dir}/gen_load_tpch.sh" "${load_args[@]}"
fi

exec python3 - \
  --query-dir "${script_dir}/queries" \
  --db "$DB_NAME" \
  --host "$PG_HOST" \
  --port "$PG_PORT" \
  --user "$PG_USER" \
  --sf "$SF" \
  --workers "$WORKERS" \
  --memory-limit "$MEMORY_LIMIT" \
  --queries "$QUERIES" \
  --runs "$RUNS" \
  --warmup "$WARMUP" \
  --timeout "$TIMEOUT" \
  --pg-timeout "$PG_TIMEOUT" \
  --compare-pg "$COMPARE_PG" \
  --trace "$TRACE" \
  --explain "$EXPLAIN" \
  --output-dir "$OUTPUT_DIR" <<'PYEOF'
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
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

    # Sum SQL timings reported inside the result marker block
    m_block = re.search(r"__YAAP_RESULT_BEGIN__\n(.*?)__YAAP_RESULT_END__", proc.stdout, re.S)
    block = m_block.group(1) if m_block else proc.stdout
    sql_ms = sum(float(x) for x in TIME_RE.findall(block))
    rows = extract_result_lines(proc.stdout)
    return "PASS", sql_ms, wall_ms, rows, proc.stdout, proc.stderr


def build_sql(query_sql: str, *, yaap_enabled: bool, workers: int, memory_limit: str, timeout: str, trace: bool, unaligned: bool) -> str:
    lines = [
        "LOAD 'pg_yaap';",
        f"SET statement_timeout = '{timeout}';",
    ]
    if yaap_enabled:
        lines.append("SET pg_yaap.enabled = on;")
        lines.append(f"SET pg_yaap.parallel_max_workers = {workers};")
        if memory_limit:
            lines.append(f"SET pg_yaap.memory_limit = '{memory_limit}';")
        if trace:
            lines.append("SET pg_yaap.trace_execution_path = on;")
    else:
        lines.append("SET pg_yaap.enabled = off;")
        lines.append(f"SET max_parallel_workers_per_gather = {workers};")
        lines.append("SET jit = on;")

    if unaligned:
        lines.append("\\pset format unaligned")
        lines.append("\\pset tuples_only on")
        lines.append("\\pset footer off")
    lines.append("\\timing on")
    lines.append("\\echo __YAAP_RESULT_BEGIN__")
    lines.append(query_sql.strip())
    lines.append("\\echo __YAAP_RESULT_END__")
    return "\n".join(lines) + "\n"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--query-dir", required=True)
    p.add_argument("--db", required=True)
    p.add_argument("--host", required=True)
    p.add_argument("--port", required=True)
    p.add_argument("--user", required=True)
    p.add_argument("--sf", required=True)
    p.add_argument("--workers", type=int, required=True)
    p.add_argument("--memory-limit", default="")
    p.add_argument("--queries", default="all")
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--warmup", type=int, default=0)
    p.add_argument("--timeout", default="120s")
    p.add_argument("--pg-timeout", default="30s")
    p.add_argument("--compare-pg", type=int, default=1)
    p.add_argument("--trace", type=int, default=0)
    p.add_argument("--explain", type=int, default=0)
    p.add_argument("--output-dir", default="")
    args = p.parse_args()

    qnums = parse_queries(args.queries)
    qdir = Path(args.query_dir)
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
    watchdog_sec = parse_timeout_seconds(args.timeout)
    pg_watchdog_sec = parse_timeout_seconds(args.pg_timeout)
    pg_cap_ms = parse_timeout_ms(args.pg_timeout)

    print(
        f"[tpch] Running {len(qnums)} TPC-H queries on db='{args.db}' (SF={args.sf}, "
        f"workers={args.workers}, memory_limit={args.memory_limit or 'default'}, "
        f"runs={args.runs}, warmup={bool(args.warmup)}, timeout={args.timeout}"
        + (f", pg_timeout={args.pg_timeout})" if args.compare_pg else ", yaap_only)")
    )

    if args.warmup:
        print("[tpch] Warmup pass...")
        for q in qnums:
            qsql = (qdir / f"q{q}.sql").read_text()
            sql = build_sql(
                qsql,
                yaap_enabled=True,
                workers=args.workers,
                memory_limit=args.memory_limit,
                timeout=args.timeout,
                trace=False,
                unaligned=True,
            )
            run_psql(base_cmd, sql, watchdog_sec)

    summary = []
    any_failure = False

    for q in qnums:
        qsql = (qdir / f"q{q}.sql").read_text()

        if args.explain:
            exp_sql = (
                "LOAD 'pg_yaap'; SET pg_yaap.enabled = on; "
                f"SET pg_yaap.parallel_max_workers = {args.workers}; "
                + (f"SET pg_yaap.memory_limit = '{args.memory_limit}'; " if args.memory_limit else "")
            )
            # For Q15, explain only works cleanly when view exists; skip explain on multi-statement DDL scripts
            if "CREATE VIEW" not in qsql.upper():
                proc = subprocess.run(base_cmd, input=exp_sql + "EXPLAIN\n" + qsql, capture_output=True, text=True)
                print(f"\n=== EXPLAIN Q{q:02d} ===")
                print(proc.stdout.strip() or proc.stderr.strip())

        yaap_times = []
        yaap_walls = []
        yaap_status = "PASS"
        yaap_rows: list[str] = []
        last_out, last_err = "", ""

        for _ in range(args.runs):
            sql = build_sql(
                qsql,
                yaap_enabled=True,
                workers=args.workers,
                memory_limit=args.memory_limit,
                timeout=args.timeout,
                trace=bool(args.trace),
                unaligned=bool(args.compare_pg),
            )
            st, sql_ms, wall_ms, rows, out, err = run_psql(base_cmd, sql, watchdog_sec)
            last_out, last_err = out, err
            if st != "PASS":
                yaap_status = st
                any_failure = True
                break
            yaap_times.append(sql_ms)
            yaap_walls.append(wall_ms)
            yaap_rows = rows

        if out_dir:
            (out_dir / f"q{q}.yaap.out").write_text(last_out)
            (out_dir / f"q{q}.yaap.err").write_text(last_err)

        yaap_sql_ms = round(min(yaap_times), 2) if yaap_times else 0.0
        yaap_wall_ms = round(min(yaap_walls), 2) if yaap_walls else 0.0
        if args.compare_pg:
            row_cnt = len(yaap_rows)
        else:
            # Aligned psql output has header + separator + N rows + "(N rows)"
            m_cnt = re.search(r"^\((\d+)\s+rows?\)$", "\n".join(yaap_rows), re.M)
            row_cnt = int(m_cnt.group(1)) if m_cnt else len(yaap_rows)

        entry = {
            "query": q,
            "yaap_status": yaap_status,
            "yaap_sql_ms": yaap_sql_ms,
            "yaap_wall_ms": yaap_wall_ms,
            "rows": row_cnt,
        }

        if args.compare_pg:
            pg_sql = build_sql(
                qsql,
                yaap_enabled=False,
                workers=args.workers,
                memory_limit=args.memory_limit,
                timeout=args.pg_timeout,
                trace=False,
                unaligned=True,
            )
            pg_status, pg_sql_ms, _, pg_rows, pg_out, pg_err = run_psql(base_cmd, pg_sql, pg_watchdog_sec)
            if out_dir:
                (out_dir / f"q{q}.pg.out").write_text(pg_out)
                (out_dir / f"q{q}.pg.err").write_text(pg_err)

            if yaap_status != "PASS":
                match_str = f"YAAP {yaap_status}"
                speedup_str = "-"
            elif pg_status == "TIMEOUT":
                pg_sql_ms = pg_cap_ms
                speedup = pg_sql_ms / yaap_sql_ms if yaap_sql_ms > 0 else 0.0
                speedup_str = f">{speedup:.2f}x"
                match_str = "PG TIMEOUT"
            elif pg_status != "PASS":
                match_str = f"PG {pg_status}"
                speedup_str = "-"
            else:
                speedup = pg_sql_ms / yaap_sql_ms if yaap_sql_ms > 0 else 0.0
                speedup_str = f"{speedup:.2f}x"
                if yaap_rows == pg_rows:
                    match_str = "EXACT"
                elif len(yaap_rows) == len(pg_rows):
                    match_str = f"ROWS({len(yaap_rows)})"
                else:
                    match_str = f"DIFF({len(yaap_rows)}/{len(pg_rows)})"

            entry.update({
                "pg_status": pg_status,
                "pg_sql_ms": round(pg_sql_ms, 2),
                "speedup": speedup_str,
                "match": match_str,
            })
            pg_disp = f"{pg_sql_ms:.2f}" if pg_status == "PASS" else (f">{pg_cap_ms:.2f} (TO)" if pg_status == "TIMEOUT" else pg_status)
            yaap_disp = f"{yaap_sql_ms:.2f}" if yaap_status == "PASS" else yaap_status
            print(f"[tpch] Q{q:02d}: pg_yaap={yaap_disp} ms | pg={pg_disp} ms | {speedup_str} | {match_str}", flush=True)
        else:
            yaap_disp = f"{yaap_sql_ms:.2f}" if yaap_status == "PASS" else yaap_status
            print(f"[tpch] Q{q:02d}: pg_yaap={yaap_disp} ms | wall={yaap_wall_ms:.2f} ms | rows={row_cnt}", flush=True)

        if yaap_status != "PASS" and last_err.strip():
            print(f"  [Q{q:02d} error] {last_err.strip().splitlines()[-1]}", file=sys.stderr)

        summary.append(entry)

    print()
    yaap_passed = sum(1 for r in summary if r["yaap_status"] == "PASS")
    yaap_total_ms = sum(r["yaap_sql_ms"] for r in summary if r["yaap_status"] == "PASS")
    if args.compare_pg:
        pg_passed = sum(1 for r in summary if r.get("pg_status") == "PASS")
        pg_timeouts = sum(1 for r in summary if r.get("pg_status") == "TIMEOUT")
        pg_total_cap_ms = sum(
            r.get("pg_sql_ms", 0.0) for r in summary if r.get("pg_status") in ("PASS", "TIMEOUT")
        )
        both_yaap = sum(r["yaap_sql_ms"] for r in summary if r["yaap_status"] == "PASS" and r.get("pg_status") == "PASS")
        both_pg = sum(r.get("pg_sql_ms", 0.0) for r in summary if r["yaap_status"] == "PASS" and r.get("pg_status") == "PASS")
        total_speedup = (pg_total_cap_ms / yaap_total_ms) if yaap_total_ms > 0 else 0.0
        total_speedup_str = (f">{total_speedup:.2f}x" if pg_timeouts > 0 else f"{total_speedup:.2f}x") if yaap_passed == len(summary) else "-"

        table_rows = []
        for r in summary:
            q_label = f"Q{r['query']:02d}"
            y_str = f"{r['yaap_sql_ms']:.2f}" if r["yaap_status"] == "PASS" else r["yaap_status"]
            if r.get("pg_status") == "PASS":
                p_str = f"{r['pg_sql_ms']:.2f}"
            elif r.get("pg_status") == "TIMEOUT":
                p_str = f"{r['pg_sql_ms']:.2f} (TO)"
            else:
                p_str = r.get("pg_status", "-")
            table_rows.append([q_label, y_str, p_str, r.get("speedup", "-"), r.get("match", "-")])

        pg_total_disp = f"{pg_total_cap_ms:.2f}+" if pg_timeouts > 0 else f"{pg_total_cap_ms:.2f}"
        footer = [
            "TOTAL",
            f"{yaap_total_ms:.2f}",
            pg_total_disp,
            total_speedup_str,
            f"YAAP {yaap_passed}/{len(summary)}, PG {pg_passed}/{len(summary)}",
        ]
        print(format_ascii_table(
            ["Query", "pg_yaap (ms)", "PG 18 (ms)", "Speedup", "Status / Match"],
            table_rows,
            ["l", "r", "r", "r", "l"],
            footer=footer,
        ))
        if pg_timeouts > 0 and both_yaap > 0:
            shared_speedup = both_pg / both_yaap
            print(
                f"Note: {pg_timeouts} PG query(s) hit --pg-timeout={args.pg_timeout} "
                f"(counted at cap in TOTAL); shared completed speedup ({pg_passed}/{len(summary)}): {shared_speedup:.2f}x"
            )
    else:
        yaap_wall_total_ms = sum(r["yaap_wall_ms"] for r in summary if r["yaap_status"] == "PASS")
        table_rows = [
            [
                f"Q{r['query']:02d}",
                r["yaap_status"],
                f"{r['yaap_sql_ms']:.2f}" if r["yaap_status"] == "PASS" else "-",
                f"{r['yaap_wall_ms']:.2f}",
                str(r["rows"]),
            ]
            for r in summary
        ]
        footer = ["TOTAL", f"{yaap_passed}/{len(summary)}", f"{yaap_total_ms:.2f}", f"{yaap_wall_total_ms:.2f}", "-"]
        print(format_ascii_table(
            ["Query", "Status", "pg_yaap (ms)", "Wall (ms)", "Rows"],
            table_rows,
            ["l", "l", "r", "r", "r"],
            footer=footer,
        ))

    if out_dir:
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(f"[tpch] Saved summary to {out_dir / 'summary.json'}")

    return 1 if any_failure else 0


if __name__ == "__main__":
    raise SystemExit(main())
PYEOF
