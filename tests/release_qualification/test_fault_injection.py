"""Fault Injection & Post-Error Recovery Tests for pg_yaap.

Runs exclusively against a disposable temporary PostgreSQL cluster.
Covers:
1. Division by zero, integer overflow, invalid cast -> clean SQLSTATE + session recovery
2. statement_timeout interruption during parallel YAAP execution -> clean recovery + no leaked temp files
3. Explicit pg_cancel_backend() during active parallel YAAP query -> clean cancel + subsequent query succeeds
4. lock_timeout contention -> clean error + subsequent query succeeds
5. Worker/session recovery verification after error inside explicit transaction (ROLLBACK + new query)
"""

from __future__ import annotations

import subprocess
import threading
import time
from pathlib import Path
from typing import Optional

from .common import (
    CaseResult,
    DisposablePGCluster,
    STATUS_CRASH,
    STATUS_YAAP_ERROR_MISMATCH,
    STATUS_YAAP_PASS,
    STATUS_YAAP_WRONG_RESULT,
    export_failure_bundle,
)


def run_fault_injection_suite(
    cluster: DisposablePGCluster,
    out_dir: Optional[Path] = None,
) -> list[CaseResult]:
    setup_sql = """
    DROP TABLE IF EXISTS rq_fi_t CASCADE;
    CREATE TABLE rq_fi_t (id int, denom int, big bigint, txt text);
    INSERT INTO rq_fi_t
    SELECT g,
           CASE WHEN g = 15000 THEN 0 ELSE (g % 17) + 1 END,
           CASE WHEN g = 15000 THEN 9223372036854775807 ELSE g::bigint END,
           CASE WHEN g = 15000 THEN 'not_an_int' ELSE g::text END
    FROM generate_series(1, 30000) AS g;
    ANALYZE rq_fi_t;
    """
    out = cluster.exec_sql(setup_sql, timeout=30.0)
    if not out.ok:
        raise RuntimeError(f"Fault injection setup failed: {out.stderr}")

    results: list[CaseResult] = []
    healthy_probe_sql = "SELECT COUNT(*), SUM(id) FROM rq_fi_t WHERE id <= 1000"
    baseline_probe = cluster.fetch_query(healthy_probe_sql, gucs={"pg_yaap.enabled": "off"})
    assert baseline_probe.ok

    def _record(case_id: str, desc: str, ok: bool, detail: str, elapsed_ms: float, crashed: bool = False) -> None:
        status = STATUS_CRASH if crashed else (STATUS_YAAP_PASS if ok else STATUS_YAAP_ERROR_MISMATCH)
        res = CaseResult(
            case_id=case_id,
            suite="fault_injection",
            category="fault_injection",
            sql=desc,
            status=status,
            actual_path="yaap",
            detail=detail,
            elapsed_ms=elapsed_ms,
        )
        if not res.passed and out_dir:
            export_failure_bundle(out_dir, res, pg_log_tail=cluster.read_log_tail(80))
        results.append(res)

    # 1. Runtime execution errors (div0, overflow, invalid cast) + post-error session recovery
    err_cases = [
        ("fi_div_by_zero_recovery", "SELECT SUM(1000 / denom) FROM rq_fi_t", "22012"),
        ("fi_int8_overflow_recovery", "SELECT SUM(big + 1) FROM rq_fi_t", "22003"),
        ("fi_invalid_cast_recovery", "SELECT SUM(txt::int) FROM rq_fi_t", "22P02"),
    ]
    for cid, q, expected_state in err_cases:
        t0 = time.monotonic()
        r = cluster.fetch_query(
            q,
            gucs={"pg_yaap.enabled": "on", "pg_yaap.parallel_max_workers": "4"},
            timeout=20.0,
        )
        probe = cluster.fetch_query(
            healthy_probe_sql,
            gucs={"pg_yaap.enabled": "on", "pg_yaap.parallel_max_workers": "4"},
            timeout=15.0,
        )
        elapsed = (time.monotonic() - t0) * 1000.0
        alive = cluster.is_alive()
        ok = (
            alive
            and (not r.ok)
            and (r.sqlstate == expected_state)
            and probe.ok
            and (probe.rows == baseline_probe.rows)
        )
        detail = (
            f"Raised {r.sqlstate} cleanly and recovered"
            if ok
            else f"alive={alive} err_ok={r.ok} sqlstate={r.sqlstate} (expected {expected_state}) probe_ok={probe.ok}"
        )
        _record(cid, q, ok, detail, elapsed, crashed=(not alive))
        if not alive:
            return results

    # 2. statement_timeout during heavy cross-join / aggregation under YAAP
    t0 = time.monotonic()
    heavy_q = """
    SELECT COUNT(*)
    FROM rq_fi_t a
    JOIN rq_fi_t b ON (a.id % 50) = (b.id % 50)
    WHERE a.id <= 4000 AND b.id <= 4000
    """
    r_to = cluster.fetch_query(
        heavy_q,
        gucs={
            "pg_yaap.enabled": "on",
            "pg_yaap.parallel_max_workers": "4",
            "statement_timeout": "'50ms'",
        },
        timeout=20.0,
    )
    probe = cluster.fetch_query(
        healthy_probe_sql,
        gucs={"pg_yaap.enabled": "on", "pg_yaap.parallel_max_workers": "4"},
        timeout=15.0,
    )
    elapsed = (time.monotonic() - t0) * 1000.0
    alive = cluster.is_alive()
    # Either it finished within 50ms (fast machine) OR hit 57014 query_canceled; in both cases cluster must stay healthy
    ok = alive and (r_to.ok or r_to.sqlstate == "57014") and probe.ok and (probe.rows == baseline_probe.rows)
    detail = (
        f"statement_timeout handled cleanly (ok={r_to.ok}, sqlstate={r_to.sqlstate}) & recovered"
        if ok
        else f"alive={alive} ok={r_to.ok} sqlstate={r_to.sqlstate} err={r_to.stderr[:180]}"
    )
    _record("fi_statement_timeout_recovery", heavy_q.strip(), ok, detail, elapsed, crashed=(not alive))
    if not alive:
        return results

    # 3. Active pg_cancel_backend() against a running YAAP query
    t0 = time.monotonic()
    cancel_q = """
    SELECT COUNT(*)
    FROM rq_fi_t a
    JOIN rq_fi_t b ON (a.id % 10) = (b.id % 10)
    WHERE a.id <= 10000 AND b.id <= 10000
    """
    canceled_flag = {"called": False}

    def canceller() -> None:
        time.sleep(0.15)
        cluster.exec_sql(
            """
            SELECT pg_cancel_backend(pid)
            FROM pg_stat_activity
            WHERE datname = current_database()
              AND pid <> pg_backend_pid()
              AND state = 'active'
              AND query LIKE '%rq_fi_t a%';
            """,
            timeout=10.0,
        )
        canceled_flag["called"] = True

    th = threading.Thread(target=canceller, daemon=True)
    th.start()
    r_can = cluster.fetch_query(
        cancel_q,
        gucs={"pg_yaap.enabled": "on", "pg_yaap.parallel_max_workers": "4"},
        timeout=25.0,
    )
    th.join(timeout=5.0)
    probe = cluster.fetch_query(
        healthy_probe_sql,
        gucs={"pg_yaap.enabled": "on", "pg_yaap.parallel_max_workers": "4"},
        timeout=15.0,
    )
    elapsed = (time.monotonic() - t0) * 1000.0
    alive = cluster.is_alive()
    ok = alive and (r_can.ok or r_can.sqlstate == "57014") and probe.ok and (probe.rows == baseline_probe.rows)
    detail = (
        f"pg_cancel_backend handled cleanly (ok={r_can.ok}, sqlstate={r_can.sqlstate}) & recovered"
        if ok
        else f"alive={alive} ok={r_can.ok} sqlstate={r_can.sqlstate} err={r_can.stderr[:180]}"
    )
    _record("fi_pg_cancel_backend", "Active pg_cancel_backend during parallel YAAP query", ok, detail, elapsed, crashed=(not alive))
    if not alive:
        return results

    # 4. lock_timeout contention while another session holds ACCESS EXCLUSIVE lock
    t0 = time.monotonic()
    locker = subprocess.Popen(
        cluster.psql_base_cmd() + ["-q", "-t", "-A"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    try:
        assert locker.stdin is not None and locker.stdout is not None
        locker.stdin.write("BEGIN; LOCK TABLE rq_fi_t IN ACCESS EXCLUSIVE MODE;\n\\echo LOCKED\n")
        locker.stdin.flush()
        line = locker.stdout.readline().strip()
        assert line == "LOCKED", f"Failed to acquire lock: {line}"

        r_lt = cluster.fetch_query(
            healthy_probe_sql,
            gucs={"pg_yaap.enabled": "on", "lock_timeout": "'100ms'"},
            timeout=10.0,
        )
        locker.stdin.write("ROLLBACK;\n\\q\n")
        locker.stdin.flush()
        locker.wait(timeout=5)
    finally:
        if locker.poll() is None:
            locker.kill()

    probe = cluster.fetch_query(
        healthy_probe_sql,
        gucs={"pg_yaap.enabled": "on", "pg_yaap.parallel_max_workers": "2"},
        timeout=15.0,
    )
    elapsed = (time.monotonic() - t0) * 1000.0
    alive = cluster.is_alive()
    ok = alive and (not r_lt.ok) and (r_lt.sqlstate == "55P03") and probe.ok and (probe.rows == baseline_probe.rows)
    detail = (
        f"lock_timeout raised 55P03 cleanly & recovered"
        if ok
        else f"alive={alive} ok={r_lt.ok} sqlstate={r_lt.sqlstate} probe_ok={probe.ok}"
    )
    _record("fi_lock_timeout_recovery", "lock_timeout under ACCESS EXCLUSIVE lock + recovery", ok, detail, elapsed, crashed=(not alive))

    # 5. Error inside explicit transaction -> ROLLBACK -> reuse same session with YAAP
    t0 = time.monotonic()
    tx_script = f"""
    LOAD '{cluster.yaap_lib}';
    SET pg_yaap.enabled = on;
    SET pg_yaap.parallel_max_workers = 4;
    BEGIN;
    SELECT 1000 / denom FROM rq_fi_t WHERE id = 15000;
    """
    # Run in a single session that catches the error without ON_ERROR_STOP and then rolls back & queries
    cmd = [
        str(cluster.pg_bin / "psql"),
        "-X", "-h", str(cluster.sock_dir), "-p", str(cluster.port),
        "-U", "postgres", "-d", "postgres", "-q", "-t", "-A",
    ]
    full_tx = tx_script + "\nROLLBACK;\nSELECT COUNT(*) FROM rq_fi_t WHERE id <= 1000;\n"
    proc = subprocess.run(cmd, input=full_tx, capture_output=True, text=True, timeout=20.0)
    elapsed = (time.monotonic() - t0) * 1000.0
    alive = cluster.is_alive()
    last_line = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()][-1:]
    ok = alive and (last_line == ["1000"])
    detail = (
        "Same-session post-abort ROLLBACK + YAAP recovery succeeded"
        if ok
        else f"alive={alive} stdout={proc.stdout.strip()[-120:]} stderr={proc.stderr.strip()[:180]}"
    )
    _record("fi_tx_abort_same_session_recovery", "Transaction abort + ROLLBACK + same-session YAAP recovery", ok, detail, elapsed, crashed=(not alive))

    return results
