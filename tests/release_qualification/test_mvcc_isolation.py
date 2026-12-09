"""MVCC & Transaction Isolation Qualification Tests for pg_yaap.

Uses deterministic multi-session persistent psql connections with explicit
sync markers (no racy sleeps) to test:
- Uncommitted INSERT / UPDATE / DELETE invisibility
- COMMIT visibility & ROLLBACK invisibility
- SAVEPOINT / ROLLBACK TO SAVEPOINT visibility
- READ COMMITTED vs REPEATABLE READ vs SERIALIZABLE snapshot semantics
- HOT updates + TOAST updates + VACUUM + multi-worker snapshot consistency
"""

from __future__ import annotations

import subprocess
import time
from pathlib import Path
from typing import Optional

from .common import (
    CaseResult,
    DisposablePGCluster,
    STATUS_YAAP_PASS,
    STATUS_YAAP_WRONG_RESULT,
    export_failure_bundle,
)


class PersistentSession:
    """Interactive persistent psql session with deterministic command sync."""

    def __init__(self, cluster: DisposablePGCluster, load_yaap: bool = True, gucs: Optional[dict[str, str]] = None) -> None:
        self.cluster = cluster
        cmd = [
            str(cluster.pg_bin / "psql"),
            "-X",
            "-h",
            str(cluster.sock_dir),
            "-p",
            str(cluster.port),
            "-U",
            "postgres",
            "-d",
            "postgres",
            "-q",
            "-t",
            "-A",
            "-F",
            "|",
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._seq = 0
        if load_yaap and not cluster.shared_preload:
            self.run(f"LOAD '{cluster.yaap_lib}';")
        for k, v in (gucs or {}).items():
            self.run(f"SET {k} = {v};")

    def run(self, sql: str) -> str:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self._seq += 1
        marker = f"__SYNC_DONE_{self._seq}__"
        self.proc.stdin.write(sql.rstrip() + f"\n\\echo {marker}\n")
        self.proc.stdin.flush()
        lines: list[str] = []
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("Persistent psql session closed unexpectedly")
            stripped = line.rstrip("\n")
            if stripped == marker:
                break
            lines.append(stripped)
        return "\n".join(lines).strip()

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                assert self.proc.stdin is not None
                self.proc.stdin.write("\\q\n")
                self.proc.stdin.flush()
            except Exception:
                pass
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def _check_mvcc_case(
    case_id: str,
    desc: str,
    fn,
    out_dir: Optional[Path] = None,
) -> CaseResult:
    t0 = time.monotonic()
    try:
        ok, detail = fn()
        elapsed = (time.monotonic() - t0) * 1000.0
        res = CaseResult(
            case_id=case_id,
            suite="mvcc_isolation",
            category="mvcc",
            sql=desc,
            status=STATUS_YAAP_PASS if ok else STATUS_YAAP_WRONG_RESULT,
            actual_path="yaap",
            detail=detail,
            elapsed_ms=elapsed,
        )
        if not ok and out_dir:
            export_failure_bundle(out_dir, res)
        return res
    except Exception as e:
        elapsed = (time.monotonic() - t0) * 1000.0
        res = CaseResult(
            case_id=case_id,
            suite="mvcc_isolation",
            category="mvcc",
            sql=desc,
            status=STATUS_YAAP_WRONG_RESULT,
            actual_path="error",
            detail=f"Exception: {e}",
            elapsed_ms=elapsed,
        )
        if out_dir:
            export_failure_bundle(out_dir, res)
        return res


def run_mvcc_suite(
    cluster: DisposablePGCluster,
    out_dir: Optional[Path] = None,
) -> list[CaseResult]:
    """Run all deterministic MVCC & isolation tests on the disposable cluster."""
    setup_sql = """
    DROP TABLE IF EXISTS rq_mvcc CASCADE;
    CREATE TABLE rq_mvcc (id int PRIMARY KEY, grp int, val bigint, payload text);
    INSERT INTO rq_mvcc
    SELECT g, g % 4, g * 10, CASE WHEN g % 3 = 0 THEN repeat('t_', 200) || g::text ELSE 's_' || g::text END
    FROM generate_series(1, 200) AS g;
    ANALYZE rq_mvcc;
    """
    out = cluster.exec_sql(setup_sql)
    if not out.ok:
        raise RuntimeError(f"MVCC setup failed: {out.stderr}")

    results: list[CaseResult] = []

    # 1. Uncommitted INSERT/UPDATE/DELETE invisible; COMMIT visible; ROLLBACK invisible
    def test_uncommitted_commit_rollback() -> tuple[bool, str]:
        w = PersistentSession(cluster, load_yaap=False)
        r = PersistentSession(cluster, load_yaap=True, gucs={"pg_yaap.enabled": "on", "pg_yaap.parallel_max_workers": "4"})
        try:
            q = "SELECT COUNT(*), SUM(val) FROM rq_mvcc;"
            base = r.run(q)
            w.run("BEGIN;")
            w.run("INSERT INTO rq_mvcc VALUES (1001, 1, 5000, 'new_row');")
            w.run("UPDATE rq_mvcc SET val = val + 100 WHERE id <= 10;")
            w.run("DELETE FROM rq_mvcc WHERE id BETWEEN 11 AND 20;")

            # Reader under YAAP must NOT see uncommitted changes
            during = r.run(q)
            if during != base:
                return False, f"Uncommitted DML leaked to YAAP reader: base={base} vs during={during}"

            # Rollback -> still equals base
            w.run("ROLLBACK;")
            after_rb = r.run(q)
            if after_rb != base:
                return False, f"After ROLLBACK mismatch: base={base} vs after_rb={after_rb}"

            # Commit -> must match PG native oracle
            w.run("BEGIN;")
            w.run("INSERT INTO rq_mvcc VALUES (1002, 1, 7000, 'committed_row');")
            w.run("UPDATE rq_mvcc SET val = val + 50 WHERE id <= 5;")
            w.run("DELETE FROM rq_mvcc WHERE id = 200;")
            w.run("COMMIT;")

            yaap_after = r.run(q)
            r.run("SET pg_yaap.enabled = off;")
            pg_after = r.run(q)
            if yaap_after != pg_after or yaap_after == base:
                return False, f"After COMMIT mismatch: pg={pg_after} yaap={yaap_after} base={base}"
            return True, f"Verified uncommitted/rollback/commit ({base} -> {yaap_after})"
        finally:
            w.close()
            r.close()

    results.append(_check_mvcc_case("mvcc_uncommitted_commit_rollback", "Uncommitted DML, COMMIT & ROLLBACK visibility", test_uncommitted_commit_rollback, out_dir))

    # 2. SAVEPOINT / ROLLBACK TO SAVEPOINT inside same transaction + cross-session
    def test_savepoint_visibility() -> tuple[bool, str]:
        s = PersistentSession(cluster, load_yaap=True, gucs={"pg_yaap.enabled": "on", "pg_yaap.parallel_max_workers": "2"})
        try:
            q = "SELECT COUNT(*), SUM(val) FROM rq_mvcc;"
            s.run("BEGIN;")
            before = s.run(q)
            s.run("SAVEPOINT sp1;")
            s.run("INSERT INTO rq_mvcc VALUES (2001, 2, 9999, 'sp_row');")
            s.run("DELETE FROM rq_mvcc WHERE id = 1;")
            in_sp_yaap = s.run(q)
            s.run("SET pg_yaap.enabled = off;")
            in_sp_pg = s.run(q)
            s.run("SET pg_yaap.enabled = on;")
            if in_sp_yaap != in_sp_pg:
                s.run("ROLLBACK;")
                return False, f"Inside savepoint mismatch: pg={in_sp_pg} yaap={in_sp_yaap}"

            s.run("ROLLBACK TO SAVEPOINT sp1;")
            after_rb_sp = s.run(q)
            s.run("ROLLBACK;")
            if after_rb_sp != before:
                return False, f"After ROLLBACK TO SAVEPOINT mismatch: before={before} after={after_rb_sp}"
            return True, f"Savepoint visibility matched ({before} -> {in_sp_yaap} -> {after_rb_sp})"
        finally:
            s.close()

    results.append(_check_mvcc_case("mvcc_savepoint", "SAVEPOINT and ROLLBACK TO SAVEPOINT self-visibility", test_savepoint_visibility, out_dir))

    # 3. REPEATABLE READ snapshot isolation vs READ COMMITTED
    def test_repeatable_read_and_serializable() -> tuple[bool, str]:
        w = PersistentSession(cluster, load_yaap=False)
        rr = PersistentSession(cluster, load_yaap=True, gucs={"pg_yaap.enabled": "on", "pg_yaap.parallel_max_workers": "4"})
        rc = PersistentSession(cluster, load_yaap=True, gucs={"pg_yaap.enabled": "on", "pg_yaap.parallel_max_workers": "4"})
        ser = PersistentSession(cluster, load_yaap=True, gucs={"pg_yaap.enabled": "on", "pg_yaap.parallel_max_workers": "4"})
        try:
            q = "SELECT COUNT(*), SUM(val) FROM rq_mvcc;"
            rr.run("BEGIN TRANSACTION ISOLATION LEVEL REPEATABLE READ;")
            ser.run("BEGIN TRANSACTION ISOLATION LEVEL SERIALIZABLE;")
            snap_rr_1 = rr.run(q)
            snap_ser_1 = ser.run(q)
            snap_rc_1 = rc.run(q)
            if not (snap_rr_1 == snap_ser_1 == snap_rc_1):
                return False, f"Initial snapshot mismatch: rr={snap_rr_1} ser={snap_ser_1} rc={snap_rc_1}"

            # Concurrent writer commits new rows & updates
            w.run("BEGIN;")
            w.run("INSERT INTO rq_mvcc VALUES (3001, 3, 12345, 'rr_test');")
            w.run("UPDATE rq_mvcc SET val = val + 1 WHERE id BETWEEN 50 AND 60;")
            w.run("COMMIT;")

            # RR and SERIALIZABLE must still see old snapshot; RC must see new committed data
            snap_rr_2 = rr.run(q)
            snap_ser_2 = ser.run(q)
            snap_rc_2 = rc.run(q)
            rr.run("COMMIT;")
            ser.run("COMMIT;")
            snap_rr_after = rr.run(q)

            if snap_rr_2 != snap_rr_1:
                return False, f"REPEATABLE READ saw concurrent commit: before={snap_rr_1} after={snap_rr_2}"
            if snap_ser_2 != snap_ser_1:
                return False, f"SERIALIZABLE saw concurrent commit: before={snap_ser_1} after={snap_ser_2}"
            if snap_rc_2 == snap_rc_1:
                return False, f"READ COMMITTED failed to see concurrent commit: {snap_rc_2}"
            if snap_rr_after != snap_rc_2:
                return False, f"Post-RR query mismatch with RC: rr_after={snap_rr_after} rc={snap_rc_2}"
            return True, f"Isolation verified (old={snap_rr_1}, new={snap_rc_2})"
        finally:
            w.close()
            rr.close()
            rc.close()
            ser.close()

    results.append(_check_mvcc_case("mvcc_rr_serializable_rc", "REPEATABLE READ, SERIALIZABLE & READ COMMITTED snapshot isolation", test_repeatable_read_and_serializable, out_dir))

    # 4. HOT updates + TOAST updates + VACUUM + multi-worker snapshot consistency
    def test_hot_toast_vacuum_parallel() -> tuple[bool, str]:
        out1 = cluster.exec_sql("""
            UPDATE rq_mvcc SET val = val + 3 WHERE id % 2 = 0;
            UPDATE rq_mvcc SET payload = repeat('hot_toast_', 250) || id::text WHERE id % 5 = 0;
            DELETE FROM rq_mvcc WHERE id % 13 = 0;
            VACUUM rq_mvcc;
        """)
        if not out1.ok:
            return False, f"HOT/TOAST/VACUUM DML failed: {out1.stderr}"
        q = "SELECT grp, COUNT(*), SUM(val), SUM(length(payload)) FROM rq_mvcc GROUP BY grp ORDER BY grp"
        pg_r = cluster.fetch_query(q, gucs={"pg_yaap.enabled": "off"})
        yaap_r = cluster.fetch_query(q, gucs={"pg_yaap.enabled": "on", "pg_yaap.parallel_max_workers": "4"})
        if not pg_r.ok or not yaap_r.ok or pg_r.rows != yaap_r.rows:
            return False, f"HOT/TOAST/VACUUM mismatch: pg={pg_r.rows} vs yaap={yaap_r.rows}"
        return True, f"HOT+TOAST+VACUUM parallel scan matched ({len(yaap_r.rows)} groups)"

    results.append(_check_mvcc_case("mvcc_hot_toast_vacuum", "HOT updates, TOAST updates, VACUUM & parallel worker snapshot", test_hot_toast_vacuum_parallel, out_dir))

    return results
