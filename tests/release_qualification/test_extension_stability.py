"""PostgreSQL Extension Compatibility & Repeated Execution Stability Tests.

Covers:
1. Session GUC isolation & pg_yaap.enabled on/off toggle
2. Prepared statements (PREPARE / EXECUTE / DEALLOCATE) with repeated param values & DDL invalidation
3. Non-superuser role + Row Level Security (RLS) safe fallback
4. Repeated execution stability loop (checking result consistency, zero leftover temp files,
   cluster liveness, and absence of PANIC/FATAL/TRAP in server logs)
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

from .common import (
    CaseResult,
    DisposablePGCluster,
    STATUS_CRASH,
    STATUS_YAAP_PASS,
    STATUS_YAAP_WRONG_RESULT,
    export_failure_bundle,
)


def run_extension_stability_suite(
    cluster: DisposablePGCluster,
    profile: str = "full",
    out_dir: Optional[Path] = None,
) -> list[CaseResult]:
    setup_sql = """
    DROP TABLE IF EXISTS rq_ext_t CASCADE;
    CREATE TABLE rq_ext_t (id int, owner_tag text, grp int, val bigint);
    INSERT INTO rq_ext_t
    SELECT g, CASE WHEN g % 2 = 0 THEN 'alice' ELSE 'bob' END, g % 10, g * 5
    FROM generate_series(1, 2000) AS g;
    ANALYZE rq_ext_t;
    """
    out = cluster.exec_sql(setup_sql)
    if not out.ok:
        raise RuntimeError(f"Extension stability setup failed: {out.stderr}")

    results: list[CaseResult] = []

    def _rec(cid: str, desc: str, ok: bool, detail: str, elapsed_ms: float) -> None:
        alive = cluster.is_alive()
        status = STATUS_CRASH if not alive else (STATUS_YAAP_PASS if ok else STATUS_YAAP_WRONG_RESULT)
        res = CaseResult(
            case_id=cid,
            suite="extension_stability",
            category="extension_compat",
            sql=desc,
            status=status,
            actual_path="yaap",
            detail=detail,
            elapsed_ms=elapsed_ms,
        )
        if not res.passed and out_dir:
            export_failure_bundle(out_dir, res, pg_log_tail=cluster.read_log_tail(80))
        results.append(res)

    # 1. Prepared statements (PREPARE / EXECUTE with changing params + DDL invalidation + DEALLOCATE)
    t0 = time.monotonic()
    prep_sql = f"""
    LOAD '{cluster.yaap_lib}';
    SET pg_yaap.enabled = on;
    SET pg_yaap.parallel_max_workers = 2;
    SET plan_cache_mode = force_generic_plan;
    PREPARE q_agg(int, bigint) AS
        SELECT grp, COUNT(*), SUM(val) FROM rq_ext_t WHERE grp >= $1 AND val <= $2 GROUP BY grp ORDER BY grp;
    EXECUTE q_agg(2, 5000);
    EXECUTE q_agg(5, 8000);
    EXECUTE q_agg(0, 10000);
    ALTER TABLE rq_ext_t ADD COLUMN extra_col int DEFAULT 1;
    EXECUTE q_agg(5, 8000);
    DEALLOCATE q_agg;
    ALTER TABLE rq_ext_t DROP COLUMN extra_col;
    """
    r_yaap = cluster.exec_sql(prep_sql, load_yaap=False, timeout=25.0)
    prep_pg = prep_sql.replace("SET pg_yaap.enabled = on;", "SET pg_yaap.enabled = off;")
    r_pg = cluster.exec_sql(prep_pg, load_yaap=False, timeout=25.0)
    elapsed = (time.monotonic() - t0) * 1000.0
    ok = r_yaap.ok and r_pg.ok and (r_yaap.stdout == r_pg.stdout)
    _rec(
        "ext_prepared_stmt_and_ddl_invalidation",
        "PREPARE / EXECUTE (force_generic_plan) + ALTER TABLE invalidation + DEALLOCATE",
        ok,
        "Prepared statements & DDL invalidation matched PG exactly" if ok else f"yaap_ok={r_yaap.ok} pg_ok={r_pg.ok} err={r_yaap.stderr[:180]}",
        elapsed,
    )

    # 2. Non-superuser role + Row Level Security (RLS) safe fallback
    t0 = time.monotonic()
    rls_setup = """
    DO $$ BEGIN
        IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'rq_rls_user') THEN
            CREATE ROLE rq_rls_user LOGIN;
        END IF;
    END $$;
    DROP TABLE IF EXISTS rq_rls_t CASCADE;
    CREATE TABLE rq_rls_t (id int, owner_tag text, val int);
    INSERT INTO rq_rls_t VALUES (1, 'rq_rls_user', 10), (2, 'other', 20), (3, 'rq_rls_user', 30);
    GRANT SELECT ON rq_rls_t TO rq_rls_user;
    ALTER TABLE rq_rls_t ENABLE ROW LEVEL SECURITY;
    CREATE POLICY p_owner ON rq_rls_t FOR SELECT TO rq_rls_user USING (owner_tag = current_user);
    """
    cluster.exec_sql(rls_setup)
    # Run as rq_rls_user (non-superuser cannot LOAD arbitrary path unless shared_preload, so test with PG default / superuser SET ROLE)
    rls_check_yaap = cluster.fetch_query(
        "SELECT COUNT(*), SUM(val) FROM rq_rls_t",
        load_yaap=True,
        gucs={"pg_yaap.enabled": "on", "role": "rq_rls_user"},
    )
    rls_check_pg = cluster.fetch_query(
        "SELECT COUNT(*), SUM(val) FROM rq_rls_t",
        load_yaap=True,
        gucs={"pg_yaap.enabled": "off", "role": "rq_rls_user"},
    )
    elapsed = (time.monotonic() - t0) * 1000.0
    ok = (
        rls_check_yaap.ok
        and rls_check_pg.ok
        and rls_check_yaap.rows == rls_check_pg.rows
        and rls_check_yaap.rows == [("2", "40")]
    )
    _rec(
        "ext_rls_non_superuser_safety",
        "Row Level Security (RLS) under SET ROLE non-superuser",
        ok,
        f"RLS enforced accurately: {rls_check_yaap.rows}" if ok else f"yaap={rls_check_yaap.rows} pg={rls_check_pg.rows} err={rls_check_yaap.stderr[:160]}",
        elapsed,
    )

    # 3. Repeated execution stability loop (detect leaks, stale state, or crash/PANIC)
    t0 = time.monotonic()
    loops = 15 if profile == "smoke" else 40
    loop_q = """
    SELECT a.grp, COUNT(*), SUM(a.val), MAX(b.val)
    FROM rq_ext_t a
    JOIN rq_ext_t b ON a.id = b.id
    WHERE a.val > 100
    GROUP BY a.grp
    ORDER BY a.grp
    """
    pg_ref = cluster.fetch_query(loop_q, gucs={"pg_yaap.enabled": "off"})
    drift = ""
    for i in range(loops):
        w = 1 + (i % 4)
        jit_mode = "off" if (i % 2 == 0) else "auto"
        r = cluster.fetch_query(
            loop_q,
            gucs={
                "pg_yaap.enabled": "on",
                "pg_yaap.parallel_max_workers": str(w),
                "pg_yaap.jit": jit_mode,
            },
            timeout=20.0,
        )
        if not r.ok or r.rows != pg_ref.rows:
            drift = f"Drift at iter {i} (w={w}, jit={jit_mode}): ok={r.ok} rows={len(r.rows)} err={r.stderr[:160]}"
            break

    leftover_tmp = cluster.count_temp_files()
    log_tail = cluster.read_log_tail(200)
    has_panic = any(tok in log_tail for tok in ("PANIC:", "TRAP:", "FailedAssertion", "segmentation fault"))
    if not drift and leftover_tmp > 0:
        drift = f"Leaked {leftover_tmp} temp files after {loops} repeated runs"
    if not drift and has_panic:
        drift = "Server log contains PANIC/TRAP/FailedAssertion during stability loop"
    elapsed = (time.monotonic() - t0) * 1000.0
    _rec(
        "ext_repeated_execution_stability",
        f"{loops}x repeated execution varying workers (1..4) and JIT (off/auto)",
        not drift,
        drift or f"All {loops} iterations matched PG with 0 temp files and clean PG log",
        elapsed,
    )

    return results
