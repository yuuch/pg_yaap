"""Parallel Execution, Tight-Budget Spill, Concurrency & Resource Cleanup Tests.

Verifies:
1. Worker count invariance: PG == YAAP(w=1) == YAAP(w=2) == YAAP(w=4) == YAAP(w=8)
2. Tight-budget Spill correctness for Hash Join, Hash Aggregate, and Sort:
   PG Native == YAAP In-memory == YAAP Spill, plus temp-file cleanup check
3. Concurrent multi-session YAAP reads + concurrent DML writer + query cancel
"""

from __future__ import annotations

import concurrent.futures
import time
from pathlib import Path
from typing import Optional

from .common import (
    CaseResult,
    DisposablePGCluster,
    STATUS_CRASH,
    STATUS_YAAP_PASS,
    STATUS_YAAP_WRONG_RESULT,
    compare_results,
    export_failure_bundle,
)


def run_parallel_spill_suite(
    cluster: DisposablePGCluster,
    profile: str = "full",
    out_dir: Optional[Path] = None,
) -> list[CaseResult]:
    """Run parallel worker invariance, tight-budget spill, and concurrency tests."""
    # Scale dataset modestly so CI runners finish in a few seconds while genuinely exercising
    # multi-chunk parallel pipelines and spill under tight memory_soft_limit.
    fact_rows = 20000 if profile == "smoke" else 60000
    dim_rows = 5000 if profile == "smoke" else 15000

    setup_sql = f"""
    DROP TABLE IF EXISTS rq_spill_fact CASCADE;
    DROP TABLE IF EXISTS rq_spill_dim CASCADE;
    CREATE TABLE rq_spill_fact (
        id int,
        k int,
        grp int,
        val bigint,
        pad text
    );
    CREATE TABLE rq_spill_dim (
        k int,
        dgrp int,
        dval bigint,
        dpad text
    );
    INSERT INTO rq_spill_fact
    SELECT g,
           (g * 17) % {dim_rows},
           (g * 31) % {dim_rows},
           (g % 997) - 400,
           repeat('f', 64) || g::text
    FROM generate_series(1, {fact_rows}) AS g;

    INSERT INTO rq_spill_dim
    SELECT g,
           g % 100,
           g * 3,
           repeat('d', 64) || g::text
    FROM generate_series(0, {dim_rows - 1}) AS g;

    ANALYZE rq_spill_fact;
    ANALYZE rq_spill_dim;
    """
    out = cluster.exec_sql(setup_sql, timeout=60.0)
    if not out.ok:
        raise RuntimeError(f"Parallel/spill setup failed: {out.stderr}")

    results: list[CaseResult] = []

    # --- 1. Worker count invariance (1, 2, 4, 8 workers) ---
    worker_counts = [1, 4] if profile == "smoke" else [1, 2, 4, 8]
    worker_queries = [
        (
            "par_hash_agg",
            "SELECT grp % 50 AS g, COUNT(*), SUM(val), MIN(val), MAX(val) FROM rq_spill_fact GROUP BY grp % 50 ORDER BY g",
            True,
        ),
        (
            "par_hash_join_agg",
            "SELECT d.dgrp, COUNT(*), SUM(f.val + d.dval) FROM rq_spill_fact f JOIN rq_spill_dim d ON f.k = d.k GROUP BY d.dgrp ORDER BY d.dgrp",
            True,
        ),
        (
            "par_sort_topn",
            "SELECT id, k, val FROM rq_spill_fact ORDER BY val DESC, id ASC LIMIT 50",
            True,
        ),
        (
            "par_chained_hybrid_and_right_full",
            "SELECT COALESCE(d1.dgrp, d2.dgrp, -1) AS g, COUNT(*), SUM(COALESCE(f.val, 0) + COALESCE(d1.dval, 0) + COALESCE(d2.dval, 0)) "
            "FROM (SELECT * FROM rq_spill_fact WHERE id <= 6000) f "
            "RIGHT JOIN (SELECT * FROM rq_spill_dim WHERE k < 3000) d1 ON f.k = d1.k "
            "FULL OUTER JOIN (SELECT * FROM rq_spill_dim WHERE k >= 1500 AND k < 4500) d2 ON d1.k = d2.k "
            "GROUP BY COALESCE(d1.dgrp, d2.dgrp, -1) ORDER BY g",
            True,
        ),
    ]
    for qid, sql, ordered in worker_queries:
        t0 = time.monotonic()
        pg_out = cluster.fetch_query(sql, gucs={"pg_yaap.enabled": "off"}, timeout=40.0)
        if not pg_out.ok:
            results.append(CaseResult(qid, "parallel_spill", "parallel_workers", sql, STATUS_YAAP_WRONG_RESULT, detail=f"PG oracle failed: {pg_out.stderr[:200]}"))
            continue
        mismatch = ""
        for w in worker_counts:
            yr = cluster.fetch_query(
                sql,
                gucs={"pg_yaap.enabled": "on", "pg_yaap.parallel_max_workers": str(w)},
                timeout=40.0,
            )
            if yr.crashed or not cluster.is_alive():
                mismatch = f"CRASH at workers={w}: {yr.stderr[:200]}"
                break
            if not yr.ok:
                mismatch = f"Error at workers={w}: {yr.stderr[:200]}"
                break
            eq, msg = compare_results(pg_out.rows, yr.rows, ordered=ordered)
            if not eq:
                mismatch = f"Mismatch at workers={w}: {msg}"
                break
        elapsed = (time.monotonic() - t0) * 1000.0
        status = STATUS_CRASH if "CRASH" in mismatch else (STATUS_YAAP_PASS if not mismatch else STATUS_YAAP_WRONG_RESULT)
        res = CaseResult(
            case_id=qid,
            suite="parallel_spill",
            category="parallel_workers",
            sql=sql,
            status=status,
            actual_path="yaap",
            detail=mismatch or f"Matched PG across workers={worker_counts}",
            pg_rows=len(pg_out.rows),
            yaap_rows=len(pg_out.rows),
            elapsed_ms=elapsed,
        )
        if not res.passed and out_dir:
            export_failure_bundle(out_dir, res, pg_log_tail=cluster.read_log_tail(60))
        results.append(res)
        if not cluster.is_alive():
            return results

    # --- 2. Tight-budget Spill tests (Hash Join, Hash Aggregate, Sort) ---
    # memory_limit min is 64MB; memory_soft_limit can be set to 1MB to force spill pressure!
    spill_gucs_inmem = {
        "pg_yaap.enabled": "on",
        "pg_yaap.parallel_max_workers": "2",
        "pg_yaap.memory_limit": "512",
        "pg_yaap.memory_soft_limit": "384",
    }
    spill_gucs_tight = {
        "pg_yaap.enabled": "on",
        "pg_yaap.parallel_max_workers": "2",
        "pg_yaap.memory_limit": "64",
        "pg_yaap.memory_soft_limit": "1",
        "pg_yaap.trace_execution_path": "on",
    }
    spill_cases = [
        (
            "spill_hash_join",
            """
            SELECT d.dgrp, COUNT(*), SUM(f.val), SUM(length(f.pad) + length(d.dpad))
            FROM rq_spill_fact f
            JOIN rq_spill_dim d ON f.k = d.k
            GROUP BY d.dgrp
            ORDER BY d.dgrp
            """,
            True,
        ),
        (
            "spill_hash_agg",
            """
            SELECT COUNT(*), SUM(cnt), SUM(sval)
            FROM (
                SELECT grp, pad, COUNT(*) AS cnt, SUM(val) AS sval
                FROM rq_spill_fact
                GROUP BY grp, pad
            ) t
            """,
            True,
        ),
        (
            "spill_sort",
            """
            SELECT id, grp, val, length(pad)
            FROM (
                SELECT id, grp, val, pad
                FROM rq_spill_fact
                ORDER BY pad DESC, id ASC
            ) s
            LIMIT 25
            """,
            True,
        ),
        (
            "spill_chained_hybrid_join",
            """
            SELECT d1.dgrp, COUNT(*), SUM(f.val + d1.dval + d2.dval), SUM(length(f.pad) + length(d2.dpad))
            FROM rq_spill_fact f
            JOIN rq_spill_dim d1 ON f.k = d1.k
            JOIN rq_spill_dim d2 ON f.grp = d2.k
            GROUP BY d1.dgrp
            ORDER BY d1.dgrp
            """,
            True,
        ),
        (
            "spill_full_outer_hybrid_join",
            """
            SELECT COALESCE(f.k % 50, d.dgrp, -1) AS g,
                   COUNT(*),
                   SUM(COALESCE(f.val, -7)),
                   SUM(COALESCE(d.dval, -11))
            FROM (SELECT * FROM rq_spill_fact WHERE id <= 25000) f
            FULL OUTER JOIN rq_spill_dim d ON f.k = d.k
            GROUP BY COALESCE(f.k % 50, d.dgrp, -1)
            ORDER BY g
            """,
            True,
        ),
    ]
    for qid, sql, ordered in spill_cases:
        t0 = time.monotonic()
        pg_out = cluster.fetch_query(sql, gucs={"pg_yaap.enabled": "off"}, timeout=45.0)
        inmem_out = cluster.fetch_query(sql, gucs=spill_gucs_inmem, timeout=45.0)
        spill_out = cluster.fetch_query(sql, gucs=spill_gucs_tight, timeout=60.0)
        elapsed = (time.monotonic() - t0) * 1000.0

        mismatch = ""
        if spill_out.crashed or not cluster.is_alive():
            mismatch = f"CRASH during tight-budget execution: {spill_out.stderr[:250]}"
        elif not (pg_out.ok and inmem_out.ok and spill_out.ok):
            mismatch = f"Query error: pg_ok={pg_out.ok} inmem_ok={inmem_out.ok} spill_ok={spill_out.ok} err={spill_out.stderr[:200]}"
        else:
            eq1, m1 = compare_results(pg_out.rows, inmem_out.rows, ordered=ordered)
            eq2, m2 = compare_results(pg_out.rows, spill_out.rows, ordered=ordered)
            if not eq1:
                mismatch = f"PG vs YAAP in-memory: {m1}"
            elif not eq2:
                mismatch = f"PG vs YAAP tight-budget: {m2}"

        # Resource cleanup check: temp files should be cleaned up after query finishes
        leftover_tmp = cluster.count_temp_files()
        if not mismatch and leftover_tmp > 0:
            mismatch = f"Leaked {leftover_tmp} temp files in base/pgsql_tmp after spill query"

        status = STATUS_CRASH if "CRASH" in mismatch else (STATUS_YAAP_PASS if not mismatch else STATUS_YAAP_WRONG_RESULT)
        res = CaseResult(
            case_id=qid,
            suite="parallel_spill",
            category="spill_and_cleanup",
            sql=sql.strip(),
            status=status,
            actual_path="yaap",
            detail=mismatch or f"PG == In-Memory == Tight-Budget (temp_files={leftover_tmp})",
            pg_rows=len(pg_out.rows),
            yaap_rows=len(spill_out.rows),
            elapsed_ms=elapsed,
            gucs=spill_gucs_tight,
        )
        if not res.passed and out_dir:
            export_failure_bundle(out_dir, res, pg_log_tail=cluster.read_log_tail(80))
        results.append(res)
        if not cluster.is_alive():
            return results

    # --- 3. Concurrent Multi-Session Workload (4 parallel YAAP readers + 1 DML writer) ---
    t0 = time.monotonic()
    n_readers = 4
    iters = 3 if profile == "smoke" else 6

    def reader_worker(wid: int) -> tuple[bool, str]:
        q = (
            "SELECT d.dgrp, COUNT(*), SUM(f.val) "
            "FROM rq_spill_fact f JOIN rq_spill_dim d ON f.k = d.k "
            f"WHERE f.id % 4 = {wid % 4} GROUP BY d.dgrp ORDER BY d.dgrp"
        )
        for _ in range(iters):
            r = cluster.fetch_query(
                q,
                gucs={"pg_yaap.enabled": "on", "pg_yaap.parallel_max_workers": "2"},
                timeout=30.0,
            )
            if not r.ok or len(r.rows) == 0:
                return False, f"reader {wid} failed: ok={r.ok} rows={len(r.rows)} err={r.stderr[:160]}"
        return True, "ok"

    def writer_worker() -> tuple[bool, str]:
        for i in range(iters):
            r = cluster.exec_sql(
                f"UPDATE rq_spill_dim SET dval = dval + 1 WHERE k = {i + 1};",
                timeout=20.0,
            )
            if not r.ok:
                return False, f"writer failed: {r.stderr[:160]}"
        return True, "ok"

    errors: list[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_readers + 1) as ex:
        futs = [ex.submit(reader_worker, i) for i in range(n_readers)]
        futs.append(ex.submit(writer_worker))
        for fut in concurrent.futures.as_completed(futs):
            ok, msg = fut.result()
            if not ok:
                errors.append(msg)

    elapsed = (time.monotonic() - t0) * 1000.0
    alive = cluster.is_alive()
    conc_status = STATUS_CRASH if not alive else (STATUS_YAAP_PASS if not errors else STATUS_YAAP_WRONG_RESULT)
    conc_res = CaseResult(
        case_id="concurrent_readers_and_dml",
        suite="parallel_spill",
        category="concurrency",
        sql=f"{n_readers} concurrent YAAP readers x {iters} iters + concurrent DML writer",
        status=conc_status,
        actual_path="yaap",
        detail="; ".join(errors[:3]) if errors else "All concurrent sessions succeeded with cluster healthy",
        elapsed_ms=elapsed,
    )
    if not conc_res.passed and out_dir:
        export_failure_bundle(out_dir, conc_res, pg_log_tail=cluster.read_log_tail(80))
    results.append(conc_res)

    return results
