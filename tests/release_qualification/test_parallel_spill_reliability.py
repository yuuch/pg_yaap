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
    # memory_limit min is 16MB (automatic 75% soft limit = 12MB) to force spill pressure!
    spill_gucs_inmem = {
        "pg_yaap.enabled": "on",
        "pg_yaap.parallel_max_workers": "2",
        "pg_yaap.memory_limit": "512",
    }
    spill_gucs_tight = {
        "pg_yaap.enabled": "on",
        "pg_yaap.parallel_max_workers": "2",
        "pg_yaap.memory_limit": "16",
        "client_min_messages": "debug1",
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

    # --- 2b. Segmented AHT Multi-Page Dedup, PerfectHash Spill, Bypass Spill & Skew Join ---
    reg_rows = 40000 if profile == "smoke" else 180000
    reg_groups = reg_rows // 2
    skew_build_hot = 12000 if profile == "smoke" else 50000
    skew_build_total = 16000 if profile == "smoke" else 60000
    skew_probe_rows = 1500 if profile == "smoke" else 4000
    reg_setup_sql = f"""
    DROP TABLE IF EXISTS rq_spill_review_reg CASCADE;
    CREATE TABLE rq_spill_review_reg (
        id int,
        g_int bigint,
        g_txt text,
        c_char "char",
        skew_k int,
        skew_pad text,
        v1 bigint,
        v2 bigint
    );
    INSERT INTO rq_spill_review_reg
    SELECT g,
           ((g - 1) % {reg_groups})::bigint,
           repeat('g', 96) || ((g - 1) % {reg_groups})::text,
           chr(65 + (g % 26))::"char",
           CASE WHEN g <= {skew_build_hot} THEN 0 ELSE g END,
           repeat('s', 220) || g::text,
           ((g * 13) % 1009) - 500,
           ((g * 29) % 2003) - 1000
    FROM generate_series(1, {reg_rows}) AS g;
    ANALYZE rq_spill_review_reg;
    """
    reg_init = cluster.exec_sql(reg_setup_sql, timeout=90.0)
    if not reg_init.ok:
        raise RuntimeError(f"Review regression setup failed: {reg_init.stderr}")

    review_gucs_tight = {
        "pg_yaap.enabled": "on",
        "pg_yaap.parallel_max_workers": "4",
        "pg_yaap.memory_limit": "16",
    }
    review_cases = [
        (
            "reg_segmented_aht_int_dedup",
            """
            SELECT COUNT(*), SUM(cnt), SUM(s1), SUM(s2), MIN(mn), MAX(mx)
            FROM (
                SELECT g_int,
                       COUNT(*) AS cnt,
                       SUM(v1) AS s1,
                       SUM(v2) AS s2,
                       MIN(v1) AS mn,
                       MAX(v2) AS mx
                FROM rq_spill_review_reg
                GROUP BY g_int
            ) t
            """,
            True,
        ),
        (
            "reg_segmented_aht_str_dedup",
            """
            SELECT COUNT(*), SUM(cnt), SUM(s1), MIN(klen), MAX(klen)
            FROM (
                SELECT g_txt,
                       COUNT(*) AS cnt,
                       SUM(v1 + v2) AS s1,
                       length(g_txt) AS klen
                FROM rq_spill_review_reg
                GROUP BY g_txt
            ) t
            """,
            True,
        ),
        (
            "reg_perfect_hash_char_spill",
            f"""
            SELECT p.c_char,
                   p.cnt + COALESCE(j.jcnt, 0) AS total_cnt,
                   p.sv + COALESCE(j.jsv, 0) AS total_sv
            FROM (
                SELECT c_char, COUNT(*) AS cnt, SUM(v1) AS sv
                FROM rq_spill_review_reg
                GROUP BY c_char
            ) p
            LEFT JOIN (
                SELECT r1.c_char, COUNT(*) AS jcnt, SUM(r1.v1 + r2.v2) AS jsv
                FROM rq_spill_review_reg r1
                JOIN (
                    SELECT g_txt, SUM(v2) AS v2
                    FROM rq_spill_review_reg
                    WHERE id <= {reg_groups}
                    GROUP BY g_txt
                ) r2 ON r1.g_txt = r2.g_txt
                GROUP BY r1.c_char
            ) j ON p.c_char = j.c_char
            ORDER BY p.c_char
            """,
            True,
        ),
        (
            "reg_bypass_aht_spill",
            """
            SELECT COUNT(*), SUM(s1)
            FROM (
                SELECT id, g_int, skew_k, SUM(v1 + v2) AS s1
                FROM rq_spill_review_reg
                GROUP BY id, g_int, skew_k
            ) t
            """,
            True,
        ),
        (
            "reg_skew_hybrid_left_join",
            f"""
            SELECT COUNT(*),
                   COUNT(b.v2),
                   SUM(p.v1 + COALESCE(b.v2, -17)),
                   SUM(length(p.skew_pad) + COALESCE(length(b.skew_pad), 0))
            FROM (
                SELECT id,
                       CASE WHEN id % 50 = 0 THEN 0
                            WHEN id % 3 = 0 THEN id + 500000
                            ELSE {skew_build_hot} + (id % ({skew_build_total - skew_build_hot})) + 1
                       END AS sk,
                       v1,
                       skew_pad
                FROM rq_spill_review_reg
                WHERE id <= {skew_probe_rows}
            ) p
            LEFT JOIN (
                SELECT skew_k, v2, skew_pad
                FROM rq_spill_review_reg
                WHERE id <= {skew_build_total}
            ) b ON p.sk = b.skew_k
            """,
            True,
        ),
        (
            "reg_skew_hybrid_full_join",
            f"""
            SELECT COUNT(*),
                   COUNT(p.v1),
                   COUNT(b.v2),
                   SUM(COALESCE(p.v1, -13) + COALESCE(b.v2, -19))
            FROM (
                SELECT id,
                       CASE WHEN id % 80 = 0 THEN 0
                            WHEN id % 2 = 0 THEN id + 500000
                            ELSE {skew_build_hot} + (id % ({skew_build_total - skew_build_hot})) + 1
                       END AS sk,
                       v1
                FROM rq_spill_review_reg
                WHERE id <= {skew_probe_rows}
            ) p
            FULL OUTER JOIN (
                SELECT skew_k, v2, skew_pad
                FROM rq_spill_review_reg
                WHERE id <= {skew_build_total}
            ) b ON p.sk = b.skew_k
            """,
            True,
        ),
        (
            "reg_skew_hybrid_anti_join",
            f"""
            SELECT COUNT(*), SUM(p.v1)
            FROM (
                SELECT id,
                       CASE WHEN id % 4 = 0 THEN 0
                            WHEN id % 2 = 0 THEN id + 500000
                            ELSE {skew_build_hot} + (id % ({skew_build_total - skew_build_hot})) + 1
                       END AS sk,
                       v1
                FROM rq_spill_review_reg
                WHERE id <= {skew_probe_rows}
            ) p
            WHERE NOT EXISTS (
                SELECT 1
                FROM rq_spill_review_reg b
                WHERE b.id <= {skew_build_total} AND b.skew_k = p.sk
            )
            """,
            True,
        ),
    ]
    for qid, sql, ordered in review_cases:
        t0 = time.monotonic()
        pg_out = cluster.fetch_query(sql, gucs={"pg_yaap.enabled": "off"}, timeout=60.0)
        spill_out = cluster.fetch_query(sql, gucs=review_gucs_tight, timeout=90.0)
        elapsed = (time.monotonic() - t0) * 1000.0

        mismatch = ""
        if spill_out.crashed or not cluster.is_alive():
            mismatch = f"CRASH during review tight-budget test: {spill_out.stderr[:250]}"
        elif not (pg_out.ok and spill_out.ok):
            mismatch = f"Query error: pg_ok={pg_out.ok} spill_ok={spill_out.ok} err={spill_out.stderr[:200]}"
        else:
            eq, m = compare_results(pg_out.rows, spill_out.rows, ordered=ordered)
            if not eq:
                mismatch = f"PG vs YAAP tight-budget: {m}"

        leftover_tmp = cluster.count_temp_files()
        if not mismatch and leftover_tmp > 0:
            mismatch = f"Leaked {leftover_tmp} temp files in base/pgsql_tmp after {qid}"

        status = STATUS_CRASH if "CRASH" in mismatch else (STATUS_YAAP_PASS if not mismatch else STATUS_YAAP_WRONG_RESULT)
        res = CaseResult(
            case_id=qid,
            suite="parallel_spill",
            category="spill_and_cleanup",
            sql=sql.strip(),
            status=status,
            actual_path="yaap",
            detail=mismatch or f"PG == Tight-Budget 4w/16MB (temp_files={leftover_tmp})",
            pg_rows=len(pg_out.rows),
            yaap_rows=len(spill_out.rows),
            elapsed_ms=elapsed,
            gucs=review_gucs_tight,
        )
        if not res.passed and out_dir:
            export_failure_bundle(out_dir, res, pg_log_tail=cluster.read_log_tail(80))
        results.append(res)
        if not cluster.is_alive():
            return results

    # Early LIMIT shutdown on spilled multi-page segmented global HashAgg must cancel cleanly
    t0 = time.monotonic()
    limit_sql = "SELECT g_txt, SUM(v1) FROM rq_spill_review_reg GROUP BY g_txt LIMIT 25"
    lim_out = cluster.fetch_query(limit_sql, gucs=review_gucs_tight, timeout=60.0)
    lim_elapsed = (time.monotonic() - t0) * 1000.0
    lim_tmp = cluster.count_temp_files()
    lim_mismatch = ""
    if lim_out.crashed or not cluster.is_alive():
        lim_mismatch = f"CRASH on segmented HashAgg LIMIT cancel: {lim_out.stderr[:250]}"
    elif not lim_out.ok or len(lim_out.rows) != 25:
        lim_mismatch = f"Expected 25 rows without error, got ok={lim_out.ok} rows={len(lim_out.rows)} err={lim_out.stderr[:200]}"
    elif lim_tmp > 0:
        lim_mismatch = f"Leaked {lim_tmp} temp files after segmented HashAgg LIMIT cancel"
    lim_res = CaseResult(
        case_id="reg_segmented_aht_limit_cancel",
        suite="parallel_spill",
        category="spill_and_cleanup",
        sql=limit_sql,
        status=STATUS_CRASH if "CRASH" in lim_mismatch else (STATUS_YAAP_PASS if not lim_mismatch else STATUS_YAAP_WRONG_RESULT),
        actual_path="yaap",
        detail=lim_mismatch or f"Clean LIMIT 25 early cancel under spill (temp_files={lim_tmp})",
        pg_rows=25,
        yaap_rows=len(lim_out.rows),
        elapsed_ms=lim_elapsed,
        gucs=review_gucs_tight,
    )
    if not lim_res.passed and out_dir:
        export_failure_bundle(out_dir, lim_res, pg_log_tail=cluster.read_log_tail(80))
    results.append(lim_res)
    if not cluster.is_alive():
        return results
    cluster.exec_sql("DROP TABLE IF EXISTS rq_spill_review_reg CASCADE;", timeout=30.0)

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
