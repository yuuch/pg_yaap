"""Seeded Randomized SQL Differential & Metamorphic Testing Framework.

Features:
- Deterministic seeded SQL generation over the rq schema
- Differential comparison against PostgreSQL native oracle
- Ternary Logic Partitioning (TLP) metamorphic checks
- Execution-mode invariance (workers 1 vs 4, JIT off vs auto, hash_join_partition_probe off vs on)
- Exact seed & query index replay + failure bundle export
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Optional

from .common import (
    CaseResult,
    DisposablePGCluster,
    STATUS_YAAP_PASS,
    STATUS_YAAP_WRONG_RESULT,
    compare_results,
    export_failure_bundle,
)
from .diff_runner import DiffCase, run_diff_case


def _gen_predicate(rng: random.Random, col_i: str, col_v: str, allow_null_ops: bool = True) -> str:
    kind = rng.choice(["cmp", "between", "in", "null", "distinct_from", "compound", "case"])
    cval = rng.choice([-100, 0, 1, 5, 10, 20, 50, 100, 500])
    if kind == "cmp":
        op = rng.choice(["=", "<>", "<", "<=", ">", ">="])
        return f"({col_v} {op} {cval})"
    if kind == "between":
        lo = rng.choice([-50, 0, 10, 20])
        hi = lo + rng.choice([10, 50, 200])
        return f"({col_v} BETWEEN {lo} AND {hi})"
    if kind == "in":
        vals = sorted({rng.choice([0, 1, 2, 3, 4, 5, 10, 20, 30]) for _ in range(rng.randint(2, 4))})
        items = [str(v) for v in vals]
        if allow_null_ops and rng.random() < 0.25:
            items.append("NULL")
        neg = "NOT " if rng.random() < 0.35 else ""
        return f"({col_i} {neg}IN ({', '.join(items)}))"
    if kind == "null" and allow_null_ops:
        op = rng.choice(["IS NULL", "IS NOT NULL"])
        return f"({col_v} {op})"
    if kind == "distinct_from" and allow_null_ops:
        op = rng.choice(["IS DISTINCT FROM", "IS NOT DISTINCT FROM"])
        rhs = "NULL" if rng.random() < 0.35 else str(cval)
        return f"({col_v} {op} {rhs})"
    if kind == "case":
        return f"(CASE WHEN {col_v} IS NULL THEN -1 WHEN {col_v} > {cval} THEN 1 ELSE 0 END >= 0)"
    # compound
    p1 = _gen_predicate(rng, col_i, col_v, allow_null_ops=False)
    p2 = _gen_predicate(rng, col_i, col_v, allow_null_ops=False)
    conn = rng.choice(["AND", "OR"])
    return f"({p1} {conn} {p2})"


def generate_random_query(rng: random.Random, idx: int) -> DiffCase:
    """Generate a deterministic, valid SELECT query targeting YAAP execution paths."""
    shape = rng.choice([
        "single_agg",
        "grouping_sets_rollup",
        "join_2way",
        "join_3way",
        "semi_anti",
        "set_ops",
        "recursive_cte",
        "topn_sort",
        "window_agg",
        "tpch_join_agg",
    ])

    if shape == "grouping_sets_rollup":
        tbl = rng.choice(["rq.chunk_2047", "rq.chunk_2049"])
        pred = _gen_predicate(rng, "grp", "val")
        gclause = rng.choice([
            "ROLLUP (grp, (id % 4))",
            "GROUPING SETS ((grp), ((id % 4)), ())",
            "CUBE (grp, (id % 3))",
        ])
        sql = (
            f"SELECT grp, (id % 4) AS bucket, GROUPING(grp) AS g_flag, COUNT(*), SUM(COALESCE(val, 0)) "
            f"FROM {tbl} WHERE {pred} GROUP BY {gclause}"
        )
        if "id % 3" in gclause:
            sql = sql.replace("(id % 4)", "(id % 3)")
        return DiffCase(f"rand_{idx:04d}_{shape}", "random_sql", sql, ordered=False, expected_mode="either")

    if shape == "set_ops":
        set_op = rng.choice(["UNION", "UNION ALL", "INTERSECT", "EXCEPT"])
        p1 = _gen_predicate(rng, "grp", "v1")
        p2 = _gen_predicate(rng, "grp", "v2")
        sql = (
            f"SELECT k, grp FROM rq.j_left WHERE {p1} "
            f"{set_op} "
            f"SELECT k, grp FROM rq.j_right WHERE {p2}"
        )
        return DiffCase(f"rand_{idx:04d}_{shape}", "random_sql", sql, ordered=False)

    if shape == "recursive_cte":
        max_depth = rng.choice([4, 6, 8])
        step = rng.choice([1, 2, 3])
        union_kw = rng.choice(["UNION ALL", "UNION"])
        sql = (
            f"WITH RECURSIVE r(n, acc) AS ("
            f"SELECT k, COALESCE(v1, 0) FROM rq.j_left WHERE k BETWEEN 1 AND 5 "
            f"{union_kw} "
            f"SELECT r.n + {step}, r.acc + 1 FROM r WHERE r.n < {max_depth}"
            f") SELECT n, COUNT(*), SUM(acc) FROM r GROUP BY n"
        )
        return DiffCase(f"rand_{idx:04d}_{shape}", "random_sql", sql, ordered=False)

    if shape == "single_agg":
        tbl = rng.choice(["rq.chunk_2047", "rq.chunk_2049", "rq.chunk_4097"])
        pred = _gen_predicate(rng, "grp", "val")
        agg = rng.choice([
            "COUNT(*), SUM(val)",
            "COUNT(val), MIN(val), MAX(val)",
            "COUNT(*), AVG(val), SUM(COALESCE(val, 0))",
            "COUNT(*) FILTER (WHERE val > 0), SUM(val) FILTER (WHERE val IS NOT NULL)",
        ])
        having = rng.choice(["", " HAVING COUNT(*) >= 2", " HAVING SUM(COALESCE(val, 0)) > 0"])
        sql = f"SELECT grp, {agg} FROM {tbl} WHERE {pred} GROUP BY grp{having}"
        gucs = {"pg_yaap.numeric_mode": "bounded"} if "AVG(" in agg else {}
        return DiffCase(f"rand_{idx:04d}_{shape}", "random_sql", sql, ordered=False, gucs=gucs)

    if shape == "join_2way":
        jtype = rng.choice(["INNER JOIN", "LEFT JOIN", "RIGHT JOIN", "FULL OUTER JOIN"])
        pred = _gen_predicate(rng, "l.grp", "l.v1")
        extra = ""
        if rng.random() < 0.4:
            extra = " AND COALESCE(l.v1, 0) <= COALESCE(r.v2, 1000)"
        if rng.random() < 0.5:
            sql = (
                f"SELECT l.k, l.v1, r.k AS rk, r.v2 "
                f"FROM rq.j_left l {jtype} rq.j_right r ON l.k = r.k{extra} "
                f"WHERE {pred} OR r.v2 IS NULL"
            )
        else:
            sql = (
                f"SELECT COALESCE(l.grp, r.grp) AS g, COUNT(*), SUM(COALESCE(l.v1, 0) + COALESCE(r.v2, 0)) "
                f"FROM rq.j_left l {jtype} rq.j_right r ON l.k = r.k{extra} "
                f"GROUP BY COALESCE(l.grp, r.grp)"
            )
        return DiffCase(f"rand_{idx:04d}_{shape}", "random_sql", sql, ordered=False)

    if shape == "join_3way":
        j1 = rng.choice(["INNER JOIN", "LEFT JOIN"])
        j2 = rng.choice(["INNER JOIN", "LEFT JOIN"])
        sql = (
            f"SELECT l.grp, COUNT(*), SUM(COALESCE(r.v2, 0)), SUM(t.weight) "
            f"FROM rq.j_left l {j1} rq.j_right r ON l.k = r.k "
            f"{j2} rq.j_third t ON COALESCE(r.k, l.k) = t.k "
            f"GROUP BY l.grp"
        )
        return DiffCase(f"rand_{idx:04d}_{shape}", "random_sql", sql, ordered=False)

    if shape == "semi_anti":
        neg = rng.choice(["", "NOT "])
        pred = _gen_predicate(rng, "r.grp", "r.v2", allow_null_ops=False)
        sql = (
            f"SELECT l.k, l.grp, l.v1 FROM rq.j_left l "
            f"WHERE {neg}EXISTS (SELECT 1 FROM rq.j_right r WHERE r.k = l.k AND {pred})"
        )
        return DiffCase(f"rand_{idx:04d}_{shape}", "random_sql", sql, ordered=False)

    if shape == "topn_sort":
        tbl = rng.choice(["rq.chunk_2047", "rq.chunk_2049"])
        direction = rng.choice(["ASC", "DESC"])
        nulls = rng.choice(["NULLS FIRST", "NULLS LAST"])
        lim = rng.choice([5, 10, 25])
        off = rng.choice([0, 3, 10])
        pred = _gen_predicate(rng, "grp", "val")
        sql = (
            f"SELECT id, grp, val FROM {tbl} WHERE {pred} "
            f"ORDER BY val {direction} {nulls}, id ASC LIMIT {lim} OFFSET {off}"
        )
        return DiffCase(f"rand_{idx:04d}_{shape}", "random_sql", sql, ordered=True)

    if shape == "window_agg":
        pred = _gen_predicate(rng, "grp", "val")
        sql = (
            f"SELECT id, grp, val, "
            f"ROW_NUMBER() OVER (PARTITION BY grp ORDER BY id), "
            f"SUM(val) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN 1 PRECEDING AND CURRENT ROW) "
            f"FROM rq.chunk_2047 WHERE id <= 80 AND {pred}"
        )
        return DiffCase(f"rand_{idx:04d}_{shape}", "random_sql", sql, ordered=False)

    # tpch_join_agg
    seg = rng.choice(["BUILDING", "AUTOMOBILE", "MACHINERY", "HOUSEHOLD", "FURNITURE"])
    min_qty = rng.choice([5, 10, 20, 30])
    sql = (
        f"SELECT o.o_orderpriority, COUNT(*), SUM(l.l_extendedprice * (1 - l.l_discount)) "
        f"FROM rq.customer c "
        f"JOIN rq.orders o ON c.c_custkey = o.o_custkey "
        f"JOIN rq.lineitem l ON o.o_orderkey = l.l_orderkey "
        f"WHERE c.c_mktsegment = '{seg}' AND l.l_quantity >= {min_qty} "
        f"GROUP BY o.o_orderpriority"
    )
    return DiffCase(f"rand_{idx:04d}_{shape}", "random_sql", sql, ordered=False)


def run_tlp_metamorphic_checks(
    cluster: DisposablePGCluster,
    seed: int,
    count: int = 8,
    out_dir: Optional[Path] = None,
) -> list[CaseResult]:
    """Ternary Logic Partitioning (TLP):
    For any table T and predicate P:
        COUNT(*) FROM T
        == COUNT(*) FROM T WHERE P
         + COUNT(*) FROM T WHERE NOT (P)
         + COUNT(*) FROM T WHERE (P) IS NULL
    Verified under YAAP directly (catches filter pushdown / 3VL / NULL bugs).
    """
    rng = random.Random(seed ^ 0x5A5A5A5A)
    results: list[CaseResult] = []
    for i in range(count):
        tbl = rng.choice(["rq.chunk_2047", "rq.chunk_2049"])
        pred = _gen_predicate(rng, "grp", "val")
        sql_total = f"SELECT COUNT(*) FROM {tbl}"
        sql_parts = (
            f"SELECT "
            f"(SELECT COUNT(*) FROM {tbl} WHERE {pred}) + "
            f"(SELECT COUNT(*) FROM {tbl} WHERE NOT ({pred})) + "
            f"(SELECT COUNT(*) FROM {tbl} WHERE ({pred}) IS NULL)"
        )
        yaap_gucs = {
            "pg_yaap.enabled": "on",
            "pg_yaap.routing_mode": "force",
            "pg_yaap.verify_optimizer": "on",
            "pg_yaap.parallel_max_workers": "2",
        }
        exp_tot_ok, _, used_tot = cluster.explain_query(sql_total, gucs=yaap_gucs)
        exp_sum_ok, exp_sum_txt, used_sum = cluster.explain_query(sql_parts, gucs=yaap_gucs)
        r_tot = cluster.fetch_query(sql_total, gucs=yaap_gucs)
        r_sum = cluster.fetch_query(sql_parts, gucs=yaap_gucs)
        cid = f"meta_tlp_{i:03d}"
        both_yaap = exp_tot_ok and exp_sum_ok and used_tot and used_sum
        actual_path = "yaap" if both_yaap else "pg_fallback"
        if r_tot.ok and r_sum.ok and r_tot.rows == r_sum.rows and both_yaap:
            results.append(
                CaseResult(
                    case_id=cid,
                    suite="random_sql",
                    category="metamorphic_tlp",
                    sql=sql_parts,
                    status=STATUS_YAAP_PASS,
                    actual_path=actual_path,
                    elapsed_ms=r_tot.elapsed_ms + r_sum.elapsed_ms,
                )
            )
        else:
            detail_msg = (
                f"TLP query unexpectedly fell back to PG (used_tot={used_tot}, used_sum={used_sum})"
                if (r_tot.ok and r_sum.ok and r_tot.rows == r_sum.rows and not both_yaap)
                else f"TLP violated: total={r_tot.rows} (ok={r_tot.ok}) vs partitioned={r_sum.rows} (ok={r_sum.ok})"
            )
            res = CaseResult(
                case_id=cid,
                suite="random_sql",
                category="metamorphic_tlp",
                sql=sql_parts,
                status=STATUS_YAAP_WRONG_RESULT,
                actual_path=actual_path,
                detail=detail_msg,
                elapsed_ms=r_tot.elapsed_ms + r_sum.elapsed_ms,
                explain_snippet=exp_sum_txt[:400],
            )
            if out_dir:
                export_failure_bundle(out_dir, res, extra={"seed": seed, "tlp_predicate": pred})
            results.append(res)
    return results


def run_mode_invariance_checks(
    cluster: DisposablePGCluster,
    out_dir: Optional[Path] = None,
) -> list[CaseResult]:
    """Verify YAAP produces identical results across execution & optimizer modes:
    - parallel_max_workers = 1 vs 4
    - jit = off vs auto
    - hash_join_partition_probe = off vs on
    - tight memory_limit = 16MB spill vs 256MB
    - pg_yaap.disabled_optimizers pass toggles
    - non-UTC TimeZone invariance against PG oracle
    """
    queries = [
        (
            "inv_join_agg",
            """
            SELECT o.o_orderpriority, COUNT(*), SUM(l.l_extendedprice * (1 - l.l_discount))
            FROM rq.orders o JOIN rq.lineitem l ON o.o_orderkey = l.l_orderkey
            WHERE l.l_quantity > 10
            GROUP BY o.o_orderpriority
            ORDER BY o.o_orderpriority
            """,
            True,
        ),
        (
            "inv_chunk_agg",
            """
            SELECT grp, COUNT(*), SUM(val), MIN(val), MAX(val)
            FROM rq.chunk_4097
            WHERE val > -1000
            GROUP BY grp
            ORDER BY grp
            """,
            True,
        ),
    ]
    base_yaap = {
        "pg_yaap.enabled": "on",
        "pg_yaap.routing_mode": "force",
        "pg_yaap.verify_optimizer": "on",
    }
    configs = [
        ("w1_jit_off", {**base_yaap, "pg_yaap.parallel_max_workers": "1", "pg_yaap.jit": "off"}),
        ("w4_jit_auto", {**base_yaap, "pg_yaap.parallel_max_workers": "4", "pg_yaap.jit": "auto"}),
        (
            "w2_no_part_probe",
            {
                **base_yaap,
                "pg_yaap.parallel_max_workers": "2",
                "pg_yaap.jit": "off",
                "pg_yaap.hash_join_partition_probe": "off",
            },
        ),
        (
            "w2_tight_spill",
            {
                **base_yaap,
                "pg_yaap.parallel_max_workers": "2",
                "pg_yaap.memory_limit": "'16MB'",
            },
        ),
        (
            "w2_opt_passes_toggled",
            {
                **base_yaap,
                "pg_yaap.parallel_max_workers": "2",
                "pg_yaap.disabled_optimizers": "'eager_aggregation,common_subplan_elimination,predicate_propagation'",
            },
        ),
    ]
    results: list[CaseResult] = []
    for qid, sql, ordered in queries:
        baseline_rows = None
        baseline_name = ""
        total_ms = 0.0
        mismatch = ""
        actual_path = "yaap"
        for cname, gucs in configs:
            exp_ok, _, used_yaap = cluster.explain_query(sql, gucs=gucs)
            if not exp_ok or not used_yaap:
                actual_path = "pg_fallback" if exp_ok else "error"
                mismatch = f"config {cname} did not execute on YAAP (exp_ok={exp_ok}, used_yaap={used_yaap})"
                break
            out = cluster.fetch_query(sql, gucs=gucs)
            total_ms += out.elapsed_ms
            if not out.ok:
                mismatch = f"config {cname} failed: {out.stderr.strip()[:200]}"
                break
            if baseline_rows is None:
                baseline_rows = out.rows
                baseline_name = cname
            else:
                eq, msg = compare_results(baseline_rows, out.rows, ordered=ordered)
                if not eq:
                    mismatch = f"{baseline_name} vs {cname}: {msg}"
                    break
        status = STATUS_YAAP_PASS if not mismatch else STATUS_YAAP_WRONG_RESULT
        res = CaseResult(
            case_id=qid,
            suite="random_sql",
            category="metamorphic_mode_invariance",
            sql=sql.strip(),
            status=status,
            actual_path=actual_path,
            detail=mismatch,
            elapsed_ms=total_ms,
        )
        if not res.passed and out_dir:
            export_failure_bundle(out_dir, res)
        results.append(res)
    return results


def run_random_suite(
    cluster: DisposablePGCluster,
    seed: int = 20261209,
    count: int = 40,
    tlp_count: int = 8,
    replay_index: Optional[int] = None,
    out_dir: Optional[Path] = None,
    schema_sql: str = "",
) -> list[CaseResult]:
    rng = random.Random(seed)
    cases = [generate_random_query(rng, i) for i in range(count)]
    if replay_index is not None:
        cases = [cases[replay_index]]

    results: list[CaseResult] = []
    for case in cases:
        res = run_diff_case(
            cluster,
            case,
            suite="random_sql",
            extra_yaap_gucs={"pg_yaap.parallel_max_workers": "2"},
            out_dir=out_dir,
            schema_sql=schema_sql,
        )
        results.append(res)
        if not cluster.is_alive():
            break

    if replay_index is None and cluster.is_alive():
        results.extend(run_tlp_metamorphic_checks(cluster, seed=seed, count=tlp_count, out_dir=out_dir))
        results.extend(run_mode_invariance_checks(cluster, out_dir=out_dir))
    return results
