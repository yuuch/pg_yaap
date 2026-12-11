#!/usr/bin/env python3
"""Regression test suite for pg_yaap force-routing differential correctness audit.

Covers BUG-1 through BUG-11 across optimizer rewrite rules, UTF-8 BPCHAR(1) type
binding/codec, generic prepared statement parameters (LIMIT $1, PERCENTILE_CONT($1),
PERCENTILE_DISC($1)), short-circuit scalar subquery guards, ROWCOMPARE_SUBLINK /
boolean EXPR_SUBLINK top-level filters, parallel_max_workers = 0 execution, and
statement_timeout interrupt cleanup hygiene.
"""

from __future__ import annotations

import argparse
import ctypes
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.release_qualification.common import (
    DisposablePGCluster,
    discover_pg_bin,
    discover_yaap_lib,
)

SCHEMA_SQL = """
CREATE TABLE reg_t1 (
    id INT PRIMARY KEY,
    grp INT,
    val INT,
    c1 CHAR(1),
    vc VARCHAR(16),
    ts TIMESTAMP,
    dt DATE
);

INSERT INTO reg_t1 VALUES
    (1, 10, 100, '中', 'alpha', '2026-05-01 00:00:00', '2026-05-01'),
    (2, 10, 200, 'é', 'beta ', '2026-05-02 12:30:00', '2026-05-02'),
    (3, 20, 300, 'a', 'gamma', '2026-05-03 00:00:00', '2026-05-03'),
    (4, 20, 400, '中', 'delta', '2026-05-04 00:00:00', '2026-05-04'),
    (5, 30, NULL, NULL, NULL, NULL, NULL);

CREATE TABLE reg_t2 (
    id INT,
    fk INT,
    c1 CHAR(1),
    vc VARCHAR(16),
    dt DATE,
    ts TIMESTAMP,
    flag BOOLEAN
);

INSERT INTO reg_t2 VALUES
    (101, 1, '中', 'alpha', '2026-05-01', '2026-05-01 00:00:00', true),
    (102, 1, '中', 'alpha', '2026-05-01', '2026-05-01 08:00:00', false),
    (103, 2, 'é', 'beta',  '2026-05-02', '2026-05-02 00:00:00', true),
    (104, 3, 'z', 'gamma', '2026-05-03', '2026-05-03 00:00:00', false);

CREATE DOMAIN reg_pos_int AS INT;

CREATE TABLE reg_ext (
    id INT PRIMARY KEY,
    i8 BIGINT,
    y FLOAT8,
    x FLOAT8,
    vc VARCHAR(16),
    c4 CHAR(4),
    jb JSONB,
    arr_t TEXT[],
    dom reg_pos_int
);

INSERT INTO reg_ext VALUES
    (1, 20, 2.0, 1.0, 'Alpha', 'ab', '{"k": "v1", "n": 10, "nul": null, "a": [1, 2]}', ARRAY['x', 'y'], 10),
    (2, 18, 4.0, 2.0, 'Beta ', 'cd  ', '{"k": "v2", "n": 20, "a": [3]}', ARRAY['m', NULL, 'n'], 20),
    (3, 5,  5.0, 4.0, 'Gamma', '中', '{"k": null, "n": 3}', ARRAY[]::text[], 30),
    (4, NULL, NULL, 1.0, NULL, NULL, NULL, NULL, NULL);
"""


def assert_diff_equal(cluster: DisposablePGCluster, name: str, sql: str, extra_gucs: str = "", require_yaap: bool = True) -> None:
    pg_sql = f"SET pg_yaap.enabled = off;\n{extra_gucs}\n{sql}"
    yaap_sql = (
        f"SET pg_yaap.enabled = on;\n"
        f"SET pg_yaap.routing_mode = 'force';\n"
        f"{extra_gucs}\n{sql}"
    )
    pg_res = cluster.exec_sql(pg_sql)
    yaap_res = cluster.exec_sql(yaap_sql)

    if pg_res.ok != yaap_res.ok:
        raise AssertionError(
            f"[{name}] status mismatch: PG ok={pg_res.ok} ({pg_res.stderr.strip()}) vs "
            f"YAAP ok={yaap_res.ok} ({yaap_res.stderr.strip()})"
        )
    if not pg_res.ok:
        return
    if pg_res.stdout != yaap_res.stdout:
        raise AssertionError(
            f"[{name}] output mismatch:\n--- PG ---\n{pg_res.stdout}\n--- YAAP ---\n{yaap_res.stdout}"
        )
    if require_yaap and "PREPARE " not in sql.upper():
        exp_sql = (
            f"SET pg_yaap.enabled = on;\n"
            f"SET pg_yaap.routing_mode = 'force';\n"
            f"{extra_gucs}\nEXPLAIN (COSTS OFF) {sql}"
        )
        exp_res = cluster.exec_sql(exp_sql)
        if not exp_res.ok or "Planner: YAAP optimizer" not in exp_res.stdout:
            raise AssertionError(f"[{name}] query did not route to YAAP:\n{exp_res.stdout}\n{exp_res.stderr}")


def verify_interrupt_hygiene(cluster: DisposablePGCluster, pg_bin: Path) -> None:
    """Verify BUG-11: statement_timeout firing during cleanup never leaks 57014 into next query."""
    libpq_path = pg_bin.parent / "lib" / "libpq.5.dylib"
    if not libpq_path.exists():
        libpq_path = pg_bin.parent / "lib" / "libpq.dylib"
    pq = ctypes.CDLL(str(libpq_path))
    pq.PQconnectdb.argtypes = [ctypes.c_char_p]
    pq.PQconnectdb.restype = ctypes.c_void_p
    pq.PQstatus.argtypes = [ctypes.c_void_p]
    pq.PQstatus.restype = ctypes.c_int
    pq.PQexec.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    pq.PQexec.restype = ctypes.c_void_p
    pq.PQresultStatus.argtypes = [ctypes.c_void_p]
    pq.PQresultStatus.restype = ctypes.c_int
    pq.PQresultErrorField.argtypes = [ctypes.c_void_p, ctypes.c_int]
    pq.PQresultErrorField.restype = ctypes.c_char_p
    pq.PQclear.argtypes = [ctypes.c_void_p]
    pq.PQfinish.argtypes = [ctypes.c_void_p]

    conninfo = f"host={cluster.sock_dir} port={cluster.port} dbname=postgres user=postgres".encode()
    conn = pq.PQconnectdb(conninfo)
    assert conn and pq.PQstatus(conn) == 0, "libpq connection failed"
    try:
        r = pq.PQexec(conn, b"SET pg_yaap.enabled = on; SET pg_yaap.routing_mode = 'force';")
        pq.PQclear(r)

        heavy_q = (
            "SELECT COUNT(*) FROM reg_t1 a, reg_t1 b, reg_t1 c, reg_t1 d, reg_t1 e, reg_t1 f "
            "WHERE a.id + b.id + c.id + d.id + e.id + f.id > 0;"
        ).encode()

        for ms in (1, 2, 3, 4, 5, 6, 8, 10):
            for _ in range(3):
                r1 = pq.PQexec(conn, f"BEGIN; SET LOCAL statement_timeout = '{ms}ms';".encode())
                pq.PQclear(r1)
                r2 = pq.PQexec(conn, heavy_q)
                pq.PQclear(r2)
                r3 = pq.PQexec(conn, b"ROLLBACK;")
                st3 = pq.PQresultStatus(r3)
                sqlstate3 = pq.PQresultErrorField(r3, ord("C"))
                pq.PQclear(r3)
                if st3 != 1:  # PGRES_COMMAND_OK
                    raise AssertionError(f"[BUG-11] leaked interrupt into ROLLBACK (sqlstate={sqlstate3})")

                r4 = pq.PQexec(conn, b"SELECT id FROM reg_t1 ORDER BY id;")
                st4 = pq.PQresultStatus(r4)
                sqlstate4 = pq.PQresultErrorField(r4, ord("C"))
                pq.PQclear(r4)
                if st4 != 2:  # PGRES_TUPLES_OK
                    raise AssertionError(f"[BUG-11] leaked interrupt into follow-up SELECT (sqlstate={sqlstate4})")
    finally:
        pq.PQfinish(conn)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pg-bin", default="")
    parser.add_argument("--yaap-lib", default="")
    args = parser.parse_args()

    pg_bin = discover_pg_bin(args.pg_bin or None)
    yaap_lib = discover_yaap_lib(args.yaap_lib or None, repo_root=REPO_ROOT)

    with DisposablePGCluster(
        pg_bin=pg_bin,
        yaap_lib=yaap_lib,
        shared_preload=True,
        extra_pg_opts=[f"-c pg_yaap.bgworker_library_path='{yaap_lib}'"],
    ) as cluster:
        init = cluster.exec_sql(SCHEMA_SQL)
        if not init.ok:
            raise RuntimeError(f"Schema init failed:\n{init.stderr}")

        # BUG-1: Filter must not push below LOGICAL_LIMIT / OFFSET
        assert_diff_equal(
            cluster,
            "BUG-1_limit_filter",
            "SELECT id, val FROM (SELECT id, val FROM reg_t1 ORDER BY id LIMIT 3 OFFSET 1) s "
            "WHERE val > 200 AND EXISTS (SELECT 1 FROM reg_t2 r WHERE r.fk = s.id) ORDER BY id;",
        )

        # BUG-2: Filter must not push below LOGICAL_WINDOW / DISTINCT ON
        assert_diff_equal(
            cluster,
            "BUG-2_window_filter",
            "SELECT id, rn FROM ("
            "  SELECT id, grp, ROW_NUMBER() OVER (PARTITION BY grp ORDER BY id) AS rn FROM reg_t1"
            ") w WHERE id > 1 AND EXISTS (SELECT 1 FROM reg_t2 r WHERE r.fk = w.id) ORDER BY id;",
        )
        assert_diff_equal(
            cluster,
            "BUG-2_distinct_on_filter",
            "SELECT id, grp, val FROM ("
            "  SELECT DISTINCT ON (grp) id, grp, val FROM reg_t1 ORDER BY grp, id"
            ") d WHERE id > 1 ORDER BY grp;",
        )

        # BUG-3: Multi-byte UTF-8 CHAR(1) roundtrip, join, group by, recursive CTE dedup
        assert_diff_equal(
            cluster,
            "BUG-3_utf8_bpchar1",
            "SELECT t1.c1, LENGTH(t1.c1), OCTET_LENGTH(t1.c1), COUNT(t2.id) "
            "FROM reg_t1 t1 LEFT JOIN reg_t2 t2 ON t1.c1 = t2.c1 "
            "GROUP BY t1.c1 ORDER BY t1.c1 NULLS LAST;",
        )
        assert_diff_equal(
            cluster,
            "BUG-3_utf8_bpchar1_recursive_union",
            "WITH RECURSIVE r(c, n) AS ("
            "  SELECT c1, 1 FROM reg_t1 WHERE id IN (1, 2) "
            "  UNION "
            "  SELECT c, n FROM r WHERE n < 1"
            ") SELECT c, OCTET_LENGTH(c) FROM r ORDER BY c;",
        )

        # BUG-4: Generic prepared statement LIMIT $1 / OFFSET $2
        assert_diff_equal(
            cluster,
            "BUG-4_generic_limit_param",
            "PREPARE p_lim(int, int) AS SELECT id, val FROM reg_t1 ORDER BY id LIMIT $1 OFFSET $2;\n"
            "EXECUTE p_lim(3, 1);\n"
            "EXECUTE p_lim(0, 0);\n"
            "EXECUTE p_lim(2, 2);\n"
            "DEALLOCATE p_lim;",
            extra_gucs="SET plan_cache_mode = 'force_generic_plan';",
            require_yaap=False,
        )

        # BUG-5: Cross-type LEFT JOIN constant equivalence pushdown
        assert_diff_equal(
            cluster,
            "BUG-5_cross_type_left_join_const",
            "SELECT t1.id, t2.id FROM reg_t1 t1 "
            "LEFT JOIN reg_t2 t2 ON t1.ts = t2.dt AND t1.ts = TIMESTAMP '2026-05-01 00:00:00' "
            "ORDER BY t1.id, t2.id;",
        )
        assert_diff_equal(
            cluster,
            "BUG-5_cross_type_where_left_join",
            "SELECT t1.id, t2.id FROM reg_t1 t1 "
            "INNER JOIN reg_t2 t2 ON t1.dt = t2.ts "
            "WHERE t1.dt = DATE '2026-05-01' ORDER BY t1.id, t2.id;",
        )

        # BUG-6: Constant-argument aggregates above LEFT JOIN (EagerAggregation)
        assert_diff_equal(
            cluster,
            "BUG-6_eager_agg_const_arg",
            "SELECT t1.grp, SUM(1), COUNT(1), SUM(t2.id) "
            "FROM reg_t1 t1 LEFT JOIN reg_t2 t2 ON t1.id = t2.fk "
            "GROUP BY t1.grp ORDER BY t1.grp;",
        )

        # BUG-7: Generic prepared statement PERCENTILE_CONT($1) & PERCENTILE_DISC($1)
        assert_diff_equal(
            cluster,
            "BUG-7_generic_percentile_param",
            "PREPARE p_pct(float8) AS "
            "SELECT grp, PERCENTILE_CONT($1) WITHIN GROUP (ORDER BY val), "
            "PERCENTILE_DISC($1) WITHIN GROUP (ORDER BY val) "
            "FROM reg_t1 WHERE val IS NOT NULL GROUP BY grp ORDER BY grp;\n"
            "EXECUTE p_pct(0.5);\n"
            "EXECUTE p_pct(0.25);\n"
            "EXECUTE p_pct(0.0);\n"
            "DEALLOCATE p_pct;",
            extra_gucs="SET plan_cache_mode = 'force_generic_plan';",
            require_yaap=False,
        )

        # BUG-8: Short-circuit branch guards for scalar subqueries (CASE, COALESCE, AND/OR, FILTER)
        assert_diff_equal(
            cluster,
            "BUG-8_guarded_scalar_subquery",
            "SELECT t1.id, "
            "  CASE WHEN t1.id = 2 THEN (SELECT r.id FROM reg_t2 r WHERE r.fk = t1.id) ELSE -1 END AS c_val, "
            "  COALESCE(t1.val, (SELECT r.id FROM reg_t2 r WHERE r.fk = 3)) AS coal_val "
            "FROM reg_t1 t1 "
            "WHERE t1.id <> 1 OR (false AND (SELECT r.id FROM reg_t2 r WHERE r.fk = t1.id) > 0) "
            "ORDER BY t1.id;",
        )
        assert_diff_equal(
            cluster,
            "BUG-8_unmasked_multirow_still_errors",
            "SELECT (SELECT r.id FROM reg_t2 r WHERE r.fk = 1) FROM reg_t1;",
            require_yaap=False,
        )

        # BUG-9: pg_yaap.parallel_max_workers = 0 executes serially without XX000
        assert_diff_equal(
            cluster,
            "BUG-9_zero_parallel_workers",
            "SELECT t1.grp, COUNT(*), SUM(t1.val) "
            "FROM reg_t1 t1 LEFT JOIN reg_t2 t2 ON t1.id = t2.fk "
            "GROUP BY t1.grp ORDER BY t1.grp;",
            extra_gucs="SET pg_yaap.parallel_max_workers = 0;",
        )

        # BUG-10: Top-level ROWCOMPARE_SUBLINK & boolean EXPR_SUBLINK in WHERE + expressions
        assert_diff_equal(
            cluster,
            "BUG-10_rowcompare_1col_where_and_expr",
            "SELECT t1.id, "
            "  CASE WHEN ROW(t1.id) < (SELECT r.id FROM reg_t2 r WHERE r.fk = t1.id AND r.id = 103) THEN 'hit' ELSE 'miss' END "
            "FROM reg_t1 t1 "
            "WHERE ROW(t1.id) >= (SELECT r.fk FROM reg_t2 r WHERE r.fk = t1.id AND r.id = 101) "
            "ORDER BY t1.id;",
        )
        assert_diff_equal(
            cluster,
            "BUG-10_rowcompare_multicol_parity",
            "SELECT t1.id FROM reg_t1 t1 "
            "WHERE (t1.id, t1.grp) <= (SELECT r.fk, r.id FROM reg_t2 r WHERE r.fk = t1.id ORDER BY r.id LIMIT 1) "
            "ORDER BY t1.id;",
        )
        assert_diff_equal(
            cluster,
            "BUG-10_boolean_expr_sublink_where",
            "SELECT t1.id FROM reg_t1 t1 "
            "WHERE (SELECT r.flag FROM reg_t2 r WHERE r.fk = t1.id ORDER BY r.id LIMIT 1) "
            "ORDER BY t1.id;",
        )
        assert_diff_equal(
            cluster,
            "BUG-10_not_boolean_expr_sublink_where",
            "SELECT t1.id FROM reg_t1 t1 "
            "WHERE NOT (SELECT r.flag FROM reg_t2 r WHERE r.fk = t1.id ORDER BY r.id LIMIT 1) "
            "ORDER BY t1.id;",
        )

        # BUG-11: statement_timeout during DSM cleanup never leaks QueryCancelPending into next query
        verify_interrupt_hygiene(cluster, pg_bin)

        # Issue 1: Host unconstrained NUMERIC 128-bit bank (factorial(20), large to_number)
        assert_diff_equal(
            cluster,
            "ISSUE-1_host_unconstrained_numeric_128bit",
            "SELECT id, round(factorial(i8), 0), "
            "round(to_number('1234567890123456789012345', '9999999999999999999999999'), 0) "
            "FROM reg_ext WHERE i8 IS NOT NULL ORDER BY id;",
        )

        # 3A: Default arguments & NamedArgExpr (=>) expansion
        assert_diff_equal(
            cluster,
            "EXT-3A_default_and_named_args",
            "SELECT id, make_interval(days => id), make_interval(hours => 2, days => id), "
            "jsonb_set(jb, \'{k}\', \'\"ok\"\'::jsonb), "
            "jsonb_set(target => jb, new_value => '99'::jsonb, path => '{z}', create_if_missing => false), "
            "jsonb_strip_nulls(jb), jsonb_path_exists(jb, '$.k'), "
            "substr(string => vc, start => 1, count => 2) "
            "FROM reg_ext ORDER BY id;",
        )

        # 3B: provariadic = ANYOID functions (concat, concat_ws, format, json[b]_build_*, num_nulls)
        assert_diff_equal(
            cluster,
            "EXT-3B_variadic_any_functions",
            "SELECT id, concat(vc, '-', i8, ':', c4, ':', NULL), concat(VARIADIC arr_t), "
            "concat_ws('|', vc, NULL, c4), format('id=%s vc=%1$I', vc, id), "
            "jsonb_build_object('id', id, 'vc', vc, 'nil', NULL), "
            "jsonb_build_array(id, vc, NULL), "
            "num_nulls(i8, vc, c4, jb, NULL), num_nonnulls(i8, vc, c4, jb, NULL) "
            "FROM reg_ext ORDER BY id;",
        )
        assert_diff_equal(
            cluster,
            "EXT-3B_pg_typeof_remains_pg_fallback",
            "SELECT id, pg_typeof(vc)::text, pg_typeof(dom)::text FROM reg_ext ORDER BY id;",
            require_yaap=False,
        )

        # 3C: All 9 regr_* aggregates (empty, grouped, constant-y r2=1, correlated empty -> 0)
        assert_diff_equal(
            cluster,
            "EXT-3C_regr_aggregates_empty",
            "SELECT regr_count(y, x), regr_sxx(y, x), regr_syy(y, x), regr_sxy(y, x), "
            "regr_avgx(y, x), regr_avgy(y, x), regr_r2(y, x), regr_slope(y, x), regr_intercept(y, x) "
            "FROM reg_ext WHERE false;",
        )
        assert_diff_equal(
            cluster,
            "EXT-3C_regr_aggregates_grouped_and_correlated",
            "SELECT t1.id, "
            "(SELECT regr_count(e.y, e.x) FROM reg_ext e WHERE e.id <= t1.id - 1), "
            "(SELECT regr_slope(e.y, e.x) FROM reg_ext e WHERE e.id <= t1.id) "
            "FROM reg_t1 t1 ORDER BY t1.id;",
        )
        assert_diff_equal(
            cluster,
            "EXT-3C_regr_all_nine_metrics",
            "SELECT regr_count(y, x), regr_sxx(y, x), regr_syy(y, x), regr_sxy(y, x), "
            "regr_avgx(y, x), regr_avgy(y, x), regr_r2(y, x), regr_slope(y, x), regr_intercept(y, x) "
            "FROM reg_ext;",
        )

        # Second-pass review regressions:
        # REVIEW-1: PgFuncBindingPayload zero-padding determinism across GROUP BY / HAVING / ORDER BY
        assert_diff_equal(
            cluster,
            "REVIEW-1_host_payload_padding_group_by_cse",
            "SELECT concat(vc, '_', grp::text), COUNT(*) FROM reg_t1 "
            "GROUP BY concat(vc, '_', grp::text) "
            "HAVING concat(vc, '_', grp::text) <> '' "
            "ORDER BY concat(vc, '_', grp::text);",
        )

        # REVIEW-2: Branch guards on <=1-row subqueries (LIMIT 1, DummyScan, ungrouped agg),
        # ARRAY_SUBLINK, EXISTS dead-branch WHERE, and WindowFunc FILTER
        assert_diff_equal(
            cluster,
            "REVIEW-2_masked_limit1_and_dummy_and_array_sublink",
            "SELECT t1.id, "
            "  CASE WHEN t1.id > 1 THEN (SELECT 100 / (t1.id - 1) FROM reg_t2 r WHERE r.fk = t1.id ORDER BY r.id LIMIT 1) ELSE -1 END AS lim_q, "
            "  CASE WHEN t1.id = 99 THEN (SELECT t1.vc::int) ELSE 7 END AS dummy_q, "
            "  CASE WHEN t1.id > 1 THEN ARRAY(SELECT 100 / (t1.id - 1) FROM reg_t2 r WHERE r.fk = t1.id ORDER BY r.id) ELSE ARRAY[]::int[] END AS arr_q, "
            "  CASE WHEN t1.id > 1 THEN EXISTS (SELECT 1 FROM reg_t2 r WHERE r.fk = t1.id AND 100 / (t1.id - 1) > 0) ELSE false END AS ex_q "
            "FROM reg_t1 t1 ORDER BY t1.id;",
        )
        assert_diff_equal(
            cluster,
            "REVIEW-2_window_filter_masked_subquery",
            "SELECT t1.id, "
            "  SUM((SELECT r.id / (t1.id - 1) FROM reg_t2 r WHERE r.fk = t1.id ORDER BY r.id LIMIT 1)) "
            "    FILTER (WHERE t1.id > 1) OVER (ORDER BY t1.id), "
            "  SUM((SELECT r.id FROM reg_t2 r WHERE r.fk = t1.id)) "
            "    FILTER (WHERE t1.id > 1) OVER (ORDER BY t1.id) "
            "FROM reg_t1 t1 ORDER BY t1.id;",
        )
        assert_diff_equal(
            cluster,
            "REVIEW-5_distinct_sublinks_in_agg_and_proj_no_collision",
            "SELECT t1.grp, "
            "  SUM((SELECT r.id FROM reg_t2 r WHERE r.fk = t1.id ORDER BY r.id LIMIT 1)), "
            "  SUM((SELECT r.fk * 10 FROM reg_t2 r WHERE r.fk = t1.id ORDER BY r.id LIMIT 1)) "
            "FROM reg_t1 t1 GROUP BY t1.grp ORDER BY t1.grp;",
        )

        # REVIEW-3: HAVING-to-WHERE transfer & one-time column-free subquery filters + EXISTS tlist simplify
        assert_diff_equal(
            cluster,
            "REVIEW-3_having_uncorr_subquery_21000",
            "SELECT grp, COUNT(*) FROM reg_t1 GROUP BY grp "
            "HAVING COUNT(*) > 100 AND (SELECT r.id FROM reg_t2 r WHERE r.fk = 1) > 0;",
            require_yaap=False,
        )
        assert_diff_equal(
            cluster,
            "REVIEW-3_having_group_var_and_uncorr_subquery_21000",
            "SELECT grp, COUNT(*) FROM reg_t1 GROUP BY grp "
            "HAVING COUNT(*) > 100 AND grp < (SELECT r.id FROM reg_t2 r WHERE r.fk = 1);",
            require_yaap=False,
        )
        assert_diff_equal(
            cluster,
            "REVIEW-3_having_corr_subquery_short_circuit",
            "SELECT grp, COUNT(*) FROM reg_t1 t GROUP BY grp "
            "HAVING COUNT(*) > 100 AND (SELECT r.id FROM reg_t2 r WHERE r.fk = t.grp / 10) > 0;",
        )
        assert_diff_equal(
            cluster,
            "REVIEW-3_where_onetime_subquery_21000",
            "SELECT id FROM reg_t1 WHERE id > 999 AND (SELECT r.id FROM reg_t2 r WHERE r.fk = 1) > 0;",
            require_yaap=False,
        )
        assert_diff_equal(
            cluster,
            "REVIEW-3_where_const_false_and_onetime_subquery",
            "SELECT id FROM reg_t1 WHERE 1 = 0 AND (SELECT r.id FROM reg_t2 r WHERE r.fk = 1) > 0;",
        )
        assert_diff_equal(
            cluster,
            "REVIEW-3_exists_targetlist_simplified",
            "SELECT id FROM reg_t1 t WHERE EXISTS (SELECT 1 / 0 FROM reg_t2 r WHERE r.fk = t.id LIMIT 1) ORDER BY id;",
        )

        # REVIEW-4: Multi-column ROWCOMPARE_SUBLINK PARAM_SUBLINK 1-based column mapping
        assert_diff_equal(
            cluster,
            "REVIEW-4_multicol_rowcompare_expr_and_where",
            "SELECT t1.id, "
            "  (t1.id = 1) OR ((t1.id, 100 / (t1.id - 1), 'z'::text) <= "
            "    (SELECT r.fk, r.id / (t1.id - 1), 'z'::text FROM reg_t2 r WHERE r.fk = t1.id ORDER BY r.id LIMIT 1)) "
            "FROM reg_t1 t1 ORDER BY t1.id;",
        )

    print("force_routing_diff_regressions: ALL REGRESSIONS & EXTENSIONS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
