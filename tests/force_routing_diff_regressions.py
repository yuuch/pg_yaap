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
            require_yaap=False,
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

    print("force_routing_diff_regressions: ALL 11 BUG REGRESSIONS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
