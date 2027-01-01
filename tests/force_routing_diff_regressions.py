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
import ctypes.util
import os
import shutil
import subprocess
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


def assert_diff_equal(
    cluster: DisposablePGCluster,
    name: str,
    sql: str,
    extra_gucs: str = "",
    require_yaap: bool = True,
    sort_rows: bool = False,
) -> None:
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
    pg_out = sorted(pg_res.stdout.splitlines()) if sort_rows else pg_res.stdout
    yaap_out = sorted(yaap_res.stdout.splitlines()) if sort_rows else yaap_res.stdout
    if pg_out != yaap_out:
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


def assert_yaap_result(
    cluster: DisposablePGCluster,
    name: str,
    sql: str,
    expected_stdout: str,
    extra_gucs: str = "",
) -> None:
    exp_sql = (
        f"SET pg_yaap.enabled = on;\n"
        f"SET pg_yaap.routing_mode = 'force';\n"
        f"{extra_gucs}\nEXPLAIN (COSTS OFF) {sql}"
    )
    exp_res = cluster.exec_sql(exp_sql)
    if not exp_res.ok or "Planner: YAAP optimizer" not in exp_res.stdout:
        raise AssertionError(f"[{name}] query did not route to YAAP:\n{exp_res.stdout}\n{exp_res.stderr}")
    yaap_sql = (
        f"SET pg_yaap.enabled = on;\n"
        f"SET pg_yaap.routing_mode = 'force';\n"
        f"{extra_gucs}\n{sql}"
    )
    yaap_res = cluster.exec_sql(yaap_sql)
    if not yaap_res.ok:
        raise AssertionError(f"[{name}] YAAP unexpectedly failed:\n{yaap_res.stderr}")
    if yaap_res.stdout.strip() != expected_stdout.strip():
        raise AssertionError(
            f"[{name}] YAAP output mismatch:\n--- expected ---\n{expected_stdout}\n--- actual ---\n{yaap_res.stdout}"
        )


def assert_yaap_error(
    cluster: DisposablePGCluster,
    name: str,
    sql: str,
    expected_err_substr: str,
    extra_gucs: str = "",
) -> None:
    exp_sql = (
        f"SET pg_yaap.enabled = on;\n"
        f"SET pg_yaap.routing_mode = 'force';\n"
        f"{extra_gucs}\nEXPLAIN (COSTS OFF) {sql}"
    )
    exp_res = cluster.exec_sql(exp_sql)
    if not exp_res.ok or "Planner: YAAP optimizer" not in exp_res.stdout:
        raise AssertionError(f"[{name}] query did not route to YAAP:\n{exp_res.stdout}\n{exp_res.stderr}")
    yaap_sql = (
        f"SET pg_yaap.enabled = on;\n"
        f"SET pg_yaap.routing_mode = 'force';\n"
        f"{extra_gucs}\n{sql}"
    )
    yaap_res = cluster.exec_sql(yaap_sql)
    if yaap_res.ok or expected_err_substr.lower() not in yaap_res.stderr.lower():
        raise AssertionError(
            f"[{name}] expected YAAP error containing {expected_err_substr!r}, "
            f"got ok={yaap_res.ok} stdout={yaap_res.stdout!r} stderr={yaap_res.stderr!r}"
        )


def _load_libpq(pg_bin: Path) -> ctypes.CDLL:
    """Locate and load libpq across macOS (.dylib) and Linux multi-arch (.so.5/.so)."""
    search_dirs: list[Path] = []
    pg_cfg = pg_bin / "pg_config"
    if pg_cfg.is_file() and os.access(pg_cfg, os.X_OK):
        try:
            libdir = subprocess.check_output([str(pg_cfg), "--libdir"], text=True).strip()
            if libdir:
                search_dirs.append(Path(libdir))
        except Exception:
            pass
    search_dirs.append(pg_bin.parent / "lib")

    lib_names = ("libpq.5.dylib", "libpq.dylib", "libpq.so.5", "libpq.so")
    for d in search_dirs:
        for name in lib_names:
            cand = d / name
            if cand.exists():
                return ctypes.CDLL(str(cand))

    found = ctypes.util.find_library("pq")
    if found:
        return ctypes.CDLL(found)

    for name in lib_names:
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    raise RuntimeError(f"Could not locate libpq shared library for pg_bin={pg_bin}")


def verify_interrupt_hygiene(cluster: DisposablePGCluster, pg_bin: Path) -> None:
    """Verify BUG-11: statement_timeout firing during cleanup never leaks 57014 into next query."""
    pq = _load_libpq(pg_bin)
    pq.PQconnectdb.argtypes = [ctypes.c_char_p]
    pq.PQconnectdb.restype = ctypes.c_void_p
    pq.PQstatus.argtypes = [ctypes.c_void_p]
    pq.PQstatus.restype = ctypes.c_int
    pq.PQtransactionStatus.argtypes = [ctypes.c_void_p]
    pq.PQtransactionStatus.restype = ctypes.c_int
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

        # 1. Sweep across completion/cleanup boundaries on both fast Linux fork()
        #    runners (~1-5ms) and macOS posix_spawn() hosts (~7-15ms) using an
        #    implicit transaction block (`SET LOCAL statement_timeout = ...; SELECT ...`)
        #    so statement_timeout applies strictly to the YAAP query and is always
        #    disarmed and reset to 0 before the next command regardless of whether
        #    the query timed out or completed just under the deadline.
        boundary_queries = (
            "SELECT COUNT(*) FROM reg_t1 a, reg_t1 b, reg_t1 c, reg_t1 d, reg_t1 e, reg_t1 f "
            "WHERE a.id + b.id + c.id + d.id + e.id + f.id > 0;",
            "SELECT COUNT(*) FROM reg_t1 a, reg_t1 b, reg_t1 c, reg_t1 d, reg_t1 e, reg_t1 f, reg_t1 g "
            "WHERE a.id + b.id + c.id + d.id + e.id + f.id + g.id > 0;",
        )
        for q_sql in boundary_queries:
            for ms in (1, 2, 3, 4, 5, 6, 8, 10):
                for _ in range(2):
                    rq = pq.PQexec(
                        conn,
                        f"SET LOCAL statement_timeout = '{ms}ms'; {q_sql}".encode(),
                    )
                    pq.PQclear(rq)

                    rf = pq.PQexec(conn, b"SELECT id FROM reg_t1 ORDER BY id;")
                    stf = pq.PQresultStatus(rf)
                    sqlstatef = pq.PQresultErrorField(rf, ord("C"))
                    pq.PQclear(rf)
                    if stf != 2:  # PGRES_TUPLES_OK
                        raise AssertionError(
                            f"[BUG-11] leaked interrupt into follow-up SELECT (sqlstate={sqlstatef})"
                        )

        # 2. Explicit BEGIN -> timed-out YAAP query (PQTRANS_INERROR, where PG
        #    has already reverted SET LOCAL statement_timeout to 0) -> ROLLBACK -> SELECT.
        #    Use a 10-way cross product (5^10 = 9,765,625 rows) so 1-3ms timeouts
        #    deterministically abort the query instead of leaving an active 1ms
        #    SET LOCAL statement_timeout armed on ROLLBACK itself.
        long_q = (
            "SELECT COUNT(*) FROM reg_t1 a, reg_t1 b, reg_t1 c, reg_t1 d, reg_t1 e, "
            "reg_t1 f, reg_t1 g, reg_t1 h, reg_t1 i, reg_t1 j "
            "WHERE a.id + b.id + c.id + d.id + e.id + f.id + g.id + h.id + i.id + j.id > 0;"
        ).encode()

        saw_aborted_tx = 0
        for ms in (1, 2, 3):
            for _ in range(3):
                r1 = pq.PQexec(conn, f"BEGIN; SET LOCAL statement_timeout = '{ms}ms';".encode())
                pq.PQclear(r1)
                r2 = pq.PQexec(conn, long_q)
                pq.PQclear(r2)
                tx_state = pq.PQtransactionStatus(conn)  # 3 == PQTRANS_INERROR
                if tx_state == 3:
                    saw_aborted_tx += 1
                r3 = pq.PQexec(conn, b"ROLLBACK;")
                st3 = pq.PQresultStatus(r3)
                sqlstate3 = pq.PQresultErrorField(r3, ord("C"))
                pq.PQclear(r3)
                if tx_state == 3 and st3 != 1:  # PGRES_COMMAND_OK
                    raise AssertionError(f"[BUG-11] leaked interrupt into ROLLBACK (sqlstate={sqlstate3})")
                elif st3 != 1:
                    # Defensive recovery if a host completed 5^10 rows under 3ms and ROLLBACK hit the active SET LOCAL timer.
                    pq.PQclear(pq.PQexec(conn, b"ROLLBACK;"))

                r4 = pq.PQexec(conn, b"SELECT id FROM reg_t1 ORDER BY id;")
                st4 = pq.PQresultStatus(r4)
                sqlstate4 = pq.PQresultErrorField(r4, ord("C"))
                pq.PQclear(r4)
                if st4 != 2:  # PGRES_TUPLES_OK
                    raise AssertionError(f"[BUG-11] leaked interrupt into follow-up SELECT (sqlstate={sqlstate4})")
        if saw_aborted_tx == 0:
            raise AssertionError("[BUG-11] long_q never triggered statement_timeout abort")
    finally:
        pq.PQfinish(conn)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pg-bin", default="")
    parser.add_argument("--yaap-lib", default="")
    args = parser.parse_args()

    explicit_pg_bin = args.pg_bin or os.environ.get("PG_BIN") or None
    if explicit_pg_bin is None and os.environ.get("PSQL"):
        psql_env = os.environ["PSQL"]
        psql_path = Path(psql_env)
        if psql_path.is_file():
            explicit_pg_bin = str(psql_path.resolve().parent)
        else:
            which_psql = shutil.which(psql_env)
            if which_psql:
                explicit_pg_bin = str(Path(which_psql).resolve().parent)

    explicit_yaap_lib = (
        args.yaap_lib
        or os.environ.get("PG_YAAP_LIB")
        or os.environ.get("YAAP_LIBRARY")
        or None
    )

    pg_bin = discover_pg_bin(explicit_pg_bin)
    yaap_lib = discover_yaap_lib(explicit_yaap_lib, repo_root=REPO_ROOT)

    with DisposablePGCluster(
        pg_bin=pg_bin,
        yaap_lib=yaap_lib,
        shared_preload=True,
    ) as cluster:
        init = cluster.exec_sql(SCHEMA_SQL)
        if not init.ok:
            raise RuntimeError(f"Schema init failed:\n{init.stderr}")
        ver_res = cluster.exec_sql("SHOW server_version_num;")
        if not ver_res.ok:
            raise RuntimeError(f"SHOW server_version_num failed:\n{ver_res.stderr}")
        server_version_num = int(ver_res.stdout.strip())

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
        # (TIMESTAMP = DATE intentionally uses host comparison to avoid out-of-range
        #  DATE->TIMESTAMP overflow, so outer join falls back cleanly while INNER JOIN
        #  and native BIGINT = INT LEFT JOIN execute in YAAP.)
        assert_diff_equal(
            cluster,
            "BUG-5_cross_type_left_join_const",
            "SELECT t1.id, t2.id FROM reg_t1 t1 "
            "LEFT JOIN reg_t2 t2 ON t1.ts = t2.dt AND t1.ts = TIMESTAMP '2026-05-01 00:00:00' "
            "ORDER BY t1.id, t2.id;",
            require_yaap=False,
        )
        assert_diff_equal(
            cluster,
            "BUG-5_cross_type_int8_int4_left_join_const",
            "SELECT e.id, t2.id FROM reg_ext e "
            "LEFT JOIN reg_t2 t2 ON e.i8 = t2.id AND e.i8 = 20 "
            "ORDER BY e.id, t2.id;",
            require_yaap=True,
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

        # Issue 1: Host unconstrained NUMERIC 128-bit bank (large to_number under bounded mode); factorial intentionally falls back (PR #79)
        assert_diff_equal(
            cluster,
            "ISSUE-1_host_unconstrained_numeric_128bit",
            "SELECT id, round(to_number('1234567890123456789012345', '9999999999999999999999999'), 0) "
            "FROM reg_ext WHERE i8 IS NOT NULL ORDER BY id;",
            extra_gucs="SET pg_yaap.numeric_mode = 'bounded';",
        )
        assert_diff_equal(
            cluster,
            "ISSUE-1_host_unconstrained_numeric_factorial_fallback",
            "SELECT id, round(factorial(i8), 0) "
            "FROM reg_ext WHERE i8 IS NOT NULL ORDER BY id;",
            require_yaap=False,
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

        # REVIEW-3: Uncorrelated JOIN_SINGLE builds eagerly without probe-side empty-gate
        # spooling (matching DuckDB relational decorrelation), while correlated HAVING
        # subqueries still short-circuit on 0 matching outer groups.
        assert_yaap_error(
            cluster,
            "REVIEW-3_having_uncorr_subquery_21000",
            "SELECT grp, COUNT(*) FROM reg_t1 GROUP BY grp "
            "HAVING COUNT(*) > 100 AND (SELECT r.id FROM reg_t2 r WHERE r.fk = 1) > 0;",
            "more than one row returned by a subquery",
        )
        assert_yaap_error(
            cluster,
            "REVIEW-3_having_group_var_and_uncorr_subquery_21000",
            "SELECT grp, COUNT(*) FROM reg_t1 GROUP BY grp "
            "HAVING COUNT(*) > 100 AND grp < (SELECT r.id FROM reg_t2 r WHERE r.fk = 1);",
            "more than one row returned by a subquery",
        )
        assert_diff_equal(
            cluster,
            "REVIEW-3_having_corr_subquery_short_circuit",
            "SELECT grp, COUNT(*) FROM reg_t1 t GROUP BY grp "
            "HAVING COUNT(*) > 100 AND (SELECT r.id FROM reg_t2 r WHERE r.fk = t.grp / 10) > 0;",
        )
        # Without retired OnetimeGateExtraction dummy-scan pullup (PR #348 / Invariant #8),
        # 0-row outer scan short-circuits HASH_JOIN [type=SINGLE] cleanly to 0 rows, while
        # a non-empty outer scan probes HASH_JOIN [type=SINGLE] and raises 21000.
        assert_yaap_result(
            cluster,
            "REVIEW-3_where_onetime_subquery_0row_outer_short_circuits",
            "SELECT id FROM reg_t1 WHERE id > 999 AND (SELECT r.id FROM reg_t2 r WHERE r.fk = 1) > 0;",
            "",
        )
        assert_diff_equal(
            cluster,
            "REVIEW-3_where_onetime_subquery_nonempty_outer_21000",
            "SELECT id FROM reg_t1 WHERE id > 0 AND (SELECT r.id FROM reg_t2 r WHERE r.fk = 1) > 0;",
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

        # Third-pass review setup table (float4/float8 precision & overflow, decimal LAG coercion, join branch guards)
        r3_init = cluster.exec_sql("""
            CREATE TABLE reg_r3 (
                id INT PRIMARY KEY,
                grp INT,
                i4 INT,
                f4 FLOAT4,
                f8 FLOAT8,
                f4_prec FLOAT4,
                f8_inf FLOAT8,
                yc FLOAT8,
                n3 NUMERIC(12, 3),
                n1_1 NUMERIC(10, 1),
                zero INT
            );
            INSERT INTO reg_r3 VALUES
                (1, 1, 100, 3e38::float4,  1e308::float8, 16777216::float4, 'Infinity'::float8,  1e200::float8, 10.125, 99.5, 0),
                (2, 1, 200, 3e38::float4,  1e308::float8, 1::float4,        1.0::float8,        -1e200::float8, 20.250, 88.5, 0),
                (3, 2,  -5, -3e38::float4, -1e308::float8, 1::float4,       2.0::float8,         0.0::float8,   30.375, 77.5, 0);
        """)
        if not r3_init.ok:
            raise RuntimeError(f"reg_r3 init failed:\n{r3_init.stderr}")

        def assert_yaap_overflow(name: str, sql: str) -> None:
            exp_res = cluster.exec_sql(
                "SET pg_yaap.enabled = on;\nSET pg_yaap.routing_mode = 'force';\nEXPLAIN (COSTS OFF) " + sql
            )
            if not exp_res.ok or "Planner: YAAP optimizer" not in exp_res.stdout:
                raise AssertionError(f"[{name}] overflow query did not route to YAAP:\n{exp_res.stdout}\n{exp_res.stderr}")
            pg_res = cluster.exec_sql("SET pg_yaap.enabled = off;\n" + sql)
            yaap_res = cluster.exec_sql("SET pg_yaap.enabled = on;\nSET pg_yaap.routing_mode = 'force';\n" + sql)
            if pg_res.ok or yaap_res.ok:
                raise AssertionError(
                    f"[{name}] expected overflow error in both PG and YAAP, got PG ok={pg_res.ok}, YAAP ok={yaap_res.ok} ({yaap_res.stdout})"
                )
            if "value out of range: overflow" not in yaap_res.stderr:
                raise AssertionError(f"[{name}] unexpected YAAP overflow message:\n{yaap_res.stderr}")

        # R3-BUG-1: InjectSubqueryBranchGuard on OUTER/SEMI/ANTI/FULL joins & throwing ON conditions
        assert_diff_equal(
            cluster,
            "R3-1_guard_left_join_rhs_throw",
            "SELECT id, CASE WHEN i4 < -100 THEN ("
            "  SELECT b.z FROM reg_r3 a LEFT JOIN (SELECT id, 100 / zero AS z FROM reg_r3) b ON a.id = b.id "
            "  WHERE a.id = t.id LIMIT 1"
            ") ELSE -1 END FROM reg_r3 t ORDER BY id;",
            require_yaap=False,
        )
        assert_diff_equal(
            cluster,
            "R3-1_guard_left_join_uncorr_dead_branch",
            "SELECT id, CASE WHEN 1 = 0 THEN ("
            "  SELECT b.z FROM reg_r3 a LEFT JOIN (SELECT id, 100 / zero AS z FROM reg_r3) b ON a.id = b.id "
            "  WHERE a.id = t.id LIMIT 1"
            ") ELSE -1 END FROM reg_r3 t ORDER BY id;",
        )
        assert_diff_equal(
            cluster,
            "R3-1_guard_right_join_lhs_throw",
            "SELECT id, CASE WHEN i4 < -100 THEN ("
            "  SELECT a.z FROM (SELECT id, 100 / zero AS z FROM reg_r3) a RIGHT JOIN reg_r3 b ON a.id = b.id "
            "  WHERE b.id = t.id LIMIT 1"
            ") ELSE -1 END FROM reg_r3 t ORDER BY id;",
            require_yaap=False,
        )
        assert_diff_equal(
            cluster,
            "R3-1_guard_left_join_on_cond_throw",
            "SELECT id, CASE WHEN i4 < -100 THEN ("
            "  SELECT a.id FROM reg_r3 a LEFT JOIN reg_r3 b ON a.id = b.id AND (100 / b.zero) > 0 "
            "  WHERE a.id = t.id LIMIT 1"
            ") ELSE -1 END FROM reg_r3 t ORDER BY id;",
            require_yaap=False,
        )
        assert_diff_equal(
            cluster,
            "R3-1_guard_semi_anti_join_rhs_throw",
            "SELECT id, "
            "  CASE WHEN i4 < -100 THEN ("
            "    SELECT a.id FROM reg_r3 a WHERE a.id = t.id "
            "      AND EXISTS (SELECT 1 FROM reg_r3 b WHERE b.id = a.id AND 100 / b.zero > 0) LIMIT 1"
            "  ) ELSE -1 END, "
            "  CASE WHEN i4 < -100 THEN ("
            "    SELECT a.id FROM reg_r3 a WHERE a.id = t.id "
            "      AND NOT EXISTS (SELECT 1 FROM reg_r3 b WHERE b.id = a.id AND 100 / b.zero > 0) LIMIT 1"
            "  ) ELSE -2 END "
            "FROM reg_r3 t ORDER BY id;",
        )

        # R3-BUG-2: Floating-point aggregate overflow parity (float.c / pg_aggregate.dat)
        assert_yaap_overflow("R3-2_agg_sum_f8_ovf", "SELECT SUM(f8) FROM reg_r3 WHERE id <= 2;")
        assert_yaap_overflow("R3-2_agg_sum_f4_ovf", "SELECT SUM(f4) FROM reg_r3 WHERE id <= 2;")
        assert_yaap_overflow("R3-2_agg_sum_f4_ovf_cancel", "SELECT SUM(f4) FROM reg_r3;")
        assert_yaap_overflow("R3-2_agg_avg_f8_ovf", "SELECT AVG(f8) FROM reg_r3 WHERE id <= 2;")
        assert_yaap_overflow("R3-2_agg_avg_f8_sxx_ovf", "SELECT AVG(yc) FROM reg_r3 WHERE id <= 2;")
        assert_yaap_overflow("R3-2_agg_stddev_f8_ovf", "SELECT STDDEV_SAMP(f8) FROM reg_r3 WHERE id <= 2;")
        assert_yaap_overflow("R3-2_agg_covar_pop_ovf", "SELECT COVAR_POP(f8, f8) FROM reg_r3 WHERE id <= 2;")
        assert_yaap_overflow("R3-2_agg_regr_syy_ovf", "SELECT regr_syy(f8, id::float8) FROM reg_r3 WHERE id <= 2;")
        assert_yaap_overflow("R3-2_agg_regr_avgx_when_y_ovf", "SELECT regr_avgx(f8, id::float8) FROM reg_r3 WHERE id <= 2;")
        assert_yaap_overflow("R3-2_agg_having_after_ovf", "SELECT grp, SUM(f8) FROM reg_r3 WHERE id <= 2 GROUP BY grp HAVING COUNT(*) > 99;")
        assert_diff_equal(
            cluster,
            "R3-2_agg_regr_count_and_var_f4_no_ovf",
            "SELECT regr_count(f8, id::float8), VAR_POP(f4) FROM reg_r3 WHERE id <= 2;",
        )

        # R3-BUG-3: Window SUM(float4) single-precision accumulation & Window SUM/AVG overflow
        assert_diff_equal(
            cluster,
            "R3-3_win_sum_f4_single_precision",
            "SELECT id, "
            "  SUM(f4_prec) OVER (ORDER BY id), "
            "  SUM(f4_prec) OVER (ORDER BY id ROWS BETWEEN 2 PRECEDING AND CURRENT ROW), "
            "  SUM(f8_inf) OVER (ORDER BY id), "
            "  AVG(f8_inf) OVER (ORDER BY id), "
            "  AVG(f4) OVER (ORDER BY id) "
            "FROM reg_r3 WHERE id <= 3 ORDER BY id;",
        )
        assert_yaap_overflow("R3-3_win_sum_f4_ovf", "SELECT id, SUM(f4) OVER (ORDER BY id) FROM reg_r3 WHERE id <= 2 ORDER BY id;")
        assert_yaap_overflow("R3-3_win_sum_f4_ovf_cancel", "SELECT SUM(f4) OVER () FROM reg_r3;")
        assert_yaap_overflow("R3-3_win_sum_f8_ovf", "SELECT id, SUM(f8) OVER (ORDER BY id) FROM reg_r3 WHERE id <= 2 ORDER BY id;")
        assert_yaap_overflow("R3-3_win_sum_f8_sliding_ovf", "SELECT id, SUM(f8) OVER (ORDER BY id ROWS BETWEEN 1 PRECEDING AND CURRENT ROW) FROM reg_r3 ORDER BY id;")
        assert_yaap_overflow("R3-3_win_avg_f8_ovf", "SELECT id, AVG(f8) OVER (ORDER BY id) FROM reg_r3 WHERE id <= 2 ORDER BY id;")
        assert_yaap_overflow("R3-3_win_avg_f8_sxx_ovf", "SELECT id, AVG(yc) OVER (ORDER BY id) FROM reg_r3 WHERE id <= 2 ORDER BY id;")

        # R3-BUG-4: Window LAG/LEAD CoerceLagLeadArgs before raw_arg_keys with scalar subquery default
        assert_diff_equal(
            cluster,
            "R3-4_win_lag_decimal_scale_coerced_subquery",
            "SELECT id, "
            "  ROUND(LAG(n3, 1, (SELECT s.n1_1 FROM reg_r3 s WHERE s.id = t.id)) OVER (ORDER BY id), 1), "
            "  LAG(n3, 1, 0.000::numeric(12, 3)) OVER (ORDER BY id) "
            "FROM reg_r3 t ORDER BY id;",
        )

        # R3-BUG-5: Multi-level outer correlation inside HAVING SubLink
        assert_diff_equal(
            cluster,
            "R3-5_having_multilevel_outer_var_sublink",
            "SELECT t.id, ("
            "  SELECT COUNT(*) FROM reg_r3 s GROUP BY s.grp HAVING (SELECT t.i4) > 0 ORDER BY 1 LIMIT 1"
            ") FROM reg_r3 t ORDER BY t.id;",
            require_yaap=False,
        )

        # R3-BUG-6: Alignment-safe 1B packed varlena NUMERIC64 / NUMERIC128 deformer (short, long & special headers)
        r3_ubsan_init = cluster.exec_sql("""
            CREATE TABLE reg_r3_num_align (
                id INT PRIMARY KEY,
                pad1 CHAR(1),
                n64 NUMERIC(12, 3),
                pad2 CHAR(2),
                n128 NUMERIC(30, 4)
            );
            INSERT INTO reg_r3_num_align VALUES
                (1, 'a', 123.456, 'xy', 12345678901234567890.1234),
                (2, 'b', -0.005,  'zw', -9876543210987654321.4321),
                (3, 'c', 0.000,   'pq', 0.0000);
        """)
        if not r3_ubsan_init.ok:
            raise RuntimeError(f"reg_r3_num_align init failed:\n{r3_ubsan_init.stderr}")
        assert_diff_equal(
            cluster,
            "R3-6_unaligned_1b_varlena_numeric64_numeric128_deform",
            "SELECT id, n64, n128, SUM(n64) OVER (ORDER BY id), SUM(n128) OVER (ORDER BY id) "
            "FROM reg_r3_num_align ORDER BY id;",
        )

        # ------------------------------------------------------------------
        # Fourth-pass post-sync regressions (00e308e..bc4fe53: Unified Sort,
        # ExecStreamingWindow, Sliding-Window Accelerators, RangeJoin, PHJ)
        # ------------------------------------------------------------------
        r4_init = cluster.exec_sql("""
            CREATE TABLE reg_r4_win (
                id INT PRIMARY KEY,
                grp INT,
                f4_prec FLOAT4,
                f8_false_pos FLOAT8,
                f8_false_neg FLOAT8,
                f8_prec FLOAT8,
                f8_zero FLOAT8,
                iv INTERVAL,
                bp BPCHAR
            );
            INSERT INTO reg_r4_win
            SELECT
                g,
                1,
                CASE WHEN g = 1 THEN 16777216::float4 ELSE 1::float4 END,
                CASE WHEN g = 1 THEN 0.0::float8 WHEN g = 2 THEN -1e308::float8 WHEN g = 3 THEN 1e308::float8 WHEN g = 4 THEN 1e308::float8 ELSE 1.0::float8 END,
                CASE WHEN g = 1 THEN 0.0::float8 WHEN g = 2 THEN 1e308::float8 WHEN g = 3 THEN 1e308::float8 WHEN g = 4 THEN -1e308::float8 ELSE 1.0::float8 END,
                CASE WHEN g = 1 THEN 1e16::float8 WHEN g = 72 THEN -1e16::float8 ELSE 1.0::float8 END,
                CASE WHEN g % 2 = 1 THEN -0.0::float8 ELSE 0.0::float8 END,
                CASE WHEN g % 2 = 1 THEN INTERVAL '1 mon' ELSE INTERVAL '30 days' END,
                CASE WHEN g % 2 = 1 THEN 'a '::bpchar ELSE 'a   '::bpchar END
            FROM generate_series(1, 72) AS g;
            ANALYZE reg_r4_win;
        """)
        if not r4_init.ok:
            raise RuntimeError(f"reg_r4_win init failed:\n{r4_init.stderr}")

        # R4-BUG-1: ExecStreamingWindow (ROWS UNBOUNDED PRECEDING) float4 single-precision & float4/float8 SUM/AVG overflow
        assert_diff_equal(
            cluster,
            "R4-1_stream_win_sum_f4_single_precision",
            "SELECT id, SUM(f4_prec) OVER (ORDER BY id ROWS UNBOUNDED PRECEDING) "
            "FROM reg_r4_win WHERE id <= 30 ORDER BY id;",
        )
        assert_yaap_overflow(
            "R4-1_stream_win_sum_f4_ovf",
            "SELECT id, SUM(f4) OVER (ORDER BY id ROWS UNBOUNDED PRECEDING) FROM reg_r3 ORDER BY id;",
        )
        assert_yaap_overflow(
            "R4-1_stream_win_sum_f8_ovf",
            "SELECT id, SUM(f8) OVER (ORDER BY id ROWS UNBOUNDED PRECEDING) FROM reg_r3 ORDER BY id;",
        )
        assert_yaap_overflow(
            "R4-1_stream_win_avg_f8_ovf",
            "SELECT id, AVG(f8) OVER (ORDER BY id ROWS UNBOUNDED PRECEDING) FROM reg_r3 WHERE id <= 2 ORDER BY id;",
        )
        assert_yaap_overflow(
            "R4-1_stream_win_avg_f8_yc_sxx_ovf",
            "SELECT id, AVG(yc) OVER (ORDER BY id ROWS UNBOUNDED PRECEDING) FROM reg_r3 WHERE id <= 2 ORDER BY id;",
        )

        # R4-BUG-2: Sliding float frames (>= 64 rows) must evaluate sequentially left-to-right (no pairwise segment-tree drift/overflow mismatch)
        assert_diff_equal(
            cluster,
            "R4-2_slide_win_sum_f4_single_precision_ge64",
            "SELECT id, SUM(f4_prec) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN 66 PRECEDING AND CURRENT ROW) "
            "FROM reg_r4_win ORDER BY id;",
        )
        assert_diff_equal(
            cluster,
            "R4-2_slide_win_sum_f8_no_spurious_overflow_ge64",
            "SELECT id, SUM(f8_false_pos) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN 72 PRECEDING AND CURRENT ROW) "
            "FROM reg_r4_win ORDER BY id;",
        )
        assert_diff_equal(
            cluster,
            "R4-2_slide_win_sum_f8_1e16_cancel_precision_ge64",
            "SELECT id, SUM(f8_prec) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN CURRENT ROW AND 72 FOLLOWING) "
            "FROM reg_r4_win ORDER BY id;",
        )
        assert_yaap_overflow(
            "R4-2_slide_win_sum_f8_true_seq_overflow_ge64",
            "SELECT id, SUM(f8_false_neg) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN CURRENT ROW AND 72 FOLLOWING) "
            "FROM reg_r4_win ORDER BY id;",
        )

        # R4-BUG-3: Window MIN/MAX tie-breaking parity across deque, EXCLUDE segtree, prefix Fast Path 2, and ExecStreamingWindow
        assert_diff_equal(
            cluster,
            "R4-3_win_minmax_ties_deque",
            "SELECT id, (MIN(iv) OVER w)::text, (MAX(iv) OVER w)::text, "
            "  octet_length(MIN(bp) OVER w), octet_length(MAX(bp) OVER w), "
            "  (MIN(f8_zero) OVER w)::text, (MAX(f8_zero) OVER w)::text "
            "FROM reg_r4_win "
            "WINDOW w AS (ORDER BY id ROWS BETWEEN 3 PRECEDING AND CURRENT ROW) "
            "ORDER BY id;",
        )
        assert_diff_equal(
            cluster,
            "R4-3_win_minmax_ties_exclude_segtree",
            "SELECT id, (MIN(iv) OVER w)::text, (MAX(iv) OVER w)::text, "
            "  octet_length(MIN(bp) OVER w), octet_length(MAX(bp) OVER w), "
            "  (MIN(f8_zero) OVER w)::text, (MAX(f8_zero) OVER w)::text "
            "FROM reg_r4_win "
            "WINDOW w AS (ORDER BY id ROWS BETWEEN 3 PRECEDING AND 2 FOLLOWING EXCLUDE CURRENT ROW) "
            "ORDER BY id;",
        )
        assert_diff_equal(
            cluster,
            "R4-3_win_minmax_ties_partition_prefix",
            "SELECT id, (MIN(iv) OVER w)::text, (MAX(iv) OVER w)::text, "
            "  octet_length(MIN(bp) OVER w), octet_length(MAX(bp) OVER w), "
            "  (MIN(f8_zero) OVER w)::text, (MAX(f8_zero) OVER w)::text "
            "FROM reg_r4_win "
            "WINDOW w AS (PARTITION BY grp ORDER BY id ROWS UNBOUNDED PRECEDING) "
            "ORDER BY id;",
        )
        assert_diff_equal(
            cluster,
            "R4-3_win_minmax_ties_streaming_window",
            "SELECT id, (MIN(iv) OVER w)::text, (MAX(iv) OVER w)::text, "
            "  octet_length(MIN(bp) OVER w), octet_length(MAX(bp) OVER w), "
            "  (MIN(f8_zero) OVER w)::text, (MAX(f8_zero) OVER w)::text "
            "FROM reg_r4_win "
            "WINDOW w AS (ORDER BY id ROWS UNBOUNDED PRECEDING) "
            "ORDER BY id;",
        )

        # ------------------------------------------------------------------
        # Fifth-pass regressions: q14b constant ORDER BY / DISTINCT,
        # DATE <-> const TIMESTAMP folding, const NUMERIC arithmetic,
        # and UTF-8 BPCHAR(1) direct short-string HashAggregate fast paths
        # ------------------------------------------------------------------
        r5_init = cluster.exec_sql("""
            CREATE TABLE reg_r5_perf (
                id INT PRIMARY KEY,
                flag1 CHAR(1),
                status1 CHAR(1),
                bp4 CHAR(4),
                disc NUMERIC(15, 2),
                qty NUMERIC(15, 2),
                dt DATE
            );
            INSERT INTO reg_r5_perf
            SELECT
                g,
                CASE
                    WHEN g <= 2500 THEN 'A'
                    WHEN g <= 2600 THEN ' '
                    WHEN g = 2601 THEN ''
                    WHEN g = 2602 THEN NULL
                    WHEN g <= 2800 THEN CHR(33 + ((g - 2603) % 80))
                    WHEN g <= 2900 THEN '中'
                    ELSE 'é'
                END,
                CASE
                    WHEN g % 3 = 0 THEN 'F'
                    WHEN g % 3 = 1 THEN 'O'
                    ELSE NULL
                END,
                CASE WHEN g % 2 = 0 THEN 'X   ' ELSE 'Y' END,
                (0.04 + (g % 5) * 0.01)::numeric(15, 2),
                (g % 50 + 1)::numeric(15, 2),
                CASE
                    WHEN g = 1 THEN '-infinity'::date
                    WHEN g = 2 THEN 'infinity'::date
                    WHEN g = 3 THEN '300000-01-01'::date
                    WHEN g = 4 THEN NULL
                    ELSE (DATE '1998-08-31' + (g % 7))
                END
            FROM generate_series(1, 3000) AS g;
            ANALYZE reg_r5_perf;
        """)
        if not r5_init.ok:
            raise RuntimeError(f"reg_r5_perf init failed:\n{r5_init.stderr}")

        # q14b shape: constant ORDER BY key stripped, query routes to YAAP
        assert_diff_equal(
            cluster,
            "R5-1_q14b_const_orderby_limit",
            "SELECT channel, status1, SUM(qty) "
            "FROM (SELECT 'store'::text AS channel, status1, qty FROM reg_r5_perf) s "
            "GROUP BY channel, status1 "
            "ORDER BY channel, status1 NULLS LAST LIMIT 2;",
        )
        assert_diff_equal(
            cluster,
            "R5-1_all_const_orderby_elided",
            "SELECT COUNT(*), MIN(status1), MAX(status1) "
            "FROM (SELECT 'store'::text AS channel, status1 FROM reg_r5_perf ORDER BY channel LIMIT 5000) s;",
        )
        assert_diff_equal(
            cluster,
            "R5-1_all_const_orderby_with_ties",
            "SELECT COUNT(*), MIN(id), MAX(id) "
            "FROM (SELECT 'store'::text AS channel, id FROM reg_r5_perf WHERE id <= 5 ORDER BY channel FETCH FIRST 2 ROWS WITH TIES) s;",
        )
        assert_diff_equal(
            cluster,
            "R5-1_distinct_const_projection_col",
            "SELECT channel, status1 "
            "FROM (SELECT DISTINCT 'store'::text AS channel, status1 FROM reg_r5_perf) d "
            "ORDER BY channel, status1 NULLS LAST;",
        )
        assert_diff_equal(
            cluster,
            "R5-1_distinct_all_const_only",
            "SELECT DISTINCT 'store'::text AS channel FROM reg_r5_perf;",
        )
        assert_diff_equal(
            cluster,
            "R5-1_distinct_all_const_empty",
            "SELECT DISTINCT 'store'::text AS channel FROM reg_r5_perf WHERE false;",
        )
        assert_diff_equal(
            cluster,
            "R5-1_distinct_folded_const_orderby_with_ties",
            "SELECT COUNT(*), MIN(id), MAX(id) "
            "FROM (SELECT DISTINCT id, status1 FROM reg_r5_perf WHERE id <= 5 "
            "      ORDER BY CASE WHEN true THEN 'store'::text ELSE status1 END "
            "      FETCH FIRST 2 ROWS WITH TIES) s;",
        )
        assert_diff_equal(
            cluster,
            "R5-1_distinct_folded_const_orderby_offset_with_ties",
            "SELECT COUNT(*), MIN(id), MAX(id) "
            "FROM (SELECT DISTINCT id, status1 FROM reg_r5_perf WHERE id <= 5 "
            "      ORDER BY CASE WHEN true THEN 'store'::text ELSE status1 END "
            "      OFFSET 2 FETCH FIRST 2 ROWS WITH TIES) s;",
        )
        assert_diff_equal(
            cluster,
            "R5-1_distinct_folded_const_orderby_zero_with_ties",
            "SELECT COUNT(*) "
            "FROM (SELECT DISTINCT id, status1 FROM reg_r5_perf WHERE id <= 5 "
            "      ORDER BY CASE WHEN true THEN 'store'::text ELSE status1 END "
            "      FETCH FIRST 0 ROWS WITH TIES) s;",
        )

        # DATE <-> const TIMESTAMP reduction (midnight, non-midnight, reversed, out-of-range, infinities, NULL)
        assert_diff_equal(
            cluster,
            "R5-2_date_ts_const_midnight_and_inf",
            "SELECT "
            "  COUNT(*) FILTER (WHERE dt <= date '1998-12-01' - interval '90' day), "
            "  COUNT(*) FILTER (WHERE dt <  date '1998-09-02' + interval '1' day), "
            "  COUNT(*) FILTER (WHERE dt >= timestamp '-infinity'), "
            "  COUNT(*) FILTER (WHERE dt <  timestamp 'infinity'), "
            "  COUNT(*) FILTER (WHERE dt <= timestamp 'infinity'), "
            "  COUNT(*) FILTER (WHERE dt >  timestamp '1998-09-02 00:00:00') "
            "FROM reg_r5_perf;",
        )
        assert_diff_equal(
            cluster,
            "R5-2_date_ts_const_nonmidnight_and_flipped",
            "SELECT id, "
            "  dt <  timestamp '1998-09-02 12:34:56' AS lt_nm, "
            "  dt <= timestamp '1998-09-02 12:34:56' AS le_nm, "
            "  dt >  timestamp '1998-09-02 12:34:56' AS gt_nm, "
            "  dt >= timestamp '1998-09-02 12:34:56' AS ge_nm, "
            "  dt =  timestamp '1998-09-02 12:34:56' AS eq_nm, "
            "  dt <> timestamp '1998-09-02 12:34:56' AS ne_nm, "
            "  timestamp '1998-09-02 00:00:00' >= dt AS rev_ge, "
            "  timestamp '1998-09-02 12:34:56' >  dt AS rev_gt_nm, "
            "  timestamp '1998-09-02 12:34:56' <= dt AS rev_le_nm, "
            "  timestamp '1998-09-02 12:34:56' <  dt AS rev_lt_nm "
            "FROM reg_r5_perf WHERE id <= 10 OR id BETWEEN 2990 AND 3000 ORDER BY id;",
        )

        # Const NUMERIC arithmetic folding under both strict and bounded modes + dead-branch overflow
        for mode in ("strict", "bounded"):
            assert_diff_equal(
                cluster,
                f"R5-3_const_numeric_arith_{mode}",
                "SELECT COUNT(*), COALESCE(SUM(qty), 0) "
                "FROM reg_r5_perf "
                "WHERE disc BETWEEN 0.06 - 0.01 AND 0.06 + 0.01 "
                "  AND CASE WHEN false THEN 1e100000::numeric * 1e100000::numeric ELSE 0.06 * 0.02 END < 1.0;",
                extra_gucs=f"SET pg_yaap.numeric_mode = '{mode}';",
            )

        # UTF-8 BPCHAR(1) direct short-string fast path & bailouts (pure ASCII, ' ' vs '', NULL, >64 groups, UTF-8 multibyte)
        assert_diff_equal(
            cluster,
            "R5-4_utf8_bpchar1_pure_ascii_fastpath",
            "SELECT flag1, status1, COUNT(*), SUM(qty), SUM(disc), ROUND(AVG(disc), 6) "
            "FROM reg_r5_perf WHERE id <= 2602 "
            "GROUP BY flag1, status1 ORDER BY flag1 NULLS LAST, status1 NULLS LAST;",
            extra_gucs="SET pg_yaap.numeric_mode = 'bounded';",
        )
        assert_diff_equal(
            cluster,
            "R5-4_utf8_bpchar1_gt64_groups_bailout",
            "SELECT flag1, COUNT(*), SUM(qty), MIN(id), MAX(id) "
            "FROM reg_r5_perf WHERE id <= 2800 "
            "GROUP BY flag1 ORDER BY flag1 NULLS LAST;",
        )
        assert_diff_equal(
            cluster,
            "R5-4_utf8_bpchar1_mixed_multibyte_bailout",
            "SELECT flag1, status1, octet_length(flag1), COUNT(*), SUM(qty) "
            "FROM reg_r5_perf "
            "GROUP BY flag1, status1 ORDER BY flag1 NULLS LAST, status1 NULLS LAST;",
        )
        assert_diff_equal(
            cluster,
            "R5-4_utf8_bpchar4_trailing_spaces",
            "SELECT bp4, octet_length(bp4), COUNT(*), SUM(qty) "
            "FROM reg_r5_perf "
            "GROUP BY bp4 ORDER BY bp4;",
        )
        assert_diff_equal(
            cluster,
            "R5-4_utf8_bpchar1_const_key_and_special_decimal_chunks",
            "SELECT flag1, status1, COUNT(*), SUM(qty) "
            "FROM ("
            "  SELECT flag1, status1, qty FROM reg_r5_perf WHERE id <= 2602 "
            "  UNION ALL "
            "  SELECT 'Z'::char(1), 'O'::char(1), 'NaN'::numeric(15, 2) FROM reg_r5_perf WHERE id <= 10 "
            "  UNION ALL "
            "  SELECT 'A'::char(1), status1, qty FROM reg_r5_perf WHERE id <= 2602 "
            ") u "
            "GROUP BY flag1, status1 ORDER BY flag1 NULLS LAST, status1 NULLS LAST;",
        )

        # ------------------------------------------------------------------
        # Sixth-pass regressions: Deep SQL Optimizer & Binder Correctness Audit
        # (OuterJoinSimplification, CSE positional width/order, Outer CTE scope,
        #  Window output rewrite hijack, Top-N/Join dynamic filters vs throwing
        #  predicates, Correlated LIMIT+OFFSET INT64_MAX overflow, Custom operators)
        # ------------------------------------------------------------------
        r6_init = cluster.exec_sql("""
            CREATE TABLE reg_r6_oj_l (k INT, grp INT);
            CREATE TABLE reg_r6_oj_r (k INT, v INT);
            INSERT INTO reg_r6_oj_l VALUES (1, 10), (2, 10), (3, 20), (4, 20);
            INSERT INTO reg_r6_oj_r VALUES (2, 200), (4, 400);

            CREATE TABLE reg_r6_cse (a INT, b INT, c TEXT);
            INSERT INTO reg_r6_cse
            SELECT g % 11, (g * 3) % 17, 'v' || (g % 5)::text
            FROM generate_series(1, 1500) AS g;
            ANALYZE reg_r6_cse;

            CREATE TABLE reg_r6_topn (id INT, k INT, d INT);
            INSERT INTO reg_r6_topn
            SELECT
                g,
                CASE WHEN g <= 10 THEN g ELSE 10000 - g END,
                CASE WHEN g = 500 THEN 0 ELSE 2 END
            FROM generate_series(1, 4000) AS g;
            ANALYZE reg_r6_topn;

            CREATE TABLE reg_r6_dim (k INT, tag INT);
            INSERT INTO reg_r6_dim VALUES (1, 1), (2, 1), (3, 1);
            ANALYZE reg_r6_dim;

            CREATE SCHEMA reg_r6_win_hijack;
            CREATE FUNCTION reg_r6_win_hijack.min(x INT) RETURNS INT
            LANGUAGE SQL IMMUTABLE PARALLEL SAFE AS 'SELECT x + 1000';

            CREATE FUNCTION reg_r6_abs_sql(x INT) RETURNS INT
            LANGUAGE SQL IMMUTABLE PARALLEL SAFE AS 'SELECT CASE WHEN x < 0 THEN -x ELSE x END';

            CREATE SCHEMA reg_r6_custom_ops;
            CREATE FUNCTION reg_r6_custom_ops.parity_eq(a INT, b INT) RETURNS BOOLEAN
            LANGUAGE SQL IMMUTABLE PARALLEL SAFE AS 'SELECT (a % 2) = (b % 2)';
            CREATE OPERATOR reg_r6_custom_ops.= (
                LEFTARG = INT,
                RIGHTARG = INT,
                FUNCTION = reg_r6_custom_ops.parity_eq
            );

            CREATE SCHEMA reg_r6_noncomm_ops;
            CREATE FUNCTION reg_r6_noncomm_ops.asym_eq(a INT, b INT) RETURNS BOOLEAN
            LANGUAGE SQL IMMUTABLE PARALLEL SAFE AS 'SELECT a = b + 1';
            CREATE OPERATOR reg_r6_noncomm_ops.= (
                LEFTARG = INT,
                RIGHTARG = INT,
                FUNCTION = reg_r6_noncomm_ops.asym_eq
            );

            CREATE SCHEMA reg_r6_lt_ops;
            CREATE FUNCTION reg_r6_lt_ops.weird_lt(a BIGINT, b BIGINT) RETURNS BOOLEAN
            LANGUAGE SQL IMMUTABLE PARALLEL SAFE AS 'SELECT a > b';
            CREATE OPERATOR reg_r6_lt_ops.< (
                LEFTARG = BIGINT,
                RIGHTARG = BIGINT,
                FUNCTION = reg_r6_lt_ops.weird_lt
            );
        """)
        if not r6_init.ok:
            raise RuntimeError(f"reg_r6 init failed:\n{r6_init.stderr}")

        verify_guc = "SET pg_yaap.verify_optimizer = on;"

        # R6-1: OuterJoinSimplification must NOT push outer NULL-rejecting filters across
        #       LIMIT, non-partition ROW_NUMBER() window, or non-key DISTINCT ON
        assert_diff_equal(
            cluster,
            "R6-1_outer_join_under_limit",
            "SELECT k, v FROM ("
            "  SELECT l.k, r.v FROM reg_r6_oj_l l LEFT JOIN reg_r6_oj_r r ON l.k = r.k "
            "  ORDER BY l.k LIMIT 2"
            ") s WHERE v IS NOT NULL ORDER BY k;",
            extra_gucs=verify_guc,
        )
        assert_diff_equal(
            cluster,
            "R6-1_outer_join_under_window_non_partition",
            "SELECT k, v, rn FROM ("
            "  SELECT l.k, r.v, ROW_NUMBER() OVER (PARTITION BY l.grp ORDER BY l.k) AS rn "
            "  FROM reg_r6_oj_l l LEFT JOIN reg_r6_oj_r r ON l.k = r.k"
            ") w WHERE v IS NOT NULL ORDER BY k;",
            extra_gucs=verify_guc,
        )
        assert_diff_equal(
            cluster,
            "R6-1_outer_join_under_distinct_on_non_key",
            "SELECT k, grp, v FROM ("
            "  SELECT DISTINCT ON (l.grp) l.k, l.grp, r.v "
            "  FROM reg_r6_oj_l l LEFT JOIN reg_r6_oj_r r ON l.k = r.k "
            "  ORDER BY l.grp, l.k"
            ") d WHERE v IS NOT NULL ORDER BY grp;",
            extra_gucs=verify_guc,
        )

        # R6-2: CommonSubplanElimination positional width & column order under UNION ALL
        assert_diff_equal(
            cluster,
            "R6-2_cse_2branch_union_all_width_preservation",
            "SELECT a FROM ("
            "  SELECT a, COUNT(*) AS cnt FROM reg_r6_cse WHERE b > 2 GROUP BY a "
            "  UNION ALL "
            "  SELECT a, COUNT(*) AS cnt FROM reg_r6_cse WHERE b > 2 GROUP BY a"
            ") u ORDER BY a;",
            extra_gucs=verify_guc,
        )
        assert_diff_equal(
            cluster,
            "R6-2_cse_3branch_union_all_reordered_columns",
            "WITH base AS MATERIALIZED ("
            "  SELECT a, b, c FROM reg_r6_cse WHERE b > 1"
            ") "
            "SELECT x, y FROM ("
            "  SELECT COUNT(*)::bigint AS x, a::int AS y FROM base GROUP BY a "
            "  UNION ALL "
            "  SELECT (COUNT(*) + 1)::bigint AS x, a::int AS y FROM base GROUP BY a "
            "  UNION ALL "
            "  SELECT cnt, a FROM ("
            "    SELECT COUNT(*)::bigint AS cnt, a::int AS a FROM base GROUP BY a"
            "  ) s"
            ") u ORDER BY x, y;",
            extra_gucs=verify_guc,
        )

        # R6-3: Multi-level outer NOT MATERIALIZED CTE lexical scope binding (3A SubLink + 3B FROM)
        assert_diff_equal(
            cluster,
            "R6-3A_outer_2level_not_materialized_cte_sublink",
            "WITH cte_outer AS (SELECT 111 AS val), "
            "     cte_mid   AS (SELECT 999 AS val) "
            "SELECT ("
            "  WITH c AS NOT MATERIALIZED (SELECT cte_outer.val AS x) "
            "  SELECT (SELECT x FROM c) FROM cte_mid"
            ") FROM cte_outer;",
            extra_gucs=verify_guc,
            require_yaap=False,
        )
        assert_diff_equal(
            cluster,
            "R6-3B_outer_2level_not_materialized_cte_from_yaap",
            "WITH cte_outer AS (SELECT 111 AS val), "
            "     cte_mid   AS (SELECT 999 AS val) "
            "SELECT ("
            "  WITH c AS NOT MATERIALIZED (SELECT cte_outer.val AS x) "
            "  SELECT sub.x FROM cte_mid, (SELECT x FROM c OFFSET 0) sub LIMIT 1"
            ") FROM cte_outer;",
            extra_gucs=verify_guc,
            require_yaap=True,
        )

        # R6-4: Window output rewrite must NOT hijack same-name or general scalar SQL/host calls
        assert_diff_equal(
            cluster,
            "R6-4_window_and_scalar_sql_func_no_hijack",
            "SELECT id, reg_r6_win_hijack.min(id) AS s_min, reg_r6_abs_sql(id - 3) AS a_val, "
            "pg_catalog.min(id) OVER () AS min_id FROM reg_t1 ORDER BY id;",
            extra_gucs=verify_guc,
        )

        # R6-5: Top-N dynamic scan filters (SCAN_BOUND & HASH_AGG_PREFIX) must NOT bypass
        #       throwing 100 / d predicates on rows with higher sort keys; R6-5C relies on the
        #       OFFSET 0 barrier so HashJoin runtime filters cannot push past the throwing filter.
        for bad_sql_name, bad_sql in (
            (
                "R6-5A_topn_scan_bound_must_still_throw_div0",
                "SELECT id, k FROM reg_r6_topn WHERE 100 / d > 0 ORDER BY k ASC LIMIT 5;",
            ),
            (
                "R6-5B_topn_hash_agg_prefix_must_still_throw_div0",
                "SELECT k, SUM(100 / d) FROM reg_r6_topn GROUP BY k ORDER BY k ASC LIMIT 5;",
            ),
            (
                "R6-5C_hash_join_runtime_filter_must_still_throw_div0",
                "SELECT t.id FROM ("
                "  SELECT id, k FROM reg_r6_topn WHERE 100 / d > 0 OFFSET 0"
                ") t INNER JOIN reg_r6_dim m ON t.k = m.k WHERE m.tag = 1;",
            ),
        ):
            pg_err = cluster.exec_sql(f"SET pg_yaap.enabled = off;\n{bad_sql}")
            yaap_err = cluster.exec_sql(
                f"SET pg_yaap.enabled = on;\nSET pg_yaap.routing_mode = 'force';\n{verify_guc}\n{bad_sql}"
            )
            if pg_err.ok or yaap_err.ok:
                raise AssertionError(
                    f"[{bad_sql_name}] expected division-by-zero in both PG and YAAP, "
                    f"got PG ok={pg_err.ok}, YAAP ok={yaap_err.ok} ({yaap_err.stdout})"
                )
            if "division by zero" not in yaap_err.stderr:
                raise AssertionError(
                    f"[{bad_sql_name}] unexpected YAAP error:\n{yaap_err.stderr}"
                )

        # R6-6: Correlated lateral subquery with LIMIT INT64_MAX OFFSET 1 (no signed overflow)
        assert_diff_equal(
            cluster,
            "R6-6_correlated_limit_int64_max_offset_1",
            "SELECT l.k, s.v FROM reg_r6_oj_l l, LATERAL ("
            "  SELECT r.v FROM reg_r6_oj_r r WHERE r.k >= l.k "
            "  ORDER BY r.k LIMIT 9223372036854775807 OFFSET 1"
            ") s ORDER BY l.k, s.v;",
            extra_gucs=verify_guc,
        )

        # R6-7: Custom operators via search_path (contradiction safety, non-commutative '=',
        #       YAAP residual INNER JOIN, LEFT JOIN fallback parity, window rank '<' safety)
        assert_diff_equal(
            cluster,
            "R6-7A_custom_eq_no_false_contradiction",
            "SELECT k FROM reg_r6_oj_l WHERE k = 1 AND k = 3 ORDER BY k;",
            extra_gucs=f"{verify_guc}\nSET search_path = reg_r6_custom_ops, pg_catalog, public;",
        )
        assert_diff_equal(
            cluster,
            "R6-7B_custom_eq_inner_join_routed_to_yaap",
            "SELECT l.k, r.v FROM reg_r6_oj_l l INNER JOIN reg_r6_oj_r r ON l.k = r.k "
            "ORDER BY l.k, r.v;",
            extra_gucs=f"{verify_guc}\nSET search_path = reg_r6_custom_ops, pg_catalog, public;",
            require_yaap=True,
        )
        assert_diff_equal(
            cluster,
            "R6-7C_noncommutative_custom_eq_inner_join",
            "SELECT l.k, r.k FROM reg_r6_oj_l l INNER JOIN reg_r6_oj_r r ON r.k = l.k "
            "ORDER BY l.k, r.k;",
            extra_gucs=f"{verify_guc}\nSET search_path = reg_r6_noncomm_ops, pg_catalog, public;",
            require_yaap=True,
        )
        assert_diff_equal(
            cluster,
            "R6-7D_custom_eq_left_join_clean_fallback_parity",
            "SELECT l.k, r.v FROM reg_r6_oj_l l LEFT JOIN reg_r6_oj_r r ON l.k = r.k "
            "ORDER BY l.k, r.v NULLS LAST;",
            extra_gucs=f"{verify_guc}\nSET search_path = reg_r6_custom_ops, pg_catalog, public;",
            require_yaap=False,
        )
        assert_diff_equal(
            cluster,
            "R6-7E_custom_lt_window_rank_no_false_cap",
            "SELECT k, rn FROM ("
            "  SELECT k, ROW_NUMBER() OVER (ORDER BY k) AS rn FROM reg_r6_oj_l"
            ") w WHERE rn < 2::bigint ORDER BY k;",
            extra_gucs=f"{verify_guc}\nSET search_path = reg_r6_lt_ops, pg_catalog, public;",
        )
        assert_diff_equal(
            cluster,
            "R6-7F_custom_lt_inner_join_not_hijacked_by_range_join",
            "SELECT l.k, r.k FROM ("
            "  SELECT k::bigint AS k FROM reg_r6_oj_l"
            ") l INNER JOIN ("
            "  SELECT k::bigint AS k FROM reg_r6_oj_r"
            ") r ON l.k < r.k ORDER BY l.k, r.k;",
            extra_gucs=f"{verify_guc}\nSET search_path = reg_r6_lt_ops, pg_catalog, public;",
            require_yaap=True,
        )

        # R7: Nightly SQLsmith run 52499328693 optimizer/binder invariant regressions
        r7_setup = cluster.exec_sql(
            """
            CREATE TABLE reg_r7_dec (id INT, d12 NUMERIC(12, 2), d10 NUMERIC(10, 2), f4 FLOAT4);
            INSERT INTO reg_r7_dec VALUES
                (1, 1.25, 0.50, 1.5),
                (2, 'NaN'::numeric(12, 2), 2.25, 2.25),
                (3, NULL, NULL, NULL);
            CREATE VIEW reg_r7_join_view AS
                SELECT l.k, r.v FROM reg_r6_oj_l l LEFT JOIN reg_r6_oj_r r ON l.k = r.k;
            """
        )
        if not r7_setup.ok:
            raise AssertionError(f"R7 setup failed: {r7_setup.stderr}")

        for num_mode in ("strict", "bounded"):
            r7_guc = f"{verify_guc}\nSET pg_yaap.numeric_mode = '{num_mode}';"

            # R7-1: Window SUM(float4) returns float4 (Real), not Double, across subquery refs
            assert_diff_equal(
                cluster,
                f"R7-1A_window_sum_float4_subquery_filter_{num_mode}",
                "SELECT s.c2 FROM ("
                "  SELECT pg_catalog.sum(f4) OVER () AS c2 FROM reg_r7_dec"
                ") AS s WHERE s.c2 IS NOT NULL ORDER BY 1;",
                extra_gucs=r7_guc,
                require_yaap=True,
            )
            assert_diff_equal(
                cluster,
                f"R7-1B_window_sum_float4_null_subquery_window_order_{num_mode}",
                "SELECT s.c0, COUNT(*) OVER (ORDER BY s.c0) FROM ("
                "  SELECT pg_catalog.sum(CAST(NULL AS float4)) OVER () AS c0 FROM reg_r7_dec"
                ") AS s ORDER BY 1, 2;",
                extra_gucs=r7_guc,
                require_yaap=True,
            )

            # R7-2: Window AVG(interval) preserves PG Interval return type (never Decimal)
            assert_diff_equal(
                cluster,
                f"R7-2_window_avg_interval_lateral_{num_mode}",
                "SELECT NULL AS c0 FROM ("
                "  SELECT pg_catalog.avg(CAST(NULL AS interval)) OVER () AS c0"
                ") AS subq_1, LATERAL (SELECT subq_1.c0 AS c2) AS subq_2;",
                extra_gucs=r7_guc,
                require_yaap=False,
            )

            # R7-3: CASE/COALESCE folding across different-precision same-scale DECIMALs
            #       preserves producer binding type & DECIMAL special values (NaN)
            assert_diff_equal(
                cluster,
                f"R7-3A_case_exists_false_dec_precision_and_nan_{num_mode}",
                "SELECT id, (CASE WHEN EXISTS (SELECT WHERE NULL) THEN NULL ELSE d12 END) + 1.00::numeric(10, 2) AS v "
                "FROM reg_r7_dec ORDER BY id;",
                extra_gucs=r7_guc,
                require_yaap=True,
            )
            assert_diff_equal(
                cluster,
                f"R7-3B_case_constant_fold_two_dec_precisions_{num_mode}",
                "SELECT id, CASE WHEN (CAST(NULL AS int) = 1) THEN d10 ELSE d12 END AS v "
                "FROM reg_r7_dec ORDER BY id;",
                extra_gucs=r7_guc,
                require_yaap=True,
            )
            assert_diff_equal(
                cluster,
                f"R7-3C_values_mixed_precision_same_scale_dec_{num_mode}",
                "SELECT x FROM (VALUES (1.23::numeric(5, 2)), (123456.78::numeric(10, 2))) AS v(x) ORDER BY x;",
                extra_gucs=r7_guc,
                require_yaap=True,
            )

            # R7-4: SemiJoinSimplification unused LogicalProjection over simplified view joins
            assert_diff_equal(
                cluster,
                f"R7-4A_semi_join_unused_view_proj_{num_mode}",
                "SELECT id FROM reg_r7_dec d WHERE EXISTS ("
                "  SELECT FROM reg_r7_join_view v WHERE d.id <= d.id"
                ") ORDER BY id;",
                extra_gucs=r7_guc,
                require_yaap=True,
            )
            assert_diff_equal(
                cluster,
                f"R7-4B_semi_join_catalog_view_exists_{num_mode}",
                "SELECT NULL AS c3 FROM pg_catalog.pg_type AS sample_0 WHERE EXISTS ("
                "  SELECT FROM information_schema.view_table_usage AS ref_0 "
                "  WHERE sample_0.typdefault ~<=~ sample_0.typdefault"
                ");",
                extra_gucs=r7_guc,
                require_yaap=False,
            )

        # ------------------------------------------------------------------
        # R8: SQLsmith run 52562551095 regressions (a9d81c3a60d4, cf3f028cdb79,
        #     22952ab01ccc, 96da7600c3ab, 6e3f6eaa13bd).
        # ------------------------------------------------------------------
        setup_r8 = cluster.exec_sql(
            """
            CREATE TABLE reg_r8_i2 (i2 SMALLINT);
            INSERT INTO reg_r8_i2 VALUES (-32768), (32767), (0), (1), (42), (NULL);

            CREATE TABLE reg_r8_chunk (id INT, grp INT, val INT);
            INSERT INTO reg_r8_chunk
            SELECT g, g % 16, g * 2 FROM generate_series(1, 2049) g;

            CREATE TABLE reg_r8_fanout (k1 INT);
            INSERT INTO reg_r8_fanout SELECT g FROM generate_series(1, 200) g;

            CREATE TABLE reg_r8_toast (id INT, big_txt TEXT);
            INSERT INTO reg_r8_toast
            SELECT g,
                   CASE WHEN g % 3 = 0 THEN repeat('toast_payload_' || g || '_', 180)
                        WHEN g % 3 = 1 THEN 'short_' || g
                        ELSE NULL END
            FROM generate_series(1, 120) g;

            CREATE TABLE reg_r8_region (r_regionkey INT, r_name TEXT, r_comment TEXT);
            INSERT INTO reg_r8_region VALUES
              (0, 'AFRICA', 'a'), (1, 'AMERICA', 'b'), (2, 'ASIA', 'c'),
              (3, 'EUROPE', 'd'), (4, 'MIDDLE EAST', 'e');
            ANALYZE reg_r8_i2, reg_r8_chunk, reg_r8_fanout, reg_r8_toast, reg_r8_region;
            """
        )
        assert setup_r8.ok, f"R8 setup failed: {setup_r8.stderr}"

        for num_mode in ("strict", "bounded"):
            r8_guc = f"SET pg_yaap.numeric_mode = '{num_mode}';"

            # R8-1: Exact integer/DECIMAL var_pop/var_samp/stddev_pop/stddev_samp in bounded mode
            #       and hash_numeric_extended parity (a9d81c3a60d4).
            assert_diff_equal(
                cluster,
                f"R8-1A_var_pop_exact_eq_{num_mode}",
                "SELECT pg_catalog.var_pop(i2) = 429483905.04 AS vp_eq, "
                "       pg_catalog.var_samp(i2) = 536854881.30 AS vs_eq "
                "FROM reg_r8_i2;",
                extra_gucs=r8_guc,
                require_yaap=True,
            )
            assert_diff_equal(
                cluster,
                f"R8-1B_hash_numeric_extended_var_pop_{num_mode}",
                "SELECT count(*) FROM reg_r8_chunk AS ref_0 "
                "WHERE ref_0.id > pg_catalog.hash_numeric_extended("
                "  (SELECT pg_catalog.var_pop(i2) FROM reg_r8_i2), ref_0.val);",
                extra_gucs=r8_guc,
                require_yaap=(num_mode == "strict"),
            )

            # R8-2: ConstantNullFolding safe LIMIT 1 OFFSET k JOIN_SINGLE inside CASE WHEN -> NULL
            #       eliminates dead correlation on EXISTS (22952ab01ccc).
            assert_diff_equal(
                cluster,
                f"R8-2_case_null_limit1_single_exists_{num_mode}",
                "SELECT ref_0.id FROM reg_r8_chunk AS ref_0 "
                "WHERE EXISTS ("
                "  SELECT 1 FROM reg_r8_chunk AS ref_1 "
                "  WHERE (CAST(NULL AS timetz) <= pg_catalog.timetz_smaller("
                "    CASE WHEN ((SELECT i2 FROM reg_r8_i2 LIMIT 1 OFFSET 2) IS NULL AND ref_0.grp >= 0) "
                "           OR (ref_0.id IS NOT NULL) "
                "         THEN CAST(NULL AS timetz) ELSE CAST(NULL AS timetz) END, "
                "    CAST(NULL AS timetz))) "
                "  OR ((SELECT i2 FROM reg_r8_i2 LIMIT 1 OFFSET 4) >= ref_1.id)"
                ") ORDER BY ref_0.id LIMIT 50;",
                extra_gucs=r8_guc,
                require_yaap=True,
            )

            # R8-3: PredicateOrdering flattens & orders cheap IS NOT NULL ahead of expensive
            #       host regex inside SEMI join condition (96da7600c3ab).
            assert_diff_equal(
                cluster,
                f"R8-3_predicate_order_semi_join_or_regex_{num_mode}",
                "SELECT count(*) FROM reg_r8_chunk AS ref_0 "
                "WHERE EXISTS ("
                "  SELECT 1 FROM reg_r8_toast AS ref_1 "
                "  WHERE ((ref_1.big_txt ~* ref_1.big_txt) OR (ref_1.id < 0)) "
                "     OR (ref_0.grp IS NOT NULL)"
                ");",
                extra_gucs=r8_guc,
                require_yaap=True,
            )

            # R8-4: SingleJoinPlacement pushes correlated branch-guarded JOIN_SINGLE chain +
            #       filter onto owning small arm below large cross product (6e3f6eaa13bd).
            #       Only the correlated SINGLE-join filter eliminates all 5 rows of ref_1;
            #       without pushing below the 2049 x 5 x 2049 cross product it would scan 21M rows.
            assert_diff_equal(
                cluster,
                f"R8-4_corr_single_join_pushdown_cross_{num_mode}",
                "SELECT ref_2.id FROM reg_r8_chunk AS ref_0 "
                "CROSS JOIN reg_r8_region AS ref_1 "
                "CROSS JOIN reg_r8_chunk AS ref_2 "
                "WHERE pg_catalog.sign(CAST(NULLIF("
                "  (SELECT avg(id) FROM reg_r8_chunk), "
                "  CASE WHEN ref_1.r_comment ~~ (SELECT min(r_comment) FROM reg_r8_region) "
                "       THEN (SELECT avg(id) FROM reg_r8_chunk) "
                "       ELSE (SELECT avg(id) FROM reg_r8_chunk) END"
                ") AS numeric)) IS NOT NULL "
                "LIMIT 50;",
                extra_gucs=r8_guc,
                require_yaap=True,
            )

        # R8-5: Single-worker (w=1 and leader-only w=0) keyed MARK hash join under tight
        #       memory_limit=16 spills via Hybrid Hash Join instead of OOMing on row-ref pages (cf3f028cdb79).
        for w in (0, 1):
            assert_diff_equal(
                cluster,
                f"R8-5_single_worker_mark_spill_w{w}",
                "SELECT count(*) FROM reg_r8_chunk AS ref_0 "
                "WHERE ref_0.id = -1 OR EXISTS ("
                "  SELECT pg_catalog.max(CAST(NULL AS money)) OVER (PARTITION BY ref_0.val ORDER BY ref_1.k1) "
                "  FROM reg_r8_fanout AS ref_1 "
                "  WHERE (SELECT r_name FROM reg_r8_region LIMIT 1) !~~* (SELECT min(r_comment) FROM reg_r8_region) "
                "  LIMIT 178"
                ");",
                extra_gucs=f"SET pg_yaap.parallel_max_workers = {w}; SET pg_yaap.memory_limit = 16;",
                require_yaap=True,
            )

        # R8-6: Pure-outer correlated JOIN_MARK under LIMIT (after safe LIMIT 1 OFFSET k
        #       folding or with outer-only predicates on nullable keys) builds a DELIM_GET
        #       mark join with equi-keys (null_keys_match=true) and passes capability validation.
        assert_diff_equal(
            cluster,
            "R8-6A_pure_outer_delim_mark_nullable_keys",
            "SELECT i2, "
            "       (i2 = 1) OR EXISTS ("
            "         SELECT 1 FROM reg_r8_region "
            "         WHERE i2 IS NULL OR i2 > 10 "
            "         LIMIT 5"
            "       ) AS flag "
            "FROM reg_r8_i2 ORDER BY i2 NULLS LAST;",
            require_yaap=True,
        )
        assert_diff_equal(
            cluster,
            "R8-6B_pure_outer_delim_mark_empty_inner",
            "SELECT i2, "
            "       (i2 = 1) OR EXISTS ("
            "         SELECT 1 FROM reg_r8_region "
            "         WHERE r_regionkey < 0 AND (i2 IS NULL OR i2 > 0) "
            "         LIMIT 5"
            "       ) AS flag "
            "FROM reg_r8_i2 ORDER BY i2 NULLS LAST;",
            require_yaap=True,
        )

        # R9: Release Qualification run 52723607142 SLT differential regressions.
        r9_guc = "SET pg_yaap.verify_optimizer = on; SET pg_yaap.numeric_mode = 'strict';"
        # R9-1: Constant HAVING onetime-gate cross product and window-over-aggregate rewriting.
        assert_diff_equal(
            cluster,
            "R9-1A_having_const_true_onetime_gate_over_agg",
            "SELECT DISTINCT -grp * grp + COUNT(val + val) "
            "FROM reg_t1 GROUP BY grp HAVING NULL IS NULL ORDER BY 1;",
            extra_gucs=r9_guc,
            require_yaap=True,
        )
        assert_diff_equal(
            cluster,
            "R9-1B_window_over_aggregate_sum_sum",
            "SELECT grp, SUM(SUM(val)) OVER (PARTITION BY grp ORDER BY id) "
            "FROM reg_t1 GROUP BY grp, id ORDER BY grp, id;",
            extra_gucs=r9_guc,
            require_yaap=True,
        )
        assert_diff_equal(
            cluster,
            "R9-1C_window_over_aggregate_ratio",
            "SELECT grp, SUM(val) * 100.0000 / SUM(SUM(val)) OVER (PARTITION BY grp ORDER BY id) AS ratio "
            "FROM reg_t1 WHERE val IS NOT NULL GROUP BY grp, id ORDER BY grp, ratio;",
            extra_gucs=r9_guc,
            require_yaap=True,
        )
        assert_diff_equal(
            cluster,
            "R9-1D_rollup_grouping_func_in_window_partition_order",
            "SELECT grp, c1, COUNT(grp) AS cnt, GROUPING(grp) + GROUPING(c1) AS g0, "
            "       RANK() OVER ("
            "         PARTITION BY GROUPING(grp) + GROUPING(c1), CASE WHEN GROUPING(c1) = 0 THEN grp END "
            "         ORDER BY COUNT(grp) DESC"
            "       ) AS rnk "
            "FROM reg_t1 GROUP BY ROLLUP(grp, c1) "
            "ORDER BY grp NULLS LAST, c1 NULLS LAST, cnt, g0 DESC, rnk;",
            extra_gucs=r9_guc,
            require_yaap=True,
        )
        # R9-2: Standard SQL / DuckDB short-circuiting of untaken CASE/COALESCE branches
        #       (without bind-time PG eval_const_expressions emulation per Invariant #8)
        #       and live-branch error parity.
        for cname, csql, expected_out in [
            ("R9-2A_case_then_const_div0_shortcircuit", "SELECT v, CASE WHEN v < 0 THEN 10 / 0 ELSE 1 END FROM (VALUES (1), (2)) t(v) ORDER BY v;", "1|1\n2|1"),
            ("R9-2B_case_else_const_div0_shortcircuit", "SELECT v, CASE WHEN v > 0 THEN 1 ELSE 10 / 0 END FROM (VALUES (1), (2)) t(v) ORDER BY v;", "1|1\n2|1"),
            ("R9-2C_case_when_const_div0_shortcircuit", "SELECT CASE a WHEN 1 THEN 'a' WHEN 2 THEN 'b' WHEN 1 / 0 THEN 'c' ELSE 'd' END FROM (VALUES (1), (2)) t(a) ORDER BY a;", "a\nb"),
            ("R9-2D_coalesce_const_div0_shortcircuit", "SELECT COALESCE(COUNT(*), -92 / 0 + 43);", "1"),
            ("R9-2J_greatest_const_div0_empty_filter", "SELECT v, GREATEST(v, 10 / 0) FROM (VALUES (1)) t(v) WHERE v < 0;", ""),
            ("R9-2K_nullif_const_div0_empty_filter", "SELECT v, NULLIF(v, 10 / 0) FROM (VALUES (1)) t(v) WHERE v < 0;", ""),
            ("R9-2L_proj_const_div0_empty_filter", "SELECT v, 10 / 0 FROM (VALUES (1)) t(v) WHERE v < 0;", ""),
            ("R9-2M_where_and_const_div0_values_pullup", "SELECT v FROM (VALUES (1)) t(v) WHERE v < 0 AND 10 / 0 = 1;", ""),
            ("R9-2W_coerce_via_io_const_err_empty_filter", "SELECT v, ('abc' || 'def')::int FROM (VALUES (1)) t(v) WHERE v < 0;", ""),
        ]:
            yaap_res = cluster.exec_sql(
                f"SET pg_yaap.enabled = on;\nSET pg_yaap.routing_mode = 'force';\n{r9_guc}\n{csql}"
            )
            if not yaap_res.ok or yaap_res.stdout.strip() != expected_out:
                raise AssertionError(
                    f"[{cname}] unexpected YAAP output: ok={yaap_res.ok} "
                    f"stdout={yaap_res.stdout!r} expected={expected_out!r} stderr={yaap_res.stderr!r}"
                )
        for cname, csql in [
            ("R9-2A_live_case_div0", "SELECT v, CASE WHEN v > 0 THEN 10 / 0 ELSE 1 END FROM (VALUES (1)) t(v);"),
            ("R9-2L_live_proj_div0", "SELECT v, 10 / 0 FROM (VALUES (1)) t(v) WHERE v > 0;"),
            ("R9-2W_live_coerce_via_io_err", "SELECT v, ('abc' || 'def')::int FROM (VALUES (1)) t(v) WHERE v > 0;"),
        ]:
            assert_diff_equal(cluster, cname, csql, extra_gucs=r9_guc, require_yaap=True)
        assert_diff_equal(
            cluster,
            "R9-2E_coalesce_dead_tail_agg_div0_skipped",
            "SELECT COALESCE(bigint '22', COUNT(CASE WHEN 45 / COALESCE(54 / 88, 1) > 0 THEN 1 END)), MAX(val) "
            "FROM reg_t1;",
            extra_gucs=r9_guc,
            require_yaap=True,
        )
        assert_diff_equal(
            cluster,
            "R9-2F_coalesce_dead_tail_cast_const_agg_div0_parity",
            "SELECT COALESCE(-22, COUNT(CASE WHEN 45 / COALESCE(54 / 88, 1) > 0 THEN 1 END)), MAX(val) "
            "FROM reg_t1;",
            extra_gucs=r9_guc,
            require_yaap=True,
        )
        assert_diff_equal(
            cluster,
            "R9-2G_coalesce_cast_const_dead_tail_agg_div0",
            "SELECT COALESCE(-22, SUM(1 / val)) FROM (VALUES (0)) t(val);",
            extra_gucs=r9_guc,
            require_yaap=True,
        )
        assert_diff_equal(
            cluster,
            "R9-2H_coalesce_foldable_const_dead_tail_agg_div0",
            "SELECT COALESCE(1 + 1, SUM(1 / val)), MAX(val) FROM (VALUES (0)) t(val);",
            extra_gucs=r9_guc,
            require_yaap=True,
        )
        assert_diff_equal(
            cluster,
            "R9-2I_case_static_true_dead_else_agg_div0",
            "SELECT CASE WHEN true THEN -22 ELSE SUM(1 / val) END, MAX(val) FROM (VALUES (0)) t(val);",
            extra_gucs=r9_guc,
            require_yaap=True,
        )
        for cname, csql in [
            ("R9-2N_simple_case_const_dead_branch_agg_div0", "SELECT CASE 1 WHEN 1 THEN 10 WHEN 2 THEN SUM(1 / val) END, MAX(val) FROM (VALUES (0)) t(val);"),
            ("R9-2O_simple_case_const_dead_branch_only_agg_div0", "SELECT CASE 1 WHEN 1 THEN 10 WHEN 2 THEN SUM(1 / val) END FROM (VALUES (0)) t(val);"),
            ("R9-2P_boolexpr_false_and_dead_agg_div0", "SELECT false AND (SUM(1 / val) > 0), MAX(val) FROM (VALUES (0)) t(val);"),
            ("R9-2Q_boolexpr_true_or_dead_agg_div0", "SELECT true OR (SUM(1 / val) > 0), MAX(val) FROM (VALUES (0)) t(val);"),
            ("R9-2R_boolexpr_foldable_const_and_dead_agg_div0", "SELECT (1 + 1 = 3) AND (SUM(1 / val) > 0), MAX(val) FROM (VALUES (0)) t(val);"),
            ("R9-2S_dead_window_in_coalesce_with_live_window", "SELECT COALESCE(-22, FIRST_VALUE(1 / val) OVER ()), COUNT(*) OVER () FROM (VALUES (0)) t(val);"),
            ("R9-2T_dead_window_in_searched_case_with_live_window", "SELECT CASE WHEN true THEN -22 ELSE FIRST_VALUE(1 / val) OVER () END, COUNT(*) OVER () FROM (VALUES (0)) t(val);"),
            ("R9-2U_dead_window_in_simple_case", "SELECT CASE 1 WHEN 1 THEN -22 ELSE FIRST_VALUE(1 / val) OVER () END, COUNT(*) OVER () FROM (VALUES (0)) t(val);"),
            ("R9-2V_dead_window_in_false_and_with_live_window", "SELECT false AND (FIRST_VALUE(1 / val) OVER () > 0), COUNT(*) OVER () FROM (VALUES (0)) t(val);"),
        ]:
            assert_diff_equal(cluster, cname, csql, extra_gucs=r9_guc, require_yaap=True)
        # R9-3: Deep expression nesting cleanly delegates to PG instead of throwing 54001.
        deep_abs = "abs(" * 300 + "-1" + ")" * 300
        assert_diff_equal(
            cluster,
            "R9-3_deep_expression_nesting_fallback",
            f"SELECT {deep_abs};",
            extra_gucs=r9_guc,
            require_yaap=False,
        )
        # R9-4: Window ROWS BETWEEN CURRENT ROW AND INT64_MAX FOLLOWING uses clamped end (PG 18.7+).
        r9_4_sql = (
            "SELECT a, last_value(a) OVER (ORDER BY a ROWS BETWEEN CURRENT ROW AND 9223372036854775807 FOLLOWING) "
            "FROM (SELECT 1 AS a UNION ALL SELECT 2 UNION ALL SELECT 3) t ORDER BY a;"
        )
        r9_4_res = cluster.exec_sql(
            f"SET pg_yaap.enabled = on;\nSET pg_yaap.routing_mode = 'force';\n{r9_guc}\n{r9_4_sql}"
        )
        if not r9_4_res.ok or r9_4_res.stdout.strip() != "1|3\n2|3\n3|3":
            raise AssertionError(
                f"[R9-4_window_rows_int64_max_following] unexpected YAAP output: "
                f"ok={r9_4_res.ok} stdout={r9_4_res.stdout!r} stderr={r9_4_res.stderr!r}"
            )
        # R9-5: Multiple empty GROUPING SETS ((), ()) preserves non-empty SetOperation schema.
        assert_diff_equal(
            cluster,
            "R9-5_multiple_empty_grouping_sets",
            "SELECT 42 GROUP BY GROUPING SETS ((), ());",
            extra_gucs=r9_guc,
            require_yaap=True,
        )
        # R9-6: Constant literal grouped in GROUPING SETS ((k), ()) becomes NULL in () while
        #       unrelated identical literal stays non-NULL.
        assert_diff_equal(
            cluster,
            "R9-6A_grouping_sets_constant_literal_nullified",
            "SELECT COUNT(k), SUM(k) FROM ("
            "  SELECT 7 k FROM (VALUES (1), (2)) t(i) GROUP BY GROUPING SETS ((k), ())"
            ") s;",
            extra_gucs=r9_guc,
            require_yaap=True,
        )
        # PG <= 17 has an upstream planner bug (fixed in PG 18) that elides ORDER BY
        # on a constant literal/expr grouped in GROUPING SETS, emitting (7, 7) before
        # (NULL, 7) despite NULLS FIRST; YAAP sorts accurately, so compare as multisets.
        assert_diff_equal(
            cluster,
            "R9-6B_grouping_sets_constant_literal_vs_ungrouped_literal",
            "SELECT 7 k, 7 other FROM (VALUES (1), (2)) t(i) "
            "GROUP BY GROUPING SETS ((k), ()) ORDER BY k NULLS FIRST;",
            extra_gucs=r9_guc,
            require_yaap=True,
            sort_rows=True,
        )
        # PG 17 has an upstream planner bug (fixed in PG 18; absent in PG 15-16) where
        # constant PARTITION BY expressions matching a GROUPING SETS column get folded
        # away, collapsing (7) and (NULL) into one partition (COUNT(*) = 2 instead of 1).
        for r9_6_name, r9_6_sql in (
            (
                "R9-6C_grouping_sets_constant_literal_in_window_partition",
                "SELECT 7 AS k, COUNT(*) OVER (PARTITION BY 7) "
                "FROM (VALUES (1), (2)) t(i) "
                "GROUP BY GROUPING SETS ((1), ()) ORDER BY 1 NULLS FIRST;",
            ),
            (
                "R9-6D_grouping_sets_constant_expr_in_window_partition",
                "SELECT (7 + 0) AS k, COUNT(*) OVER (PARTITION BY (7 + 0)) "
                "FROM (VALUES (1), (2)) t(i) "
                "GROUP BY GROUPING SETS (((7 + 0)), ()) ORDER BY 1 NULLS FIRST;",
            ),
        ):
            if 170000 <= server_version_num < 180000:
                assert_yaap_result(
                    cluster,
                    r9_6_name,
                    r9_6_sql,
                    "|1\n7|1",
                    extra_gucs=r9_guc,
                )
            else:
                assert_diff_equal(
                    cluster,
                    r9_6_name,
                    r9_6_sql,
                    extra_gucs=r9_guc,
                    require_yaap=True,
                    sort_rows=True,
                )
        # R9-7: Strict-mode SUM(DECIMAL(38, 0)) uses exact VARNUMERIC_SUM without 128-bit overflow.
        assert_diff_equal(
            cluster,
            "R9-7_strict_sum_decimal_38_0_no_128bit_overflow",
            "SELECT SUM(d) FROM (VALUES "
            "  ('99999999999999999999999999999999999999'::DECIMAL(38, 0)), "
            "  ('99999999999999999999999999999999999999'::DECIMAL(38, 0))"
            ") t(d);",
            extra_gucs=r9_guc,
            require_yaap=True,
        )
        assert_diff_equal(
            cluster,
            "R9-7B_strict_window_sum_decimal_38_0_no_128bit_overflow",
            "SELECT SUM(d) OVER () FROM (VALUES "
            "  ('99999999999999999999999999999999999999'::DECIMAL(38, 0)), "
            "  ('99999999999999999999999999999999999999'::DECIMAL(38, 0))"
            ") t(d);",
            extra_gucs=r9_guc,
            require_yaap=True,
        )
        assert_diff_equal(
            cluster,
            "R9-7C_strict_sum_decimal_32_0_2m_rows_no_128bit_overflow",
            "WITH s(x) AS (VALUES (1),(2),(3),(4),(5),(6),(7),(8),(9),(10),(11),(12),(13),(14),(15),(16)), "
            "     r AS (SELECT '99999999999999999999999999999999'::DECIMAL(32, 0) AS d "
            "           FROM s a, s b, s c, s d, s e, (VALUES (1),(2)) f) "
            "SELECT SUM(d) FROM r;",
            extra_gucs=r9_guc,
            require_yaap=True,
        )

        # R10: SQLsmith run 52729176724 (#302-#306) regressions.
        # R10-1 (#303): Indeterminate collation conflict (InvalidOid) must raise PG 42P22
        #       instead of routing through native byte kernels, while non-comparing
        #       COALESCE/CASE pass-through continues to execute in YAAP.
        coll_probe = cluster.exec_sql(
            "SELECT collname FROM pg_collation "
            "WHERE collname IN ('en_US.utf8', 'en_US.UTF-8', 'en_US', 'POSIX') "
            "AND collname <> 'C' "
            "ORDER BY CASE collname WHEN 'en_US.utf8' THEN 1 WHEN 'en_US.UTF-8' THEN 2 "
            "WHEN 'en_US' THEN 3 ELSE 4 END LIMIT 1;"
        )
        alt_coll = coll_probe.stdout.strip().splitlines()[0] if coll_probe.ok and coll_probe.stdout.strip() else ""
        if alt_coll:
            cluster.exec_sql(
                f'CREATE TABLE reg_r10_coll (id int, grp int, '
                f's_c text COLLATE "C", s_alt text COLLATE "{alt_coll}"); '
                f"INSERT INTO reg_r10_coll VALUES "
                f"(1, 1, 'Alpha', 'Alpha'), (2, 1, 'alpha', 'alpha'), (3, 2, NULL, NULL); "
                f"ANALYZE reg_r10_coll;"
            )
            for tag, q in (
                ("nullif", "SELECT NULLIF(s_c, s_alt) FROM reg_r10_coll;"),
                ("eq", "SELECT id FROM reg_r10_coll WHERE s_c = s_alt;"),
                ("ne", "SELECT id FROM reg_r10_coll WHERE s_c <> s_alt;"),
                ("like", "SELECT id FROM reg_r10_coll WHERE s_c ~~ s_alt;"),
                ("nlike", "SELECT id FROM reg_r10_coll WHERE s_c !~~ s_alt;"),
                ("replace", "SELECT replace(s_c, s_alt, 'x') FROM reg_r10_coll;"),
                ("join_eq", "SELECT a.id FROM reg_r10_coll a JOIN reg_r10_coll b ON a.s_c = b.s_alt;"),
                ("greatest", "SELECT GREATEST(s_c, s_alt) FROM reg_r10_coll;"),
                ("coalesce_groupby", "SELECT COALESCE(s_c, s_alt) FROM reg_r10_coll GROUP BY 1;"),
                ("coalesce_distinct", "SELECT DISTINCT COALESCE(s_c, s_alt) FROM reg_r10_coll;"),
                ("coalesce_orderby", "SELECT COALESCE(s_c, s_alt) FROM reg_r10_coll ORDER BY 1;"),
                ("min_coalesce", "SELECT MIN(COALESCE(s_c, s_alt)) FROM reg_r10_coll;"),
                ("agg_orderby", "SELECT array_agg(id ORDER BY COALESCE(s_c, s_alt)) FROM reg_r10_coll;"),
                ("win_orderby", "SELECT row_number() OVER (ORDER BY COALESCE(s_c, s_alt)) FROM reg_r10_coll;"),
            ):
                assert_diff_equal(cluster, f"R10-1_{tag}_42P22", q, require_yaap=False)
            assert_diff_equal(
                cluster,
                "R10-1_coalesce_passthrough",
                "SELECT id, COALESCE(s_c, s_alt) FROM reg_r10_coll ORDER BY id;",
                require_yaap=True,
            )
            assert_diff_equal(
                cluster,
                "R10-1_case_passthrough",
                "SELECT id, CASE WHEN id = 1 THEN s_c ELSE s_alt END FROM reg_r10_coll ORDER BY id;",
                require_yaap=True,
            )

        # R10-2 (#302): Branch-guarded nested EXISTS + LATERAL LIMIT with non-throwing
        #       timestamptz <> timestamp dead CASE unwraps cleanly into a build-left
        #       delim gate and preserves CASE short-circuiting for throwing regexes.
        cluster.exec_sql(
            "CREATE TABLE reg_r10_ts (id int, ts timestamp, tstz timestamptz); "
            "INSERT INTO reg_r10_ts SELECT g, "
            "TIMESTAMP '2026-01-01 00:00:00' + (g || ' hours')::interval, "
            "TIMESTAMPTZ '2026-01-01 00:00:00+00' + (g || ' hours')::interval "
            "FROM generate_series(1, 64) g; "
            "ANALYZE reg_r10_ts;"
        )
        assert_diff_equal(
            cluster,
            "R10-2A_guarded_nested_exists_lateral_limit_fast",
            "SELECT count(*) FROM reg_r10_ts AS ref_0 "
            "WHERE CASE WHEN ref_0.tstz IS NOT NULL THEN COALESCE("
            "  CASE WHEN ref_0.tstz <> (SELECT ts FROM reg_r10_ts LIMIT 1 OFFSET 1) "
            "       THEN NULL::int2 ELSE NULL::int2 END, "
            "  CASE WHEN EXISTS ("
            "    SELECT ref_0.id, ref_1.id FROM reg_r8_chunk AS ref_1 "
            "    WHERE EXISTS ("
            "      SELECT ref_0.tstz FROM reg_r8_region AS ref_2, "
            "      LATERAL (SELECT ref_0.id, ref_2.r_name FROM reg_r8_region AS ref_3 "
            "               WHERE ref_3.r_name !~* ref_1.val::text LIMIT 39) AS subq_0"
            "    ) LIMIT 101"
            "  ) THEN 1::int2 ELSE 0::int2 END"
            ") ELSE 0::int2 END = 1;",
            extra_gucs="SET statement_timeout = '5000';",
            require_yaap=True,
        )
        # Uncorrelated EXISTS inside CASE is decorrelated into a 1-row CROSS_PRODUCT
        # evaluated eagerly without PG InitPlan / PhysicalSubtreeMayThrow heuristics
        # (matching DuckDB relational decorrelation).
        assert_yaap_error(
            cluster,
            "R10-2B_uncorr_nested_exists_decorrelated_cross_product_throws",
            "SELECT count(*) FROM reg_r10_ts AS ref_0 "
            "WHERE CASE WHEN ref_0.id < 0 THEN EXISTS ("
            "  SELECT 1 FROM reg_r8_chunk AS ref_1 "
            "  WHERE EXISTS ("
            "    SELECT 1 FROM reg_r8_region AS ref_2, "
            "    LATERAL (SELECT 1 FROM reg_r8_region AS ref_3 "
            "             WHERE ref_3.r_name !~* ('[' || ref_1.val::text) LIMIT 5) AS subq_0"
            "  )"
            ") ELSE true END;",
            "invalid regular expression",
        )
        assert_diff_equal(
            cluster,
            "R10-2C_guarded_nested_exists_throw_when_true",
            "SELECT count(*) FROM reg_r10_ts AS ref_0 "
            "WHERE CASE WHEN ref_0.id > 0 THEN EXISTS ("
            "  SELECT 1 FROM reg_r8_chunk AS ref_1 "
            "  WHERE EXISTS ("
            "    SELECT 1 FROM reg_r8_region AS ref_2, "
            "    LATERAL (SELECT 1 FROM reg_r8_region AS ref_3 "
            "             WHERE ref_3.r_name !~* ('[' || ref_1.val::text) LIMIT 5) AS subq_0"
            "  )"
            ") ELSE false END;",
            require_yaap=False,
        )

        # R11-1 (#309): RelabelType between distinct EXTERNAL handles (cidr -> inet)
        #       in NULLIF over a window-derived cidr column must emit an explicit
        #       kCastReinterpret rather than mutating BoundColumnRefExpression::return_type.
        assert_diff_equal(
            cluster,
            "R11-1A_cidr_relabel_inet_window_nullif_null",
            "SELECT 1 FROM ("
            "  SELECT pg_catalog.inet_merge("
            "    CAST(NULL AS inet), "
            "    pg_catalog.max(CAST(NULL AS inet)) OVER (PARTITION BY id % 3)"
            "  ) AS c16 "
            "  FROM reg_r10_ts"
            ") subq_0 "
            "WHERE CAST(NULLIF(subq_0.c16, subq_0.c16) AS cidr) IS NULL;",
            require_yaap=True,
        )
        assert_diff_equal(
            cluster,
            "R11-1B_cidr_relabel_inet_window_nullif_nonnull",
            "SELECT count(*) FROM ("
            "  SELECT pg_catalog.inet_merge("
            "    CASE WHEN id % 2 = 0 THEN '10.0.0.1/32'::inet ELSE '10.0.0.2/32'::inet END, "
            "    CASE WHEN count(*) OVER (PARTITION BY id % 3) > 0 "
            "         THEN '10.0.0.1/32'::inet ELSE '10.0.0.3/32'::inet END"
            "  ) AS c16 "
            "  FROM reg_r10_ts"
            ") subq_0 "
            "WHERE CAST(NULLIF(subq_0.c16, '10.0.0.1/32'::inet) AS cidr) IS NOT NULL;",
            require_yaap=True,
        )

        # R11-2 (#310): name comparisons (F_NAMEEQ..F_NAMEGE) are collatable in PG
        #       and must honor input_collid (raising 42P22 on InvalidOid and using host
        #       collation rules for non-C collations, while still executing C-collation
        #       name comparisons in YAAP).
        if alt_coll:
            for tag, op in (("eq", "="), ("ne", "<>"), ("lt", "<"), ("le", "<="), ("gt", ">"), ("ge", ">=")):
                assert_diff_equal(
                    cluster,
                    f"R11-2_name_indet_42P22_{tag}",
                    f"SELECT NULL FROM reg_r10_coll "
                    f"WHERE pg_catalog.getdatabaseencoding() {op} pg_catalog.name(s_alt);",
                    require_yaap=False,
                )
            assert_diff_equal(
                cluster,
                "R11-2_name_c_coll_parity",
                "SELECT id FROM reg_r10_coll "
                "WHERE pg_catalog.name(s_c) <> pg_catalog.name('Alpha'::text COLLATE \"C\") "
                "ORDER BY id;",
                require_yaap=True,
            )

        # R11-3 (78501eed4a3d): LATERAL LIMIT over wide TOAST rows with an uncorrelated
        #       FALSE OneTimeFilter (LIMIT -> ... -> DUMMY_SCAN) must build the 1-row
        #       gate rather than materializing the TOAST lateral body under tight memory_limit.
        cluster.exec_sql(
            "CREATE TABLE reg_r11_toast (id int, val int, big_txt text); "
            "INSERT INTO reg_r11_toast SELECT g, g % 11, repeat(md5(g::text), 500) "
            "FROM generate_series(1, 200) g; "
            "CREATE TABLE reg_r11_outer (id int, grp int, payload text); "
            "INSERT INTO reg_r11_outer SELECT g, g % 7, 'p' || g FROM generate_series(1, 1024) g; "
            "ANALYZE reg_r11_toast; ANALYZE reg_r11_outer;"
        )
        assert_diff_equal(
            cluster,
            "R11-3_lateral_limit_dummy_gate_no_oom",
            "SELECT subq_0.c3 AS c0 FROM reg_r11_outer AS ref_0, "
            "LATERAL ("
            "  SELECT pg_catalog.length(ref_1.big_txt) + ref_0.grp AS c3 "
            "  FROM reg_r11_toast AS ref_1 "
            "  WHERE NULLIF("
            "    (SELECT pg_catalog.max(r_name) FROM reg_r8_region), "
            "    COALESCE((SELECT pg_catalog.min(r_name) FROM reg_r8_region), NULL::text)"
            "  ) < COALESCE("
            "    (SELECT r_name FROM reg_r8_region LIMIT 1 OFFSET 1), "
            "    (SELECT r_name FROM reg_r8_region LIMIT 1 OFFSET 2)"
            "  ) "
            "  LIMIT 164"
            ") AS subq_0;",
            extra_gucs="SET pg_yaap.memory_limit = 16; SET pg_yaap.parallel_max_workers = 2;",
            require_yaap=True,
        )

        # R11-4 (19815eb00014):
        #   A) bit_xor/bit_and/bit_or over int2/int4/int8 are non-throwing generic
        #      callbacks, so an uncorrelated ELSE (SELECT bit_xor(i2) ...) inside
        #      EXISTS does not trigger an 8M-row branch-guarded LEFT_DELIM_HASH_JOIN.
        #   B) Even when the ELSE subquery genuinely may throw (sum(i2)::int2) and
        #      a large LEFT_DELIM_HASH_JOIN + HashAggregate runs under tight memory_limit
        #      with 4 workers, HashAggregate Combine upgrades flat partitions to
        #      segment-backed recursive sub-partition spilling without DSA OOM.
        cluster.exec_sql(
            "CREATE TABLE reg_r11_ext (i2 int2); "
            "INSERT INTO reg_r11_ext VALUES (-32768), (-1), (0), (1), (42), (32767); "
            "CREATE TABLE reg_r11_a (val int); "
            "INSERT INTO reg_r11_a SELECT g FROM generate_series(1, 1025) g; "
            "CREATE TABLE reg_r11_b (val int); "
            "INSERT INTO reg_r11_b SELECT g FROM generate_series(1, 512) g; "
            "ANALYZE reg_r11_ext; ANALYZE reg_r11_a; ANALYZE reg_r11_b;"
        )
        assert_diff_equal(
            cluster,
            "R11-4A_bit_xor_nonthrowing_no_delim_explosion",
            "SELECT count(*) FROM ("
            "  SELECT NULL AS c0 FROM reg_r11_a AS ref_0 "
            "  WHERE EXISTS ("
            "    SELECT FROM reg_r11_b AS ref_1 "
            "    WHERE ref_1.val <= ref_0.val "
            "       OR CASE WHEN (SELECT i2 FROM reg_r11_ext LIMIT 1) >= ref_0.val "
            "               THEN NULL "
            "               ELSE (SELECT pg_catalog.bit_xor(i2) FROM reg_r11_ext) "
            "          END <> (SELECT i2 FROM reg_r11_ext LIMIT 1 OFFSET 2)"
            "  )"
            ") t;",
            extra_gucs=(
                "SET pg_yaap.memory_limit = 64; "
                "SET pg_yaap.parallel_max_workers = 4; "
                "SET pg_yaap.jit = 'off'; "
                "SET statement_timeout = '5000';"
            ),
            require_yaap=True,
        )
        assert_diff_equal(
            cluster,
            "R11-4B_delim_hashagg_combine_subpart_spill_no_oom",
            "SELECT count(*) FROM ("
            "  SELECT NULL AS c0 FROM reg_r11_a AS ref_0 "
            "  WHERE EXISTS ("
            "    SELECT FROM reg_r11_b AS ref_1 "
            "    WHERE ref_1.val <= ref_0.val "
            "       OR CASE WHEN (SELECT i2 FROM reg_r11_ext LIMIT 1) >= ref_0.val "
            "               THEN NULL "
            "               ELSE (SELECT pg_catalog.sum(i2)::int2 FROM reg_r11_ext) "
            "          END <> (SELECT i2 FROM reg_r11_ext LIMIT 1 OFFSET 2)"
            "  )"
            ") t;",
            extra_gucs=(
                "SET pg_yaap.memory_limit = 32; "
                "SET pg_yaap.parallel_max_workers = 4; "
                "SET pg_yaap.jit = 'off';"
            ),
            require_yaap=True,
        )

    print("force_routing_diff_regressions: ALL REGRESSIONS & EXTENSIONS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
