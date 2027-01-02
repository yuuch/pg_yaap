#!/usr/bin/env python3
"""Regression suite for all 30 compatibility and correctness bug fixes."""

import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PSQL = os.environ.get('PSQL', 'psql')
LIBRARY = Path(os.environ.get('YAAP_LIBRARY', ROOT / 'build/pg_yaap.dylib')).resolve()
PGHOST = os.environ.get('PGHOST', '/tmp')
PGPORT = os.environ.get('PGPORT', '55432')
PGUSER = os.environ.get('PGUSER', 'postgres')
PGDATABASE = os.environ.get('PGDATABASE', 'postgres')
SCHEMA = f'yaap_compat_bugfixes_{os.getpid()}'

BASE = [
    PSQL, '-X', '-U', PGUSER, '-h', PGHOST, '-p', PGPORT, '-d', PGDATABASE,
    '-qAtF', '\t', '-R', '\x1e', '-P', 'null=<<NULL>>', '-P', 'pager=off',
    '-v', 'ON_ERROR_STOP=1',
]


def quote(val):
    return "'" + str(val).replace("'", "''") + "'"


def run_sql(sql, timeout=30):
    return subprocess.run(BASE, input=sql, text=True, capture_output=True, timeout=timeout)


def checked_sql(sql, timeout=30):
    res = run_sql(sql, timeout=timeout)
    if res.returncode != 0:
        raise RuntimeError(f'psql failed:\n{res.stderr}\nSQL:\n{sql}')
    return res.stdout


def setup_prefix(workers=4, enabled=True, jit_deform=True, extra=''):
    return (
        f"LOAD {quote(LIBRARY)};\n"
        f"SET search_path TO {SCHEMA}, public;\n"
        f"SET pg_yaap.enabled = {'on' if enabled else 'off'};\n"
        "SET pg_yaap.routing_mode = 'force';\n"
        "SET pg_yaap.numeric_mode = 'bounded';\n"
        f"SET pg_yaap.parallel_max_workers = {workers};\n"
        f"SET pg_yaap.jit = {'auto' if jit_deform else 'off'};\n"
        "SET pg_yaap.memory_limit = '256MB';\n"
        "SET statement_timeout = '15s';\n"
        + extra
    )


def assert_parity(name, query, expect_yaap=True, extra_setup='', test_jit_modes=False, workers_list=(1, 4), yaap_extra_setup=''):
    expected = checked_sql(setup_prefix(workers=1, enabled=False, extra=extra_setup) + query)
    yaap_extra = extra_setup + yaap_extra_setup
    jit_modes = (True, False) if test_jit_modes else (True,)
    for jit_deform in jit_modes:
        for workers in workers_list:
            exp_res = checked_sql(
                setup_prefix(workers=workers, enabled=True, jit_deform=jit_deform, extra=yaap_extra)
                + f'EXPLAIN (COSTS OFF) {query}'
            )
            has_yaap = 'Planner: YAAP optimizer' in exp_res
            if expect_yaap is True and not has_yaap:
                raise AssertionError(
                    f'{name} (workers={workers}, jit={jit_deform}) unexpectedly fell back to PG:\n{exp_res}\nSQL:\n{query}'
                )
            if expect_yaap is False and has_yaap:
                raise AssertionError(
                    f'{name} (workers={workers}, jit={jit_deform}) unexpectedly planned by YAAP:\n{exp_res}\nSQL:\n{query}'
                )
            actual = checked_sql(
                setup_prefix(workers=workers, enabled=True, jit_deform=jit_deform, extra=yaap_extra)
                + query
            )
            if actual != expected:
                raise AssertionError(
                    f'{name} (workers={workers}, jit={jit_deform}) parity mismatch:\n'
                    f'--- expected (PG) ---\n{expected}\n'
                    f'--- actual (YAAP) ---\n{actual}\n'
                    f'SQL:\n{query}'
                )
    print(f'[PASS] {name}', flush=True)


def assert_yaap_result(name, query, expected_stdout, extra_setup='', workers_list=(1, 2)):
    for workers in workers_list:
        exp_res = checked_sql(
            setup_prefix(workers=workers, enabled=True, extra=extra_setup)
            + f'EXPLAIN (COSTS OFF) {query}'
        )
        if 'Planner: YAAP optimizer' not in exp_res:
            raise AssertionError(
                f'{name} (workers={workers}) unexpectedly fell back to PG:\n{exp_res}\nSQL:\n{query}'
            )
        actual = checked_sql(
            setup_prefix(workers=workers, enabled=True, extra=extra_setup) + query
        )
        if actual != expected_stdout:
            raise AssertionError(
                f'{name} (workers={workers}) output mismatch:\n'
                f'--- expected ---\n{expected_stdout!r}\n'
                f'--- actual (YAAP) ---\n{actual!r}\n'
                f'SQL:\n{query}'
            )
    print(f'[PASS] {name}', flush=True)


def assert_error(name, query, expected_substr, expect_yaap=None, extra_setup='', workers_list=(1, 4)):
    import re
    is_acl_error = 'permission denied' in expected_substr.lower()
    has_set_role = bool(re.search(r'(?im)^\s*SET\s+ROLE\s+', extra_setup))
    for workers in workers_list:
        if expect_yaap is not None:
            explain_setup = (
                re.sub(r'(?im)^\s*SET\s+ROLE\s+[^;]+;\s*\n?', '', extra_setup)
                if (is_acl_error and has_set_role)
                else extra_setup
            )
            exp_res = checked_sql(
                setup_prefix(workers=workers, enabled=True, extra=explain_setup)
                + f'EXPLAIN (COSTS OFF) {query}'
            )
            has_yaap = 'Planner: YAAP optimizer' in exp_res
            if expect_yaap and not has_yaap:
                raise AssertionError(f'{name} (workers={workers}) fell back to PG:\n{exp_res}')
            if not expect_yaap and has_yaap:
                raise AssertionError(f'{name} (workers={workers}) planned by YAAP:\n{exp_res}')
            if is_acl_error and has_set_role:
                unpriv_exp = run_sql(
                    setup_prefix(workers=workers, enabled=True, extra=extra_setup)
                    + f'EXPLAIN (COSTS OFF) {query}'
                )
                if unpriv_exp.returncode == 0 or expected_substr.lower() not in unpriv_exp.stderr.lower():
                    raise AssertionError(
                        f'{name} (workers={workers}) EXPLAIN as unprivileged role did not fail with "{expected_substr}":\n'
                        f'stdout={unpriv_exp.stdout}\nstderr={unpriv_exp.stderr}'
                    )
        res = run_sql(setup_prefix(workers=workers, enabled=True, extra=extra_setup) + query)
        if res.returncode == 0:
            raise AssertionError(
                f'{name} (workers={workers}) unexpectedly succeeded with:\n{res.stdout}\nSQL:\n{query}'
            )
        if expected_substr.lower() not in res.stderr.lower():
            raise AssertionError(
                f'{name} (workers={workers}) error mismatch: expected "{expected_substr}" in:\n{res.stderr}'
            )
    print(f'[PASS] {name}', flush=True)


def setup_schema():
    checked_sql(f"""
DROP SCHEMA IF EXISTS {SCHEMA} CASCADE;
CREATE SCHEMA {SCHEMA};
SET search_path TO {SCHEMA}, public;

-- Bug 1 & Bug 10: 128-bit numeric overflow
CREATE TABLE t_wrap128 (id int, grp int, v38_18 numeric(38, 18), v38_0 numeric(38, 0));
INSERT INTO t_wrap128 VALUES
  (1, 1, 90000000000000000000.000000000000000000, 90000000000000000000000000000000000000),
  (2, 1, 90000000000000000000.000000000000000000, 90000000000000000000000000000000000000),
  (3, 2, 90000000000000000000.000000000000000000, 90000000000000000000000000000000000000),
  (4, 2, 90000000000000000000.000000000000000000, 90000000000000000000000000000000000000);
CREATE TABLE t_wrap128_spec (id int, v35_0 numeric(35, 0), sp text);
INSERT INTO t_wrap128_spec VALUES
  (1, 90000000000000000000000000000000000, NULL),
  (2, 90000000000000000000000000000000000, NULL),
  (3, 0, 'Infinity'),
  (4, 0, 'NaN');

-- Bug 2: EXISTS / NOT EXISTS / IN inside OR, CASE, projection (JOIN_MARK null_aware_mark)
CREATE TABLE repro_d (k int);
INSERT INTO repro_d VALUES (1), (2), (NULL);
CREATE TABLE repro_e (k int);
INSERT INTO repro_e VALUES (1), (NULL);
CREATE TABLE repro_e_nonull (k int);
INSERT INTO repro_e_nonull VALUES (1);
CREATE TABLE repro_e_empty (k int);

-- Bug 3: Correlated scalar aggregate subqueries with non-null wrapper expressions
CREATE TABLE t_outer (id int, name text);
INSERT INTO t_outer VALUES (1, 'has_match'), (2, 'no_match'), (3, 'all_null_val'), (NULL, 'null_key');
CREATE TABLE t_inner (id int, outer_id int, subgrp int, val numeric(10, 2));
INSERT INTO t_inner VALUES (10, 1, 1, 50.00), (11, 1, 1, 70.00), (12, 3, 1, NULL);

-- Bug 4: NUMERIC string parsing (scientific notation, underscores, overflow error code)
CREATE TABLE t_num_parse (id int, txt text);
INSERT INTO t_num_parse VALUES
  (1, '1.5e2'),
  (2, '-2.5e-1'),
  (3, '+1_000.2_5e1'),
  (4, '.5e2'),
  (5, '1.e2'),
  (6, '0e100000'),
  (7, '1e-300'),
  (8, '5e-4'),
  (9, '1_2e1_0'),
  (10, NULL);

-- Bug 5: Fusing float/text/int :: numeric(p, s) casts without intermediate (18,3) rounding
CREATE TABLE t_num_cast_scale (id int, f8 float8, f4 float4, txt text, i4 int4, i8 int8);
INSERT INTO t_num_cast_scale VALUES
  (1, 1.234567, 1.23456, '1.234567', 42, 4200000000000),
  (2, -0.00049, -0.00049, '-0.00049', -7, -9223372036854775),
  (3, 10000000000000000000.0, 1234.5, '5e-5', 0, 0),
  (4, 'Infinity'::float8, '-Infinity'::float4, 'Infinity', NULL, NULL),
  (5, 'NaN'::float8, 'NaN'::float4, 'NaN', 123456, 987654321098765),
  (6, NULL, NULL, NULL, NULL, NULL),
  (7, -1.2345::float8, -1.2345::float4, '-1.2345', -12345, -123456789);

-- Bug 6: COUNT(DISTINCT float4/float8), 64->128-bit numeric arithmetic & round promotion
CREATE TABLE t_bug6_floats (id int, grp int, f8 float8, f4 float4);
INSERT INTO t_bug6_floats VALUES
  (1, 1, -0.0::float8, -0.0::float4),
  (2, 1, 0.0::float8, 0.0::float4),
  (3, 1, 1.5::float8, 1.5::float4),
  (4, 1, 'NaN'::float8, 'NaN'::float4),
  (5, 2, 'NaN'::float8, 'NaN'::float4),
  (6, 2, 'Infinity'::float8, '-Infinity'::float4),
  (7, 2, NULL, NULL);

CREATE TABLE t_bug6_arith (
  id int,
  n18_2 numeric(18, 2),
  n18_0 numeric(18, 0),
  n0_2 numeric(18, 2),
  n38_18 numeric(38, 18)
);
INSERT INTO t_bug6_arith VALUES
  (1, 100000000.00, 999999999999999999, 0.01, 12345678901234567890.000000000000000000),
  (2, 123456789012.34, 500000000000000000, 0.02, -9876543210987654321.000000000000000000),
  (3, NULL, NULL, NULL, NULL);

ANALYZE t_wrap128;
ANALYZE t_wrap128_spec;
ANALYZE repro_d;
ANALYZE repro_e;
ANALYZE repro_e_nonull;
ANALYZE repro_e_empty;
ANALYZE t_outer;
ANALYZE t_inner;
ANALYZE t_num_parse;
ANALYZE t_num_cast_scale;
ANALYZE t_bug6_floats;
ANALYZE t_bug6_arith;

-- Bug 7: ALL SubLink & non-equality correlated ANY SubLink
CREATE TABLE cse_l (id int, k int);
INSERT INTO cse_l VALUES (1, 1), (2, 2), (3, 3), (4, NULL);
CREATE TABLE cse_r (k int, v int);
INSERT INTO cse_r VALUES (1, 100), (1, 200), (2, 50), (NULL, 300);
CREATE TABLE cse_r_nullv (k int, v int);
INSERT INTO cse_r_nullv VALUES (1, 100), (1, NULL), (2, 200), (2, NULL);
CREATE TABLE w5_all_null (v int);
INSERT INTO w5_all_null VALUES (100), (NULL), (50);
ANALYZE cse_l;
ANALYZE cse_r;
ANALYZE cse_r_nullv;
ANALYZE w5_all_null;

-- Bug 8: substring(col, 1, N) IN (...) LIKE prefix rewrite wildcard escaping & UTF-8
CREATE TABLE str_edge (id int, s text, ch char(6));
INSERT INTO str_edge VALUES
  (1, 'a%b123', 'a%b   '),
  (2, 'aXb123', 'aXb   '),
  (3, 'a_b123', 'a_b   '),
  (4, 'a\\b123', 'a\\b   '),
  (5, 'abc\\', 'ab    '),
  (6, 'ab%cd_ef', 'xyz   '),
  (7, '中文ab', '中文    '),
  (8, '中_文x', '中X文   '),
  (9, '中X文y', 'xy    '),
  (10, NULL, NULL);
ANALYZE str_edge;

-- Bug 9: Window SUM(bigint) and SUM(numeric<=18) 128-bit promotion
CREATE TABLE win_of (id int, grp int, v bigint, d numeric(18, 2));
INSERT INTO win_of VALUES
  (1, 1, 5000000000000000000, 9000000000000000.00),
  (2, 1, 5000000000000000000, 9000000000000000.00),
  (3, 1, 100, 0.25),
  (4, 2, -9223372036854775807, -9000000000000000.00),
  (5, 2, -9223372036854775807, -9000000000000000.00),
  (6, 2, NULL, NULL);
ANALYZE win_of;

-- Bug 12: Window MIN/MAX on float4/float8 NaN semantics
CREATE TABLE win_float (id int, grp int, f8 float8, f4 float4);
INSERT INTO win_float VALUES
  (1, 1, 'NaN'::float8, 'NaN'::float4),
  (2, 1, 0.0::float8, 0.0::float4),
  (3, 1, 2.5::float8, 2.5::float4),
  (4, 2, 1.0::float8, 1.0::float4),
  (5, 2, 'NaN'::float8, 'NaN'::float4),
  (6, 2, 'Infinity'::float8, '-Infinity'::float4),
  (7, 2, '-Infinity'::float8, 'Infinity'::float4),
  (8, 2, NULL, NULL);
ANALYZE win_float;

-- Bug 13: SetOperationStmt colTypes / colTypmods / colCollations coercion
CREATE TABLE s1 (k int, ch char(4), ch1 char(1), num numeric(10, 2));
INSERT INTO s1 VALUES (1, 'ab  ', 'a', 1.25), (2, 'cd  ', 'c', 2.50), (3, 'ef  ', 'e', 3.75), (NULL, NULL, NULL, NULL);
CREATE TABLE s2 (k bigint, ch varchar(10), ch1 varchar(10), num numeric(18, 4));
INSERT INTO s2 VALUES (1, 'ab', 'a', 1.2500), (2, 'cd', 'c', 2.5000), (4, 'gh', 'g', 4.0000), (NULL, NULL, NULL, NULL);
CREATE TABLE s_coll (id int, s_c text COLLATE "C", s_pos text COLLATE "POSIX");
INSERT INTO s_coll VALUES (1, 'Ab', 'Ab'), (2, 'ab', 'ab');
ANALYZE s1;
ANALYZE s2;
ANALYZE s_coll;

-- Bug 14 & Bug 15: Correlated GROUP BY / HAVING & nested EXISTS
CREATE TABLE c_a (id int, k1 int, k2 int, v int);
INSERT INTO c_a VALUES (10, 1, 100, 10), (11, 2, 200, 50), (12, 2, 300, 60), (13, NULL, 400, 70);
CREATE TABLE c_b (id int, k1 int, v int);
INSERT INTO c_b VALUES (1, 1, 10), (2, 1, 20), (3, 2, 50), (4, 9, 100), (5, NULL, 70);
CREATE TABLE c_c (id int, k2 int, z int);
INSERT INTO c_c VALUES (100, 100, 10), (101, 200, 50), (102, 300, 99), (103, NULL, 70);
ANALYZE c_a;
ANALYZE c_b;
ANALYZE c_c;
""")


def teardown_schema():
    run_sql(f"""
DROP SCHEMA IF EXISTS {SCHEMA} CASCADE;
DROP ROLE IF EXISTS yaap_acl_unpriv_{os.getpid()};
DROP ROLE IF EXISTS yaap_r49517_unpriv_{os.getpid()};
DROP ROLE IF EXISTS yaap_r49844_unpriv_{os.getpid()};
""")


def test_bug1():
    # Exceeding INT128_MAX must raise out-of-range rather than silently wrapping to negative or positive.
    assert_error(
        'bug1_sum_v38_18_overflow',
        'SELECT SUM(v38_18) FROM t_wrap128 WHERE id <= 2;',
        'out of range',
        expect_yaap=True,
    )
    assert_error(
        'bug1_sum_v38_0_overflow_2rows',
        'SELECT SUM(v38_0) FROM t_wrap128 WHERE id <= 2;',
        'out of range',
        expect_yaap=True,
    )
    assert_error(
        'bug1_sum_v38_0_overflow_4rows_wrap_pos',
        'SELECT SUM(v38_0) FROM t_wrap128;',
        'out of range',
        expect_yaap=True,
    )
    assert_error(
        'bug1_sum_v38_0_grouped_overflow',
        'SELECT grp, SUM(v38_0) FROM t_wrap128 GROUP BY grp ORDER BY grp;',
        'out of range',
        expect_yaap=True,
    )
    assert_error(
        'bug1_avg_v38_0_overflow',
        'SELECT AVG(v38_0) FROM t_wrap128 WHERE id <= 2;',
        'out of range',
        expect_yaap=True,
    )
    # Dense small-group fast path (distinct <= 64) overflow
    assert_error(
        'bug1_avg_v38_0_grouped_overflow',
        'SELECT grp, AVG(v38_0) FROM t_wrap128 GROUP BY grp ORDER BY grp;',
        'out of range',
        expect_yaap=True,
    )
    # Infinity and NaN still dominate finite overflow per PostgreSQL
    assert_parity(
        'bug1_inf_beats_overflow',
        "SELECT SUM(CASE WHEN sp IS NOT NULL THEN sp::numeric ELSE v35_0 END), "
        "AVG(CASE WHEN sp IS NOT NULL THEN sp::numeric ELSE v35_0 END) FROM t_wrap128_spec WHERE id <= 3;",
        expect_yaap=True,
    )
    assert_parity(
        'bug1_nan_beats_overflow',
        "SELECT SUM(CASE WHEN sp IS NOT NULL THEN sp::numeric ELSE v35_0 END), "
        "AVG(CASE WHEN sp IS NOT NULL THEN sp::numeric ELSE v35_0 END) FROM t_wrap128_spec;",
        expect_yaap=True,
    )


def test_bug2():
    assert_parity(
        'bug2_or_not_exists_with_nulls',
        'SELECT k FROM repro_d d WHERE d.k = 99 OR NOT EXISTS (SELECT 1 FROM repro_e e WHERE e.k = d.k) ORDER BY k NULLS LAST;',
        expect_yaap=True,
    )
    assert_parity(
        'bug2_or_exists_with_nulls',
        'SELECT k FROM repro_d d WHERE d.k = 2 OR EXISTS (SELECT 1 FROM repro_e e WHERE e.k = d.k) ORDER BY k NULLS LAST;',
        expect_yaap=True,
    )
    assert_parity(
        'bug2_proj_exists_with_nulls',
        'SELECT d.k, EXISTS (SELECT 1 FROM repro_e e WHERE e.k = d.k) FROM repro_d d ORDER BY d.k NULLS LAST;',
        expect_yaap=True,
    )
    assert_parity(
        'bug2_case_not_exists_with_nulls',
        "SELECT d.k, CASE WHEN NOT EXISTS (SELECT 1 FROM repro_e e WHERE e.k = d.k) THEN 'miss' ELSE 'hit' END "
        'FROM repro_d d ORDER BY d.k NULLS LAST;',
        expect_yaap=True,
    )
    assert_parity(
        'bug2_or_not_exists_empty_inner',
        'SELECT k FROM repro_d d WHERE d.k = 99 OR NOT EXISTS (SELECT 1 FROM repro_e_empty e WHERE e.k = d.k) ORDER BY k NULLS LAST;',
        expect_yaap=True,
    )
    assert_parity(
        'bug2_or_not_in_preserves_3valued_null',
        'SELECT k FROM repro_d d WHERE d.k = 99 OR d.k NOT IN (SELECT e.k FROM repro_e e) ORDER BY k NULLS LAST;',
        expect_yaap=True,
    )
    assert_parity(
        'bug2_proj_in_preserves_3valued_null',
        'SELECT d.k, d.k IN (SELECT e.k FROM repro_e e) FROM repro_d d ORDER BY d.k NULLS LAST;',
        expect_yaap=True,
    )
    assert_parity(
        'bug2_in_is_false_with_nulls',
        'SELECT d.k FROM repro_d d WHERE (d.k IN (SELECT e.k FROM repro_e e)) IS FALSE ORDER BY d.k NULLS LAST;',
        expect_yaap=True,
    )
    assert_parity(
        'bug2_proj_in_nonull_inner',
        'SELECT d.k, d.k IN (SELECT e.k FROM repro_e_nonull e) FROM repro_d d ORDER BY d.k NULLS LAST;',
        expect_yaap=True,
    )


def test_bug3():
    # Raw COALESCE(SUM(val), 0): YAAP outputs scale-aligned '0.00' (By-Design per Section 4),
    # while numerically equal to PG's '0'. Check both numeric parity and fixed-scale parity.
    raw_q = (
        'SELECT o.id, '
        '  (SELECT COALESCE(SUM(i.val), 0) FROM t_inner i WHERE i.outer_id = o.id) AS csum, '
        '  (SELECT COUNT(*) + 10 FROM t_inner i WHERE i.outer_id = o.id) AS cplus '
        'FROM t_outer o ORDER BY o.id NULLS LAST;'
    )
    from decimal import Decimal
    pg_rows = [r.split('\t') for r in checked_sql(setup_prefix(enabled=False) + raw_q).strip('\x1e\n').split('\x1e')]
    for w in (1, 4):
        exp = checked_sql(setup_prefix(workers=w, enabled=True) + f'EXPLAIN (COSTS OFF) {raw_q}')
        assert 'Planner: YAAP optimizer' in exp, exp
        y_rows = [r.split('\t') for r in checked_sql(setup_prefix(workers=w, enabled=True) + raw_q).strip('\x1e\n').split('\x1e')]
        assert len(y_rows) == len(pg_rows) == 4
        for pr, yr in zip(pg_rows, y_rows):
            assert yr[0] == pr[0] and Decimal(yr[1]) == Decimal(pr[1]) and yr[2] == pr[2], (pr, yr)
    print('[PASS] bug3_coalesce_sum_and_count_plus_10_numeric', flush=True)

    assert_parity(
        'bug3_coalesce_sum_scaled_and_count_plus_10',
        'SELECT o.id, '
        '  (SELECT COALESCE(SUM(i.val), 0.00::numeric(10, 2)) FROM t_inner i WHERE i.outer_id = o.id) AS csum, '
        '  (SELECT COUNT(*) + 10 FROM t_inner i WHERE i.outer_id = o.id) AS cplus '
        'FROM t_outer o ORDER BY o.id NULLS LAST;',
        expect_yaap=True,
    )
    assert_parity(
        'bug3_case_when_count_eq_0',
        'SELECT o.id, '
        '  (SELECT CASE WHEN COUNT(*) = 0 THEN -1.00::numeric(10, 2) ELSE SUM(i.val) END FROM t_inner i WHERE i.outer_id = o.id) '
        'FROM t_outer o ORDER BY o.id NULLS LAST;',
        expect_yaap=True,
    )
    assert_parity(
        'bug3_sum_is_null',
        'SELECT o.id, '
        '  (SELECT SUM(i.val) IS NULL FROM t_inner i WHERE i.outer_id = o.id) '
        'FROM t_outer o ORDER BY o.id NULLS LAST;',
        expect_yaap=True,
    )
    assert_parity(
        'bug3_legitimate_null_on_match_vs_empty',
        'SELECT o.id, '
        '  (SELECT CASE WHEN SUM(i.val) > 0 THEN NULL ELSE 42 END FROM t_inner i WHERE i.outer_id = o.id) '
        'FROM t_outer o ORDER BY o.id NULLS LAST;',
        expect_yaap=True,
    )
    assert_parity(
        'bug3_wrapper_in_where',
        'SELECT o.id FROM t_outer o '
        'WHERE (SELECT COALESCE(SUM(i.val), 0) FROM t_inner i WHERE i.outer_id = o.id) = 0 '
        'ORDER BY o.id NULLS LAST;',
        expect_yaap=True,
    )
    # Subquery WITH GROUP BY returns 0 rows -> scalar subquery must stay NULL
    assert_parity(
        'bug3_grouped_by_corr_scalar_subquery_stays_null',
        'SELECT o.id, '
        '  (SELECT COALESCE(SUM(i.val), 0.00::numeric(10, 2)) FROM t_inner i WHERE i.outer_id = o.id GROUP BY i.outer_id) '
        'FROM t_outer o ORDER BY o.id NULLS LAST;',
        expect_yaap=True,
    )
    grp_q = (
        'SELECT o.id, '
        '  (SELECT COALESCE(SUM(i.val), 0) FROM t_inner i WHERE i.outer_id = o.id GROUP BY i.subgrp) '
        'FROM t_outer o ORDER BY o.id NULLS LAST;'
    )
    pg_grp_rows = [r.split('\t') for r in checked_sql(setup_prefix(enabled=False) + grp_q).strip('\x1e\n').split('\x1e')]
    for w in (1, 4):
        exp = checked_sql(setup_prefix(workers=w, enabled=True) + f'EXPLAIN (COSTS OFF) {grp_q}')
        assert 'Planner: YAAP optimizer' in exp, exp
        y_grp_rows = [r.split('\t') for r in checked_sql(setup_prefix(workers=w, enabled=True) + grp_q).strip('\x1e\n').split('\x1e')]
        assert len(y_grp_rows) == len(pg_grp_rows) == 4
        for pr, yr in zip(pg_grp_rows, y_grp_rows):
            assert yr[0] == pr[0], (pr, yr)
            if pr[1] == '<<NULL>>':
                assert yr[1] == '<<NULL>>', (pr, yr)
            else:
                assert Decimal(yr[1]) == Decimal(pr[1]), (pr, yr)
    print('[PASS] bug3_grouped_by_noncorr_fallback', flush=True)
    # Item 18's FlattenDependentJoinWithDelimGet supports outer column references in the wrapper projection
    assert_parity(
        'bug3_wrapper_refs_outer_col_fallback',
        'SELECT o.id, '
        '  (SELECT COALESCE(SUM(i.val), o.id::numeric(10, 2)) FROM t_inner i WHERE i.outer_id = o.id) '
        'FROM t_outer o ORDER BY o.id NULLS LAST;',
        expect_yaap=True,
    )


def test_bug4():
    pg_ver = int(checked_sql('SHOW server_version_num;').strip())
    # Underscore digit separators in numeric strings were introduced in PostgreSQL 16.
    num_12_2_ids = '(1, 2, 3, 4, 5, 6, 10)' if pg_ver >= 160000 else '(1, 2, 4, 5, 6, 10)'
    assert_parity(
        'bug4_scientific_and_underscores_num_12_2',
        f'SELECT id, txt::numeric(12, 2) FROM t_num_parse WHERE id IN {num_12_2_ids} ORDER BY id;',
        expect_yaap=True,
    )
    assert_parity(
        'bug4_scientific_underflow_round_num_18_3',
        'SELECT id, txt::numeric(18, 3) FROM t_num_parse WHERE id IN (1, 2, 6, 7, 8, 10) ORDER BY id;',
        expect_yaap=True,
    )
    # Unconstrained ::numeric defaults to numeric(18, 3) in YAAP (by-design scale=3)
    for workers in (1, 4):
        q = 'SELECT id, txt::numeric FROM t_num_parse WHERE id IN (1, 2, 6, 7, 8, 10) ORDER BY id;'
        exp_res = checked_sql(setup_prefix(workers=workers, enabled=True) + f'EXPLAIN (COSTS OFF) {q}')
        if 'Planner: YAAP optimizer' not in exp_res:
            raise AssertionError(f'bug4_unconstrained_numeric unexpectedly fell back:\n{exp_res}')
        actual = checked_sql(setup_prefix(workers=workers, enabled=True) + q)
        expected_18_3 = checked_sql(
            setup_prefix(workers=1, enabled=False)
            + 'SELECT id, txt::numeric(18, 3) FROM t_num_parse WHERE id IN (1, 2, 6, 7, 8, 10) ORDER BY id;'
        )
        if actual != expected_18_3:
            raise AssertionError(f'bug4_unconstrained_numeric mismatch:\n{actual}\nvs\n{expected_18_3}')
    print('[PASS] bug4_unconstrained_numeric_scale_18_3', flush=True)
    if pg_ver >= 160000:
        assert_parity(
            'bug4_exponent_underscores_num_20_2',
            'SELECT id, txt::numeric(20, 2) FROM t_num_parse WHERE id = 9;',
            expect_yaap=True,
        )
    assert_error(
        'bug4_exponent_overflow_error',
        "SELECT (CASE WHEN id > 0 THEN '0e99999999999' END)::numeric FROM t_num_parse WHERE id = 1;",
        'overflows numeric format',
        expect_yaap=True,
    )
    assert_error(
        'bug4_invalid_underscore_syntax',
        "SELECT (CASE WHEN id > 0 THEN '1_.5' END)::numeric FROM t_num_parse WHERE id = 1;",
        'invalid input syntax',
        expect_yaap=True,
    )
    assert_error(
        'bug4_trailing_garbage_syntax',
        "SELECT (CASE WHEN id > 0 THEN '0e99999999999abc' END)::numeric FROM t_num_parse WHERE id = 1;",
        'invalid input syntax',
        expect_yaap=True,
    )


def test_bug5():
    assert_parity(
        'bug5_float8_to_numeric_10_5',
        'SELECT id, f8::numeric(10, 5) FROM t_num_cast_scale WHERE id IN (1, 2, 5, 6) ORDER BY id;',
        expect_yaap=True,
    )
    assert_parity(
        'bug5_large_float8_to_numeric_25_2',
        'SELECT id, f8::numeric(25, 2) FROM t_num_cast_scale WHERE id != 4 ORDER BY id;',
        expect_yaap=True,
    )
    assert_parity(
        'bug5_float4_to_numeric_10_5',
        'SELECT id, f4::numeric(10, 5) FROM t_num_cast_scale WHERE id IN (1, 2, 5, 6) ORDER BY id;',
        expect_yaap=True,
    )
    assert_parity(
        'bug5_text_to_numeric_10_5',
        'SELECT id, txt::numeric(10, 5) FROM t_num_cast_scale WHERE id != 4 ORDER BY id;',
        expect_yaap=True,
    )
    assert_parity(
        'bug5_int_to_numeric_scaled',
        'SELECT id, i4::numeric(12, 4), i8::numeric(24, 2) FROM t_num_cast_scale ORDER BY id;',
        expect_yaap=True,
    )
    # Explicitly constrained double cast must NOT fuse: rounds at (10, 2) first, then (10, 4)
    assert_parity(
        'bug5_nested_constrained_no_fuse',
        'SELECT id, (f8::numeric(10, 2))::numeric(10, 4), (txt::numeric(10, 2))::numeric(10, 4) '
        'FROM t_num_cast_scale WHERE id IN (1, 2, 6) ORDER BY id;',
        expect_yaap=True,
    )
    # Double-rounding regression: -1.2345::numeric(10, 2) must round once to -1.23, not -1.24
    assert_parity(
        'bug5_no_double_rounding_neg_1_2345',
        'SELECT id, f4::numeric(10, 2), f8::numeric(10, 2), txt::numeric(10, 2) '
        'FROM t_num_cast_scale WHERE id = 7;',
        expect_yaap=True,
    )


def test_bug6():
    assert_parity(
        'bug6_count_distinct_float8_float4_ungrouped',
        'SELECT COUNT(DISTINCT f8), COUNT(DISTINCT f4) FROM t_bug6_floats;',
        expect_yaap=True,
    )
    assert_parity(
        'bug6_count_distinct_float8_float4_grouped',
        'SELECT grp, COUNT(DISTINCT f8), COUNT(DISTINCT f4) FROM t_bug6_floats GROUP BY grp ORDER BY grp;',
        expect_yaap=True,
    )
    assert_parity(
        'bug6_numeric_18_arith_promote_128bit',
        'SELECT id, n18_2 * n18_2, n18_0 * 20::numeric(18, 0), n18_0 + n18_0, (n18_0 / n0_2)::numeric(28, 2) '
        'FROM t_bug6_arith ORDER BY id;',
        expect_yaap=True,
    )
    assert_parity(
        'bug6_numeric_round_promote_128bit_and_huge_neg_digits',
        'SELECT id, round(n18_0, 5), round(n18_0, -1), round(n38_18, -14), round(n38_18, -21), round(n38_18, -40) '
        'FROM t_bug6_arith ORDER BY id;',
        expect_yaap=True,
    )
    assert_parity(
        'bug6_numeric_round_special_values',
        "SELECT id, round((sp || '')::numeric, 5) FROM t_wrap128_spec WHERE sp IS NOT NULL ORDER BY id;",
        expect_yaap=True,
    )


def test_bug7():
    assert_parity(
        'bug7_corr_all_lt_150',
        'SELECT l.id FROM cse_l l WHERE 150 < ALL (SELECT r.v FROM cse_r r WHERE r.k = l.k) ORDER BY l.id;',
        expect_yaap=True,
    )
    assert_parity(
        'bug7_corr_all_eq_50',
        'SELECT l.id FROM cse_l l WHERE 50 = ALL (SELECT r.v FROM cse_r r WHERE r.k = l.k) ORDER BY l.id;',
        expect_yaap=True,
    )
    assert_parity(
        'bug7_corr_all_ge_gt_ne',
        'SELECT l.id FROM cse_l l '
        'WHERE 150 >= ALL (SELECT r.v FROM cse_r r WHERE r.k = l.k) '
        '  AND 150 > ALL (SELECT r.v FROM cse_r r WHERE r.k = l.k) '
        '  AND 999 <> ALL (SELECT r.v FROM cse_r r WHERE r.k = l.k) '
        'ORDER BY l.id;',
        expect_yaap=True,
    )
    assert_parity(
        'bug7_corr_all_with_null_values',
        'SELECT l.id FROM cse_l l WHERE 150 > ALL (SELECT r.v FROM cse_r_nullv r WHERE r.k = l.k) ORDER BY l.id;',
        expect_yaap=True,
    )
    assert_parity(
        'bug7_corr_not_all_with_null_values',
        'SELECT l.id FROM cse_l l WHERE NOT (150 > ALL (SELECT r.v FROM cse_r_nullv r WHERE r.k = l.k)) ORDER BY l.id;',
        expect_yaap=True,
    )
    assert_parity(
        'bug7_corr_all_both_sides_expr',
        'SELECT l.id FROM cse_l l WHERE l.id * 100 < ALL (SELECT r.v + 1 FROM cse_r r WHERE r.k = l.k) ORDER BY l.id;',
        expect_yaap=True,
    )
    assert_parity(
        'bug7_uncorr_all_with_null_no_dups',
        'SELECT l.id FROM cse_l l WHERE l.id <= 2 AND 150 > ALL (SELECT r.v FROM w5_all_null r) ORDER BY l.id;',
        expect_yaap=True,
    )
    assert_parity(
        'bug7_uncorr_not_all_with_null',
        'SELECT l.id FROM cse_l l WHERE l.id <= 2 AND NOT (20 > ALL (SELECT r.v FROM w5_all_null r)) ORDER BY l.id;',
        expect_yaap=True,
    )
    assert_parity(
        'bug7_uncorr_not_all_unknown_with_null',
        'SELECT l.id FROM cse_l l WHERE l.id <= 2 AND NOT (150 > ALL (SELECT r.v FROM w5_all_null r)) ORDER BY l.id;',
        expect_yaap=True,
    )
    assert_parity(
        'bug7_corr_noneq_any',
        'SELECT l.id FROM cse_l l WHERE 150 > ANY (SELECT r.v FROM cse_r r WHERE r.k = l.k) ORDER BY l.id;',
        expect_yaap=True,
    )
    assert_parity(
        'bug7_corr_not_noneq_any',
        'SELECT l.id FROM cse_l l WHERE NOT (150 > ANY (SELECT r.v FROM cse_r_nullv r WHERE r.k = l.k)) ORDER BY l.id;',
        expect_yaap=True,
    )
    assert_parity(
        'bug7_corr_noneq_any_proj_outer_ref',
        'SELECT l.id FROM cse_l l WHERE l.id * 100 > ANY (SELECT r.v + 1 FROM cse_r r WHERE r.k = l.k) ORDER BY l.id;',
        expect_yaap=True,
    )
    assert_parity(
        'bug7_all_outside_top_where_fallback',
        'SELECT l.id FROM cse_l l WHERE l.id = 3 OR 150 < ALL (SELECT r.v FROM cse_r r WHERE r.k = l.k) ORDER BY l.id;',
        expect_yaap=False,
    )


def test_bug8():
    assert_parity(
        'bug8_prefix_in_percent_escaped',
        "SELECT id, s FROM str_edge WHERE substring(s, 1, 3) IN ('a%b', 'xyz') ORDER BY id;",
        expect_yaap=True,
    )
    assert_parity(
        'bug8_prefix_in_underscore_escaped',
        "SELECT id, s FROM str_edge WHERE substring(s, 1, 3) IN ('a_b', 'xyz') ORDER BY id;",
        expect_yaap=True,
    )
    assert_parity(
        'bug8_prefix_in_backslash_escaped',
        r"SELECT id, s FROM str_edge WHERE substring(s, 1, 3) IN ('a\b', 'xyz') ORDER BY id;",
        expect_yaap=True,
    )
    assert_parity(
        'bug8_prefix_in_utf8_multibyte',
        "SELECT id, s FROM str_edge WHERE substring(s, 1, 3) IN ('中文a', '中_文', 'xyz') ORDER BY id;",
        expect_yaap=True,
    )
    assert_parity(
        'bug8_prefix_in_bpchar_no_unsafe_unwrap',
        "SELECT id, ch FROM str_edge WHERE substring(ch, 1, 2) IN ('ab', 'xy') ORDER BY id;",
        expect_yaap=True,
    )
    assert_parity(
        'bug8_prefix_not_in_wildcards',
        r"SELECT id, s FROM str_edge WHERE substring(s, 1, 3) NOT IN ('a%b', 'a_b', 'a\b') ORDER BY id;",
        expect_yaap=True,
    )


def test_bug9():
    assert_parity(
        'bug9_window_sum_bigint_and_dec18_running',
        'SELECT id, '
        '  SUM(v) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS s_i8, '
        '  SUM(d) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS s_dec, '
        '  SUM(v) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) + 1 AS s_plus_1 '
        'FROM win_of ORDER BY id;',
        expect_yaap=True,
    )
    assert_parity(
        'bug9_window_sum_bigint_and_dec18_full_and_sliding',
        'SELECT id, '
        '  SUM(v) OVER (PARTITION BY grp) AS s_full, '
        '  SUM(d) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN 1 PRECEDING AND CURRENT ROW) AS s_slide '
        'FROM win_of ORDER BY id;',
        expect_yaap=True,
    )


def test_bug10():
    assert_error(
        'bug10_window_sum_v38_18_full_overflow',
        'SELECT id, SUM(v38_18) OVER () FROM t_wrap128 WHERE id <= 2 ORDER BY id;',
        'out of range',
        expect_yaap=True,
    )
    assert_error(
        'bug10_window_sum_v38_0_running_overflow',
        'SELECT id, SUM(v38_0) OVER (ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) FROM t_wrap128;',
        'out of range',
        expect_yaap=True,
    )
    assert_error(
        'bug10_window_sum_v38_0_4row_wrap_overflow',
        'SELECT id, SUM(v38_0) OVER () FROM t_wrap128 ORDER BY id;',
        'out of range',
        expect_yaap=True,
    )
    assert_error(
        'bug10_window_sum_v38_0_sliding_overflow',
        'SELECT id, SUM(v38_0) OVER (ORDER BY id ROWS BETWEEN 1 PRECEDING AND CURRENT ROW) FROM t_wrap128;',
        'out of range',
        expect_yaap=True,
    )
    assert_error(
        'bug10_window_avg_v38_0_overflow',
        'SELECT id, AVG(v38_0) OVER () FROM t_wrap128 ORDER BY id;',
        'out of range',
        expect_yaap=True,
    )
    assert_parity(
        'bug10_window_inf_beats_overflow',
        "SELECT id, "
        "  SUM(CASE WHEN sp IS NULL THEN v35_0 ELSE (sp || '')::numeric END) OVER () "
        "FROM t_wrap128_spec WHERE id <= 3 ORDER BY id;",
        expect_yaap=True,
    )
    assert_parity(
        'bug10_window_nan_beats_overflow',
        "SELECT id, "
        "  SUM(CASE WHEN sp IS NULL THEN v35_0 ELSE (sp || '')::numeric END) OVER () "
        "FROM t_wrap128_spec ORDER BY id;",
        expect_yaap=True,
    )


def test_bug11():
    assert_error(
        'bug11_like_trailing_escape_error',
        r"SELECT id, s LIKE 'abc\' FROM str_edge WHERE id = 5;",
        'must not end with escape character',
        expect_yaap=True,
    )
    assert_error(
        'bug11_like_percent_underscore_trailing_escape_error',
        r"SELECT id, s LIKE '%_\' FROM str_edge WHERE id = 5;",
        'must not end with escape character',
        expect_yaap=True,
    )
    assert_error(
        'bug11_not_like_trailing_escape_error',
        r"SELECT id, s NOT LIKE 'abc\' FROM str_edge WHERE id = 5;",
        'must not end with escape character',
        expect_yaap=True,
    )
    assert_error(
        'bug11_ilike_trailing_escape_error',
        r"SELECT id, s ILIKE 'ABC\' FROM str_edge WHERE id = 5;",
        'must not end with escape character',
        expect_yaap=True,
    )
    assert_parity(
        'bug11_like_trailing_escape_false_and_null_and_shortcircuit',
        r"SELECT id, "
        r"  s LIKE 'b\' AS no_match_prefix, "
        r"  '' LIKE '\' AS empty_pat, "
        r"  (CASE WHEN id = 1 THEN s LIKE 'a%' ELSE (CASE WHEN id = 10 THEN s LIKE '\' ELSE false END) END) AS null_and_sc "
        r"FROM str_edge WHERE id IN (1, 10) ORDER BY id;",
        expect_yaap=True,
    )
    assert_parity(
        'bug11_case_false_shortcircuit_like_trailing_escape',
        r"SELECT id, CASE WHEN id = 999 THEN s LIKE 'abc\' ELSE false END FROM str_edge ORDER BY id;",
        expect_yaap=True,
    )


def test_bug12():
    assert_parity(
        'bug12_window_minmax_float_nan_first_full_and_running',
        'SELECT id, '
        '  MIN(f8) OVER (PARTITION BY grp), '
        '  MAX(f8) OVER (PARTITION BY grp), '
        '  MIN(f4) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW), '
        '  MAX(f4) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) '
        'FROM win_float ORDER BY id;',
        expect_yaap=True,
    )
    assert_parity(
        'bug12_window_minmax_float_sliding_frame',
        'SELECT id, '
        '  MIN(f8) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING), '
        '  MAX(f4) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING) '
        'FROM win_float ORDER BY id;',
        expect_yaap=True,
    )


def test_bug13():
    # Common type is bpchar; representative choice ('ab  ' vs 'ab') is implementation-defined,
    # so normalize via rtrim(ch) for UNION while checking deduplication and raw varchar UNION char verbatim.
    assert_parity(
        'bug13_union_bpchar_varchar_and_int4_int8',
        'SELECT k, rtrim(ch) AS ch FROM (SELECT k, ch FROM s1 UNION SELECT k, ch FROM s2) u ORDER BY k NULLS LAST, ch NULLS LAST;',
        expect_yaap=True,
    )
    assert_parity(
        'bug13_union_varchar_bpchar_verbatim',
        'SELECT k, ch FROM s2 UNION SELECT k, ch FROM s1 ORDER BY k NULLS LAST, ch NULLS LAST;',
        expect_yaap=True,
    )
    assert_parity(
        'bug13_union_char1_varchar_both_orders',
        'SELECT k, ch1 FROM s1 UNION SELECT k, ch1 FROM s2 ORDER BY 1 NULLS LAST, 2 NULLS LAST;',
        expect_yaap=True,
    )
    assert_parity(
        'bug13_union_varchar_char1_both_orders',
        'SELECT k, ch1 FROM s2 UNION SELECT k, ch1 FROM s1 ORDER BY 1 NULLS LAST, 2 NULLS LAST;',
        expect_yaap=True,
    )
    assert_parity(
        'bug13_union_all_bpchar_varchar',
        "SELECT src, k, ch FROM (SELECT 1 AS src, k, ch FROM s1 UNION ALL SELECT 2 AS src, k, ch FROM s2) u ORDER BY k NULLS LAST, ch NULLS LAST, src;",
        expect_yaap=True,
    )
    assert_parity(
        'bug13_intersect_bpchar_varchar_with_nulls',
        'SELECT k, ch FROM s1 INTERSECT SELECT k, ch FROM s2 ORDER BY k NULLS LAST, ch NULLS LAST;',
        expect_yaap=True,
    )
    assert_parity(
        'bug13_except_bpchar_varchar_with_nulls',
        'SELECT k, ch FROM s1 EXCEPT SELECT k, ch FROM s2 ORDER BY k NULLS LAST, ch NULLS LAST;',
        expect_yaap=True,
    )
    assert_parity(
        'bug13_union_numeric_scale_and_grouping_sets',
        'SELECT k, rtrim(ch) AS ch, ROUND(num, 4) FROM (SELECT k, ch, num FROM s1 UNION SELECT k, ch, num FROM s2) u ORDER BY k NULLS LAST, ch NULLS LAST, 3 NULLS LAST;',
        expect_yaap=True,
    )
    # Explicit collation conflict in SetOperationStmt has colCollations[i] == InvalidOid -> clean PG parity
    assert_error(
        'bug13_union_collation_conflict_fallback',
        'SELECT s_c FROM s_coll UNION SELECT s_pos FROM s_coll ORDER BY 1 NULLS LAST;',
        'collation mismatch',
    )
    assert_parity(
        'bug13_union_all_collation_conflict_order',
        'SELECT s_c COLLATE "C" AS s FROM (SELECT s_c FROM s_coll UNION ALL SELECT s_pos FROM s_coll) u ORDER BY 1;',
        expect_yaap=True,
    )
    assert_parity(
        'bug13_3way_union_coercion',
        'SELECT k, rtrim(ch) AS ch FROM (SELECT k, ch FROM s1 UNION SELECT k, ch FROM s2 UNION SELECT k, ch FROM s1) u ORDER BY k NULLS LAST, ch NULLS LAST;',
        expect_yaap=True,
    )
    assert_parity(
        'bug13_grouping_sets_regression_smoke',
        'SELECT GROUPING(k, ch) AS g, k, ch, COUNT(*) FROM s1 GROUP BY GROUPING SETS ((k, ch), (k), ()) ORDER BY k NULLS LAST, ch NULLS LAST, g;',
        expect_yaap=True,
    )


def test_bug14():
    assert_parity(
        'bug14_having_exists',
        'SELECT b.k1, COUNT(*) FROM c_b b GROUP BY b.k1 HAVING EXISTS (SELECT 1 FROM c_a a WHERE a.k1 = b.k1) ORDER BY b.k1 NULLS LAST;',
        expect_yaap=True,
    )
    assert_parity(
        'bug14_having_not_exists',
        'SELECT b.k1, COUNT(*) FROM c_b b GROUP BY b.k1 HAVING NOT EXISTS (SELECT 1 FROM c_a a WHERE a.k1 = b.k1) ORDER BY b.k1 NULLS LAST;',
        expect_yaap=True,
    )
    assert_parity(
        'bug14_having_count_gt_corr_scalar_agg',
        'SELECT b.k1, COUNT(*) FROM c_b b GROUP BY b.k1 HAVING COUNT(*) > (SELECT COUNT(*) FROM c_a a WHERE a.k1 = b.k1) ORDER BY b.k1 NULLS LAST;',
        expect_yaap=True,
    )
    assert_parity(
        'bug14_having_sum_in_subquery',
        'SELECT b.k1, SUM(b.v) FROM c_b b GROUP BY b.k1 HAVING SUM(b.v) IN (SELECT a.v FROM c_a a) ORDER BY b.k1 NULLS LAST;',
        expect_yaap=True,
    )
    assert_parity(
        'bug14_select_corr_groupby_scalar_agg',
        'SELECT b.k1, COUNT(*), (SELECT COUNT(*) FROM c_a a WHERE a.k1 = b.k1) AS a_cnt FROM c_b b GROUP BY b.k1 ORDER BY b.k1 NULLS LAST;',
        expect_yaap=True,
    )
    assert_parity(
        'bug14_having_corr_expr_groupby_col',
        'SELECT b.k1, COUNT(*) FROM c_b b GROUP BY b.k1 HAVING EXISTS (SELECT 1 FROM c_a a WHERE a.k1 = b.k1 + 1) ORDER BY 1 NULLS LAST;',
        expect_yaap=True,
    )
    assert_parity(
        'bug14_grouping_sets_having_exists',
        'SELECT GROUPING(b.k1) AS g, b.k1, COUNT(*) FROM c_b b GROUP BY GROUPING SETS ((b.k1), ()) HAVING EXISTS (SELECT 1 FROM c_a a WHERE a.k1 = b.k1) ORDER BY 1, 2 NULLS LAST;',
        expect_yaap=None,
    )
    assert_parity(
        'bug14_having_outer_agg_inside_subquery_fallback',
        'SELECT b.k1 FROM c_b b GROUP BY b.k1 HAVING EXISTS (SELECT 1 FROM c_a a GROUP BY a.k1 HAVING COUNT(*) = COUNT(b.v)) ORDER BY b.k1 NULLS LAST;',
        expect_yaap=False,
    )


def test_bug15():
    # Multi-level nested EXISTS referencing outer + middle must either execute accurately
    # on YAAP or cleanly fall back to PG — never crash or return wrong rows.
    assert_parity(
        'bug15_nested_exists_cross_level_corr',
        'SELECT a.id FROM c_a a WHERE EXISTS ('
        '  SELECT 1 FROM c_b b WHERE b.k1 = a.k1 '
        '    AND EXISTS (SELECT 1 FROM c_c c WHERE c.k2 = a.k2 AND c.z = b.v)'
        ') ORDER BY a.id;',
        expect_yaap=True,
    )
    assert_parity(
        'bug15_nested_or_exists_mark_join_cross_level_corr',
        'SELECT a.id FROM c_a a WHERE EXISTS ('
        '  SELECT 1 FROM c_b b WHERE b.k1 = a.k1 '
        '    AND (EXISTS (SELECT 1 FROM c_c c WHERE c.k2 = a.k2 AND c.z = b.v) OR b.v = 999)'
        ') ORDER BY a.id;',
        expect_yaap=True,
    )
    assert_parity(
        'bug15_nested_exists_chain_single_level_corr',
        'SELECT a.id FROM c_a a WHERE EXISTS ('
        '  SELECT 1 FROM c_b b WHERE b.k1 = a.k1 '
        '    AND EXISTS (SELECT 1 FROM c_c c WHERE c.z = b.v)'
        ') ORDER BY a.id;',
        expect_yaap=True,
    )
    assert_parity(
        'bug15_nested_scalar_count_in_exists_same_level',
        'SELECT a.id FROM c_a a WHERE EXISTS ('
        '  SELECT 1 FROM c_b b WHERE b.k1 = a.k1 '
        '    AND (SELECT COUNT(*) FROM c_c c WHERE c.z = b.v) > 0'
        ') ORDER BY a.id;',
        expect_yaap=True,
    )
    assert_parity(
        'bug15_nested_scalar_count_delim_in_delim',
        'SELECT a.id, ('
        '  SELECT COUNT(*) FROM c_b b WHERE b.k1 = a.k1 '
        '    AND (SELECT COUNT(*) FROM c_c c WHERE c.z = b.v) > 0'
        ') AS cnt FROM c_a a ORDER BY a.id;',
        expect_yaap=True,
    )
    assert_parity(
        'bug15_nested_scalar_count_in_exists_cross_level',
        'SELECT a.id FROM c_a a WHERE EXISTS ('
        '  SELECT 1 FROM c_b b WHERE b.k1 = a.k1 '
        '    AND (SELECT COUNT(*) FROM c_c c WHERE c.k2 = a.k2 AND c.z = b.v) > 0'
        ') ORDER BY a.id;',
        expect_yaap=True,
    )


def test_bug16():
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
CREATE TABLE t_dt_cast (id int, dt date, ts timestamp);
INSERT INTO t_dt_cast VALUES
  (1, '2024-06-15', '2024-06-15 12:34:56.789'),
  (2, 'infinity', 'infinity'),
  (3, '-infinity', '-infinity'),
  (4, '4714-11-24 BC', '4714-11-24 00:00:00 BC'),
  (5, '294276-12-31', '294276-12-31 23:59:59.999999'),
  (6, NULL, NULL),
  (7, '294277-01-01', '294276-12-31 00:00:00');
""")
    assert_parity(
        'bug16_timestamp_to_date_infinity_and_edges',
        'SELECT id, ts::date, ts::date::text FROM t_dt_cast WHERE id <= 6 ORDER BY id;',
        expect_yaap=True,
    )
    assert_parity(
        'bug16_date_to_timestamp_infinity_and_edges',
        'SELECT id, dt::timestamp, dt::timestamp::text FROM t_dt_cast WHERE id <= 6 ORDER BY id;',
        expect_yaap=True,
    )
    assert_error(
        'bug16_date_to_timestamp_out_of_range',
        'SELECT id, dt::timestamp FROM t_dt_cast WHERE id = 7;',
        'out of range for timestamp',
        expect_yaap=True,
    )


def test_bug17():
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
CREATE TABLE t_flt_cast (id int, f8 float8, s_flt text);
INSERT INTO t_flt_cast VALUES
  (1, 0.0, '0.0'),
  (2, -0.0, '-0.0'),
  (3, 'NaN'::float8, '+nan'),
  (4, 'Infinity'::float8, '-nan'),
  (5, '-Infinity'::float8, '1e-45'),
  (6, 1e-45, '1e-320'),
  (7, 1e-50, '1e-400'),
  (8, 1e50, '1e400'),
  (9, 1e-320, '1e-46'),
  (10, 1.5, '0x1p0');
""")
    assert_parity(
        'bug17_valid_floats_and_subnormals_to_real_and_float8',
        'SELECT id, f8::real, s_flt::float8 FROM t_flt_cast WHERE id IN (1, 2, 3, 4, 5, 6, 10) ORDER BY id;',
        expect_yaap=True,
    )
    assert_parity(
        'bug17_text_to_real_subnormal',
        'SELECT id, s_flt::real FROM t_flt_cast WHERE id IN (1, 2, 3, 4, 5, 10) ORDER BY id;',
        expect_yaap=True,
    )
    assert_error(
        'bug17_float8_to_real_underflow',
        'SELECT id, f8::real FROM t_flt_cast WHERE id = 7;',
        'out of range',
        expect_yaap=True,
    )
    assert_error(
        'bug17_float8_to_real_overflow',
        'SELECT id, f8::real FROM t_flt_cast WHERE id = 8;',
        'out of range',
        expect_yaap=True,
    )
    assert_error(
        'bug17_text_to_float8_underflow',
        'SELECT id, s_flt::float8 FROM t_flt_cast WHERE id = 7;',
        'out of range',
        expect_yaap=True,
    )
    assert_error(
        'bug17_text_to_float8_overflow',
        'SELECT id, s_flt::float8 FROM t_flt_cast WHERE id = 8;',
        'out of range',
        expect_yaap=True,
    )
    assert_error(
        'bug17_text_to_real_underflow',
        'SELECT id, s_flt::real FROM t_flt_cast WHERE id = 9;',
        'out of range',
        expect_yaap=True,
    )


def test_bug18():
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
CREATE TABLE t_int_bool_cast (id int, s_int text, s_bool text);
INSERT INTO t_int_bool_cast VALUES
  (1, '1_000', '  tR '),
  (2, '-1_000_000', 'tRu'),
  (3, '+1_2', 'fAl'),
  (4, '  12_34_5 ', 'yE'),
  (5, '0_0', 'oF'),
  (6, '10', 'on'),
  (7, '_1', 'o'),
  (8, '1_', 'truee'),
  (9, '1__0', 'offf'),
  (10, '+_1', 'yesno'),
  (11, '1_0', NULL);
""")
    pg_ver = int(checked_sql('SHOW server_version_num;').strip())
    # Underscore digit separators in integer strings were introduced in PostgreSQL 16.
    if pg_ver >= 160000:
        assert_parity(
            'bug18_valid_int_underscores_and_bool_prefixes',
            'SELECT id, s_int::int4, s_int::int8, s_bool::bool FROM t_int_bool_cast WHERE id <= 6 ORDER BY id;',
            expect_yaap=True,
        )
        assert_parity(
            'bug18_valid_int2_underscores',
            'SELECT id, s_int::int2 FROM t_int_bool_cast WHERE id IN (1, 3, 4, 5, 6) ORDER BY id;',
            expect_yaap=True,
        )
        assert_error(
            'bug18_int2_underscore_overflow',
            'SELECT id, s_int::int2 FROM t_int_bool_cast WHERE id = 2;',
            'out of range',
            expect_yaap=True,
        )
    else:
        assert_parity(
            'bug18_valid_int_and_bool_prefixes_pg15',
            'SELECT id, s_bool::bool FROM t_int_bool_cast WHERE id <= 6 ORDER BY id;',
            expect_yaap=True,
        )
        assert_parity(
            'bug18_valid_int_no_underscore_pg15',
            'SELECT id, s_int::int4, s_int::int8, s_int::int2 FROM t_int_bool_cast WHERE id = 6;',
            expect_yaap=True,
        )
    for bad_id in (7, 8, 9, 10):
        assert_error(
            f'bug18_invalid_int_underscore_{bad_id}',
            f'SELECT id, s_int::int4 FROM t_int_bool_cast WHERE id = {bad_id};',
            'invalid input syntax',
            expect_yaap=True,
        )
        assert_error(
            f'bug18_invalid_bool_prefix_{bad_id}',
            f'SELECT id, s_bool::bool FROM t_int_bool_cast WHERE id = {bad_id};',
            'invalid input syntax',
            expect_yaap=True,
        )
    assert_error(
        'bug18_oid_rejects_underscore',
        'SELECT id, s_int::oid FROM t_int_bool_cast WHERE id = 11;',
        'invalid input syntax',
        expect_yaap=None,
    )


def test_bug19():
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
CREATE COLLATION nd_ci (provider = icu, locale = 'und-u-ks-level2', deterministic = false);
CREATE COLLATION det_icu (provider = icu, locale = 'und', deterministic = true);
CREATE TABLE t_coll (
  id int,
  grp int,
  s_nd text COLLATE nd_ci,
  s_icu text COLLATE det_icu
);
CREATE TABLE t_coll_r (
  id int,
  s_nd text COLLATE nd_ci,
  s_icu text COLLATE det_icu
);
INSERT INTO t_coll VALUES
  (1, 1, 'abc', 'abc'),
  (2, 1, 'ABC', 'ABC'),
  (3, 1, 'aBc', 'aBc'),
  (4, 2, 'café', 'cafe'),
  (5, 2, 'CAFE', 'CAFE'),
  (6, 2, NULL, NULL);
INSERT INTO t_coll_r VALUES
  (10, 'ABC', 'ABC'),
  (11, 'cafe', 'cafe'),
  (12, 'xyz', 'xyz');
""")
    assert_parity(
        'bug19_nondet_icu_hash_join_fallback',
        'SELECT l.id, r.id FROM t_coll l JOIN t_coll_r r ON l.s_nd = r.s_nd ORDER BY l.id, r.id;',
        expect_yaap=False,
    )
    assert_parity(
        'bug19_nondet_icu_groupby_fallback',
        'SELECT grp, COUNT(*) FROM t_coll GROUP BY grp, s_nd ORDER BY grp, COUNT(*);',
        expect_yaap=False,
    )
    assert_parity(
        'bug19_nondet_icu_distinct_fallback',
        'SELECT COUNT(DISTINCT s_nd) FROM t_coll;',
        expect_yaap=False,
    )
    assert_parity(
        'bug19_nondet_icu_orderby_fallback',
        'SELECT DISTINCT s_nd FROM t_coll ORDER BY s_nd NULLS LAST;',
        expect_yaap=False,
    )
    assert_parity(
        'bug19_nondet_icu_window_partition_and_minmax_fallback',
        'SELECT id, COUNT(*) OVER (PARTITION BY s_nd), MIN(s_nd) OVER (PARTITION BY grp), MAX(s_nd) OVER (PARTITION BY grp) FROM t_coll ORDER BY id;',
        expect_yaap=False,
    )
    assert_parity(
        'bug19_det_icu_hash_join_and_window_minmax_on_yaap',
        'SELECT l.id, MIN(l.s_icu) OVER (PARTITION BY l.grp), MAX(l.s_icu) OVER (PARTITION BY l.grp) '
        'FROM t_coll l JOIN t_coll_r r ON l.s_icu = r.s_icu ORDER BY l.id;',
        expect_yaap=True,
    )


def test_bug20():
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
CREATE TABLE t_time_ext (id int, tm time, ts timestamp);
INSERT INTO t_time_ext VALUES
  (1, '08:00:00', '2024-01-01 08:00:00'),
  (2, '23:59:59.123456', '2024-06-15 23:59:59.123456'),
  (3, '00:00:00.000001', '2024-06-15 00:00:00.000001'),
  (4, NULL, NULL);
""")
    assert_parity(
        'bug20_extract_time_all_units_precision',
        'SELECT id, '
        '  EXTRACT(hour FROM tm), '
        '  EXTRACT(minute FROM tm), '
        '  EXTRACT(second FROM tm), '
        '  EXTRACT(milliseconds FROM tm), '
        '  EXTRACT(microseconds FROM tm), '
        '  EXTRACT(epoch FROM tm) '
        'FROM t_time_ext ORDER BY id;',
        expect_yaap=True,
    )
    assert_parity(
        'bug20_extract_abbreviations_time_and_timestamp',
        'SELECT id, '
        '  EXTRACT(s FROM tm), EXTRACT(sec FROM tm), EXTRACT(secs FROM tm), '
        '  EXTRACT(ms FROM tm), EXTRACT(msec FROM tm), EXTRACT(msecs FROM tm), '
        '  EXTRACT(msecond FROM tm), EXTRACT(mseconds FROM tm), '
        '  EXTRACT(s FROM ts), EXTRACT(sec FROM ts), EXTRACT(secs FROM ts), '
        '  EXTRACT(ms FROM ts), EXTRACT(msec FROM ts), ROUND(EXTRACT(j FROM ts), 18) '
        'FROM t_time_ext WHERE id <= 3 ORDER BY id;',
        expect_yaap=True,
    )


def test_bug21():
    import time as _time
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
CREATE TABLE sp_big (id int, g int, pad text, pad_asc text);
INSERT INTO sp_big
SELECT i,
       i % 10,
       lpad((120001 - i)::text, 10, '0') || repeat('x', (i % 17) * 4),
       lpad(i::text, 10, '0') || repeat('y', (i % 17) * 64)
FROM generate_series(1, 120000) AS i;
""")
    for label, sql, expected_op in (
        ('topn_4096_boundary', 'SELECT id, g, pad FROM sp_big ORDER BY pad DESC, id ASC LIMIT 10 OFFSET 500;', 'TOP_N'),
        ('topn_4096_worst_case_strings', 'SELECT id, g, pad_asc FROM sp_big ORDER BY pad_asc DESC, id ASC LIMIT 20 OFFSET 3000;', 'TOP_N'),
        ('topn_5000', 'SELECT id, g, pad FROM sp_big ORDER BY pad DESC, id ASC LIMIT 10 OFFSET 5000;', 'TOP_N'),
        ('topn_50000', 'SELECT id, g, pad FROM sp_big ORDER BY pad DESC, id ASC LIMIT 10 OFFSET 50000;', 'TOP_N'),
        ('order_limit_70000', 'SELECT id, g, pad FROM sp_big ORDER BY pad DESC, id ASC LIMIT 10 OFFSET 70000;', 'ORDER_LIMIT'),
        ('order_limit_100000', 'SELECT id, g, pad FROM sp_big ORDER BY pad DESC, id ASC LIMIT 10 OFFSET 100000;', 'ORDER_LIMIT'),
    ):
        plan_out = checked_sql(setup_prefix(workers=4) + 'EXPLAIN (COSTS OFF) ' + sql)
        if expected_op not in plan_out:
            raise AssertionError(f'bug21_{label}: expected {expected_op} in EXPLAIN:\n{plan_out}')
        t0 = _time.monotonic()
        assert_parity(f'bug21_{label}', sql, expect_yaap=True)
        elapsed = _time.monotonic() - t0
        if elapsed >= 5.0:
            raise AssertionError(f'bug21_{label}: parity test took too long ({elapsed:.2f}s)')
        print(f'[INFO] bug21_{label} elapsed={elapsed:.3f}s ({expected_op})', flush=True)


def test_bug22():
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
CREATE TABLE w10_left (id int, k8 int);
CREATE TABLE w10_right (id int, k8 int);
INSERT INTO w10_left VALUES (1, 1), (2, 2), (3, 3), (4, 1);
INSERT INTO w10_right VALUES (10, 1), (20, 2), (30, 3);
""")
    assert_parity(
        'bug22_left_join_disjunctive_on',
        'SELECT l.id, r.id FROM w10_left l '
        'LEFT JOIN w10_right r ON l.k8 = r.k8 AND ((l.id = 1 AND r.id = 10) OR (l.id = 2 AND r.id = 20)) '
        'ORDER BY l.id, r.id NULLS LAST;',
        expect_yaap=True,
    )
    assert_parity(
        'bug22_right_join_disjunctive_on',
        'SELECT l.id, r.id FROM w10_left l '
        'RIGHT JOIN w10_right r ON l.k8 = r.k8 AND ((l.id = 1 AND r.id = 10) OR (l.id = 2 AND r.id = 20)) '
        'ORDER BY l.id NULLS LAST, r.id;',
        expect_yaap=True,
    )
    assert_parity(
        'bug22_full_join_disjunctive_on',
        'SELECT l.id, r.id FROM w10_left l '
        'FULL JOIN w10_right r ON l.k8 = r.k8 AND ((l.id = 1 AND r.id = 10) OR (l.id = 2 AND r.id = 20)) '
        'ORDER BY l.id NULLS LAST, r.id NULLS LAST;',
        expect_yaap=True,
    )
    assert_parity(
        'bug22_inner_join_disjunctive_on',
        'SELECT l.id, r.id FROM w10_left l '
        'JOIN w10_right r ON l.k8 = r.k8 AND ((l.id = 1 AND r.id = 10) OR (l.id = 2 AND r.id = 20)) '
        'ORDER BY l.id, r.id;',
        expect_yaap=True,
    )
    assert_parity(
        'bug22_left_join_where_preserved_and_disjunct_on_nullable',
        'SELECT l.id, r.id FROM w10_left l '
        'LEFT JOIN w10_right r ON l.k8 = r.k8 AND (r.id = 10 OR r.id = 20) '
        'WHERE l.id IN (1, 3, 4) ORDER BY l.id, r.id NULLS LAST;',
        expect_yaap=True,
    )


def test_bug23():
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
CREATE TABLE w10_rollup (id int);
INSERT INTO w10_rollup VALUES (1), (2);
CREATE TABLE w10_nd (id int, s text COLLATE nd_ci, b bpchar, b4 char(4));
INSERT INTO w10_nd VALUES
  (1, 'abc', 'a  ', 'a  '),
  (2, 'ABC', 'a', 'a'),
  (3, 'aBc', 'b ', 'b'),
  (4, 'café', 'c', 'c'),
  (5, 'CAFÉ', 'd', 'd'),
  (6, 'xyz', 'e', 'e'),
  (7, NULL, NULL, NULL);
""")
    assert_parity(
        'bug23_union_all_nondet_icu_no_static_prune',
        "SELECT * FROM ("
        "  SELECT 'abc' AS s, id FROM w10_rollup WHERE id = 1 "
        "  UNION ALL "
        "  SELECT s, id FROM w10_nd WHERE id = 6"
        ") u WHERE s = 'ABC' ORDER BY id;",
        expect_yaap=True,
    )
    assert_parity(
        'bug23_union_all_varchar_trailing_space_pruned',
        "SELECT id FROM ("
        "  SELECT 'a '::varchar AS v, id FROM w10_rollup WHERE id = 1 "
        "  UNION ALL "
        "  SELECT 'a'::varchar AS v, id + 10 AS id FROM w10_rollup WHERE id = 2"
        ") u WHERE v = 'a' ORDER BY id;",
        expect_yaap=True,
    )
    assert_parity(
        'bug23_union_all_bpchar_trailing_space_kept',
        "SELECT rtrim(b4) AS b4, id FROM ("
        "  SELECT 'a  '::char(4) AS b4, id FROM w10_rollup WHERE id = 1 "
        "  UNION ALL "
        "  SELECT 'x'::char(4) AS b4, id + 10 AS id FROM w10_rollup WHERE id = 2"
        ") u WHERE b4 = 'a'::char(4) ORDER BY id;",
        expect_yaap=True,
    )


def test_bug24():
    assert_parity(
        'bug24_nondet_icu_single_eq',
        "SELECT id FROM w10_nd WHERE s = 'ABC' ORDER BY id;",
        expect_yaap=True,
    )
    assert_parity(
        'bug24_nondet_icu_or_disjunction',
        "SELECT id FROM w10_nd WHERE s = 'ABC' OR s = 'café' ORDER BY id;",
        expect_yaap=True,
    )
    assert_parity(
        'bug24_nondet_icu_in_2_items',
        "SELECT id FROM w10_nd WHERE s IN ('ABC', 'café') ORDER BY id;",
        expect_yaap=True,
    )
    assert_parity(
        'bug24_nondet_icu_in_5_items',
        "SELECT id FROM w10_nd WHERE s IN ('ABC', 'café', 'foo', 'bar', 'baz') ORDER BY id;",
        expect_yaap=True,
    )
    assert_parity(
        'bug24_nondet_icu_join_disjunct_pushdown',
        "SELECT l.id, r.id FROM w10_nd l JOIN w10_left r ON l.id = r.id "
        "WHERE (l.s = 'ABC' AND r.k8 = 2) OR (l.s = 'café' AND r.k8 = 1) ORDER BY l.id, r.id;",
        expect_yaap=True,
    )
    assert_parity(
        'bug24_nondet_icu_transitive_join_equality',
        "SELECT l.id, r.id FROM t_coll l JOIN t_coll_r r ON l.s_nd = r.s_nd WHERE l.s_nd = 'ABC' ORDER BY l.id, r.id;",
        expect_yaap=False,
    )


def test_bug25():
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
CREATE TABLE w11_l (id int, k int, v int);
CREATE TABLE w11_r (id int, k int, grp text, v int);
INSERT INTO w11_l VALUES (1, 1, 10), (2, 2, 20), (3, 3, 30), (4, 4, 40), (5, NULL, 50);
INSERT INTO w11_r VALUES
  (10, 1, 'a', 100),
  (11, 1, 'b', 200),
  (12, 2, 'a', 50),
  (13, 2, 'a', 150),
  (14, 3, 'a', 10),
  (15, NULL, 'a', 999);
""")
    assert_parity(
        'bug25_corr_in_window_sum_over',
        'SELECT l.id FROM w11_l l '
        'WHERE l.v * 10 IN (SELECT SUM(r.v) OVER () FROM w11_r r WHERE r.k = l.k) '
        'ORDER BY l.id;',
        expect_yaap=True,
    )
    assert_parity(
        'bug25_corr_exists_window_row_number',
        'SELECT l.id FROM w11_l l '
        'WHERE EXISTS ('
        '  SELECT 1 FROM ('
        '    SELECT r.k, r.v, ROW_NUMBER() OVER (ORDER BY r.v DESC) AS rn '
        '    FROM w11_r r WHERE r.k = l.k'
        '  ) s WHERE s.rn = 1 AND s.v >= 100'
        ') ORDER BY l.id;',
        expect_yaap=True,
    )
    assert_parity(
        'bug25_corr_scalar_agg_over_window_row_number',
        'SELECT l.id, ('
        '  SELECT MAX(rn) FROM ('
        '    SELECT ROW_NUMBER() OVER (ORDER BY r.v) AS rn FROM w11_r r WHERE r.k = l.k'
        '  ) s'
        ') AS max_rn FROM w11_l l ORDER BY l.id;',
        expect_yaap=True,
    )
    assert_parity(
        'bug25_corr_window_with_existing_partition_by',
        'SELECT l.id FROM w11_l l '
        'WHERE l.v * 10 IN ('
        '  SELECT SUM(r.v) OVER (PARTITION BY r.grp) FROM w11_r r WHERE r.k = l.k'
        ') ORDER BY l.id;',
        expect_yaap=True,
    )
    assert_parity(
        'bug25_corr_window_nonequality_fallback',
        'SELECT l.id FROM w11_l l '
        'WHERE EXISTS ('
        '  SELECT 1 FROM ('
        '    SELECT ROW_NUMBER() OVER (ORDER BY r.v DESC) AS rn, r.v '
        '    FROM w11_r r WHERE r.v < l.v * 10'
        '  ) s WHERE s.rn = 1 AND s.v >= 50'
        ') ORDER BY l.id;',
        expect_yaap=True,
    )


def test_bug26():
    # Uncorrelated zero-row scalar subqueries preserve all outer rows with NULL
    # via runtime JOIN_SINGLE on YAAP.
    assert_parity(
        'bug26_uncorr_scalar_zero_row_proj',
        'SELECT l.id, (SELECT r.v FROM w11_r r WHERE r.k = 999) AS val FROM w11_l l ORDER BY l.id;',
        expect_yaap=True,
    )
    assert_parity(
        'bug26_uncorr_scalar_zero_row_coalesce',
        'SELECT l.id, COALESCE((SELECT r.v FROM w11_r r WHERE r.k = 999), -1) AS val FROM w11_l l ORDER BY l.id;',
        expect_yaap=True,
    )
    assert_parity(
        'bug26_uncorr_scalar_zero_row_where_is_null',
        'SELECT l.id FROM w11_l l WHERE (SELECT r.v FROM w11_r r WHERE r.k = 999) IS NULL ORDER BY l.id;',
        expect_yaap=True,
    )
    # Multi-row uncorrelated scalar subqueries must raise PostgreSQL cardinality error on YAAP.
    assert_error(
        'bug26_uncorr_scalar_multirow_proj_error',
        'SELECT l.id, (SELECT r.v FROM w11_r r WHERE r.k = 1) AS val FROM w11_l l ORDER BY l.id;',
        'more than one row',
        expect_yaap=True,
    )
    assert_error(
        'bug26_uncorr_scalar_multirow_where_eq_error',
        'SELECT l.id FROM w11_l l WHERE l.v * 10 = (SELECT r.v FROM w11_r r WHERE r.k = 1) ORDER BY l.id;',
        'more than one row',
        expect_yaap=True,
    )
    # Guaranteed <=1-row uncorrelated scalar subqueries (LIMIT 1 / HAVING) may produce 0 rows
    # and MUST preserve outer rows via LEFT JOIN_SINGLE on YAAP.
    assert_parity(
        'bug26_uncorr_scalar_limit1_zero_row_left_single',
        'SELECT l.id, (SELECT r.v FROM w11_r r WHERE r.k = 999 LIMIT 1) AS val FROM w11_l l ORDER BY l.id;',
        expect_yaap=True,
    )
    assert_parity(
        'bug26_uncorr_scalar_having_zero_row_left_single',
        'SELECT l.id, (SELECT SUM(r.v) FROM w11_r r HAVING SUM(r.v) < 0) AS val FROM w11_l l ORDER BY l.id;',
        expect_yaap=True,
    )


def test_bug27():
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
CREATE TABLE w12_gs (a int, b int, c int, v int);
CREATE TABLE w12_gs_empty (a int, b int, v int);
INSERT INTO w12_gs VALUES
  (1, 10, 100, 1),
  (1, 10, 200, 2),
  (1, 20, 100, 3),
  (2, 10, 100, 4),
  (2, NULL, 200, 5),
  (NULL, 10, 100, 6);
ANALYZE w12_gs;
ANALYZE w12_gs_empty;
""")
    assert_parity(
        'bug27_group_by_distinct_grouping_sets',
        'SELECT a, COUNT(*), SUM(v) FROM w12_gs GROUP BY DISTINCT GROUPING SETS ((a), (a), ()) ORDER BY a NULLS LAST, 2, 3;',
        expect_yaap=True,
    )
    assert_parity(
        'bug27_group_by_distinct_double_rollup',
        'SELECT a, b, c, SUM(v) FROM w12_gs GROUP BY DISTINCT ROLLUP(a, b), ROLLUP(a, c) '
        'ORDER BY a NULLS LAST, b NULLS LAST, c NULLS LAST, 4;',
        expect_yaap=True,
    )
    assert_parity(
        'bug27_group_by_distinct_cube_rollup',
        'SELECT a, b, SUM(v) FROM w12_gs GROUP BY DISTINCT CUBE(a, b), ROLLUP(a, b) '
        'ORDER BY a NULLS LAST, b NULLS LAST, 3;',
        expect_yaap=True,
    )
    assert_parity(
        'bug27_group_by_all_grouping_sets_preserves_dups',
        'SELECT a, COUNT(*), SUM(v) FROM w12_gs GROUP BY ALL GROUPING SETS ((a), (a), ()) ORDER BY a NULLS LAST, 2, 3;',
        expect_yaap=True,
    )
    assert_parity(
        'bug27_group_by_distinct_empty_table_grand_total',
        'SELECT COUNT(*) FROM w12_gs_empty GROUP BY DISTINCT GROUPING SETS ((), ());',
        expect_yaap=True,
    )


def test_bug28():
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
CREATE TABLE w13_dt (id int, d date);
INSERT INTO w13_dt VALUES
  (1, 'infinity'::date),
  (2, '-infinity'::date),
  (3, '2024-06-15'::date),
  (4, NULL);
ANALYZE w13_dt;
""")
    assert_parity(
        'bug28_pos_infinity_date_sub_large',
        'SELECT id, d - 10000000 FROM w13_dt WHERE id = 1;',
        expect_yaap=True,
    )
    assert_parity(
        'bug28_pos_infinity_date_add_neg_large',
        'SELECT id, d + (-10000000) FROM w13_dt WHERE id = 1;',
        expect_yaap=True,
    )
    assert_parity(
        'bug28_neg_infinity_date_add_int_max',
        'SELECT id, d + 2147483647 FROM w13_dt WHERE id = 2;',
        expect_yaap=True,
    )
    assert_parity(
        'bug28_neg_infinity_date_sub_neg_int_max',
        'SELECT id, d - (-2147483647) FROM w13_dt WHERE id = 2;',
        expect_yaap=True,
    )
    assert_parity(
        'bug28_mixed_date_sub_and_add_all_rows',
        'SELECT id, d - 1000000, d + 1000000, d + 10 FROM w13_dt ORDER BY id;',
        expect_yaap=True,
    )
    assert_parity(
        'bug28_mixed_inf_and_null_add_int_max',
        'SELECT id, d - 10000000, d + 2147483647, d - (-2147483647) FROM w13_dt WHERE id IN (1, 2, 4) ORDER BY id;',
        expect_yaap=True,
    )
    assert_error(
        'bug28_finite_date_out_of_range_error',
        'SELECT id, d + 2147483647 FROM w13_dt WHERE id = 3;',
        'out of range',
        expect_yaap=True,
    )


def test_bug29():
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
CREATE TABLE w13_dt_tz (id int, ts timestamptz);
INSERT INTO w13_dt_tz VALUES
  (1, 'infinity'::timestamptz),
  (2, '-infinity'::timestamptz),
  (3, '2024-06-15 00:00:00+00'::timestamptz),
  (4, NULL);
ANALYZE w13_dt_tz;
""")
    assert_parity(
        'bug29_sum_extract_year_inf_date',
        'SELECT SUM(EXTRACT(YEAR FROM d)) FROM w13_dt WHERE id IN (1, 3);',
        expect_yaap=True,
    )
    assert_parity(
        'bug29_extract_year_inf_date_plus_one',
        'SELECT id, EXTRACT(YEAR FROM d) + 1 FROM w13_dt ORDER BY id;',
        expect_yaap=True,
    )
    assert_parity(
        'bug29_extract_year_const_inf_date_plus_one',
        "SELECT id, EXTRACT(YEAR FROM 'infinity'::date) + 1 FROM w13_dt ORDER BY id;",
        expect_yaap=True,
    )
    assert_parity(
        'bug29_extract_year_timestamptz_inf_plus_one',
        'SELECT id, EXTRACT(YEAR FROM ts) + 1 FROM w13_dt_tz ORDER BY id;',
        expect_yaap=True,
    )
    assert_parity(
        'bug29_sum_extract_year_timestamptz_inf',
        'SELECT SUM(EXTRACT(YEAR FROM ts)) FROM w13_dt_tz WHERE id IN (1, 3);',
        expect_yaap=True,
    )


def test_bug30():
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
CREATE TABLE w13_j1 (id int, c4 char(4));
CREATE TABLE w13_j2 (id int, c6 char(6));
INSERT INTO w13_j1 VALUES (1, 'ab'), (2, 'ab  '), (3, 'x'), (4, NULL), (5, 'cd');
INSERT INTO w13_j2 VALUES (10, 'ab    '), (20, 'ab'), (30, 'y'), (40, NULL), (50, 'cd  ');
CREATE TABLE w13_bp (id int, c bpchar);
INSERT INTO w13_bp VALUES (1, 'ab'), (2, 'ab  '), (3, 'ab    '), (4, 'x');
CREATE TABLE w13_bp_minmax (id int, g int, c bpchar);
INSERT INTO w13_bp_minmax VALUES
  (1, 1, 'ab    '),
  (2, 1, 'ab' || chr(9)),
  (3, 1, 'ab'),
  (4, 2, '  '),
  (5, 2, '    '),
  (6, 2, 'a');
ANALYZE w13_j1;
ANALYZE w13_j2;
ANALYZE w13_bp;
ANALYZE w13_bp_minmax;
""")
    assert_parity(
        'bug30_char4_char6_inner_join',
        'SELECT a.id, b.id FROM w13_j1 a JOIN w13_j2 b ON a.c4 = b.c6 ORDER BY a.id, b.id;',
        expect_yaap=True,
    )
    assert_parity(
        'bug30_char4_char6_left_join',
        'SELECT a.id, b.id FROM w13_j1 a LEFT JOIN w13_j2 b ON a.c4 = b.c6 ORDER BY a.id, b.id NULLS LAST;',
        expect_yaap=True,
    )
    assert_parity(
        'bug30_char4_char6_exists',
        'SELECT a.id FROM w13_j1 a WHERE EXISTS (SELECT 1 FROM w13_j2 b WHERE a.c4 = b.c6) ORDER BY a.id;',
        expect_yaap=True,
    )
    assert_parity(
        'bug30_char4_char6_not_exists',
        'SELECT a.id FROM w13_j1 a WHERE NOT EXISTS (SELECT 1 FROM w13_j2 b WHERE a.c4 = b.c6) ORDER BY a.id;',
        expect_yaap=True,
    )
    assert_parity(
        'bug30_char4_char6_in_subquery',
        'SELECT a.id FROM w13_j1 a WHERE a.c4 IN (SELECT b.c6 FROM w13_j2 b) ORDER BY a.id;',
        expect_yaap=True,
    )
    assert_parity(
        'bug30_char4_char6_intersect',
        'SELECT c4 FROM w13_j1 INTERSECT SELECT c6 FROM w13_j2 ORDER BY 1 NULLS LAST;',
        expect_yaap=True,
    )
    assert_parity(
        'bug30_char4_char6_except',
        'SELECT c4 FROM w13_j1 EXCEPT SELECT c6 FROM w13_j2 ORDER BY 1 NULLS LAST;',
        expect_yaap=True,
    )
    assert_parity(
        'bug30_char4_char6_union',
        'SELECT rtrim(u) FROM (SELECT c4 AS u FROM w13_j1 UNION SELECT c6 AS u FROM w13_j2) t ORDER BY 1 NULLS LAST;',
        expect_yaap=True,
    )
    assert_parity(
        'bug30_bpchar_group_by',
        'SELECT rtrim(c), cnt FROM (SELECT c, COUNT(*) AS cnt FROM w13_bp GROUP BY c) t ORDER BY 1;',
        expect_yaap=True,
    )
    assert_parity(
        'bug30_bpchar_distinct',
        'SELECT rtrim(c) FROM (SELECT DISTINCT c FROM w13_bp) t ORDER BY 1;',
        expect_yaap=True,
    )
    assert_parity(
        'bug30_bpchar_count_distinct',
        'SELECT COUNT(DISTINCT c) FROM w13_bp;',
        expect_yaap=True,
    )
    assert_parity(
        'bug30_bpchar_shared_distinct_and_minmax',
        'SELECT g, cd, rtrim(mn), rtrim(mx) FROM ('
        '  SELECT g, COUNT(DISTINCT c) AS cd, MIN(c) AS mn, MAX(c) AS mx '
        '  FROM w13_bp_minmax GROUP BY g'
        ') t ORDER BY g;',
        expect_yaap=True,
    )
    assert_parity(
        'bug30_bpchar_minmax_ungrouped',
        'SELECT rtrim(MIN(c)), rtrim(MAX(c)) FROM w13_bp_minmax WHERE g = 1;',
        expect_yaap=True,
    )
    assert_parity(
        'bug30_bpchar_window_partition_by',
        'SELECT id, COUNT(*) OVER (PARTITION BY c) FROM w13_bp ORDER BY id;',
        expect_yaap=True,
    )
    assert_parity(
        'bug30_bpchar_fetch_first_1_with_ties',
        'SELECT id, c FROM (SELECT id, c FROM w13_bp ORDER BY c FETCH FIRST 1 ROW WITH TIES) t ORDER BY id;',
        expect_yaap=True,
    )
    assert_parity(
        'bug30_bpchar_fetch_first_1_with_ties_peers_only',
        'SELECT COUNT(*) OVER (), id FROM (SELECT id, c FROM w13_bp ORDER BY c FETCH FIRST 1 ROW WITH TIES) t ORDER BY id;',
        expect_yaap=True,
    )
    assert_parity(
        'bug30_char4_vs_text_mixed_eq',
        "SELECT id FROM w13_j1 WHERE c4 = 'ab'::text ORDER BY id;",
        expect_yaap=True,
    )
    assert_parity(
        'bug30_char4_vs_text_trailing_space_eq',
        "SELECT id FROM w13_j1 WHERE c4 = 'ab  '::text ORDER BY id;",
        expect_yaap=True,
    )
    assert_parity(
        'bug30_char4_like_ilike_preserves_trailing_spaces',
        "SELECT id, c4 LIKE 'ab', c4 LIKE 'ab  ', c4 ILIKE 'AB', c4 ILIKE 'AB  ' FROM w13_j1 ORDER BY id;",
        expect_yaap=True,
    )


def test_review_findings():
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
CREATE TABLE rv_a (id int, k1 int, v int);
CREATE TABLE rv_b (id int, k1 int, v int);
INSERT INTO rv_a VALUES (1, 1, 10), (2, 1, 20), (3, 2, 30), (4, 0, 40);
INSERT INTO rv_b VALUES (1, 1, 15), (2, 1, 15), (3, 3, 5), (4, NULL, 7);

CREATE TABLE rv_outer (id int, v int);
CREATE TABLE rv_inner (id int, outer_id int, v int);
INSERT INTO rv_outer VALUES (1, 10), (2, 20), (3, 30);
INSERT INTO rv_inner VALUES (10, 1, 5), (11, 1, 6), (12, 3, 7);

CREATE TABLE rv_fnum (id int, f4 real, f8 float8, b bigint);
INSERT INTO rv_fnum VALUES
  (1, 1.234549, 0.1, 999999999999999999),
  (2, 1.5, 0.25, 1000000000000000000);

CREATE TABLE rv_win_avg38 (v numeric(38, 0));
INSERT INTO rv_win_avg38 VALUES
  (9000000000000000000000000000000000),
  (9000000000000000000000000000000000);

CREATE TABLE rv_sum192_a (id int, g int, v numeric(38, 0));
INSERT INTO rv_sum192_a VALUES
  (1, 1,  90000000000000000000000000000000000000),
  (2, 1,  90000000000000000000000000000000000000),
  (3, 1, -90000000000000000000000000000000000000),
  (4, 2, -90000000000000000000000000000000000000),
  (5, 2, -90000000000000000000000000000000000000),
  (6, 2,  90000000000000000000000000000000000000);

CREATE TABLE rv_sum192_b (v numeric(38, 0));
INSERT INTO rv_sum192_b VALUES
  ( 90000000000000000000000000000000000000),
  ( 90000000000000000000000000000000000000),
  (-90000000000000000000000000000000000000);

CREATE TABLE rv_sum192_ov (v numeric(38, 0));
INSERT INTO rv_sum192_ov VALUES
  (90000000000000000000000000000000000000),
  (90000000000000000000000000000000000000);

CREATE TABLE rv_int_txt (id int, s text, ts timestamptz);
INSERT INTO rv_int_txt VALUES
  (1, '0x10', '2024-06-15 12:34:56.789123+00'),
  (2, ' -0X_1a_F ', '2024-06-15 01:02:03.400000+00'),
  (3, '0o20', '2024-06-15 00:00:00.5+00'),
  (4, '0b1010', '2024-06-15 00:00:01+00'),
  (5, '-0x8000', '2024-06-15 00:00:02+00'),
  (6, '0x8000', NULL),
  (7, 'abc', NULL),
  (8, '0x_', NULL),
  (9, '0x__1', NULL);

CREATE TABLE rv_bp_cast (id int, c6 char(6), c1 char(1), c4 char(4), vc varchar);
INSERT INTO rv_bp_cast VALUES
  (1, 'abcdef', 'x', 'ab  ', 'ab'),
  (2, 'ab    ', ' ', 'xy', 'xy  ');

CREATE TABLE rv_r2_outer (a int);
CREATE TABLE rv_r2_two (x int);
CREATE TABLE rv_r2_empty (x int);
INSERT INTO rv_r2_outer VALUES (0), (1), (2);
INSERT INTO rv_r2_two VALUES (10), (20);

CREATE TABLE rv_r2_dec (id int, v38_a numeric(38, 0), v38_b numeric(38, 0), v_uncon numeric);
INSERT INTO rv_r2_dec VALUES
  (1, 90000000000000000000000000000000000000, 50000000000000000000000000000000000000, 5000000000000000.000),
  (2, 50000000000000000000000000000000000000, 1, 123.456);

CREATE TABLE rv_r2_inf (id int, f8 float8, s text, v numeric);
INSERT INTO rv_r2_inf VALUES
  (1, 'Infinity', 'Infinity', 'Infinity'),
  (2, '-Infinity', '-Infinity', '-Infinity'),
  (3, 'NaN', 'NaN', 'NaN');

ANALYZE rv_a;
ANALYZE rv_b;
ANALYZE rv_outer;
ANALYZE rv_inner;
ANALYZE rv_fnum;
ANALYZE rv_win_avg38;
ANALYZE rv_sum192_a;
ANALYZE rv_sum192_b;
ANALYZE rv_sum192_ov;
ANALYZE rv_int_txt;
ANALYZE rv_bp_cast;
ANALYZE rv_r2_outer;
ANALYZE rv_r2_two;
ANALYZE rv_r2_empty;
ANALYZE rv_r2_dec;
ANALYZE rv_r2_inf;
""")

    # Finding 1: CollectGroupingFuncNodesWalker & Aggref agglevelsup
    assert_parity(
        'rv1_rollup_having_sum_in_sublink',
        'SELECT b.k1, SUM(b.v) FROM rv_b b GROUP BY ROLLUP(b.k1) HAVING SUM(b.v) IN (SELECT a.v FROM rv_a a) ORDER BY 1 NULLS LAST, 2;',
        expect_yaap=True,
    )
    assert_parity(
        'rv1_rollup_having_grouping_in_sublink',
        'SELECT b.k1, GROUPING(b.k1), SUM(b.v) FROM rv_b b GROUP BY ROLLUP(b.k1) HAVING GROUPING(b.k1) IN (SELECT a.k1 FROM rv_a a) ORDER BY 1 NULLS LAST, 2, 3;',
        expect_yaap=True,
    )

    # Finding 2: Correlated ungrouped aggregate with HAVING
    assert_parity(
        'rv2_correlated_scalar_having_count_zero',
        'SELECT o.id, (SELECT COUNT(*) FROM rv_inner i WHERE i.outer_id = o.id HAVING COUNT(*) = 0) AS c FROM rv_outer o ORDER BY o.id;',
        expect_yaap=False,
    )
    assert_parity(
        'rv2_correlated_exists_having_count_zero',
        'SELECT o.id FROM rv_outer o WHERE EXISTS (SELECT 1 FROM rv_inner i WHERE i.outer_id = o.id HAVING COUNT(*) = 0) ORDER BY o.id;',
        expect_yaap=False,
    )
    assert_parity(
        'rv2_correlated_scalar_having_count_gt1',
        'SELECT o.id, (SELECT COUNT(*) FROM rv_inner i WHERE i.outer_id = o.id HAVING COUNT(*) > 1) AS c FROM rv_outer o ORDER BY o.id;',
        expect_yaap=False,
    )
    assert_parity(
        'rv2_correlated_exists_grouped_having',
        'SELECT o.id FROM rv_outer o WHERE EXISTS (SELECT 1 FROM rv_inner i WHERE i.outer_id = o.id GROUP BY i.outer_id HAVING COUNT(*) > 1) ORDER BY o.id;',
        expect_yaap=True,
    )

    # Finding 3: DoubleToDecimalWide digits + F_NUMERIC_NUMERIC_INT4 constrained fusion
    assert_parity(
        'rv3_float8_0_1_numeric_20_18',
        'SELECT id, (f8)::numeric(20, 18) FROM rv_fnum WHERE id = 1 ORDER BY id;',
        expect_yaap=True,
    )
    assert_parity(
        'rv3_float4_1_234549_numeric_10_4',
        'SELECT id, (f4)::numeric(10, 4) FROM rv_fnum WHERE id = 1 ORDER BY id;',
        expect_yaap=True,
    )
    assert_parity(
        'rv3_bigint_numeric_18_0_to_38_0_ok',
        'SELECT id, (b::numeric(18, 0))::numeric(38, 0) FROM rv_fnum WHERE id = 1 ORDER BY id;',
        expect_yaap=True,
    )
    assert_error(
        'rv3_bigint_numeric_18_0_to_38_0_overflow',
        'SELECT (b::numeric(18, 0))::numeric(38, 0) FROM rv_fnum WHERE id = 2;',
        'numeric field overflow',
        expect_yaap=True,
    )

    # Finding 4: Window AVG(numeric(38, 0)) quotient-remainder scaling
    assert_parity(
        'rv4_window_avg_numeric_38_0',
        'SELECT (AVG(v) OVER ())::numeric(38, 4), (AVG(v) OVER ()) = 9000000000000000000000000000000000 FROM rv_win_avg38;',
        expect_yaap=True,
    )

    # Finding 5: 192-bit SUM / AVG accumulator order independence
    assert_parity(
        'rv5_sum_numeric_192_cancellation_ungrouped',
        'SELECT SUM(v) FROM rv_sum192_b;',
        expect_yaap=True,
        workers_list=(1, 4),
    )
    assert_parity(
        'rv5_sum_numeric_192_cancellation_grouped',
        'SELECT g, SUM(v) FROM rv_sum192_a GROUP BY g ORDER BY g;',
        expect_yaap=True,
        workers_list=(1, 4),
    )
    assert_parity(
        'rv5_window_sum_numeric_192_cancellation',
        'SELECT SUM(v) OVER () FROM rv_sum192_b;',
        expect_yaap=True,
    )
    assert_error(
        'rv5_sum_numeric_192_true_overflow',
        'SELECT SUM(v) FROM rv_sum192_ov;',
        'out of range',
        expect_yaap=True,
    )

    # Finding 6: 0x/0o/0b integer text literals, IntTargetTypeName errors, extract whitespace trim
    pg_ver = int(checked_sql('SHOW server_version_num;').strip())
    # Non-decimal integer literals (0x/0o/0b) in int input functions were introduced in PostgreSQL 16.
    if pg_ver >= 160000:
        assert_parity(
            'rv6_non_decimal_int4_literals',
            'SELECT id, s::int4 FROM rv_int_txt WHERE id BETWEEN 1 AND 5 ORDER BY id;',
            expect_yaap=True,
        )
        assert_parity(
            'rv6_non_decimal_int2_min_literal',
            'SELECT id, s::int2 FROM rv_int_txt WHERE id = 5;',
            expect_yaap=True,
        )
    assert_error(
        'rv6_int2_hex_overflow_err',
        'SELECT s::int2 FROM rv_int_txt WHERE id = 6;',
        'smallint',
        expect_yaap=True,
    )
    assert_error(
        'rv6_int2_invalid_syntax_err',
        'SELECT s::int2 FROM rv_int_txt WHERE id = 7;',
        'smallint',
        expect_yaap=True,
    )
    assert_error(
        'rv6_int8_invalid_syntax_err',
        'SELECT s::int8 FROM rv_int_txt WHERE id = 7;',
        'bigint',
        expect_yaap=True,
    )
    assert_error(
        'rv6_hex_trailing_underscore_invalid',
        'SELECT s::int4 FROM rv_int_txt WHERE id = 8;',
        'invalid input syntax',
        expect_yaap=True,
    )
    assert_error(
        'rv6_hex_double_underscore_invalid',
        'SELECT s::int4 FROM rv_int_txt WHERE id = 9;',
        'invalid input syntax',
        expect_yaap=True,
    )
    assert_error(
        'rv6_extract_second_whitespace_rejected_like_pg',
        "SELECT id, pg_catalog.extract(' second ', ts) FROM rv_int_txt WHERE id <= 5 ORDER BY id;",
        'not recognized',
        expect_yaap=True,
    )
    assert_parity(
        'rv6_extract_direct_uppercase_units',
        "SELECT id, pg_catalog.extract('SECOND', ts), pg_catalog.extract('MILLISECONDS', ts), pg_catalog.extract('EPOCH', ts) FROM rv_int_txt WHERE id <= 5 ORDER BY id;",
        expect_yaap=True,
    )

    # Finding 7: BPCHAR -> BPCHAR length-change safety & PredicatePropagation mixed char/varchar
    assert_parity(
        'rv7_bpchar_length_change_casts',
        'SELECT id, c6::char(2), octet_length(c6::char(2)), c1::char(4), octet_length(c1::char(4)) FROM rv_bp_cast ORDER BY id;',
        expect_yaap=None,
    )
    assert_parity(
        'rv7_bpchar_varchar_predicate_propagation',
        'SELECT a.id, b.id FROM rv_bp_cast a JOIN rv_bp_cast b ON a.c4 = b.vc AND b.vc = b.c4 ORDER BY a.id, b.id;',
        expect_yaap=True,
    )

    # Round 2 R2-1: Scalar ungrouped HAVING correlated in condition (no WHERE correlation) must preserve outer rows
    assert_parity(
        'rv_r2_1_scalar_having_only_correlated_two',
        'SELECT a, (SELECT COUNT(*) FROM rv_r2_two HAVING COUNT(*) = rv_r2_outer.a) FROM rv_r2_outer ORDER BY a;',
        expect_yaap=False,
    )
    assert_parity(
        'rv_r2_1_scalar_having_only_correlated_empty',
        'SELECT a, (SELECT COUNT(*) FROM rv_r2_empty HAVING COUNT(*) = rv_r2_outer.a) FROM rv_r2_outer ORDER BY a;',
        expect_yaap=False,
    )
    assert_parity(
        'rv_r2_1_scalar_having_only_correlated_ineq',
        'SELECT a, (SELECT COUNT(*) FROM rv_r2_two HAVING COUNT(*) > rv_r2_outer.a) FROM rv_r2_outer ORDER BY a;',
        expect_yaap=False,
    )

    # Round 2 R2-2: Explicit ::numeric(p, s) casts on same-type expressions still enforce typmod bounds
    assert_error(
        'rv_r2_2_arith_38_0_overflow',
        'SELECT (v38_a + v38_b)::numeric(38, 0) FROM rv_r2_dec WHERE id = 1;',
        'numeric field overflow',
        expect_yaap=True,
    )
    assert_error(
        'rv_r2_2_sum_38_0_overflow',
        'SELECT SUM(v38_a)::numeric(38, 0) FROM rv_r2_dec;',
        'numeric field overflow',
        expect_yaap=True,
    )
    assert_error(
        'rv_r2_2_coalesce_18_3_overflow',
        'SELECT COALESCE(v_uncon, 0.000)::numeric(18, 3) FROM rv_r2_dec WHERE id = 1;',
        'numeric field overflow',
        expect_yaap=True,
    )
    assert_error(
        'rv_r2_2_case_18_3_overflow',
        'SELECT (CASE WHEN id = 1 THEN v_uncon ELSE 0.000 END)::numeric(18, 3) FROM rv_r2_dec WHERE id = 1;',
        'numeric field overflow',
        expect_yaap=True,
    )
    assert_parity(
        'rv_r2_2_in_bounds_cast_parity',
        'SELECT (v38_a + v38_b)::numeric(38, 0), COALESCE(v_uncon, 0.000)::numeric(18, 3) FROM rv_r2_dec WHERE id = 2;',
        expect_yaap=True,
    )

    # Round 2 R2-3: +/-Infinity::numeric(p, s) raises numeric field overflow, while NaN and unconstrained ::numeric keep value
    assert_error(
        'rv_r2_3_float8_pos_inf_typmod_overflow',
        'SELECT f8::numeric(10, 2) FROM rv_r2_inf WHERE id = 1;',
        'numeric field overflow',
        expect_yaap=True,
    )
    assert_error(
        'rv_r2_3_text_neg_inf_typmod_overflow',
        'SELECT s::numeric(10, 2) FROM rv_r2_inf WHERE id = 2;',
        'numeric field overflow',
        expect_yaap=True,
    )
    assert_error(
        'rv_r2_3_numeric_pos_inf_typmod_overflow',
        'SELECT v::numeric(10, 2) FROM rv_r2_inf WHERE id = 1;',
        'numeric field overflow',
        expect_yaap=True,
    )
    assert_error(
        'rv_r2_3_coalesce_inf_18_3_overflow',
        'SELECT COALESCE(v, 0.000)::numeric(18, 3) FROM rv_r2_inf WHERE id = 1;',
        'numeric field overflow',
        expect_yaap=True,
    )
    assert_error(
        'rv_r2_3_const_float_inf_typmod_overflow',
        "SELECT ('Infinity'::float8)::numeric(10, 2) FROM rv_r2_inf WHERE id = 3;",
        'numeric field overflow',
        expect_yaap=True,
    )
    assert_error(
        'rv_r2_3_const_text_neg_inf_typmod_overflow',
        "SELECT ('-Infinity'::text)::numeric(10, 2) FROM rv_r2_inf WHERE id = 3;",
        'numeric field overflow',
        expect_yaap=True,
    )
    assert_parity(
        'rv_r2_3_nan_typmod_allowed',
        'SELECT f8::numeric(10, 2), s::numeric(10, 2), v::numeric(10, 2), v::numeric(18, 3) FROM rv_r2_inf WHERE id = 3;',
        expect_yaap=True,
    )
    assert_parity(
        'rv_r2_3_unconstrained_inf_and_nan_allowed',
        'SELECT id, f8::numeric, s::numeric, v::numeric FROM rv_r2_inf ORDER BY id;',
        expect_yaap=True,
    )

    # Chained ROLLUP + AVG parity (half-away rounding, large integer sums, NaN, NULLs, empty table, strict mode)
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
CREATE TABLE rv_rollup_avg (
  c1 char(10),
  c2 char(10),
  c3 char(10),
  i4 int4,
  i8 bigint,
  n10_2 numeric(10, 2)
);
INSERT INTO rv_rollup_avg VALUES
  ('a', 'x', 'p', 2, 600000000000000000, 2.00),
  ('a', 'x', 'q', 0, 600000000000000000, 0.00),
  ('a', 'y', 'p', 0, 600000000000000000, 0.00),
  ('b', 'x', 'p', -2, -600000000000000000, -2.00),
  ('b', 'x', 'q', 0, -600000000000000000, 0.00),
  ('b', 'y', 'p', 0, -600000000000000000, 0.00),
  ('c', 'z', 'r', NULL, NULL, NULL);
CREATE TABLE rv_rollup_avg_nan (g text, n numeric(10, 2));
INSERT INTO rv_rollup_avg_nan VALUES ('a', 1.25), ('a', 'NaN'::numeric(10, 2)), ('b', 2.50);
CREATE TABLE rv_rollup_avg_empty (g1 int, g2 int, v int);
ANALYZE rv_rollup_avg;
ANALYZE rv_rollup_avg_nan;
ANALYZE rv_rollup_avg_empty;
""")
    assert_parity(
        'rv_rollup_avg_half_away_and_large_i8',
        'SELECT c1, c2, c3, GROUPING(c1, c2, c3) AS gf, '
        'ROUND(AVG(i4), 16), ROUND(AVG(i8), 16), ROUND(AVG(n10_2), 16) '
        'FROM rv_rollup_avg GROUP BY ROLLUP(c1, c2, c3) '
        'ORDER BY gf, c1 NULLS LAST, c2 NULLS LAST, c3 NULLS LAST;',
        expect_yaap=True,
    )
    assert_parity(
        'rv_rollup_avg_nan_propagation',
        'SELECT g, ROUND(AVG(n), 12) FROM rv_rollup_avg_nan GROUP BY ROLLUP(g) ORDER BY g NULLS LAST;',
        expect_yaap=True,
    )
    assert_parity(
        'rv_rollup_avg_empty_table',
        'SELECT g1, g2, AVG(v) FROM rv_rollup_avg_empty GROUP BY ROLLUP(g1, g2);',
        expect_yaap=True,
    )
    assert_parity(
        'rv_rollup_avg_strict_mode_fallback',
        'SELECT c1, AVG(i4) FROM rv_rollup_avg GROUP BY ROLLUP(c1) ORDER BY c1 NULLS LAST;',
        expect_yaap=True,
        extra_setup="SET pg_yaap.numeric_mode = 'strict';\n",
    )

    # Uncorrelated single-table scalar aggregate fusion (TPC-DS Q09 pattern)
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
CREATE TABLE rv_q09_reason (r_sk int);
INSERT INTO rv_q09_reason VALUES (1);
CREATE TABLE rv_q09_sales (
  qty int,
  ext_price numeric(7, 2),
  net_paid numeric(7, 2),
  tag int
);
INSERT INTO rv_q09_sales VALUES
  (5,  10.50, 11.25, 1),
  (15, 20.00, NULL,  1),
  (25, 30.75, 33.00, 1),
  (35, NULL,  44.50, 1),
  (NULL, 99.99, 99.99, 1),
  (10, 500.00, 500.00, 2);
CREATE TABLE rv_q09_empty (
  qty int,
  ext_price numeric(7, 2),
  net_paid numeric(7, 2)
);
ANALYZE rv_q09_reason;
ANALYZE rv_q09_sales;
ANALYZE rv_q09_empty;
""")
    q09_fusion_sql = (
        'SELECT '
        '  ROUND(CASE WHEN (SELECT COUNT(*) FROM rv_q09_sales WHERE tag = 1 AND qty BETWEEN 1 AND 20) > 1 '
        '             THEN (SELECT AVG(ext_price) FROM rv_q09_sales WHERE tag = 1 AND qty BETWEEN 1 AND 20) '
        '             ELSE (SELECT AVG(net_paid) FROM rv_q09_sales WHERE tag = 1 AND qty BETWEEN 1 AND 20) END, 6) AS b1, '
        '  ROUND(CASE WHEN (SELECT COUNT(*) FROM rv_q09_sales WHERE tag = 1 AND qty BETWEEN 21 AND 40) > 5 '
        '             THEN (SELECT AVG(ext_price) FROM rv_q09_sales WHERE tag = 1 AND qty BETWEEN 21 AND 40) '
        '             ELSE (SELECT AVG(net_paid) FROM rv_q09_sales WHERE tag = 1 AND qty BETWEEN 21 AND 40) END, 6) AS b2, '
        '  ROUND(CASE WHEN (SELECT COUNT(*) FROM rv_q09_sales WHERE tag = 1 AND qty BETWEEN 41 AND 60) > 0 '
        '             THEN (SELECT AVG(ext_price) FROM rv_q09_sales WHERE tag = 1 AND qty BETWEEN 41 AND 60) '
        '             ELSE (SELECT AVG(net_paid) FROM rv_q09_sales WHERE tag = 1 AND qty BETWEEN 41 AND 60) END, 6) AS b3 '
        'FROM rv_q09_reason WHERE r_sk = 1;'
    )
    assert_parity('rv_q09_scalar_agg_fusion_buckets', q09_fusion_sql, expect_yaap=True)
    q09_plan = checked_sql(setup_prefix(workers=4) + 'EXPLAIN (COSTS OFF) ' + q09_fusion_sql)
    if q09_plan.count('rv_q09_sales') != 1:
        raise AssertionError(f'Expected fused single scan of rv_q09_sales, got:\n{q09_plan}')

    # Empty-table & top-projection expression scalar aggregate fusion
    assert_parity(
        'rv_q09_scalar_agg_fusion_empty_and_top_proj',
        'SELECT '
        '  (SELECT COUNT(*) FROM rv_q09_empty WHERE qty BETWEEN 1 AND 20), '
        '  ROUND((SELECT AVG(ext_price) + 1.00 FROM rv_q09_empty WHERE qty BETWEEN 1 AND 20), 6), '
        '  (SELECT SUM(ext_price) FROM rv_q09_empty WHERE qty BETWEEN 21 AND 40) '
        'FROM rv_q09_reason WHERE r_sk = 1;',
        expect_yaap=True,
    )

    # Untaken CASE branch with potentially overflowing SUM(NUMERIC(38, 0)) MUST still short-circuit
    assert_parity(
        'rv_q09_untaken_sum_38_0_overflow_shortcircuit',
        'SELECT CASE WHEN r_sk = 999 '
        '            THEN (SELECT SUM(v38_0)::numeric(38, 0) FROM t_wrap128) '
        '            ELSE 42::numeric(38, 0) END '
        'FROM rv_q09_reason WHERE r_sk = 1;',
        expect_yaap=True,
    )

    # Cross-product uncorrelated scalar aggregate fusion
    q09_cp_sql = (
        'SELECT c1, ROUND(a1, 6), m1 FROM '
        '  (SELECT COUNT(*) AS c1 FROM rv_q09_sales WHERE tag = 1 AND qty BETWEEN 1 AND 20) s1, '
        '  (SELECT AVG(ext_price) AS a1 FROM rv_q09_sales WHERE tag = 1 AND qty BETWEEN 21 AND 40) s2, '
        '  (SELECT MIN(net_paid) AS m1 FROM rv_q09_sales WHERE tag = 1 AND qty BETWEEN 41 AND 60) s3;'
    )
    assert_parity('rv_q09_cross_product_fusion', q09_cp_sql, expect_yaap=True)
    q09_cp_plan = checked_sql(setup_prefix(workers=4) + 'EXPLAIN (COSTS OFF) ' + q09_cp_sql)
    if q09_cp_plan.count('rv_q09_sales') != 1:
        raise AssertionError(f'Expected fused single scan of rv_q09_sales in cross product, got:\n{q09_cp_plan}')

    # Nullable residual predicates (UNKNOWN/NULL) with MIN, MAX, and COUNT(col)
    assert_parity(
        'rv_q09_nullable_filter_minmax_count',
        'SELECT '
        '  (SELECT COUNT(ext_price) FROM rv_q09_sales WHERE tag = 1 AND qty > 15), '
        '  (SELECT MIN(ext_price) FROM rv_q09_sales WHERE tag = 1 AND net_paid > 10), '
        '  (SELECT MAX(net_paid) FROM rv_q09_sales WHERE tag = 1 AND ext_price > 100) '
        'FROM rv_q09_reason WHERE r_sk = 1;',
        expect_yaap=True,
    )

    # >16 distinct multi-column scalar aggregate filters chunk cleanly with OR pushdown preserved
    gt16_terms = [
        f'(SELECT COUNT(*) FROM rv_q09_sales WHERE tag = 1 AND qty = {k} AND ext_price >= 0) AS c{k}'
        for k in range(1, 19)
    ]
    q09_gt16_sql = 'SELECT ' + ', '.join(gt16_terms) + ' FROM rv_q09_reason WHERE r_sk = 1;'
    assert_parity('rv_q09_chunked_gt16_disjuncts', q09_gt16_sql, expect_yaap=True)

    # Bounded numeric_mode constant literals/expressions with dscale > 18 round symmetrically to 18
    assert_parity(
        'rv_const_dscale_gt18_bounded',
        'SELECT ROUND(2.0 / 3.0, 4), ROUND(0.66666666666666666667, 12) FROM rv_q09_reason WHERE r_sk = 1;',
        expect_yaap=True,
    )

    # JOIN_SINGLE base + right branch 2-way fusion (`FROM (SELECT agg ...)` + `SELECT (SELECT agg ...)`)
    q09_base_plus_right_sql = (
        'SELECT s1.c1, (SELECT AVG(ext_price) FROM rv_q09_sales WHERE tag = 1 AND qty BETWEEN 21 AND 40) '
        'FROM (SELECT COUNT(*) AS c1 FROM rv_q09_sales WHERE tag = 1 AND qty BETWEEN 1 AND 20) s1;'
    )
    assert_parity('rv_q09_base_plus_right_fusion', q09_base_plus_right_sql, expect_yaap=True)
    q09_bpr_plan = checked_sql(setup_prefix(workers=4) + 'EXPLAIN (COSTS OFF) ' + q09_base_plus_right_sql)
    if q09_bpr_plan.count('rv_q09_sales') != 1:
        raise AssertionError(f'Expected fused single scan for base+right scalar aggs, got:\n{q09_bpr_plan}')

    # Partitioned table Pass 0 scalar aggregate fusion preserves partition pruning across compound OR disjuncts
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
CREATE TABLE rv_q09_part (
  dt int NOT NULL,
  qty int,
  price numeric(7, 2)
) PARTITION BY RANGE (dt);
CREATE TABLE rv_q09_part_p1 PARTITION OF rv_q09_part FOR VALUES FROM (1) TO (10);
CREATE TABLE rv_q09_part_p2 PARTITION OF rv_q09_part FOR VALUES FROM (10) TO (20);
CREATE TABLE rv_q09_part_p3 PARTITION OF rv_q09_part FOR VALUES FROM (20) TO (30);
CREATE TABLE rv_q09_part_p4 PARTITION OF rv_q09_part FOR VALUES FROM (30) TO (40);
INSERT INTO rv_q09_part VALUES
  (2, 5, 10.50), (5, 12, 20.00),
  (14, 8, 30.00),
  (22, 15, 40.00), (25, 3, 50.00),
  (35, 9, 60.00);
ANALYZE rv_q09_part;
CREATE DOMAIN rv_d_num AS numeric;
""")
    q09_part_sql = (
        'SELECT '
        '  (SELECT COUNT(*) FROM rv_q09_part WHERE dt = 2 AND qty >= 5), '
        '  ROUND((SELECT AVG(price) FROM rv_q09_part WHERE dt BETWEEN 21 AND 26 AND qty >= 10), 4) '
        'FROM rv_q09_reason WHERE r_sk = 1;'
    )
    assert_parity('rv_q09_partitioned_compound_or_pruning', q09_part_sql, expect_yaap=True)
    q09_part_plan = checked_sql(setup_prefix(workers=4) + 'EXPLAIN (COSTS OFF) ' + q09_part_sql)
    if 'parts=2' not in q09_part_plan:
        raise AssertionError(
            f'Expected PrunePartitionedTableScan to prune 4 partitions down to parts=2, got:\n{q09_part_plan}'
        )

    # Constant NUMERIC expression over unconstrained domain (`CoerceToDomain`) exceeding 128-bit falls back cleanly
    assert_parity(
        'rv_const_domain_numeric_overflow_fallback',
        "SELECT ('1e30'::rv_d_num * '1e20'::rv_d_num) FROM rv_q09_reason WHERE r_sk = 1;",
        expect_yaap=False,
    )





def test_fuzz_mask_spill_null_fixes():
    # Bug 1: MASK_BOOL_STEP requires UINT8 operand when host scalar function
    # writes all-NULL (or 0 active rows) under short-circuit OR/AND.
    assert_parity(
        'fuzz_mask_bool_step_null_or_current_user_regex',
        'SELECT NULL AS c1 WHERE NULL OR pg_catalog."current_user"() ~ NULL;',
        expect_yaap=True,
    )
    assert_parity(
        'fuzz_mask_bool_step_null_or_jsonb_build_object',
        'SELECT NULL AS c0 WHERE NULL OR NULL <= pg_catalog.jsonb_build_object();',
        expect_yaap=True,
    )

    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
CREATE TABLE fuzz_b1_rt (a int, pat text, jb jsonb);
INSERT INTO fuzz_b1_rt VALUES (1, NULL, NULL), (2, NULL, NULL), (3, NULL, NULL);
ANALYZE fuzz_b1_rt;
""")
    assert_parity(
        'fuzz_mask_bool_step_runtime_all_null_or_false',
        'SELECT a FROM fuzz_b1_rt WHERE (a = 999) OR (pg_catalog."current_user"() ~ pat) ORDER BY a;',
        expect_yaap=True,
    )
    assert_parity(
        'fuzz_mask_bool_step_runtime_all_null_or_partial',
        'SELECT a FROM fuzz_b1_rt WHERE (a = 2) OR (pg_catalog."current_user"() ~ pat) ORDER BY a;',
        expect_yaap=True,
    )
    assert_parity(
        'fuzz_mask_bool_step_runtime_all_null_and',
        'SELECT a FROM fuzz_b1_rt WHERE (a = 2) AND (pg_catalog."current_user"() ~ pat) ORDER BY a;',
        expect_yaap=True,
    )
    assert_parity(
        'fuzz_mask_bool_step_runtime_all_null_jsonb_or',
        'SELECT a FROM fuzz_b1_rt WHERE (a = 999) OR (jb <= pg_catalog.jsonb_build_object()) ORDER BY a;',
        expect_yaap=True,
    )

    # Bug 2: Parallel cross product segment spill/reload under tight memory limits.
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
CREATE TABLE fuzz_cp_probe (a int, pad text);
ALTER TABLE fuzz_cp_probe ALTER COLUMN pad SET STORAGE EXTERNAL;
INSERT INTO fuzz_cp_probe SELECT g, repeat('x', 500) FROM generate_series(1, 2000) g;
CREATE TABLE fuzz_cp_build (b int, pad text);
ALTER TABLE fuzz_cp_build ALTER COLUMN pad SET STORAGE EXTERNAL;
INSERT INTO fuzz_cp_build SELECT g, repeat('y', 500) FROM generate_series(1, 1500) g;
ANALYZE fuzz_cp_probe;
ANALYZE fuzz_cp_build;
""")
    assert_parity(
        'fuzz_cross_product_tight_spill_parallel',
        'SELECT count(length(fuzz_cp_build.pad) + fuzz_cp_probe.a) '
        'FROM (SELECT a FROM fuzz_cp_probe WHERE a % 20 = 0) fuzz_cp_probe '
        'CROSS JOIN fuzz_cp_build;',
        expect_yaap=True,
        extra_setup='SET pg_yaap.memory_limit = 16;\n',
        workers_list=(1, 4),
    )

    # Bug 3: Constant-NULL folding of strict operators with STABLE arguments
    # (e.g. to_char(val, version())) must match PostgreSQL without evaluating RHS.
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
CREATE TABLE fuzz_b3 (val int);
INSERT INTO fuzz_b3 VALUES (1), (2), (3);
ANALYZE fuzz_b3;
""")
    assert_parity(
        'fuzz_strict_null_fold_stable_to_char_where',
        'SELECT NULL AS c0 FROM fuzz_b3 AS sample_0 '
        'WHERE NULL !~~ pg_catalog.to_char(sample_0.val, pg_catalog.version());',
        expect_yaap=True,
        test_jit_modes=True,
    )
    assert_parity(
        'fuzz_strict_null_fold_stable_to_char_select',
        'SELECT NULL !~~ pg_catalog.to_char(sample_0.val, pg_catalog.version()) AS c0 '
        'FROM fuzz_b3 AS sample_0;',
        expect_yaap=True,
    )
    assert_parity(
        'fuzz_strict_null_fold_stable_to_char_orderby',
        'SELECT val FROM fuzz_b3 AS sample_0 '
        'ORDER BY (NULL !~~ pg_catalog.to_char(sample_0.val, pg_catalog.version())), val;',
        expect_yaap=True,
    )
    assert_parity(
        'fuzz_strict_null_fold_preserves_empty_scalar_array_op',
        'SELECT NULL = ANY(ARRAY[]::int[]) AS empty_any, NULL = ALL(ARRAY[]::int[]) AS empty_all;',
        expect_yaap=True,
    )


def test_nightly_sqlsmith_20261214_fixes():
    # Bug 1: Multi-NULLIF/CASE projections across batches & partial_selection COPY_SLOT(CONST_NULL).
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
CREATE TABLE ns_b1 (id int, a int, b int, s text, n numeric(10, 2));
INSERT INTO ns_b1
SELECT g,
       CASE WHEN g % 7 = 0 THEN NULL ELSE g % 5 END,
       CASE WHEN g % 11 = 0 THEN NULL ELSE g % 3 END,
       CASE WHEN g % 9 = 0 THEN NULL ELSE 's_' || g END,
       CASE WHEN g % 13 = 0 THEN NULL ELSE (g % 100)::numeric(10, 2) / 10 END
FROM generate_series(1, 4500) g;
ANALYZE ns_b1;
""")
    assert_parity(
        'ns20261214_b1_multi_nullif_case_proj',
        'SELECT id, '
        'NULLIF(a, b) AS c1, '
        'NULLIF(b, 1) AS c2, '
        'NULLIF(s, \'s_2\') AS c3, '
        'CASE WHEN a = 1 THEN NULL ELSE b END AS c4, '
        'CASE WHEN b = 2 THEN n WHEN a = 3 THEN NULL ELSE 9.99::numeric(10, 2) END AS c5 '
        'FROM ns_b1 ORDER BY id;',
        expect_yaap=True,
        test_jit_modes=True,
    )
    assert_parity(
        'ns20261214_b1_partial_selection_const_null_copy',
        'SELECT id, NULL::int AS n_i, NULL::bigint AS n_b, NULL::text AS n_t, '
        'NULLIF(a, b) AS c1, '
        'CASE WHEN a = 1 THEN 777::bigint WHEN a = 2 THEN NULL::bigint ELSE (a + 10)::bigint END AS c2, '
        'CASE WHEN b = 2 THEN NULL::text ELSE s END AS c3 '
        'FROM ns_b1 WHERE id % 3 = 1 ORDER BY id;',
        expect_yaap=True,
        test_jit_modes=True,
    )

    # Bug 2: GENERIC_CALLBACK (bit_and/bit_or/bit_xor) state across hash-aggregate partition growth.
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
CREATE TABLE ns_b2 (g int, x int, x64 bigint);
INSERT INTO ns_b2
SELECT g % 22000,
       CASE WHEN g % 17 = 0 THEN NULL ELSE ((g * 31) % 1023) - 256 END,
       CASE WHEN g % 19 = 0 THEN NULL ELSE (((g::bigint * 131) % 65535) - 1024) END
FROM generate_series(1, 30000) g;
ANALYZE ns_b2;
""")
    assert_parity(
        'ns20261214_b2_generic_callback_bit_aggs_grow',
        'SELECT g, bit_and(x), bit_or(x), bit_xor(x), bit_and(x64), bit_or(x64), bit_xor(x64) '
        'FROM ns_b2 GROUP BY g ORDER BY g;',
        expect_yaap=True,
        workers_list=(1, 4),
    )

    # Bug 3: Bounded numeric gcd()/lcm() preserves input decimal scale.
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
CREATE TABLE ns_b3 (id int, a numeric(10, 2), b numeric(12, 4), c numeric(8, 0));
INSERT INTO ns_b3 VALUES
  (1, 1.50, 0.7500, 6),
  (2, 12.25, 3.5000, 10),
  (3, -2.50, 1.2500, -5),
  (4, 0.00, 2.5000, 0),
  (5, NULL, 1.0000, 3);
ANALYZE ns_b3;
""")
    assert_parity(
        'ns20261214_b3_bounded_numeric_gcd_lcm_scale',
        'SELECT id, gcd(a, b), lcm(a, b), gcd(b, c), lcm(a, c) FROM ns_b3 ORDER BY id;',
        expect_yaap=True,
    )

    # Bug 4: Bounded numeric stddev/var_pop scale alignment across binder and compiler.
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
CREATE TABLE ns_b4 (id int, g int, x int, x64 bigint, d numeric(10, 2));
INSERT INTO ns_b4 VALUES
  (1, 1, 10, 100, 12.34),
  (2, 1, 20, 200, 23.45),
  (3, 1, 35, 350, 45.67),
  (4, 1, NULL, NULL, NULL),
  (5, 2, 7, 70, 5.50),
  (6, 3, 4, 40, 1.25),
  (7, 3, 9, 90, 2.75);
ANALYZE ns_b4;
""")
    assert_parity(
        'ns20261214_b4_stddev_var_ungrouped',
        'SELECT round(stddev(x), 6), round(stddev_samp(x64), 6), round(stddev_pop(x), 6), '
        'round(var_samp(x), 6), round(var_pop(x), 6), '
        'round(stddev(d), 6), round(stddev_samp(d), 6), round(stddev_pop(d), 6), '
        'round(var_samp(d), 6), round(var_pop(d), 6) FROM ns_b4;',
        expect_yaap=True,
    )
    assert_parity(
        'ns20261214_b4_stddev_var_grouped',
        'SELECT g, '
        'round(stddev(x), 6), round(stddev_samp(x64), 6), round(stddev_pop(x), 6), '
        'round(var_samp(x), 6), round(var_pop(x), 6), '
        'round(stddev(d) + 1.0, 6), round(stddev_samp(d), 6), round(stddev_pop(d), 6), '
        'round(var_samp(d), 6), round(var_pop(d) + 1.0, 6) '
        'FROM ns_b4 GROUP BY g ORDER BY g;',
        expect_yaap=True,
    )
    assert_parity(
        'ns20261214_b4_stddev_var_exact_group',
        'SELECT g, round(stddev_pop(x), 6), round(var_pop(x), 6), '
        'round(stddev_pop(d), 6), round(var_pop(d), 6) '
        'FROM (VALUES (1, 4, 4.00::numeric(10, 2)), (1, 6, 6.00::numeric(10, 2))) t(g, x, d) '
        'GROUP BY g ORDER BY g;',
        expect_yaap=True,
    )

    # Bugs 5, 7, 8: CrossProduct local cap, STRING_REF heap growth, and spilled segment finalize/combine.
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
CREATE TABLE ns_cp_left (id int);
INSERT INTO ns_cp_left SELECT g FROM generate_series(1, 20) g;
CREATE TABLE ns_cp_right (id int, big text);
ALTER TABLE ns_cp_right ALTER COLUMN big SET STORAGE EXTERNAL;
INSERT INTO ns_cp_right
SELECT g,
       CASE WHEN g % 500 = 0 THEN repeat('q', 8000) ELSE repeat('z', 200) END
FROM generate_series(1, 17500) g;
ANALYZE ns_cp_left;
ANALYZE ns_cp_right;
""")
    assert_parity(
        'ns20261214_b5_b7_b8_cross_product_heap_grow_and_spill',
        'SELECT count(*), sum(l.id + r.id), max(length(r.big)), min(length(r.big)) '
        'FROM (SELECT id FROM ns_cp_left WHERE id <= 5) l CROSS JOIN ns_cp_right r;',
        expect_yaap=True,
        extra_setup='SET pg_yaap.memory_limit = 16;\n',
        workers_list=(1, 4),
    )

    # Bug 9: Host scalar/ScalarArrayOp ACL enforcement (including eager ExecutorStart check on empty inputs & LIMIT 0).
    unpriv_role = f'yaap_acl_unpriv_{os.getpid()}'
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
DROP ROLE IF EXISTS {unpriv_role};
CREATE ROLE {unpriv_role} NOLOGIN;
CREATE FUNCTION {SCHEMA}.yaap_acl_add1(int4) RETURNS int4
  AS 'int4inc' LANGUAGE internal IMMUTABLE STRICT PARALLEL SAFE;
CREATE FUNCTION {SCHEMA}.yaap_acl_eq(int4, int4) RETURNS boolean
  AS 'int4eq' LANGUAGE internal IMMUTABLE STRICT PARALLEL SAFE;
CREATE OPERATOR {SCHEMA}.=== (
  LEFTARG = int4,
  RIGHTARG = int4,
  FUNCTION = {SCHEMA}.yaap_acl_eq
);
CREATE TABLE ns_acl_nonempty (id int, arr int[]);
INSERT INTO ns_acl_nonempty VALUES (1, ARRAY[1, 2]), (2, ARRAY[3, 4]);
CREATE TABLE ns_acl_empty (id int, arr int[]);
CREATE TABLE ns_acl_j1 (id int);
CREATE TABLE ns_acl_j2 (id int);
INSERT INTO ns_acl_j2 VALUES (1), (2);
ANALYZE ns_acl_nonempty;
ANALYZE ns_acl_empty;
ANALYZE ns_acl_j1;
ANALYZE ns_acl_j2;
REVOKE ALL ON FUNCTION {SCHEMA}.yaap_acl_add1(int4) FROM PUBLIC;
REVOKE ALL ON FUNCTION {SCHEMA}.yaap_acl_eq(int4, int4) FROM PUBLIC;
GRANT USAGE ON SCHEMA {SCHEMA} TO {unpriv_role};
GRANT SELECT ON ns_acl_nonempty, ns_acl_empty, ns_acl_j1, ns_acl_j2 TO {unpriv_role};
""")
    role_setup = f'SET ROLE {unpriv_role};\n'
    acl_queries = [
        ('ns20261214_b9_acl_scalar_nonempty',
         f'SELECT {SCHEMA}.yaap_acl_add1(id) FROM ns_acl_nonempty;'),
        ('ns20261214_b9_acl_scalar_empty_table',
         f'SELECT {SCHEMA}.yaap_acl_add1(id) FROM ns_acl_empty;'),
        ('ns20261214_b9_acl_scalar_limit0',
         f'SELECT {SCHEMA}.yaap_acl_add1(id) FROM ns_acl_nonempty LIMIT 0;'),
        ('ns20261214_b9_acl_scalar_empty_join_filter',
         f'SELECT a.id FROM ns_acl_j1 a JOIN ns_acl_j2 b ON a.id = b.id AND {SCHEMA}.yaap_acl_add1(a.id) > 0;'),
        ('ns20261214_b9_acl_scalar_array_op_nonempty',
         f'SELECT id FROM ns_acl_nonempty WHERE id OPERATOR({SCHEMA}.===) ANY(arr);'),
        ('ns20261214_b9_acl_scalar_array_op_empty',
         f'SELECT id FROM ns_acl_empty WHERE id OPERATOR({SCHEMA}.===) ANY(arr);'),
    ]
    for qname, qsql in acl_queries:
        # Confirm baseline PostgreSQL also rejects with permission denied.
        pg_res = run_sql(setup_prefix(workers=1, enabled=False, extra=role_setup) + qsql)
        if pg_res.returncode == 0 or 'permission denied for function' not in pg_res.stderr.lower():
            raise AssertionError(
                f'{qname} PG baseline did not fail with permission denied:\nstdout={pg_res.stdout}\nstderr={pg_res.stderr}'
            )
        assert_error(
            qname,
            qsql,
            'permission denied for function',
            expect_yaap=True,
            extra_setup=role_setup,
            workers_list=(1, 4),
        )

    checked_sql(f"""
GRANT EXECUTE ON FUNCTION {SCHEMA}.yaap_acl_add1(int4) TO {unpriv_role};
GRANT EXECUTE ON FUNCTION {SCHEMA}.yaap_acl_eq(int4, int4) TO {unpriv_role};
""")
    for qname, qsql in acl_queries:
        granted_sql = (qsql[:-1] + ' ORDER BY 1;') if 'nonempty' in qname else qsql
        assert_parity(
            f'{qname}_granted',
            granted_sql,
            expect_yaap=True,
            extra_setup=role_setup,
            workers_list=(1, 4),
        )


def test_sqlsmith_architectural_remediation_20261214():
    # 1. RangeJoin initial row-store capacity cap (> 16,384 build rows) + 0-key INNER vectorized residual.
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
CREATE TABLE arch_rj_probe (id int, v int);
INSERT INTO arch_rj_probe SELECT g, g * 10 FROM generate_series(1, 25) g;
CREATE TABLE arch_rj_build (id int, v int, pad text);
INSERT INTO arch_rj_build SELECT g, g, repeat('r', 48) FROM generate_series(1, 18000) g;
ANALYZE arch_rj_probe;
ANALYZE arch_rj_build;
""")
    assert_parity(
        'arch20261214_range_join_large_build_tdc_cap',
        'SELECT count(*), min(b.id), max(b.id) '
        'FROM arch_rj_probe p JOIN arch_rj_build b ON b.v <= p.v;',
        expect_yaap=True,
        workers_list=(1, 4),
    )

    # 2. PlanCapabilityValidator 128-bit statistical aggregate boundary & unbounded NUMERIC exp/factorial fallback.
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
CREATE TABLE arch_num_boundary (id int, big_d numeric(30, 4), small_d numeric(8, 2), ext_d18 numeric(18, 3));
INSERT INTO arch_num_boundary VALUES
  (1, 100000000000000000000.1234, 12.50, -999999999999999.999),
  (2, 200000000000000000000.5678, 25.00,  999999999999999.999),
  (3, 300000000000000000000.9012, 37.50,                0.000),
  (4, 100000000000000000000.1234, 12.50,               -0.001),
  (5, 200000000000000000000.5678, 25.00,              123.456);
ANALYZE arch_num_boundary;
""")
    assert_parity(
        'arch20261214_var_pop_overflow_128bit_fallback',
        'SELECT round(var_pop(big_d), 4), round(var_samp(big_d), 4), round(stddev_pop(big_d), 4) '
        'FROM arch_num_boundary;',
        expect_yaap=False,
    )
    assert_parity(
        'arch20261214_var_pop_fits_128bit_stays_yaap',
        'SELECT round(var_pop(small_d), 6), round(stddev_samp(small_d), 6), '
        '(var_pop(ext_d18) > 399990000000000000000000000000::numeric AND '
        ' var_pop(ext_d18) < 400010000000000000000000000000::numeric), '
        '(var_samp(ext_d18) FILTER (WHERE id <= 2) > 1999900000000000000000000000000::numeric AND '
        ' var_samp(ext_d18) FILTER (WHERE id <= 2) < 2000100000000000000000000000000::numeric) '
        'FROM arch_num_boundary;',
        expect_yaap=True,
    )
    assert_parity(
        'arch20261214_unbounded_numeric_exp_factorial_fallback',
        'SELECT exp(2::numeric), factorial(25::bigint);',
        expect_yaap=False,
    )

    # 3. Folded-out SubLink permission check parity (unprivileged role on pg_catalog.pg_subscription under WHERE FALSE).
    sub_role = f'yaap_fold_sublink_unpriv_{os.getpid()}'
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
DROP ROLE IF EXISTS {sub_role};
CREATE ROLE {sub_role} NOLOGIN;
GRANT USAGE ON SCHEMA {SCHEMA} TO {sub_role};
GRANT SELECT ON arch_num_boundary TO {sub_role};
""")
    assert_parity(
        'arch20261214_folded_dead_sublink_pg_subscription_acl',
        'SELECT id FROM arch_num_boundary '
        'WHERE (1 = 0) AND EXISTS (SELECT 1 FROM pg_catalog.pg_subscription) ORDER BY id;',
        expect_yaap=True,
        extra_setup=f'SET ROLE {sub_role};\n',
        workers_list=(1, 2),
    )

    # 4. Live runtime interval typmod validation vs WHERE FALSE / strict-NULL / empty-scan short-circuiting.
    for qname, qsql, err_sub, exp_yaap in (
        (
            'arch20261214_live_interval_const_typmod_error_raises',
            'SELECT pg_catalog.interval(make_interval(days => id), 40) '
            'FROM arch_num_boundary;',
            'interval typmod',
            True,
        ),
        (
            'arch20261214_stable_const_error_in_live_scan_raises',
            'SELECT id FROM arch_num_boundary '
            'WHERE id > 0 AND pg_catalog.to_timestamp(\'not_a_year\', \'YYYY\') IS NOT NULL;',
            'invalid value "not_" for "YYYY"',
            True,
        ),
        (
            'arch20261214_live_const_range_flags_error',
            'SELECT pg_catalog.int8range(NULL, NULL, NULL);',
            'range constructor flags argument must not be null',
            None,
        ),
    ):
        pg_err = run_sql(setup_prefix(workers=1, enabled=False) + qsql)
        if pg_err.returncode == 0 or err_sub.lower() not in pg_err.stderr.lower():
            raise AssertionError(f'{qname} PG baseline did not raise {err_sub!r}:\n{pg_err.stderr}')
        assert_error(
            qname,
            qsql,
            err_sub,
            expect_yaap=exp_yaap,
            workers_list=(1, 2),
        )
    assert_yaap_result(
        'arch20261214_dead_subquery_interval_const_typmod_short_circuits',
        'SELECT pg_catalog.interval(make_interval(days => sub.id), sub.bad_tm) '
        'FROM (SELECT id, 40 AS bad_tm FROM arch_num_boundary WHERE FALSE) sub;',
        '',
        workers_list=(1, 2),
    )
    assert_yaap_result(
        'arch20261214_stable_const_error_in_empty_scan_short_circuits',
        'SELECT id FROM arch_num_boundary '
        "WHERE id < 0 AND pg_catalog.to_timestamp('not_a_year', 'YYYY') IS NOT NULL;",
        '',
        workers_list=(1, 2),
    )
    # DuckDB arbitration (AGENTS.md Invariant #8): without post-bind full-Query PG
    # eval_const_expressions replay, WHERE NULL short-circuits cleanly to 0 rows on YAAP.
    where_null_range_sql = 'SELECT pg_catalog.int8range(NULL, NULL, NULL) WHERE NULL;'
    for w in (1, 2):
        exp = checked_sql(setup_prefix(workers=w, enabled=True) + f'EXPLAIN (COSTS OFF) {where_null_range_sql}')
        if 'Planner: YAAP optimizer' not in exp:
            raise AssertionError(f'arch20261214_where_null_short_circuits (w={w}) expected YAAP:\n{exp}')
        out = checked_sql(setup_prefix(workers=w, enabled=True) + where_null_range_sql)
        if out != '':
            raise AssertionError(f'arch20261214_where_null_short_circuits (w={w}) expected 0 rows, got {out!r}')
    print('[PASS] arch20261214_where_null_short_circuits', flush=True)
    assert_parity(
        'arch20261214_strict_null_cmp_with_variable_interval_typmod',
        'SELECT id FROM (VALUES (0), (1), (2)) v(id) '
        'WHERE pg_catalog.interval(\'1 day\'::interval, v.id) <= NULL::interval;',
        expect_yaap=True,
        workers_list=(1, 2),
    )
    assert_parity(
        'arch20261214_strict_null_regex_prosupport_fold_exists',
        'SELECT id FROM arch_num_boundary r0 '
        'WHERE EXISTS ('
        '  SELECT 1 FROM arch_rj_probe r1 '
        '  WHERE CASE WHEN (CAST(NULL AS name) ~* CAST(NULL AS text) OR r0.id IS NULL) '
        '             THEN CAST(NULL AS xid) ELSE CAST(NULL AS xid) END '
        '        <> pg_catalog.xid(CAST(NULL AS xid8))'
        ');',
        expect_yaap=True,
        workers_list=(1, 2),
    )

    # 5. Bind-time COALESCE short-circuit after non-null constant.
    assert_parity(
        'arch20261214_coalesce_non_null_const_short_circuits_dead_tail',
        'SELECT id, COALESCE(\'fixed\', (1 / 0)::text, pg_catalog.to_timestamp(\'bad\', \'YYYY\')::text) '
        'FROM arch_num_boundary ORDER BY id;',
        expect_yaap=True,
        workers_list=(1, 2),
    )

    # 6. LATERAL (... LIMIT k) dead wide-column projection compaction + leader_participation OutputRing drain under soft_limit=1.
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
CREATE TABLE arch_win_left (id int, grp int, payload text);
INSERT INTO arch_win_left
SELECT g, g % 16, 'p_' || lpad((g % 50)::text, 4, '0') || repeat('w', 64)
FROM generate_series(1, 320) g;
CREATE TABLE arch_win_right (id int, grp int, payload text);
INSERT INTO arch_win_right
SELECT g, g % 16, 'p_' || lpad((g % 50)::text, 4, '0') || repeat('w', 64)
FROM generate_series(1, 320) g;
ANALYZE arch_win_left;
ANALYZE arch_win_right;
""")
    assert_parity(
        'arch20261214_lateral_limit_dead_cols_window_leader_ring_drain',
        'SELECT count(*), min(w0), max(w0) FROM ('
        '  SELECT max(sub.keep_v) OVER (PARTITION BY sub.c_const ORDER BY r0.grp, r0.id) AS w0 '
        '  FROM arch_win_left r0, '
        '  LATERAL ('
        '    SELECT r0.grp AS dead0, r0.payload AS dead1, r1.payload AS dead2, '
        '           r0.id AS dead3, r1.grp AS keep_v, 74 AS c_const, '
        '           (SELECT max(id) FROM arch_num_boundary) AS dead_sq '
        '    FROM arch_win_right r1 '
        '    WHERE (CAST(NULL AS text) >= r0.payload) OR (r1.payload <= r0.payload) '
        '    LIMIT 45'
        '  ) sub'
        ') q;',
        expect_yaap=True,
        extra_setup='SET pg_yaap.memory_limit = 16;\n',
        workers_list=(1, 4),
    )


def test_pr79_review_fixes():
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
CREATE TABLE pr79_nn (id int NOT NULL, v int NOT NULL);
INSERT INTO pr79_nn VALUES (1, 10), (2, 20), (3, 30), (4, 40), (5, 50);
CREATE TABLE pr79_rhs (id int NOT NULL, v int NOT NULL);
INSERT INTO pr79_rhs VALUES (1, 20), (2, 10), (3, 50), (4, 40), (5, 30);
CREATE TABLE pr79_empty (id int);
CREATE TABLE pr79_multi (x int);
INSERT INTO pr79_multi VALUES (1), (2);
ANALYZE pr79_nn;
ANALYZE pr79_rhs;
ANALYZE pr79_empty;
ANALYZE pr79_multi;
""")

    # 1. Conditioned SEMI/ANTI/MARK joins MUST preserve ORDER BY ... LIMIT 1 on RHS.
    for qname, qsql in (
        (
            'pr79_conditioned_semi_in_limit_1',
            'SELECT id, v FROM pr79_nn '
            'WHERE v IN (SELECT v FROM pr79_rhs ORDER BY id LIMIT 1) '
            'ORDER BY id;',
        ),
        (
            'pr79_conditioned_anti_all_limit_1',
            'SELECT id, v FROM pr79_nn '
            'WHERE v > ALL (SELECT v FROM pr79_rhs ORDER BY id LIMIT 1) '
            'ORDER BY id;',
        ),
        (
            'pr79_conditioned_mark_not_in_limit_1',
            'SELECT id, v FROM pr79_nn '
            'WHERE v NOT IN (SELECT v FROM pr79_rhs ORDER BY id LIMIT 1) '
            'ORDER BY id;',
        ),
        (
            'pr79_conditioned_mark_select_in_limit_1',
            'SELECT id, (v IN (SELECT v FROM pr79_rhs ORDER BY id LIMIT 1)) AS hit '
            'FROM pr79_nn ORDER BY id;',
        ),
    ):
        assert_parity(qname, qsql, expect_yaap=True, workers_list=(1, 2))

    # 2. Unbounded multi-row scalar subquery inside empty / non-matching LATERAL branch must not raise 21000,
    #    while safe LIMIT 1 scalar subquery still runs on YAAP.
    for qname, qsql in (
        (
            'pr79_lateral_empty_branch_multi_row_scalar_subq',
            'SELECT o.id, sub.s FROM pr79_nn o '
            'CROSS JOIN LATERAL ('
            '  SELECT (SELECT x FROM pr79_multi) AS s '
            '  FROM pr79_empty i WHERE i.id = o.id'
            ') sub ORDER BY o.id;',
        ),
        (
            'pr79_lateral_nomatch_branch_multi_row_scalar_subq',
            'SELECT o.id, sub.s FROM pr79_nn o '
            'CROSS JOIN LATERAL ('
            '  SELECT (SELECT x FROM pr79_multi) AS s '
            '  FROM pr79_nn i WHERE i.id = o.id + 1000'
            ') sub ORDER BY o.id;',
        ),
        (
            'pr79_lateral_safe_limit1_scalar_subq',
            'SELECT o.id, sub.s FROM pr79_nn o '
            'CROSS JOIN LATERAL ('
            '  SELECT (SELECT x FROM pr79_multi ORDER BY x LIMIT 1) AS s '
            '  FROM pr79_nn i WHERE i.id <= o.id ORDER BY i.id LIMIT 1'
            ') sub ORDER BY o.id;',
        ),
    ):
        assert_parity(qname, qsql, expect_yaap=True, workers_list=(1, 2))

    # 3. Revoked STABLE SECURITY DEFINER user function must not execute during bind or EXPLAIN.
    sec_role = f'yaap_pr79_unpriv_{os.getpid()}'
    try:
        checked_sql(f"""
SET search_path TO {SCHEMA}, public;
DROP ROLE IF EXISTS {sec_role};
CREATE ROLE {sec_role} NOLOGIN;
GRANT USAGE ON SCHEMA {SCHEMA} TO {sec_role};
CREATE FUNCTION {SCHEMA}.pr79_secret_stable(x int) RETURNS int
LANGUAGE plpgsql STABLE SECURITY DEFINER AS $$
BEGIN
    RAISE NOTICE 'PR79_SECRET_FN_EXECUTED';
    RETURN x;
END;
$$;
REVOKE ALL ON FUNCTION {SCHEMA}.pr79_secret_stable(int) FROM PUBLIC;
""")
        exp_res = run_sql(
            setup_prefix(workers=1, enabled=True, extra=f'SET ROLE {sec_role};\n')
            + f'EXPLAIN (COSTS OFF) SELECT {SCHEMA}.pr79_secret_stable(1);'
        )
        if (
            exp_res.returncode == 0
            or 'PR79_SECRET_FN_EXECUTED' in exp_res.stderr
            or 'PR79_SECRET_FN_EXECUTED' in exp_res.stdout
            or 'permission denied' not in exp_res.stderr.lower()
        ):
            raise AssertionError(
                f'pr79_revoked_stable_secdef_explain unexpected result:\nstdout={exp_res.stdout}\nstderr={exp_res.stderr}'
            )
        print('[PASS] pr79_revoked_stable_secdef_explain_no_exec', flush=True)

        sel_res = run_sql(
            setup_prefix(workers=1, enabled=True, extra=f'SET ROLE {sec_role};\n')
            + f'SELECT {SCHEMA}.pr79_secret_stable(1);'
        )
        if (
            sel_res.returncode == 0
            or 'PR79_SECRET_FN_EXECUTED' in sel_res.stderr
            or 'PR79_SECRET_FN_EXECUTED' in sel_res.stdout
            or 'permission denied' not in sel_res.stderr.lower()
        ):
            raise AssertionError(
                f'pr79_revoked_stable_secdef_select unexpected result:\nstdout={sel_res.stdout}\nstderr={sel_res.stderr}'
            )
        print('[PASS] pr79_revoked_stable_secdef_select_permission_denied', flush=True)
    finally:
        run_sql(f'DROP FUNCTION IF EXISTS {SCHEMA}.pr79_secret_stable(int);\nDROP ROLE IF EXISTS {sec_role};\n')

    # 4. Built-in polymorphic STABLE functions (to_json, to_jsonb, format) stay on YAAP with fmgr_info_set_expr.
    for qname, qsql in (
        ('pr79_builtin_poly_stable_to_json', 'SELECT pg_catalog.to_json(id)::text FROM pr79_nn ORDER BY id;'),
        ('pr79_builtin_poly_stable_to_jsonb', 'SELECT pg_catalog.to_jsonb(1)::text FROM pr79_nn ORDER BY id;'),
        ('pr79_builtin_poly_stable_format', "SELECT pg_catalog.format('%s-%s', 42, id) FROM pr79_nn ORDER BY id;"),
    ):
        assert_parity(qname, qsql, expect_yaap=True, workers_list=(1, 2))

    # 5. DuckDB arbitration (AGENTS.md Invariant #8): without PG prosupport emulation,
    #    WHERE FALSE and strict-NULL interval comparisons fold/short-circuit cleanly to 0 rows on YAAP.
    for qname, q_cast_tm in (
        (
            'pr79_prosupport_widened_cast_typmod_where_false',
            "SELECT pg_catalog.interval(make_interval(days => id), CAST('40'::int2 AS int4)) "
            'FROM pr79_nn WHERE FALSE;',
        ),
        (
            'pr79_prosupport_widened_cast_typmod_null_cmp',
            'SELECT id FROM pr79_nn '
            "WHERE pg_catalog.interval(make_interval(days => id), CAST('40'::int2 AS int4)) <= NULL::interval;",
        ),
    ):
        assert_yaap_result(qname, q_cast_tm, '', workers_list=(1, 2))


def test_sqlsmith_run_49334757102_fixes():
    """Regression coverage for Nightly SQLsmith run 49334757102 architectural fixes."""
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
CREATE TABLE arch2_empty (id int, val text);
CREATE TABLE arch2_extreme_i8 (id int, i4 int, v_big bigint);
INSERT INTO arch2_extreme_i8 VALUES
  (1, 2147483647, -9223372036854775808),
  (2, 10, 0),
  (3, 20, 9223372036854775807);
ANALYZE arch2_extreme_i8;

CREATE TABLE arch2_wide_toast (id int, big_txt text);
INSERT INTO arch2_wide_toast
SELECT g, 'hdr_' || lpad((g % 19)::text, 4, '0') || '_' || repeat(chr(97 + (g % 23)), 4200)
FROM generate_series(1, 180) g;
ANALYZE arch2_wide_toast;

CREATE OR REPLACE FUNCTION arch2_nested_sql_fn(lim int)
RETURNS bigint
LANGUAGE sql
STABLE
AS $$
  SELECT count(*) FROM arch_win_left r1 JOIN arch_win_right r2 ON r1.id = r2.id WHERE r1.id <= lim;
$$;
""")

    # 1. Nested ExecutorRun hook bypass: fallback query calling SQL function / pg_get_ruledef
    #    must not trigger recursive pg_yaap parallel planner/worker startup.
    assert_parity(
        'run49334757102_executor_nesting_bypasses_inner_sql_fn_hooks',
        'SELECT id, arch2_nested_sql_fn(id), pg_catalog.pg_get_ruledef(0::oid) '
        'FROM arch_num_boundary ORDER BY id;',
        expect_yaap=False,
        workers_list=(1, 4),
    )

    # 2. Unreferenced non-inverted JOIN_MARK must not become row-filtering JOIN_SEMI (cba4ce020cb4).
    assert_parity(
        'run49334757102_unreferenced_exists_mark_preserves_outer_rows',
        'SELECT id, CASE WHEN EXISTS (SELECT 1 FROM arch2_empty e WHERE e.id = arch_num_boundary.id) '
        '                THEN CAST(NULL AS int) ELSE CAST(NULL AS int) END '
        'FROM arch_num_boundary ORDER BY id;',
        expect_yaap=True,
        workers_list=(1, 2),
    )

    # 3. BoolExpr pre-SubLink deterministic short-circuit + onetime_gate below throwing projection.
    assert_parity(
        'run49334757102_boolexpr_short_circuit_and_onetime_gate_below_projection',
        'SELECT id FROM arch_num_boundary '
        'WHERE (18 IS NOT NULL) OR EXISTS (SELECT 1 FROM arch_num_boundary WHERE 1 / 0 = 1) '
        'ORDER BY id;',
        expect_yaap=True,
        workers_list=(1, 2),
    )
    assert_parity(
        'run49334757102_false_onetime_gate_suppresses_throwing_projection',
        'SELECT 1 / (id - id) FROM arch_num_boundary WHERE (SELECT max(id) FROM arch_num_boundary) < -999999;',
        expect_yaap=True,
        workers_list=(1, 2),
    )

    # 4. Statically empty LATERAL inputs short-circuit cleanly to 0 rows on YAAP
    #    (Invariant #8: do not emulate PG-18 LIMIT subquery pull-up barriers).
    for qname, qsql in (
        (
            'run49334757102_empty_lateral_short_circuits_scalar_sublink',
            'SELECT NULL AS c2 FROM LATERAL (SELECT WHERE NULL LIMIT ALL) AS subq_0 '
            'WHERE (SELECT NULL) ~<~ (SELECT NULL FROM arch_win_left);',
        ),
        (
            'run49334757102_empty_lateral_short_circuits_throwing_outer_filter',
            'SELECT sub.k, r0.id FROM arch_num_boundary r0, '
            'LATERAL (SELECT r1.id AS k FROM arch_win_left r1 WHERE CAST(NULL AS text) > r1.payload LIMIT 5) sub '
            'WHERE pg_catalog.numrange(r0.id::numeric, r0.id::numeric, \'bad_flags\') < pg_catalog.numrange(0, 1);',
        ),
        (
            'run49334757102_empty_lateral_short_circuits_multi_single_outer_filter',
            'SELECT r0.id, sub.c0 FROM arch2_extreme_i8 r0, '
            'LATERAL (SELECT r1.id AS c0 FROM arch_win_left r1 '
            '         WHERE (CAST(NULL AS text) >= r1.payload) AND (r1.payload ~* r0.id::text) LIMIT 5) sub '
            'WHERE COALESCE(pg_catalog.bpchar((SELECT \'X\'::bpchar FROM arch_win_left LIMIT 1 OFFSET 1), '
            '               r0.i4, true), '
            '               (SELECT max(payload)::bpchar FROM arch_win_left)) ~<~ '
            '      COALESCE((SELECT min(payload)::bpchar FROM arch_win_right), \'Z\'::bpchar);',
        ),
    ):
        for w in (1, 2):
            exp = checked_sql(setup_prefix(workers=w, enabled=True) + f'EXPLAIN (COSTS OFF) {qsql}')
            if 'Planner: YAAP optimizer' not in exp:
                raise AssertionError(f'{qname} (w={w}) expected YAAP path, got:\n{exp}')
            out = checked_sql(setup_prefix(workers=w, enabled=True) + qsql)
            if out != '':
                raise AssertionError(f'{qname} (w={w}) expected empty output, got {out!r}')
        print(f'[PASS] {qname}', flush=True)

    # 5. Unsortable Window PARTITION BY xid & extreme BIGINT VAR_POP/VAR_SAMP fallback.
    assert_error(
        'run49334757102_window_unsortable_partition_by_xid_rejected',
        'SELECT count(*) OVER (PARTITION BY xmin) FROM arch_num_boundary;',
        'could not implement window PARTITION BY',
        expect_yaap=None,
        workers_list=(1,),
    )
    assert_parity(
        'run49334757102_extreme_bigint_variance_executes_on_yaap',
        'SELECT round(var_pop(v_big), 2), round(var_samp(v_big), 2), '
        'round(stddev_pop(v_big), 2), round(stddev_samp(v_big), 2) FROM arch2_extreme_i8;',
        expect_yaap=True,
        workers_list=(1, 2),
    )
    for num_mode in ('bounded', 'strict'):
        assert_parity(
            f'pr330_bigint_var_stddev_unrounded_exact_dscale_{num_mode}',
            'SELECT var_pop(v_big), var_samp(v_big), stddev_pop(v_big), stddev_samp(v_big), '
            'scale(var_pop(v_big)), scale(stddev_samp(v_big)) FROM arch2_extreme_i8;',
            expect_yaap=True,
            extra_setup=f"SET pg_yaap.numeric_mode = '{num_mode}';\n",
            workers_list=(1, 2),
        )
        assert_parity(
            f'pr330_bigint_var_stddev_select_div_scale_small_{num_mode}',
            'SELECT var_pop(v), var_samp(v), stddev_pop(v), stddev_samp(v), '
            'scale(var_samp(v)), scale(stddev_samp(v)) '
            'FROM (VALUES (1::bigint), (2::bigint), (4::bigint)) t(v);',
            expect_yaap=True,
            extra_setup=f"SET pg_yaap.numeric_mode = '{num_mode}';\n",
            workers_list=(1, 2),
        )
        assert_parity(
            f'pr330_bigint_var_stddev_16digit_boundary_{num_mode}',
            'SELECT var_pop(v), var_samp(v), round(var_samp(v), 2), '
            'stddev_pop(v), stddev_samp(v), scale(var_samp(v)), scale(stddev_samp(v)) '
            'FROM (VALUES (0::bigint), (0::bigint), (100000000::bigint)) t(v);',
            expect_yaap=True,
            extra_setup=f"SET pg_yaap.numeric_mode = '{num_mode}';\n",
            workers_list=(1, 2),
        )
        assert_parity(
            f'pr330_bigint_var_stddev_mid_1e9_rscale0_{num_mode}',
            'SELECT var_pop(v), var_samp(v), stddev_pop(v), stddev_samp(v), '
            'scale(stddev_pop(v)), scale(stddev_samp(v)) '
            'FROM (VALUES (0::bigint), (1000000000::bigint)) t(v);',
            expect_yaap=True,
            extra_setup=f"SET pg_yaap.numeric_mode = '{num_mode}';\n",
            workers_list=(1, 2),
        )
        assert_parity(
            f'pr330_bigint_var_stddev_fractional_{num_mode}',
            'SELECT var_pop(v), var_samp(v), stddev_pop(v), stddev_samp(v), '
            'scale(var_pop(v)), scale(stddev_pop(v)) '
            'FROM (VALUES (0::bigint), (1::bigint)) t(v);',
            expect_yaap=True,
            extra_setup=f"SET pg_yaap.numeric_mode = '{num_mode}';\n",
            workers_list=(1, 2),
        )
    assert_parity(
        'pr330_binder_expr_key_live_subquery_in_group_agg_window',
        'SELECT (SELECT max(id) FROM arch_num_boundary) AS sub_g, '
        'sum((SELECT 1)) AS sub_agg, '
        'count(*) FILTER (WHERE EXISTS (SELECT 1 FROM arch_num_boundary a WHERE a.id = r.id)) OVER () AS sub_win '
        'FROM arch_num_boundary r '
        'GROUP BY (SELECT max(id) FROM arch_num_boundary), r.id '
        'ORDER BY r.id;',
        expect_yaap=True,
        workers_list=(1, 2),
    )

    # 6. Correlated EXISTS with DISTINCT + unused scalar stddev & unused Cartesian branches behind JOIN_SINGLE.
    assert_parity(
        'run49334757102_exists_distinct_dead_stddev_decorrelates_cleanly',
        'SELECT count(*) FROM arch_win_left r0 WHERE EXISTS ('
        '  SELECT FROM ('
        '    SELECT DISTINCT (SELECT pg_catalog.stddev(id::numeric(12,2)) FROM arch_win_right) AS c0 '
        '    FROM arch_win_right r1 WHERE r1.grp <> r0.grp'
        '  ) sub WHERE TRUE AND r0.id IS NOT NULL'
        ');',
        expect_yaap=True,
        extra_setup='SET pg_yaap.memory_limit = 16;\n',
        workers_list=(1, 2),
    )
    assert_parity(
        'run49334757102_exists_unused_cartesian_behind_scalar_single_bounded',
        'SELECT count(*) FROM arch_win_left r0 WHERE FALSE OR EXISTS ('
        '  SELECT sub.c1, r0.id, r1.grp FROM arch_win_right r1, '
        '  LATERAL (SELECT r0.id AS c0, r2.payload AS c1 FROM arch_win_left r2 WHERE TRUE) sub '
        '  WHERE (CAST(NULL AS text) > sub.c1) '
        '     OR ((SELECT max(id) FROM arch_num_boundary) > r0.id) '
        '  LIMIT 50'
        ');',
        expect_yaap=True,
        workers_list=(1, 4),
    )

    # 7. Hybrid hash join streaming probe releases non-inline string memory reservations per chunk (b8f51a8decd9).
    assert_parity(
        'run49334757102_hybrid_probe_releases_wide_string_chunk_charges',
        'SELECT count(*), max(length(s.big_txt)) FROM ('
        '  SELECT s0.big_txt FROM arch_win_left r0 '
        '  INNER JOIN arch2_wide_toast r1 ON (18 IS NOT NULL) '
        '  RIGHT JOIN arch2_wide_toast s0 ON (r1.big_txt = s0.big_txt) '
        '  WHERE s0.id <= 15'
        ') s;',
        expect_yaap=True,
        extra_setup='SET pg_yaap.memory_limit = 16;\n',
        workers_list=(1, 4),
    )

    # 8. Review fix: nested correlated LATERAL inside EXISTS must NOT bound correlated left driver with LIMIT 1.
    assert_parity(
        'run49334757102_exists_nested_correlated_lateral_driver_not_bounded_to_1',
        'SELECT id FROM pr79_nn o '
        'WHERE EXISTS ('
        '  SELECT 1 FROM pr79_nn t1, '
        '  LATERAL (SELECT 1 FROM pr79_rhs t2 WHERE t2.id = t1.id AND t2.v = 50) s '
        '  WHERE o.id > 0'
        ') ORDER BY id;',
        expect_yaap=True,
        workers_list=(1, 2),
    )


def test_pr81_review_fixes():
    """Regression coverage for PR #81 post-review kernel hardening."""
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
CREATE TABLE pr81_small_i8_unanalyzed (id int, v_small bigint);
INSERT INTO pr81_small_i8_unanalyzed VALUES
  (1, -100000),
  (2, 0),
  (3, 250000),
  (4, 500000);

CREATE TABLE pr81_extreme_i8_unanalyzed (id int, v_big bigint);
INSERT INTO pr81_extreme_i8_unanalyzed VALUES
  (1, -9223372036854775808),
  (2, 0),
  (3, 9223372036854775807);

CREATE TABLE pr81_part_extreme (k int, v_big bigint) PARTITION BY RANGE (k);
CREATE TABLE pr81_part_extreme_p1 PARTITION OF pr81_part_extreme FOR VALUES FROM (0) TO (10);
CREATE TABLE pr81_part_extreme_p2 PARTITION OF pr81_part_extreme FOR VALUES FROM (10) TO (20);
INSERT INTO pr81_part_extreme VALUES
  (1, -9223372036854775808),
  (2, 0),
  (15, 9223372036854775807);
ANALYZE pr81_part_extreme;

CREATE TABLE pr81_part_small (k int, v_small bigint) PARTITION BY RANGE (k);
CREATE TABLE pr81_part_small_p1 PARTITION OF pr81_part_small FOR VALUES FROM (0) TO (10);
CREATE TABLE pr81_part_small_p2 PARTITION OF pr81_part_small FOR VALUES FROM (10) TO (20);
INSERT INTO pr81_part_small VALUES (1, 100), (2, 200), (15, 450);
ANALYZE pr81_part_small;
""")

    # 1A & 1B: Bounded-mode small BIGINT variance/stddev (analyzed, un-analyzed, partitioned stainherit=true,
    #          and FILTER/CASE referencing extreme BIGINT in boolean WHEN condition) stays on YAAP,
    #          while un-analyzed & parent-only ANALYZE extreme BIGINT delegates cleanly to PostgreSQL.
    assert_parity(
        'pr81_small_bigint_unanalyzed_variance_stays_yaap',
        'SELECT round(var_pop(v_small), 2), round(var_samp(v_small), 2), '
        'round(stddev_pop(v_small), 6), round(stddev_samp(v_small), 6) '
        'FROM pr81_small_i8_unanalyzed;',
        expect_yaap=True,
        workers_list=(1, 2),
    )
    assert_parity(
        'pr81_small_bigint_filter_on_extreme_when_stays_yaap',
        'SELECT round(var_pop(id::bigint) FILTER (WHERE v_big >= 0), 6), '
        'round(var_samp(CASE WHEN v_big < 0 THEN 10::bigint ELSE 30::bigint END), 6) '
        'FROM arch2_extreme_i8;',
        expect_yaap=True,
        workers_list=(1, 2),
    )
    assert_parity(
        'pr81_extreme_bigint_unanalyzed_stays_yaap',
        'SELECT round(var_pop(v_big), 2), round(var_samp(v_big), 2) '
        'FROM pr81_extreme_i8_unanalyzed;',
        expect_yaap=True,
        workers_list=(1, 2),
    )
    assert_parity(
        'pr81_part_parent_only_analyze_extreme_bigint_stays_yaap',
        'SELECT round(var_pop(v_big), 2), round(var_samp(v_big), 2) '
        'FROM pr81_part_extreme;',
        expect_yaap=True,
        workers_list=(1, 2),
    )
    assert_parity(
        'pr81_part_parent_only_analyze_small_bigint_stays_yaap',
        'SELECT round(var_pop(v_small), 6), round(var_samp(v_small), 6) '
        'FROM pr81_part_small;',
        expect_yaap=True,
        workers_list=(1, 2),
    )

    # Temp table without ANALYZE holding extreme BIGINT in the same session.
    temp_sql = (
        'CREATE TEMP TABLE pr81_tmp_extreme (v bigint);\n'
        'INSERT INTO pr81_tmp_extreme VALUES (-9223372036854775808), (9223372036854775807);\n'
        'SELECT round(var_pop(v), 2), round(var_samp(v), 2) FROM pr81_tmp_extreme;\n'
    )
    pg_tmp = checked_sql(setup_prefix(workers=1, enabled=False) + temp_sql)
    yaap_tmp = checked_sql(setup_prefix(workers=2, enabled=True) + temp_sql)
    if yaap_tmp != pg_tmp:
        raise AssertionError(f'pr81_temp_unanalyzed_extreme_bigint mismatch:\nPG={pg_tmp}\nYAAP={yaap_tmp}')
    print('[PASS] pr81_temp_unanalyzed_extreme_bigint_parity', flush=True)

    # 1C: Non-TABLE_SCAN BIGINT variance across VALUES, UNION ALL, and inner GROUP BY / MAX / SUM
    #     executes natively on YAAP via the O(1) 256-bit VarNumeric accumulator.
    assert_parity(
        'pr81_values_extreme_bigint_variance_stays_yaap',
        'SELECT round(var_pop(v), 2), round(var_samp(v), 2) '
        "FROM (VALUES ('-9223372036854775808'::bigint), (9223372036854775807::bigint)) t(v);",
        expect_yaap=True,
        workers_list=(1, 2),
    )
    assert_parity(
        'pr81_values_small_bigint_variance_stays_yaap',
        'SELECT round(var_pop(v), 6), round(var_samp(v), 6) '
        'FROM (VALUES (10::bigint), (20::bigint), (40::bigint)) t(v);',
        expect_yaap=True,
        workers_list=(1, 2),
    )
    assert_parity(
        'pr81_union_all_extreme_bigint_variance_stays_yaap',
        'SELECT round(var_pop(v), 2) FROM ('
        '  SELECT v_small AS v FROM pr81_part_small '
        '  UNION ALL '
        '  SELECT v_big AS v FROM arch2_extreme_i8'
        ') u;',
        expect_yaap=True,
        workers_list=(1, 2),
    )
    assert_parity(
        'pr81_union_all_small_bigint_variance_stays_yaap',
        'SELECT round(var_pop(v), 2) FROM ('
        '  SELECT v_small AS v FROM pr81_part_small '
        '  UNION ALL '
        '  SELECT v_small AS v FROM pr81_small_i8_unanalyzed'
        ') u;',
        expect_yaap=True,
        workers_list=(1, 2),
    )
    assert_parity(
        'pr81_inner_agg_max_extreme_bigint_variance_stays_yaap',
        'SELECT round(var_pop(m), 2) FROM ('
        '  SELECT id, max(v_big) AS m FROM arch2_extreme_i8 GROUP BY id'
        ') g;',
        expect_yaap=True,
        workers_list=(1, 2),
    )
    assert_parity(
        'pr81_inner_agg_max_small_bigint_variance_stays_yaap',
        'SELECT round(var_pop(m), 6) FROM ('
        '  SELECT k, max(v_small) AS m FROM pr81_part_small GROUP BY k'
        ') g;',
        expect_yaap=True,
        workers_list=(1, 2),
    )

    # 2. SingleJoinPlacement hoists pure projection above JOIN_SINGLE filter;
    #    below a DISTINCT/ORDER barrier, throwing projection executes (matching DuckDB per Invariant #8).
    assert_parity(
        'pr81_false_onetime_gate_below_filter_and_throwing_projection',
        'SELECT sub.bad '
        'FROM (SELECT id, 1 / (id - id) AS bad FROM arch_num_boundary) sub '
        'WHERE sub.id > 0 AND (SELECT max(id) FROM arch_num_boundary) < -999999;',
        expect_yaap=True,
        workers_list=(1, 2),
    )
    assert_error(
        'pr81_false_onetime_gate_below_distinct_order_and_throwing_projection',
        'SELECT sub.bad '
        'FROM (SELECT DISTINCT id, 1 / (id - id) AS bad FROM arch_num_boundary ORDER BY id) sub '
        'WHERE sub.id > 0 AND (SELECT max(id) FROM arch_num_boundary) < -999999;',
        'division by zero',
        expect_yaap=True,
        workers_list=(1, 2),
    )

    # 4. TryFoldImmutableHostConstToExpr must NOT fold built-in STABLE subtrees across PREPARE + SET TimeZone + EXECUTE.
    prep_tz_sql = (
        "SET plan_cache_mode = force_generic_plan;\n"
        "SET TimeZone = 'UTC';\n"
        "PREPARE p_pr81_tz AS "
        "SELECT id, "
        "pg_catalog.hashtext(('2026-06-01 00:00:00+00'::timestamptz)::text), "
        "pg_catalog.md5(pg_catalog.to_char('2026-06-01 00:00:00+00'::timestamptz, 'YYYY-MM-DD HH24:MI')) "
        "FROM arch_num_boundary WHERE id <= 2 ORDER BY id;\n"
    )
    exec_tz_sql = (
        "EXECUTE p_pr81_tz;\n"
        "SET TimeZone = 'Asia/Shanghai';\n"
        "EXECUTE p_pr81_tz;\n"
        "DEALLOCATE p_pr81_tz;\n"
    )
    pg_tz_out = checked_sql(setup_prefix(workers=1, enabled=False) + prep_tz_sql + exec_tz_sql)
    for w in (1, 2):
        exp_tz = checked_sql(
            setup_prefix(workers=w, enabled=True)
            + prep_tz_sql
            + "EXPLAIN (COSTS OFF) EXECUTE p_pr81_tz;\n"
            + "DEALLOCATE p_pr81_tz;\n"
        )
        if 'Planner: YAAP optimizer' not in exp_tz:
            raise AssertionError(f'pr81_prepare_timezone_host_fold (workers={w}) fell back to PG:\n{exp_tz}')
        yaap_tz_out = checked_sql(setup_prefix(workers=w, enabled=True) + prep_tz_sql + exec_tz_sql)
        if yaap_tz_out != pg_tz_out:
            raise AssertionError(
                f'pr81_prepare_timezone_host_fold (workers={w}) mismatch:\nPG:\n{pg_tz_out}\nYAAP:\n{yaap_tz_out}'
            )
    print('[PASS] pr81_prepare_timezone_stable_subtree_not_frozen', flush=True)

    # 5B. ExecutorFinish AFTER-trigger SPI guard & XACT_EVENT_ABORT nesting reset recovery.
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
CREATE TABLE pr81_dml_src (id int);
CREATE TABLE pr81_dml_audit (cnt bigint);
CREATE OR REPLACE FUNCTION pr81_after_ins_trig_fn() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    INSERT INTO pr81_dml_audit
    SELECT count(*) FROM arch_win_left r1 JOIN arch_win_right r2 ON r1.id = r2.id;
    RETURN NULL;
END;
$$;
CREATE TRIGGER pr81_after_ins_trig
AFTER INSERT ON pr81_dml_src
FOR EACH STATEMENT EXECUTE FUNCTION pr81_after_ins_trig_fn();
""")
    abort_and_trigger_sql = (
        "BEGIN;\n"
        "SELECT 1 / (id - id) FROM arch_num_boundary;\n"
    )
    aborted = run_sql(setup_prefix(workers=2, enabled=True) + abort_and_trigger_sql)
    if aborted.returncode == 0 or 'division by zero' not in aborted.stderr.lower():
        raise AssertionError(f'pr81_xact_abort expected division by zero:\n{aborted.stderr}')
    follow_up = checked_sql(
        setup_prefix(workers=2, enabled=True)
        + "INSERT INTO pr81_dml_src VALUES (1);\n"
        + "EXPLAIN (COSTS OFF) SELECT count(*) FROM arch_win_left r1 JOIN arch_win_right r2 ON r1.id = r2.id;\n"
        + "SELECT cnt FROM pr81_dml_audit;\n"
    )
    if 'Planner: YAAP optimizer' not in follow_up or '320' not in follow_up:
        raise AssertionError(f'pr81_executor_finish_and_abort_recovery unexpected output:\n{follow_up}')
    print('[PASS] pr81_executor_finish_and_xact_abort_nesting_recovery', flush=True)


def test_sqlsmith_run_49517828515_fixes():
    """Regression coverage for Nightly SQLsmith Run #49517828515 (Issues #84-#88 + 9 deferred_cap clusters)."""
    unpriv_role = f'yaap_r49517_unpriv_{os.getpid()}'
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
DROP ROLE IF EXISTS {unpriv_role};
CREATE ROLE {unpriv_role} NOLOGIN;

CREATE TABLE r49517_base (
    id int NOT NULL,
    grp int,
    bad_flags text NOT NULL,
    payload text
);
INSERT INTO r49517_base VALUES
  (1, 10, 'invalid_flags', 'alpha'),
  (2, 20, 'invalid_flags', 'beta'),
  (3, 10, 'invalid_flags', 'gamma');

CREATE TABLE r49517_empty (
    id int NOT NULL,
    txt text
);

CREATE TABLE r49517_big (
    id int NOT NULL,
    g1 text,
    g2 text,
    v int
);
INSERT INTO r49517_big
SELECT i,
       'grp_a_' || (i % 97)::text || '_' || repeat('x', 24),
       'grp_b_' || (i % 53)::text || '_' || repeat('y', 24),
       i % 100
FROM generate_series(1, 1200) i;

CREATE TABLE r49517_secret (secret_col text);
INSERT INTO r49517_secret VALUES ('top_secret');

CREATE FUNCTION {SCHEMA}.r49517_denied_fn(int4) RETURNS int4
  AS 'int4inc' LANGUAGE internal IMMUTABLE STRICT PARALLEL SAFE;
REVOKE ALL ON FUNCTION {SCHEMA}.r49517_denied_fn(int4) FROM PUBLIC;
REVOKE ALL ON TABLE r49517_secret FROM PUBLIC;

GRANT USAGE ON SCHEMA {SCHEMA} TO {unpriv_role};
GRANT SELECT ON r49517_base, r49517_empty, r49517_big TO {unpriv_role};

ANALYZE r49517_base;
ANALYZE r49517_empty;
ANALYZE r49517_big;
""")

    # 1. Cluster 1 (#84, #85): Self-comparison contradiction (col < col) + runtime 0-row
    #    pipeline gating across multi-way CROSS_PRODUCT and HASH_JOIN + uncorrelated JOIN_SINGLE gate.
    assert_parity(
        'run49517828515_self_contradiction_and_zero_row_join_gate',
        'SELECT count(*) FROM r49517_big a '
        'CROSS JOIN r49517_big b '
        'INNER JOIN (SELECT id FROM r49517_big c WHERE c.id < c.id) e ON a.id = e.id;',
        expect_yaap=True,
        workers_list=(1, 4),
    )
    assert_parity(
        'run49517828515_uncorrelated_single_only_gate_short_circuits_cross_product',
        'SELECT count(*) FROM r49517_big a CROSS JOIN r49517_big b '
        'WHERE (SELECT max(id) FROM r49517_base) < 0;',
        expect_yaap=True,
        workers_list=(1, 4),
    )

    # 2. Cluster 2 (182820426aa6): Parallel wide-group HashAggregate under tight
    #    memory_limit=64MB, memory_soft_limit=1MB must not exhaust shared-segment arena (53200).
    assert_parity(
        'run49517828515_hash_agg_segment_budget_under_64mb_soft_1mb',
        'SELECT count(*), sum(s) FROM ('
        '  SELECT g1, g2, sum(v) AS s, max(g1), min(g2) '
        '  FROM r49517_big GROUP BY g1, g2'
        ') sub;',
        expect_yaap=True,
        extra_setup='SET pg_yaap.memory_limit = 16;\n',
        workers_list=(1, 4),
    )

    # 3. Cluster 3 & 4 (#86 49120f7dd418, 1eafe9088c66):
    #    - Plan-time eval_const_expressions error over empty table delegates cleanly to PG;
    #    - runtime_derived NULL (from CASE / NOT NULL Var) and NULLIF equality must NOT erase throwing args.
    server_version_num = int(checked_sql('SHOW server_version_num;').strip())
    const_bad_flags = (
        'CAST(pg_catalog.icu_unicode_version() AS text)'
        if server_version_num >= 170000
        else "pg_catalog.repeat('x', 2)"
    )
    assert_yaap_result(
        'run49517828515_empty_table_short_circuits_const_range_error',
        'SELECT 1 FROM r49517_empty '
        f'WHERE pg_catalog.numrange(NULL, NULL, {const_bad_flags}) '
        '      <@ pg_catalog.nummultirange();',
        '',
        workers_list=(1, 2),
    )
    # Invariant #8: YAAP evaluates NullTest uniformly across PG 15-19 without emulating
    # PG 19's version-specific eval_const_expressions() NOT NULL Var folding timing.
    assert_error(
        'run49517828515_nullif_not_null_case_preserves_throwing_rhs',
        'SELECT NULLIF('
        '  CASE WHEN r.id IS NOT NULL THEN NULL ELSE CAST(NULL AS daterange) END, '
        '  pg_catalog.daterange(NULL, NULL, r.bad_flags)'
        ') FROM r49517_base r;',
        'invalid range bound flags',
        expect_yaap=True,
        workers_list=(1, 2),
    )
    assert_parity(
        'run52946616516_nullif_const_null_folds_throwing_rhs',
        'SELECT NULL FROM r49517_base r '
        'WHERE r.id = NULLIF(CAST(NULL AS int2), '
        '  pg_catalog.int2pl((SELECT max(id)::int2 + 32760::int2 FROM r49517_base), 100::int2));',
        expect_yaap=True,
        workers_list=(1, 2),
    )
    assert_parity(
        'run52946616516_nullif_const_null_guards_sibling_multirow_subquery',
        'SELECT NULL '
        'WHERE pg_catalog.array_to_tsvector(NULLIF(NULL, CAST(NULL AS _text))) '
        '      <= CASE WHEN (SELECT id FROM r49517_base) < 0 THEN NULL ELSE CAST(NULL AS tsvector) END;',
        expect_yaap=True,
        workers_list=(1, 2),
    )
    assert_error(
        'run52946616516_nullif_throwing_lhs_with_null_rhs_still_throws',
        'SELECT NULLIF(pg_catalog.daterange(NULL, NULL, r.bad_flags), CAST(NULL AS daterange)) '
        'FROM r49517_base r;',
        'invalid range bound flags',
        expect_yaap=True,
        workers_list=(1, 2),
    )
    # Issues #333 (hit 1) & #334: CASE whose THEN and ELSE branches are all provably
    # NOT NULL folds IS NULL -> false and IS NOT NULL -> true (matching DuckDB and PG 19),
    # while nullable ELSE or missing ELSE still evaluates WHEN and raises.
    assert_yaap_result(
        'run52946616516_case_all_nonnull_branches_is_null_folds_false',
        'SELECT r.id FROM r49517_base r '
        'WHERE CASE WHEN pg_catalog.char(r.id * 1000) >= pg_catalog.char(r.id) '
        '           THEN r.id ELSE r.id END IS NULL;',
        '',
        workers_list=(1, 2),
    )
    assert_yaap_result(
        'run52946616516_case_all_nonnull_branches_is_not_null_folds_true',
        'SELECT count(*) FROM r49517_base r '
        'WHERE CASE WHEN pg_catalog.char(r.id * 1000) >= pg_catalog.char(r.id) '
        '           THEN r.id ELSE r.id END IS NOT NULL;',
        '3\n',
        workers_list=(1, 2),
    )
    assert_error(
        'run52946616516_case_nullable_else_is_null_still_throws',
        'SELECT r.id FROM r49517_base r '
        'WHERE CASE WHEN pg_catalog.char(r.id * 1000) >= pg_catalog.char(r.id) '
        '           THEN r.id ELSE r.grp END IS NULL;',
        '"char" out of range',
        expect_yaap=True,
        workers_list=(1, 2),
    )
    assert_error(
        'run49517828515_nullif_runtime_case_preserves_throwing_rhs',
        'SELECT NULLIF('
        '  CASE WHEN r.grp IS NOT NULL THEN NULL ELSE CAST(NULL AS daterange) END, '
        '  pg_catalog.daterange(NULL, NULL, r.bad_flags)'
        ') FROM r49517_base r;',
        'invalid range bound flags',
        expect_yaap=True,
        workers_list=(1, 2),
    )
    assert_error(
        'run49517828515_runtime_case_null_preserves_throwing_lhs',
        'SELECT NULL FROM r49517_base r '
        'WHERE pg_catalog.range_send(pg_catalog.numrange(NULL, NULL, (SELECT bad_flags FROM r49517_base LIMIT 1))) '
        '   ~~ CASE WHEN r.id < r.id THEN NULL '
        '           ELSE CASE WHEN CAST(NULL AS int4) = r.grp OR FALSE THEN NULL ELSE CAST(NULL AS bytea) END '
        '      END;',
        'invalid range bound flags',
        expect_yaap=True,
        workers_list=(1, 2),
    )

    # 4. 1eafe9088c66 & #87 (0b7869327ab1):
    #    JOIN_SINGLE whose output column becomes unreferenced after CASE-NULL folding
    #    must NOT be pruned by RemoveUnusedColumns when it can return >1 rows or throw.
    for qname, qsql, err_sub in [
        (
            'run49517828515_folded_case_unreferenced_multirow_scalar_subquery_not_pruned',
            'SELECT NULL AS c0 '
            'WHERE CASE WHEN (SELECT b.id FROM r49517_base b) IS NULL THEN NULL ELSE NULL END IS NULL;',
            'more than one row returned by a subquery used as an expression',
        ),
        (
            'run49517828515_folded_case_unreferenced_throwing_scalar_subquery_not_pruned',
            'SELECT NULL AS c0 '
            'WHERE CASE WHEN (SELECT 1 / (b.id - 1) FROM r49517_base b ORDER BY b.id LIMIT 1) IS NULL '
            '           THEN NULL ELSE NULL END IS NULL;',
            'division by zero',
        ),
    ]:
        pg_chk = run_sql(setup_prefix(workers=1, enabled=False) + qsql)
        if pg_chk.returncode == 0 or err_sub not in pg_chk.stderr.lower():
            raise AssertionError(f'{qname} PG baseline mismatch: {pg_chk.stderr}')
        assert_error(qname, qsql, err_sub, expect_yaap=True, workers_list=(1, 2))
    assert_parity(
        'run49517828515_derived_table_unused_scalar_subquery_pruned_like_pg',
        'SELECT sub.id FROM ('
        '  SELECT r.id, '
        '         (SELECT b.id FROM r49517_base b) AS unused_multi, '
        '         (SELECT 1 / (b.id - 1) FROM r49517_base b ORDER BY b.id LIMIT 1) AS unused_throw '
        '  FROM r49517_base r LIMIT 10'
        ') sub ORDER BY sub.id;',
        expect_yaap=True,
        workers_list=(1, 2),
    )
    assert_error(
        'run49517828515_issue87_pulled_up_initplan_onetime_filter_short_circuits_scan_error',
        'SELECT sub.c0 FROM ('
        '  SELECT (SELECT v FROM r49517_big WHERE id = 1 LIMIT 1) AS c0 '
        '  FROM r49517_base r '
        '  WHERE pg_catalog.int4range(NULL, NULL, (SELECT bad_flags FROM r49517_base LIMIT 1)) @> r.id'
        ') sub WHERE sub.c0 IS NULL;',
        'invalid range bound flags',
        expect_yaap=True,
        workers_list=(1, 2),
    )

    # 5. #88 (98f982f412fc):
    #    - Strict function lacking ACL_EXECUTE with runtime-NULL argument or behind FALSE AND still raises 42501;
    #    - Syntactically referenced unprivileged SubLink enforces table ACL uniformly (no PG-18 dummy-rel ACL skipping).
    role_setup = f'SET ROLE {unpriv_role};\n'
    acl_null_q = (
        f'SELECT 1 FROM r49517_base r '
        f'WHERE (r.id < r.id) AND '
        f'{SCHEMA}.r49517_denied_fn(CASE WHEN r.id > 0 THEN CAST(NULL AS int4) ELSE CAST(NULL AS int4) END) > 0;'
    )
    pg_acl_chk = run_sql(setup_prefix(workers=1, enabled=False, extra=role_setup) + acl_null_q)
    if pg_acl_chk.returncode == 0 or 'permission denied for function' not in pg_acl_chk.stderr.lower():
        raise AssertionError(f'PG baseline ACL check failed: {pg_acl_chk.stderr}')
    assert_error(
        'run49517828515_no_exec_acl_not_erased_by_runtime_null_or_contradiction_and',
        acl_null_q,
        'permission denied for function',
        expect_yaap=True,
        extra_setup=role_setup,
        workers_list=(1, 2),
    )
    assert_error(
        'run49517828515_const_null_and_enforces_unprivileged_sublink_acl',
        'SELECT NULL AS c0 WHERE NULL AND (SELECT secret_col FROM r49517_secret LIMIT 1) IS NOT NULL;',
        'permission denied for table r49517_secret',
        expect_yaap=True,
        extra_setup=role_setup,
        workers_list=(1, 2),
    )

    # 6. Statically empty subqueries short-circuit cleanly to 0 rows (both with and without LIMIT;
    #    Invariant #8: do not emulate PG-18 LIMIT subquery pull-up barriers).
    lim_empty_sql = (
        'SELECT sub.id FROM (SELECT id FROM r49517_base WHERE FALSE LIMIT 5) sub '
        'WHERE pg_catalog.current_setting((SELECT bad_flags FROM r49517_base LIMIT 1)) = (SELECT payload FROM r49517_base LIMIT 1);'
    )
    for w in (1, 2):
        exp = checked_sql(setup_prefix(workers=w, enabled=True) + f'EXPLAIN (COSTS OFF) {lim_empty_sql}')
        if 'Planner: YAAP optimizer' not in exp:
            raise AssertionError(f'run49517828515_limit_empty_subquery_short_circuits (w={w}) expected YAAP:\n{exp}')
        out = checked_sql(setup_prefix(workers=w, enabled=True) + lim_empty_sql)
        if out != '':
            raise AssertionError(f'run49517828515_limit_empty_subquery_short_circuits (w={w}) expected empty output, got {out!r}')
    print('[PASS] run49517828515_limit_empty_subquery_short_circuits', flush=True)
    assert_parity(
        'run49517828515_non_limit_empty_subquery_pulls_up_before_outer_onetime_filter',
        'SELECT sub.c0 FROM ('
        '  SELECT (SELECT id FROM r49517_base LIMIT 1) AS c0 '
        '  FROM (SELECT id FROM r49517_base WHERE id > 0) inner_s '
        '  WHERE FALSE'
        ') sub '
        'WHERE pg_catalog.current_setting((SELECT bad_flags FROM r49517_base LIMIT 1)) = (SELECT payload FROM r49517_base LIMIT 1);',
        expect_yaap=True,
        workers_list=(1, 2),
    )

    # 7. Deep review regressions:
    #    7a. (A INNER JOIN EmptyB) RIGHT JOIN C and FULL OUTER JOIN C must preserve
    #        all unmatched rows of C even when the upstream probe pipeline short-circuits.
    assert_parity(
        'run49517828515_rv_short_circuit_probe_right_join_preserves_build',
        'SELECT a.id, c.id, c.payload '
        'FROM (r49517_base a INNER JOIN r49517_empty e ON a.id = e.id) '
        'RIGHT JOIN r49517_base c ON a.id = c.id '
        'ORDER BY c.id;',
        expect_yaap=True,
        workers_list=(1, 4),
    )
    assert_parity(
        'run49517828515_rv_short_circuit_probe_full_join_preserves_build',
        'SELECT a.id, c.id, c.payload '
        'FROM (r49517_base a INNER JOIN r49517_empty e ON a.id = e.id) '
        'FULL OUTER JOIN r49517_base c ON a.id = c.id '
        'ORDER BY c.id NULLS LAST;',
        expect_yaap=True,
        workers_list=(1, 4),
    )

    #    7b. Merged UNION ALL probe MetaPipeline where one branch short-circuits on a
    #        0-row build gate while a sibling branch probes a partitioned/spilling HashJoin.
    assert_parity(
        'run49517828515_rv_union_all_partial_short_circuit_shared_hybrid_probe',
        'SELECT count(*), sum(c.v) FROM ('
        '  SELECT a.id FROM r49517_big a INNER JOIN r49517_empty e ON a.id = e.id '
        '  UNION ALL '
        '  SELECT b.id FROM r49517_big b WHERE b.id <= 400'
        ') u INNER JOIN r49517_big c ON u.id = c.id;',
        expect_yaap=True,
        extra_setup='SET pg_yaap.memory_limit = 16;\n',
        workers_list=(1, 4),
    )

    #    7c. Multi-way star join with non-empty dimension builds (concurrent builds preserved).
    assert_parity(
        'run49517828515_rv_multiway_concurrent_dimension_builds_star_join',
        'SELECT count(*), sum(f.v) '
        'FROM r49517_big f '
        'INNER JOIN r49517_base d1 ON (f.id % 3) + 1 = d1.id '
        'INNER JOIN r49517_base d2 ON d1.id = d2.id;',
        expect_yaap=True,
        workers_list=(1, 4),
    )

    #    7d. PREPARE as privileged user + SET ROLE unpriv + EXECUTE must enforce custom
    #        pg_proc ACL even behind a contradictory runtime predicate (r.id < r.id).
    prep_acl_sql = (
        'PREPARE p_r49517_role_switch AS '
        f'SELECT 1 FROM r49517_base r WHERE (r.id < r.id) AND {SCHEMA}.r49517_denied_fn(r.id) > 0;\n'
        f'SET ROLE {unpriv_role};\n'
        'EXECUTE p_r49517_role_switch;\n'
    )
    pg_prep_acl = run_sql(setup_prefix(workers=1, enabled=False) + prep_acl_sql)
    if pg_prep_acl.returncode == 0 or 'permission denied for function' not in pg_prep_acl.stderr.lower():
        raise AssertionError(f'PG baseline PREPARE+SET ROLE ACL check failed:\n{pg_prep_acl.stderr}')
    for w in (1, 2):
        yaap_prep_acl = run_sql(setup_prefix(workers=w, enabled=True) + prep_acl_sql)
        if yaap_prep_acl.returncode == 0 or 'permission denied for function' not in yaap_prep_acl.stderr.lower():
            raise AssertionError(
                f'YAAP PREPARE+SET ROLE ACL check failed (workers={w}):\n'
                f'stdout={yaap_prep_acl.stdout}\nstderr={yaap_prep_acl.stderr}'
            )
    print('[PASS] run49517828515_rv_prepare_set_role_execute_custom_proacl_enforced', flush=True)

    #    7e. Plan-time constant HOST_ADAPTER evaluation order & runtime_derived ACL parity:
    #        - FALSE before constant HOST_ADAPTER error short-circuits left-to-right (0 rows on YAAP);
    #        - Constant HOST_ADAPTER error before FALSE or beside (r.id < r.id) raises 22000 like PG;
    #        - runtime_derived (r.id IS NULL) on NOT NULL column still enforces custom function ACL.
    assert_parity(
        'run49517828515_rv_false_and_short_circuits_trailing_const_error',
        "SELECT 1 FROM r49517_empty WHERE FALSE AND (pg_catalog.int4range(10, 1, '[]') @> 5);",
        expect_yaap=True,
        workers_list=(1, 2),
    )
    assert_parity(
        'run49517828515_rv_false_and_sublink_short_circuits_trailing_const_error',
        'SELECT 1 FROM r49517_empty '
        'WHERE FALSE AND EXISTS (SELECT 1 FROM r49517_base) '
        "  AND (pg_catalog.int4range(10, 1, '[]') @> 5);",
        expect_yaap=True,
        workers_list=(1, 2),
    )
    # DuckDB arbitration (AGENTS.md Invariant #8): without post-bind full-Query PG
    # eval_const_expressions replay, statically false WHERE clauses (AND FALSE, r.id < r.id,
    # NOT NULL r.id IS NULL) short-circuit cleanly to 0 rows on YAAP (matching DuckDB and PG 19),
    # while live non-empty predicates still raise the exact PG range error.
    for qname, qsql in (
        (
            'run49517828515_rv_const_error_before_and_false_short_circuits',
            "SELECT 1 FROM r49517_empty WHERE (pg_catalog.int4range(10, 1, '[]') @> 5) AND FALSE;",
        ),
        (
            'run49517828515_rv_const_error_with_sublink_before_and_false_short_circuits',
            'SELECT 1 FROM r49517_empty '
            'WHERE EXISTS (SELECT 1 FROM r49517_base) '
            "  AND (pg_catalog.int4range(10, 1, '[]') @> 5) AND FALSE;",
        ),
        (
            'run49517828515_rv_const_error_behind_self_contradiction_short_circuits',
            "SELECT 1 FROM r49517_empty r WHERE (r.id < r.id) AND (pg_catalog.int4range(10, 1, '[]') @> 5);",
        ),
        (
            'run49517828515_rv_const_error_behind_not_null_is_null_short_circuits',
            "SELECT 1 FROM r49517_base r WHERE (r.id IS NULL) AND (pg_catalog.int4range(10, 1, '[]') @> 5);",
        ),
    ):
        for w in (1, 2):
            exp = checked_sql(setup_prefix(workers=w, enabled=True) + f'EXPLAIN (COSTS OFF) {qsql}')
            if 'Planner: YAAP optimizer' not in exp:
                raise AssertionError(f'{qname} (w={w}) expected YAAP:\n{exp}')
            out = checked_sql(setup_prefix(workers=w, enabled=True) + qsql)
            if out != '':
                raise AssertionError(f'{qname} (w={w}) expected 0 rows, got {out!r}')
        print(f'[PASS] {qname}', flush=True)
    assert_error(
        'run49517828515_rv_live_const_range_error_raises',
        "SELECT 1 FROM r49517_base r WHERE pg_catalog.int4range(10, 1, '[]') @> 5;",
        'range lower bound',
        expect_yaap=True,
        workers_list=(1, 2),
    )
    # Invariant #8: YAAP enforces function ACLs uniformly across all syntactically referenced
    # functions (never emulating PG-18 restriction_is_always_false ACL skipping).
    for qname, qsql in (
        (
            'run49517828515_rv_top_level_not_null_is_null_enforces_sibling_qual_acl',
            f'SELECT 1 FROM r49517_base r WHERE (r.id IS NULL) AND {SCHEMA}.r49517_denied_fn(r.id) > 0;',
        ),
        (
            'run49517828515_rv_top_level_negated_not_null_enforces_sibling_qual_acl',
            f'SELECT 1 FROM r49517_base r WHERE NOT (r.id IS NOT NULL) AND {SCHEMA}.r49517_denied_fn(r.id) > 0;',
        ),
    ):
        assert_error(
            qname,
            qsql,
            'permission denied for function',
            expect_yaap=True,
            extra_setup=role_setup,
            workers_list=(1, 2),
        )
    for qname, qsql in (
        (
            'run49517828515_rv_select_targetlist_acl_enforced_under_not_null_is_null',
            f'SELECT {SCHEMA}.r49517_denied_fn(r.id) FROM r49517_base r WHERE (r.id IS NULL);',
        ),
        (
            'run49517828515_rv_case_folded_not_null_false_preserves_no_exec_acl',
            f'SELECT 1 FROM r49517_base r '
            f'WHERE (CASE WHEN r.id IS NOT NULL THEN FALSE ELSE TRUE END) '
            f'  AND {SCHEMA}.r49517_denied_fn(r.id) > 0;',
        ),
    ):
        # On PG 19+, eval_const_expressions() folds (CASE WHEN r.id IS NOT NULL THEN FALSE ELSE TRUE END)
        # to FALSE and drops the sibling qual before ExecInitExpr; YAAP still enforces ACL uniformly (Invariant #8).
        if server_version_num < 190000 or qname != 'run49517828515_rv_case_folded_not_null_false_preserves_no_exec_acl':
            pg_nn_acl = run_sql(setup_prefix(workers=1, enabled=False, extra=role_setup) + qsql)
            if pg_nn_acl.returncode == 0 or 'permission denied for function' not in pg_nn_acl.stderr.lower():
                raise AssertionError(f'{qname} PG baseline ACL check failed:\n{pg_nn_acl.stderr}')
        assert_error(
            qname,
            qsql,
            'permission denied for function',
            expect_yaap=True,
            extra_setup=role_setup,
            workers_list=(1, 2),
        )


def test_sqlsmith_run_49773216798_fixes():
    """Regression coverage for Nightly SQLsmith Run #49773216798 (Issues #97-#101 & all 6 categories)."""
    unpriv_role = f'yaap_r49773_unpriv_{os.getpid()}'
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
DROP ROLE IF EXISTS {unpriv_role};
CREATE ROLE {unpriv_role} NOLOGIN;

CREATE TABLE r49773_base (
    id int NOT NULL,
    bad_flags text NOT NULL,
    bad_guc text NOT NULL,
    bad_year int NOT NULL
);
INSERT INTO r49773_base VALUES
  (20, 'invalid_flags', 'no_such_yaap_pkg.missing_guc', -999999),
  (30, 'invalid_flags', 'no_such_yaap_pkg.missing_guc', -999999);

CREATE TABLE r49773_one (
    val int NOT NULL,
    utf8_txt text NOT NULL
);
INSERT INTO r49773_one VALUES (1, '中文_non_ascii');

CREATE TABLE r49773_orders (
    id int NOT NULL,
    cust_id int NOT NULL
);
INSERT INTO r49773_orders SELECT i, (i % 5) + 1 FROM generate_series(1, 80) i;

CREATE TABLE r49773_items (
    order_id int NOT NULL,
    qty int NOT NULL
);
INSERT INTO r49773_items SELECT (i % 80) + 1, i * 10 FROM generate_series(1, 240) i;

CREATE TABLE r49773_dirty_empty (
    id int NOT NULL,
    payload text
);
ANALYZE r49773_base;
ANALYZE r49773_one;
ANALYZE r49773_orders;
ANALYZE r49773_items;

BEGIN;
INSERT INTO r49773_dirty_empty SELECT i, repeat('x', 64) FROM generate_series(1, 250) i;
ROLLBACK;
ANALYZE r49773_dirty_empty;

CREATE TABLE r49773_roworder (
    rn int NOT NULL,
    denom int NOT NULL,
    flags text NOT NULL
);
INSERT INTO r49773_roworder VALUES
  (1, 1, 'invalid_flags'),
  (2, 0, '[]');
ANALYZE r49773_roworder;

CREATE FUNCTION {SCHEMA}.r49773_denied_fn(int4) RETURNS int4
  AS 'int4inc' LANGUAGE internal IMMUTABLE STRICT PARALLEL SAFE;
REVOKE ALL ON FUNCTION {SCHEMA}.r49773_denied_fn(int4) FROM PUBLIC;

GRANT USAGE ON SCHEMA {SCHEMA} TO {unpriv_role};
GRANT SELECT ON r49773_base, r49773_one, r49773_orders, r49773_items, r49773_dirty_empty, r49773_roworder TO {unpriv_role};
""")
    role_setup = f'SET ROLE {unpriv_role};\n'
    try:
        # 1. Category A (Issues #98, #99, #101): uniform host-layer function ACL
        #    enforcement (AGENTS.md Invariant #8) rejects revoked functions even
        #    when a sibling folds to constant NULL, while non-ACL strict-NULL
        #    folding still avoids arg errors on valid roles.
        assert_error(
            'r49773_nullif_const_null_enforces_strict_sibling_acl',
            f'SELECT a.id FROM r49773_base a '
            f'WHERE CAST(NULLIF(NULL, NULL) AS int4) < {SCHEMA}.r49773_denied_fn(a.id);',
            'permission denied for function',
            expect_yaap=True,
            extra_setup=role_setup,
            workers_list=(1, 2),
        )
        assert_parity(
            'r49773_coalesce_const_null_folds_strict_range_regclass_timestamp',
            'SELECT '
            '  (CAST(COALESCE(NULL, NULL) AS int4range) < pg_catalog.int4range(NULL, NULL, a.bad_flags)) IS NULL AS c0, '
            '  (CAST(NULLIF(NULL, NULL) AS regclass) = pg_catalog.regclass(a.bad_flags)) IS NULL AS c1, '
            '  pg_catalog.make_timestamp(COALESCE(NULL, NULL::int4), a.bad_year, 99, 0, 0, 0) IS NULL AS c2 '
            'FROM r49773_base a;',
            expect_yaap=True,
            workers_list=(1, 2),
        )
        assert_error(
            'r49773_runtime_nullif_still_enforces_function_acl',
            f'SELECT a.id FROM r49773_base a '
            f'WHERE NULLIF(a.id, a.id) < {SCHEMA}.r49773_denied_fn(a.id);',
            'permission denied for function',
            expect_yaap=True,
            extra_setup=role_setup,
            workers_list=(1, 2),
        )

        # 2. Category B (Issue #97): correlated LATERAL (... INNER JOIN ... LIMIT K) with
        #    outer-only WHERE filter flattens without materializing outer x inner window.
        assert_parity(
            'r49773_correlated_lateral_limit_over_uncorrelated_inner_join',
            'SELECT a.id, sub.oid, sub.qty '
            'FROM (VALUES (-1), (20), (30)) AS a(id), '
            'LATERAL ('
            '  SELECT o.id AS oid, i.qty AS qty, a.id AS aid '
            '  FROM r49773_orders o INNER JOIN r49773_items i ON o.id = i.order_id '
            '  WHERE a.id > 0 '
            '  ORDER BY o.id, i.qty '
            '  LIMIT 5'
            ') sub '
            'ORDER BY a.id, sub.oid, sub.qty;',
            expect_yaap=True,
            workers_list=(1, 2),
        )

        # 3. Category C (8925461efbc2, 9a2b0808f49f, 0b7869327ab1): runtime-empty dirty table
        #    CROSS JOIN throwing lateral, InitPlan One-Time Filter gate, and throwing JOIN_SINGLE guard.
        assert_parity(
            'r49773_dirty_empty_cross_join_throwing_to_ascii_lateral',
            'SELECT e.id, sub.s '
            'FROM r49773_dirty_empty e, '
            'LATERAL (SELECT pg_catalog.to_ascii(o.utf8_txt) AS s '
            '         FROM r49773_one o CROSS JOIN r49773_orders ord LIMIT ALL) sub;',
            expect_yaap=True,
            workers_list=(1, 2),
        )
        assert_error(
            'r49773_initplan_onetime_filter_short_circuits_throwing_base_filter',
            'SELECT a.id FROM r49773_base a '
            'WHERE (SELECT max(val) FROM r49773_one) > 100 '
            '  AND pg_catalog.current_setting(a.bad_guc) IS NOT NULL;',
            'unrecognized configuration parameter',
            expect_yaap=True,
            workers_list=(1, 2),
        )
        assert_parity(
            'r49773_throwing_single_join_guard_runs_before_throwing_base_filter',
            'SELECT a.id FROM r49773_base a '
            'WHERE (10 / (SELECT max(val) FROM r49773_one)) > a.id '
            "  AND pg_catalog.int4range(NULL, NULL, a.bad_flags) = pg_catalog.int4range(1, 2, '[]');",
            expect_yaap=True,
            workers_list=(1, 2),
        )

        # 4. Category D (Issue #100): self-comparison contradiction (col > col) short-circuits cleanly
        #    to 0 rows on YAAP while LIMIT-barrier subquery errors and plan-time const errors still raise.
        self_contradict_sql = (
            'SELECT sub.c0 FROM ('
            '  SELECT a.id, (SELECT pg_catalog.int4range(NULL, NULL, o.utf8_txt) FROM r49773_one o) AS c0 '
            '  FROM r49773_base a'
            ') sub WHERE sub.id > sub.id AND sub.c0 IS NOT NULL;'
        )
        for w in (1, 2):
            exp = checked_sql(setup_prefix(workers=w, enabled=True) + f'EXPLAIN (COSTS OFF) {self_contradict_sql}')
            if 'Planner: YAAP optimizer' not in exp:
                raise AssertionError(f'r49773_self_contradiction_short_circuits (w={w}) expected YAAP:\n{exp}')
            out = checked_sql(setup_prefix(workers=w, enabled=True) + self_contradict_sql)
            if out != '':
                raise AssertionError(f'r49773_self_contradiction_short_circuits (w={w}) expected empty output, got {out!r}')
        print('[PASS] r49773_self_contradiction_short_circuits', flush=True)

        # DuckDB arbitration (AGENTS.md Invariant #8): constant propagation + folding turns
        # `sub.k < 0` (`1 < 0`) into statically false `Empty Result` (0 rows on DuckDB and YAAP,
        # whereas PG refuses subquery pullup across LIMIT). Verify 0 rows on `sub.k < 0` and
        # error parity on the live `sub.k > 0` predicate.
        limit_const_false_sql = (
            'SELECT sub.k, sub.r FROM ('
            '  SELECT 1 AS k, pg_catalog.int4range(NULL, NULL, a.bad_flags) AS r '
            '  FROM r49773_base a LIMIT 1'
            ') sub WHERE sub.k < 0;'
        )
        for w in (1, 2):
            exp = checked_sql(setup_prefix(workers=w, enabled=True) + f'EXPLAIN (COSTS OFF) {limit_const_false_sql}')
            if 'Planner: YAAP optimizer' not in exp:
                raise AssertionError(
                    f'r49773_limit_const_false_short_circuits (w={w}) expected YAAP:\n{exp}'
                )
            out = checked_sql(setup_prefix(workers=w, enabled=True) + limit_const_false_sql)
            if out != '':
                raise AssertionError(
                    f'r49773_limit_const_false_short_circuits (w={w}) expected empty output, got {out!r}'
                )
        print('[PASS] r49773_limit_const_false_short_circuits', flush=True)

        for qname, qsql, err_sub, exp_yaap in (
            (
                'r49773_limit_live_predicate_preserves_subquery_error',
                'SELECT sub.k, sub.r FROM ('
                '  SELECT 1 AS k, pg_catalog.int4range(NULL, NULL, a.bad_flags) AS r '
                '  FROM r49773_base a LIMIT 1'
                ') sub WHERE sub.k > 0;',
                'invalid range bound flags',
                True,
            ),
            (
                'r49773_live_const_range_error_raises',
                "SELECT 1 FROM r49773_base a WHERE pg_catalog.int4range(10, 1, '[]') @> 5;",
                'range lower bound',
                True,
            ),
        ):
            pg_err = run_sql(setup_prefix(workers=1, enabled=False) + qsql)
            if pg_err.returncode == 0 or err_sub.lower() not in pg_err.stderr.lower():
                raise AssertionError(f'{qname} PG baseline did not raise {err_sub!r}:\n{pg_err.stderr}')
            assert_error(qname, qsql, err_sub, expect_yaap=exp_yaap, workers_list=(1, 2))
        gt_self_contradict_const_sql = (
            "SELECT 1 FROM r49773_base a WHERE (a.id > a.id) AND (pg_catalog.int4range(10, 1, '[]') @> 5);"
        )
        for w in (1, 2):
            exp = checked_sql(setup_prefix(workers=w, enabled=True) + f'EXPLAIN (COSTS OFF) {gt_self_contradict_const_sql}')
            if 'Planner: YAAP optimizer' not in exp:
                raise AssertionError(f'r49773_gt_self_contradiction_const_short_circuits (w={w}) expected YAAP:\n{exp}')
            out = checked_sql(setup_prefix(workers=w, enabled=True) + gt_self_contradict_const_sql)
            if out != '':
                raise AssertionError(f'r49773_gt_self_contradiction_const_short_circuits (w={w}) expected 0 rows, got {out!r}')
        print('[PASS] r49773_gt_self_contradiction_const_short_circuits', flush=True)

        # 5. Category E (dfbd01268273): outer-join null-rejection reduction parity (strict WHERE vs IS NULL).
        assert_parity(
            'r49773_left_join_null_rejecting_where_reduces_cleanly',
            'SELECT o.id, i.qty '
            'FROM r49773_orders o LEFT JOIN r49773_items i ON o.id = i.order_id AND i.qty < 0 '
            'WHERE i.qty > 0;',
            expect_yaap=True,
            workers_list=(1, 2),
        )
        assert_parity(
            'r49773_left_join_is_null_where_preserves_null_extended_rows',
            'SELECT count(*) '
            'FROM r49773_orders o LEFT JOIN r49773_items i ON o.id = i.order_id AND i.qty < 0 '
            'WHERE i.qty IS NULL;',
            expect_yaap=True,
            workers_list=(1, 2),
        )

        # 6. Category F: multi-throwing-step vectorized batch execution raises a real SQL
        #    data error (step 0 division by zero on row 1) without degrading to per-row slicing.
        roworder_sql = (
            'SELECT (10 / s.denom)::text || pg_catalog.int4range(1, 2, s.flags)::text '
            'FROM (SELECT rn, denom, flags FROM r49773_roworder ORDER BY rn LIMIT ALL) s;'
        )
        pg_ro = run_sql(setup_prefix(workers=1, enabled=False) + roworder_sql)
        if pg_ro.returncode == 0 or 'invalid range bound flags' not in pg_ro.stderr.lower():
            raise AssertionError(f'r49773_roworder PG baseline mismatch:\n{pg_ro.stderr}')
        assert_error(
            'r49773_multi_throwing_step_vectorized_error',
            roworder_sql,
            'division by zero',
            expect_yaap=True,
            workers_list=(1, 2),
        )

        # 7. Post-review regressions:
        #    (a) Strict op with throwing SubLink sibling + plan-NULL NullIfExpr(NULL, SubLink)
        #        folds upfront without leaving an orphaned JOIN_SINGLE;
        #    (b) Correlated LATERAL (... INNER JOIN ... LIMIT K) with 0 qualifying outer rows
        #        gates and short-circuits a throwing expression inside the uncorrelated inner join;
        #    (c) Star join with a throwing dimension filter flattens without CROSS_PRODUCT;
        #    (d) Outer-join null-rejection reduction handles COALESCE(rhs.col, non_bool_const) IS NULL.
        assert_parity(
            'r49773_rv_sublink_sibling_with_nullif_sublink_no_orphan_single',
            'SELECT a.id FROM r49773_base a '
            'WHERE (SELECT pg_catalog.int4range(NULL, NULL, b.bad_flags) FROM r49773_base b LIMIT 1) = '
            '      CAST(NULLIF(NULL, (SELECT o.utf8_txt FROM r49773_one o)) AS int4range);',
            expect_yaap=True,
            workers_list=(1, 2),
        )
        assert_parity(
            'r49773_rv_correlated_lateral_limit_empty_outer_short_circuits_throwing_inner',
            'SELECT a.id, sub.oid, sub.r '
            'FROM r49773_base a, '
            'LATERAL ('
            '  SELECT o.id AS oid, pg_catalog.int4range(NULL, NULL, o.id::text) AS r, a.id AS aid '
            '  FROM r49773_orders o INNER JOIN r49773_items i ON o.id = i.order_id '
            '  WHERE a.id > 1000 '
            '  LIMIT 5'
            ') sub;',
            expect_yaap=True,
            workers_list=(1, 2),
        )
        star_sql = (
            'SELECT f.id, d1.q '
            'FROM (SELECT id, 100 / id AS q FROM r49773_base LIMIT ALL) d1, '
            '     r49773_one d2, '
            '     r49773_orders f '
            'WHERE f.cust_id = d2.val AND f.id = d1.id '
            'ORDER BY f.id;'
        )
        star_exp = checked_sql(setup_prefix(workers=2, enabled=True) + f'EXPLAIN (COSTS OFF) {star_sql}')
        if 'CROSS_PRODUCT' in star_exp:
            raise AssertionError(f'Star join unexpectedly retained CROSS_PRODUCT:\n{star_exp}')
        assert_parity(
            'r49773_rv_star_join_with_throwing_dim_eliminates_cross_product',
            star_sql,
            expect_yaap=True,
            workers_list=(1, 2),
        )
        assert_parity(
            'r49773_rv_left_join_coalesce_const_is_null_reduces_cleanly',
            'SELECT o.id '
            'FROM r49773_orders o LEFT JOIN r49773_items i ON o.id = i.order_id AND i.qty < 0 '
            'WHERE COALESCE(i.qty, 42) IS NULL;',
            expect_yaap=True,
            workers_list=(1, 2),
        )
        assert_parity(
            'r49773_rv_union_all_zero_table_gate_preserves_branch_width',
            "SELECT s, id FROM ("
            "  SELECT pg_catalog.btrim('abc'::text) AS s, id FROM r49773_base WHERE id = 20 "
            "  UNION ALL "
            "  SELECT bad_flags AS s, id FROM r49773_base WHERE id = 999"
            ") u WHERE u.s = 'abc' ORDER BY id;",
            expect_yaap=True,
            workers_list=(1, 2),
        )
    finally:
        run_sql(f'DROP ROLE IF EXISTS {unpriv_role};')


def main():
    setup_schema()
    try:
        test_bug1()
        test_bug2()
        test_bug3()
        test_bug4()
        test_bug5()
        test_bug6()
        test_bug7()
        test_bug8()
        test_bug9()
        test_bug10()
        test_bug11()
        test_bug12()
        test_bug13()
        test_bug14()
        test_bug15()
        test_bug16()
        test_bug17()
        test_bug18()
        test_bug19()
        test_bug20()
        test_bug21()
        test_bug22()
        test_bug23()
        test_bug24()
        test_bug25()
        test_bug26()
        test_bug27()
        test_bug28()
        test_bug29()
        test_bug30()
        test_review_findings()
        test_fuzz_mask_spill_null_fixes()
        test_nightly_sqlsmith_20261214_fixes()
        test_sqlsmith_architectural_remediation_20261214()
        test_pr79_review_fixes()
        test_sqlsmith_run_49334757102_fixes()
        test_pr81_review_fixes()
        test_sqlsmith_run_49517828515_fixes()
        test_sqlsmith_run_49589314924_fixes()
        test_sqlsmith_run_49773216798_fixes()
        test_sqlsmith_run_49844975630_fixes()
        test_sqlsmith_run_50097_50099_fixes()
        test_sqlsmith_run_50274457533_fixes()
        test_sqlsmith_run_50510291486_fixes()
        test_sqlsmith_runs_50778_50844_fixes()
        test_sqlsmith_hang_timeout_147_152_fixes()
        test_sqlsmith_runs_51032_51108_fixes()
        test_rq_datafusion_pk_fd_and_exists_join()
        test_optimizer_audit_reviews_1_and_2()
        test_optimizer_verification_and_disabled_passes()
        test_storage_bridge_review_fixes()
        test_pr300_compat_review_followups()
        test_pr320_parse_tree_immutability()
        test_pr323_thin_query_binder_review_fixes()
        test_post_batch4_review_fixes()
        test_pr355_batch5_review_fixes()
        test_pr364_cse_eager_agg_stats_fixes()
        test_post_pr375_depgify_audit_fixes()
        print('ALL BUGFIX CHECKS PASSED', flush=True)
    finally:
        teardown_schema()


def test_sqlsmith_run_49589314924_fixes():
    """Regression coverage for Nightly SQLsmith run 49589314924 & post-review fixes."""
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
CREATE TABLE r49589_nn (
  id int PRIMARY KEY,
  dt date NOT NULL,
  b bool NOT NULL,
  s text NOT NULL,
  i4 int NOT NULL,
  d38 numeric(38, 10) NOT NULL
);
INSERT INTO r49589_nn VALUES
  (1, '2026-03-15', true,  'bad_flags', 300, 999999999999999999999999.1234567890),
  (2, '2026-03-16', false, 'also_bad',  400, 888888888888888888888888.1234567890);
CREATE TABLE r49589_one (val int NOT NULL, label text NOT NULL);
INSERT INTO r49589_one VALUES (999, 'nonexistent_rel_49589');
CREATE TABLE r49589_wide (id int PRIMARY KEY, c15 numeric, c16 numeric);
INSERT INTO r49589_wide VALUES (1, 120.5, 10.0), (2, 3.0, 1.0);
CREATE TABLE r49589_big_empty (id int NOT NULL);
INSERT INTO r49589_big_empty SELECT g FROM generate_series(1, 6000) g;
ANALYZE r49589_nn;
ANALYZE r49589_one;
ANALYZE r49589_wide;
ANALYZE r49589_big_empty;
DELETE FROM r49589_big_empty;
""")

    # 1. DATE op NULL::TIMESTAMP lowered to native comparison (#91) & NOT NULL column IS NULL fold (#88).
    assert_parity(
        'r49589_date_cmp_null_timestamp',
        'SELECT id FROM r49589_nn '
        'WHERE (SELECT max(dt) FROM r49589_nn) <> CAST(NULL AS timestamp) OR id = 1 '
        'ORDER BY id;',
        expect_yaap=True,
        workers_list=(1, 2),
    )
    unpriv_role = f'yaap_r49589_unpriv_{os.getpid()}'
    try:
        checked_sql(f"""
DROP ROLE IF EXISTS {unpriv_role};
CREATE ROLE {unpriv_role} NOLOGIN;
GRANT USAGE ON SCHEMA {SCHEMA} TO {unpriv_role};
GRANT SELECT ON {SCHEMA}.r49589_nn, {SCHEMA}.r49589_one, {SCHEMA}.r49589_wide TO {unpriv_role};
""")
        # Uniform host-layer function ACL enforcement (AGENTS.md Invariant #8):
        # never emulate PG IS_DUMMY_REL ACL-skipping when an unprivileged role
        # references a revoked function alongside a NOT NULL contradiction.
        assert_error(
            'r49589_not_null_col_is_null_enforces_revoked_fn_acl',
            'SELECT NULL AS c0 FROM r49589_nn '
            'WHERE id IS NULL AND pg_catalog.pg_replication_origin_oid((SELECT NULL)) IS NULL;',
            'permission denied for function pg_replication_origin_oid',
            expect_yaap=True,
            extra_setup=f'SET ROLE {unpriv_role};\n',
            workers_list=(1, 2),
        )
    finally:
        run_sql(f'DROP ROLE IF EXISTS {unpriv_role};\n')

    # 2. CASE WHEN <non-const> THEN NULL ELSE NULL END preserves throwing sibling (#86, #94),
    #    NULL AND throwing_expr preserves error in CASE WHEN, JRF prunes unmatched throwing probe
    #    rows (DuckDB != PG, AGENTS.md Invariant #8) while still raising on matched throwing rows
    #    and when join_runtime_filter is disabled, and Review P2-4 prosupport inside subquery under
    #    NOT NULL contradiction short-circuits on YAAP.
    for qname, qsql, err_sub, exp_yaap in (
        (
            'r49589_case_null_branches_preserve_char_overflow',
            'SELECT NULL AS c0 FROM r49589_nn '
            'WHERE pg_catalog."char"(i4) <= CASE WHEN b THEN NULL ELSE NULL END;',
            '"char" out of range',
            True,
        ),
        (
            'r49589_case_when_null_and_throwing_range',
            'SELECT CASE WHEN NULL AND id >= pg_catalog.hash_range(pg_catalog.int8range(NULL, NULL, s)) '
            '            THEN NULL ELSE NULL END FROM r49589_nn;',
            'invalid range bound flags',
            True,
        ),
        (
            'r49589_join_probe_matched_throwing_scan_filter_still_raises',
            'SELECT NULL AS c0 FROM r49589_nn a '
            'INNER JOIN (SELECT 1 AS val) b ON a.id = b.val '
            'WHERE pg_catalog.int4range(NULL, NULL, a.s) IS NULL;',
            'invalid range bound flags',
            True,
        ),
    ):
        pg_err = run_sql(setup_prefix(workers=1, enabled=False) + qsql)
        if pg_err.returncode == 0 or err_sub.lower() not in pg_err.stderr.lower():
            raise AssertionError(f'{qname} PG baseline did not raise {err_sub!r}:\n{pg_err.stderr}')
        assert_error(qname, qsql, err_sub, expect_yaap=exp_yaap, workers_list=(1, 2))

    jrf_unmatched_sql = (
        'SELECT NULL AS c0 FROM r49589_nn a '
        'INNER JOIN r49589_one b ON a.id = b.val '
        'WHERE pg_catalog.int4range(NULL, NULL, a.s) IS NULL;'
    )
    for w in (1, 2):
        jrf_exp = checked_sql(setup_prefix(workers=w, enabled=True) + f'EXPLAIN (COSTS OFF) {jrf_unmatched_sql}')
        if 'Planner: YAAP optimizer' not in jrf_exp or ', rf=1' not in jrf_exp:
            raise AssertionError(
                f'r49589_join_probe_runtime_filter_prunes_unmatched (w={w}) expected YAAP rf=1:\n{jrf_exp}'
            )
        jrf_out = checked_sql(setup_prefix(workers=w, enabled=True) + jrf_unmatched_sql)
        if jrf_out != '':
            raise AssertionError(
                f'r49589_join_probe_runtime_filter_prunes_unmatched (w={w}) expected 0 rows, got {jrf_out!r}'
            )
    assert_error(
        'r49589_join_probe_throwing_scan_filter_raises_when_jrf_disabled',
        jrf_unmatched_sql,
        'invalid range bound flags',
        expect_yaap=True,
        extra_setup="SET pg_yaap.disabled_optimizers = 'join_runtime_filter';\n",
        workers_list=(1, 2),
    )
    print('[PASS] r49589_join_probe_runtime_filter_prunes_unmatched', flush=True)

    server_version_num = int(checked_sql('SHOW server_version_num;').strip())
    nn_subquery_typmod_sql = (
        'SELECT NULL AS c0 FROM r49589_nn '
        'WHERE id IS NULL AND EXISTS ('
        '  SELECT 1 FROM r49589_one '
        '  WHERE pg_catalog.interval(make_interval(days => val), 40) IS NOT NULL'
        ');'
    )
    # DuckDB arbitration & PG 19 alignment (AGENTS.md Invariant #8): NOT NULL `id IS NULL`
    # folds to FALSE in LogicalOptimizer, pruning the dead EXISTS before prosupport runs.
    if server_version_num >= 190000:
        assert_parity(
            'r49589_not_null_is_null_short_circuits_on_yaap',
            nn_subquery_typmod_sql,
            expect_yaap=True,
            workers_list=(1, 2),
        )
    else:
        for w in (1, 2):
            exp = checked_sql(setup_prefix(workers=w, enabled=True) + f'EXPLAIN (COSTS OFF) {nn_subquery_typmod_sql}')
            if 'Planner: YAAP optimizer' not in exp:
                raise AssertionError(
                    f'r49589_not_null_is_null_short_circuits_on_yaap (w={w}) expected YAAP:\n{exp}'
                )
            out = checked_sql(setup_prefix(workers=w, enabled=True) + nn_subquery_typmod_sql)
            if out != '':
                raise AssertionError(
                    f'r49589_not_null_is_null_short_circuits_on_yaap (w={w}) expected 0 rows, got {out!r}'
                )
        print('[PASS] r49589_not_null_is_null_short_circuits_on_yaap', flush=True)
    rt_subquery_typmod_sql = (
        'SELECT NULL AS c0 FROM r49589_nn '
        'WHERE id < id AND EXISTS ('
        '  SELECT 1 FROM r49589_one '
        '  WHERE pg_catalog.interval(make_interval(days => val), 40) IS NOT NULL'
        ');'
    )
    for w in (1, 2):
        exp = checked_sql(setup_prefix(workers=w, enabled=True) + f'EXPLAIN (COSTS OFF) {rt_subquery_typmod_sql}')
        if 'Planner: YAAP optimizer' not in exp:
            raise AssertionError(
                f'r49589_self_contradiction_subquery_prosupport_short_circuits (w={w}) expected YAAP:\n{exp}'
            )
        out = checked_sql(setup_prefix(workers=w, enabled=True) + rt_subquery_typmod_sql)
        if out != '':
            raise AssertionError(
                f'r49589_self_contradiction_subquery_prosupport_short_circuits (w={w}) expected 0 rows, got {out!r}'
            )
    print('[PASS] r49589_self_contradiction_subquery_prosupport_short_circuits', flush=True)
    assert_error(
        'r49589_live_subquery_prosupport_typmod_error_raises',
        'SELECT NULL AS c0 FROM r49589_nn '
        'WHERE EXISTS ('
        '  SELECT 1 FROM r49589_one '
        '  WHERE pg_catalog.interval(make_interval(days => val), 40) IS NOT NULL'
        ');',
        'interval typmod',
        expect_yaap=True,
        workers_list=(1, 2),
    )
    # Unreferenced non-throwing LOGICAL_WINDOW over statically-empty FROM prunes cleanly
    # without emulating PG 18 WindowAgg pull-up barrier quirks.
    for w in (1, 2):
        w_out = checked_sql(
            setup_prefix(workers=w, enabled=True)
            + 'SELECT NULL AS c0 FROM (SELECT min(NULL) OVER () AS c3 WHERE NULL) subq_0 '
              'WHERE (SELECT id FROM r49589_wide) IS NULL;'
        )
        if w_out != '':
            raise AssertionError(f'r49589_unused_window_over_empty_from_prunes_cleanly (w={w}) got {w_out!r}')
    print('[PASS] r49589_unused_window_over_empty_from_prunes_cleanly', flush=True)

    # 3. False onetime_gate short-circuits throwing FROM subquery (#87),
    #    EXISTS target-list simplifies unused window + throwing expressions (#93),
    #    Review P1-2 runtime-empty high-est left CROSS JOIN throwing right short-circuits safely,
    #    JOIN_SINGLE guard runs before throwing base filter (882b36e90e7d),
    #    constant NUMERIC pow runs on YAAP (Review P3) while unconstrained non-const NUMERIC pow delegates.
    assert_parity(
        'r49589_false_onetime_gate_short_circuits_throwing_from',
        'SELECT subq_0.c0 FROM ('
        '  SELECT pg_catalog.daterange(NULL, NULL, s) AS c0 FROM r49589_nn LIMIT ALL'
        ') subq_0 WHERE NULL < (SELECT NULL);',
        expect_yaap=True,
        workers_list=(1, 2),
    )
    assert_yaap_result(
        'r49589_exists_window_prunes_unused_targetlist_on_nonempty_outer',
        'SELECT a.id FROM r49589_nn a '
        'WHERE EXISTS ('
        '  SELECT pg_catalog.regclass(b.label), min(b.label) OVER (ORDER BY a.id) '
        '  FROM r49589_one b'
        ') ORDER BY a.id;',
        '1\x1e2\n',
        workers_list=(1, 2),
    )
    assert_parity(
        'r49589_exists_window_short_circuits_throwing_regclass_on_empty_outer',
        'SELECT NULL AS c16 FROM r49589_nn a, LATERAL (SELECT WHERE NULL) subq_0 '
        'WHERE EXISTS ('
        '  SELECT pg_catalog.regclass(b.label), min(b.label) OVER (ORDER BY a.id) '
        '  FROM r49589_one b'
        ');',
        expect_yaap=True,
        workers_list=(1, 2),
    )
    assert_parity(
        'r49589_exists_window_short_circuits_throwing_regclass_on_runtime_empty_outer',
        'SELECT a.id FROM r49589_big_empty a '
        'WHERE EXISTS ('
        '  SELECT pg_catalog.regclass(b.label), min(b.label) OVER (ORDER BY a.id) '
        '  FROM r49589_one b'
        ');',
        expect_yaap=True,
        workers_list=(1, 2),
    )
    assert_parity(
        'r49589_exists_prunes_unused_nonthrowing_inet_window',
        'SELECT a.id FROM r49589_nn a '
        'WHERE EXISTS ('
        '  SELECT min(CAST(NULL AS inet)) OVER (PARTITION BY a.id ORDER BY b.val) '
        '  FROM r49589_one b'
        ') ORDER BY a.id;',
        expect_yaap=True,
        workers_list=(1, 2),
    )
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
CREATE TABLE r49589_bigger_throw (s text NOT NULL);
INSERT INTO r49589_bigger_throw SELECT 'bad_flags' FROM generate_series(1, 10000);
ANALYZE r49589_bigger_throw;
""")
    assert_parity(
        'r49589_runtime_empty_high_est_left_cross_join_throwing_right',
        'SELECT a.id FROM r49589_big_empty a '
        'CROSS JOIN (SELECT pg_catalog.int4range(NULL, NULL, s) AS r FROM r49589_bigger_throw LIMIT ALL) b;',
        expect_yaap=True,
        workers_list=(1, 2),
    )
    assert_parity(
        'r49589_single_join_guard_runs_before_throwing_base_filter',
        'SELECT a.id FROM r49589_nn a '
        'WHERE (SELECT max(val) FROM r49589_one) < a.id '
        '  AND pg_catalog.int4range(NULL, NULL, a.s) IS NULL;',
        expect_yaap=True,
        workers_list=(1, 2),
    )
    assert_parity(
        'r49589_const_numeric_pow_runs_on_yaap',
        'SELECT id FROM r49589_wide WHERE c16 > pg_catalog.pow(2::numeric, 3::numeric) ORDER BY id;',
        expect_yaap=True,
        workers_list=(1, 2),
    )
    assert_parity(
        'r49589_unconstrained_numeric_pow_delegates_to_pg',
        'SELECT id FROM r49589_wide WHERE c16 > pg_catalog.pow(c15, c15) ORDER BY id;',
        expect_yaap=False,
        workers_list=(1, 2),
    )


def test_sqlsmith_run_49844975630_fixes():
    """Regression coverage for Nightly SQLsmith Run #49844975630 (Issues #102-#106 & catalog permission parity)."""
    unpriv_role = f'yaap_r49844_unpriv_{os.getpid()}'
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
DROP ROLE IF EXISTS {unpriv_role};
CREATE ROLE {unpriv_role} NOLOGIN;

CREATE TABLE r49844_extremes (
    id int PRIMARY KEY,
    i2 smallint,
    i4 int,
    f4 float4,
    f8 float8,
    b bool
);
INSERT INTO r49844_extremes VALUES
  (1, 0,    2147483647, '-0.0'::float4, '-0.0'::float8, true),
  (2, -100, 10,         '-0.0'::float4, '10.0'::float8, false),
  (3, 42,   5,          '0.0'::float4,  '99.0'::float8, true);

CREATE TABLE r49844_one (
    id int PRIMARY KEY,
    ch char(1) NOT NULL
);
INSERT INTO r49844_one VALUES (1, 'A');

CREATE TABLE r49844_big (
    id int PRIMARY KEY,
    grp int NOT NULL,
    payload text NOT NULL
);
INSERT INTO r49844_big
SELECT g, g % 16, 'p_' || lpad((g % 50)::text, 4, '0')
FROM generate_series(1, 400) g;

ANALYZE r49844_extremes;
ANALYZE r49844_one;
ANALYZE r49844_big;

GRANT USAGE ON SCHEMA {SCHEMA} TO {unpriv_role};
GRANT SELECT ON r49844_extremes, r49844_one, r49844_big TO {unpriv_role};
""")
    role_setup = f'SET ROLE {unpriv_role};\n'
    try:
        # 1. Issue #102 (8d2f2a5ba782): NormalizeExistsStyleMarkFilters must NOT split a
        #    throwing bpchar(..., i4=INT_MAX) conjunct below JOIN_SINGLE away from a cheaper
        #    non-throwing JOIN_SINGLE conjunct that rejects the row first.
        assert_parity(
            'r49844_issue102_mark_cleanup_preserves_single_join_qual_ordering',
            'SELECT NULL AS c4 FROM r49844_extremes AS ref_0 '
            'WHERE pg_catalog.bpchar(NULLIF((SELECT ch FROM r49844_one LIMIT 1), (SELECT NULL)), ref_0.i4, ref_0.b) '
            '      ~~ (SELECT NULL FROM r49844_one) '
            '  AND (pg_catalog.float4(CAST((SELECT i2 FROM r49844_extremes ORDER BY id LIMIT 1 OFFSET 2) AS int2)) = ref_0.f8 '
            '       OR CAST(NULL AS lseg) = CAST(NULL AS lseg));',
            expect_yaap=True,
            workers_list=(1, 2),
        )

        # 2. Issue #103 (9210111d3f35): disconnected <= 1-row empty/singleton component
        #    seeds JoinOrderOptimizer ahead of residual non-equi Cartesian joins.
        assert_parity(
            'r49844_issue103_disconnected_empty_component_seeds_before_residual_join',
            'SELECT count(*) '
            'FROM (SELECT id FROM r49844_one WHERE id < 0 LIMIT 1) tiny, '
            '     r49844_big a '
            'INNER JOIN r49844_big b ON a.id < b.id;',
            expect_yaap=True,
            workers_list=(1, 2),
        )

        # 3. Issue #104 (cedbaddf61e8): unreferenced non-throwing WINDOW over LATERAL
        #    with a LOGICAL_DUMMY one-time gate prunes cleanly without hanging.
        assert_parity(
            'r49844_issue104_unused_window_over_lateral_with_dummy_gate_prunes',
            'SELECT sub.id '
            'FROM ('
            '  SELECT a.id, '
            '         row_number() OVER (PARTITION BY b.grp ORDER BY a.id, b.id) AS unused_rn '
            '  FROM r49844_big a, '
            '  LATERAL (SELECT id, grp FROM r49844_big WHERE (SELECT max(id) FROM r49844_one) = 1) b '
            '  WHERE a.id = b.id '
            '  LIMIT 20'
            ') sub ORDER BY sub.id;',
            expect_yaap=True,
            workers_list=(1, 2),
        )

        # 4. Issue #106 (d5978db110a2): window AVG(-0.0::float4/float8) normalizes -0.0 to +0.0
        #    across partitioned, running, sliding, and unpartitioned streaming frames.
        assert_parity(
            'r49844_issue106_window_avg_negative_zero_float_sign_parity',
            'SELECT id, '
            '  (avg(f8) OVER ())::text AS w_all_f8, '
            '  (avg(f4) OVER ())::text AS w_all_f4, '
            '  (avg(f8) OVER (ORDER BY id ROWS BETWEEN CURRENT ROW AND CURRENT ROW))::text AS w_cur_f8, '
            '  (avg(f4) OVER (PARTITION BY b ORDER BY id ROWS BETWEEN 1 PRECEDING AND CURRENT ROW))::text AS w_slide_f4 '
            'FROM r49844_extremes WHERE id <= 2 ORDER BY id;',
            expect_yaap=True,
            test_jit_modes=True,
            workers_list=(1, 2),
        )

        # 4b. Pulled-up subquery constant propagation (71a7216e845f) folds NULLIF(s.c, s.c)
        #     to plan-time NULL while preserving distinct branch constants in UNION ALL and
        #     nullable grouping keys in ROLLUP.
        assert_parity(
            'r49844_pulled_up_const_nullif_and_union_all_rollup_safety',
            'SELECT src, tag, cnt FROM ('
            '  SELECT 1 AS src, s.c + 10 AS tag, count(*) AS cnt '
            '  FROM (SELECT 5 AS c, id FROM r49844_extremes) s '
            '  WHERE pg_catalog.bpchar(CAST(NULLIF(s.c, s.c)::text AS bpchar), 2147483647, true) IS NULL '
            '  GROUP BY ROLLUP(s.c) '
            '  UNION ALL '
            '  SELECT 2 AS src, 99 AS tag, count(*) AS cnt FROM r49844_one'
            ') u ORDER BY src, tag NULLS LAST;',
            expect_yaap=True,
            workers_list=(1, 2),
        )

        # 5. Catalog permission enforcement:
        #    YAAP uniformly flattens all nested RTEPermissionInfos for subqueries/CTEs/SubLinks
        #    and strictly raises 42501 on unprivileged relations without emulating PG 18
        #    IS_DUMMY_REL / pull_up_subqueries ACL-skipping heuristics.
        for qname, qsql in (
            (
                'r49844_perm_singleton_limit_subq_where_null_raises_42501',
                'SELECT NULL AS c1 FROM ('
                '  SELECT WHERE NULL !~ (SELECT subconninfo FROM pg_catalog.pg_subscription) LIMIT ALL'
                ') AS subq_0 WHERE NULL;',
            ),
            (
                'r49844_perm_singleton_inlined_cte_limit_where_null_raises_42501',
                'WITH c AS ('
                '  SELECT 1 WHERE NULL !~ (SELECT subconninfo FROM pg_catalog.pg_subscription) LIMIT ALL'
                ') SELECT NULL FROM c WHERE NULL;',
            ),
            (
                'r49844_perm_singleton_agg_subq_where_false_raises_42501',
                'SELECT NULL FROM ('
                '  SELECT count(*) FROM r49844_one '
                '  WHERE NULL !~ (SELECT subconninfo FROM pg_catalog.pg_subscription)'
                ') s WHERE FALSE;',
            ),
            (
                'r49844_perm_multirel_limit_subq_where_false_enforces_42501',
                'SELECT NULL FROM ('
                '  SELECT WHERE NULL !~ (SELECT subconninfo FROM pg_catalog.pg_subscription) LIMIT ALL'
                ') s, r49844_one WHERE FALSE;',
            ),
            (
                'r49844_perm_pulled_up_subq_where_null_enforces_42501',
                'SELECT NULL FROM ('
                '  SELECT 1 WHERE NULL !~ (SELECT subconninfo FROM pg_catalog.pg_subscription)'
                ') s WHERE NULL;',
            ),
            (
                'r49844_perm_materialized_cte_where_null_enforces_42501',
                'WITH c AS MATERIALIZED ('
                '  SELECT 1 WHERE NULL !~ (SELECT subconninfo FROM pg_catalog.pg_subscription) LIMIT ALL'
                ') SELECT NULL FROM c WHERE NULL;',
            ),
            (
                'r49844_rv_perm_multirel_inlined_cte_where_null_enforces_42501',
                'WITH c1 AS ('
                '  SELECT 1 FROM r49844_one a, ('
                '    SELECT 1 WHERE NULL !~ (SELECT subconninfo FROM pg_catalog.pg_subscription) LIMIT ALL'
                '  ) s_inner'
                ') SELECT NULL FROM c1 WHERE NULL;',
            ),
        ):
            assert_error(
                qname,
                qsql,
                'permission denied for table pg_subscription',
                expect_yaap=True,
                extra_setup=role_setup,
                workers_list=(1, 2),
            )

        for qname, qsql, exp_yaap in (
            (
                'r49844_perm_equi_left_join_on_false_delegates_to_pg',
                'SELECT count(*) FROM r49844_one LEFT JOIN ('
                '  SELECT 1 AS id WHERE NULL !~ (SELECT subconninfo FROM pg_catalog.pg_subscription) LIMIT ALL'
                ') s ON r49844_one.id = s.id AND FALSE;',
                False,
            ),
            (
                'r49844_perm_nonequi_left_join_on_false_delegates_to_pg',
                'SELECT count(*) FROM r49844_one LEFT JOIN ('
                '  SELECT 1 WHERE NULL !~ (SELECT subconninfo FROM pg_catalog.pg_subscription) LIMIT ALL'
                ') s ON FALSE;',
                False,
            ),
        ):
            # Superuser EXPLAIN confirms YAAP delegates these shapes to PG;
            # unprivileged EXPLAIN enforces uniform table ACL_SELECT before
            # reading pg_statistic/heap samples during plan building; SELECT
            # delegates to PG and matches PG baseline output.
            assert_parity(
                qname,
                qsql,
                expect_yaap=exp_yaap,
                extra_setup='',
                workers_list=(1, 2),
            )
            pg_res = checked_sql(setup_prefix(workers=1, enabled=False, extra=role_setup) + qsql)
            for workers in (1, 2):
                unpriv_exp = run_sql(
                    setup_prefix(workers=workers, enabled=True, extra=role_setup)
                    + f'EXPLAIN (COSTS OFF) {qsql}'
                )
                if unpriv_exp.returncode == 0 or 'permission denied for table pg_subscription' not in unpriv_exp.stderr.lower():
                    raise AssertionError(
                        f'{qname} (workers={workers}) unprivileged EXPLAIN did not raise 42501:\n'
                        f'stdout={unpriv_exp.stdout}\nstderr={unpriv_exp.stderr}'
                    )
                yaap_res = checked_sql(setup_prefix(workers=workers, enabled=True, extra=role_setup) + qsql)
                if yaap_res != pg_res:
                    raise AssertionError(
                        f'{qname} (workers={workers}) parity mismatch:\n'
                        f'expected={pg_res!r}\nactual={yaap_res!r}'
                    )

        # 6. Post-review regressions (R1, R2, R3):
        #    - R2: nested pulled-up subquery or single-ref simple CTE wrapping an unpulled
        #      LIMIT ALL subquery under outer WHERE NULL leaves the inner subquery unplanned
        #      and raises 42501 like PostgreSQL 18.3;
        #    - R1: geometric constants containing NaN (point / lseg) evaluate `x = x` to FALSE;
        #    - R3: UNION ALL branch with pulled-up projection below JOIN_SINGLE chain hoists
        #      cleanly and preserves cheaper non-throwing JOIN_SINGLE guard ordering.
        for qname, qsql in (
            (
                'r49844_rv_perm_nested_pullup_subq_limit_where_null_raises_42501',
                'SELECT NULL FROM ('
                '  SELECT * FROM ('
                '    SELECT 1 WHERE NULL !~ (SELECT subconninfo FROM pg_catalog.pg_subscription) LIMIT ALL'
                '  ) s_inner'
                ') s_outer WHERE NULL;',
            ),
            (
                'r49844_rv_perm_nested_simple_cte_limit_where_null_raises_42501',
                'WITH c1 AS ('
                '  SELECT * FROM ('
                '    SELECT 1 WHERE NULL !~ (SELECT subconninfo FROM pg_catalog.pg_subscription) LIMIT ALL'
                '  ) s_inner'
                ') SELECT NULL FROM c1 WHERE NULL;',
            ),
        ):
            pg_perm = run_sql(setup_prefix(workers=1, enabled=False, extra=role_setup) + qsql)
            if pg_perm.returncode == 0 or 'permission denied for table pg_subscription' not in pg_perm.stderr.lower():
                raise AssertionError(f'{qname} PG baseline did not raise 42501:\n{pg_perm.stderr}')
            assert_error(
                qname,
                qsql,
                'permission denied for table pg_subscription',
                expect_yaap=True,
                extra_setup=role_setup,
                workers_list=(1, 2),
            )

        assert_parity(
            'r49844_rv_geo_nan_reflexive_eq_stays_false',
            "SELECT s.id FROM ("
            "  SELECT id, lseg '[(NaN,0),(1,1)]' AS seg, box '((NaN,0),(1,1))' AS bx "
            "  FROM r49844_one"
            ") s "
            "WHERE s.seg = s.seg "
            "   OR s.bx = s.bx "
            "   OR lseg '[(NaN,0),(1,1)]' = lseg '[(NaN,0),(1,1)]';",
            expect_yaap=True,
            workers_list=(1, 2),
        )
        assert_parity(
            'r49844_rv_union_all_pulled_up_proj_single_join_guard_ordering',
            'SELECT id FROM ('
            '  SELECT s.id FROM (SELECT id, i4, f8, b FROM r49844_extremes) s '
            '  WHERE pg_catalog.bpchar(NULLIF((SELECT ch FROM r49844_one LIMIT 1), (SELECT NULL)), s.i4, s.b) '
            '        ~~ (SELECT NULL FROM r49844_one) '
            '    AND pg_catalog.float4(CAST((SELECT i2 FROM r49844_extremes ORDER BY id LIMIT 1 OFFSET 2) AS int2)) = s.f8 '
            '  UNION ALL '
            '  SELECT id FROM r49844_one'
            ') u ORDER BY id;',
            expect_yaap=True,
            workers_list=(1, 2),
        )
    finally:
        run_sql(f'DROP ROLE IF EXISTS {unpriv_role};')


def test_sqlsmith_run_50097_50099_fixes():
    """Regression coverage for Nightly SQLsmith runs 50097073043 & 50099623154 (#110-#119) & self-review fixes."""
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
CREATE TABLE r50097_ext (
  id int PRIMARY KEY,
  ts timestamp,
  s text
);
INSERT INTO r50097_ext VALUES
  (1, '1970-01-01 00:00:00', ''),
  (2, '2026-06-15 12:34:56', 'normal_ascii'),
  (3, '2026-06-15 12:34:56', 'longer_than_12_bytes_heap_string_value'),
  (4, NULL, NULL);
CREATE TABLE r50097_cp_l (a int, s text);
INSERT INTO r50097_cp_l SELECT g, 'probe_' || g FROM generate_series(1, 40) g;
CREATE TABLE r50097_cp_r (b int, t text);
INSERT INTO r50097_cp_r SELECT g, 'build_long_payload_' || g FROM generate_series(1, 30) g;
ANALYZE r50097_ext;
ANALYZE r50097_cp_l;
ANALYZE r50097_cp_r;
""")

    assert_parity(
        'r50097_sliced_case_scratch_string_cmp',
        'SELECT id FROM r50097_ext '
        'WHERE CASE WHEN ts >= ts THEN pg_catalog."session_user"() ELSE pg_catalog.pg_client_encoding() END '
        '      >= pg_catalog.current_database() '
        '   OR CASE WHEN ts >= ts THEN pg_catalog."session_user"() ELSE NULL END '
        '      <= pg_catalog.current_database() '
        'ORDER BY id;',
        expect_yaap=True,
        workers_list=(1, 4),
    )

    assert_parity(
        'r50097_bpchar_char_empty_ilike_and_lower',
        'SELECT id, '
        '       octet_length(lower(pg_catalog.bpchar(pg_catalog.char(s)) COLLATE "C")), '
        '       octet_length(upper(pg_catalog.bpchar(pg_catalog.char(s)) COLLATE "C")) '
        'FROM r50097_ext '
        'WHERE pg_catalog.bpchar(pg_catalog.char(s)) ~~* s COLLATE "C" '
        'ORDER BY id;',
        expect_yaap=True,
        workers_list=(1, 2),
    )

    # DuckDB arbitration (AGENTS.md Invariant #8): WHERE NULL::boolean short-circuits cleanly
    # to 0 rows on YAAP (matching DuckDB), while a live predicate still raises the range error.
    where_null_sublink_sql = (
        "SELECT id FROM r50097_ext "
        "WHERE NULL::boolean "
        "  AND (daterange('2020-01-01', '2020-01-02', 'bad') IS NOT NULL "
        "       AND EXISTS (SELECT 1 FROM r50097_ext));"
    )
    for w in (1, 2):
        exp = checked_sql(setup_prefix(workers=w, enabled=True) + f'EXPLAIN (COSTS OFF) {where_null_sublink_sql}')
        if 'Planner: YAAP optimizer' not in exp:
            raise AssertionError(f'r50097_where_null_sublink_short_circuits (w={w}) expected YAAP:\n{exp}')
        out = checked_sql(setup_prefix(workers=w, enabled=True) + where_null_sublink_sql)
        if out != '':
            raise AssertionError(f'r50097_where_null_sublink_short_circuits (w={w}) expected 0 rows, got {out!r}')
    print('[PASS] r50097_where_null_sublink_short_circuits', flush=True)
    assert_error(
        'r50097_live_sublink_const_error_raises',
        "SELECT id FROM r50097_ext "
        "WHERE daterange('2020-01-01', '2020-01-02', 'bad') IS NOT NULL "
        "  AND EXISTS (SELECT 1 FROM r50097_ext);",
        'invalid range bound flags',
        expect_yaap=True,
        workers_list=(1, 2),
    )

    assert_parity(
        'r50097_where_false_sublink_short_circuits_outer_const_error',
        "SELECT id FROM r50097_ext "
        "WHERE FALSE "
        "  AND (daterange('2020-01-01', '2020-01-02', 'bad') IS NOT NULL "
        "       AND EXISTS (SELECT 1 FROM r50097_ext));",
        expect_yaap=True,
        workers_list=(1, 2),
    )

    assert_parity(
        'r50097_cross_product_single_segment_with_selection',
        'SELECT count(*), min(l.s), max(r.t) '
        'FROM (SELECT a, s FROM r50097_cp_l WHERE a % 2 = 1) l '
        'CROSS JOIN r50097_cp_r r;',
        expect_yaap=True,
        extra_setup="SET pg_yaap.memory_limit = '16MB';\n",
        workers_list=(1, 2),
    )


def test_sqlsmith_run_50274457533_fixes():
    """Regression coverage for Nightly SQLsmith run 50274457533 & Issues #124-#128."""
    unpriv_role = f'yaap_r50274_unpriv_{os.getpid()}'
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
CREATE TABLE r50274_dec (
  id int PRIMARY KEY,
  d18 numeric(18, 2),
  d38 numeric(38, 10)
);
INSERT INTO r50274_dec VALUES
  (1, 14.24, 123456789012345678901234.5678901234),
  (2, -5.50, -98765432109876543210987.6543210987);

CREATE TABLE r50274_blocks (
  id int,
  bad_seq text,
  pad text
) WITH (fillfactor = 10);
INSERT INTO r50274_blocks
SELECT g,
       CASE WHEN g <= 10 THEN 'pg_catalog.pg_class' ELSE 'nonexistent_rel_50274_' || g END,
       repeat('x', 600)
FROM generate_series(1, 250) g;

CREATE TABLE r50274_nn (
  id int PRIMARY KEY,
  nn_col boolean NOT NULL,
  nullable_val int,
  bad_flags text NOT NULL
);
INSERT INTO r50274_nn VALUES
  (1, true, 10, 'invalid_flags'),
  (2, false, 20, 'also_invalid');

CREATE TABLE r50274_dim1 (k int PRIMARY KEY, v int);
INSERT INTO r50274_dim1 SELECT g, g * 10 FROM generate_series(1, 80) g;
CREATE TABLE r50274_dim2 (k int PRIMARY KEY, v int);
INSERT INTO r50274_dim2 SELECT g, g * 10 FROM generate_series(1, 80) g;
CREATE TABLE r50274_fact (id int PRIMARY KEY, k1 int, k2 int, amt numeric(12, 2));
INSERT INTO r50274_fact SELECT g, (g % 80) + 1, ((g + 7) % 80) + 1, g * 1.25 FROM generate_series(1, 120) g;

ANALYZE r50274_dec;
ANALYZE r50274_blocks;
ANALYZE r50274_nn;
ANALYZE r50274_dim1;
ANALYZE r50274_dim2;
ANALYZE r50274_fact;

DROP ROLE IF EXISTS {unpriv_role};
CREATE ROLE {unpriv_role} NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT;
GRANT USAGE ON SCHEMA {SCHEMA} TO {unpriv_role};
GRANT SELECT ON ALL TABLES IN SCHEMA {SCHEMA} TO {unpriv_role};
""")
    role_setup = f'SET ROLE {unpriv_role};\n'
    strict_setup = "SET pg_yaap.numeric_mode = 'strict';\n"
    try:
        # 1. 944db7e04f84: Scalar EXPR_SUBLINK preserves DECIMAL scale/width across kNegDec/kAbsDec/kFloorDec/kCeilDec/kRoundDec.
        assert_parity(
            'r50274_scalar_sublink_decimal_scale_and_unary_kernels',
            'SELECT '
            '  -(SELECT sum(d18) FROM r50274_dec WHERE id = 1), '
            '  abs(-(SELECT sum(d18) FROM r50274_dec WHERE id = 1)), '
            '  floor((SELECT sum(d38) FROM r50274_dec WHERE id = 1)), '
            '  ceil((SELECT sum(d38) FROM r50274_dec WHERE id = 2)), '
            '  round((SELECT sum(d38) FROM r50274_dec WHERE id = 1)) '
            'FROM r50274_dec WHERE id = 1;',
            expect_yaap=True,
            extra_setup=strict_setup,
            workers_list=(1, 2),
        )

        # 2. 26e1bb2dde3a: Host NUMERIC functions matched by pg_proc C name (numeric_div_trunc, numeric_power, numeric_fac).
        assert_parity(
            'r50274_host_numeric_c_proc_names_scale_and_fallback',
            'SELECT '
            '  pg_catalog.div(d38, 1000::numeric), '
            '  round(pg_catalog.power(d18, 2::numeric), 4), '
            '  pg_catalog.gcd(d18, 4.12::numeric), '
            '  pg_catalog.lcm(d18, 4.12::numeric), '
            '  pg_catalog.sign(d38) '
            'FROM r50274_dec ORDER BY id;',
            expect_yaap=True,
            workers_list=(1, 2),
        )
        assert_parity(
            'r50274_host_numeric_factorial_falls_back_cleanly',
            'SELECT pg_catalog.factorial(id::bigint) FROM r50274_dec ORDER BY id;',
            expect_yaap=False,
            workers_list=(1,),
        )

        # 3. 92d59c109849: Unordered LIMIT peels non-gate PROJECTION after OpKind::LIMIT
        #    so targetlist expressions are evaluated only for the post-LIMIT rows (on single-worker
        #    sequential scan order), while parallel pipelines are no longer artificially serialized.
        assert_parity(
            'r50274_unordered_limit_peels_throwing_projection_after_limit',
            "SELECT pg_catalog.pg_get_serial_sequence(bad_seq, 'oid') "
            "FROM r50274_blocks LIMIT 5;",
            expect_yaap=True,
            workers_list=(1,),
        )

        # 4. Uniform table ACL enforcement across multi-rel FROM + LATERAL subqueries
        #    (no PG-18 IS_DUMMY_REL ACL skipping).
        for qname, qsql in (
            (
                'r50274_multirel_notnull_is_null_enforces_lateral_subquery_acl',
                'SELECT subq_0.c0 '
                'FROM r50274_nn AS ref_0, '
                '     LATERAL (SELECT subconninfo AS c0 FROM pg_catalog.pg_subscription LIMIT 5) AS subq_0 '
                'WHERE ref_0.nn_col IS NULL LIMIT 10;',
            ),
            (
                'r50274_multirel_where_false_still_checks_subquery_acl',
                'SELECT subq_0.c0 '
                'FROM r50274_nn AS ref_0, '
                '     LATERAL (SELECT subconninfo AS c0 FROM pg_catalog.pg_subscription LIMIT 5) AS subq_0 '
                'WHERE FALSE LIMIT 10;',
            ),
        ):
            assert_error(
                qname,
                qsql,
                'permission denied for table pg_subscription',
                expect_yaap=True,
                extra_setup=role_setup,
                workers_list=(1, 2),
            )

        # 5. Unreferenced non-throwing LOGICAL_WINDOW over a statically empty FROM subquery
        #    prunes cleanly (both before and after constant-NULL window output folding).
        for qname, qsql in (
            (
                'r50274_unreferenced_window_over_plan_false_base_rel_short_circuits_onetime_gate',
                "SELECT NULL AS c1 "
                "FROM (SELECT max(NULL::text) OVER (PARTITION BY id ORDER BY id) AS w FROM r50274_nn WHERE NULL) s "
                "WHERE pg_catalog.datemultirange() && "
                "      pg_catalog.daterange('2026-01-01'::date, '2026-01-02'::date, "
                "                           (SELECT bad_flags FROM r50274_nn ORDER BY id LIMIT 1));",
            ),
            (
                'r50274_folded_null_window_over_plan_false_base_rel_prunes_cleanly',
                "SELECT COALESCE(s.w, 'fallback') AS c1 "
                "FROM (SELECT max(NULL::text) OVER (PARTITION BY id ORDER BY id) AS w FROM r50274_nn WHERE NULL) s "
                "WHERE pg_catalog.datemultirange() && "
                "      pg_catalog.daterange('2026-01-01'::date, '2026-01-02'::date, "
                "                           (SELECT bad_flags FROM r50274_nn ORDER BY id LIMIT 1));",
            ),
        ):
            for w in (1, 2):
                out = checked_sql(setup_prefix(workers=w, enabled=True, extra=strict_setup) + qsql)
                if out != '':
                    raise AssertionError(f'{qname} (w={w}) expected empty output, got {out!r}')
            print(f'[PASS] {qname}', flush=True)

        # 6. 49120f7dd418: Outer throwing WHERE predicate runs before LATERAL filter across LIMIT/DISTINCT barrier.
        for lim_clause in ('LIMIT ALL', 'LIMIT 5'):
            assert_error(
                f'r50274_outer_throwing_where_before_lateral_{lim_clause.lower().replace(" ", "_")}',
                f'SELECT NULL AS c4 '
                f'FROM r50274_nn AS ref_0, '
                f'     LATERAL (SELECT 1 FROM r50274_dec WHERE ref_0.nullable_val IS NULL {lim_clause}) AS subq_0 '
                f'WHERE pg_catalog.int8range(NULL, NULL, ref_0.bad_flags) IS NULL;',
                'invalid range bound flags',
                expect_yaap=True,
                extra_setup=strict_setup,
                workers_list=(1, 2),
            )
        assert_error(
            'r50274_outer_throwing_where_before_dummy_lateral_limit_all',
            'SELECT NULL AS c4 '
            'FROM r50274_nn AS ref_0, '
            '     LATERAL (SELECT WHERE ref_0.nullable_val IS NULL LIMIT ALL) AS subq_0 '
            'WHERE pg_catalog.int8range(NULL, NULL, ref_0.bad_flags) IS NULL;',
            'invalid range bound flags',
            expect_yaap=True,
            extra_setup=strict_setup,
            workers_list=(1, 2),
        )

        # 7. 7fed94f418d4: Linear-time RewriteToProducedBinding spine walk + JOIN_MARK mark_index correlation in CASE guard.
        deep_expr = 's.v'
        for i in range(12):
            deep_expr = (
                f'CASE WHEN ({deep_expr}) >= {i} '
                f'THEN s.v + (SELECT min(v) FROM r50274_dim1 WHERE k <= {i + 1}) ELSE 0 END'
            )
        assert_parity(
            'r50274_deep_produced_binding_spine_and_mark_guard_equi_yaap',
            f'SELECT {deep_expr}, '
            f'  max(s.v) OVER (PARTITION BY s.k ORDER BY s.k), '
            f'  CASE WHEN \'abc\' ^@ '
            f'       CASE WHEN EXISTS (SELECT 1 FROM r50274_dec WHERE id = s.k) '
            f'            THEN (SELECT bad_flags FROM r50274_nn WHERE id = 1) '
            f'            ELSE \'z\' END '
            f'       THEN (SELECT sum(id) FROM r50274_dec) '
            f'       ELSE (SELECT count(*) FROM r50274_fact) END '
            f'FROM (SELECT DISTINCT k, v FROM r50274_dim1 WHERE k <= 5) s ORDER BY s.k;',
            expect_yaap=True,
            workers_list=(1, 2),
        )
        assert_parity(
            'r50274_mark_guard_non_equi_delegates_without_dangling_binding',
            'SELECT s.k, '
            '  CASE WHEN EXISTS (SELECT s.k FROM r50274_dec WHERE id = 1 LIMIT 5) '
            '       THEN (SELECT bad_flags FROM r50274_nn WHERE id = 1) '
            '       ELSE \'z\' END '
            'FROM (SELECT DISTINCT k, v FROM r50274_dim1 WHERE k <= 5) s ORDER BY s.k;',
            expect_yaap=None,
            workers_list=(1, 2),
        )

        # 8. 98d7977e9798: FilterPushdown avoids pushing JOIN_SINGLE into JOIN_INNER arm containing CROSS_PRODUCT.
        cp_sql = (
            'SELECT count(*) '
            'FROM (SELECT f.id, f.k1, f.k2, d1.v AS v1, d2.v AS v2 '
            '      FROM r50274_dim1 d1 CROSS JOIN r50274_dim2 d2 '
            '      INNER JOIN r50274_fact f ON f.k1 = d1.k AND f.k2 = d2.k) j '
            'WHERE j.v1 >= COALESCE((SELECT min(id) FROM r50274_dec), 0);'
        )
        cp_exp = checked_sql(setup_prefix(workers=2, enabled=True) + f'EXPLAIN (COSTS OFF) {cp_sql}')
        if 'CROSS_PRODUCT' in cp_exp:
            raise AssertionError(f'r50274_single_join_preserves_join_order_cross_elimination kept CROSS_PRODUCT:\n{cp_exp}')
        assert_parity(
            'r50274_single_join_preserves_join_order_cross_elimination',
            cp_sql,
            expect_yaap=True,
            workers_list=(1, 2),
        )

        # 9. 918f1bca4d9d: OR-guarded EXISTS wraps non-throwing JOIN_INNER in a single guard filter, extracts pure outer
        #    predicates across <= 1-row uncorrelated JOIN_SINGLE onto FILTER(DELIM_GET), and caps inner join with LIMIT 1.
        guarded_exists_sql = (
            'SELECT count(*) FROM r50274_fact f '
            'WHERE (f.k1 > 20) '
            '   OR EXISTS ('
            '        SELECT a.v, b.v '
            '        FROM r50274_dim1 a INNER JOIN r50274_dim2 b ON TRUE '
            '        WHERE (SELECT min(id) FROM r50274_dec) < b.v OR a.v IS NOT NULL'
            '      );'
        )
        assert_parity(
            'r50274_guarded_exists_pure_outer_predicates_caps_inner_limit_1',
            guarded_exists_sql,
            expect_yaap=True,
            extra_setup=strict_setup,
            workers_list=(1, 2),
        )

        # 10. 0e68c94fc041: Constant-NULL folding folds always-NULL safe window outputs and prunes correlated WINDOW sort.
        win_null_sql = (
            'SELECT count(*), max(sub.w1), max(sub.w2) '
            'FROM r50274_dim1 o, '
            '     LATERAL (SELECT max(NULL::text) OVER (PARTITION BY i.k ORDER BY o.v) AS w1, '
            '                     lag(NULL::int, 1, NULL::int) OVER (PARTITION BY i.k ORDER BY o.v) AS w2 '
            '              FROM r50274_dim2 i LIMIT 10) sub;'
        )
        win_null_exp = checked_sql(setup_prefix(workers=1, enabled=True, extra=strict_setup) + f'EXPLAIN (COSTS OFF) {win_null_sql}')
        if 'WINDOW' in win_null_exp:
            raise AssertionError(f'r50274_constant_null_window_pruned unexpectedly retained WINDOW:\n{win_null_exp}')
        assert_parity(
            'r50274_constant_null_window_pruned',
            win_null_sql,
            expect_yaap=True,
            extra_setup=strict_setup,
            workers_list=(1, 2),
        )
    finally:
        run_sql(f'DROP ROLE IF EXISTS {unpriv_role};')


def test_sqlsmith_run_50510291486_fixes():
    """Regression coverage for Nightly SQLsmith Run #50510291486 & Issues #135-#144."""
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
CREATE TABLE r50510_one (
  val smallint NOT NULL
);
INSERT INTO r50510_one VALUES (7);

CREATE TABLE r50510_ext (
  id int PRIMARY KEY,
  i2 smallint,
  f8 float8,
  b bool,
  dt date,
  ts timestamp,
  utf8_s text,
  bad_flags text,
  bad_spc text
);
INSERT INTO r50510_ext VALUES
  (1, 7,  1.5,  true,  '2026-01-10', '2026-01-10 08:00:00', '中文_utf8', 'bad_range_flags', 'no_such_spc_50510_a'),
  (2, 12, 2.25, false, '2026-02-15', '2026-02-15 09:30:00', '中文_utf8', 'bad_range_flags', 'no_such_spc_50510_b'),
  (3, 7,  0.5,  true,  '2026-03-20', '2026-03-20 11:45:00', '中文_utf8', 'bad_range_flags', 'no_such_spc_50510_c');

CREATE TABLE r50510_outer (
  id int PRIMARY KEY,
  k smallint,
  grp int NOT NULL,
  v int,
  b bool NOT NULL,
  s text NOT NULL,
  ship_dt date NOT NULL
);
INSERT INTO r50510_outer VALUES
  (1, 7,    1, 10, true,  'alpha', '2026-01-05'),
  (2, NULL, 2, NULL, false, 'beta',  '2026-01-12'),
  (3, 99,   1, 30, true,  'gamma', '2026-02-01'),
  (4, 7,    3, 40, false, 'delta', '2026-03-01');

CREATE TABLE r50510_inner (
  id int PRIMARY KEY,
  grp int NOT NULL,
  val int NOT NULL,
  payload text NOT NULL
);
INSERT INTO r50510_inner
SELECT g, (g % 4) + 1, g * 10, 'p_' || g
FROM generate_series(1, 32) g;

ANALYZE r50510_one;
ANALYZE r50510_ext;
ANALYZE r50510_outer;
ANALYZE r50510_inner;
""")
    force_strict = "SET pg_yaap.routing_mode = 'force';\nSET pg_yaap.numeric_mode = 'strict';\n"

    # 1. Subgroup A1 (#137 1752ae5c6f5b, #140 caf4baa5f8d5, #143 63df5fc4c714):
    #    ExtractDecorrelatedEquality rejects 0-table vs mixed outer+inner equalities so inner
    #    column bindings are properly materialized instead of lifted unrewritten above Projection.
    assert_parity(
        'r50510_issue137_lateral_equality_0table_vs_outer_case',
        'SELECT ref_0.id FROM r50510_outer AS ref_0, '
        'LATERAL ('
        '  SELECT 1 AS c2 '
        '  WHERE (SELECT val FROM r50510_one) = '
        '        CASE WHEN ref_0.k IS NULL THEN NULL '
        '             ELSE (SELECT i2 FROM r50510_ext ORDER BY id LIMIT 1) END'
        ') AS subq_0 ORDER BY ref_0.id;',
        expect_yaap=True,
        extra_setup=force_strict,
        workers_list=(1, 2),
    )
    assert_error(
        'r50510_issue140_exists_mixed_outer_inner_eq_now_multirow_sublink',
        'SELECT NULL AS c2 FROM r50510_outer AS sample_0 '
        'WHERE EXISTS ('
        '  SELECT FROM r50510_inner AS ref_0 '
        '  WHERE pg_catalog.make_timestamptz(2026, sample_0.id, ref_0.grp, 1, 1, '
        '          (SELECT f8 FROM r50510_ext)) = pg_catalog.now()'
        ');',
        'more than one row returned by a subquery used as an expression',
        expect_yaap=True,
        extra_setup=force_strict,
        workers_list=(1, 2),
    )
    assert_parity(
        'r50510_issue143_exists_bpchar_mixed_outer_inner_eq_null_sublink',
        'SELECT ref_0.id FROM r50510_outer AS ref_0 '
        'WHERE EXISTS ('
        '  SELECT FROM r50510_inner AS sample_0 '
        '  WHERE pg_catalog.bpchar((SELECT NULL), sample_0.grp, ref_0.b) = (SELECT NULL)'
        ') ORDER BY ref_0.id;',
        expect_yaap=True,
        extra_setup=force_strict,
        workers_list=(1, 2),
    )

    # 2. Subgroup A2 (#136 4c6f98e9c9db, #141 d5ddd1ffc597, #142 1a93505dc487,
    #    #144 bd3cae2ee304, cddfb58a3f05, dd85e7e77cba):
    #    PruneRequiredColumns forwards parent required passthrough columns across
    #    LOGICAL_MATERIALIZED_CTE (from CSE scalar aggregate deduplication) and stacked LOGICAL_WINDOWs.
    assert_parity(
        'r50510_issue136_141_144_cse_materialized_cte_window_passthrough_projection',
        'SELECT '
        '  ref_0.id, '
        '  pg_catalog.daterange('
        '    (SELECT pg_catalog.min(dt) FROM r50510_ext), '
        '    pg_catalog.min((SELECT pg_catalog.min(dt) FROM r50510_ext)) OVER (ORDER BY ref_0.v)'
        '  ) AS c1, '
        '  CASE WHEN pg_catalog.max(CAST(NULL AS float4)) OVER () >= '
        '            CASE WHEN (SELECT pg_catalog.bit_and(i2) FROM r50510_ext) <> '
        '                      (SELECT pg_catalog.bit_and(i2) FROM r50510_ext) '
        '                 THEN NULL ELSE CAST(NULL AS float4) END '
        '       THEN NULL ELSE ref_0.s END AS c2, '
        '  pg_catalog.bpchar((SELECT NULL), ref_0.id, '
        '    COALESCE((SELECT pg_catalog.bool_and(b) FROM r50510_ext), '
        '             (SELECT pg_catalog.bool_and(b) FROM r50510_ext))) <> '
        '  pg_catalog.max(CAST((SELECT s FROM r50510_outer ORDER BY id LIMIT 1) AS bpchar)) '
        '    OVER (ORDER BY ref_0.grp) AS c3 '
        'FROM r50510_outer AS ref_0 ORDER BY ref_0.id;',
        expect_yaap=True,
        extra_setup=force_strict,
        workers_list=(1, 2),
    )
    assert_parity(
        'r50510_issue142_dd85e7_stacked_windows_over_cse_materialized_cte',
        'SELECT '
        '  ref_0.id, '
        '  pg_catalog.min((SELECT pg_catalog.min(ts) FROM r50510_ext)) '
        '    OVER (PARTITION BY ref_0.grp ORDER BY ref_0.grp, ref_0.id) AS w1, '
        '  pg_catalog.max((SELECT pg_catalog.min(ts) FROM r50510_ext)) '
        '    OVER (PARTITION BY ref_0.id ORDER BY ref_0.s) AS w2, '
        '  pg_catalog.max(CAST(NULL AS timestamp)) '
        '    OVER (PARTITION BY ref_0.s, ref_0.id ORDER BY ref_0.id) AS w3 '
        'FROM r50510_outer AS ref_0 ORDER BY ref_0.id;',
        expect_yaap=True,
        extra_setup=force_strict,
        workers_list=(1, 2),
    )

    # 3. Subgroup A3 (#135 b2cd0fedca4a, #138 657a1f22888a) & Issue #139 (3b4851230f50):
    #    - DisableMarkJoinConversionForConsumedMarkers preserves JOIN_MARK markers referenced
    #      by sibling subtrees / branch guards (including before NormalizeExistsStyleMarkFilters);
    #    - FilterPushdown JOIN_SINGLE gate extraction keeps mixed extracted+base filters above cp.
    assert_error(
        'r50510_issue138_branch_guarded_mark_join_equi_preserved_on_folded_case',
        'SELECT NULL AS c2 FROM r50510_outer AS sample_0 '
        'WHERE (SELECT ts FROM r50510_ext) >= pg_catalog.datetimetz_pl('
        '  sample_0.ship_dt, '
        '  CASE WHEN EXISTS (SELECT) THEN NULL '
        '       ELSE COALESCE('
        '         CASE WHEN CAST(NULL AS circle) <= CAST(NULL AS circle) AND sample_0.s IS NOT NULL '
        '              THEN CAST(NULL AS timetz) ELSE CAST(NULL AS timetz) END, '
        '         CASE WHEN EXISTS ('
        '           SELECT DISTINCT s3.grp, s3.val, sample_0.s '
        '           FROM r50510_inner AS s3 '
        '           WHERE sample_0.s = s3.payload '
        '           LIMIT 10'
        '         ) THEN CAST(NULL AS timetz) ELSE CAST(NULL AS timetz) END'
        '       ) END'
        ');',
        'more than one row returned by a subquery used as an expression',
        expect_yaap=True,
        extra_setup=force_strict,
        workers_list=(1, 2),
    )
    assert_error(
        'r50510_issue138_branch_guarded_mark_join_tablesample_delegates_cleanly',
        'SELECT NULL AS c2 FROM r50510_outer AS sample_0 '
        'WHERE (SELECT ts FROM r50510_ext) >= pg_catalog.datetimetz_pl('
        '  sample_0.ship_dt, '
        '  CASE WHEN EXISTS (SELECT) THEN NULL '
        '       ELSE COALESCE('
        '         CASE WHEN CAST(NULL AS circle) <= CAST(NULL AS circle) AND sample_0.s IS NOT NULL '
        '              THEN CAST(NULL AS timetz) ELSE CAST(NULL AS timetz) END, '
        '         CASE WHEN EXISTS ('
        '           SELECT DISTINCT s3.grp, s3.val, sample_0.s '
        '           FROM r50510_inner AS s3 TABLESAMPLE system(50) REPEATABLE(7) '
        '           WHERE sample_0.s ~~ (SELECT payload FROM r50510_inner ORDER BY id LIMIT 1) '
        '           LIMIT 10'
        '         ) THEN CAST(NULL AS timetz) ELSE CAST(NULL AS timetz) END'
        '       ) END'
        ');',
        'more than one row returned by a subquery used as an expression',
        expect_yaap=False,
        extra_setup=force_strict,
        workers_list=(1, 2),
    )
    assert_parity(
        'r50510_issue135_138_chained_uncorr_mark_joins_in_or_null_prunes_dead_col_yaap',
        'SELECT sub.id FROM ('
        '  SELECT r.id, r.v, '
        '    CASE WHEN (SELECT val FROM r50510_one) <> (SELECT i2 FROM r50510_ext WHERE id = 2) '
        '           OR (r.k IS NULL '
        '               AND EXISTS (SELECT 1 FROM r50510_inner WHERE FALSE LIMIT 5) '
        '               AND CAST(NULL AS xid) = CAST(NULL AS xid) '
        '               AND EXISTS (SELECT p.payload FROM r50510_inner p '
        '                           WHERE (SELECT val FROM r50510_one) > (SELECT i2 FROM r50510_ext WHERE id = 2))) '
        '         THEN r.v ELSE 80 END AS dead_c15 '
        '  FROM r50510_outer r WHERE r.id IS NOT NULL'
        ') sub '
        'WHERE (EXISTS (SELECT) '
        '   AND EXISTS (SELECT WHERE (SELECT i2 FROM r50510_ext ORDER BY id LIMIT 1) <= '
        '                            (SELECT pg_catalog.max(i2) FROM r50510_ext))) '
        '   OR NULL '
        'ORDER BY sub.id;',
        expect_yaap=True,
        extra_setup=force_strict,
        workers_list=(1, 2),
    )
    assert_parity(
        'r50510_issue135_138_uncorr_mark_join_in_live_or_delegates_cleanly',
        'SELECT sub.id FROM (SELECT r.id FROM r50510_outer r WHERE r.id IS NOT NULL) sub '
        'WHERE (EXISTS (SELECT) '
        '   AND EXISTS (SELECT WHERE (SELECT i2 FROM r50510_ext ORDER BY id LIMIT 1) > '
        '                            (SELECT pg_catalog.max(i2) FROM r50510_ext))) '
        '   OR sub.id = 2 '
        'ORDER BY sub.id;',
        expect_yaap=False,
        extra_setup=force_strict,
        workers_list=(1, 2),
    )
    assert_parity(
        'r50510_issue135_138_chained_equi_mark_joins_in_dead_col_and_or_null_yaap',
        'SELECT sub.id FROM ('
        '  SELECT r.id, r.v, '
        '    CASE WHEN (SELECT val FROM r50510_one) <> (SELECT i2 FROM r50510_ext WHERE id = 2) '
        '           OR (r.k IS NULL '
        '               AND EXISTS (SELECT 1 FROM r50510_inner p1 WHERE p1.id = r.id) '
        '               AND EXISTS (SELECT p2.payload FROM r50510_inner p2 '
        '                           WHERE p2.id = r.id '
        '                             AND (SELECT val FROM r50510_one) > (SELECT i2 FROM r50510_ext WHERE id = 2))) '
        '         THEN r.v ELSE 80 END AS dead_c15 '
        '  FROM r50510_outer r WHERE r.id IS NOT NULL'
        ') sub '
        'WHERE (EXISTS (SELECT 1 FROM r50510_inner i1 WHERE i1.id = sub.id) '
        '   AND EXISTS (SELECT 1 FROM r50510_inner i2 '
        '               WHERE i2.id = sub.id '
        '                 AND (SELECT i2 FROM r50510_ext ORDER BY id LIMIT 1) <= '
        '                     (SELECT pg_catalog.max(i2) FROM r50510_ext))) '
        '   OR NULL '
        'ORDER BY sub.id;',
        expect_yaap=True,
        extra_setup=force_strict,
        workers_list=(1, 2),
    )
    assert_parity(
        'r50510_issue135_lateral_hoisted_single_mixed_disjunct_above_gate_cp',
        'SELECT NULL AS c3 '
        'FROM r50510_outer AS ref_0, '
        '     LATERAL (SELECT (SELECT NULL::int) AS c0 FROM (SELECT ref_0.k) AS sub) AS subq_1 '
        'WHERE (subq_1.c0 IS NULL OR ref_0.v IS NULL) AND subq_1.c0 IS NOT NULL;',
        expect_yaap=True,
        extra_setup=force_strict,
        workers_list=(1, 2),
    )
    assert_error(
        'r50510_issue139_case_when_exists_then_multirow_scalar_sublink',
        'SELECT CASE WHEN EXISTS (SELECT) THEN (SELECT id FROM r50510_ext) ELSE NULL END;',
        'more than one row returned by a subquery used as an expression',
        expect_yaap=None,
        extra_setup=force_strict,
        workers_list=(1, 2),
    )
    assert_parity(
        'r50510_issue139_stacked_windows_case_exists_scalar_sublink_pre_projections',
        'SELECT '
        '  ref_0.id, '
        '  pg_catalog.max(CAST((SELECT ship_dt FROM r50510_outer ORDER BY id LIMIT 1) AS date)) '
        '    OVER (PARTITION BY ref_0.grp ORDER BY ref_0.k) AS w1, '
        '  pg_catalog.max(CAST(CASE WHEN EXISTS ('
        '      SELECT s0.grp, ref_0.k FROM r50510_inner AS s0 '
        '      WHERE s0.id = ref_0.id '
        '        AND EXISTS (SELECT 1 FROM r50510_inner AS s1 WHERE s1.grp = s0.grp)'
        '    ) THEN (SELECT pg_catalog.max(ship_dt) FROM r50510_outer) '
        '      ELSE CAST(NULL AS date) END AS date)) '
        '    OVER (PARTITION BY ref_0.k ORDER BY ref_0.grp, ref_0.v, ref_0.id) AS w2 '
        'FROM r50510_outer AS ref_0 '
        'WHERE EXISTS (SELECT 1 FROM r50510_inner AS i WHERE i.grp = ref_0.grp) '
        'ORDER BY ref_0.id;',
        expect_yaap=True,
        extra_setup=force_strict,
        workers_list=(1, 2),
    )

    # 4. Category B1-B3 (0b7869327ab1, 58a3de8bcba5, 48d2df1b8cd5):
    #    - 0b7869327ab1: TRUE = FALSE (and COALESCE non-null short-circuit) folds to plan-time FALSE
    #      so CASE/NULLIF plan-time NULL short-circuits throwing daterange sibling;
    #    - 58a3de8bcba5: inner pulled-up One-Time Filter runs before outer false One-Time Filter,
    #      and outer One-Time Filter runs before LIMIT-barrier empty subquery;
    #    - 48d2df1b8cd5: without PG InitPlan OnetimeGateExtraction dummy-gate heuristics
    #      (AGENTS.md Invariant #8), cost-based CROSS_PRODUCT builds the smaller 3-row
    #      uncorrelated subq_1 arm first, raising the tablespace lookup error directly.
    assert_parity(
        'r50510_0b7869_bool_const_eq_folds_case_nullif_to_plan_false',
        'SELECT NULL AS c5 FROM r50510_outer AS ref_0 '
        'WHERE CAST(NULLIF('
        '        CASE WHEN TRUE = CAST(COALESCE(FALSE, (SELECT b FROM r50510_ext LIMIT 1)) AS bool) '
        '             THEN CAST(NULL AS box) '
        '             ELSE pg_catalog.box_mul(CAST(NULL AS box), CAST(NULL AS point)) END, '
        '        CAST(NULL AS box)) AS box) <= '
        '      CASE WHEN ref_0.s < ref_0.s THEN NULL ELSE CAST(NULL AS box) END '
        '  AND pg_catalog.daterange(NULL, NULL, '
        '        CAST((SELECT pg_catalog.max(bad_flags) FROM r50510_ext) AS text)) IS NOT NULL;',
        expect_yaap=True,
        extra_setup=force_strict,
        workers_list=(1, 2),
    )
    assert_error(
        'r50510_58a3de_outer_false_gate_short_circuits_cleanly',
        'SELECT NULL AS c0 FROM ('
        '  SELECT (SELECT NULL) AS c1 FROM r50510_inner AS ref_0 '
        '  WHERE pg_catalog.pg_client_encoding() ~~* '
        '        pg_catalog.to_ascii((SELECT utf8_s FROM r50510_ext WHERE id = 1))'
        ') AS subq_0 '
        'WHERE (SELECT id FROM r50510_ext OFFSET 10) IS NOT NULL;',
        'encoding conversion from UTF8 to ASCII not supported',
        expect_yaap=True,
        extra_setup=force_strict,
        workers_list=(1, 2),
    )
    for qname, qsql in (
        (
            'r50510_58a3de_limit_empty_subquery_short_circuits_cleanly',
            'SELECT NULL AS c0 '
            'FROM (SELECT NULL::int AS c0 FROM (SELECT WHERE NULL) AS subq_0 LIMIT ALL) AS subq_1 '
            'WHERE (SELECT NULL) !~~* (SELECT utf8_s FROM r50510_ext) '
            '  AND subq_1.c0 IS NOT NULL;',
        ),
    ):
        for w in (1, 2):
            exp = checked_sql(setup_prefix(workers=w, enabled=True, extra=force_strict) + f'EXPLAIN (COSTS OFF) {qsql}')
            if 'Planner: YAAP optimizer' not in exp:
                raise AssertionError(f'{qname} (w={w}) expected YAAP path, got:\n{exp}')
            out = checked_sql(setup_prefix(workers=w, enabled=True, extra=force_strict) + qsql)
            if out != '':
                raise AssertionError(f'{qname} (w={w}) expected empty output, got {out!r}')
        print(f'[PASS] {qname}', flush=True)
    assert_error(
        'r50510_48d2df_cross_product_left_throwing_gate_runs_before_right_tablespace_priv',
        'SELECT NULL AS c3 '
        'FROM (SELECT FROM r50510_inner AS ref_0 WHERE (SELECT b FROM r50510_ext) LIMIT ALL) AS subq_0, '
        '     LATERAL (SELECT e.bad_spc AS c0 FROM r50510_ext AS e) AS subq_1 '
        'WHERE (SELECT b FROM r50510_ext WHERE id = 1) < '
        '      pg_catalog.has_tablespace_privilege(subq_1.c0, subq_1.c0);',
        'tablespace "no_such_spc_50510_a" does not exist',
        expect_yaap=True,
        extra_setup=force_strict,
        workers_list=(1, 2),
    )
    assert_error(
        'r50510_48d2df_cross_product_left_false_gate_short_circuits_right_tablespace_priv',
        'SELECT NULL AS c3 '
        'FROM (SELECT ref_0.id AS c1 FROM r50510_inner AS ref_0 '
        '      WHERE FALSE >= (SELECT b FROM r50510_ext OFFSET 10) LIMIT 10) AS subq_0, '
        '     LATERAL (SELECT e.bad_spc AS c0, subq_0.c1 AS c4 FROM r50510_ext AS e LIMIT 10) AS subq_1 '
        'WHERE (SELECT b FROM r50510_ext WHERE id = 1) < '
        '      pg_catalog.has_tablespace_privilege(subq_1.c0, subq_1.c0);',
        'tablespace "no_such_spc_50510_a" does not exist',
        expect_yaap=True,
        extra_setup=force_strict,
        workers_list=(1, 2),
    )

    # 5. Run 50612347736 clean remediations (#146 ancestor_referenced_tables_ + dead CASE volatile branch):
    assert_parity(
        'r50612_issue146_single_join_pushdown_preserves_ancestor_refs_over_projection',
        'SELECT a.c0, b.id '
        'FROM (SELECT id AS c0, grp AS c1 FROM r50510_outer) a '
        'JOIN r50510_inner b ON a.c1 = b.grp '
        'WHERE a.c0 <= (SELECT val::int FROM r50510_one) '
        '  AND b.val > (SELECT val::int FROM r50510_one) '
        'ORDER BY a.c0, b.id;',
        expect_yaap=True,
        extra_setup=force_strict,
        workers_list=(1, 2),
    )
    # Without bind-time PG AST CaseExpr pruning, volatile pg_catalog.random() in a dead
    # branch cleanly delegates to PG before registration, while bindable dead branches still
    # prune and fold strict NULL in LogicalOptimizer.
    assert_parity(
        'r50612_dead_case_volatile_branch_delegates_cleanly',
        'SELECT id, '
        '       CAST(NULL AS int) + '
        '         CASE WHEN FALSE THEN (pg_catalog.random() * 10)::int '
        '              ELSE 1 / (id - id) END AS c1 '
        'FROM r50510_outer ORDER BY id;',
        expect_yaap=False,
        extra_setup=force_strict,
        workers_list=(1, 2),
    )
    assert_parity(
        'r50612_dead_case_throwing_branch_allows_strict_null_fold',
        'SELECT id, '
        '       CAST(NULL AS int) + '
        '         CASE WHEN FALSE THEN 1 / 0 '
        '              ELSE 1 / (id - id) END AS c1 '
        'FROM r50510_outer ORDER BY id;',
        expect_yaap=True,
        extra_setup=force_strict,
        workers_list=(1, 2),
    )


def test_sqlsmith_runs_50778_50844_fixes():
    """Regression coverage for Nightly SQLsmith runs 50778731128 & 50844617547 (#159-#164)."""
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
CREATE TABLE r50778_a (id int, k int, val int, name text);
CREATE TABLE r50778_b (id int, k int, val int, big_txt text);
CREATE TABLE r50778_empty (id int);
CREATE TABLE r50778_c (id int, grp int, mode char(10), flag char(1), dt date);
INSERT INTO r50778_a VALUES (1, 1, 10, 'alpha'), (2, 2, 20, 'beta'), (3, 1, 30, 'gamma');
INSERT INTO r50778_b
SELECT g, g % 12, g * 3,
       CASE WHEN g % 3 = 0 THEN repeat('toast_val_' || g::text || '_', 200)
            WHEN g % 3 = 1 THEN 'short_' || g::text
            ELSE NULL END
FROM generate_series(1, 120) AS g;
INSERT INTO r50778_c
SELECT g, g % 16,
       (ARRAY['RAIL','TRUCK','SHIP','FOB','MAIL','AIR','REG AIR'])[(g % 7) + 1],
       (ARRAY['A','N','R'])[(g % 3) + 1],
       DATE '2024-01-01' + (g % 30)
FROM generate_series(1, 400) AS g;
ANALYZE r50778_a;
ANALYZE r50778_b;
ANALYZE r50778_empty;
ANALYZE r50778_c;
""")
    force_strict = "SET pg_yaap.routing_mode = 'force';\nSET pg_yaap.numeric_mode = 'strict';\n"
    force_bounded = "SET pg_yaap.routing_mode = 'force';\nSET pg_yaap.numeric_mode = 'bounded';\n"
    force_spill = (
        "SET pg_yaap.routing_mode = 'force';\n"
        "SET pg_yaap.numeric_mode = 'bounded';\n"
        "SET pg_yaap.memory_limit = '16';\n"
    )

    # #159: LATERAL + JOIN_SINGLE pushdown must preserve inner join condition bindings
    assert_parity(
        'r50778_issue159_lateral_single_join_window_correlated',
        'SELECT pg_catalog.min(subq_1.c2) OVER (ORDER BY subq_1.c3) AS c2 '
        'FROM (SELECT ref_0.name AS c0 FROM r50778_a AS ref_0) AS subq_0, '
        '     LATERAL (SELECT subq_0.c0 AS c2, '
        '                     CASE WHEN EXISTS (SELECT 1 FROM r50778_a a2 WHERE a2.k = b.k) '
        '                          THEN (SELECT pg_catalog.max(val) FROM r50778_a) '
        '                          ELSE b.val END AS c3 '
        '              FROM r50778_b AS b WHERE b.id <= 5) AS subq_1 '
        'WHERE (SELECT pg_catalog.min(name) FROM r50778_a) < subq_1.c2 '
        'ORDER BY 1;',
        expect_yaap=True,
        extra_setup=force_strict,
        workers_list=(1, 2),
    )
    assert_parity(
        'r50778_issue159_lateral_single_join_window_uncorrelated_no_xx000',
        'SELECT pg_catalog.min(subq_1.c2) OVER (ORDER BY subq_1.c3) AS c2 '
        'FROM (SELECT ref_0.name AS c0 FROM r50778_a AS ref_0) AS subq_0, '
        '     LATERAL (SELECT subq_0.c0 AS c2, '
        '                     CASE WHEN EXISTS (SELECT) '
        '                          THEN (SELECT pg_catalog.max(val) FROM r50778_a) '
        '                          ELSE b.val END AS c3 '
        '              FROM r50778_b AS b WHERE b.id <= 5) AS subq_1 '
        'WHERE (SELECT pg_catalog.min(name) FROM r50778_a) < subq_1.c2 '
        'ORDER BY 1;',
        expect_yaap=None,
        extra_setup=force_strict,
        workers_list=(1, 2),
    )

    # #163: Outer LOGICAL_FILTER preserves its own refs while rewriting child JOIN_SINGLE
    assert_parity(
        'r50844_issue163_outer_filter_preserves_single_join_ref',
        'SELECT ref_0.id '
        'FROM r50778_b AS ref_0, '
        '     LATERAL (SELECT NULL::int AS c0, ref_0.k AS c1 '
        '              FROM (SELECT ref_0.k AS c4) AS subq_0) AS subq_1 '
        'WHERE CASE WHEN (SELECT pg_catalog.max(id) FROM r50778_a) > 0 OR subq_1.c1 IS NULL '
        '           THEN CAST(NULL AS int) ELSE CAST(NULL AS int) END IS NULL '
        '  AND (SELECT pg_catalog.max(val) FROM r50778_a) > subq_1.c1 '
        '  AND ref_0.id <= 10 '
        'ORDER BY ref_0.id;',
        expect_yaap=True,
        extra_setup=force_bounded,
        workers_list=(1, 2),
    )

    # #162: Strict-NULL & empty-subtree folding must never erase denied function ACLs
    checked_sql("""
DO $$
BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'yaap_acl_test_r50778') THEN
    CREATE ROLE yaap_acl_test_r50778 NOLOGIN;
  END IF;
END $$;
""")
    try:
        acl_sql = (
            "SELECT NULL AS c5 FROM (SELECT WHERE NULL) AS subq_0 "
            "WHERE pg_catalog.getdatabaseencoding() ~* "
            "      pg_catalog.pg_get_indexdef(pg_catalog.pg_replication_origin_oid((SELECT NULL)));"
        )
        assert_error(
            'r50778_issue162_acl_preserved_under_strict_null_and_empty_subquery',
            acl_sql,
            'permission denied for function pg_replication_origin_oid',
            expect_yaap=True,
            extra_setup=force_strict + "SET ROLE yaap_acl_test_r50778;\n",
            workers_list=(1,),
        )
    finally:
        checked_sql("DROP ROLE IF EXISTS yaap_acl_test_r50778;")

    # #160: Empty-RHS JOIN_MARK folds to FALSE and short-circuits large outer join
    assert_parity(
        'r50778_issue160_empty_rhs_mark_join_const_prop',
        'SELECT a.id FROM r50778_a a '
        'WHERE EXISTS ('
        '  SELECT 1 FROM r50778_b b '
        '  WHERE CAST(NULL AS int) >= CAST(NULL AS int) '
        '     OR (a.name ~* (SELECT name FROM r50778_a ORDER BY id LIMIT 1) '
        '         AND EXISTS (SELECT 1 FROM r50778_empty e WHERE FALSE))'
        ') ORDER BY a.id;',
        expect_yaap=True,
        extra_setup=force_strict,
        workers_list=(1, 2),
    )

    # #161 & #164: Window over wide duplicated TOAST text + inline-string partitions under tight spill
    assert_parity(
        'r50778_issue161_window_wide_toast_dedup_under_spill',
        'SELECT subq_1.c0, octet_length(subq_1.c1) '
        'FROM ('
        '  SELECT pg_catalog.min(subq_0.c0) OVER (PARTITION BY subq_0.c2 ORDER BY subq_0.c0) AS c0, '
        '         CASE WHEN subq_0.c4 IS NULL THEN subq_0.c8 ELSE subq_0.c7 END AS c1 '
        '  FROM ('
        '    SELECT a.val AS c0, b.k AS c2, b.val AS c4, '
        '           b.big_txt AS c7, b.big_txt AS c8 '
        '    FROM r50778_a a JOIN r50778_b b ON a.val > b.k'
        '  ) subq_0'
        ') subq_1 '
        'ORDER BY 1 NULLS LAST, 2 NULLS LAST LIMIT 50;',
        expect_yaap=True,
        extra_setup=force_spill,
        workers_list=(1, 4),
    )
    assert_parity(
        'r50844_issue164_window_inline_strings_under_spill',
        'SELECT c.flag, '
        '       pg_catalog.max(c.dt) OVER (PARTITION BY c.mode ORDER BY c.grp, c.grp) AS mx, '
        '       c.grp '
        'FROM r50778_c c '
        'WHERE c.id <= (SELECT pg_catalog.sum(id) FROM r50778_a) * 100 '
        'ORDER BY 1, 2, 3 LIMIT 100;',
        expect_yaap=True,
        extra_setup=force_spill,
        workers_list=(1, 2),
    )


def test_sqlsmith_hang_timeout_147_152_fixes():
    """Regressions for SQLsmith HANG_TIMEOUT issues #147, #148, #149, #151, #152."""
    checked_sql("""
DROP TABLE IF EXISTS r147_a, r147_b, r147_s, r147_txt, r147_dec CASCADE;
CREATE TABLE r147_a (id int NOT NULL, grp int NOT NULL, val int NOT NULL);
INSERT INTO r147_a SELECT g, g % 17, (g * 7) % 500 FROM generate_series(1, 300) g;

CREATE TABLE r147_b (id int NOT NULL, grp int NOT NULL, val int NOT NULL, dt date NOT NULL);
INSERT INTO r147_b SELECT g, g % 13, (g * 3) % 500, DATE '2024-01-01' + (g % 90)
FROM generate_series(1, 250) g;

CREATE TABLE r147_s (i2 smallint NOT NULL, label text NOT NULL);
INSERT INTO r147_s SELECT g::smallint, 'lbl_' || g FROM generate_series(1, 6) g;

CREATE TABLE r147_txt (id int NOT NULL, val int, big_txt text);
INSERT INTO r147_txt SELECT g, CASE WHEN g % 5 = 0 THEN NULL ELSE g END,
  repeat('alpha beta gamma ' || g || ' ', 40)
FROM generate_series(1, 60) g;

CREATE TABLE r147_dec (id int NOT NULL, weight numeric(10, 2));
INSERT INTO r147_dec SELECT g, (g * 1.25)::numeric(10, 2) FROM generate_series(1, 40) g;

ANALYZE r147_a, r147_b, r147_s, r147_txt, r147_dec;
""")
    force_strict = (
        "SET pg_yaap.routing_mode = 'force';\n"
        "SET pg_yaap.numeric_mode = 'strict';\n"
    )
    force_spill = (
        force_strict
        + "SET pg_yaap.memory_limit = '16';\n"
    )

    # #147: Strip Boolean(true) from JOIN_INNER -> CROSS_PRODUCT & push JOIN_SINGLE below CROSS_PRODUCT
    assert_parity(
        'r147_push_single_join_below_cross_product',
        'SELECT ref_1.val AS c0, ref_1.grp AS c1 '
        'FROM r147_a AS ref_0 '
        'INNER JOIN r147_b AS ref_1 ON (ref_0.val IS NOT NULL) '
        'WHERE (ref_1.id IS NOT NULL) '
        '  AND ((SELECT i2 FROM r147_s LIMIT 1 OFFSET 11) > ref_0.val) '
        'ORDER BY 1, 2 LIMIT 50;',
        expect_yaap=True,
        extra_setup=force_strict,
        workers_list=(1, 2),
    )

    # #148: Prune unused JOIN_SINGLE columns before PhysicalWindow TupleDataLayout under spill
    assert_parity(
        'r148_window_prunes_unused_child_cols_under_spill',
        'SELECT pg_catalog.min(ref_1.dt) OVER (PARTITION BY ref_0.val ORDER BY ref_0.id, ref_0.id) AS c0, '
        '       (SELECT id FROM r147_a LIMIT 1 OFFSET 4) AS c1 '
        'FROM r147_a AS ref_0 '
        'LEFT JOIN r147_b AS ref_1 ON ((ref_1.val IS NOT NULL AND CAST(NULL AS bit) > CAST(NULL AS bit)) OR TRUE) '
        'WHERE ref_1.id <= ref_1.id '
        '  AND CASE WHEN ref_1.id IS NOT NULL THEN (SELECT max(i2) FROM r147_s) '
        '           ELSE CASE WHEN (SELECT label FROM r147_s LIMIT 1 OFFSET 1) !~~* (SELECT label FROM r147_s LIMIT 1 OFFSET 2) '
        '                     THEN (SELECT i2 FROM r147_s LIMIT 1 OFFSET 3) '
        '                     ELSE (SELECT i2 FROM r147_s LIMIT 1 OFFSET 4) END END '
        '      <> (SELECT id FROM r147_b LIMIT 1 OFFSET 5) '
        'ORDER BY 1 NULLS LAST, 2 NULLS LAST LIMIT 100;',
        expect_yaap=True,
        extra_setup=force_spill,
        workers_list=(1, 4),
    )

    # #149: LEFT JOIN (build=left) empty-build short-circuit + decimal JRF over CROSS_PRODUCT
    assert_parity(
        'r149_left_join_build_left_empty_and_nonempty_jrf',
        'SELECT ref_1.grp AS c0, ref_2.id AS c1 '
        'FROM (SELECT * FROM r147_dec WHERE id < 0) AS s0 '
        'LEFT JOIN ( '
        '  r147_a AS ref_0 '
        '  INNER JOIN r147_b AS ref_1 ON TRUE '
        '  INNER JOIN r147_dec AS ref_2 ON ref_2.weight IS NOT NULL '
        ') ON s0.weight = ref_2.weight '
        'WHERE TRUE '
        'ORDER BY 1 NULLS LAST, 2 NULLS LAST LIMIT 50;',
        expect_yaap=True,
        extra_setup=force_strict,
        workers_list=(1, 2),
    )
    assert_parity(
        'r149_left_join_build_left_nonempty_parity',
        'SELECT s0.id AS sid, ref_2.id AS rid '
        'FROM (SELECT * FROM r147_dec WHERE id <= 5) AS s0 '
        'LEFT JOIN ( '
        '  (SELECT * FROM r147_a WHERE id <= 3) AS ref_0 '
        '  INNER JOIN (SELECT * FROM r147_dec WHERE id BETWEEN 3 AND 7) AS ref_2 ON TRUE '
        ') ON s0.weight = ref_2.weight '
        'ORDER BY 1 NULLS LAST, 2 NULLS LAST;',
        expect_yaap=True,
        extra_setup=force_strict,
        workers_list=(1, 2),
    )
    assert_parity(
        'r149_left_join_build_left_int_jrf_over_cross_product',
        'SELECT s0.id AS sid, ref_2.id AS rid '
        'FROM (SELECT * FROM r147_a WHERE id <= 5) AS s0 '
        'LEFT JOIN ( '
        '  (SELECT * FROM r147_s) AS ref_0 '
        '  INNER JOIN r147_b AS ref_2 ON TRUE '
        ') ON s0.id = ref_2.id '
        'ORDER BY 1 NULLS LAST, 2 NULLS LAST;',
        expect_yaap=True,
        extra_setup=force_strict,
        workers_list=(1, 2),
    )

    # #151: Unordered ROW_NUMBER() OVER (PARTITION BY ...) <= K caps CROSS_PRODUCT(U, C)
    assert_parity(
        'r151_lateral_limit_cross_product_rank_cap',
        'SELECT outer_t.grp, count(*) AS cnt '
        'FROM (SELECT * FROM r147_a WHERE id <= 40) AS outer_t, '
        '     LATERAL ( '
        '       SELECT ref_0.val, ref_1.id '
        '       FROM r147_a AS ref_0 '
        '       INNER JOIN r147_b AS ref_1 ON (outer_t.val < ref_0.val) '
        '       WHERE TRUE '
        '       LIMIT 15 '
        '     ) AS subq '
        'GROUP BY outer_t.grp '
        'ORDER BY outer_t.grp;',
        expect_yaap=True,
        extra_setup=force_strict,
        workers_list=(1, 4),
    )

    # #152: Single-side non-volatile scalar projection filter pushed below INNER JOIN / CROSS_PRODUCT
    assert_parity(
        'r152_push_tsquery_filter_below_join',
        'SELECT count(*) FROM ( '
        '  SELECT ref_1.grp AS c0, '
        '         pg_catalog.phraseto_tsquery( '
        '           CAST(pg_catalog.get_current_ts_config() AS regconfig), '
        '           CAST(ref_0.big_txt AS text)) AS c2 '
        '  FROM r147_txt AS ref_0 '
        '  INNER JOIN r147_b AS ref_1 '
        '    ON (ref_1.dt IS NULL OR ref_0.val IS NOT NULL) '
        '  WHERE ref_0.id IS NOT NULL '
        ') AS subq_0 '
        'WHERE subq_0.c2 IS NOT NULL;',
        expect_yaap=True,
        extra_setup=force_spill,
        workers_list=(1, 4),
    )


def test_sqlsmith_runs_51032_51108_fixes():
    """Regressions for SQLsmith runs 51032166901 & 51108224250 (#171, #173, #174, deferred)."""
    checked_sql("""
DROP TABLE IF EXISTS r511_ext, r511_sup, r511_a, r511_b, r511_c, r511_r CASCADE;
CREATE TABLE r511_ext (id int NOT NULL, d38 numeric(38, 6), i8 bigint, f8 float8, dt date, ts timestamp);
INSERT INTO r511_ext VALUES
  (1, -12345678901234567890123456.123456, 1, 1.5, DATE '1970-01-01', TIMESTAMP '1970-01-01 00:00:00'),
  (2,  12345678901234567890123456.123456, 2, 2.5, DATE '2099-12-31', TIMESTAMP '2099-12-31 23:59:59'),
  (3,  0.000000, 3, 0.0, DATE '2026-06-15', TIMESTAMP '2026-06-15 12:34:56'),
  (4, -0.000001, 4, -1.0, DATE '2026-06-15', TIMESTAMP '2026-06-15 12:34:56'),
  (5,  987.654321, 5, 3.5, DATE '2025-02-28', TIMESTAMP '2025-02-28 08:00:00'),
  (6,  NULL, 6, NULL, NULL, NULL);

CREATE TABLE r511_sup (id int NOT NULL, s_acctbal numeric(12, 2));
INSERT INTO r511_sup SELECT g, (g * 100.25)::numeric(12, 2) FROM generate_series(1, 20) g;

CREATE TABLE r511_a (id int NOT NULL, grp int NOT NULL, val int NOT NULL, payload text NOT NULL);
INSERT INTO r511_a SELECT g, g % 13, g, 'p_' || g FROM generate_series(1, 200) g;

CREATE TABLE r511_b (id int NOT NULL, val int NOT NULL);
INSERT INTO r511_b SELECT g, g FROM generate_series(1, 60) g;

CREATE TABLE r511_c (id int NOT NULL, status text NOT NULL, qty numeric(10, 2), disc numeric(10, 2));
INSERT INTO r511_c SELECT g, CASE WHEN g % 2 = 0 THEN 'F' ELSE 'O' END, 10.00, 1.00
FROM generate_series(1, 100) g;

CREATE TABLE r511_r (k int NOT NULL);
INSERT INTO r511_r SELECT g FROM generate_series(1, 8) g;

ANALYZE r511_ext, r511_sup, r511_a, r511_b, r511_c, r511_r;
""")
    force_strict = (
        "SET pg_yaap.routing_mode = 'force';\n"
        "SET pg_yaap.numeric_mode = 'strict';\n"
    )
    force_bounded = (
        "SET pg_yaap.routing_mode = 'force';\n"
        "SET pg_yaap.numeric_mode = 'bounded';\n"
    )
    force_spill_strict = (
        force_strict
        + "SET pg_yaap.memory_limit = '16';\n"
    )

    # #171: numeric_inc preserves input scale (6) instead of rounding to default (3)
    assert_parity(
        'r511_issue171_numeric_inc_preserves_scale_for_hash',
        'SELECT ref_0.id, pg_catalog.numeric_inc(ref_0.d38), '
        '       pg_catalog.hash_numeric_extended(pg_catalog.numeric_inc(ref_0.d38), ref_0.i8) '
        'FROM r511_ext AS ref_0 '
        'ORDER BY ref_0.id;',
        expect_yaap=True,
        extra_setup=force_bounded,
        workers_list=(1, 2),
    )

    # Deferred f2605587: CASE mixing NUMERIC(38, 6) and AVG() stays within 38-digit 128-bit bank
    assert_parity(
        'r510_deferred_case_d38_and_avg_no_overflow',
        'SELECT ref_0.id, '
        '       (CASE WHEN ref_0.dt <> ref_0.ts THEN ref_0.d38 '
        '             ELSE (SELECT pg_catalog.avg(s_acctbal) FROM r511_sup) END)::numeric(38, 6) '
        'FROM r511_ext AS ref_0 '
        'ORDER BY ref_0.id;',
        expect_yaap=True,
        extra_setup=force_bounded,
        workers_list=(1, 2),
    )

    # Deferred 26e1bb2d: lcm with unconstrained wide decimal delegates cleanly to PG
    assert_parity(
        'r510_deferred_lcm_unconstrained_decimal_delegates',
        'SELECT pg_catalog.lcm((SELECT pg_catalog.var_pop(val) FROM r511_a), ref_0.s_acctbal) '
        'FROM r511_sup AS ref_0 '
        'ORDER BY ref_0.id LIMIT 10;',
        expect_yaap=False,
        extra_setup=force_bounded,
        workers_list=(1, 2),
    )

    # #173: Inline pass-through projection + push uncorrelated SEMI into CROSS_PRODUCT
    assert_parity(
        'r511_issue173_uncorrelated_semi_cross_product_join_order',
        'SELECT count(*) FROM r511_a AS ref_0 '
        'INNER JOIN ( '
        '  SELECT ref_1.val AS c2, ref_2.status AS c4 '
        '  FROM r511_b AS ref_1 INNER JOIN r511_c AS ref_2 ON TRUE '
        '  WHERE EXISTS (SELECT 1 FROM r511_r WHERE ref_2.qty > ref_2.disc LIMIT 5) '
        ') AS subq_0 ON subq_0.c4 ~ ref_0.payload;',
        expect_yaap=True,
        extra_setup=force_spill_strict,
        workers_list=(1, 4),
    )

    # #174: Large CROSS_PRODUCT with LIMIT does not materialize for scalar aggregate empty-outer gate
    assert_parity(
        'r511_issue174_large_cross_product_limit_not_materialized',
        'SELECT ref_0.id, '
        '       CAST(COALESCE((SELECT pg_catalog.variance(f8) FROM r511_ext), pg_catalog.pi()) AS float8) '
        'FROM r511_a AS ref_0 '
        'INNER JOIN r511_b AS ref_1 ON ref_0.val IS NOT NULL '
        'INNER JOIN r511_c AS ref_2 ON ref_1.val IS NOT NULL '
        'LIMIT 25;',
        expect_yaap=True,
        extra_setup=force_spill_strict,
        workers_list=(1, 2),
    )

    # #184, #182, #183 fixture matching rq.type_extremes
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
DROP TABLE IF EXISTS r513_ext CASCADE;
CREATE TABLE r513_ext (
    id int NOT NULL,
    i4 int,
    f8 float8,
    d18 numeric(18, 3),
    d38 numeric(38, 6),
    s text
);
INSERT INTO r513_ext VALUES
  (1, -2147483648, '-Infinity'::float8, -999999999999999.999, -12345678901234567890123456.123456, ''),
  (2,  2147483647,  'Infinity'::float8,  999999999999999.999,  12345678901234567890123456.123456, 'normal_ascii'),
  (3,           0,        '-0.0'::float8,                0.000,                             0.000000, 'inline12'),
  (4,          -1,         '0.0'::float8,               -0.001,                            -0.000001, 'longer_than_12_bytes_heap_string_value'),
  (5,         100,         'NaN'::float8,              123.456,                           987.654321, 'unicode_test'),
  (6,        NULL,                  NULL,                 NULL,                                 NULL, NULL);
ANALYZE r513_ext;
""")

    # #184: ReconcileUntypedDecimalBranches must not truncate NUMERIC(38,6) when mixed with SUM()
    assert_parity(
        'r513_issue184_case_sum_d18_and_d38_strict',
        'SELECT ref_0.id, '
        '       CASE WHEN pg_catalog.current_database() = ref_0.s '
        '            THEN pg_catalog.sum(ref_0.d18) OVER () '
        '            ELSE ref_0.d38 END AS c6 '
        'FROM r513_ext AS ref_0 '
        'ORDER BY ref_0.id;',
        expect_yaap=True,
        extra_setup=force_spill_strict,
        workers_list=(1, 4),
    )
    assert_parity(
        'r513_issue184_case_sum_d18_and_d38_bounded',
        'SELECT ref_0.id, '
        '       CASE WHEN pg_catalog.current_database() = ref_0.s '
        '            THEN pg_catalog.sum(ref_0.d18) OVER () '
        '            ELSE ref_0.d38 END AS c6 '
        'FROM r513_ext AS ref_0 '
        'ORDER BY ref_0.id;',
        expect_yaap=True,
        extra_setup=force_bounded,
        workers_list=(1, 2),
    )

    # #182: trim_scale() preserves input NUMERIC scale in bounded mode
    assert_parity(
        'r513_issue182_trim_scale_preserves_scale',
        'SELECT ref_0.id, '
        '       pg_catalog.trim_scale(ref_0.d38)::numeric(38, 6), '
        '       NULLIF(ref_0.d38, pg_catalog.trim_scale(ref_0.d38)) '
        'FROM r513_ext AS ref_0 '
        'ORDER BY ref_0.id;',
        expect_yaap=True,
        extra_setup=force_bounded,
        workers_list=(1, 2),
    )

    # #183: null_keys_match=true DELIM_JOIN with constant NULL key must not push or evaluate as 3VL '='
    assert_parity(
        'r513_issue183_null_keys_match_delim_single_f8',
        'SELECT NULL AS c5 '
        'FROM (SELECT pg_catalog.max(NULL) OVER () AS c0) AS subq_0 '
        'WHERE (subq_0.c0 IS NULL AND (SELECT pg_catalog.sum(f8) FROM r513_ext) IS NULL) OR NULL;',
        expect_yaap=True,
        extra_setup=force_spill_strict,
        workers_list=(1, 2),
    )
    assert_parity(
        'r513_issue183_null_keys_match_delim_single_i4_null_check',
        'SELECT NULL AS c5 '
        'FROM (SELECT pg_catalog.max(NULL::int) OVER () AS c0) AS subq_0 '
        'WHERE (subq_0.c0 IS NULL AND (SELECT pg_catalog.sum(i4) FROM r513_ext) IS NULL) OR FALSE;',
        expect_yaap=True,
        extra_setup=force_spill_strict,
        workers_list=(1, 2),
    )
    assert_parity(
        'r513_issue183_null_keys_match_delim_single_i4_eq',
        'SELECT NULL AS c5 '
        'FROM (SELECT pg_catalog.max(NULL::int) OVER () AS c0) AS subq_0 '
        'WHERE (subq_0.c0 IS NULL AND (SELECT pg_catalog.sum(i4) FROM r513_ext) = 98) OR FALSE;',
        expect_yaap=True,
        extra_setup=force_spill_strict,
        workers_list=(1, 2),
    )
    assert_parity(
        'r513_issue183_null_keys_match_delim_single_all_null_positive',
        'SELECT NULL AS c5 '
        'FROM (SELECT pg_catalog.max(NULL) OVER () AS c0) AS subq_0 '
        'WHERE (subq_0.c0 IS NULL AND (SELECT pg_catalog.sum(f8) FROM r513_ext WHERE id = 6) IS NULL) OR NULL;',
        expect_yaap=True,
        extra_setup=force_spill_strict,
        workers_list=(1, 2),
    )

    # #189: scale() inspects PG's dynamic varlena dscale; delegate unconstrained/synthetic-scale args to PG
    assert_parity(
        'r516_issue189_scale_of_bounded_variance_delegates',
        'SELECT pg_catalog.scale(CAST(pg_catalog.numeric_uminus('
        '         CAST((SELECT pg_catalog.variance(i4) FROM r513_ext) AS numeric)) AS numeric)) '
        'FROM r513_ext AS ref_0 '
        'ORDER BY ref_0.id LIMIT 3;',
        expect_yaap=False,
        extra_setup=force_bounded,
        workers_list=(1, 2),
    )
    assert_parity(
        'r516_issue189_scale_of_declared_column_stays_yaap',
        'SELECT ref_0.id, pg_catalog.scale(ref_0.d38) '
        'FROM r513_ext AS ref_0 '
        'ORDER BY ref_0.id;',
        expect_yaap=True,
        extra_setup=force_bounded,
        workers_list=(1, 2),
    )

    # #191: Partitioned rank-limit WINDOW under tight memory_limit/soft_limit spills tails cleanly (no 53200)
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
DROP TABLE IF EXISTS r516_c4097, r516_reg CASCADE;
CREATE TABLE r516_c4097 (id int NOT NULL, grp int NOT NULL, val bigint);
INSERT INTO r516_c4097 SELECT g, g % 16, g * 5 FROM generate_series(1, 4097) g;
CREATE TABLE r516_reg (r_regionkey int NOT NULL, r_name text);
INSERT INTO r516_reg VALUES (0,'AFRICA'),(1,'AMERICA'),(2,'ASIA'),(3,'EUROPE'),(4,'MIDDLE EAST');
ANALYZE r516_c4097, r516_reg;
""")
    assert_parity(
        'r516_issue191_window_tight_memory_spill_no_oom',
        'SELECT count(*) FROM r516_c4097 AS ref_0, '
        'LATERAL (SELECT ref_1.r_regionkey FROM r516_reg AS ref_1 '
        '         WHERE ref_1.r_regionkey <> ref_0.id LIMIT 92) AS subq_0;',
        expect_yaap=True,
        extra_setup=(
            force_bounded
            + "SET pg_yaap.memory_limit = '16';\n"
        ),
        workers_list=(1, 4),
    )

    # #195: Partitioned WINDOW under soft_limit=1MB must size partition fanout by soft_limit
    #       to avoid thrash-spilling ~270k tiny tail descriptors and O(N^2) eviction scans.
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
DROP TABLE IF EXISTS r517_win_src, r517_win_j2, r517_win_cust, r517_win_ext CASCADE;
CREATE TABLE r517_win_src (id int NOT NULL);
INSERT INTO r517_win_src SELECT g FROM generate_series(1, 2047) g;
CREATE TABLE r517_win_j2 (k2 int NOT NULL, v2 int NOT NULL);
INSERT INTO r517_win_j2 SELECT (g % 20) + 1, g FROM generate_series(1, 300) g;
CREATE TABLE r517_win_cust (c_custkey int NOT NULL, c_nationkey int);
INSERT INTO r517_win_cust SELECT g, g % 5 FROM generate_series(1, 16) g;
CREATE TABLE r517_win_ext (id int NOT NULL, i2 smallint);
INSERT INTO r517_win_ext SELECT g, g::smallint FROM generate_series(1, 6) g;
ANALYZE r517_win_src, r517_win_j2, r517_win_cust, r517_win_ext;
""")
    assert_parity(
        'r517_issue195_window_soft_limit_no_thrash_hang',
        'SELECT pg_catalog.min(CAST((SELECT i2 FROM r517_win_ext LIMIT 1 OFFSET 11) AS int2)) '
        '       OVER (PARTITION BY subq_0.c0, subq_0.c0, subq_0.c0, subq_0.c0 ORDER BY subq_0.c0) AS c0 '
        'FROM ( '
        '  SELECT ref_1.v2 AS c0 '
        '  FROM r517_win_src AS ref_0 '
        '  INNER JOIN (r517_win_j2 AS ref_1 INNER JOIN r517_win_cust AS ref_2 ON ref_1.k2 = ref_2.c_custkey) ON TRUE '
        '  WHERE ref_2.c_nationkey IS NOT NULL '
        ') AS subq_0 LIMIT 68;',
        expect_yaap=True,
        extra_setup=(
            force_bounded
            + "SET pg_yaap.memory_limit = '16';\n"
            + "SET statement_timeout = '5000';\n"
        ),
        workers_list=(1, 2, 4),
    )

    # #196: LEFT_DELIM_HASH_JOIN (SEMI, !dependent, !null_keys_match, !has_branch_guard)
    #       must push pure-left predicates down to the left input instead of re-evaluating
    #       them per (probe, build) pair inside EvaluateJoinFilter.
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
DROP TABLE IF EXISTS r517_jl, r517_li, r517_ord CASCADE;
CREATE TABLE r517_jl (k int, tag text);
INSERT INTO r517_jl VALUES (1,'a'),(1,'b'),(2,'c'),(3,'d'),(4,NULL),(NULL,'n1'),(NULL,'n2'),(5,'only_left');
CREATE TABLE r517_li (l_returnflag text);
INSERT INTO r517_li SELECT 'A' FROM generate_series(1, 720);
CREATE TABLE r517_ord (o_orderstatus text);
INSERT INTO r517_ord SELECT 'O' FROM generate_series(1, 240);
ANALYZE r517_jl, r517_li, r517_ord;
""")
    assert_parity(
        'r517_issue196_delim_semi_push_left_filter',
        'SELECT subq_0.c5, subq_0.c6 '
        'FROM ( '
        '  SELECT ref_0.grp AS c5, ref_1.tag AS c6 '
        '  FROM r516_c4097 AS ref_0 LEFT JOIN r517_jl AS ref_1 ON TRUE '
        '  WHERE EXISTS (SELECT ref_2.l_returnflag, ref_0.val FROM r517_li AS ref_2 '
        '                WHERE ref_1.tag !~* ref_1.tag LIMIT 168) '
        '  LIMIT 140 '
        ') AS subq_0 '
        'WHERE (SELECT o_orderstatus FROM r517_ord LIMIT 1 OFFSET 5) !~* subq_0.c6 '
        'LIMIT 79;',
        expect_yaap=True,
        extra_setup=(
            force_strict
            + "SET statement_timeout = '5000';\n"
        ),
        workers_list=(1, 2),
    )

    # #203 (run 51813608325): zero-key JOIN_SINGLE must stay single-partition
    #       under parallel workers so it preserves the 1-row batch-broadcast fast
    #       path instead of degrading ~30x via radix routing.
    assert_parity(
        'r518_issue203_zero_key_single_join_parallel_fastpath',
        'SELECT NULL AS c1 '
        'FROM r516_c4097 AS ref_0 '
        'INNER JOIN r516_c4097 AS ref_1 ON ref_1.grp IS NOT NULL '
        'WHERE ref_0.id <= 1000 '
        '  AND CAST(COALESCE('
        '    CASE WHEN TRUE AND ref_0.val IS NOT NULL '
        '         THEN (SELECT o_orderstatus FROM r517_ord LIMIT 1 OFFSET 64) '
        '         ELSE (SELECT l_returnflag FROM r517_li LIMIT 1 OFFSET 1) END, '
        '    CASE WHEN ref_1.grp >= ref_0.val '
        '         THEN (SELECT o_orderstatus FROM r517_ord LIMIT 1 OFFSET 1) '
        '         ELSE NULL::text END) AS text) > (SELECT l_returnflag FROM r517_li LIMIT 1 OFFSET 76);',
        expect_yaap=True,
        extra_setup=(
            force_strict
            + "SET pg_yaap.jit = 'off';\n"
            + "SET pg_yaap.memory_limit = '16';\n"
            + "SET statement_timeout = '8000';\n"
        ),
        workers_list=(1, 2, 4),
    )

    # 515c6f328717 (run 51813608325): partitioned running windows (including
    #       MIN/MAX default RANGE when arg matches an ORDER BY key) must route
    #       through ExecOrder (spill-capable) -> ExecStreamingWindow so oversized
    #       partitions do not fail with window partition exceeds memory_limit.
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
DROP TABLE IF EXISTS r518_win_part CASCADE;
CREATE TABLE r518_win_part (p text, k text, v int);
INSERT INTO r518_win_part VALUES
  ('A', 'c', 3), ('A', 'a', 1), ('A', 'a', 2), ('A', 'b', NULL), ('A', NULL, 9),
  ('N', 'z', 10), ('N', 'm', 20), ('N', 'm', 5), ('N', 'a', 1),
  ('R', 'b', 7), ('R', 'b', 8), ('R', 'd', 4),
  (NULL, 'y', 2), (NULL, 'x', 3), (NULL, NULL, 1);
ANALYZE r518_win_part;
""")
    win_part_q = (
        'SELECT p, k, v, '
        '       min(k) OVER (PARTITION BY p ORDER BY k, p), '
        '       max(k) OVER (PARTITION BY p ORDER BY k, p), '
        '       row_number() OVER (PARTITION BY p ORDER BY k, p, v), '
        '       rank() OVER (PARTITION BY p ORDER BY k, p), '
        '       dense_rank() OVER (PARTITION BY p ORDER BY k, p), '
        '       lag(k, 1, \'-\') OVER (PARTITION BY p ORDER BY k, p, v), '
        '       first_value(k) OVER (PARTITION BY p ORDER BY k, p, v) '
        'FROM r518_win_part ORDER BY p NULLS LAST, k NULLS LAST, v NULLS LAST;'
    )
    exp_win_part = checked_sql(
        setup_prefix(workers=1, enabled=True, extra=force_strict)
        + f'EXPLAIN (COSTS OFF) {win_part_q}'
    )
    if 'STREAMING_WINDOW' not in exp_win_part or 'ORDER -> STREAMING_WINDOW' not in exp_win_part:
        raise AssertionError(
            f'r518_515c6f32_partitioned_streaming_window did not lower to ORDER -> STREAMING_WINDOW:\n{exp_win_part}'
        )
    assert_parity(
        'r518_515c6f32_partitioned_streaming_window_range_minmax',
        win_part_q,
        expect_yaap=True,
        extra_setup=(
            force_strict
            + "SET pg_yaap.memory_limit = '16';\n"
        ),
        workers_list=(1, 2, 4),
    )

    # Post-PR #175 architectural review regressions:
    # (a) Untyped CASE mixing 32-integer-digit NUMERIC(38, 6) and 10-scale NUMERIC(20, 10)
    #     exceeds 38 combined fixed-point digits (42 > 38) and in strict mode promotes
    #     to VARNUMERIC on YAAP without 128-bit overflow or scale truncation.
    assert_parity(
        'r513_post_review_case_32int_plus_10scale_strict_varnumeric_exact',
        'SELECT id, '
        '       CASE WHEN id = 1 '
        '            THEN 12345678901234567890123456789012.123456::numeric(38, 6) '
        '            ELSE 1.1234567899::numeric(20, 10) END AS v '
        'FROM r513_ext ORDER BY id;',
        expect_yaap=True,
        extra_setup=force_strict,
        workers_list=(1, 2),
    )
    # (b) numeric lcm scaled-digit bound: (19 + 18) + (0 + 18) = 55 > 38 must delegate
    #     cleanly in bounded mode instead of overflowing 128-bit at runtime, while
    #     bounded-scale lcm within 38 scaled digits runs on YAAP.
    assert_parity(
        'r513_post_review_lcm_cross_scale_54digits_delegates',
        'SELECT pg_catalog.lcm(1000000000000000000::numeric(19, 0), '
        '                      0.123456789012345679::numeric(18, 18));',
        expect_yaap=False,
        extra_setup=force_bounded,
        workers_list=(1, 2),
    )
    assert_parity(
        'r513_post_review_lcm_bounded_columns_runs_on_yaap',
        'SELECT ref_0.id, pg_catalog.lcm(ref_0.s_acctbal, 10.25::numeric(12, 2)) '
        'FROM r511_sup AS ref_0 ORDER BY ref_0.id LIMIT 5;',
        expect_yaap=True,
        extra_setup=force_bounded,
        workers_list=(1, 2),
    )
    # (c) Derived-table pass-through projection over FILTER -> CROSS_PRODUCT + EXISTS
    assert_parity(
        'r513_post_review_inline_proj_over_filtered_cross_product',
        'SELECT count(*) FROM r511_a AS ref_0 '
        'INNER JOIN ( '
        '  SELECT ref_1.val AS c2, ref_2.status AS c4 '
        '  FROM r511_b AS ref_1 INNER JOIN r511_c AS ref_2 ON TRUE '
        '  WHERE ref_1.val > 0 '
        '    AND EXISTS (SELECT 1 FROM r511_r WHERE ref_2.qty > ref_2.disc LIMIT 5) '
        ') AS subq_0 ON subq_0.c4 ~ ref_0.payload;',
        expect_yaap=True,
        extra_setup=force_spill_strict,
        workers_list=(1, 4),
    )

    # Run 51933480175 (strict VARNUMERIC regressions):
    # (a) VARNUMERIC stat aggregates must use numeric_accum (not numeric_avg_accum).
    assert_parity(
        'r519_strict_varnumeric_stat_aggs',
        'SELECT pg_catalog.variance(s_acctbal), '
        '       pg_catalog.var_pop(s_acctbal), '
        '       pg_catalog.var_samp(s_acctbal), '
        '       pg_catalog.stddev(s_acctbal), '
        '       pg_catalog.stddev_pop(s_acctbal), '
        '       pg_catalog.stddev_samp(s_acctbal) '
        'FROM r511_sup;',
        expect_yaap=True,
        extra_setup=force_strict,
        workers_list=(1, 2),
    )
    # (b) EXPR_SUBLINK returning DECIMAL with unconstrained NUMERIC (-1 typmod)
    #     must propagate DECIMAL to enclosing host calls (no raw int-as-pointer crash)
    #     and comparison kernels.
    assert_parity(
        'r519_strict_scalar_subquery_decimal_in_numrange_and_cmp',
        'SELECT ref_0.id, '
        '       pg_catalog.numrange(ref_0.s_acctbal, (SELECT pg_catalog.max(s_acctbal) FROM r511_sup)), '
        '       (SELECT pg_catalog.max(s_acctbal) FROM r511_sup) <= '
        '       (SELECT pg_catalog.sum(s_acctbal) FROM r511_sup) '
        'FROM r511_sup AS ref_0 ORDER BY ref_0.id LIMIT 5;',
        expect_yaap=True,
        extra_setup=force_strict,
        workers_list=(1, 2),
    )
    # (c) COALESCE combining scalar subquery SUM (DECIMAL) with DECIMAL column
    #     must not hit cross-bank CopySlotActiveRows.
    assert_parity(
        'r519_strict_coalesce_scalar_subquery_sum_decimal',
        'SELECT ref_0.id, '
        '       COALESCE((SELECT pg_catalog.sum(s_acctbal) FROM r511_sup), ref_0.s_acctbal) '
        'FROM r511_sup AS ref_0 ORDER BY ref_0.id LIMIT 5;',
        expect_yaap=True,
        extra_setup=force_strict,
        workers_list=(1, 2),
    )
    # (d) __deferred_nullif with subquery in arg0 must reconcile untyped DECIMAL/VARNUMERIC
    #     before returning placeholder so enclosing host funcs bind matching codecs.
    assert_parity(
        'r519_strict_deferred_nullif_decimal_in_host_func',
        'SELECT ref_0.id, '
        '       pg_catalog.int2('
        '         CAST(CAST(NULLIF('
        '           CAST(COALESCE((SELECT s_acctbal FROM r511_sup ORDER BY id LIMIT 1), '
        '                         (SELECT s_acctbal FROM r511_sup ORDER BY id LIMIT 1)) AS numeric), '
        '           (SELECT s_acctbal FROM r511_sup ORDER BY id LIMIT 1 OFFSET 1)'
        '         ) AS numeric) AS numeric)) '
        'FROM r511_sup AS ref_0 ORDER BY ref_0.id LIMIT 5;',
        expect_yaap=True,
        extra_setup=force_strict,
        workers_list=(1, 2),
    )

    # Run 51974371412 (#225-#228):
    # (#225) Statically-empty sibling with a PG scalar function in projection
    # (current_database()) must still be recognized as non-throwing so
    # EmptyResultPullup kills the sibling dummy-rooted EXISTS gate.
    assert_parity(
        'r5197_issue225_empty_sibling_proj_kills_exists_factorial_gate',
        'SELECT subq_0.c0, subq_0.c1 '
        'FROM (SELECT pg_catalog.current_database() AS c0, id AS c1 '
        '      FROM r511_a WHERE payload IS NOT NULL) AS subq_0, '
        '     LATERAL (SELECT val AS c0 FROM r511_b WHERE FALSE LIMIT 10) AS subq_1 '
        'WHERE EXISTS ('
        '  SELECT 1 FROM r511_a AS ref_1 '
        '  WHERE (SELECT pg_catalog.variance(qty) FROM r511_c) >= '
        '        pg_catalog.factorial(CAST(ref_1.val * 50 AS int8)) '
        '  LIMIT 5'
        ');',
        expect_yaap=True,
        extra_setup=force_strict,
        yaap_extra_setup="SET statement_timeout = '5000ms';\n",
        workers_list=(1, 2),
    )
    # (#226) SingleJoinPlacement must push a safe uncorrelated JOIN_SINGLE +
    # non-throwing filter below an inner LogicalFilter so selective scalar
    # subquery predicates prune before expensive cross-product/factorial filters.
    assert_parity(
        'r5197_issue226_single_join_filter_pushed_below_inner_filter',
        'SELECT subq_1.c0, subq_1.c1 '
        'FROM ('
        '  SELECT a.val AS c0, b.id AS c1 '
        '  FROM r511_a AS a, '
        '       LATERAL (SELECT b0.id, b0.val FROM r511_b AS b0 '
        '                WHERE EXISTS (SELECT 1 FROM r511_r LIMIT 5)) AS b '
        '  WHERE CASE WHEN (SELECT min(id) FROM r511_ext) > b.val AND FALSE '
        '             THEN (SELECT max(s_acctbal) FROM r511_sup) '
        '             ELSE (SELECT s_acctbal FROM r511_sup ORDER BY id LIMIT 1) END '
        '        >= pg_catalog.factorial(CAST(a.val * 50 AS int8)) '
        ') AS subq_1 '
        'WHERE (SELECT k FROM r511_r LIMIT 1 OFFSET 20) > subq_1.c0;',
        expect_yaap=True,
        extra_setup=force_spill_strict,
        yaap_extra_setup="SET statement_timeout = '5000ms';\n",
        workers_list=(1, 4),
    )
    # (#227) Pure-outer branch-guarded uncorrelated JOIN_SINGLE inside COALESCE
    # must use a LIMIT 1 DELIM_SCAN gate instead of multiplying |distinct(L)| x |S|
    # (both for ungrouped-aggregate and multi-row/throwing scalar subqueries).
    assert_parity(
        'r5197_issue227_pure_outer_branch_guard_single_agg_no_blowup',
        'SELECT ref_0.id '
        'FROM r511_b AS ref_0 '
        'WHERE EXISTS ('
        '  SELECT 1 FROM r511_a AS ref_1 '
        '  WHERE (SELECT status = \'F\' FROM r511_c ORDER BY id LIMIT 1) '
        '        < COALESCE(CASE WHEN FALSE AND (ref_1.val = ref_0.id) '
        '                        THEN TRUE ELSE NULL::boolean END, '
        '                   (SELECT pg_catalog.bool_and(id > 0) FROM r511_c))'
        ') ORDER BY ref_0.id LIMIT 10;',
        expect_yaap=True,
        extra_setup=force_spill_strict,
        workers_list=(1, 4),
    )
    assert_parity(
        'r5197_issue227_pure_outer_branch_guard_single_short_circuits_dead_error',
        'SELECT ref_0.id '
        'FROM r511_b AS ref_0 '
        'WHERE EXISTS ('
        '  SELECT 1 FROM r511_a AS ref_1 '
        '  WHERE COALESCE(ref_1.val = ref_0.id OR TRUE, '
        '                 (SELECT (1 / 0) = 1 FROM r511_c))'
        ') ORDER BY ref_0.id LIMIT 5;',
        expect_yaap=True,
        extra_setup=force_spill_strict,
        workers_list=(1, 4),
    )
    assert_error(
        'r5197_issue227_pure_outer_branch_guard_single_multi_row_raises_21000',
        'SELECT NULL AS c7 '
        'FROM r511_b AS ref_0 '
        'WHERE EXISTS ('
        '  SELECT 1 FROM r511_a AS ref_1 '
        '  WHERE COALESCE(ref_1.val = ref_0.id OR NULL, '
        '                 (SELECT id > 0 FROM r511_c))'
        ');',
        'more than one row returned by a subquery used as an expression',
        expect_yaap=True,
        extra_setup=force_spill_strict,
        workers_list=(1, 4),
    )
    # (#228) SemiJoinSimplification must run for JOIN_MARK (shape.has_mark_join),
    # eliminate redundant RIGHT JOIN, cap unused arm with LIMIT 1, and convert
    # inner delim-key join to JOIN_SEMI to prevent OOM / Cartesian explosion.
    assert_error(
        'r5197_issue228_mark_join_exists_semi_simplification_no_oom',
        'SELECT pg_catalog.timestamp('
        '  CAST((SELECT ts FROM r511_ext ORDER BY id LIMIT 1 OFFSET 2) AS timestamp), '
        '  CAST(a.id AS int4)) '
        'FROM r511_a AS a INNER JOIN r511_r AS r ON (a.id IS NOT NULL) '
        'WHERE (r.k IS NULL) OR (CASE WHEN EXISTS ('
        '  SELECT subq_0.c0, a.id, s1.k, ref_1.id '
        '  FROM r511_r AS s1 RIGHT JOIN r511_a AS ref_1 ON (s1.k = ref_1.id), '
        '       LATERAL (SELECT ref_1.id AS c0 FROM r511_c AS ref_2 '
        '                WHERE ((SELECT ts FROM r511_ext ORDER BY id LIMIT 1 OFFSET 1) <> TIMESTAMP \'2025-01-01\') '
        '                   OR (a.id IS NOT NULL)) AS subq_0 '
        '  WHERE TRUE LIMIT 20'
        ') THEN a.val ELSE a.val END IS NOT NULL);',
        'precision must be between 0 and 6',
        expect_yaap=True,
        extra_setup=force_spill_strict,
        workers_list=(1, 2),
    )


def test_rq_datafusion_pk_fd_and_exists_join():
    """Regressions from Release Qualification run 52097436450 (DataFusion SLT)."""
    checked_sql(
        f'SET search_path TO {SCHEMA}, public;\n'
        'CREATE TABLE rq_df_pk (x INT PRIMARY KEY, y INT);\n'
        'INSERT INTO rq_df_pk VALUES (1, 10), (2, 20);\n'
        'CREATE TABLE rq_df_left (k INT);\n'
        'INSERT INTO rq_df_left VALUES (1), (3), (4);\n'
        'CREATE TABLE rq_df_right_pk (a INT PRIMARY KEY, b INT);\n'
        'INSERT INTO rq_df_right_pk VALUES (1, 10), (2, 20);\n'
        'CREATE TABLE rq_df_cpk (ts INT, sn INT, amount INT, PRIMARY KEY (ts, sn));\n'
        'INSERT INTO rq_df_cpk VALUES (1, 1, 10), (2, 2, 20), (3, 3, 30);\n'
        'CREATE TABLE rq_df_t1 (a INT);\n'
        'INSERT INTO rq_df_t1 VALUES (1), (2);\n'
        'CREATE TABLE rq_df_t2 (a INT);\n'
        'INSERT INTO rq_df_t2 VALUES (1), (2);\n'
        'CREATE TABLE rq_df_t3 (a INT);\n'
        'INSERT INTO rq_df_t3 VALUES (1);\n'
        'CREATE TABLE rq_df_u1 (t1_id INT, t1_name TEXT, t1_int INT);\n'
        "INSERT INTO rq_df_u1 VALUES (11,'a',1),(22,'b',2),(33,'c',3),(44,'d',4);\n"
        'CREATE TABLE rq_df_u2 (t2_id INT, t2_name TEXT, t2_int INT);\n'
        "INSERT INTO rq_df_u2 VALUES (11,'z',3),(22,'y',1),(44,'x',3),(55,'w',3);\n"
        'CREATE TABLE rq_df_u3 (t3_id INT PRIMARY KEY, t3_name TEXT, t3_int INT);\n'
        "INSERT INTO rq_df_u3 VALUES (11,'e',3),(22,'f',1),(44,'g',3),(55,'h',3);\n"
    )
    assert_parity(
        'rq_df_pk_fd_single',
        'SELECT x, y FROM rq_df_pk GROUP BY x ORDER BY x;',
        expect_yaap=True,
    )
    assert_parity(
        'rq_df_pk_fd_left_join',
        'SELECT p.a, p.b FROM rq_df_left l LEFT JOIN rq_df_right_pk p ON l.k = p.a '
        'GROUP BY p.a ORDER BY p.a;',
        expect_yaap=True,
    )
    assert_parity(
        'rq_df_pk_fd_expr',
        'SELECT s.x, 2 * s.y, 2 * s.x FROM rq_df_pk AS s GROUP BY s.x ORDER BY s.x;',
        expect_yaap=True,
    )
    assert_parity(
        'rq_df_pk_fd_composite_join',
        'SELECT r.sn, SUM(l.amount), r.amount '
        'FROM rq_df_cpk AS l JOIN rq_df_cpk AS r ON l.sn >= r.sn '
        'GROUP BY r.ts, r.sn ORDER BY r.sn;',
        expect_yaap=True,
    )
    assert_parity(
        'rq_df_exists_join_outer_on_rhs',
        'SELECT a FROM rq_df_t1 '
        'WHERE EXISTS (SELECT 1 FROM rq_df_t2 JOIN rq_df_t3 ON rq_df_t2.a = rq_df_t3.a AND rq_df_t3.a = rq_df_t1.a) '
        'ORDER BY a;',
        expect_yaap=True,
    )
    assert_parity(
        'rq_df_exists_join_outer_on_lhs',
        'SELECT a FROM rq_df_t1 '
        'WHERE EXISTS (SELECT 1 FROM rq_df_t2 JOIN rq_df_t3 ON rq_df_t2.a = rq_df_t3.a AND rq_df_t2.a = rq_df_t1.a) '
        'ORDER BY a;',
        expect_yaap=True,
    )
    assert_parity(
        'rq_df_exists_join_limit1',
        'SELECT t1_id FROM rq_df_u1 '
        'WHERE EXISTS (SELECT 1 FROM (SELECT * FROM rq_df_u2 WHERE t2_id = t1_id) a '
        'JOIN (SELECT * FROM rq_df_u3 ORDER BY t3_id LIMIT 1) b ON a.t2_int = b.t3_int) '
        'ORDER BY t1_id;',
        expect_yaap=True,
    )
    assert_parity(
        'rq_df_exists_join_limit1_offset1',
        'SELECT t1_id FROM rq_df_u1 '
        'WHERE EXISTS (SELECT 1 FROM (SELECT * FROM rq_df_u2 WHERE t2_id = t1_id) a '
        'JOIN (SELECT * FROM rq_df_u3 ORDER BY t3_id LIMIT 1 OFFSET 1) b ON a.t2_int = b.t3_int) '
        'ORDER BY t1_id;',
        expect_yaap=True,
    )


def test_optimizer_audit_reviews_1_and_2():
    """Differential regressions for Optimizer Deep Code Audit Reviews #1 & #2 (NEW-01..NEW-09, O1..O7)."""
    checked_sql(
        f'SET search_path TO {SCHEMA}, public;\n'
        'DROP TABLE IF EXISTS opt_a, opt_b, opt_c, opt_d, opt_empty, opt_char, opt_txt CASCADE;\n'
        'CREATE TABLE opt_a (id INT, k INT, v INT, denom INT);\n'
        'INSERT INTO opt_a VALUES (1, 10, 5, 2), (2, 20, 7, 0), (3, NULL, 9, 5), (4, 40, 11, 4);\n'
        'CREATE TABLE opt_b (id INT, k INT, v INT);\n'
        'INSERT INTO opt_b VALUES (1, 10, 15), (4, 40, 9), (5, NULL, 30);\n'
        'CREATE TABLE opt_c (id INT, k INT, v INT, lim INT);\n'
        'INSERT INTO opt_c VALUES (1, 10, 20, 10), (2, 20, 99, 10), (4, 40, 20, 10);\n'
        'CREATE TABLE opt_d (id INT, k INT, v INT);\n'
        'INSERT INTO opt_d VALUES (1, 10, 100), (2, 10, 200), (3, 40, 50), (4, 40, NULL), (5, NULL, 300);\n'
        'CREATE TABLE opt_empty (x INT);\n'
        'CREATE TABLE opt_char (id INT, ch CHAR(4), v INT);\n'
        "INSERT INTO opt_char VALUES (1, 'ab', 10), (2, 'ab  ', 20), (3, 'cd', 30);\n"
        'CREATE TABLE opt_txt (id INT, tx TEXT);\n'
        "INSERT INTO opt_txt VALUES (1, 'ab'), (2, 'ab  '), (3, 'ef');\n"
        'ANALYZE opt_a, opt_b, opt_c, opt_d, opt_empty, opt_char, opt_txt;\n'
    )

    # 1. NEW-01 & O6: Recursive CTE where BOTH non-recursive (numeric(6,2)) and recursive
    #    (numeric(12,4)) branches coerce to unconstrained numeric (exercising coerce_outputs
    #    on both branches simultaneously without TableIndex collision), plus shadowed WITH
    #    CTE scope depth (`ctelevelsup` parity inside recursive branches).
    assert_parity(
        'opt_audit_new01_recursive_cte_dual_branch_coercion',
        'WITH RECURSIVE r(n, acc) AS ('
        '  SELECT 1, 1.50::numeric '
        '  UNION ALL '
        '  SELECT n + 1, (acc + 2.2500)::numeric(12, 4) FROM r WHERE n < 5'
        ') SELECT n, round(acc, 2) FROM r ORDER BY n;',
        expect_yaap=True,
        test_jit_modes=True,
        workers_list=(1, 2),
    )
    assert_parity(
        'opt_audit_o6_recursive_cte_shadowed_with_scope',
        'WITH x AS (SELECT 100 AS base_v) '
        'SELECT * FROM ('
        '  WITH RECURSIVE x_shadow AS (SELECT 1 AS dummy), '
        '       rec(step, val) AS ('
        '         SELECT 1, (SELECT base_v FROM x) '
        '         UNION ALL '
        '         SELECT step + 1, val + (SELECT base_v FROM x) FROM rec WHERE step < 3'
        '       ) '
        '  SELECT step, val FROM rec'
        ') sub ORDER BY step;',
        expect_yaap=True,
        workers_list=(1, 2),
    )

    # 2. NEW-02 / OPT-03: 3-table join with both binary equalities (a.id = b.id, a.id = c.id)
    #    and a 3-table hyperedge predicate (a.v + b.v = c.v).
    assert_parity(
        'opt_audit_new02_three_table_hyperedge_join_predicate',
        'SELECT a.id, a.v, b.v, c.v '
        'FROM opt_a a '
        'JOIN opt_b b ON a.id = b.id '
        'JOIN opt_c c ON a.id = c.id AND a.v + b.v = c.v '
        'ORDER BY a.id;',
        expect_yaap=True,
        test_jit_modes=True,
        workers_list=(1, 4),
    )

    # 3. NEW-03: CorrelatedAggregateReuse & JOIN_MARK (null_aware_mark + convert_mark_to_semi = false)
    #    on INNER-joined outer tables (opt_a JOIN opt_d ON d.k = a.k).
    assert_parity(
        'opt_audit_new03_corr_agg_reuse_single_and_projected_exists_mark',
        'SELECT a.id, d.id, '
        '       (SELECT MAX(x.v) FROM opt_d x WHERE x.k = a.k) AS max_v, '
        '       EXISTS (SELECT MAX(x.v) FROM opt_d x WHERE x.k = a.k GROUP BY x.k) AS ex_res '
        'FROM opt_a a JOIN opt_d d ON d.k = a.k '
        'ORDER BY a.id, d.id;',
        expect_yaap=True,
        workers_list=(1, 4),
    )
    assert_parity(
        'opt_audit_new03_corr_agg_where_in_max_yaap',
        'SELECT a.id, d.id, d.v '
        'FROM opt_a a JOIN opt_d d ON d.k = a.k '
        'WHERE d.v IN (SELECT MAX(x.v) FROM opt_d x WHERE x.k = a.k GROUP BY x.k) '
        'ORDER BY a.id, d.id;',
        expect_yaap=True,
        workers_list=(1, 4),
    )
    assert_parity(
        'opt_audit_new03_corr_agg_in_max_3vl_parity',
        'SELECT a.id, d.id, '
        '       (d.v IN (SELECT MAX(x.v) FROM opt_d x WHERE x.k = a.k GROUP BY x.k)) AS in_res, '
        '       (d.v NOT IN (SELECT MAX(x.v) FROM opt_d x WHERE x.k = a.k GROUP BY x.k)) AS not_in_res '
        'FROM opt_a a JOIN opt_d d ON d.k = a.k '
        'ORDER BY a.id, d.id;',
        expect_yaap=None,
        workers_list=(1, 2),
    )

    # 4. NEW-04: Correlated scalar aggregate & DISTINCT subquery with CHAR(4) = TEXT
    #    trailing-space keys ('ab' vs 'ab  ' must distinguish trailing spaces on TEXT!).
    assert_parity(
        'opt_audit_new04_corr_scalar_agg_bpchar_vs_text_trailing_spaces',
        'SELECT t.id, t.tx, '
        '       (SELECT SUM(c.v) FROM opt_char c WHERE c.ch::text = t.tx) AS s_as_text, '
        '       (SELECT SUM(c.v) FROM opt_char c WHERE c.ch = t.tx) AS s_as_bpchar, '
        '       EXISTS (SELECT DISTINCT c.ch FROM opt_char c WHERE c.ch::text = t.tx) AS ex_text '
        'FROM opt_txt t ORDER BY t.id;',
        expect_yaap=True,
        workers_list=(1, 2),
    )

    # 5. NEW-05: Outer WHERE filter filters out row where correlated scalar aggregate
    #    projection would divide by zero, AND vice-versa when outer WHERE throws.
    assert_parity(
        'opt_audit_new05_corr_scalar_agg_throwing_proj_guarded_by_outer',
        'SELECT a.id, '
        '       (SELECT 1000 / (SUM(d.v) - 50) FROM opt_d d WHERE d.k = a.k) AS ratio '
        'FROM opt_a a WHERE a.k = 10 ORDER BY a.id;',
        expect_yaap=True,
        workers_list=(1, 2),
    )

    # 6. NEW-06: PREPARE runtime-parameter CASE guard ($1 = 1) with 0 column bindings
    #    protecting an uncorrelated throwing scalar subquery (10 / COUNT(*) over empty table).
    prep_case_sql = (
        'PREPARE p_opt_new06(int) AS '
        'SELECT a.id, '
        '       CASE WHEN $1 = 1 THEN (SELECT (10 / COUNT(*))::bigint FROM opt_empty) ELSE 42::bigint END AS res '
        'FROM opt_a a WHERE a.id <= 2 ORDER BY a.id;\n'
        'EXECUTE p_opt_new06(0);\n'
        'DEALLOCATE p_opt_new06;\n'
    )
    pg_prep = checked_sql(setup_prefix(workers=1, enabled=False) + prep_case_sql)
    for w in (1, 2):
        yaap_prep = checked_sql(setup_prefix(workers=w, enabled=True) + prep_case_sql)
        if yaap_prep != pg_prep:
            raise AssertionError(
                f'opt_audit_new06_param_case_guard (w={w}) mismatch:\nPG:\n{pg_prep}\nYAAP:\n{yaap_prep}'
            )
    print('[PASS] opt_audit_new06_param_case_guard_short_circuits', flush=True)

    prep_case_throw_sql = (
        'PREPARE p_opt_new06_err(int) AS '
        'SELECT a.id, '
        '       CASE WHEN $1 = 1 THEN (SELECT (10 / COUNT(*))::bigint FROM opt_empty) ELSE 42::bigint END AS res '
        'FROM opt_a a WHERE a.id <= 2 ORDER BY a.id;\n'
        'EXECUTE p_opt_new06_err(1);\n'
    )
    for w in (1, 2):
        res = run_sql(setup_prefix(workers=w, enabled=True) + prep_case_throw_sql)
        if res.returncode == 0 or 'division by zero' not in res.stderr.lower():
            raise AssertionError(f'opt_audit_new06_param_case_guard_taken (w={w}) did not raise div-by-zero:\n{res.stderr}')
    print('[PASS] opt_audit_new06_param_case_guard_taken_raises_div_by_zero', flush=True)

    # 7. NEW-07 / O1: LEFT JOIN + filter with throwing INNER JOIN predicate (`100 / sub.denom > c.lim`),
    #    both with an OFFSET 0 subquery fence (where c contains id=2 and sub filters out id=2) and
    #    pulled-up equi-join where hash equality `sub.id = c.id` filters non-matching denom=0 rows.
    assert_parity(
        'opt_audit_new07_o1_left_join_offset0_fence_guards_throwing_inner_join_cond',
        'SELECT sub.id, c.lim '
        'FROM ('
        '  SELECT a.id, a.denom '
        '  FROM opt_a a LEFT JOIN opt_b b ON a.id = b.id '
        '  WHERE b.id IS NOT NULL '
        '  OFFSET 0'
        ') sub '
        'INNER JOIN opt_c c ON sub.id = c.id AND (100 / sub.denom) > c.lim '
        'ORDER BY sub.id;',
        expect_yaap=True,
        workers_list=(1, 4),
    )
    assert_parity(
        'opt_audit_new07_o1_pulled_up_left_join_equi_hash_before_throwing_residual',
        'SELECT a.id, b.v, c.lim '
        'FROM opt_a a '
        'LEFT JOIN opt_b b ON a.id = b.id '
        'INNER JOIN (SELECT * FROM opt_c WHERE id <> 2) c '
        '  ON a.id = c.id AND (100 / a.denom) > c.lim '
        'ORDER BY a.id;',
        expect_yaap=True,
        workers_list=(1, 4),
    )

    # 8. O2 / O3: Correlated EXISTS with CROSS JOIN / INNER JOIN where left arm has liftable
    #    equality (b.k = a.k) and right arm has non-equality correlation under GROUP BY / LIMIT / DISTINCT
    #    that fails PushDownCorrelatedNode and falls back to FlattenDependentJoinWithDelimGet
    #    (plus correlated FULL JOIN / plain DISTINCT cleanly delegating without dropping predicates).
    assert_parity(
        'opt_audit_o2_o3_decorrelate_partial_pushdown_rollback_comma_cross_groupby_delim_get',
        'SELECT a.id '
        'FROM opt_a a '
        'WHERE EXISTS ('
        '  SELECT 1 '
        '  FROM (SELECT * FROM opt_b b WHERE b.k = a.k) l, '
        '       (SELECT c.k FROM opt_c c WHERE c.v > a.v * 2 GROUP BY c.k) r'
        ') ORDER BY a.id;',
        expect_yaap=True,
        workers_list=(1, 4),
    )
    assert_parity(
        'opt_audit_o2_o3_decorrelate_partial_pushdown_rollback_groupby_delim_get',
        'SELECT a.id '
        'FROM opt_a a '
        'WHERE EXISTS ('
        '  SELECT 1 '
        '  FROM (SELECT * FROM opt_b b WHERE b.k = a.k) l '
        '  CROSS JOIN (SELECT c.k FROM opt_c c WHERE c.v > a.v * 2 GROUP BY c.k) r'
        ') ORDER BY a.id;',
        expect_yaap=True,
        workers_list=(1, 4),
    )
    assert_parity(
        'opt_audit_o2_o3_decorrelate_partial_pushdown_rollback_distinct_on_delim_get',
        'SELECT a.id '
        'FROM opt_a a '
        'WHERE EXISTS ('
        '  SELECT 1 '
        '  FROM (SELECT * FROM opt_b b WHERE b.k = a.k) l '
        '  CROSS JOIN (SELECT DISTINCT c.k FROM opt_c c WHERE c.v > a.v * 2) r'
        ') ORDER BY a.id;',
        expect_yaap=None,
        workers_list=(1, 2),
    )
    assert_parity(
        'opt_audit_o2_o3_decorrelate_partial_pushdown_rollback_join_limit_delim_get',
        'SELECT a.id '
        'FROM opt_a a '
        'WHERE EXISTS ('
        '  SELECT 1 '
        '  FROM (SELECT * FROM opt_b b WHERE b.k = a.k) l '
        '  INNER JOIN (SELECT c.k FROM opt_c c WHERE c.v > a.v * 2 ORDER BY c.id LIMIT 1) r '
        '    ON l.k = r.k'
        ') ORDER BY a.id;',
        expect_yaap=True,
        workers_list=(1, 4),
    )
    assert_parity(
        'opt_audit_o2_o3_decorrelate_partial_pushdown_full_join_clean_fallback',
        'SELECT a.id '
        'FROM opt_a a '
        'WHERE EXISTS ('
        '  SELECT 1 '
        '  FROM (SELECT * FROM opt_b b WHERE b.k = a.k) l '
        '  CROSS JOIN ('
        '    SELECT COALESCE(c_sub.v, d.v) AS cv '
        '    FROM (SELECT * FROM opt_c c WHERE c.v > a.v * 2) c_sub '
        '    FULL JOIN opt_d d ON c_sub.id = d.id '
        '    WHERE COALESCE(c_sub.v, d.v) > 25'
        '  ) r'
        ') ORDER BY a.id;',
        expect_yaap=False,
        workers_list=(1, 2),
    )

    # 9. PR #272 Self-Review Follow-Ups:
    #    (a) Recursive CTE exact 4-decimal scale retention (`2.2501::numeric(12, 4)` without
    #        `round(acc, 2)` masking), scale > 6 Bank-128 promotion (`numeric(10, 8)`), and
    #        non-convergent unconstrained `acc * 1.5` fallback without silent rounding.
    assert_parity(
        'opt_audit_pr272_rec_cte_exact_4dec_scale_retention',
        'WITH RECURSIVE r(n, acc) AS ('
        '  SELECT 1, 1.50::numeric '
        '  UNION ALL '
        '  SELECT n + 1, (acc + 2.2501)::numeric(12, 4) FROM r WHERE n < 5'
        ') SELECT n, round(acc, 4) FROM r ORDER BY n;',
        expect_yaap=True,
        test_jit_modes=True,
        workers_list=(1, 2),
    )
    assert_parity(
        'opt_audit_pr272_rec_cte_exact_4dec_uncast_add',
        'WITH RECURSIVE r(n, acc) AS ('
        '  SELECT 1, 1.5000::numeric '
        '  UNION ALL '
        '  SELECT n + 1, acc + 2.2501 FROM r WHERE n < 5'
        ') SELECT n, acc FROM r ORDER BY n;',
        expect_yaap=True,
        workers_list=(1, 2),
    )
    assert_parity(
        'opt_audit_pr272_rec_cte_scale_gt6_bank128',
        'WITH RECURSIVE r(n, acc) AS ('
        '  SELECT 1, 1.12345678::numeric '
        '  UNION ALL '
        '  SELECT n + 1, (acc + 0.00000001)::numeric(12, 8) FROM r WHERE n < 5'
        ') SELECT n, acc FROM r ORDER BY n;',
        expect_yaap=True,
        workers_list=(1, 2),
    )
    assert_parity(
        'opt_audit_pr272_rec_cte_growing_scale_mul_exact_parity',
        'WITH RECURSIVE r(n, acc) AS ('
        '  SELECT 1, 1.5::numeric '
        '  UNION ALL '
        '  SELECT n + 1, acc * 1.5 FROM r WHERE n < 8'
        ') SELECT n, acc FROM r ORDER BY n;',
        expect_yaap=False,
        workers_list=(1, 2),
    )

    #    (b) Dead-branch runtime-parameter CASE guard ($1 = 0) over UNION ALL of two
    #        ungrouped aggregates and over WINDOW(LEAD(1, -1)) above ungrouped aggregate:
    #        must NOT throw cardinality_violation or negative-lead-offset error on dead branch!
    prep_union_agg_sql = (
        'PREPARE p_opt_pr272_union(int) AS '
        'SELECT a.id, '
        '       CASE WHEN $1 = 1 THEN ('
        '         SELECT COUNT(*) FROM opt_empty UNION ALL SELECT COUNT(*) FROM opt_empty'
        '       ) ELSE 42::bigint END AS res '
        'FROM opt_a a WHERE a.id <= 2 ORDER BY a.id;\n'
        'EXECUTE p_opt_pr272_union(0);\n'
        'DEALLOCATE p_opt_pr272_union;\n'
    )
    pg_union_out = checked_sql(setup_prefix(workers=1, enabled=False) + prep_union_agg_sql)
    for w in (1, 2):
        yaap_union_out = checked_sql(setup_prefix(workers=w, enabled=True) + prep_union_agg_sql)
        if yaap_union_out != pg_union_out:
            raise AssertionError(
                f'opt_audit_pr272_dead_branch_union_ungrouped_agg (w={w}) mismatch:\n'
                f'PG:\n{pg_union_out}\nYAAP:\n{yaap_union_out}'
            )
    print('[PASS] opt_audit_pr272_dead_branch_union_ungrouped_agg', flush=True)

    prep_win_agg_sql = (
        'PREPARE p_opt_pr272_win(int) AS '
        'SELECT a.id, '
        '       CASE WHEN $1 = 1 THEN ('
        '         SELECT LEAD(1, -1) OVER () FROM (SELECT COUNT(*) AS c FROM opt_empty) s'
        '       ) ELSE 42 END AS res '
        'FROM opt_a a WHERE a.id <= 2 ORDER BY a.id;\n'
        'EXECUTE p_opt_pr272_win(0);\n'
        'DEALLOCATE p_opt_pr272_win;\n'
    )
    pg_win_out = checked_sql(setup_prefix(workers=1, enabled=False) + prep_win_agg_sql)
    for w in (1, 2):
        yaap_win_out = checked_sql(setup_prefix(workers=w, enabled=True) + prep_win_agg_sql)
        if yaap_win_out != pg_win_out:
            raise AssertionError(
                f'opt_audit_pr272_dead_branch_window_over_ungrouped_agg (w={w}) mismatch:\n'
                f'PG:\n{pg_win_out}\nYAAP:\n{yaap_win_out}'
            )
    print('[PASS] opt_audit_pr272_dead_branch_window_over_ungrouped_agg', flush=True)

    #    (c) PushInnerJoinsBelowLeftJoins pushes selective INNER JOIN C below LEFT JOIN
    #        even when LEFT JOIN ON contains checked division (matching DuckDB and default
    #        PostgreSQL join_collapse_limit).
    checked_sql(
        f'SET search_path TO {SCHEMA}, public;\n'
        'DROP TABLE IF EXISTS opt_b_match2, opt_c_one CASCADE;\n'
        'CREATE TABLE opt_b_match2 (id INT, v INT);\n'
        'INSERT INTO opt_b_match2 VALUES (1, 15), (2, 10);\n'
        'CREATE TABLE opt_c_one (id INT);\n'
        'INSERT INTO opt_c_one VALUES (1);\n'
        'ANALYZE opt_b_match2, opt_c_one;\n'
    )
    lj_throw_q = (
        'SELECT a.id '
        'FROM opt_a a '
        'LEFT JOIN opt_b_match2 b ON a.id = b.id AND (100 / a.denom) > 0 '
        'INNER JOIN opt_c_one c ON a.id = c.id;'
    )
    assert_parity(
        'opt_audit_pr272_reverse_lj_pushed_like_duckdb_and_default_pg',
        lj_throw_q,
        expect_yaap=True,
        workers_list=(1, 2),
    )


def test_optimizer_verification_and_disabled_passes():
    """Verify pg_yaap.verify_optimizer, pg_yaap.disabled_optimizers, and differential parity."""
    # 1. GUC validation: valid toggles and rejection of unknown pass names.
    guc_ok = checked_sql(
        setup_prefix(workers=1, enabled=True)
        + "SET pg_yaap.verify_optimizer = on;\n"
        + "SHOW pg_yaap.verify_optimizer;\n"
        + "SET pg_yaap.disabled_optimizers = 'cse, join_order';\n"
        + "SHOW pg_yaap.disabled_optimizers;\n"
        + "SET pg_yaap.disabled_optimizers = 'all';\n"
        + "SET pg_yaap.disabled_optimizers = 'none';\n"
        + "SET pg_yaap.disabled_optimizers = '';\n"
    )
    if 'on' not in guc_ok or 'cse, join_order' not in guc_ok:
        raise AssertionError(f'Unexpected GUC SHOW output:\n{guc_ok}')

    bad_guc = run_sql(
        setup_prefix(workers=1, enabled=True)
        + "SET pg_yaap.disabled_optimizers = 'filter_pushdown, no_such_pass';\n"
    )
    if bad_guc.returncode == 0 or 'no_such_pass' not in bad_guc.stderr:
        raise AssertionError(
            f'Expected invalid disabled_optimizers error mentioning no_such_pass, got:\n{bad_guc.stderr}'
        )
    print('[PASS] opt_verify_guc_validation', flush=True)

    # 2. Setup tables for differential & EXPLAIN checks.
    checked_sql(
        f'SET search_path TO {SCHEMA}, public;\n'
        'DROP TABLE IF EXISTS opt_ver_t1, opt_ver_t2, opt_ver_t3 CASCADE;\n'
        'CREATE TABLE opt_ver_t1 (id INT, grp INT, val INT, tag TEXT);\n'
        'CREATE TABLE opt_ver_t2 (id INT, t1_id INT, score INT);\n'
        'CREATE TABLE opt_ver_t3 (id INT, grp INT, flag BOOL);\n'
        'INSERT INTO opt_ver_t1 '
        'SELECT g, g % 7, (g * 13) % 97, CASE WHEN g % 5 = 0 THEN NULL ELSE \'k\' || (g % 4) END '
        'FROM generate_series(1, 200) g;\n'
        'INSERT INTO opt_ver_t2 '
        'SELECT g, (g % 200) + 1, (g * 7) % 50 '
        'FROM generate_series(1, 300) g;\n'
        'INSERT INTO opt_ver_t3 VALUES '
        '(1, 0, true), (2, 1, false), (3, 2, true), (4, 3, true), (5, 4, NULL), (6, 5, false);\n'
        'ANALYZE opt_ver_t1, opt_ver_t2, opt_ver_t3;\n'
    )

    # 3. EXPLAIN proof that disabled_optimizers actually alters optimization & invalidates plan cache.
    push_q = (
        'SELECT t1.id, t2.score '
        'FROM opt_ver_t1 t1 '
        'INNER JOIN opt_ver_t2 t2 ON t1.id = t2.t1_id '
        'WHERE t1.val > 30 AND t2.score > 20;'
    )
    exp_full = checked_sql(
        setup_prefix(workers=1, enabled=True, extra='SET pg_yaap.verify_optimizer = on;\n')
        + 'EXPLAIN ' + push_q
    )
    exp_no_fp = checked_sql(
        setup_prefix(
            workers=1,
            enabled=True,
            extra="SET pg_yaap.verify_optimizer = on;\nSET pg_yaap.disabled_optimizers = 'filter_pushdown';\n",
        )
        + 'EXPLAIN ' + push_q
    )
    exp_all_off = checked_sql(
        setup_prefix(
            workers=1,
            enabled=True,
            extra="SET pg_yaap.verify_optimizer = on;\nSET pg_yaap.disabled_optimizers = 'all';\n",
        )
        + 'EXPLAIN ' + push_q
    )
    if 'YAAP' not in exp_full or 'YAAP' not in exp_no_fp or 'YAAP' not in exp_all_off:
        raise AssertionError(
            f'Expected YAAP plan for all modes:\nFULL:\n{exp_full}\nNO_FP:\n{exp_no_fp}\nOFF:\n{exp_all_off}'
        )
    if exp_full == exp_no_fp or exp_full == exp_all_off:
        raise AssertionError(
            f'Expected EXPLAIN to differ when filter_pushdown/all is disabled:\nFULL:\n{exp_full}\nNO_FP:\n{exp_no_fp}\nOFF:\n{exp_all_off}'
        )
    print('[PASS] opt_verify_explain_pass_disable_effect', flush=True)

    # 4. DuckDB UnoptimizedStatementVerifier-style 3-way differential parity:
    #    PG vs YAAP(full + verify) vs YAAP(disabled_optimizers='all' + verify)
    #    vs targeted single-pass disables.
    diff_queries = [
        (
            'multi_join_left_filter',
            'SELECT t1.id, t1.grp, COALESCE(t2.score, -1) AS sc, t3.flag '
            'FROM opt_ver_t1 t1 '
            'LEFT JOIN opt_ver_t2 t2 ON t1.id = t2.t1_id AND t2.score > 20 '
            'INNER JOIN opt_ver_t3 t3 ON t1.grp = t3.grp '
            'WHERE t1.val > 30 AND (t3.flag IS TRUE OR t1.tag IS NULL) '
            'ORDER BY t1.id, sc NULLS LAST LIMIT 40;',
        ),
        (
            'correlated_exists_and_scalar_agg',
            'SELECT t1.id, t1.grp, '
            '       (SELECT COUNT(*) FROM opt_ver_t2 t2 WHERE t2.t1_id = t1.id AND t2.score > 10) AS cnt '
            'FROM opt_ver_t1 t1 '
            'WHERE EXISTS (SELECT 1 FROM opt_ver_t3 t3 WHERE t3.grp = t1.grp AND t3.flag IS TRUE) '
            '  AND t1.id <= 50 '
            'ORDER BY t1.id;',
        ),
        (
            'cte_and_repeated_subplan',
            'WITH agg AS ('
            '  SELECT grp, SUM(val) AS total_v, COUNT(*) AS n FROM opt_ver_t1 GROUP BY grp'
            ') '
            'SELECT a.grp, a.total_v, b.n '
            'FROM agg a INNER JOIN agg b ON a.grp = b.grp '
            'WHERE a.total_v > 100 '
            'ORDER BY a.grp;',
        ),
        (
            'window_rank_pushdown',
            'SELECT id, grp, val, rn FROM ('
            '  SELECT id, grp, val, '
            '         ROW_NUMBER() OVER (PARTITION BY grp ORDER BY val DESC, id ASC) AS rn '
            '  FROM opt_ver_t1'
            ') s '
            'WHERE rn <= 2 '
            'ORDER BY grp, rn, id;',
        ),
        (
            'groupby_having_distinct',
            'SELECT DISTINCT t1.grp, COUNT(*) AS cnt, SUM(t1.val) AS s '
            'FROM opt_ver_t1 t1 '
            'GROUP BY t1.grp '
            'HAVING COUNT(*) > 5 AND SUM(t1.val) > 500 '
            'ORDER BY t1.grp;',
        ),
        (
            'setop_union_intersect',
            '(SELECT grp FROM opt_ver_t1 WHERE val > 60 '
            ' INTERSECT '
            ' SELECT grp FROM opt_ver_t3 WHERE flag IS TRUE) '
            'UNION ALL '
            'SELECT grp FROM opt_ver_t3 WHERE flag IS NULL '
            'ORDER BY grp;',
        ),
    ]

    modes = [
        ('full', ''),
        ('all_disabled', "SET pg_yaap.disabled_optimizers = 'all';\n"),
        ('no_join_order', "SET pg_yaap.disabled_optimizers = 'join_order';\n"),
        ('no_filter_pushdown', "SET pg_yaap.disabled_optimizers = 'filter_pushdown';\n"),
        ('no_cse', "SET pg_yaap.disabled_optimizers = 'cse';\n"),
        ('no_remove_unused_cols', "SET pg_yaap.disabled_optimizers = 'remove_unused_columns';\n"),
    ]

    for qname, sql in diff_queries:
        pg_out = checked_sql(setup_prefix(workers=1, enabled=False) + sql)
        for mname, m_extra in modes:
            yaap_out = checked_sql(
                setup_prefix(
                    workers=2,
                    enabled=True,
                    extra='SET pg_yaap.verify_optimizer = on;\n' + m_extra,
                )
                + sql
            )
            if yaap_out != pg_out:
                raise AssertionError(
                    f'Differential parity mismatch on {qname} (mode={mname}):\n'
                    f'PG:\n{pg_out}\nYAAP:\n{yaap_out}'
                )
        print(f'[PASS] opt_verify_diff_{qname}', flush=True)


def test_storage_bridge_review_fixes():
    """Regression coverage for PostgreSQL storage bridge review fixes:
    1. Domain output codec (char(1), char(5), numeric(10,2), unbounded numeric).
    2. kBpchar1 empty-string varlena decoding to space (' ', 0x20) in C++ and JIT.
    3. EstimateRangeSel DatumEqualsForColumn on analyzed bpchar MCV + histogram.
    4. RunPipelineEngineInternal PG_CATCH MemoryContext restoration across SAVEPOINT.
    """
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
CREATE DOMAIN sb_dom_c1 AS char(1);
CREATE DOMAIN sb_dom_c5 AS char(5);
CREATE DOMAIN sb_dom_c5_nested AS sb_dom_c5;
CREATE DOMAIN sb_dom_num_fixed AS numeric(10, 2);
CREATE DOMAIN sb_dom_num_unbounded AS numeric;
CREATE DOMAIN sb_dom_iv AS interval;

CREATE TABLE sb_dom_t (
  id int,
  c1 sb_dom_c1,
  c5 sb_dom_c5,
  c5n sb_dom_c5_nested,
  nf sb_dom_num_fixed,
  nu sb_dom_num_unbounded,
  iv sb_dom_iv
);
INSERT INTO sb_dom_t VALUES
  (1, 'a', 'hi', 'hi', 12.34, 123456789.123, INTERVAL '1 day 02:03:04'),
  (2, '', '', '', -0.50, 0.000, INTERVAL '0 seconds'),
  (3, ' ', 'abcde', 'abcde', 99999999.99, -987654321.500, INTERVAL '-3 hours'),
  (4, NULL, NULL, NULL, NULL, NULL, NULL),
  (5, 'a', 'hi', 'hi', 1.00, 42.250, INTERVAL '2 mons 5 days');

CREATE TABLE sb_dom_exact_t (
  id int,
  nu sb_dom_num_unbounded
);
INSERT INTO sb_dom_exact_t VALUES
  (1, 12345678901234567890.12345),
  (2, -98765432109876543210.5),
  (3, NULL);

CREATE TABLE sb_bp1_t (
  id int,
  c1 char(1)
);
INSERT INTO sb_bp1_t VALUES
  (1, ''::char(1)),
  (2, ' '::char(1)),
  (3, 'x'::char(1)),
  (4, NULL);

CREATE TABLE sb_bp_stats (
  id int,
  bp char(5),
  bp_dom sb_dom_c5,
  nf_dom sb_dom_num_fixed
);
INSERT INTO sb_bp_stats
SELECT g,
       CASE
         WHEN g <= 200 THEN 'a'::char(5)
         WHEN g <= 350 THEN 'ab'::char(5)
         WHEN g <= 450 THEN 'abcde'::char(5)
         ELSE ('b' || (g % 20)::text)::char(5)
       END,
       CASE
         WHEN g <= 200 THEN 'a'::char(5)
         WHEN g <= 350 THEN 'ab'::char(5)
         WHEN g <= 450 THEN 'abcde'::char(5)
         ELSE ('b' || (g % 20)::text)::char(5)
       END,
       CASE
         WHEN g <= 150 THEN 10.00
         WHEN g >= 850 THEN 100.00
         ELSE (10 + (g % 90))::numeric(10, 2)
       END
FROM generate_series(1, 1000) AS g;
ANALYZE sb_bp_stats;

CREATE TABLE sb_err_t (
  id int
);
INSERT INTO sb_err_t SELECT g FROM generate_series(1, 100) AS g;
""")

    # 1. Domain output codec: direct scan + ORDER BY row-store + GROUP BY + ARRAY_AGG output
    assert_parity(
        'sb_domain_scan_and_order',
        """
SELECT id, c1, c5, c5n, nf, nu, iv,
       octet_length(c1::bpchar) AS c1_len,
       octet_length(c5::bpchar) AS c5_len,
       octet_length(c5n::bpchar) AS c5n_len
FROM sb_dom_t
ORDER BY id;
""",
        expect_yaap=True,
        test_jit_modes=True,
    )
    assert_parity(
        'sb_domain_groupby',
        """
SELECT c1, c5, COUNT(*) AS cnt, SUM(nf::numeric) AS s_nf
FROM sb_dom_t
GROUP BY c1, c5
ORDER BY c1 NULLS LAST, c5 NULLS LAST;
""",
        expect_yaap=True,
    )
    assert_parity(
        'sb_domain_array_agg',
        """
SELECT array_agg(c1 ORDER BY id) AS a_c1,
       array_agg(c5 ORDER BY id) AS a_c5,
       array_agg(c5n ORDER BY id) AS a_c5n,
       array_agg(nf ORDER BY id) AS a_nf,
       array_agg(nu ORDER BY id) AS a_nu,
       array_agg(iv ORDER BY id) AS a_iv
FROM sb_dom_t;
""",
        expect_yaap=True,
    )
    assert_parity(
        'sb_domain_array_agg_strict',
        """
SELECT array_agg(nu ORDER BY id) AS a_nu
FROM sb_dom_exact_t;
""",
        expect_yaap=True,
        yaap_extra_setup="SET pg_yaap.numeric_mode = 'strict';\n",
    )
    assert_parity(
        'sb_domain_exact_numeric',
        """
SELECT id, nu
FROM sb_dom_exact_t
ORDER BY id;
""",
        expect_yaap=True,
        yaap_extra_setup="SET pg_yaap.numeric_mode = 'strict';\n",
    )

    # 2. kBpchar1 empty-string varlena -> ' ' (0x20), both C++ deform and JIT deform
    assert_parity(
        'sb_bpchar1_empty_space',
        """
SELECT id, c1, octet_length(c1) AS olen, ascii(c1) AS code, (c1 = ' '::char(1)) AS eq_space
FROM sb_bp1_t
ORDER BY id;
""",
        expect_yaap=True,
        test_jit_modes=True,
    )

    # 3. EstimateRangeSel & EstimateHistogramCdf DatumEqualsForColumn on bpchar/domain/numeric
    assert_parity(
        'sb_bpchar_range_sel_mcv_hist',
        """
SELECT COUNT(*) AS cnt, MIN(id) AS min_id, MAX(id) AS max_id
FROM sb_bp_stats
WHERE bp >= 'a'::char(5) AND bp <= 'ab'::char(5);
""",
        expect_yaap=True,
    )
    assert_parity(
        'sb_bpchar_range_sel_open',
        """
SELECT COUNT(*) AS cnt
FROM sb_bp_stats
WHERE bp > 'a'::char(5) AND bp < 'b5'::char(5);
""",
        expect_yaap=True,
    )
    assert_parity(
        'sb_domain_stats_range_sel_cdf',
        """
SELECT COUNT(*) AS cnt, MIN(id) AS min_id, MAX(id) AS max_id
FROM sb_bp_stats
WHERE bp_dom >= 'a'::char(5)
  AND bp_dom <= 'abcde'::char(5)
  AND nf_dom >= 10
  AND nf_dom <= 100;
""",
        expect_yaap=True,
    )

    # 4. PG_CATCH MemoryContext restoration across subtransaction error recovery
    for workers in (1, 4):
        recovery_sql = (
            setup_prefix(workers=workers, enabled=True)
            + """
DO $$
DECLARE
  caught_div0 boolean := false;
  total_sum bigint := 0;
BEGIN
  BEGIN
    PERFORM 1 / (id - id) FROM sb_err_t;
  EXCEPTION WHEN division_by_zero THEN
    caught_div0 := true;
  END;
  IF NOT caught_div0 THEN
    RAISE EXCEPTION 'expected division_by_zero inside YAAP pipeline';
  END IF;
  SELECT SUM(id) INTO total_sum FROM sb_err_t;
  IF total_sum <> 5050 THEN
    RAISE EXCEPTION 'unexpected post-recovery sum: %', total_sum;
  END IF;
END $$;
SELECT SUM(id) AS after_do_sum FROM sb_err_t;
"""
        )
        out = checked_sql(recovery_sql)
        if '5050' not in out:
            raise AssertionError(f'sb_pg_catch_recovery (workers={workers}) failed:\n{out}')
    print('[PASS] sb_pg_catch_recovery', flush=True)


def test_pr300_compat_review_followups():
    """Regression tests for PR #300 PG 15-19 review follow-ups (P0-1, P0-2, P1-2)."""
    server_version_num = int(checked_sql('SHOW server_version_num;').strip())
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
CREATE TABLE pr300_gs_nn (
  a int NOT NULL,
  b int NOT NULL,
  v bigint NOT NULL
);
INSERT INTO pr300_gs_nn VALUES
  (1, 10, 100),
  (1, 20, 200),
  (2, 10, 300);
ANALYZE pr300_gs_nn;

CREATE TABLE pr300_bm (
  id int PRIMARY KEY,
  k int NOT NULL,
  pad text NOT NULL
);
INSERT INTO pr300_bm
SELECT g, (g % 25), repeat('p', 200)
FROM generate_series(1, 12000) AS g;
CREATE INDEX pr300_bm_k_idx ON pr300_bm (k);
ANALYZE pr300_bm;
""")

    # P0-1: RTE_GROUP Vars nulled by ROLLUP / CUBE / GROUPING SETS must clear
    # BoundColumnRefExpression::not_null so ConstantNullFolding preserves NULL rollup rows.
    assert_parity(
        'pr300_rollup_notnull_is_null_select',
        'SELECT a, b, a IS NULL AS a_null, a IS NOT NULL AS a_nn, '
        '       b IS NULL AS b_null, b IS NOT NULL AS b_nn, SUM(v) AS sv '
        'FROM pr300_gs_nn '
        'GROUP BY ROLLUP(a, b) '
        'ORDER BY a NULLS LAST, b NULLS LAST;',
        expect_yaap=True,
        workers_list=(1, 2),
    )
    assert_parity(
        'pr300_rollup_notnull_having_is_null',
        'SELECT a, b, SUM(v) AS sv '
        'FROM pr300_gs_nn '
        'GROUP BY ROLLUP(a, b) '
        'HAVING a IS NULL OR b IS NULL '
        'ORDER BY a NULLS LAST, b NULLS LAST;',
        expect_yaap=True,
        workers_list=(1, 2),
    )
    assert_parity(
        'pr300_cube_notnull_is_null',
        'SELECT a, b, a IS NULL AS a_null, b IS NULL AS b_null, COUNT(*) AS cnt '
        'FROM pr300_gs_nn '
        'GROUP BY CUBE(a, b) '
        'ORDER BY a NULLS LAST, b NULLS LAST;',
        expect_yaap=True,
        workers_list=(1, 2),
    )
    assert_parity(
        'pr300_grouping_sets_notnull_having',
        'SELECT a, b, SUM(v) AS sv '
        'FROM pr300_gs_nn '
        'GROUP BY GROUPING SETS ((a), (b), ()) '
        'HAVING a IS NULL '
        'ORDER BY a NULLS LAST, b NULLS LAST;',
        expect_yaap=True,
        workers_list=(1, 2),
    )

    # P0-2: PG 18+ NOT NULL NOT VALID constraints & NO INHERIT inheritance parents
    # must NOT be marked guaranteed non-null for ConstantNullFolding.
    if server_version_num >= 180000:
        checked_sql(f"""
SET search_path TO {SCHEMA}, public;
CREATE TABLE pr300_nn_invalid (id int PRIMARY KEY, v int);
INSERT INTO pr300_nn_invalid VALUES (1, 10), (2, NULL), (3, 30);
ALTER TABLE pr300_nn_invalid ADD CONSTRAINT pr300_nn_invalid_v NOT NULL v NOT VALID;
ANALYZE pr300_nn_invalid;

CREATE TABLE pr300_inh_parent (id int, v int NOT NULL NO INHERIT);
CREATE TABLE pr300_inh_child () INHERITS (pr300_inh_parent);
INSERT INTO pr300_inh_parent VALUES (1, 10);
INSERT INTO pr300_inh_child VALUES (2, NULL), (3, 30);
ANALYZE pr300_inh_parent;
ANALYZE pr300_inh_child;
""")
        assert_parity(
            'pr300_notnull_not_valid_select_and_where',
            'SELECT id, v, v IS NULL AS is_n, v IS NOT NULL AS is_nn '
            'FROM pr300_nn_invalid ORDER BY id;',
            expect_yaap=True,
            workers_list=(1, 2),
        )
        assert_parity(
            'pr300_notnull_not_valid_where_is_null',
            'SELECT id FROM pr300_nn_invalid WHERE v IS NULL ORDER BY id;',
            expect_yaap=True,
            workers_list=(1, 2),
        )
        assert_error(
            'pr300_notnull_not_valid_does_not_fold_const_err',
            "SELECT id FROM pr300_nn_invalid "
            "WHERE (v IS NULL) AND (pg_catalog.int4range(10, 1, '[]') @> 5);",
            'range lower bound',
            expect_yaap=None,
            workers_list=(1, 2),
        )
        assert_parity(
            'pr300_no_inherit_notnull_select',
            'SELECT id, v, v IS NULL AS is_n, v IS NOT NULL AS is_nn '
            'FROM pr300_inh_parent ORDER BY id;',
            expect_yaap=True,
            workers_list=(1, 2),
        )
        assert_parity(
            'pr300_no_inherit_notnull_where_is_null',
            'SELECT id FROM pr300_inh_parent WHERE v IS NULL ORDER BY id;',
            expect_yaap=True,
            workers_list=(1, 2),
        )

    # P1-2: BitmapHeapScan prefetch ring on PG 15-17 (and ReadStream on PG 18+) across
    # effective_io_concurrency settings, parallel workers, LIMIT early exit, and lossy pages.
    # Platforms without posix_fadvise() (e.g. macOS on PG 15-17) restrict effective_io_concurrency to 0.
    supports_eic = run_sql('SET effective_io_concurrency = 4;').returncode == 0
    eic_values = (0, 4, 64) if supports_eic else (0,)
    for eic in eic_values:
        assert_parity(
            f'pr300_bitmap_prefetch_eic_{eic}',
            'SELECT COUNT(*), SUM(id) FROM pr300_bm WHERE k IN (1, 7, 13);',
            expect_yaap=True,
            extra_setup=f'SET effective_io_concurrency = {eic};\n',
            workers_list=(1, 4),
        )
        assert_parity(
            f'pr300_bitmap_prefetch_limit_eic_{eic}',
            'SELECT id FROM pr300_bm WHERE k IN (2, 8) ORDER BY id LIMIT 7;',
            expect_yaap=True,
            extra_setup=f'SET effective_io_concurrency = {eic};\n',
            workers_list=(1, 4),
        )
    lossy_eic_setup = 'SET effective_io_concurrency = 16;\n' if supports_eic else ''
    assert_parity(
        'pr300_bitmap_prefetch_lossy_work_mem',
        'SELECT COUNT(*), SUM(id) FROM pr300_bm WHERE k IN (1, 3, 5, 7, 9);',
        expect_yaap=True,
        extra_setup=f"{lossy_eic_setup}SET work_mem = '64kB';\n",
        workers_list=(1, 4),
    )


def test_pr320_parse_tree_immutability():
    """Verify planner_hook & ExplainOneQuery never mutate incoming PG Query* trees."""
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
CREATE TABLE pr320_t (id int PRIMARY KEY, a int, b int, s text);
INSERT INTO pr320_t VALUES
  (1, 1, 10, 'x'),
  (2, 2, 20, 'y'),
  (3, NULL, 30, 'z'),
  (4, 2, 40, 'w');
ANALYZE pr320_t;
""")
    verify_setup = 'SET pg_yaap.verify_optimizer = on;\n'

    # Accepted YAAP queries hitting OpExpr, DistinctExpr, NullIfExpr, ScalarArrayOpExpr,
    # RowCompareExpr, BoolExpr, CaseExpr, CoalesceExpr, CoerceViaIO, pulled-up consts.
    assert_parity(
        'pr320_readonly_parse_exprs_yaap',
        "SELECT id, a + 1, a IS DISTINCT FROM 2, NULLIF(a, 2), "
        "CASE WHEN (a + 0 = 1 OR 1 = 2) THEN COALESCE(NULL, a::text) ELSE 'other' END, "
        "(a, b) < (2, 25), a = ANY(ARRAY[1, 2]) "
        "FROM pr320_t, (SELECT 1 + 2 AS c) sub "
        "WHERE (a IS NULL OR a + sub.c > 3) ORDER BY id;",
        expect_yaap=True,
        extra_setup=verify_setup,
        workers_list=(1, 2),
    )

    # EXISTS simplification without cloning/mutating PG Query* (throwing targetlist + LIMIT 1 vs LIMIT 0).
    assert_parity(
        'pr320_exists_simplified_no_query_clone',
        'SELECT id FROM pr320_t o '
        'WHERE EXISTS (SELECT 1 / 0 FROM pr320_t i WHERE i.a = o.a ORDER BY i.b LIMIT 1) '
        'ORDER BY id;',
        expect_yaap=True,
        extra_setup=verify_setup,
        workers_list=(1, 2),
    )
    assert_parity(
        'pr320_exists_limit0_preserves_semantics',
        'SELECT id FROM pr320_t o '
        'WHERE EXISTS (SELECT 1 / (i.b - i.b) FROM pr320_t i WHERE i.a = o.a LIMIT 0) '
        'ORDER BY id;',
        expect_yaap=True,
        extra_setup=verify_setup,
        workers_list=(1, 2),
    )

    # TABLESAMPLE + window ROWS/RANGE constant offset expressions (scratch context + read-only).
    assert_parity(
        'pr320_tablesample_const_expr_readonly',
        'SELECT COUNT(*) FROM pr320_t TABLESAMPLE BERNOULLI (50 + 50) REPEATABLE (1 + 2);',
        expect_yaap=True,
        extra_setup=verify_setup,
        workers_list=(1,),
    )
    assert_parity(
        'pr320_window_frame_const_offsets_readonly',
        'SELECT id, '
        'SUM(b) OVER (ORDER BY id ROWS BETWEEN (1 + 0) PRECEDING AND CURRENT ROW), '
        'SUM(b) OVER (ORDER BY id RANGE BETWEEN (1 + 1) PRECEDING AND CURRENT ROW) '
        'FROM pr320_t ORDER BY id;',
        expect_yaap=True,
        extra_setup=verify_setup,
        workers_list=(1, 2),
    )

    # Rejected query (falls back to PG after QueryBinder visits OpExpr/DistinctExpr/NullIfExpr/
    # ScalarArrayOpExpr/RowCompareExpr/volatile checks): verify_optimizer proves parse stays unmodified.
    assert_parity(
        'pr320_rejected_fallback_parse_unmodified',
        "SELECT id, a + 1, a IS DISTINCT FROM 2, NULLIF(a, 2), "
        "a = ANY(ARRAY[1, 2]), (a, b) < (3, 35), "
        "(SELECT count(*) FROM generate_series(1, 2) g) "
        "FROM pr320_t WHERE a IS NULL OR (a + 1 > 1 AND a IN (1, 2)) ORDER BY id;",
        expect_yaap=False,
        extra_setup=verify_setup,
        workers_list=(1,),
    )


def test_pr323_thin_query_binder_review_fixes():
    """Regression coverage for PR #323 thin QueryBinder & constant-folding review fixes."""
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
CREATE TABLE pr323_t (
  id int PRIMARY KEY,
  a int,
  b int,
  dt date,
  s text,
  n numeric
);
INSERT INTO pr323_t VALUES
  (1, 1, 10, DATE '2026-03-15', '1', 12.5),
  (2, 2, 2,  DATE '2026-04-01', '20', 100.25),
  (3, NULL, 5, DATE '2026-02-28', '3', NULL),
  (4, 15, 5, DATE '2026-03-31', '15', -7.5);
ANALYZE pr323_t;
""")

    huge = '1000000000000000000000000000000000000000000000'  # 10^45 (>128-bit)
    for num_mode in ('bounded', 'strict'):
        mode_setup = (
            f"SET pg_yaap.numeric_mode = '{num_mode}';\n"
            "SET pg_yaap.verify_optimizer = on;\n"
        )

        # 1. >128-bit VARNUMERIC literal propagation across arithmetic, host builtins,
        #    CASE/COALESCE, VALUES, UNION ALL/UNION, aggregates, windows, and SubLinks.
        assert_parity(
            f'pr323_varnumeric_exprs_and_aggs_{num_mode}',
            f"SELECT ({huge} + 1)::text, abs(-{huge})::text, "
            f"round({huge} + 0.6, 0)::text, trunc({huge} + 0.9)::text, "
            f"COALESCE(NULL, {huge})::text, "
            f"CASE WHEN id = 1 THEN {huge} ELSE n END > 1000, "
            f"(SELECT {huge} FROM pr323_t WHERE id = 1)::text, "
            f"(n IN (SELECT {huge} + id - 1 FROM pr323_t WHERE id = 1)) "
            f"FROM pr323_t ORDER BY id;",
            expect_yaap=True,
            extra_setup=mode_setup,
            workers_list=(1, 2),
        )
        assert_parity(
            f'pr323_varnumeric_values_union_sum_{num_mode}',
            f"SELECT SUM(v)::text, MIN(v)::text, MAX(v)::text FROM ("
            f"  SELECT v FROM (VALUES ({huge}), (1::numeric)) AS t(v) "
            f"  UNION ALL "
            f"  SELECT {huge} + 2 FROM pr323_t WHERE id = 1"
            f") u;",
            expect_yaap=True,
            extra_setup=mode_setup,
            workers_list=(1, 2),
        )
        assert_parity(
            f'pr323_varnumeric_window_minmax_lag_{num_mode}',
            f"SELECT id, "
            f"(MIN(CASE WHEN id = 1 THEN {huge} ELSE 1 END) OVER (ORDER BY id))::text, "
            f"(MAX(CASE WHEN id = 1 THEN {huge} ELSE 1 END) OVER (ORDER BY id))::text, "
            f"(LAG(CASE WHEN id = 1 THEN {huge} ELSE 1 END) OVER (ORDER BY id))::text "
            f"FROM pr323_t ORDER BY id;",
            expect_yaap=True,
            extra_setup=mode_setup,
            workers_list=(1, 2),
        )
        assert_parity(
            f'pr323_varnumeric_window_sum_{num_mode}',
            f"SELECT id, (SUM(CASE WHEN id = 1 THEN {huge} ELSE 1 END) OVER (ORDER BY id))::text "
            f"FROM pr323_t ORDER BY id;",
            expect_yaap=True,
            extra_setup=mode_setup,
            workers_list=(1, 2),
        )

    # 2. Constant 128-bit DECIMAL overflow in bounded mode delegates cleanly to PG
    #    instead of throwing a false 128-bit numeric field overflow, while explicit
    #    ::numeric(p, s) casts still raise numeric field overflow.
    for num_mode in ('bounded',):
        mode_setup = (
            f"SET pg_yaap.numeric_mode = '{num_mode}';\n"
            "SET pg_yaap.verify_optimizer = on;\n"
        )
        assert_parity(
            f'pr323_const_div_128bit_overflow_delegates_{num_mode}',
            'SELECT (100000000000000000000000000000000000.0 / 0.00001)::text FROM pr323_t WHERE id = 1;',
            expect_yaap=False,
            extra_setup=mode_setup,
            workers_list=(1,),
        )
        assert_parity(
            f'pr323_const_power_128bit_overflow_delegates_{num_mode}',
            'SELECT power(10::numeric, 45)::text FROM pr323_t WHERE id = 1;',
            expect_yaap=False,
            extra_setup=mode_setup,
            workers_list=(1,),
        )
        assert_parity(
            f'pr323_const_str_cast_128bit_overflow_delegates_{num_mode}',
            "SELECT ('1' || repeat('0', 45))::numeric::text FROM pr323_t WHERE id = 1;",
            expect_yaap=False,
            extra_setup=mode_setup,
            workers_list=(1,),
        )
        assert_error(
            f'pr323_explicit_typmod_cast_still_throws_{num_mode}',
            "SELECT ('1' || repeat('0', 45))::numeric(20, 2) FROM pr323_t WHERE id = 1;",
            'overflow',
            expect_yaap=True,
            extra_setup=mode_setup,
            workers_list=(1,),
        )

    verify_setup = 'SET pg_yaap.verify_optimizer = on;\n'

    # 3. SubLink zero-column constant short-circuiting vs column non-short-circuiting.
    for idx, q in enumerate([
        'SELECT (SELECT 1 / 0) + NULL::int FROM pr323_t ORDER BY id;',
        'SELECT NULL::int + (SELECT 1 / 0) FROM pr323_t ORDER BY id;',
        'SELECT FALSE AND ((SELECT 1 / 0) = 1) FROM pr323_t ORDER BY id;',
        'SELECT ((SELECT 1 / 0) = 1) AND FALSE FROM pr323_t ORDER BY id;',
        'SELECT TRUE OR ((SELECT 1 / 0) = 1) FROM pr323_t ORDER BY id;',
        'SELECT ((SELECT 1 / 0) = 1) OR TRUE FROM pr323_t ORDER BY id;',
        'SELECT NULLIF(NULL::int, (SELECT 1 / 0)) FROM pr323_t ORDER BY id;',
        'SELECT 1 WHERE FALSE AND EXISTS (SELECT 1 / 0);',
        'SELECT id FROM pr323_t WHERE FALSE AND EXISTS (SELECT 1 / 0);',
        'SELECT CASE WHEN FALSE THEN 1 IN (1, (SELECT 1 / 0)) ELSE FALSE END FROM pr323_t ORDER BY id;',
    ]):
        assert_parity(
            f'pr323_sublink_zerocol_shortcircuit_{idx}',
            q,
            expect_yaap=True,
            extra_setup=verify_setup,
            workers_list=(1, 2),
        )

    for idx_arr, q_arr in enumerate([
        'SELECT 1 IN (1, (SELECT 1 / 0)) FROM pr323_t ORDER BY id;',
        'SELECT NULL::int = ANY(ARRAY[(SELECT 1 / 0)]) FROM pr323_t ORDER BY id;',
        'SELECT NULL::int IN (2, (SELECT 1 / 0)) FROM pr323_t ORDER BY id;',
    ]):
        pg_arr = run_sql(setup_prefix(workers=1, enabled=False, extra=verify_setup) + q_arr)
        assert pg_arr.returncode != 0 and 'division by zero' in pg_arr.stderr.lower(), pg_arr.stderr
        assert_error(
            f'pr323_sublink_scalar_array_op_evaluates_array_{idx_arr}',
            q_arr,
            'division by zero',
            expect_yaap=True,
            extra_setup=verify_setup,
            workers_list=(1, 2),
        )

    assert_error(
        'pr323_sublink_column_null_does_not_shortcircuit',
        'SELECT a + (SELECT 1 / (b - b) FROM pr323_t WHERE id = 1) FROM pr323_t WHERE id = 3;',
        'division by zero',
        expect_yaap=True,
        extra_setup=verify_setup,
        workers_list=(1, 2),
    )

    # 4. DATE <op> (DATE +/- INTERVAL) folds to native DATE kCmpI32 (no host date_*_timestamp).
    date_q1 = "SELECT id, dt FROM pr323_t WHERE dt < (DATE '2026-03-01' + INTERVAL '1 month') ORDER BY id;"
    date_q2 = "SELECT id, dt FROM pr323_t WHERE (DATE '2026-03-15' + INTERVAL '12 hours') <= dt ORDER BY id;"
    assert_parity('pr323_date_interval_fold_lt', date_q1, expect_yaap=True, extra_setup=verify_setup)
    assert_parity('pr323_date_interval_fold_rev_le', date_q2, expect_yaap=True, extra_setup=verify_setup)
    for tag, dq in (('lt', date_q1), ('rev_le', date_q2)):
        vexp = checked_sql(setup_prefix(workers=1, enabled=True, extra=verify_setup) + f'EXPLAIN (VERBOSE, COSTS OFF) {dq}')
        if 'date_lt_timestamp' in vexp or 'timestamp_le_date' in vexp:
            raise AssertionError(f'pr323_date_interval_{tag} retained host timestamp comparison:\n{vexp}')

    # 5. Dead-branch & unreferenced LOGICAL_WINDOW pruning.
    assert_parity(
        'pr323_unused_window_pruned',
        'SELECT id FROM (SELECT id, ntile(-1) OVER (ORDER BY id) AS unused_w FROM pr323_t) s ORDER BY id;',
        expect_yaap=True,
        extra_setup=verify_setup,
        workers_list=(1, 2),
    )
    assert_parity(
        'pr323_dead_branch_window_pruned',
        'SELECT id, w FROM (SELECT id, ntile(-1) OVER (ORDER BY id) AS w FROM pr323_t WHERE false) s;',
        expect_yaap=True,
        extra_setup=verify_setup,
        workers_list=(1, 2),
    )
    assert_parity(
        'pr323_dead_branch_sublink_window_pruned',
        'SELECT CASE WHEN FALSE THEN (SELECT ntile(-1) OVER (ORDER BY id) FROM pr323_t) ELSE 0 END '
        'FROM pr323_t ORDER BY id;',
        expect_yaap=True,
        extra_setup=verify_setup,
        workers_list=(1, 2),
    )

    # 6. Non-constant ArrayCoerceExpr(ArrayExpr) inside IN / ANY / ALL.
    assert_parity(
        'pr323_array_coerce_nonconst_numeric_in',
        'SELECT id FROM pr323_t WHERE a::numeric IN (b, b + 10) ORDER BY id;',
        expect_yaap=True,
        extra_setup=verify_setup,
        workers_list=(1, 2),
    )
    assert_parity(
        'pr323_array_coerce_nonconst_not_in_with_null',
        'SELECT id, (a::numeric NOT IN (b, b + 10)) FROM pr323_t ORDER BY id;',
        expect_yaap=True,
        extra_setup=verify_setup,
        workers_list=(1, 2),
    )

    # 7. Nightly Qualification #53063760201 regressions:
    # (a) Signed zero (-0.0 vs +0.0) in ExprCompiler CSE / CanonicalizeExpr
    #     (duckdb/test/sql/optimizer/or_range_merge.test:276,605).
    assert_parity(
        'rq53063760201_signed_zero_atan2_cse',
        'SELECT x FROM (VALUES (0.0), (1.0), (-1.0)) t(x) '
        'WHERE atan2(x, 0.0::DOUBLE PRECISION) BETWEEN 1 AND 2 '
        '   OR atan2(x, -0.0::DOUBLE PRECISION) BETWEEN 2 AND 4 '
        'ORDER BY x;',
        expect_yaap=True,
        extra_setup=verify_setup,
        workers_list=(1, 2),
    )
    # (b) 12-level nested CTE constant chain must converge within
    #     LogicalPlanner::Normalize under verify_optimizer=on
    #     (duckdb/test/sql/parser/with_clause_statement_kinds.test:249).
    assert_parity(
        'rq53063760201_deep_nested_cte_normalize_convergence',
        'WITH a AS (WITH a AS (WITH a AS (WITH a AS (WITH a AS (WITH a AS '
        '(WITH a AS (WITH a AS (WITH a AS (WITH a AS (WITH a AS (WITH a AS '
        '(SELECT 0 AS v) SELECT v + 1 AS v FROM a) SELECT v + 1 AS v FROM a) '
        'SELECT v + 1 AS v FROM a) SELECT v + 1 AS v FROM a) '
        'SELECT v + 1 AS v FROM a) SELECT v + 1 AS v FROM a) '
        'SELECT v + 1 AS v FROM a) SELECT v + 1 AS v FROM a) '
        'SELECT v + 1 AS v FROM a) SELECT v + 1 AS v FROM a) '
        'SELECT v + 1 AS v FROM a) SELECT v FROM a;',
        expect_yaap=True,
        extra_setup=verify_setup,
        workers_list=(1, 2),
    )


def test_post_batch4_review_fixes():
    """Regression coverage for Post-Batch4 architecture & correctness review fixes."""
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
CREATE TABLE pb4_outer (id int PRIMARY KEY, x int NOT NULL);
INSERT INTO pb4_outer SELECT g, g FROM generate_series(1, 100) g;
CREATE TABLE pb4_zero (id int PRIMARY KEY, zero int NOT NULL);
INSERT INTO pb4_zero SELECT g, 0 FROM generate_series(1, 16) g;
CREATE TABLE pb4_varnum_win (
  id int PRIMARY KEY,
  grp int NOT NULL,
  v38 numeric(38, 10),
  v_unconstrained numeric
);
INSERT INTO pb4_varnum_win
SELECT g,
       g % 3,
       CASE WHEN g % 7 = 0 THEN NULL
            ELSE (g * 100000000000000000000000.1234567891)::numeric(38, 10) END,
       CASE WHEN g % 11 = 0 THEN NULL
            WHEN g = 19 THEN 'NaN'::numeric
            ELSE ((g * 100000000000000000000000000000.0)::numeric
                  + ('0.' || repeat('12345', 8))::numeric) END
FROM generate_series(1, 40) g;
ANALYZE pb4_outer;
ANALYZE pb4_zero;
ANALYZE pb4_varnum_win;
""")
    verify_setup = (
        "SET pg_yaap.verify_optimizer = on;\n"
        "SET pg_yaap.numeric_mode = 'strict';\n"
    )

    # 1. P1-1: Multi-row outer table (100 rows > 1) and 1-row outer table with untaken
    #    correlated CASE branch whose inner arm has 1-row LIMIT 1 / DISTINCT / aggregate
    #    pipeline breaker containing a throwing expression must short-circuit cleanly on
    #    YAAP, including when the CASE WHEN guard compares against an ungrouped scalar
    #    aggregate subquery while the THEN arm is an uncorrelated throwing EXISTS.
    assert_parity(
        'pb4_p1_1_multirow_correlated_case_exists_shortcircuit',
        'SELECT count(*) FROM pb4_outer a '
        'WHERE CASE WHEN a.x < 0 '
        '           THEN EXISTS (SELECT 1 FROM (SELECT DISTINCT 1 / z.zero AS q FROM pb4_zero z WHERE z.id <= a.id) d) '
        '           ELSE true END;',
        expect_yaap=True,
        extra_setup=verify_setup,
        workers_list=(1, 2),
    )
    assert_parity(
        'pb4_p1_1_multirow_correlated_case_subquery_in_when_guard',
        'SELECT count(*) FROM pb4_outer a '
        'WHERE CASE WHEN a.x < (SELECT min(x) - 100 FROM pb4_outer) '
        '           THEN (SELECT max(1 / z.zero) FROM pb4_zero z WHERE z.id <= a.id) > 0 '
        '           ELSE true END;',
        expect_yaap=True,
        extra_setup=verify_setup,
        workers_list=(1, 2),
    )
    assert_parity(
        'pb4_p1_1_one_row_scalar_agg_when_guard_uncorrelated_throwing_exists',
        'SELECT count(*) FROM (SELECT * FROM pb4_outer WHERE id = 1) a '
        'WHERE CASE WHEN a.x < (SELECT min(x) - 100 FROM pb4_outer) '
        '           THEN EXISTS (SELECT 1 FROM (SELECT DISTINCT 1 / z.zero AS q FROM pb4_zero z) d) '
        '           ELSE true END;',
        expect_yaap=True,
        extra_setup=verify_setup,
        workers_list=(1, 2),
    )

    # 2. P1-2: PostgreSQL NUMERIC_DSCALE_MAX (16383) format overflow parity on runtime string->DECIMAL casts
    #    (duckdb/test/sql/cast/string_to_integer_exponent_cast.test:335,340,345,360).
    assert_parity(
        'pb4_p1_2_numeric_dscale_16383_boundary_ok',
        "SELECT ('0.' || repeat('0', 16382) || '5e0')::NUMERIC(38, 0) FROM pb4_outer WHERE id = 1;",
        expect_yaap=True,
        extra_setup=verify_setup,
        workers_list=(1, 2),
    )
    for zcnt in (16383, 32768):
        q_ovf = f"SELECT ('0.' || repeat('0', {zcnt}) || '5e0')::NUMERIC(38, 0) FROM pb4_outer WHERE id = 1;"
        pg_ovf = run_sql(setup_prefix(workers=1, enabled=False, extra=verify_setup) + q_ovf)
        assert pg_ovf.returncode != 0 and 'overflows numeric format' in pg_ovf.stderr.lower(), pg_ovf.stderr
        assert_error(
            f'pb4_p1_2_numeric_dscale_{zcnt + 1}_overflows_format',
            q_ovf,
            'overflows numeric format',
            expect_yaap=True,
            extra_setup=verify_setup,
            workers_list=(1, 2),
        )

    # 3. P2-3: 12-level multi-consumer MATERIALIZED CTE constant chain converges cleanly
    #    under verify_optimizer=on.
    mat_ctes = ['c0 AS MATERIALIZED (SELECT 0 AS v)']
    for lvl in range(1, 13):
        prev = f'c{lvl - 1}'
        mat_ctes.append(
            f'c{lvl} AS MATERIALIZED ('
            f'SELECT (a.v - b.v) + a.v + 1 AS v FROM {prev} a CROSS JOIN {prev} b)'
        )
    assert_parity(
        'pb4_p2_3_deep_materialized_multi_consumer_cte_convergence',
        'WITH ' + ', '.join(mat_ctes) + ' SELECT a.v + b.v FROM c12 a CROSS JOIN c12 b;',
        expect_yaap=True,
        extra_setup=verify_setup,
        workers_list=(1, 2),
    )

    # 4. P2-5: PREPARE custom plan forwarding bound_params_ ($1) into constant window frame offsets.
    prep_win_sql = (
        "SET plan_cache_mode = force_custom_plan;\n"
        "PREPARE pb4_prep_win(int) AS "
        "SELECT id, SUM(x) OVER (ORDER BY id ROWS BETWEEN $1 PRECEDING AND CURRENT ROW) "
        "FROM pb4_outer WHERE id <= 10 ORDER BY id;\n"
    )
    exec_win_sql = (
        "EXECUTE pb4_prep_win(2);\n"
        "DEALLOCATE pb4_prep_win;\n"
    )
    pg_prep_out = checked_sql(setup_prefix(workers=1, enabled=False, extra=verify_setup) + prep_win_sql + exec_win_sql)
    for w in (1, 2):
        exp_prep = checked_sql(
            setup_prefix(workers=w, enabled=True, extra=verify_setup)
            + prep_win_sql
            + "EXPLAIN (COSTS OFF) EXECUTE pb4_prep_win(2);\n"
            + "DEALLOCATE pb4_prep_win;\n"
        )
        if 'Planner: YAAP optimizer' not in exp_prep:
            raise AssertionError(f'pb4_p2_5_prepare_param_window_offset (w={w}) fell back:\n{exp_prep}')
        yaap_prep_out = checked_sql(setup_prefix(workers=w, enabled=True, extra=verify_setup) + prep_win_sql + exec_win_sql)
        if yaap_prep_out != pg_prep_out:
            raise AssertionError(
                f'pb4_p2_5_prepare_param_window_offset (w={w}) mismatch:\nPG:\n{pg_prep_out}\nYAAP:\n{yaap_prep_out}'
            )
    print('[PASS] pb4_p2_5_prepare_param_window_offset', flush=True)

    # 5. P3-6: Sliding-window, running-prefix, and grouped strict VARNUMERIC SUM / AVG / STDDEV_SAMP
    #    over both wide DECIMAL(38, 10) and unconstrained NUMERIC (including NaN), exercising
    #    ScopedReusableVarNumericScratch in AddVarNumericPayloads, DivVarNumericPayloadByCount,
    #    and EvalVarNumericStatAgg across multiple partitions & frames.
    assert_parity(
        'pb4_p3_6_strict_varnumeric_sliding_window_sum_avg',
        'SELECT id, '
        '  SUM(v38) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN 2 PRECEDING AND 1 FOLLOWING)::text, '
        '  ROUND(AVG(v38) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN 2 PRECEDING AND CURRENT ROW), 12)::text, '
        '  SUM(v38) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)::text, '
        '  ROUND(AVG(v38) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW), 12)::text, '
        '  SUM(v_unconstrained) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)::text, '
        '  ROUND(AVG(v_unconstrained) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW), 12)::text, '
        '  SUM(v_unconstrained) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN 2 PRECEDING AND 1 FOLLOWING)::text, '
        '  ROUND(AVG(v_unconstrained) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN 2 PRECEDING AND 1 FOLLOWING), 12)::text '
        'FROM pb4_varnum_win ORDER BY id;',
        expect_yaap=True,
        extra_setup=verify_setup,
        workers_list=(1, 2),
    )
    assert_parity(
        'pb4_p3_6_strict_varnumeric_grouped_stat_agg',
        'SELECT grp, '
        '  SUM(v_unconstrained)::text, '
        '  ROUND(AVG(v_unconstrained), 12)::text, '
        '  ROUND(STDDEV_SAMP(v_unconstrained), 10)::text, '
        '  ROUND(STDDEV_SAMP(v38), 10)::text '
        'FROM pb4_varnum_win GROUP BY grp ORDER BY grp;',
        expect_yaap=True,
        extra_setup=verify_setup,
        workers_list=(1, 2),
    )


def test_pr355_batch5_review_fixes():
    """Regression coverage for PR #355 (De-PG-ification Batch 5) review fixes."""
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
CREATE DOMAIN pr355_num10_2 AS numeric(10, 2);
CREATE DOMAIN pr355_num14_2 AS numeric(14, 2);
CREATE TABLE pr355_outer (
  id int PRIMARY KEY,
  grp int,
  a int,
  d10_2 numeric(10, 2)
);
INSERT INTO pr355_outer VALUES
  (1, 10, 0,  12.34),
  (2, 10, 0,  56.78),
  (3, 20, 5,  99.99),
  (4, 20, NULL, -4.50);
CREATE TABLE pr355_inner (
  id int PRIMARY KEY,
  k int,
  v int,
  d12_2 numeric(12, 2)
);
INSERT INTO pr355_inner VALUES
  (1, 10, 0,   12.34),
  (2, 10, 5,   56.78),
  (3, 30, 99,  123456789.12);
CREATE TABLE pr355_empty (
  id int,
  k int
);
CREATE TABLE pr355_many (id int PRIMARY KEY);
INSERT INTO pr355_many SELECT g FROM generate_series(1, 200) g;
ANALYZE pr355_outer;
ANALYZE pr355_inner;
ANALYZE pr355_empty;
ANALYZE pr355_many;
""")
    verify_setup = (
        "SET pg_yaap.verify_optimizer = on;\n"
        "SET pg_yaap.numeric_mode = 'strict';\n"
    )

    # 1. P1-1: Correlated EXISTS / WHERE EXISTS / CASE EXISTS over 0-group, 0-agg
    #    bare HAVING, GROUP BY (), and all-empty GROUPING SETS ((), ()) clears stale
    #    outer correlations without leaving orphaned MaterializedCTEs or DELIM mark joins.
    for qname, qsql, exp_yaap in (
        (
            'pr355_p1_1_where_exists_corr_bare_having',
            'SELECT o.id FROM pr355_outer o '
            'WHERE EXISTS (SELECT 1 FROM pr355_empty e WHERE e.k = o.grp HAVING 1 < 2) '
            'ORDER BY o.id;',
            True,
        ),
        (
            'pr355_p1_1_where_exists_corr_bare_having_false',
            'SELECT o.id FROM pr355_outer o '
            'WHERE EXISTS (SELECT 1 FROM pr355_inner i WHERE i.k = o.grp HAVING 1 > 2) '
            'ORDER BY o.id;',
            True,
        ),
        (
            'pr355_p1_1_select_exists_corr_bare_having',
            'SELECT o.id, EXISTS (SELECT 1 FROM pr355_empty e WHERE e.k = o.grp HAVING 1 < 2) '
            'FROM pr355_outer o ORDER BY o.id;',
            None,
        ),
        (
            'pr355_p1_1_where_exists_corr_empty_gsets',
            'SELECT o.id FROM pr355_outer o '
            'WHERE EXISTS ('
            '  SELECT 1 FROM pr355_empty e WHERE e.k = o.grp GROUP BY GROUPING SETS ((), ())'
            ') ORDER BY o.id;',
            True,
        ),
        (
            'pr355_p1_1_select_exists_corr_empty_gsets',
            'SELECT o.id, EXISTS ('
            '  SELECT 1 FROM pr355_empty e WHERE e.k = o.grp GROUP BY GROUPING SETS ((), ())'
            ') FROM pr355_outer o ORDER BY o.id;',
            None,
        ),
        (
            'pr355_p1_1_top_empty_gsets_skips_dead_where',
            'SELECT 1 AS one FROM (VALUES (0), (1)) d(x) '
            'WHERE 1 / d.x = 1 GROUP BY GROUPING SETS ((), ());',
            True,
        ),
    ):
        assert_parity(
            qname,
            qsql,
            expect_yaap=exp_yaap,
            extra_setup=verify_setup,
            workers_list=(1, 2),
        )

    # 2. P1-2: Scalar SubLink and ANY PARAM_SUBLINK DECIMAL precision mismatch
    #    (narrowing DECIMAL(12,2) -> domain NUMERIC(10,2) enforces overflow check,
    #     widening DECIMAL(12,2) -> domain NUMERIC(14,2) reinterprets cleanly).
    assert_parity(
        'pr355_p1_2_scalar_sublink_decimal_precision_narrow_and_widen',
        'SELECT o.id, '
        '  (SELECT i.d12_2 FROM pr355_inner i WHERE i.id = 1)::pr355_num10_2 AS n10, '
        '  (SELECT i.d12_2 FROM pr355_inner i WHERE i.id = 1)::pr355_num14_2 AS n14, '
        '  o.d10_2 = ANY (SELECT i.d12_2::pr355_num10_2 FROM pr355_inner i WHERE i.id <= 2) AS hit '
        'FROM pr355_outer o ORDER BY o.id;',
        expect_yaap=True,
        extra_setup=verify_setup,
        workers_list=(1, 2),
    )
    assert_error(
        'pr355_p1_2_scalar_sublink_decimal_precision_narrow_overflow',
        'SELECT (SELECT i.d12_2 FROM pr355_inner i WHERE i.id = 3)::pr355_num10_2 '
        'FROM pr355_outer o WHERE o.id = 1;',
        'numeric field overflow',
        expect_yaap=True,
        extra_setup=verify_setup,
        workers_list=(1, 2),
    )

    # 3. P1-3: ANY / IN subquery whose root is positional LogicalLimit -> LogicalOrder
    #    with an inner scalar subquery in ORDER BY remaps testexpr column bindings cleanly
    #    when RestorePositionalOutputsIfNeeded wraps the subplan in a new LogicalProjection.
    assert_parity(
        'pr355_p1_3_where_in_limit_order_by_sublink',
        'SELECT o.id FROM pr355_outer o '
        'WHERE o.grp IN ('
        '  SELECT i.k FROM pr355_inner i '
        '  ORDER BY i.k + (SELECT 1), i.id LIMIT 2'
        ') ORDER BY o.id;',
        expect_yaap=True,
        extra_setup=verify_setup,
        workers_list=(1, 2),
    )
    assert_parity(
        'pr355_p1_3_select_any_limit_order_by_sublink',
        'SELECT o.id, o.grp = ANY ('
        '  SELECT i.k FROM pr355_inner i '
        '  ORDER BY i.k + (SELECT 1), i.id LIMIT 2'
        ') AS matched FROM pr355_outer o ORDER BY o.id;',
        expect_yaap=True,
        extra_setup=verify_setup,
        workers_list=(1, 2),
    )

    # 4. P2-4: RewriteToProducedBinding matches outer GROUP BY BoundLetExpression
    #    (e.g. GROUP BY NULLIF(o.a, 0)) referenced inside a correlated subquery in
    #    HAVING / SELECT, and handles nested ANY subqueries inside correlated subqueries.
    assert_parity(
        'pr355_p2_4_group_by_nullif_referenced_in_correlated_subquery',
        'SELECT NULLIF(o.a, 0) AS g, COUNT(*), '
        '  (SELECT COUNT(*) FROM pr355_inner i '
        '   WHERE i.v IS NOT DISTINCT FROM NULLIF(o.a, 0) '
        '     AND o.grp = ANY (SELECT i2.k FROM pr355_inner i2 WHERE i2.id = i.id)) AS sub_cnt '
        'FROM pr355_outer o '
        'GROUP BY NULLIF(o.a, 0), o.grp '
        'HAVING EXISTS ('
        '  SELECT 1 FROM pr355_inner i WHERE COALESCE(i.v, -1) = COALESCE(NULLIF(o.a, 0), -1)'
        ') '
        'ORDER BY g NULLS LAST, sub_cnt;',
        expect_yaap=True,
        extra_setup=verify_setup,
        workers_list=(1, 2),
    )

    # 5. P2-5: Multi-use BoundLetExpression with volatile function + subquery (e.g. simple
    #    CASE / NULLIF / IS DISTINCT FROM over random() + (SELECT ...)) must never evaluate
    #    random() twice (delegating cleanly to PG), whereas $1 + (SELECT ...) and
    #    CURRENT_DATE + (SELECT ...) execute natively on YAAP.
    vol_case_sql = (
        "SELECT count(*) FILTER (WHERE tag = 'impossible') AS bad_cnt, count(*) AS total "
        "FROM ("
        "  SELECT CASE ((CASE WHEN pg_catalog.random() < 0.5 THEN 1 ELSE 2 END) + (SELECT 0)) "
        "         WHEN 1 THEN 'one' WHEN 2 THEN 'two' ELSE 'impossible' END AS tag "
        "  FROM pr355_many"
        ") s;"
    )
    assert_parity(
        'pr355_p2_5_volatile_sublink_simple_case_single_eval',
        vol_case_sql,
        expect_yaap=False,
        extra_setup=verify_setup,
        workers_list=(1, 2),
    )
    assert_parity(
        'pr355_p2_5_sqlvalue_sublink_nullif_runs_on_yaap',
        "SELECT o.id, NULLIF(CURRENT_DATE + (SELECT 0), DATE '1999-01-01') IS NOT NULL "
        "FROM pr355_outer o ORDER BY o.id;",
        expect_yaap=True,
        extra_setup=verify_setup,
        workers_list=(1, 2),
    )
    prep_let_sql = (
        "SET plan_cache_mode = force_generic_plan;\n"
        "PREPARE pr355_prep_let(int) AS "
        "SELECT id, NULLIF($1 + (SELECT 1), 99) FROM pr355_outer ORDER BY id;\n"
    )
    exec_let_sql = (
        "EXECUTE pr355_prep_let(98);\n"
        "EXECUTE pr355_prep_let(10);\n"
        "DEALLOCATE pr355_prep_let;\n"
    )
    pg_let_out = checked_sql(
        setup_prefix(workers=1, enabled=False, extra=verify_setup) + prep_let_sql + exec_let_sql
    )
    for w in (1, 2):
        exp_let = checked_sql(
            setup_prefix(workers=w, enabled=True, extra=verify_setup)
            + prep_let_sql
            + "EXPLAIN (COSTS OFF) EXECUTE pr355_prep_let(98);\n"
            + "DEALLOCATE pr355_prep_let;\n"
        )
        if 'Planner: YAAP optimizer' not in exp_let:
            raise AssertionError(f'pr355_p2_5_param_sublink_nullif (w={w}) fell back:\n{exp_let}')
        yaap_let_out = checked_sql(
            setup_prefix(workers=w, enabled=True, extra=verify_setup) + prep_let_sql + exec_let_sql
        )
        if yaap_let_out != pg_let_out:
            raise AssertionError(
                f'pr355_p2_5_param_sublink_nullif (w={w}) mismatch:\nPG:\n{pg_let_out}\nYAAP:\n{yaap_let_out}'
            )
    print('[PASS] pr355_p2_5_param_sublink_nullif_generic_plan_yaap', flush=True)

    # Nightly SQLsmith run 53124499011 (#358, #359, #360):
    # - #358 / #359: zero-key SINGLE broadcast (both 1-row and 0-row NULL) emits
    #   constant vectors and PgScalarFunction / PgArrayConstructFunction evaluate
    #   STABLE functions with constant inputs once per chunk instead of per row.
    # - #360: SingleJoinPlacement pushes uncorrelated single-only filters below
    #   INNER JOIN onto the smaller arm so a false filter short-circuits the join.
    run_sql("""
        DROP TABLE IF EXISTS ss53124_chunk, ss53124_toast, ss53124_dim, ss53124_empty;
        CREATE TABLE ss53124_chunk (id int, grp int, val bigint, payload text);
        INSERT INTO ss53124_chunk
        SELECT g, g % 16, g * 3, 'p_' || g::text FROM generate_series(1, 2048) AS g;
        CREATE TABLE ss53124_toast (id int, big_txt text);
        INSERT INTO ss53124_toast
        SELECT g, CASE WHEN g % 3 = 0 THEN repeat('toast_payload_' || g::text || '_', 250)
                       ELSE 'short_' || g::text END
        FROM generate_series(1, 240) AS g;
        CREATE TABLE ss53124_dim (id int, s text);
        INSERT INTO ss53124_dim VALUES (1, ''), (2, 'normal_ascii'), (3, 'inline12');
        CREATE TABLE ss53124_empty (k int);
        ANALYZE ss53124_chunk, ss53124_toast, ss53124_dim, ss53124_empty;
    """)
    fast_timeout_setup = verify_setup + "SET statement_timeout = 3000;\n"

    # #359: STABLE ts_match_tt(text, text) over two 1-row SINGLE broadcasts
    assert_parity(
        'sqlsmith_53124_359_single_broadcast_stable_const_fastpath',
        "SELECT ref_0.id, ref_0.val, 69 "
        "FROM ss53124_chunk AS ref_0 "
        "WHERE (SELECT s FROM ss53124_dim ORDER BY id LIMIT 1 OFFSET 1) "
        "   @@ (SELECT big_txt FROM ss53124_toast WHERE id = 6 LIMIT 1);",
        expect_yaap=True,
        extra_setup=fast_timeout_setup,
        workers_list=(1, 2),
    )

    # #358: chained 1-row + 0-row (NULL) SINGLE broadcasts + STABLE get_current_ts_config /
    # concat_ws (PgArrayConstructFunction) / to_tsvector(text)
    assert_parity(
        'sqlsmith_53124_358_chained_single_null_and_variadic_const_fastpath',
        "SELECT ref_0.id, ref_0.val "
        "FROM ss53124_chunk AS ref_0 "
        "WHERE pg_catalog.to_tsquery("
        "  pg_catalog.get_current_ts_config(),"
        "  pg_catalog.concat_ws("
        "    (SELECT max(s) FROM ss53124_dim),"
        "    (SELECT k FROM ss53124_empty LIMIT 1)"
        "  )) @@ pg_catalog.to_tsvector("
        "    (SELECT big_txt FROM ss53124_toast WHERE id = 6 LIMIT 1)"
        "  ) LIMIT 159;",
        expect_yaap=True,
        extra_setup=fast_timeout_setup,
        workers_list=(1, 2),
    )

    # #360: single-only IS NULL filter over expensive non-equi INNER JOIN pushed
    # onto the smaller arm (ss53124_toast, 240 rows) so 0-row build short-circuits.
    sql_360 = (
        "SELECT ref_0.grp, ref_1.id "
        "FROM ss53124_chunk AS ref_0 "
        "INNER JOIN ss53124_toast AS ref_1 ON (ref_1.big_txt @@ ref_0.payload) "
        "WHERE (SELECT grp FROM ss53124_chunk ORDER BY id LIMIT 1 OFFSET 75) IS NULL "
        "LIMIT 73;"
    )
    assert_parity(
        'sqlsmith_53124_360_single_only_filter_pushdown_below_inner_join',
        sql_360,
        expect_yaap=True,
        extra_setup=fast_timeout_setup,
        workers_list=(1, 2),
    )
    exp_360 = checked_sql(
        setup_prefix(workers=1, enabled=True, extra=fast_timeout_setup)
        + "EXPLAIN (COSTS OFF) " + sql_360
    )
    if 'HASH_JOIN' not in exp_360 or 'type=SINGLE' not in exp_360:
        raise AssertionError(f'sqlsmith_53124_360 unexpected plan:\n{exp_360}')
    # Verify INNER JOIN sits above SINGLE join (pushed into the smaller join arm).
    inner_pos = exp_360.find('type=INNER')
    single_pos = exp_360.find('type=SINGLE')
    if inner_pos == -1 or single_pos == -1 or inner_pos > single_pos:
        raise AssertionError(
            f'sqlsmith_53124_360 expected JOIN_SINGLE pushed below INNER JOIN:\n{exp_360}'
        )
    print('[PASS] sqlsmith_53124_360_explain_single_pushed_below_inner', flush=True)

    # Nightly SQLsmith run 53165054078 (#365, #366, #367, #371):
    # - #365: zero-width TupleDataCollection (0-key SINGLE hash join) must not trip
    #   debug YAAP_ASSERT(row_width > 0).
    # - #366 / #367: RelabelType over BoundLetExpression (CAST(NULLIF(subq_bpchar_n, NULL) AS bpchar))
    #   must preserve unconstrained BPCHAR root output schema across LogicalPlanner::Normalize.
    # - #371: local hash aggregate TDC grow under tight 16MB spill budget with wide TOAST
    #   strings + LATERAL fanout must sub-batch and flush/spill instead of hitting 53200 OOM.
    run_sql("""
        DROP TABLE IF EXISTS ss53165_bp, ss53165_toast, ss53165_fan;
        CREATE TABLE ss53165_bp (id int, b10 char(10), b25 char(25));
        INSERT INTO ss53165_bp VALUES
          (1, 'Brand#12', 'AFRICA'),
          (2, 'Brand#34', 'AMERICA'),
          (3, NULL, 'ASIA');
        CREATE TABLE ss53165_toast (k int, big_txt text);
        INSERT INTO ss53165_toast
        SELECT g,
               CASE WHEN g % 5 = 0 THEN NULL
                    ELSE repeat('toast_row_' || g::text || '_', 350)
               END
        FROM generate_series(1, 200) AS g;
        CREATE TABLE ss53165_fan (val int);
        INSERT INTO ss53165_fan SELECT generate_series(1, 200);
        ANALYZE ss53165_bp, ss53165_toast, ss53165_fan;
    """)

    assert_parity(
        'sqlsmith_53165_365_zero_key_single_hash_join_scalar_null',
        'SELECT (SELECT NULL) AS c0;',
        expect_yaap=True,
        extra_setup=verify_setup,
        workers_list=(1, 2),
    )
    assert_parity(
        'sqlsmith_53165_365_zero_key_single_hash_join_avg_over_table',
        'SELECT (SELECT pg_catalog.avg(id) FROM ss53165_bp WHERE id < 0) AS c0 '
        'FROM ss53165_bp ORDER BY id;',
        expect_yaap=True,
        extra_setup=verify_setup,
        workers_list=(1, 2),
    )
    assert_parity(
        'sqlsmith_53165_366_relabel_nullif_subquery_bpchar_typmod',
        'SELECT CAST(NULLIF((SELECT b10 FROM ss53165_bp ORDER BY id LIMIT 1), NULL) AS bpchar) AS c0;',
        expect_yaap=True,
        extra_setup=verify_setup,
        workers_list=(1, 2),
    )
    assert_parity(
        'sqlsmith_53165_367_relabel_nullif_case_subquery_bpchar_typmod',
        'SELECT id, CAST(NULLIF(CASE WHEN (SELECT NULL) >= NULL THEN b25 ELSE b25 END, NULL) AS bpchar) AS c1 '
        'FROM ss53165_bp ORDER BY id;',
        expect_yaap=True,
        extra_setup=verify_setup,
        workers_list=(1, 2),
    )
    spill_16mb_setup = verify_setup + "SET pg_yaap.memory_limit = '16';\n"
    assert_parity(
        'sqlsmith_53165_371_wide_toast_distinct_lateral_16mb_spill',
        'SELECT DISTINCT ref_0.k, ref_0.big_txt '
        'FROM ss53165_toast AS ref_0, '
        '     LATERAL (SELECT ref_1.val, ref_0.big_txt AS c2 '
        '              FROM ss53165_fan AS ref_1 '
        '              WHERE ref_0.big_txt IS NOT NULL '
        '              LIMIT 93) AS subq_0 '
        'WHERE subq_0.c2 IS NOT NULL '
        'ORDER BY ref_0.k;',
        expect_yaap=True,
        extra_setup=spill_16mb_setup,
        workers_list=(1, 2, 4),
    )


def test_pr364_cse_eager_agg_stats_fixes():
    """PR #364 regressions: folded date+interval selectivity, CSE hoisting, and LIMIT $1 guard."""
    import re
    verify_setup = "SET pg_yaap.verify_optimizer = on;\n"
    checked_sql(f"""
        SET search_path TO {SCHEMA}, public;
        DROP TABLE IF EXISTS pr364_orders, pr364_div CASCADE;
        CREATE TABLE pr364_orders (id int, o_orderdate date, val numeric(10, 2));
        INSERT INTO pr364_orders
        SELECT g, date '1993-01-01' + ((g % 1825) * interval '1 day')::interval,
               ((g % 100) + 1)::numeric(10, 2)
        FROM generate_series(1, 10000) AS g;
        CREATE TABLE pr364_div (id int, k int);
        INSERT INTO pr364_div VALUES (0, 1), (1, 1), (2, 2);
        ANALYZE pr364_orders, pr364_div;
    """)

    # 1. Folded date + interval range filter must use PG histogram CDF instead of 0.20 fallback.
    date_range_sql = (
        "SELECT sum(val) FROM pr364_orders "
        "WHERE o_orderdate >= date '1993-10-01' "
        "  AND o_orderdate < date '1993-10-01' + interval '3' month;"
    )
    assert_parity(
        'pr364_folded_date_interval_range_parity',
        date_range_sql,
        expect_yaap=True,
        extra_setup=verify_setup,
        workers_list=(1, 2),
    )
    exp_date = checked_sql(
        setup_prefix(workers=1, enabled=True, extra=verify_setup)
        + "EXPLAIN (COSTS OFF) " + date_range_sql
    )
    m_rows = re.search(r'TABLE_SCAN \[rows=(\d+),[^\]]*table=pr364_orders', exp_date)
    if not m_rows:
        raise AssertionError(f'pr364_folded_date_interval expected TABLE_SCAN rows:\n{exp_date}')
    est_rows = int(m_rows.group(1))
    # Actual count is ~504 / 10000 (3 months out of 5 years); broken 0.20 fallback estimates ~1700.
    if not (200 <= est_rows <= 900):
        raise AssertionError(
            f'pr364_folded_date_interval expected histogram est_rows in [200, 900], got {est_rows}:\n{exp_date}'
        )
    print(f'[PASS] pr364_folded_date_interval_histogram_selectivity (est_rows={est_rows})', flush=True)

    # 2. CSE hoists shared arithmetic/aggregate subplan across INNER + SINGLE join (Q15 shape).
    q15_shape_sql = (
        "WITH rev AS ("
        "  SELECT id % 50 AS k, sum(val * (1 - 0.10)) AS total_rev "
        "  FROM pr364_orders "
        "  WHERE o_orderdate >= date '1993-10-01' "
        "    AND o_orderdate < date '1993-10-01' + interval '3' month "
        "  GROUP BY id % 50"
        ") "
        "SELECT r1.k, r1.total_rev "
        "FROM rev r1 "
        "WHERE r1.total_rev = (SELECT max(r2.total_rev) FROM rev r2) "
        "ORDER BY r1.k;"
    )
    assert_parity(
        'pr364_cse_q15_shape_parity',
        q15_shape_sql,
        expect_yaap=True,
        extra_setup=verify_setup,
        workers_list=(1, 2),
    )
    exp_q15 = checked_sql(
        setup_prefix(workers=1, enabled=True, extra=verify_setup)
        + "EXPLAIN (COSTS OFF) " + q15_shape_sql
    )
    if 'MATERIALIZED_CTE' not in exp_q15 or exp_q15.count('table=pr364_orders') != 1:
        raise AssertionError(
            f'pr364_cse_q15_shape expected single scan via MATERIALIZED_CTE:\n{exp_q15}'
        )
    print('[PASS] pr364_cse_q15_shape_single_scan_cte', flush=True)

    # 3. Parameterized LIMIT $1 must NOT hoist a throwing common subplan above LIMIT $1.
    prep_lim_union_sql = (
        "SET plan_cache_mode = force_generic_plan;\n"
        "PREPARE p_pr364_lim_u(int) AS "
        "(SELECT k FROM (SELECT k, sum(100 / id) AS s FROM pr364_div GROUP BY k) a LIMIT $1) "
        "UNION ALL "
        "(SELECT k FROM (SELECT k, sum(100 / id) AS s FROM pr364_div GROUP BY k) b LIMIT $1);\n"
        "EXPLAIN (COSTS OFF) EXECUTE p_pr364_lim_u(0);\n"
        "DEALLOCATE p_pr364_lim_u;\n"
    )
    exp_lim_u = checked_sql(
        setup_prefix(workers=1, enabled=True, extra=verify_setup) + prep_lim_union_sql
    )
    if 'MATERIALIZED_CTE' in exp_lim_u:
        raise AssertionError(
            f'pr364_param_limit_no_hoist unexpectedly hoisted throwing subplan above LIMIT $1:\n{exp_lim_u}'
        )
    print('[PASS] pr364_param_limit_no_throwing_cse_hoist', flush=True)


def test_post_pr375_depgify_audit_fixes():
    """Post-PR #375 anti-PG-drift architectural fixes:
    1. Per-column attstattarget -> ColumnStats::stats_sample_rows (PG 15-19 compat).
    2. Strict BoundLetExpression return_type == body->return_type invariant across
       CollateExpr, CastOrAdoptType (COALESCE/CASE NULL), CoerceLagLeadArgs, and RelabelType.
    3. DuckDB-style PushInnerJoinsBelowLeftJoins (no PG error-order veto on selective
       INNER JOIN below filtered LEFT JOIN) and generalized set-op (INTERSECT/EXCEPT)
       filter pushdown with representation-injective type safety.
    """
    verify_setup = "SET pg_yaap.verify_optimizer = on;\n"
    checked_sql(f"""
        SET search_path TO {SCHEMA}, public;
        DROP TABLE IF EXISTS depg375_a, depg375_b, depg375_c,
                             depg375_set1, depg375_set2,
                             depg375_repr1, depg375_repr2 CASCADE;
        CREATE TABLE depg375_a (id int, k int, s text, b10 char(10));
        ALTER TABLE depg375_a ALTER COLUMN k SET STATISTICS 500;
        INSERT INTO depg375_a
        SELECT g, g % 40, 'str_' || g::text, ('B' || (g % 9)::text)::char(10)
        FROM generate_series(1, 400) AS g;

        CREATE TABLE depg375_b (id int, k int, flag int);
        INSERT INTO depg375_b
        SELECT g, (g % 20) * 2, g % 3
        FROM generate_series(1, 200) AS g;

        CREATE TABLE depg375_c (k int, tag text);
        INSERT INTO depg375_c VALUES (2, 'two'), (6, 'six');

        CREATE TABLE depg375_set1 (id int, s text);
        INSERT INTO depg375_set1 VALUES
          (1, 'alpha_1'), (2, 'alpha_2'), (3, 'beta_3'), (4, NULL), (NULL, 'alpha_null');
        CREATE TABLE depg375_set2 (id int, s text);
        INSERT INTO depg375_set2 VALUES
          (2, 'alpha_2'), (3, 'beta_3'), (5, 'alpha_5'), (NULL, 'alpha_null');

        CREATE TABLE depg375_repr1 (
          f float8,
          n numeric,
          iv interval,
          ch char(4)
        );
        INSERT INTO depg375_repr1 VALUES
          ('-0.0'::float8, '1.0'::numeric, interval '1 month', 'ab  '),
          ('0.0'::float8, '1.00'::numeric, interval '30 days', 'ab'),
          ('2.5'::float8, '2.50'::numeric, interval '2 months', 'cd  ');

        CREATE TABLE depg375_repr2 (
          f float8,
          n numeric,
          iv interval,
          ch char(4)
        );
        INSERT INTO depg375_repr2 VALUES
          ('2.5'::float8, '2.5'::numeric, interval '60 days', 'cd');

        ANALYZE depg375_a, depg375_b, depg375_c,
                depg375_set1, depg375_set2, depg375_repr1, depg375_repr2;
    """)

    # 1. Per-column ALTER TABLE ... SET STATISTICS 500 + join/eager-agg under verify_optimizer=on
    assert_parity(
        'depg375_per_col_stattarget_join_agg',
        'SELECT c.tag, count(*), sum(a.id) '
        'FROM depg375_a a INNER JOIN depg375_c c ON a.k = c.k '
        'GROUP BY c.tag ORDER BY c.tag;',
        expect_yaap=True,
        extra_setup=verify_setup,
        workers_list=(1, 2),
    )

    # 2. BoundLetExpression invariant across CollateExpr, CastOrAdoptType, CoerceLagLeadArgs, RelabelType
    assert_parity(
        'depg375_collate_over_bound_let_nullif_sublink',
        'SELECT a.id, '
        '       (NULLIF((SELECT s FROM depg375_a ORDER BY id LIMIT 1), \'none\') COLLATE "C") < '
        '       (a.s COLLATE "C") AS cmp '
        'FROM depg375_a a WHERE a.id <= 10 ORDER BY a.id;',
        expect_yaap=True,
        extra_setup=verify_setup,
        workers_list=(1, 2),
    )
    assert_parity(
        'depg375_coalesce_untyped_null_with_bound_let_bpchar',
        'SELECT a.id, '
        '       COALESCE(NULL, NULLIF((SELECT b10 FROM depg375_a ORDER BY id LIMIT 1), \'Z\'::char(10)))::bpchar AS v '
        'FROM depg375_a a WHERE a.id <= 8 ORDER BY a.id;',
        expect_yaap=True,
        extra_setup=verify_setup,
        workers_list=(1, 2),
    )
    assert_parity(
        'depg375_window_lag_default_bound_let_sublink',
        'SELECT a.id, '
        '       pg_catalog.lag(a.k, 1, NULLIF((SELECT min(k) FROM depg375_c), -1)) '
        '         OVER (ORDER BY a.id) AS prev_k '
        'FROM depg375_a a WHERE a.id <= 12 ORDER BY a.id;',
        expect_yaap=True,
        extra_setup=verify_setup,
        workers_list=(1, 2),
    )

    # 3a. Selective INNER JOIN with checked arithmetic (`a.k + 1 = c.k`) pushes below
    #     unfiltered LEFT JOIN, while anti-join (`WHERE b.id IS NULL`) excluding zero
    #     denominators preserves division-by-zero safety (matching DuckDB == PG).
    unfiltered_lj_sql = (
        'SELECT a.id, b.flag, c.tag '
        'FROM depg375_a a '
        'LEFT JOIN depg375_b b ON a.k = b.k '
        'INNER JOIN depg375_c c ON a.k = c.k AND (a.k + 1) > 0 '
        'ORDER BY a.id, b.id NULLS LAST;'
    )
    assert_parity(
        'depg375_push_throwing_inner_below_unfiltered_left_join',
        unfiltered_lj_sql,
        expect_yaap=True,
        extra_setup=verify_setup,
        workers_list=(1, 2),
    )
    exp_unfiltered_lj = checked_sql(
        setup_prefix(workers=1, enabled=True, extra=verify_setup)
        + 'EXPLAIN (COSTS OFF) ' + unfiltered_lj_sql
    )
    left_pos = exp_unfiltered_lj.find('type=LEFT')
    inner_pos = exp_unfiltered_lj.find('type=INNER')
    if left_pos == -1 or inner_pos == -1 or left_pos > inner_pos:
        raise AssertionError(
            f'depg375 expected selective INNER JOIN pushed below unfiltered LEFT JOIN:\n{exp_unfiltered_lj}'
        )
    print('[PASS] depg375_explain_inner_pushed_below_unfiltered_left', flush=True)

    assert_parity(
        'depg375_anti_filtered_left_join_guards_throwing_inner_join',
        'SELECT sub.id, c.tag '
        'FROM (SELECT a.id, a.k FROM depg375_a a LEFT JOIN depg375_b b ON a.k = b.k WHERE b.id IS NULL) sub '
        'INNER JOIN depg375_c c ON (100 / sub.k) > c.k '
        'ORDER BY sub.id, c.k;',
        expect_yaap=True,
        extra_setup=verify_setup,
        workers_list=(1, 2),
    )

    # 3b. Generalized INTERSECT / EXCEPT filter pushdown on injective types (INT, TEXT)
    setop_push_sql = (
        "SELECT id, s FROM ("
        "  SELECT id, s FROM depg375_set1 "
        "  INTERSECT "
        "  SELECT id, s FROM depg375_set2"
        ") u "
        "WHERE s LIKE 'alpha_%' "
        "  AND COALESCE(id, -99) IN (2, -99) "
        "  AND CASE WHEN id IS NULL THEN true ELSE id >= 2 END "
        "ORDER BY id NULLS LAST;"
    )
    assert_parity(
        'depg375_setop_intersect_complex_filter_pushdown',
        setop_push_sql,
        expect_yaap=True,
        extra_setup=verify_setup,
        workers_list=(1, 2),
    )
    exp_setop = checked_sql(
        setup_prefix(workers=1, enabled=True, extra=verify_setup)
        + 'EXPLAIN (COSTS OFF) ' + setop_push_sql
    )
    if 'FILTER [' in exp_setop.split('HASH_JOIN')[0]:
        raise AssertionError(
            f'depg375 expected complex INT/TEXT predicates pushed below INTERSECT join:\n{exp_setop}'
        )
    print('[PASS] depg375_explain_setop_complex_filter_pushed', flush=True)

    # 3c. Representation-equivalence safety on EXCEPT over INTERVAL / NUMERIC / FLOAT8 / BPCHAR:
    #     equivalent values ('1 mon' vs '30 days', '1.0' vs '1.00', '-0.0' vs '0.0') must
    #     deduplicate BEFORE representation-inspecting outer WHERE predicates run!
    assert_parity(
        'depg375_setop_except_interval_repr_safety',
        'SELECT count(*) FROM ('
        '  SELECT iv FROM depg375_repr1 EXCEPT SELECT iv FROM depg375_repr2'
        ') u WHERE extract(month from iv) = 0;',
        expect_yaap=True,
        extra_setup=verify_setup,
        workers_list=(1, 2),
    )
    assert_parity(
        'depg375_setop_except_numeric_scale_repr_safety',
        'SELECT count(*) FROM ('
        '  SELECT n FROM depg375_repr1 EXCEPT SELECT n FROM depg375_repr2'
        ') u WHERE length(n::text) = 4;',
        expect_yaap=True,
        extra_setup=verify_setup,
        workers_list=(1, 2),
    )
    assert_parity(
        'depg375_setop_except_float_numeric_bpchar_leaf_filter_parity',
        "SELECT count(*) FROM ("
        "  SELECT f, n, ch FROM depg375_repr1 EXCEPT SELECT f, n, ch FROM depg375_repr2"
        ") u WHERE f >= 0.0 AND ch = 'ab';",
        expect_yaap=True,
        extra_setup=verify_setup,
        workers_list=(1, 2),
    )
    assert_parity(
        'depg375_setop_except_all_interval_repr_safety',
        'SELECT count(*) FROM ('
        '  SELECT iv FROM depg375_repr1 EXCEPT ALL SELECT iv FROM depg375_repr2'
        ') u WHERE extract(month from iv) = 0;',
        expect_yaap=True,
        extra_setup=verify_setup,
        workers_list=(1, 2),
    )
    assert_parity(
        'depg375_setop_except_all_throwing_filter_zero_repeat_safety',
        'SELECT k FROM ('
        '  SELECT k FROM depg375_a WHERE id <= 60 '
        '  EXCEPT ALL '
        '  SELECT k FROM depg375_b WHERE k = 0'
        ') u WHERE (100 / k) > 2 ORDER BY k LIMIT 10;',
        expect_yaap=True,
        extra_setup=verify_setup,
        workers_list=(1, 2),
    )
    assert_parity(
        'depg375_self_join_table_index_runtime_and_topn_filter',
        'SELECT a1.id, a1.k, a2.s '
        'FROM depg375_a a1 '
        'INNER JOIN depg375_a a2 ON a1.k = a2.id '
        'WHERE a2.id <= 12 '
        'ORDER BY a1.id ASC '
        'LIMIT 8;',
        expect_yaap=True,
        extra_setup=verify_setup,
        workers_list=(1, 2),
    )

    # 4a. PR #376 review fix 1: Single-byte database (LATIN1) BPCHAR(1) CollateExpr,
    #     RelabelType, CoerceToDomain, and BoundLetExpression across INT8 ("C") <-> STRING
    #     (deterministic ICU) storage banks under verify_optimizer = on.
    latin1_db = f'yaap_latin1_376_{os.getpid()}'
    checked_sql(f'DROP DATABASE IF EXISTS {latin1_db};')
    checked_sql(
        f"CREATE DATABASE {latin1_db} ENCODING 'LATIN1' "
        f"LC_COLLATE 'C' LC_CTYPE 'C' TEMPLATE template0;"
    )
    try:
        latin1_base = [
            PSQL, '-X', '-U', PGUSER, '-h', PGHOST, '-p', PGPORT, '-d', latin1_db,
            '-qAtF', '\t', '-R', '\x1e', '-P', 'null=<<NULL>>', '-P', 'pager=off',
            '-v', 'ON_ERROR_STOP=1',
        ]

        def latin1_sql(sql_txt):
            r = subprocess.run(latin1_base, input=sql_txt, text=True, capture_output=True, timeout=30)
            if r.returncode != 0:
                raise RuntimeError(f'latin1_db psql failed:\n{r.stderr}\nSQL:\n{sql_txt}')
            return r.stdout

        latin1_sql("""
            CREATE COLLATION det_icu_376 (provider = icu, locale = 'und', deterministic = true);
            CREATE DOMAIN dom_c1_c AS char(1) COLLATE "C";
            CREATE DOMAIN dom_c1_icu AS char(1) COLLATE det_icu_376;
            CREATE TABLE sb_bp1 (
                id int,
                c_c char(1) COLLATE "C",
                c_icu char(1) COLLATE det_icu_376,
                d_icu dom_c1_icu
            );
            INSERT INTO sb_bp1 VALUES
                (1, 'a', 'A', 'A'),
                (2, 'B', 'b', 'b'),
                (3, ' ', ' ', ' '),
                (4, 'z', 'z', 'z'),
                (5, NULL, 'x', 'x');
            ANALYZE sb_bp1;
        """)
        for qname, qsql in (
            (
                'pr376_sb_bpchar1_col_c_to_icu_and_back',
                'SELECT id, '
                '       (c_c COLLATE det_icu_376) AS to_icu, '
                '       (c_icu COLLATE "C") AS to_c, '
                '       ((c_icu COLLATE "C") = c_c) AS eq_c, '
                '       ((c_c COLLATE det_icu_376) < c_icu) AS lt_icu, '
                '       ((c_icu)::dom_c1_c) AS via_dom, '
                '       ((d_icu)::char(1) COLLATE "C") AS relabel_to_c '
                'FROM sb_bp1 ORDER BY id;',
            ),
            (
                'pr376_sb_bpchar1_bound_let_both_collate_directions',
                'SELECT id, '
                '       (NULLIF((SELECT c_c FROM sb_bp1 WHERE id = 1), \'!\'::char(1)) COLLATE det_icu_376) AS let_to_icu, '
                '       (NULLIF((SELECT c_icu FROM sb_bp1 WHERE id = 2), \'!\'::char(1)) COLLATE "C") AS let_to_c, '
                '       (\'m\'::char(1) COLLATE det_icu_376) AS const_to_icu '
                'FROM sb_bp1 ORDER BY id;',
            ),
        ):
            pg_pref = f"LOAD {quote(LIBRARY)};\nSET pg_yaap.enabled = off;\n"
            pg_out = latin1_sql(pg_pref + qsql)
            for w in (1, 2):
                pref = (
                    f"LOAD {quote(LIBRARY)};\n"
                    "SET pg_yaap.enabled = on;\n"
                    "SET pg_yaap.routing_mode = 'force';\n"
                    "SET pg_yaap.verify_optimizer = on;\n"
                    f"SET pg_yaap.parallel_max_workers = {w};\n"
                )
                exp_a = latin1_sql(pref + 'EXPLAIN (COSTS OFF) ' + qsql)
                if 'Planner: YAAP optimizer' not in exp_a:
                    raise AssertionError(f'{qname} (workers={w}) fell back to PG:\n{exp_a}')
                act_a = latin1_sql(pref + qsql)
                if act_a != pg_out:
                    raise AssertionError(
                        f'{qname} (workers={w}) mismatch:\nPG:\n{pg_out}\nYAAP:\n{act_a}'
                    )
            print(f'[PASS] {qname}', flush=True)
    finally:
        checked_sql(f'DROP DATABASE IF EXISTS {latin1_db};')

    # 4b. PR #376 review fix 2: Mixed-typmod BPCHAR OR / SAOP index scan ($1::char(2) OR
    #     'abcdef'::char(6), $1::char(2) OR $2::char(6), $1::bpchar OR $2::char(6)) under
    #     both custom and force_generic_plan without spurious 22001 truncation or wrong keys.
    checked_sql(f"""
        SET search_path TO {SCHEMA}, public;
        DROP TABLE IF EXISTS depg376_idx_bp CASCADE;
        CREATE TABLE depg376_idx_bp (id int, ch char(8), pad text);
        INSERT INTO depg376_idx_bp
        SELECT g,
               CASE
                   WHEN g = 7 THEN 'ab'::char(8)
                   WHEN g = 19 THEN 'abcdef'::char(8)
                   WHEN g = 31 THEN 'xy'::char(8)
                   WHEN g = 43 THEN 'longval'::char(8)
                   ELSE ('k' || lpad(g::text, 5, '0'))::char(8)
               END,
               repeat('p', 220)
        FROM generate_series(1, 1200) AS g;
        CREATE INDEX depg376_idx_bp_ch_idx ON depg376_idx_bp (ch);
        VACUUM ANALYZE depg376_idx_bp;
    """)
    for plan_mode in ('force_custom_plan', 'force_generic_plan'):
        mode_setup = verify_setup + f'SET plan_cache_mode = {plan_mode};\n'
        prep_bp_idx_sql = (
            "PREPARE p376_bp_const(char(2)) AS "
            "SELECT id, rtrim(ch) FROM depg376_idx_bp "
            "WHERE ch = $1 OR ch = 'abcdef'::char(6) ORDER BY id;\n"
            "PREPARE p376_bp_two(char(2), char(6)) AS "
            "SELECT id, rtrim(ch) FROM depg376_idx_bp "
            "WHERE ch = $1 OR ch = $2 ORDER BY id;\n"
            "PREPARE p376_bp_unc(bpchar, char(6)) AS "
            "SELECT id, rtrim(ch) FROM depg376_idx_bp "
            "WHERE ch = $1 OR ch = $2 ORDER BY id;\n"
        )
        exec_bp_idx_sql = (
            "EXECUTE p376_bp_const('ab');\n"
            "EXECUTE p376_bp_two('xy', 'abcdef');\n"
            "EXECUTE p376_bp_unc('longval', 'ab');\n"
            "DEALLOCATE ALL;\n"
        )
        pg_bp_out = checked_sql(
            setup_prefix(workers=1, enabled=False, extra=f'SET plan_cache_mode = {plan_mode};\n')
            + prep_bp_idx_sql + exec_bp_idx_sql
        )
        exp_bp = checked_sql(
            setup_prefix(workers=1, enabled=True, extra=mode_setup)
            + prep_bp_idx_sql
            + "EXPLAIN (COSTS OFF) EXECUTE p376_bp_const('ab');\n"
            + "EXPLAIN (COSTS OFF) EXECUTE p376_bp_two('xy', 'abcdef');\n"
            + "EXPLAIN (COSTS OFF) EXECUTE p376_bp_unc('longval', 'ab');\n"
            + "DEALLOCATE ALL;\n"
        )
        if exp_bp.count('Planner: YAAP optimizer') != 3:
            raise AssertionError(f'pr376_mixed_typmod_bpchar_idx ({plan_mode}) fell back:\n{exp_bp}')
        if 'INDEX_SCAN' not in exp_bp and 'BITMAP_HEAP_SCAN' not in exp_bp:
            raise AssertionError(
                f'pr376_mixed_typmod_bpchar_idx ({plan_mode}) did not choose index path:\n{exp_bp}'
            )
        yaap_bp_out = checked_sql(
            setup_prefix(workers=2, enabled=True, extra=mode_setup)
            + prep_bp_idx_sql + exec_bp_idx_sql
        )
        if yaap_bp_out != pg_bp_out:
            raise AssertionError(
                f'pr376_mixed_typmod_bpchar_idx ({plan_mode}) mismatch:\n'
                f'PG:\n{pg_bp_out}\nYAAP:\n{yaap_bp_out}'
            )
        print(f'[PASS] pr376_mixed_typmod_bpchar_idx_{plan_mode}', flush=True)

    # 4c. PR #376 review fix 4: Parameterized INTERSECT / EXCEPT filter pushdown under
    #     force_generic_plan pushes $1 and SQLValueFunction below set-op join while keeping
    #     representation-inspecting predicates on non-injective types above DISTINCT.
    generic_setup = verify_setup + 'SET plan_cache_mode = force_generic_plan;\n'
    prep_setop_param_sql = (
        "PREPARE p376_setop_push(int, text) AS "
        "SELECT id, s FROM ("
        "  SELECT id, s FROM depg375_set1 "
        "  INTERSECT "
        "  SELECT id, s FROM depg375_set2"
        ") u "
        "WHERE id >= $1 AND s <> $2 AND current_user IS NOT NULL "
        "ORDER BY id;\n"
        "PREPARE p376_setop_iv_repr(int) AS "
        "SELECT count(*) FROM ("
        "  SELECT iv FROM depg375_repr1 EXCEPT SELECT iv FROM depg375_repr2"
        ") u WHERE extract(month from iv) = $1;\n"
    )
    exec_setop_param_sql = (
        "EXECUTE p376_setop_push(2, 'none');\n"
        "EXECUTE p376_setop_iv_repr(0);\n"
        "DEALLOCATE ALL;\n"
    )
    pg_sp_out = checked_sql(
        setup_prefix(workers=1, enabled=False, extra='SET plan_cache_mode = force_generic_plan;\n')
        + prep_setop_param_sql + exec_setop_param_sql
    )
    exp_sp_push = checked_sql(
        setup_prefix(workers=1, enabled=True, extra=generic_setup)
        + prep_setop_param_sql
        + "EXPLAIN (COSTS OFF) EXECUTE p376_setop_push(2, 'none');\n"
        + "DEALLOCATE ALL;\n"
    )
    if 'Planner: YAAP optimizer' not in exp_sp_push:
        raise AssertionError(f'pr376_setop_generic_param_push fell back:\n{exp_sp_push}')
    if 'FILTER [' in exp_sp_push.split('HASH_JOIN')[0]:
        raise AssertionError(
            f'pr376_setop_generic_param_push expected $1/$2/current_user pushed below INTERSECT:\n{exp_sp_push}'
        )
    yaap_sp_out = checked_sql(
        setup_prefix(workers=2, enabled=True, extra=generic_setup)
        + prep_setop_param_sql + exec_setop_param_sql
    )
    if yaap_sp_out != pg_sp_out:
        raise AssertionError(
            f'pr376_setop_generic_param_push mismatch:\nPG:\n{pg_sp_out}\nYAAP:\n{yaap_sp_out}'
        )
    print('[PASS] pr376_setop_generic_param_pushdown_and_repr_safety', flush=True)


if __name__ == '__main__':
    main()
