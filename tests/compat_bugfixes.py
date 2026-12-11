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
        f"SET pg_yaap.parallel_max_workers = {workers};\n"
        f"SET pg_yaap.jit = {'auto' if jit_deform else 'off'};\n"
        "SET pg_yaap.memory_limit = '256MB';\n"
        "SET statement_timeout = '15s';\n"
        + extra
    )


def assert_parity(name, query, expect_yaap=True, extra_setup='', test_jit_modes=False, workers_list=(1, 4)):
    expected = checked_sql(setup_prefix(workers=1, enabled=False, extra=extra_setup) + query)
    jit_modes = (True, False) if test_jit_modes else (True,)
    for jit_deform in jit_modes:
        for workers in workers_list:
            exp_res = checked_sql(
                setup_prefix(workers=workers, enabled=True, jit_deform=jit_deform, extra=extra_setup)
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
                setup_prefix(workers=workers, enabled=True, jit_deform=jit_deform, extra=extra_setup)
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


def assert_error(name, query, expected_substr, expect_yaap=None, extra_setup='', workers_list=(1, 4)):
    for workers in workers_list:
        if expect_yaap is not None:
            exp_res = checked_sql(
                setup_prefix(workers=workers, enabled=True, extra=extra_setup)
                + f'EXPLAIN (COSTS OFF) {query}'
            )
            has_yaap = 'Planner: YAAP optimizer' in exp_res
            if expect_yaap and not has_yaap:
                raise AssertionError(f'{name} (workers={workers}) fell back to PG:\n{exp_res}')
            if not expect_yaap and has_yaap:
                raise AssertionError(f'{name} (workers={workers}) planned by YAAP:\n{exp_res}')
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
    run_sql(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE;")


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
    assert_parity(
        'bug4_scientific_and_underscores_num_12_2',
        'SELECT id, txt::numeric(12, 2) FROM t_num_parse WHERE id IN (1, 2, 3, 4, 5, 6, 10) ORDER BY id;',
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
    assert_parity(
        'bug4_exponent_underscores_num_20_2',
        'SELECT id, txt::numeric(20, 2) FROM t_num_parse WHERE id = 9;',
        expect_yaap=True,
    )
    assert_error(
        'bug4_exponent_overflow_error',
        "SELECT ('0e99999999999' || '')::numeric FROM t_num_parse LIMIT 1;",
        'overflows numeric format',
        expect_yaap=True,
    )
    assert_error(
        'bug4_invalid_underscore_syntax',
        "SELECT ('1_.5' || '')::numeric FROM t_num_parse LIMIT 1;",
        'invalid input syntax',
        expect_yaap=True,
    )
    assert_error(
        'bug4_trailing_garbage_syntax',
        "SELECT ('0e99999999999abc' || '')::numeric FROM t_num_parse LIMIT 1;",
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
CREATE TABLE t_coll (
  id int,
  grp int,
  s_nd text COLLATE nd_ci,
  s_icu text COLLATE "en-US-x-icu"
);
CREATE TABLE t_coll_r (
  id int,
  s_nd text COLLATE nd_ci,
  s_icu text COLLATE "en-US-x-icu"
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
        print('ALL BUGFIX CHECKS PASSED', flush=True)
    finally:
        teardown_schema()


if __name__ == '__main__':
    main()
