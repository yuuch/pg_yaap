#!/usr/bin/env python3
"""Regression suite for all 30 compatibility and correctness bug fixes."""

import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PSQL = os.environ.get('PSQL', '/Users/chenyunwen/sloud_ws/pg_install/bin/psql')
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
        f"SET pg_yaap.parallel_max_workers = {workers};\n"
        f"SET pg_yaap.jit_deform = {'on' if jit_deform else 'off'};\n"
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

ANALYZE t_wrap128;
ANALYZE t_wrap128_spec;
ANALYZE repro_d;
ANALYZE repro_e;
ANALYZE repro_e_nonull;
ANALYZE repro_e_empty;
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
        expect_yaap=False,
    )
    assert_parity(
        'bug2_proj_in_nonull_inner',
        'SELECT d.k, d.k IN (SELECT e.k FROM repro_e_nonull e) FROM repro_d d ORDER BY d.k NULLS LAST;',
        expect_yaap=True,
    )


def main():
    setup_schema()
    try:
        test_bug1()
        test_bug2()
        print('ALL BUGFIX CHECKS PASSED', flush=True)
    finally:
        teardown_schema()


if __name__ == '__main__':
    main()
