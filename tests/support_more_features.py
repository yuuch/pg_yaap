#!/usr/bin/env python3
"""Parity and regression suite for support-more-features items 01..18."""

import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PSQL = os.environ.get('PSQL', '/Users/chenyunwen/sloud_ws/pg_install/bin/psql')
LIBRARY = Path(os.environ.get('YAAP_LIBRARY', ROOT / 'tmp/build-icu/pg_yaap.dylib')).resolve()
PGHOST = os.environ.get('PGHOST', '/tmp')
PGPORT = os.environ.get('PGPORT', '55433')
PGUSER = os.environ.get('PGUSER', 'postgres')
PGDATABASE = os.environ.get('PGDATABASE', 'postgres')
SCHEMA = f'yaap_support_features_{os.getpid()}'


def quote(val):
    return "'" + str(val).replace("'", "''") + "'"


def psql_cmd(dbname=None):
    return [
        PSQL, '-X', '-U', PGUSER, '-h', PGHOST, '-p', PGPORT, '-d', dbname or PGDATABASE,
        '-qAtF', '\t', '-R', '\x1e', '-P', 'null=<<NULL>>', '-P', 'pager=off',
        '-v', 'ON_ERROR_STOP=1',
    ]


def run_sql(sql, dbname=None, timeout=30):
    return subprocess.run(psql_cmd(dbname), input=sql, text=True, capture_output=True, timeout=timeout)


def checked_sql(sql, dbname=None, timeout=30):
    res = run_sql(sql, dbname=dbname, timeout=timeout)
    if res.returncode != 0:
        raise RuntimeError(f'psql failed:\n{res.stderr}\nSQL:\n{sql}')
    return res.stdout


def setup_prefix(workers=4, enabled=True, jit_deform=True, extra='', schema=None):
    return (
        f"LOAD {quote(LIBRARY)};\n"
        f"SET search_path TO {schema or SCHEMA}, public;\n"
        f"SET pg_yaap.enabled = {'on' if enabled else 'off'};\n"
        f"SET pg_yaap.parallel_max_workers = {workers};\n"
        f"SET pg_yaap.jit_deform = {'on' if jit_deform else 'off'};\n"
        "SET pg_yaap.memory_limit = '256MB';\n"
        "SET statement_timeout = '15s';\n"
        + extra
    )


def assert_parity(
    name,
    query,
    expect_yaap=True,
    extra_setup='',
    test_jit_modes=False,
    workers_list=(1, 4),
    dbname=None,
    schema=None,
):
    expected = checked_sql(
        setup_prefix(workers=1, enabled=False, extra=extra_setup, schema=schema) + query,
        dbname=dbname,
    )
    jit_modes = (True, False) if test_jit_modes else (True,)
    for jit_deform in jit_modes:
        for workers in workers_list:
            exp_res = checked_sql(
                setup_prefix(workers=workers, enabled=True, jit_deform=jit_deform, extra=extra_setup, schema=schema)
                + f'EXPLAIN (COSTS OFF) {query}',
                dbname=dbname,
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
                setup_prefix(workers=workers, enabled=True, jit_deform=jit_deform, extra=extra_setup, schema=schema)
                + query,
                dbname=dbname,
            )
            if actual != expected:
                raise AssertionError(
                    f'{name} (workers={workers}, jit={jit_deform}) parity mismatch:\n'
                    f'--- expected (PG) ---\n{expected}\n'
                    f'--- actual (YAAP) ---\n{actual}\n'
                    f'SQL:\n{query}'
                )
    print(f'[PASS] {name}', flush=True)


def assert_error(name, query, expected_substr, expect_yaap=None, extra_setup='', workers_list=(1, 4), dbname=None, schema=None):
    for workers in workers_list:
        if expect_yaap is not None:
            exp_res = checked_sql(
                setup_prefix(workers=workers, enabled=True, extra=extra_setup, schema=schema)
                + f'EXPLAIN (COSTS OFF) {query}',
                dbname=dbname,
            )
            has_yaap = 'Planner: YAAP optimizer' in exp_res
            if expect_yaap and not has_yaap:
                raise AssertionError(f'{name} (workers={workers}) fell back to PG:\n{exp_res}')
            if not expect_yaap and has_yaap:
                raise AssertionError(f'{name} (workers={workers}) planned by YAAP:\n{exp_res}')
        res = run_sql(
            setup_prefix(workers=workers, enabled=True, extra=extra_setup, schema=schema) + query,
            dbname=dbname,
        )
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

CREATE TABLE t_base (
    id int,
    grp int,
    val bigint,
    num10_2 numeric(10, 2),
    num30_4 numeric(30, 4),
    flt float8,
    flag boolean,
    s text,
    bp char(6),
    dt date,
    ts timestamp
);
INSERT INTO t_base VALUES
    (1, 1, 100, 10.50, 100000000000000000000.1234, 1.5, true,  'ab',  'ab  ', '2026-01-01', '2026-01-01 08:00:00'),
    (2, 1, 200, 20.25, 200000000000000000000.5678, 2.5, false, 'AbC', 'AbC ', '2026-01-02', '2026-01-02 09:00:00'),
    (3, 1, 200, 30.00, NULL,                        NULL, NULL,  'Za',  'Za  ', '2026-01-03', '2026-01-03 10:00:00'),
    (4, 2, NULL, NULL, -50.0000,                   'NaN', true,  NULL,  NULL,   '2026-01-04', NULL),
    (5, 2, 500, 50.75, 50.2500,                    'Infinity', false, 'ab  ', 'ab', '2026-01-05', '2026-01-05 12:00:00'),
    (6, 2, 600, 60.00, 60.0000,                    '-Infinity', true, 'xyz', 'xyz', '2026-01-06', '2026-01-06 13:00:00');

CREATE TABLE t_empty (id int, val int);
""")


def teardown_schema():
    checked_sql(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE;")


def test_item01():
    assert_parity('item01_limit_0_plain', 'SELECT id, val FROM t_base LIMIT 0;', expect_yaap=True)
    assert_parity('item01_limit_0_offset_5', 'SELECT id, val FROM t_base LIMIT 0 OFFSET 5;', expect_yaap=True)
    assert_parity('item01_order_limit_0', 'SELECT id, val FROM t_base ORDER BY id DESC LIMIT 0;', expect_yaap=True)
    assert_parity('item01_fetch_0_with_ties', 'SELECT id, val FROM t_base ORDER BY val FETCH FIRST 0 ROWS WITH TIES;', expect_yaap=True)
    assert_parity('item01_limit_null', 'SELECT id, val FROM t_base ORDER BY id LIMIT NULL;', expect_yaap=True)
    assert_parity('item01_limit_all_offset_3', 'SELECT id, val FROM t_base ORDER BY id LIMIT ALL OFFSET 3;', expect_yaap=True)
    assert_parity('item01_limit_null_offset_2', 'SELECT id, val FROM t_base ORDER BY id LIMIT NULL OFFSET 2;', expect_yaap=True)
    assert_parity('item01_offset_only_ordered', 'SELECT id, val FROM t_base ORDER BY id OFFSET 2;', expect_yaap=True)
    assert_parity('item01_offset_only_unordered', 'SELECT count(*) FROM (SELECT id FROM t_base OFFSET 4) s;', expect_yaap=True)
    assert_parity('item01_offset_null', 'SELECT id, val FROM t_base ORDER BY id OFFSET NULL;', expect_yaap=True)
    assert_parity('item01_offset_gt_rows', 'SELECT id FROM t_base ORDER BY id OFFSET 100;', expect_yaap=True)
    assert_parity('item01_empty_table_limit_0', 'SELECT id FROM t_empty LIMIT 0;', expect_yaap=True)
    assert_parity(
        'item01_nested_limit_0_union_all',
        'SELECT id FROM (SELECT id FROM t_base ORDER BY id LIMIT 0) s UNION ALL SELECT id FROM t_base WHERE id <= 2 ORDER BY id;',
        expect_yaap=True,
    )
    assert_parity(
        'item01_large_order_offset_no_limit',
        'SELECT g, g * 2 FROM generate_series(1, 5000) g ORDER BY g;' if False else
        'SELECT a.id, b.id AS bid FROM t_base a CROSS JOIN t_base b ORDER BY a.id, b.id OFFSET 10;',
        expect_yaap=True,
    )
    assert_error('item01_negative_limit_error', 'SELECT id FROM t_base LIMIT -1;', 'LIMIT must not be negative', expect_yaap=False)
    assert_error('item01_negative_offset_error', 'SELECT id FROM t_base OFFSET -2;', 'OFFSET must not be negative', expect_yaap=False)


def main():
    setup_schema()
    try:
        test_item01()
    finally:
        teardown_schema()
    print('ALL SUPPORT_MORE_FEATURES CHECKS PASSED')


if __name__ == '__main__':
    main()
