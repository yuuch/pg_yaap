#!/usr/bin/env python3
"""Parity and regression suite for support-more-features items 01..18."""

import json
import os
import re
import socket
import struct
from decimal import Decimal
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PSQL = os.environ.get('PSQL', 'psql')
LIBRARY = Path(os.environ.get('YAAP_LIBRARY', ROOT / 'build/pg_yaap.dylib')).resolve()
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
        "SET pg_yaap.routing_mode = 'force';\n"
        "SET pg_yaap.numeric_mode = 'bounded';\n"
        f"SET pg_yaap.parallel_max_workers = {workers};\n"
        f"SET pg_yaap.jit = {'auto' if jit_deform else 'off'};\n"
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


def setup_schema(dbname=None):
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
    c1 char(1),
    dt date,
    ts timestamp
);
INSERT INTO t_base VALUES
    (1, 1, 100, 10.50, 100000000000000000000.1234, 1.5, true,  'ab',  'ab  ', 'a', '2026-01-01', '2026-01-01 08:00:00'),
    (2, 1, 200, 20.25, 200000000000000000000.5678, 2.5, false, 'AbC', 'AbC ', 'b', '2026-01-02', '2026-01-02 09:00:00'),
    (3, 1, 200, 30.00, NULL,                        NULL, NULL,  'Za',  'Za  ', 'c', '2026-01-03', '2026-01-03 10:00:00'),
    (4, 2, NULL, NULL, -50.0000,                   'NaN', true,  NULL,  NULL,   NULL, '2026-01-04', NULL),
    (5, 2, 500, 50.75, 50.2500,                    'Infinity', false, 'ab  ', 'ab', 'd', '2026-01-05', '2026-01-05 12:00:00'),
    (6, 2, 600, 60.00, 60.0000,                    '-Infinity', true, 'xyz', 'xyz', 'e', '2026-01-06', '2026-01-06 13:00:00');

CREATE TABLE t_empty (id int, val int);
""", dbname=dbname)


def teardown_schema(dbname=None):
    checked_sql(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE;", dbname=dbname)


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


def _parse_rows(out):
    raw = out.strip('\x1e\n')
    if not raw:
        return []
    return [r.split('\t') for r in raw.split('\x1e')]


def _cell_numeric_equal(pg_cell, yaap_cell):
    if pg_cell == yaap_cell:
        return True
    if pg_cell == '<<NULL>>' or yaap_cell == '<<NULL>>':
        return pg_cell == yaap_cell
    try:
        d_pg = Decimal(pg_cell)
        d_yaap = Decimal(yaap_cell)
        if d_pg.is_nan() and d_yaap.is_nan():
            return True
        return d_pg == d_yaap
    except Exception:
        return False


def assert_numeric_parity(name, query, expect_yaap=True, extra_setup='', workers_list=(1, 4), dbname=None, schema=None):
    expected = _parse_rows(checked_sql(
        setup_prefix(workers=1, enabled=False, extra=extra_setup, schema=schema) + query,
        dbname=dbname,
    ))
    for workers in workers_list:
        exp_res = checked_sql(
            setup_prefix(workers=workers, enabled=True, extra=extra_setup, schema=schema)
            + f'EXPLAIN (COSTS OFF) {query}',
            dbname=dbname,
        )
        has_yaap = 'Planner: YAAP optimizer' in exp_res
        if expect_yaap is True and not has_yaap:
            raise AssertionError(f'{name} (workers={workers}) fell back to PG:\n{exp_res}')
        if expect_yaap is False and has_yaap:
            raise AssertionError(f'{name} (workers={workers}) unexpectedly planned by YAAP:\n{exp_res}')
        actual = _parse_rows(checked_sql(
            setup_prefix(workers=workers, enabled=True, extra=extra_setup, schema=schema) + query,
            dbname=dbname,
        ))
        if len(actual) != len(expected):
            raise AssertionError(f'{name} row count mismatch: expected {len(expected)}, got {len(actual)}')
        for pr, yr in zip(expected, actual):
            if len(pr) != len(yr) or not all(_cell_numeric_equal(pc, yc) for pc, yc in zip(pr, yr)):
                raise AssertionError(f'{name} (workers={workers}) numeric parity mismatch:\n  PG:   {pr}\n  YAAP: {yr}\nSQL: {query}')
    print(f'[PASS] {name}', flush=True)


def test_item02():
    assert_numeric_parity('item02_lag_dec10_2_int_zero', 'SELECT id, LAG(num10_2, 1, 0) OVER (ORDER BY id) FROM t_base ORDER BY id;', expect_yaap=True)
    assert_parity('item02_lag_dec10_2_scaled_zero', 'SELECT id, LAG(num10_2, 1, 0.00::numeric(10, 2)) OVER (ORDER BY id) FROM t_base ORDER BY id;', expect_yaap=True)
    assert_numeric_parity('item02_lead_dec10_2_scale1', 'SELECT id, LEAD(num10_2, 1, 1.5) OVER (ORDER BY id) FROM t_base ORDER BY id;', expect_yaap=True)
    assert_numeric_parity('item02_lag_dec10_2_wider_scale4', 'SELECT id, LAG(num10_2, 1, 1.2345) OVER (ORDER BY id) FROM t_base ORDER BY id;', expect_yaap=True)
    assert_numeric_parity('item02_lag_dec30_4_int_zero', 'SELECT id, LAG(num30_4, 1, 0) OVER (ORDER BY id) FROM t_base ORDER BY id;', expect_yaap=True)
    assert_numeric_parity('item02_lag_dec10_2_huge_default', 'SELECT id, LAG(num10_2, 1, 10000000000000000000.5) OVER (ORDER BY id) FROM t_base ORDER BY id;', expect_yaap=True)
    assert_numeric_parity('item02_lag_dec10_2_nan_default', "SELECT id, LAG(num10_2, 1, 'NaN'::numeric) OVER (ORDER BY id) FROM t_base ORDER BY id;", expect_yaap=True)
    assert_numeric_parity('item02_lag_dec10_2_inf_default', "SELECT id, LEAD(num10_2, 1, 'Infinity'::numeric) OVER (ORDER BY id) FROM t_base ORDER BY id;", expect_yaap=True)
    assert_parity('item02_lag_int8_int4_default', 'SELECT id, LAG(val, 1, 0) OVER (PARTITION BY grp ORDER BY id) FROM t_base ORDER BY id;', expect_yaap=True)
    assert_parity('item02_lag_text_default', "SELECT id, LAG(s, 1, 'none') OVER (ORDER BY id) FROM t_base ORDER BY id;", expect_yaap=True)
    assert_parity('item02_lag_bpchar_default', "SELECT id, LAG(bp, 1, 'x'::char(1)) OVER (ORDER BY id) FROM t_base ORDER BY id;", expect_yaap=True)
    assert_parity('item02_lag_bpchar_untyped_default', "SELECT id, LAG(bp, 1, 'x') OVER (ORDER BY id) FROM t_base ORDER BY id;", expect_yaap=True)
    assert_parity('item02_lag_char1_wide_default', "SELECT id, LAG(c1, 1, 'hello'::char(5)) OVER (ORDER BY id) FROM t_base ORDER BY id;", expect_yaap=True)
    assert_parity('item02_lag_null_default', 'SELECT id, LAG(num10_2, 1, NULL) OVER (ORDER BY id) FROM t_base ORDER BY id;', expect_yaap=True)
    assert_numeric_parity('item02_lag_expr_default', 'SELECT id, LAG(num10_2, 2, id + 0.5) OVER (ORDER BY id) FROM t_base ORDER BY id;', expect_yaap=True)


def find_utf8_collation(dbname=None):
    coll = checked_sql(
        "SELECT collname FROM pg_collation "
        "WHERE collisdeterministic AND collname IN ('en_US.UTF-8', 'en_US.utf8', 'en_US', 'en-US-x-icu', 'C.UTF-8') "
        "ORDER BY CASE collname "
        "WHEN 'en_US.UTF-8' THEN 1 "
        "WHEN 'en_US.utf8' THEN 2 "
        "WHEN 'en_US' THEN 3 "
        "WHEN 'en-US-x-icu' THEN 4 "
        "ELSE 5 END LIMIT 1;",
        dbname=dbname,
    ).strip()
    if not coll:
        raise RuntimeError('No deterministic UTF-8 collation found in pg_collation')
    return '"' + coll.replace('"', '""') + '"'


def test_item03():
    utf8_coll = find_utf8_collation()
    # In C-locale database (`postgres`), explicit UTF-8 and ICU collations must work on YAAP.
    assert_parity('item03_c_db_en_us_utf8', f'SELECT MIN(s COLLATE {utf8_coll}), MAX(s COLLATE {utf8_coll}) FROM t_base;', expect_yaap=True)
    assert_parity('item03_c_db_en_us_icu_grouped', 'SELECT grp, MIN(s COLLATE "en-US-x-icu"), MAX(s COLLATE "en-US-x-icu") FROM t_base GROUP BY grp ORDER BY grp;', expect_yaap=True)
    assert_parity('item03_c_db_bpchar_utf8', f'SELECT grp, MIN(bp COLLATE {utf8_coll}), MAX(bp COLLATE {utf8_coll}) FROM t_base GROUP BY grp ORDER BY grp;', expect_yaap=True)

    # In UTF-8 database (`test_utf8`), C / POSIX / pg_c_utf8 / ICU / default collations all run on YAAP.
    utf8_db = 'test_utf8'
    utf8_db_coll = find_utf8_collation(dbname=utf8_db)
    setup_schema(dbname=utf8_db)
    try:
        checked_sql(f"""
SET search_path TO {SCHEMA}, public;
CREATE COLLATION nd_ci (provider = icu, locale = 'und-u-ks-level2', deterministic = false);
CREATE TABLE t_coll AS SELECT g AS grp,
    CASE g % 3 WHEN 0 THEN 'ab' WHEN 1 THEN 'AbC' ELSE 'Za' END AS s,
    CASE g % 3 WHEN 0 THEN 'ab  '::char(6) WHEN 1 THEN 'AbC '::char(6) ELSE 'Za  '::char(6) END AS bp
FROM generate_series(1, 200) g;
INSERT INTO t_coll VALUES (1, 'ab  ', 'ab'), (2, NULL, NULL), (3, '  ab', '  ab');
""", dbname=utf8_db)
        assert_parity('item03_utf8_db_default', 'SELECT MIN(s), MAX(s) FROM t_coll;', expect_yaap=True, dbname=utf8_db)
        assert_parity('item03_utf8_db_explicit_c', 'SELECT MIN(s COLLATE "C"), MAX(s COLLATE "C") FROM t_coll;', expect_yaap=True, dbname=utf8_db)
        if checked_sql("SELECT count(*) FROM pg_collation WHERE collname = 'pg_c_utf8';", dbname=utf8_db).strip() == '1':
            assert_parity('item03_utf8_db_explicit_posix_pg_c_utf8', 'SELECT grp % 4 AS k, MIN(s COLLATE "POSIX"), MAX(s COLLATE "pg_c_utf8") FROM t_coll GROUP BY 1 ORDER BY 1;', expect_yaap=True, dbname=utf8_db)
        else:
            assert_parity('item03_utf8_db_explicit_posix', 'SELECT grp % 4 AS k, MIN(s COLLATE "POSIX"), MAX(s COLLATE "POSIX") FROM t_coll GROUP BY 1 ORDER BY 1;', expect_yaap=True, dbname=utf8_db)
        assert_parity('item03_utf8_db_explicit_icu_grouped', 'SELECT grp % 4 AS k, MIN(s COLLATE "en-US-x-icu"), MAX(s COLLATE "en-US-x-icu") FROM t_coll GROUP BY 1 ORDER BY 1;', expect_yaap=True, dbname=utf8_db)
        assert_parity('item03_utf8_db_bpchar_c', 'SELECT MIN(bp COLLATE "C"), MAX(bp COLLATE "C") FROM t_coll;', expect_yaap=True, dbname=utf8_db)
        assert_parity('item03_utf8_db_bpchar_c_grouped', 'SELECT grp % 4 AS k, MIN(bp COLLATE "C"), MAX(bp COLLATE "C") FROM t_coll GROUP BY 1 ORDER BY 1;', expect_yaap=True, dbname=utf8_db)
        assert_parity('item03_utf8_db_shared_distinct_collation', f'SELECT grp % 3 AS k, COUNT(DISTINCT s), MIN(s COLLATE "C"), MAX(s COLLATE {utf8_db_coll}) FROM t_coll GROUP BY 1 ORDER BY 1;', expect_yaap=True, dbname=utf8_db)
        assert_parity('item03_utf8_db_order_by_min_collate_c', 'SELECT grp % 5 AS k, MIN(s COLLATE "C") AS ms FROM t_coll GROUP BY 1 ORDER BY ms NULLS LAST, k;', expect_yaap=True, dbname=utf8_db)
        assert_parity('item03_utf8_db_nondet_icu_fallback', 'SELECT MIN(s COLLATE nd_ci), MAX(s COLLATE nd_ci) FROM t_coll;', expect_yaap=False, dbname=utf8_db)
    finally:
        teardown_schema(dbname=utf8_db)


def test_item04():
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
CREATE TABLE t4_l (id int, k int);
INSERT INTO t4_l VALUES (1, 10), (2, 20), (3, 30), (4, NULL);

CREATE TABLE t4_r (k int, v int, flag int);
INSERT INTO t4_r VALUES (10, 100, 1), (20, 200, 1), (20, 205, 0), (40, 400, 1), (40, 401, 1), (NULL, 999, 1);

CREATE TABLE t4_big_l AS SELECT g AS id, g AS k FROM generate_series(1, 40000) g;
CREATE TABLE t4_big_r AS SELECT g AS k, g * 10 AS v FROM generate_series(1, 40000, 2) g;
CREATE INDEX ON t4_big_r (k);
CREATE TABLE t4_big_r_dup AS SELECT g AS k, g * 10 AS v FROM generate_series(1, 40000) g;
INSERT INTO t4_big_r_dup VALUES (12345, 999);
ANALYZE t4_big_l, t4_big_r, t4_big_r_dup;
""")
    # Correlated scalar subquery on non-unique table returning 0, 1 rows
    assert_parity('item04_corr_scalar_0_or_1_no_index', 'SELECT l.id, (SELECT r.v FROM t4_r r WHERE r.k = l.k AND r.flag = 1) FROM t4_l l ORDER BY l.id;', expect_yaap=True)
    # 2 build rows match key l.k = 20, only 1 passes residual predicate r.flag = 1 -> valid!
    assert_parity('item04_corr_scalar_residual_filters_dup', 'SELECT l.id, (SELECT r.v FROM t4_r r WHERE r.k = l.k AND r.flag = 1) FROM t4_l l WHERE l.id IN (1, 2, 3, 4) ORDER BY l.id;', expect_yaap=True)
    # 2 rows match without residual filter -> CARDINALITY_VIOLATION
    assert_error('item04_corr_scalar_2_matches_error', 'SELECT l.id, (SELECT r.v FROM t4_r r WHERE r.k = l.k) FROM t4_l l ORDER BY l.id;', 'more than one row', expect_yaap=True)
    # Correlated scalar IS NOT DISTINCT FROM on NULL key where r has 1 NULL -> valid!
    assert_parity('item04_corr_scalar_null_key_distinct_1row', 'SELECT l.id, (SELECT r.v FROM t4_r r WHERE r.k IS NOT DISTINCT FROM l.k AND r.flag = 1) FROM t4_l l ORDER BY l.id;', expect_yaap=True)
    # Non-equi correlated scalar subquery: 0/1 match valid vs >1 match error
    assert_parity('item04_nonequi_corr_scalar_1row', 'SELECT l.id, (SELECT r.v FROM t4_r r WHERE r.k > l.k AND r.k = 40 AND r.v = 400) FROM t4_l l ORDER BY l.id;', expect_yaap=True)
    assert_error('item04_nonequi_corr_scalar_2rows_error', 'SELECT l.id, (SELECT r.v FROM t4_r r WHERE r.k > l.k AND r.k = 40) FROM t4_l l ORDER BY l.id;', 'more than one row', expect_yaap=True)
    # Empty outer table + multi-row uncorrelated scalar subquery -> 0 rows, NO error!
    assert_parity('item04_empty_outer_multirow_inner_ok', 'SELECT e.id, (SELECT r.v FROM t4_r r WHERE r.k = 40) FROM t_empty e ORDER BY e.id;', expect_yaap=True)
    # Correlated scalar subquery with GROUP BY returning >1 group for an outer row -> error!
    assert_error('item04_corr_scalar_groupby_2rows_error', 'SELECT l.id, (SELECT COUNT(*) FROM t4_r r WHERE r.k = l.k GROUP BY r.flag) FROM t4_l l ORDER BY l.id;', 'more than one row', expect_yaap=True)
    # Spilled JOIN_SINGLE under tight memory_limit
    mem_extra = "SET pg_yaap.memory_limit = '16MB';"
    assert_parity('item04_spilled_single_join_valid', 'SELECT count(*), sum(v) FROM (SELECT l.id, (SELECT r.v FROM t4_big_r r WHERE r.k = l.k) AS v FROM t4_big_l l) s;', expect_yaap=True, extra_setup=mem_extra)
    assert_error('item04_spilled_single_join_dup_error', 'SELECT count(*), sum(v) FROM (SELECT l.id, (SELECT r.v FROM t4_big_r_dup r WHERE r.k = l.k) AS v FROM t4_big_l l) s;', 'more than one row', expect_yaap=True, extra_setup=mem_extra)
    assert_parity('item04_spilled_single_join_unused_pruned', 'SELECT count(*) FROM (SELECT l.id, (SELECT r.v FROM t4_big_r_dup r WHERE r.k = l.k) AS v FROM t4_big_l l) s;', expect_yaap=True, extra_setup=mem_extra)


def test_item05():
    # FROM-less SELECT
    assert_parity('item05_fromless_const', "SELECT 1, 'hello'::text, 3.14;", expect_yaap=True)
    assert_parity('item05_fromless_where_false', 'SELECT 1 + 2 WHERE false;', expect_yaap=True)
    assert_parity('item05_fromless_where_true', 'SELECT 1 + 2 WHERE true;', expect_yaap=True)
    assert_parity('item05_fromless_scalar_subquery', 'SELECT (SELECT count(*) FROM t_base);', expect_yaap=True)
    assert_parity('item05_fromless_agg', 'SELECT count(*), sum(1);', expect_yaap=True)
    assert_parity('item05_fromless_agg_where_false', 'SELECT count(*), sum(1) WHERE false;', expect_yaap=True)
    assert_parity('item05_fromless_union_all', 'SELECT 1 UNION ALL SELECT 2 ORDER BY 1;', expect_yaap=True)
    assert_parity('item05_fromless_distinct', 'SELECT DISTINCT x FROM (SELECT 1 AS x UNION ALL SELECT 1) s;', expect_yaap=True)

    # Bare HAVING without aggregates or GROUP BY (must not evaluate FROM/WHERE)
    assert_parity('item05_bare_having_true', 'SELECT 1 FROM t_base WHERE 1 / (id - 1) = 1 HAVING true;', expect_yaap=True)
    assert_parity('item05_bare_having_false', 'SELECT 1 FROM t_base HAVING false;', expect_yaap=True)
    assert_parity('item05_bare_having_exists', 'SELECT 1 FROM t_base WHERE 1 / (id - 1) = 1 HAVING EXISTS (SELECT 1 FROM t_base WHERE id = 1);', expect_yaap=True)
    assert_parity('item05_bare_having_empty_table', 'SELECT 42 FROM t_empty HAVING true;', expect_yaap=True)

    # VALUES (...) scans
    assert_parity('item05_values_standalone', "VALUES (1, 'a'), (2, 'b') ORDER BY 1;", expect_yaap=True, test_jit_modes=True)
    assert_numeric_parity(
        'item05_values_mixed_decimal_scales_and_specials',
        "SELECT * FROM (VALUES (1, 'a', 1.5), (2, NULL, 2.75), (3, 'c', 3.1234), "
        "(4, 'd', 'NaN'::numeric), (5, 'e', 'Infinity'::numeric), (6, 'f', '-Infinity'::numeric)) "
        'AS v(id, s, n) ORDER BY id;',
        expect_yaap=True,
    )
    assert_parity(
        'item05_values_exprs_and_long_strings',
        "SELECT * FROM (VALUES "
        "(1 + 2, upper('ab_long_string_values_heap_test'), true, '2026-01-05'::date), "
        "(4 + 5, lower('ANOTHER_LONG_STRING_VALUE_FOR_HEAP'), false, NULL)) "
        'AS v(a, b, f, d) ORDER BY a;',
        expect_yaap=True,
        test_jit_modes=True,
    )
    assert_parity(
        'item05_values_left_join',
        'SELECT v.id, t.val FROM (VALUES (1), (2), (99)) AS v(id) LEFT JOIN t_base t ON v.id = t.id ORDER BY v.id;',
        expect_yaap=True,
        test_jit_modes=True,
    )
    assert_parity(
        'item05_values_pruned_columns',
        "SELECT count(*), sum(v.c) FROM (VALUES (1, 'unused', 10), (2, 'unused2', 20), (3, NULL, 30)) AS v(a, b, c);",
        expect_yaap=True,
    )
    big_rows = ', '.join(
        f"({i}, 'long_values_payload_row_{i:04d}_padding')" for i in range(1, 2501)
    )
    assert_parity(
        'item05_values_multichunk_parallel',
        f'SELECT count(*), min(id), max(id), max(length(s)) FROM (VALUES {big_rows}) AS v(id, s);',
        expect_yaap=True,
    )
    assert_error('item05_values_div_zero', 'SELECT * FROM (VALUES (1 / 0)) AS v(x);', 'division by zero', expect_yaap=True)
    # LATERAL and subquery inside VALUES fall back cleanly to PG
    assert_parity(
        'item05_values_lateral_fallback',
        'SELECT t.id, v.x FROM t_base t, LATERAL (VALUES (t.id * 10), (t.id * 20)) AS v(x) ORDER BY t.id, v.x;',
        expect_yaap=False,
    )
    assert_parity(
        'item05_values_subquery_fallback',
        'SELECT * FROM (VALUES ((SELECT count(*) FROM t_base))) AS v(c);',
        expect_yaap=False,
    )


def test_item06():
    # NULLIF with subquery LHS (exact match -> NULL, mismatch -> value, 0-row -> NULL, RHS NULL)
    assert_parity(
        'item06_nullif_corr_scalar',
        'SELECT l.id, NULLIF((SELECT r.v FROM t4_r r WHERE r.k = l.k AND r.flag = 1), 200) '
        'FROM t4_l l ORDER BY l.id;',
        expect_yaap=True,
    )
    assert_parity(
        'item06_nullif_subquery_rhs_null',
        'SELECT l.id, NULLIF((SELECT max(r.v) FROM t4_r r WHERE r.k = l.k), NULL) '
        'FROM t4_l l ORDER BY l.id;',
        expect_yaap=True,
    )
    assert_numeric_parity(
        'item06_nullif_decimal_subquery',
        'SELECT t.id, NULLIF((SELECT b.num10_2 FROM t_base b WHERE b.id = t.id), 10.50) '
        'FROM t_base t ORDER BY t.id;',
        expect_yaap=True,
    )
    assert_parity(
        'item06_nullif_both_subqueries',
        'SELECT l.id, NULLIF((SELECT max(r.v) FROM t4_r r WHERE r.k = l.k), '
        '(SELECT min(r2.v) FROM t4_r r2 WHERE r2.k = l.k)) FROM t4_l l ORDER BY l.id;',
        expect_yaap=True,
    )

    # IS FALSE / IS NOT FALSE (native kernels) with subquery arg in SELECT and WHERE
    assert_parity(
        'item06_is_false_is_not_false_select',
        'SELECT t.id, '
        '(SELECT b.flag FROM t_base b WHERE b.id = t.id) IS FALSE AS is_f, '
        '(SELECT b.flag FROM t_base b WHERE b.id = t.id) IS NOT FALSE AS is_nf, '
        '(SELECT b.flag FROM t_base b WHERE b.id = t.id + 100) IS FALSE AS zero_f, '
        '(SELECT b.flag FROM t_base b WHERE b.id = t.id + 100) IS NOT FALSE AS zero_nf '
        'FROM t_base t ORDER BY t.id;',
        expect_yaap=True,
    )
    assert_parity(
        'item06_is_false_in_where',
        'SELECT t.id FROM t_base t WHERE (SELECT b.flag FROM t_base b WHERE b.id = t.id) IS FALSE ORDER BY t.id;',
        expect_yaap=True,
    )
    assert_parity(
        'item06_is_not_false_in_where',
        'SELECT t.id FROM t_base t WHERE (SELECT b.flag FROM t_base b WHERE b.id = t.id) IS NOT FALSE ORDER BY t.id;',
        expect_yaap=True,
    )

    # ScalarArrayOpExpr (= ANY / <> ALL) with subquery LHS
    assert_parity(
        'item06_saop_in_subquery_lhs',
        'SELECT l.id FROM t4_l l WHERE (SELECT max(r.v) FROM t4_r r WHERE r.k = l.k) IN (100, 205, NULL) ORDER BY l.id;',
        expect_yaap=True,
    )
    assert_parity(
        'item06_saop_ne_all_subquery_lhs',
        'SELECT l.id FROM t4_l l WHERE (SELECT min(r.v) FROM t4_r r WHERE r.k = l.k) <> ALL(ARRAY[100, 400]) ORDER BY l.id;',
        expect_yaap=True,
    )
    assert_parity(
        'item06_saop_in_select_list',
        'SELECT l.id, (SELECT r.v FROM t4_r r WHERE r.k = l.k AND r.flag = 1) IN (100, 200, NULL) '
        'FROM t4_l l ORDER BY l.id;',
        expect_yaap=True,
    )

    # Host-adapter IS DISTINCT FROM with subquery (INTERVAL and non-C UTF-8 string)
    assert_parity(
        'item06_distinct_from_interval_subquery',
        "SELECT l.id, (SELECT r.iv FROM (VALUES (10, INTERVAL '1 day'), (20, INTERVAL '2 days'), (30, NULL)) r(k, iv) WHERE r.k = l.k) "
        "IS DISTINCT FROM INTERVAL '1 day' FROM t4_l l ORDER BY l.id;",
        expect_yaap=True,
    )
    utf8_db = 'test_utf8'
    setup_schema(dbname=utf8_db)
    try:
        assert_parity(
            'item06_distinct_from_utf8_subquery',
            'SELECT a.id, (SELECT b.s FROM t_base b WHERE b.id = a.id) IS DISTINCT FROM a.bp::text '
            'FROM t_base a ORDER BY a.id;',
            expect_yaap=True,
            dbname=utf8_db,
        )
    finally:
        teardown_schema(dbname=utf8_db)

    # Nested macro + GROUP BY + fallback guard on JOIN ON
    assert_parity(
        'item06_nested_nullif_saop',
        'SELECT l.id, NULLIF((SELECT max(r.v) FROM t4_r r WHERE r.k = l.k) IN (100, 401), false) '
        'FROM t4_l l ORDER BY l.id;',
        expect_yaap=True,
    )
    assert_parity(
        'item06_groupby_nullif_subquery',
        'SELECT NULLIF((SELECT max(r.v) FROM t4_r r WHERE r.k = l.k), 205) AS g, count(*) '
        'FROM t4_l l GROUP BY NULLIF((SELECT max(r.v) FROM t4_r r WHERE r.k = l.k), 205) ORDER BY 1 NULLS LAST;',
        expect_yaap=True,
    )
    assert_parity(
        'item06_join_on_nullif_subquery_fallback',
        'SELECT l.id, r.v FROM t4_l l JOIN t4_r r ON NULLIF((SELECT count(*) FROM t_base b WHERE b.id = l.id), 0) = r.flag ORDER BY l.id, r.v;',
        expect_yaap=False,
    )


def test_item07():
    # Basic FILTER (WHERE ...) across running prefix, full partition, and distinct filters on same winref
    assert_parity(
        'item07_two_filters_same_winref',
        'SELECT id, '
        'SUM(val) FILTER (WHERE flag) OVER (ORDER BY id) AS sum_t, '
        'SUM(val) FILTER (WHERE NOT flag) OVER (ORDER BY id) AS sum_f, '
        'SUM(val) OVER (ORDER BY id) AS sum_all '
        'FROM t_base ORDER BY id;',
        expect_yaap=True,
    )
    assert_parity(
        'item07_count_star_and_col_partition_sliding',
        'SELECT id, grp, '
        'COUNT(*) FILTER (WHERE val >= 200) OVER (PARTITION BY grp) AS cnt_star, '
        'COUNT(val) FILTER (WHERE flag IS TRUE) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING) AS cnt_win, '
        'MIN(s) FILTER (WHERE flag) OVER (PARTITION BY grp ORDER BY id) AS min_s, '
        'MAX(s) FILTER (WHERE NOT flag) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING) AS max_s '
        'FROM t_base ORDER BY id;',
        expect_yaap=True,
    )
    # All filtered out: COUNT returns 0, SUM/AVG/MIN/MAX return NULL (both fast paths and sliding frame)
    assert_parity(
        'item07_all_filtered_out',
        'SELECT id, '
        'COUNT(*) FILTER (WHERE false) OVER () AS c_full, '
        'COUNT(*) FILTER (WHERE false) OVER (ORDER BY id) AS c_run, '
        'COUNT(*) FILTER (WHERE false) OVER (ORDER BY id ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING) AS c_slide, '
        'SUM(val) FILTER (WHERE false) OVER (ORDER BY id) AS s_run, '
        'AVG(flt) FILTER (WHERE false) OVER (ORDER BY id ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING) AS a_slide, '
        'MIN(val) FILTER (WHERE false) OVER () AS min_full, '
        'MAX(s) FILTER (WHERE false) OVER () AS max_full '
        'FROM t_base ORDER BY id;',
        expect_yaap=True,
    )
    # NULL boolean predicate column excludes NULL rows
    assert_parity(
        'item07_nullable_filter_predicate_and_floats',
        'SELECT id, '
        'SUM(flt) FILTER (WHERE flag) OVER (ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) AS f_full, '
        'AVG(flt) FILTER (WHERE flag IS FALSE) OVER (ORDER BY id) AS f_avg, '
        'MIN(flt) FILTER (WHERE id <> 4) OVER (ORDER BY id ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING) AS f_min_no_nan '
        'FROM t_base ORDER BY id;',
        expect_yaap=True,
    )
    # DECIMAL specials excluded by FILTER must NOT taint SUM/AVG
    assert_numeric_parity(
        'item07_decimal_special_excluded_by_filter',
        "SELECT id, "
        "SUM(n) FILTER (WHERE keep) OVER (ORDER BY id) AS run_sum, "
        "AVG(n) FILTER (WHERE keep) OVER (ORDER BY id ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING) AS slide_avg, "
        "SUM(n) FILTER (WHERE NOT keep) OVER () AS special_sum "
        "FROM (VALUES "
        "(1, 10.50::numeric, true), "
        "(2, 'NaN'::numeric, false), "
        "(3, 20.25::numeric, true), "
        "(4, 'Infinity'::numeric, false)) v(id, n, keep) ORDER BY id;",
        expect_yaap=True,
    )
    # Subquery inside FILTER (WHERE ...)
    assert_parity(
        'item07_subquery_inside_filter',
        'SELECT l.id, '
        'SUM(l.val) FILTER (WHERE l.val > (SELECT avg(b.val) FROM t_base b)) OVER (ORDER BY l.id), '
        'COUNT(*) FILTER (WHERE EXISTS (SELECT 1 FROM t4_r r WHERE r.k = l.grp * 10 AND r.flag = 1)) OVER () '
        'FROM t_base l ORDER BY l.id;',
        expect_yaap=True,
    )
    # Peer-group RANGE running prefix with FILTER
    assert_parity(
        'item07_range_running_peer_ties_with_filter',
        'SELECT id, grp, '
        'SUM(val) FILTER (WHERE id <> 2) OVER (ORDER BY grp), '
        'COUNT(*) FILTER (WHERE flag IS NOT FALSE) OVER (ORDER BY grp) '
        'FROM t_base ORDER BY id;',
        expect_yaap=True,
    )
    # Regression for stacked LOGICAL_WINDOW rewrite over VALUES (2 and 3 windows)
    assert_numeric_parity(
        'item07_stacked_windows_over_values',
        'SELECT id, '
        'SUM(v) OVER (ORDER BY id) AS s_run, '
        'AVG(v) OVER (ORDER BY id ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING) AS a_slide, '
        'SUM(v) OVER () AS s_full '
        'FROM (VALUES (1, 10), (2, 20), (3, 30)) t(id, v) ORDER BY id;',
        expect_yaap=True,
    )
    # Reject volatile/unsupported FILTER cleanly back to PG, and preserve PG error on non-aggregate FILTER
    assert_error(
        'item07_row_number_filter_pg_error',
        'SELECT id, ROW_NUMBER() FILTER (WHERE flag) OVER (ORDER BY id) FROM t_base ORDER BY id;',
        'FILTER is not implemented',
        expect_yaap=None,
    )
    assert_parity(
        'item07_volatile_filter_fallback',
        'SELECT id, COUNT(*) FILTER (WHERE val + (random() * 0)::int >= 200) OVER () FROM t_base ORDER BY id;',
        expect_yaap=False,
    )


def test_item08():
    # Forward RANGE frames without offset: CURRENT ROW .. UNBOUNDED FOLLOWING with ORDER BY (ASC/DESC, ties, NULLs)
    assert_parity(
        'item08_range_current_to_unbounded_following',
        'SELECT id, grp, val, '
        'SUM(val) OVER (ORDER BY val ASC NULLS FIRST RANGE BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING) AS s_asc_nf, '
        'COUNT(val) OVER (ORDER BY val DESC NULLS LAST RANGE BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING) AS c_desc_nl, '
        'SUM(val) OVER (PARTITION BY grp ORDER BY val RANGE BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING) AS s_part, '
        'SUM(val) FILTER (WHERE id <> 2) OVER (ORDER BY val RANGE BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING) AS s_filt '
        'FROM t_base ORDER BY id;',
        expect_yaap=True,
    )

    # Integral RANGE offsets (ASC/DESC, NULLS FIRST/LAST, empty offset slices, PRECEDING..PRECEDING, FOLLOWING..FOLLOWING)
    assert_parity(
        'item08_range_integral_offsets_asc_desc_nulls',
        'SELECT id, grp, v, '
        'SUM(v) OVER (ORDER BY v ASC NULLS FIRST RANGE BETWEEN 10 PRECEDING AND 5 FOLLOWING) AS s_asc_nf, '
        'SUM(v) OVER (ORDER BY v ASC NULLS LAST RANGE BETWEEN 10 PRECEDING AND 5 FOLLOWING) AS s_asc_nl, '
        'SUM(v) OVER (ORDER BY v DESC NULLS FIRST RANGE BETWEEN 10 PRECEDING AND 5 FOLLOWING) AS s_desc_nf, '
        'COUNT(*) OVER (ORDER BY v ASC NULLS FIRST RANGE BETWEEN 10 PRECEDING AND 5 PRECEDING) AS c_prec_prec, '
        'SUM(v) OVER (ORDER BY v ASC NULLS LAST RANGE BETWEEN 5 FOLLOWING AND 10 FOLLOWING) AS s_foll_foll, '
        'SUM(v) OVER (ORDER BY v ASC NULLS FIRST RANGE BETWEEN UNBOUNDED PRECEDING AND 5 FOLLOWING) AS s_unb_foll, '
        'SUM(v) OVER (ORDER BY v ASC NULLS LAST RANGE BETWEEN 5 PRECEDING AND UNBOUNDED FOLLOWING) AS s_prec_unb '
        'FROM (VALUES '
        '(1, 1, 10), (2, 1, 14), (3, 1, 14), (4, 1, 22), (5, 1, 35), (6, 1, NULL), (7, 1, NULL)) t(id, grp, v) '
        'ORDER BY id;',
        expect_yaap=True,
    )
    assert_parity(
        'item08_range_following_following_with_leading_nulls',
        'SELECT id, v, '
        'SUM(v) OVER (ORDER BY v ASC NULLS FIRST RANGE BETWEEN 5 FOLLOWING AND 10 FOLLOWING) AS s1, '
        'COUNT(*) OVER (ORDER BY v DESC NULLS LAST RANGE BETWEEN 5 PRECEDING AND UNBOUNDED FOLLOWING) AS c2 '
        'FROM (VALUES (1, NULL::bigint), (2, 100::bigint), (3, 106::bigint), (4, 112::bigint)) t(id, v) ORDER BY id;',
        expect_yaap=True,
    )

    # DECIMAL (64-bit & 128-bit, mixed offset scale, NaN, +/-Infinity, +Infinity offset)
    assert_numeric_parity(
        'item08_range_decimal_scales_and_specials',
        "SELECT id, k, "
        "SUM(amt) OVER (ORDER BY k ASC NULLS LAST RANGE BETWEEN 5.25 PRECEDING AND 2.500 FOLLOWING) AS s_fin_asc, "
        "COUNT(*) OVER (ORDER BY k DESC NULLS FIRST RANGE BETWEEN 5 PRECEDING AND 2.5 FOLLOWING) AS c_desc, "
        "SUM(amt) OVER (ORDER BY k ASC NULLS LAST RANGE BETWEEN 'Infinity'::numeric PRECEDING AND 'Infinity'::numeric FOLLOWING) AS s_inf_off, "
        "SUM(amt) OVER (ORDER BY k ASC NULLS LAST RANGE BETWEEN 0.0005 PRECEDING AND 0.0005 FOLLOWING) AS s_subscale "
        "FROM (VALUES "
        "(1, '-Infinity'::numeric, 1.00::numeric), "
        "(2, 10.00::numeric, 2.00::numeric), "
        "(3, 10.0004::numeric, 3.00::numeric), "
        "(4, 15.25::numeric, 4.00::numeric), "
        "(5, 'Infinity'::numeric, 5.00::numeric), "
        "(6, 'NaN'::numeric, 6.00::numeric), "
        "(7, 'NaN'::numeric, 7.00::numeric), "
        "(8, NULL::numeric, 8.00::numeric)) t(id, k, amt) ORDER BY id;",
        expect_yaap=True,
    )
    assert_numeric_parity(
        'item08_range_decimal_wide128_precise_diff',
        'SELECT id, '
        'COUNT(*) OVER (ORDER BY k ASC RANGE BETWEEN 0.12345 PRECEDING AND 0.12345 FOLLOWING) '
        'FROM (VALUES '
        '(1, 1000000000000000000000.00::numeric(30,2)), '
        '(2, 1000000000000000000000.12::numeric(30,2)), '
        '(3, 1000000000000000000000.13::numeric(30,2))) t(id, k) ORDER BY id;',
        expect_yaap=True,
    )

    # FLOAT4 / FLOAT8 with NaN, +/-Infinity, -0.0/+0.0, and +Infinity offset
    assert_parity(
        'item08_range_float_specials_and_inf_offset',
        "SELECT id, "
        "SUM(v) OVER (ORDER BY x ASC NULLS FIRST RANGE BETWEEN 1.5 PRECEDING AND 1.5 FOLLOWING) AS s_f8, "
        "COUNT(*) OVER (ORDER BY x DESC NULLS LAST RANGE BETWEEN 'Infinity'::float8 PRECEDING AND 'Infinity'::float8 FOLLOWING) AS c_inf_off, "
        "SUM(v) OVER (ORDER BY x4 ASC RANGE BETWEEN 0.5::float8 PRECEDING AND 0.5::float8 FOLLOWING) AS s_f4 "
        "FROM (VALUES "
        "(1, '-Infinity'::float8, -1.0::real, 10), "
        "(2, -0.0::float8, 0.0::real, 20), "
        "(3, 0.0::float8, 0.5::real, 30), "
        "(4, 1.5::float8, 1.0::real, 40), "
        "(5, 'Infinity'::float8, 'NaN'::real, 50), "
        "(6, 'NaN'::float8, 'NaN'::real, 60), "
        "(7, NULL::float8, NULL::real, 70)) t(id, x, x4, v) ORDER BY id;",
        expect_yaap=True,
    )

    # DATE, TIMESTAMP, TIMESTAMPTZ (across US DST transition!), and TIME with INTERVAL offsets
    assert_parity(
        'item08_range_date_timestamp_timestamptz_dst_time',
        "SELECT id, "
        "SUM(v) OVER (ORDER BY dt ASC RANGE BETWEEN INTERVAL '2 days' PRECEDING AND INTERVAL '1 day' FOLLOWING) AS s_dt, "
        "COUNT(*) OVER (ORDER BY ts ASC RANGE BETWEEN INTERVAL '1 hour' PRECEDING AND INTERVAL '90 minutes' FOLLOWING) AS c_ts, "
        "SUM(v) OVER (ORDER BY tstz ASC RANGE BETWEEN INTERVAL '90 minutes' PRECEDING AND INTERVAL '90 minutes' FOLLOWING) AS s_tstz_dst, "
        "MIN(v) FILTER (WHERE id <> 3) OVER (ORDER BY tm DESC RANGE BETWEEN INTERVAL '30 minutes' PRECEDING AND INTERVAL '30 minutes' FOLLOWING) AS m_tm "
        "FROM (VALUES "
        "(1, DATE '2026-03-07', TIMESTAMP '2026-03-08 01:00:00', TIMESTAMPTZ '2026-03-08 01:30:00-05', TIME '08:00:00', 10), "
        "(2, DATE '2026-03-08', TIMESTAMP '2026-03-08 02:30:00', TIMESTAMPTZ '2026-03-08 03:30:00-04', TIME '08:20:00', 20), "
        "(3, DATE '2026-03-10', TIMESTAMP '2026-03-08 04:00:00', TIMESTAMPTZ '2026-03-08 04:30:00-04', TIME '08:50:00', 40), "
        "(4, NULL::date, NULL::timestamp, NULL::timestamptz, NULL::time, 80)) "
        "t(id, dt, ts, tstz, tm, v) ORDER BY id;",
        expect_yaap=True,
        extra_setup="SET TIME ZONE 'America/New_York';\n",
    )

    # Negative / NULL / NaN RANGE offsets preserve PostgreSQL errors (fall back cleanly to PG)
    assert_error(
        'item08_negative_range_offset_error',
        'SELECT SUM(val) OVER (ORDER BY id RANGE BETWEEN -1 PRECEDING AND CURRENT ROW) FROM t_base;',
        'invalid preceding or following size',
        expect_yaap=False,
    )
    assert_error(
        'item08_negative_interval_range_offset_error',
        "SELECT SUM(val) OVER (ORDER BY dt RANGE BETWEEN INTERVAL '-1 day' PRECEDING AND CURRENT ROW) FROM t_base;",
        'invalid preceding or following size',
        expect_yaap=False,
    )
    assert_error(
        'item08_nan_numeric_range_offset_error',
        "SELECT SUM(val) OVER (ORDER BY num10_2 RANGE BETWEEN 'NaN'::numeric PRECEDING AND CURRENT ROW) FROM t_base;",
        'invalid preceding or following size',
        expect_yaap=False,
    )
    assert_error(
        'item08_null_range_offset_error',
        'SELECT SUM(val) OVER (ORDER BY id RANGE BETWEEN NULL::int PRECEDING AND CURRENT ROW) FROM t_base;',
        'must not be null',
        expect_yaap=False,
    )
    assert_error(
        'item08_nan_range_offset_error',
        "SELECT SUM(val) OVER (ORDER BY flt RANGE BETWEEN 'NaN'::float8 PRECEDING AND CURRENT ROW) FROM t_base;",
        'invalid preceding or following size',
        expect_yaap=False,
    )
    # Non-constant variable in RANGE raises PG error; volatile expr offset falls back cleanly to PG
    assert_error(
        'item08_var_in_range_offset_pg_error',
        'SELECT id, SUM(val) OVER (ORDER BY id RANGE BETWEEN grp PRECEDING AND grp FOLLOWING) FROM t_base ORDER BY id;',
        'must not contain variables',
        expect_yaap=None,
    )
    assert_parity(
        'item08_volatile_range_offset_fallback',
        'SELECT id, SUM(val) OVER (ORDER BY id RANGE BETWEEN (random() * 0)::int + 2 PRECEDING AND CURRENT ROW) FROM t_base ORDER BY id;',
        expect_yaap=False,
    )


def test_item09():
    for workers in (1, 4):
        exp = checked_sql(
            setup_prefix(workers=workers, enabled=True)
            + 'EXPLAIN ANALYZE SELECT grp, SUM(val) FROM t_base GROUP BY grp ORDER BY grp;'
        )
        for needle in (
            'Planner: YAAP optimizer',
            'YAAP Physical Plan',
            'YAAP Execution Stats',
            'Workers:',
            'rows=',
            'calls=',
            'time_ms=',
        ):
            if needle not in exp:
                raise AssertionError(
                    f'item09_explain_analyze (workers={workers}) missing {needle!r}:\n{exp}'
                )
        if f'Workers: {workers}' not in exp:
            raise AssertionError(
                f'item09_explain_analyze expected "Workers: {workers}" in:\n{exp}'
            )
    print('[PASS] item09_explain_analyze_text_1_and_4_workers', flush=True)

    exp_notime = checked_sql(
        setup_prefix(workers=4, enabled=True)
        + 'EXPLAIN (ANALYZE, TIMING OFF) SELECT COUNT(*) FROM t_base;'
    )
    if 'YAAP Execution Stats' not in exp_notime or 'rows=' not in exp_notime or 'time_ms=' in exp_notime:
        raise AssertionError(f'item09_explain_analyze_timing_off unexpected output:\n{exp_notime}')
    print('[PASS] item09_explain_analyze_timing_off', flush=True)

    json_cmd = [
        PSQL, '-X', '-U', PGUSER, '-h', PGHOST, '-p', PGPORT, '-d', PGDATABASE,
        '-qAt', '-P', 'pager=off', '-v', 'ON_ERROR_STOP=1',
    ]
    json_res = subprocess.run(
        json_cmd,
        input=setup_prefix(workers=2, enabled=True)
        + 'EXPLAIN (ANALYZE, FORMAT JSON) SELECT id, val FROM t_base WHERE val > 10 ORDER BY id;',
        text=True, capture_output=True, timeout=30, check=True,
    )
    # Strip LOAD / SET echoed statuses before JSON array '['
    raw_out = json_res.stdout
    json_start = raw_out.find('[')
    if json_start < 0:
        raise AssertionError(f'item09_explain_analyze_json missing JSON array:\n{raw_out}')
    parsed = json.loads(raw_out[json_start:])
    plan_node = parsed[0]['Plan']
    if plan_node.get('Planner') != 'YAAP optimizer' or 'YAAP Execution Stats' not in plan_node:
        raise AssertionError(f'item09_explain_analyze_json missing YAAP stats:\n{parsed}')
    print('[PASS] item09_explain_analyze_json', flush=True)

    # Comment containing 'create' should NOT bypass YAAP!
    assert_parity(
        'item09_comment_starting_with_create_uses_yaap',
        '/* create */ SELECT id, val FROM t_base WHERE id <= 3 ORDER BY id;',
        expect_yaap=True,
    )

    # Structural CTAS / EXPLAIN CTAS / EXPLAIN ANALYZE CTAS / CREATE VIEW remain cleanly on PG
    ctas_sql = (
        setup_prefix(workers=4, enabled=True)
        + f"""
CREATE TABLE {SCHEMA}.t_ctas AS SELECT id, val FROM t_base WHERE id <= 4;
EXPLAIN (COSTS OFF) CREATE TABLE {SCHEMA}.t_ctas_exp AS SELECT id, val FROM t_base;
EXPLAIN (ANALYZE) CREATE TABLE {SCHEMA}.t_ctas_an AS SELECT id, val FROM t_base WHERE id <= 3;
CREATE VIEW {SCHEMA}.v_ctas AS SELECT id, val FROM t_base WHERE val IS NOT NULL;
"""
    )
    ctas_out = checked_sql(ctas_sql)
    if 'Planner: YAAP optimizer' in ctas_out:
        raise AssertionError(f'item09_ctas_view_stayed_on_pg unexpectedly used YAAP:\n{ctas_out}')
    assert_parity(
        'item09_ctas_and_view_contents',
        f'SELECT id, val FROM {SCHEMA}.t_ctas ORDER BY id;',
        expect_yaap=True,
    )
    assert_parity(
        'item09_view_query_uses_yaap',
        f'SELECT id, val FROM {SCHEMA}.v_ctas ORDER BY id;',
        expect_yaap=True,
    )
    print('[PASS] item09_structural_ddl_routing', flush=True)


def test_item10():
    # Static session/role SQLValueFunction variants via assert_parity
    for workers in (1, 4):
        exp = checked_sql(
            setup_prefix(workers=workers, enabled=True)
            + 'EXPLAIN (COSTS OFF) SELECT CURRENT_DATE, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP(2), '
              'LOCALTIMESTAMP, LOCALTIMESTAMP(0), CURRENT_TIME, LOCALTIME, CURRENT_USER, '
              'CURRENT_ROLE, USER, SESSION_USER, CURRENT_CATALOG, CURRENT_SCHEMA FROM t_base;'
        )
        if 'Planner: YAAP optimizer' not in exp:
            raise AssertionError(f'item10_sqlvalue_explain (workers={workers}) fell back to PG:\n{exp}')
    assert_parity(
        'item10_sqlvalue_role_catalog_schema',
        'SELECT id, CURRENT_USER, CURRENT_ROLE, USER, SESSION_USER, CURRENT_CATALOG, CURRENT_SCHEMA '
        'FROM t_base ORDER BY id;',
        expect_yaap=True,
    )
    # Time-dependent SQLValueFunctions: run PG and YAAP inside ONE transaction so transaction_timestamp() matches
    svf_sql = (
        setup_prefix(workers=4, enabled=True)
        + """
SET TIME ZONE 'UTC';
BEGIN;
SET LOCAL pg_yaap.enabled = off;
SELECT CURRENT_DATE, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP(2), LOCALTIMESTAMP, LOCALTIMESTAMP(0), CURRENT_TIME, LOCALTIME;
SET LOCAL pg_yaap.enabled = on;
SELECT CURRENT_DATE, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP(2), LOCALTIMESTAMP, LOCALTIMESTAMP(0), CURRENT_TIME, LOCALTIME;
COMMIT;
"""
    )
    svf_rows = [r.split('\t') for r in checked_sql(svf_sql).strip('\x1e\n').splitlines() if r]
    if len(svf_rows) != 2 or svf_rows[0] != svf_rows[1]:
        raise AssertionError(f'item10_sqlvalue_datetime_tx_parity mismatch: {svf_rows}')
    print('[PASS] item10_sqlvalue_datetime_tx_parity', flush=True)

    # Prepared statement cache freshness across separate transactions + SET TIME ZONE change
    prep_exp = checked_sql(
        setup_prefix(workers=1, enabled=True)
        + "PREPARE p_svf_exp AS SELECT CURRENT_TIMESTAMP, LOCALTIMESTAMP; EXPLAIN (COSTS OFF) EXECUTE p_svf_exp; DEALLOCATE p_svf_exp;"
    )
    if 'Planner: YAAP optimizer' not in prep_exp:
        raise AssertionError(f'item10_sqlvalue_prepared_freshness EXPLAIN fell back to PG:\n{prep_exp}')
    prep_sql = (
        setup_prefix(workers=1, enabled=True)
        + """
SET TIME ZONE 'UTC';
PREPARE p_svf_ts AS SELECT CURRENT_TIMESTAMP, LOCALTIMESTAMP;
BEGIN; EXECUTE p_svf_ts; COMMIT;
SELECT pg_sleep(0.05);
SET TIME ZONE 'America/New_York';
BEGIN; EXECUTE p_svf_ts; COMMIT;
DEALLOCATE p_svf_ts;
"""
    )
    prep_rows = [r.split('\t') for r in checked_sql(prep_sql).strip('\x1e\n').splitlines() if r]
    # Row 0 = first execute (UTC), Row 1 = second execute (America/New_York); pg_sleep outputs empty line
    if (
        len(prep_rows) != 2
        or prep_rows[0][0] == prep_rows[1][0]
        or prep_rows[0][1] == prep_rows[1][1]
        or not prep_rows[0][0].endswith('+00')
        or prep_rows[1][0].endswith('+00')
    ):
        raise AssertionError(f'item10_sqlvalue_prepared_freshness stuck on stale plan cache: {prep_rows}')
    print('[PASS] item10_sqlvalue_prepared_freshness', flush=True)

    # MinMaxExpr (GREATEST / LEAST) across ints, bool, partial/all NULLs, 6+ args
    assert_parity(
        'item10_minmax_int_bool_nulls_extra_args',
        'SELECT id, '
        'GREATEST(id, val, grp, 150, NULL, -10, 42) AS g7, '
        'LEAST(id, val, grp, NULL, 999, 5, 12) AS l7, '
        'GREATEST(NULL::int, NULL::int) AS g_all_null, '
        'LEAST(flag, false, NULL::boolean) AS l_bool, '
        'GREATEST(flag, NULL::boolean) AS g_bool '
        'FROM t_base ORDER BY id;',
        expect_yaap=True,
    )
    # DECIMAL 64-bit & 128-bit with mixed scales & specials
    assert_numeric_parity(
        'item10_minmax_decimal_scales_and_specials',
        "SELECT id, "
        "GREATEST(num10_2, 15.1234, 5, NULL) AS g_dec64, "
        "LEAST(num10_2, 15.1234, 'NaN'::numeric) AS l_dec64_nan, "
        "GREATEST(num30_4, '-Infinity'::numeric, 100.5) AS g_dec128, "
        "LEAST(num30_4, 'Infinity'::numeric, -1000.0001) AS l_dec128 "
        "FROM t_base ORDER BY id;",
        expect_yaap=True,
    )
    # FLOAT8 specials (-0.0 / +0.0 / +/-Infinity / NaN) + temporal + UUID + BYTEA
    checked_sql(f"""
CREATE TABLE {SCHEMA}.t_bin (id int, u uuid, b bytea);
INSERT INTO {SCHEMA}.t_bin VALUES
    (1, '00000000-0000-0000-0000-000000000001', E'\\\\x31'),
    (2, '00000000-0000-0000-0000-000000000004', E'\\\\x3400'),
    (3, NULL, NULL),
    (4, '00000000-0000-0000-0000-000000000002', E'\\\\x32ff');
""")
    assert_parity(
        'item10_minmax_float_temporal_uuid_bytea',
        "SELECT t_base.id, "
        "GREATEST(flt, -0.0::float8, 2.0::float8, NULL::float8) AS g_flt, "
        "LEAST(flt, 'NaN'::float8, '-Infinity'::float8) AS l_flt, "
        "GREATEST(dt, DATE '2026-01-03') AS g_dt, "
        "LEAST(ts, TIMESTAMP '2026-01-03 00:00:00', NULL::timestamp) AS l_ts, "
        "GREATEST(b, E'\\\\x33'::bytea, NULL::bytea) AS g_bytes, "
        "LEAST(u, '00000000-0000-0000-0000-000000000003'::uuid) AS l_uuid "
        "FROM t_base LEFT JOIN t_bin ON t_base.id = t_bin.id ORDER BY t_base.id;",
        expect_yaap=True,
    )
    # Strings under C, en_US.UTF-8, ICU deterministic, BPCHAR trailing spaces, CHAR(1), and non-det ICU fallback
    assert_parity(
        'item10_minmax_strings_c_and_bpchar_char1',
        "SELECT id, "
        "GREATEST(s COLLATE \"C\", 'az') AS g_c, "
        "LEAST(s COLLATE \"C\", NULL, 'mm') AS l_c, "
        "GREATEST(bp COLLATE \"C\", 'ab'::char(4), c1) AS g_bp_c1, "
        "LEAST(c1, 'c'::char(1), NULL) AS l_c1 "
        "FROM t_base ORDER BY id;",
        expect_yaap=True,
    )
    checked_sql(f"""
DROP SCHEMA IF EXISTS {SCHEMA} CASCADE;
CREATE SCHEMA {SCHEMA};
SET search_path TO {SCHEMA}, public;
CREATE COLLATION icu_det (provider = icu, locale = 'en-US');
CREATE COLLATION icu_ndet (provider = icu, locale = 'en-US-u-ks-level2', deterministic = false);
CREATE TABLE t_coll (id int, s text, bp char(5));
INSERT INTO t_coll VALUES (1, 'apple', 'ab   '), (2, 'Banana', 'ab'), (3, 'cherry', NULL), (4, NULL, 'Ba   ');
""", dbname='test_utf8')
    utf8_db_coll = find_utf8_collation(dbname='test_utf8')
    try:
        assert_parity(
            'item10_minmax_utf8_and_det_icu',
            "SELECT id, "
            "GREATEST(s, 'mango') AS g_utf8, "
            "LEAST(s, 'Mango', NULL) AS l_utf8, "
            "GREATEST(s COLLATE icu_det, 'banana') AS g_icu, "
            f"LEAST(bp COLLATE {utf8_db_coll}, 'ab'::char(2)) AS l_bp_utf8 "
            "FROM t_coll ORDER BY id;",
            expect_yaap=True,
            dbname='test_utf8',
        )
        assert_parity(
            'item10_minmax_nondet_icu_fallback',
            "SELECT id, GREATEST(s COLLATE icu_ndet, 'banana') FROM t_coll ORDER BY id;",
            expect_yaap=False,
            dbname='test_utf8',
        )
    finally:
        teardown_schema(dbname='test_utf8')


def _febe_v3_portals(enabled, queries_and_params):
    addr = os.path.join(PGHOST, f'.s.PGSQL.{PGPORT}') if PGHOST.startswith('/') else (PGHOST, int(PGPORT))
    sock = socket.socket(socket.AF_UNIX if PGHOST.startswith('/') else socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(15.0)
    sock.connect(addr)

    def recv_exact(n):
        buf = bytearray()
        while len(buf) < n:
            chunk = sock.recv(n - len(buf))
            if not chunk:
                raise EOFError('unexpected EOF from PostgreSQL backend')
            buf.extend(chunk)
        return bytes(buf)

    def read_msg():
        hdr = recv_exact(5)
        tag = chr(hdr[0])
        length = struct.unpack('!I', hdr[1:5])[0]
        body = recv_exact(length - 4)
        return tag, body

    def send_msg(tag, body=b''):
        sock.sendall(tag.encode('ascii') + struct.pack('!I', len(body) + 4) + body)

    def decode_data_row(body):
        ncols = struct.unpack('!H', body[:2])[0]
        pos = 2
        cols = []
        for _ in range(ncols):
            flen = struct.unpack('!i', body[pos:pos + 4])[0]
            pos += 4
            if flen == -1:
                cols.append('<<NULL>>')
            else:
                cols.append(body[pos:pos + flen].decode('utf-8'))
                pos += flen
        return cols

    def run_simple(sql):
        send_msg('Q', sql.encode('utf-8') + b'\x00')
        while True:
            tag, body = read_msg()
            if tag == 'E':
                raise AssertionError(f'FE/BE simple query error: {body!r}')
            if tag == 'Z':
                return

    def read_until_ready():
        while True:
            tag, body = read_msg()
            if tag == 'E':
                raise AssertionError(f'FE/BE error: {body!r}')
            if tag == 'Z':
                return

    try:
        startup = (
            struct.pack('!I', 196608)
            + b'user\x00' + PGUSER.encode('utf-8') + b'\x00'
            + b'database\x00' + PGDATABASE.encode('utf-8') + b'\x00\x00'
        )
        sock.sendall(struct.pack('!I', len(startup) + 4) + startup)
        while True:
            tag, body = read_msg()
            if tag == 'R':
                auth_type = struct.unpack('!I', body[:4])[0]
                if auth_type != 0:
                    raise AssertionError(f'Unsupported auth type in FE/BE test: {auth_type}')
            elif tag == 'E':
                raise AssertionError(f'FE/BE startup error: {body!r}')
            elif tag == 'Z':
                break

        run_simple(setup_prefix(workers=4, enabled=enabled) + 'SET plan_cache_mode = auto;')
        all_results = []
        for stmt_idx, (sql, param_runs) in enumerate(queries_and_params):
            stmt_name = f's{stmt_idx}'
            parse_body = stmt_name.encode('ascii') + b'\x00' + sql.encode('utf-8') + b'\x00' + struct.pack('!H', 0)
            send_msg('P', parse_body)
            send_msg('S')
            read_until_ready()

            for pvals in param_runs:
                bind_parts = [
                    b'\x00',
                    stmt_name.encode('ascii') + b'\x00',
                    struct.pack('!H', 0),
                    struct.pack('!H', len(pvals)),
                ]
                for pv in pvals:
                    if pv is None:
                        bind_parts.append(struct.pack('!i', -1))
                    else:
                        b = str(pv).encode('utf-8')
                        bind_parts.append(struct.pack('!i', len(b)) + b)
                bind_parts.append(struct.pack('!H', 0))
                send_msg('B', b''.join(bind_parts))
                send_msg('E', b'\x00' + struct.pack('!I', 2))
                send_msg('H')

                rows = []
                suspends = 0
                while True:
                    tag, body = read_msg()
                    if tag == 'D':
                        rows.append(decode_data_row(body))
                    elif tag == 's':
                        suspends += 1
                        send_msg('E', b'\x00' + struct.pack('!I', 2))
                        send_msg('H')
                    elif tag == 'C':
                        break
                    elif tag == 'E':
                        raise AssertionError(f'FE/BE extended execute error: {body!r}')
                send_msg('S')
                read_until_ready()
                all_results.append((rows, suspends))
        return all_results
    finally:
        try:
            send_msg('X')
        except OSError:
            pass
        sock.close()


def test_item11():
    # 1. 10x PREPARE/EXECUTE in plan_cache_mode = auto (runs 1-5 Custom, 6-10 Generic)
    #    including NULLs and 'NaN'::float8, verified against PG + EXPLAIN custom/generic
    runs_11 = [
        (1, "'ab'", "'NaN'::float8", "'2026-01-01'"),
        (2, "'tag2'", '2.5::float8', "'2026-01-02'"),
        ('NULL::int', 'NULL::text', 'NULL::float8', "'2026-01-01'"),
        (1, "'r4'", "'Infinity'::float8", "'2026-01-03'"),
        (3, "'r5'", "'-Infinity'::float8", "'2026-01-01'"),
        (1, "'generic_6'", "'NaN'::float8", "'2026-01-01'"),
        ('NULL::int', "'generic_7'", '1.5::float8', "'2026-01-04'"),
        (2, 'NULL::text', "'NaN'::float8", "'2026-01-02'"),
        (4, "'generic_9'", '2.5::float8', "'2026-01-01'"),
        (1, "'generic_10'", "'-0.0'::float8", "'2026-01-01'"),
    ]
    prep_def = (
        'PREPARE p_item11(int, text, float8, date) AS '
        'SELECT id, s, flt, dt, $2 AS tag '
        'FROM t_base '
        'WHERE (id >= $1 OR $1 IS NULL) AND (flt IS DISTINCT FROM $3) AND dt >= $4 '
        'ORDER BY id;\n'
    )
    exec_block = ''.join(f'EXECUTE p_item11({a}, {b}, {c}, {d});\n' for a, b, c, d in runs_11)
    for workers in (1, 4):
        pg_out = checked_sql(
            setup_prefix(workers=1, enabled=False)
            + "SET plan_cache_mode = auto;\n"
            + prep_def + exec_block + "DEALLOCATE p_item11;\n"
        )
        yaap_out = checked_sql(
            setup_prefix(workers=workers, enabled=True)
            + "SET plan_cache_mode = auto;\n"
            + prep_def + exec_block + "DEALLOCATE p_item11;\n"
        )
        if yaap_out != pg_out:
            raise AssertionError(
                f'item11_prepare_auto_10_runs (workers={workers}) mismatch:\n'
                f'--- PG ---\n{pg_out}\n--- YAAP ---\n{yaap_out}'
            )
    for mode in ('force_custom_plan', 'force_generic_plan'):
        exp_custom = checked_sql(
            setup_prefix(workers=4, enabled=True)
            + f"SET plan_cache_mode = {mode};\n"
            + prep_def
            + "EXPLAIN (COSTS OFF) EXECUTE p_item11(2, 'chk', 'NaN'::float8, '2026-01-01');\n"
            + "EXPLAIN (ANALYZE, COSTS OFF) EXECUTE p_item11(2, 'chk', 'NaN'::float8, '2026-01-01');\n"
            + "DEALLOCATE p_item11;\n"
        )
        if 'Planner: YAAP optimizer' not in exp_custom or 'YAAP Execution Stats' not in exp_custom:
            raise AssertionError(f'item11_{mode}_explain_analyze unexpected:\n{exp_custom}')
    print('[PASS] item11_prepare_auto_10_runs_and_explain_analyze', flush=True)

    # 2. Unconstrained NUMERIC parameter: YAAP in force_custom_plan, clean fallback in force_generic_plan
    num_prep = 'PREPARE p_item11_num(numeric) AS SELECT id, num10_2 + $1 FROM t_base WHERE num10_2 >= $1 ORDER BY id;\n'
    num_runs = ['10.50', '10.12345', "'NaN'", "'-Infinity'", 'NULL']
    num_exec = ''.join(f'EXECUTE p_item11_num({v});\n' for v in num_runs)
    for mode, want_yaap in (('force_custom_plan', True), ('force_generic_plan', False)):
        pg_num = checked_sql(
            setup_prefix(workers=1, enabled=False) + f'SET plan_cache_mode = {mode};\n'
            + num_prep + num_exec + 'DEALLOCATE p_item11_num;\n'
        )
        yaap_num = checked_sql(
            setup_prefix(workers=4, enabled=True) + f'SET plan_cache_mode = {mode};\n'
            + num_prep + num_exec + 'DEALLOCATE p_item11_num;\n'
        )
        if yaap_num != pg_num:
            raise AssertionError(f'item11_numeric_{mode} parity mismatch:\nPG:\n{pg_num}\nYAAP:\n{yaap_num}')
        exp_num = checked_sql(
            setup_prefix(workers=4, enabled=True) + f'SET plan_cache_mode = {mode};\n'
            + num_prep + 'EXPLAIN (COSTS OFF) EXECUTE p_item11_num(10.50);\nDEALLOCATE p_item11_num;\n'
        )
        has_yaap = 'Planner: YAAP optimizer' in exp_num
        if has_yaap != want_yaap:
            raise AssertionError(f'item11_numeric_{mode} routing expected yaap={want_yaap}, got:\n{exp_num}')
    print('[PASS] item11_unconstrained_numeric_custom_vs_generic', flush=True)

    # 3. LIMIT $1 OFFSET $2: YAAP in both force_custom_plan and force_generic_plan (incl 0/NULL/negative errors)
    lim_prep = 'PREPARE p_item11_lim(int, int) AS SELECT id, val FROM t_base ORDER BY id LIMIT $1 OFFSET $2;\n'
    lim_exec = (
        'EXECUTE p_item11_lim(0, 0);\n'
        'EXECUTE p_item11_lim(NULL, 2);\n'
        'EXECUTE p_item11_lim(3, 1);\n'
    )
    for mode, want_yaap in (('force_custom_plan', True), ('force_generic_plan', True)):
        pg_lim = checked_sql(
            setup_prefix(workers=1, enabled=False) + f'SET plan_cache_mode = {mode};\n'
            + lim_prep + lim_exec + 'DEALLOCATE p_item11_lim;\n'
        )
        yaap_lim = checked_sql(
            setup_prefix(workers=4, enabled=True) + f'SET plan_cache_mode = {mode};\n'
            + lim_prep + lim_exec + 'DEALLOCATE p_item11_lim;\n'
        )
        if yaap_lim != pg_lim:
            raise AssertionError(f'item11_limit_{mode} parity mismatch:\nPG:\n{pg_lim}\nYAAP:\n{yaap_lim}')
        exp_lim = checked_sql(
            setup_prefix(workers=4, enabled=True) + f'SET plan_cache_mode = {mode};\n'
            + lim_prep + 'EXPLAIN (COSTS OFF) EXECUTE p_item11_lim(3, 1);\nDEALLOCATE p_item11_lim;\n'
        )
        if ('Planner: YAAP optimizer' in exp_lim) != want_yaap:
            raise AssertionError(f'item11_limit_{mode} routing unexpected:\n{exp_lim}')
        for bad_args, err_needle in ((('-1, 0'), 'LIMIT must not be negative'), (('2, -1'), 'OFFSET must not be negative')):
            res_err = run_sql(
                setup_prefix(workers=4, enabled=True) + f'SET plan_cache_mode = {mode};\n'
                + lim_prep + f'EXECUTE p_item11_lim({bad_args});\n'
            )
            if res_err.returncode == 0 or err_needle.lower() not in res_err.stderr.lower():
                raise AssertionError(
                    f'item11_limit_{mode}_neg ({bad_args}) expected "{err_needle}", got rc={res_err.returncode}: {res_err.stderr}'
                )
    print('[PASS] item11_limit_offset_custom_vs_generic', flush=True)

    # 4. Mixed params + SQLValueFunction + MinMaxExpr + correlated subquery
    mix_prep = (
        'PREPARE p_item11_mix(int, text) AS '
        'SELECT id, GREATEST(id, $1, 3), CURRENT_CATALOG, $2 '
        'FROM t_base o '
        'WHERE EXISTS (SELECT 1 FROM t_base i WHERE i.grp = o.grp AND i.id >= COALESCE($1, 0)) '
        'ORDER BY id;\n'
    )
    mix_runs = [(2, "'alpha'"), ('NULL::int', "'beta'"), (5, 'NULL::text')]
    mix_exec = ''.join(f'EXECUTE p_item11_mix({a}, {b});\n' for a, b in mix_runs)
    for mode in ('force_custom_plan', 'force_generic_plan'):
        for workers in (1, 4):
            pg_mix = checked_sql(
                setup_prefix(workers=1, enabled=False) + f'SET plan_cache_mode = {mode};\n'
                + mix_prep + mix_exec + 'DEALLOCATE p_item11_mix;\n'
            )
            yaap_mix = checked_sql(
                setup_prefix(workers=workers, enabled=True) + f'SET plan_cache_mode = {mode};\n'
                + mix_prep + mix_exec + 'DEALLOCATE p_item11_mix;\n'
            )
            if yaap_mix != pg_mix:
                raise AssertionError(f'item11_mix_{mode} (w={workers}) mismatch')
        exp_mix = checked_sql(
            setup_prefix(workers=4, enabled=True) + f'SET plan_cache_mode = {mode};\n'
            + mix_prep + "EXPLAIN (COSTS OFF) EXECUTE p_item11_mix(2, 'alpha');\nDEALLOCATE p_item11_mix;\n"
        )
        if 'Planner: YAAP optimizer' not in exp_mix:
            raise AssertionError(f'item11_mix_{mode} fell back to PG:\n{exp_mix}')
    print('[PASS] item11_mixed_svf_minmax_corr_subquery', flush=True)

    # 5. Raw FE/BE v3 Parse/Bind/Execute(max_rows=2) portal suspension across Custom + Generic
    febe_queries = [
        (
            'SELECT id, val, s, $2::text AS tag FROM t_base WHERE id >= $1 ORDER BY id',
            [
                ('1', 'run1'),
                ('1', 'run2'),
                ('2', None),
                ('1', 'run4'),
                ('1', 'run5'),
                ('1', 'generic6'),
                ('2', 'generic7'),
            ],
        )
    ]
    pg_febe = _febe_v3_portals(False, febe_queries)
    yaap_febe = _febe_v3_portals(True, febe_queries)
    for idx, ((pg_rows, _), (yaap_rows, yaap_suspends)) in enumerate(zip(pg_febe, yaap_febe)):
        if yaap_rows != pg_rows:
            raise AssertionError(f'item11_febe_portal run {idx} mismatch:\nPG: {pg_rows}\nYAAP: {yaap_rows}')
        if yaap_suspends < 1:
            raise AssertionError(f'item11_febe_portal run {idx} expected PortalSuspended >= 1, got {yaap_suspends}')
    print('[PASS] item11_febe_v3_portal_suspend_7_runs', flush=True)


def test_item12():
    server_version_num = int(checked_sql('SHOW server_version_num;').strip())
    # 1. Virtual generated columns (PG 18+: expressions, constants with 0 stored cols, correlation, SELECT *, outer join & unsupported fallbacks)
    if server_version_num >= 180000:
        checked_sql(f"""
CREATE TABLE {SCHEMA}.t_virt (
    id int,
    a int,
    b numeric(10, 2),
    s text,
    v_expr int GENERATED ALWAYS AS (a * 10 + id) VIRTUAL,
    v_const int GENERATED ALWAYS AS (42) VIRTUAL,
    v_dec numeric(10, 2) GENERATED ALWAYS AS (b * 2) VIRTUAL,
    v_text text GENERATED ALWAYS AS (s || '_v') VIRTUAL,
    v_unsup int[] GENERATED ALWAYS AS (ARRAY[ARRAY[id], ARRAY[id + 1]]) VIRTUAL
);
INSERT INTO {SCHEMA}.t_virt (id, a, b, s) VALUES
    (1, 1, 10.50, 'x'),
    (2, 2, 20.25, 'y'),
    (3, NULL, 30.00, NULL),
    (4, 3, NULL, 'z'),
    (11, 0, 15.00, 'dup');

CREATE TABLE {SCHEMA}.t_virt_clean (
    id int,
    a int,
    v_sum int GENERATED ALWAYS AS (id + a) VIRTUAL
);
INSERT INTO {SCHEMA}.t_virt_clean (id, a) VALUES (1, 10), (2, 20), (3, NULL);

CREATE TABLE {SCHEMA}.t_virt_only (
    v int GENERATED ALWAYS AS (42) VIRTUAL
);
INSERT INTO {SCHEMA}.t_virt_only DEFAULT VALUES;
INSERT INTO {SCHEMA}.t_virt_only DEFAULT VALUES;
""")

        assert_parity(
            'item12_virtual_basic_and_unreferenced_unsupported',
            'SELECT id, a, v_expr, v_const, v_dec, v_text FROM t_virt ORDER BY id;',
            expect_yaap=True,
        )
        assert_parity(
            'item12_virtual_zero_stored_cols',
            'SELECT v_const FROM t_virt;',
            expect_yaap=True,
        )
        assert_parity(
            'item12_virtual_where_groupby_agg',
            'SELECT v_expr, SUM(v_dec), COUNT(*) FROM t_virt WHERE v_expr > 15 GROUP BY v_expr ORDER BY v_expr;',
            expect_yaap=True,
        )
        assert_parity(
            'item12_virtual_correlated_subquery_and_exists',
            'SELECT o.id, o.v_expr, '
            '(SELECT MAX(i.a) FROM t_virt i WHERE i.id = o.id AND i.v_expr = o.v_expr) AS m '
            'FROM t_virt o '
            'WHERE EXISTS (SELECT 1 FROM t_virt j WHERE j.a = o.a AND j.v_expr >= o.v_expr AND o.v_expr >= 11) '
            'ORDER BY o.id;',
            expect_yaap=True,
        )
        assert_parity(
            'item12_virtual_correlated_compound_multiplicity',
            'SELECT o.id, o.v_expr, '
            '(SELECT COUNT(*) FROM t_virt i WHERE i.v_expr = o.v_expr) AS cnt, '
            '(SELECT SUM(i.a) FROM t_virt i WHERE i.v_expr = o.v_expr) AS sm '
            'FROM t_virt o ORDER BY o.id;',
            expect_yaap=True,
        )
        assert_parity(
            'item12_virtual_select_star',
            'SELECT * FROM t_virt_clean ORDER BY id;',
            expect_yaap=True,
        )
        assert_parity(
            'item12_virtual_outer_join_fallback',
            'SELECT l.id, r.v_const, r.v_expr FROM t_base l LEFT JOIN t_virt r ON l.id = r.id ORDER BY l.id;',
            expect_yaap=False,
        )
        assert_parity(
            'item12_virtual_only_table_fallback',
            'SELECT v FROM t_virt_only;',
            expect_yaap=False,
        )
        assert_parity(
            'item12_virtual_referenced_unsupported_fallback',
            'SELECT id, v_unsup FROM t_virt ORDER BY id;',
            expect_yaap=False,
        )

    # 2. TEMP TABLE execution under parallel_max_workers=4 with leader_participation=off and on,
    #    combining generated columns (VIRTUAL on PG 18+, STORED on PG < 18), permanent table joins, temp-temp joins, CTEs, and EXPLAIN ANALYZE
    gen_kind = 'VIRTUAL' if server_version_num >= 180000 else 'STORED'
    temp_ddl = f"""
CREATE TEMP TABLE t_tmp (
    id int,
    grp int,
    val bigint,
    v_dbl bigint GENERATED ALWAYS AS (val * 2) {gen_kind}
);
INSERT INTO t_tmp (id, grp, val) VALUES
    (1, 1, 100),
    (2, 1, 200),
    (3, 2, NULL),
    (4, 2, 400);

CREATE TEMP TABLE t_tmp2 (id int, tag text);
INSERT INTO t_tmp2 VALUES (1, 't1'), (2, 't2'), (4, 't4'), (5, 't5');
"""
    temp_queries = [
        'SELECT id, grp, val, v_dbl FROM t_tmp ORDER BY id;',
        'SELECT grp, SUM(val), SUM(v_dbl), COUNT(*) FROM t_tmp WHERE val IS NULL OR val >= 100 GROUP BY grp ORDER BY grp;',
        'SELECT id, val, v_dbl, SUM(val) OVER (PARTITION BY grp ORDER BY id) AS run_s FROM t_tmp ORDER BY id LIMIT 3;',
        'SELECT t.id, t.v_dbl, b.s FROM t_tmp t JOIN t_base b ON t.id = b.id ORDER BY t.id;',
        'SELECT a.id, a.v_dbl, b.tag FROM t_tmp a LEFT JOIN t_tmp2 b ON a.id = b.id ORDER BY a.id;',
        'WITH c AS (SELECT id, v_dbl FROM t_tmp WHERE grp = 1) SELECT c.id, c.v_dbl, t2.tag FROM c JOIN t_tmp2 t2 ON c.id = t2.id ORDER BY c.id;',
    ]
    pg_temp_results = checked_sql(
        setup_prefix(workers=1, enabled=False) + temp_ddl + '\n'.join(temp_queries)
    )
    for workers in (0, 4):
        yaap_temp_results = checked_sql(
            setup_prefix(workers=workers, enabled=True) + temp_ddl + '\n'.join(temp_queries)
        )
        if yaap_temp_results != pg_temp_results:
            raise AssertionError(
                f'item12_temp_table (workers={workers}) mismatch:\n'
                f'--- PG ---\n{pg_temp_results}\n--- YAAP ---\n{yaap_temp_results}'
            )
        exp_lines = ''.join(f'EXPLAIN (COSTS OFF) {q}\n' for q in temp_queries)
        exp_out = checked_sql(
            setup_prefix(workers=workers, enabled=True) + temp_ddl + exp_lines
        )
        if exp_out.count('Planner: YAAP optimizer') != len(temp_queries):
            raise AssertionError(
                f'item12_temp_table (workers={workers}) expected all {len(temp_queries)} queries on YAAP:\n{exp_out}'
            )
        ea_out = checked_sql(
            setup_prefix(workers=workers, enabled=True)
            + temp_ddl
            + 'EXPLAIN ANALYZE SELECT grp, SUM(val) FROM t_tmp GROUP BY grp ORDER BY grp;'
        )
        for needle in ('Planner: YAAP optimizer', 'Workers: 1', 'YAAP Execution Stats'):
            if needle not in ea_out:
                raise AssertionError(
                    f'item12_temp_table_explain_analyze (lp={lp}) missing {needle!r}:\n{ea_out}'
                )
    print('[PASS] item12_temp_table_workers4_lp_off_on_and_explain_analyze', flush=True)

    # 3. Transactional MVCC visibility on TEMP TABLE (open tx INSERT/UPDATE/DELETE, ROLLBACK, COMMIT)
    mvcc_body = temp_ddl + """
BEGIN;
INSERT INTO t_tmp (id, grp, val) VALUES (5, 3, 500);
UPDATE t_tmp SET val = 250 WHERE id = 2;
DELETE FROM t_tmp WHERE id = 3;
SELECT id, val, v_dbl FROM t_tmp ORDER BY id;
ROLLBACK;
SELECT id, val, v_dbl FROM t_tmp ORDER BY id;
BEGIN;
INSERT INTO t_tmp (id, grp, val) VALUES (6, 3, 600);
DELETE FROM t_tmp WHERE id = 1;
COMMIT;
SELECT id, val, v_dbl FROM t_tmp ORDER BY id;
"""
    pg_mvcc = checked_sql(setup_prefix(workers=1, enabled=False) + mvcc_body)
    yaap_mvcc = checked_sql(
        setup_prefix(workers=4, enabled=True) + mvcc_body
    )
    if yaap_mvcc != pg_mvcc:
        raise AssertionError(f'item12_temp_table_mvcc mismatch:\n--- PG ---\n{pg_mvcc}\n--- YAAP ---\n{yaap_mvcc}')
    print('[PASS] item12_temp_table_mvcc_tx_visibility', flush=True)


def test_item13():
    def check_explain_parts(name, query, expected_parts, workers_list=(1, 4)):
        for workers in workers_list:
            exp = checked_sql(
                setup_prefix(workers=workers, enabled=True) + f'EXPLAIN (COSTS OFF) {query}'
            )
            if 'Planner: YAAP optimizer' not in exp:
                raise AssertionError(f'{name} (workers={workers}) fell back to PG:\n{exp}\nSQL:\n{query}')
            if not re.search(rf'\bparts={expected_parts}\b', exp):
                raise AssertionError(
                    f'{name} (workers={workers}) expected parts={expected_parts} in EXPLAIN:\n{exp}\nSQL:\n{query}'
                )

    # 1. RANGE partitioned table (MINVALUE/MAXVALUE, gap [20, 30), DEFAULT, NULL, >1000 rows for parallel & adaptive paths)
    checked_sql(f"""
CREATE TABLE {SCHEMA}.t_part_range (
    id int,
    k int,
    val numeric(10, 2),
    tag text
) PARTITION BY RANGE (k);

CREATE TABLE {SCHEMA}.t_part_range_low PARTITION OF {SCHEMA}.t_part_range
    FOR VALUES FROM (MINVALUE) TO (10);
CREATE TABLE {SCHEMA}.t_part_range_mid PARTITION OF {SCHEMA}.t_part_range
    FOR VALUES FROM (10) TO (20);
CREATE TABLE {SCHEMA}.t_part_range_hi PARTITION OF {SCHEMA}.t_part_range
    FOR VALUES FROM (30) TO (MAXVALUE);
CREATE TABLE {SCHEMA}.t_part_range_def PARTITION OF {SCHEMA}.t_part_range
    DEFAULT;

INSERT INTO {SCHEMA}.t_part_range VALUES
    (1, -100, 1.50, 'low_min'),
    (2, 9, 2.50, 'low_edge'),
    (3, 10, 3.50, 'mid_lo'),
    (4, 19, 4.50, 'mid_hi'),
    (5, 20, 5.50, 'def_gap_lo'),
    (6, 25, 6.50, 'def_gap_mid'),
    (7, 29, 7.50, 'def_gap_hi'),
    (8, NULL, 8.50, 'def_null'),
    (9, 30, 9.50, 'hi_lo'),
    (10, 500, 10.50, 'hi_big');

INSERT INTO {SCHEMA}.t_part_range
SELECT 100 + g, 10 + (g % 10), (g % 97)::numeric(10, 2), 'm_' || (g % 7)
FROM generate_series(1, 700) g;

INSERT INTO {SCHEMA}.t_part_range
SELECT 1000 + g, 30 + (g % 50), (g % 83)::numeric(10, 2), 'h_' || (g % 5)
FROM generate_series(1, 700) g;

CREATE TABLE {SCHEMA}.t_part_dim (
    k int,
    dlabel text
);
INSERT INTO {SCHEMA}.t_part_dim VALUES
    (-100, 'd_neg'), (10, 'd_10'), (25, 'd_25'), (30, 'd_30'), (45, 'd_45'), (NULL, 'd_null');
""")

    assert_parity(
        'item13_range_full_scan',
        'SELECT id, k, val, tag FROM t_part_range ORDER BY id;',
        expect_yaap=True,
        test_jit_modes=True,
    )
    assert_parity(
        'item13_range_high_sel_filter_adaptive',
        'SELECT k, COUNT(*), SUM(val) FROM t_part_range WHERE id >= 100 GROUP BY k ORDER BY k NULLS LAST;',
        expect_yaap=True,
        test_jit_modes=True,
    )
    assert_parity(
        'item13_range_boundary_pruning_eq',
        'SELECT id, k, tag FROM t_part_range WHERE k = 10 ORDER BY id LIMIT 10;',
        expect_yaap=True,
    )
    check_explain_parts('item13_range_prune_eq_mid', 'SELECT COUNT(*) FROM t_part_range WHERE k = 10;', 1)
    check_explain_parts('item13_range_prune_eq_hi_edge', 'SELECT COUNT(*) FROM t_part_range WHERE k = 30;', 1)
    check_explain_parts('item13_range_prune_gap_def', 'SELECT COUNT(*) FROM t_part_range WHERE k = 25;', 1)
    check_explain_parts('item13_range_prune_gap_edge', 'SELECT COUNT(*) FROM t_part_range WHERE k = 20;', 1)
    check_explain_parts('item13_range_prune_is_null', 'SELECT COUNT(*) FROM t_part_range WHERE k IS NULL;', 1)
    check_explain_parts('item13_range_prune_in_list', 'SELECT COUNT(*) FROM t_part_range WHERE k IN (5, 35);', 2)
    check_explain_parts('item13_range_prune_contradiction', 'SELECT COUNT(*) FROM t_part_range WHERE k < 10 AND k >= 10;', 0)
    check_explain_parts('item13_range_prune_only_parent', 'SELECT * FROM ONLY t_part_range;', 0)

    for cond_name, cond in [
        ('lt_10', 'k < 10'),
        ('le_10', 'k <= 10'),
        ('gt_10', 'k > 10'),
        ('ge_10', 'k >= 10'),
        ('lt_20', 'k < 20'),
        ('ge_20', 'k >= 20'),
        ('gt_29_lt_30', 'k > 29 AND k < 30'),
        ('is_null', 'k IS NULL'),
        ('is_not_null', 'k IS NOT NULL'),
        ('in_mixed', 'k IN (-100, 10, 25, 30)'),
        ('contradiction', 'k < 10 AND k >= 10'),
        ('only_parent', 'true'),
    ]:
        tbl = 'ONLY t_part_range' if cond_name == 'only_parent' else 't_part_range'
        assert_parity(
            f'item13_range_{cond_name}',
            f'SELECT id, k, val FROM {tbl} WHERE {cond} ORDER BY id LIMIT 25;',
            expect_yaap=True,
        )

    assert_parity(
        'item13_range_agg_window_limit',
        'SELECT id, k, val, SUM(val) OVER (PARTITION BY (k / 10) ORDER BY id) AS wsum '
        'FROM t_part_range WHERE id <= 120 ORDER BY id LIMIT 15;',
        expect_yaap=True,
    )
    assert_parity(
        'item13_range_hash_join_runtime_filter',
        'SELECT p.id, p.k, d.dlabel FROM t_part_range p JOIN t_part_dim d ON p.k = d.k '
        'ORDER BY p.id LIMIT 30;',
        expect_yaap=True,
        test_jit_modes=True,
    )
    assert_parity(
        'item13_range_empty_filter_zero_rows',
        'SELECT id, k FROM t_part_range WHERE k < 10 AND k >= 10;',
        expect_yaap=True,
    )

    # 2. LIST partitioned table (explicit NULL partition + DEFAULT partition)
    checked_sql(f"""
CREATE TABLE {SCHEMA}.t_part_list (
    id int,
    tag text,
    qty int
) PARTITION BY LIST (tag);

CREATE TABLE {SCHEMA}.t_part_list_ab PARTITION OF {SCHEMA}.t_part_list FOR VALUES IN ('a', 'b');
CREATE TABLE {SCHEMA}.t_part_list_null PARTITION OF {SCHEMA}.t_part_list FOR VALUES IN (NULL);
CREATE TABLE {SCHEMA}.t_part_list_def PARTITION OF {SCHEMA}.t_part_list DEFAULT;

INSERT INTO {SCHEMA}.t_part_list VALUES
    (1, 'a', 10), (2, 'b', 20), (3, 'c', 30), (4, NULL, 40), (5, 'z', 50);
""")
    check_explain_parts('item13_list_prune_eq_a', "SELECT id FROM t_part_list WHERE tag = 'a';", 1)
    check_explain_parts('item13_list_prune_eq_c_def', "SELECT id FROM t_part_list WHERE tag = 'c';", 1)
    check_explain_parts('item13_list_prune_is_null', 'SELECT id FROM t_part_list WHERE tag IS NULL;', 1)
    check_explain_parts('item13_list_prune_is_not_null', 'SELECT id FROM t_part_list WHERE tag IS NOT NULL;', 2)
    check_explain_parts('item13_list_prune_in_a_c', "SELECT id FROM t_part_list WHERE tag IN ('a', 'c');", 2)
    check_explain_parts('item13_list_prune_eq_and_isnull', "SELECT id FROM t_part_list WHERE tag = 'a' AND tag IS NULL;", 0)
    for lname, lq in [
        ('full', 'SELECT id, tag, qty FROM t_part_list ORDER BY id;'),
        ('eq_a', "SELECT id, tag FROM t_part_list WHERE tag = 'a' ORDER BY id;"),
        ('eq_c', "SELECT id, tag FROM t_part_list WHERE tag = 'c' ORDER BY id;"),
        ('is_null', 'SELECT id, tag, qty FROM t_part_list WHERE tag IS NULL ORDER BY id;'),
        ('is_not_null', 'SELECT id, tag, qty FROM t_part_list WHERE tag IS NOT NULL ORDER BY id;'),
        ('in_list_with_null', "SELECT id, tag FROM t_part_list WHERE tag IN ('b', 'z') OR tag IS NULL ORDER BY id;"),
        ('contradiction', "SELECT id FROM t_part_list WHERE tag = 'a' AND tag IS NULL;"),
    ]:
        assert_parity(f'item13_list_{lname}', lq, expect_yaap=True)

    # 3. HASH partitioned table (1-key & 2-key)
    checked_sql(f"""
CREATE TABLE {SCHEMA}.t_part_hash1 (
    id int,
    v text
) PARTITION BY HASH (id);
CREATE TABLE {SCHEMA}.t_part_hash1_p0 PARTITION OF {SCHEMA}.t_part_hash1 FOR VALUES WITH (MODULUS 4, REMAINDER 0);
CREATE TABLE {SCHEMA}.t_part_hash1_p1 PARTITION OF {SCHEMA}.t_part_hash1 FOR VALUES WITH (MODULUS 4, REMAINDER 1);
CREATE TABLE {SCHEMA}.t_part_hash1_p2 PARTITION OF {SCHEMA}.t_part_hash1 FOR VALUES WITH (MODULUS 4, REMAINDER 2);
CREATE TABLE {SCHEMA}.t_part_hash1_p3 PARTITION OF {SCHEMA}.t_part_hash1 FOR VALUES WITH (MODULUS 4, REMAINDER 3);
INSERT INTO {SCHEMA}.t_part_hash1 SELECT g, 'h1_' || g FROM generate_series(1, 100) g;
INSERT INTO {SCHEMA}.t_part_hash1 VALUES (NULL, 'h1_null');

CREATE TABLE {SCHEMA}.t_part_hash2 (
    a int,
    b text,
    v int
) PARTITION BY HASH (a, b);
CREATE TABLE {SCHEMA}.t_part_hash2_p0 PARTITION OF {SCHEMA}.t_part_hash2 FOR VALUES WITH (MODULUS 3, REMAINDER 0);
CREATE TABLE {SCHEMA}.t_part_hash2_p1 PARTITION OF {SCHEMA}.t_part_hash2 FOR VALUES WITH (MODULUS 3, REMAINDER 1);
CREATE TABLE {SCHEMA}.t_part_hash2_p2 PARTITION OF {SCHEMA}.t_part_hash2 FOR VALUES WITH (MODULUS 3, REMAINDER 2);
INSERT INTO {SCHEMA}.t_part_hash2 VALUES
    (10, 'x', 1), (10, 'y', 2), (20, 'x', 3), (10, NULL, 4), (NULL, 'x', 5);
""")
    check_explain_parts('item13_hash1_prune_eq', 'SELECT v FROM t_part_hash1 WHERE id = 42;', 1)
    check_explain_parts('item13_hash1_prune_isnull', 'SELECT v FROM t_part_hash1 WHERE id IS NULL;', 1)
    check_explain_parts('item13_hash2_prune_eq2', "SELECT v FROM t_part_hash2 WHERE a = 10 AND b = 'x';", 1)
    check_explain_parts('item13_hash2_prune_eq_null', 'SELECT v FROM t_part_hash2 WHERE a = 10 AND b IS NULL;', 1)
    assert_parity('item13_hash1_full', 'SELECT id, v FROM t_part_hash1 ORDER BY id NULLS LAST;', expect_yaap=True)
    assert_parity('item13_hash1_eq', 'SELECT id, v FROM t_part_hash1 WHERE id = 42;', expect_yaap=True)
    assert_parity('item13_hash1_in', 'SELECT id, v FROM t_part_hash1 WHERE id IN (1, 42, 99) OR id IS NULL ORDER BY id NULLS LAST;', expect_yaap=True)
    assert_parity('item13_hash2_eq', "SELECT a, b, v FROM t_part_hash2 WHERE a = 10 AND b = 'x';", expect_yaap=True)
    assert_parity('item13_hash2_isnull', 'SELECT a, b, v FROM t_part_hash2 WHERE a = 10 AND b IS NULL;', expect_yaap=True)

    # 4. Multi-level RANGE -> LIST sub-partitioning
    checked_sql(f"""
CREATE TABLE {SCHEMA}.t_part_sub (
    id int,
    yr int,
    reg text,
    amt numeric(10, 2)
) PARTITION BY RANGE (yr);
CREATE TABLE {SCHEMA}.t_part_sub_2024 PARTITION OF {SCHEMA}.t_part_sub
    FOR VALUES FROM (2024) TO (2025) PARTITION BY LIST (reg);
CREATE TABLE {SCHEMA}.t_part_sub_2024_us PARTITION OF {SCHEMA}.t_part_sub_2024 FOR VALUES IN ('us');
CREATE TABLE {SCHEMA}.t_part_sub_2024_eu PARTITION OF {SCHEMA}.t_part_sub_2024 FOR VALUES IN ('eu');
CREATE TABLE {SCHEMA}.t_part_sub_2024_def PARTITION OF {SCHEMA}.t_part_sub_2024 DEFAULT;

CREATE TABLE {SCHEMA}.t_part_sub_2025 PARTITION OF {SCHEMA}.t_part_sub
    FOR VALUES FROM (2025) TO (2026) PARTITION BY LIST (reg);
CREATE TABLE {SCHEMA}.t_part_sub_2025_us PARTITION OF {SCHEMA}.t_part_sub_2025 FOR VALUES IN ('us');
CREATE TABLE {SCHEMA}.t_part_sub_2025_eu PARTITION OF {SCHEMA}.t_part_sub_2025 FOR VALUES IN ('eu');
CREATE TABLE {SCHEMA}.t_part_sub_2025_def PARTITION OF {SCHEMA}.t_part_sub_2025 DEFAULT;

INSERT INTO {SCHEMA}.t_part_sub VALUES
    (1, 2024, 'us', 10.10), (2, 2024, 'eu', 20.20), (3, 2024, 'jp', 30.30),
    (4, 2025, 'us', 40.40), (5, 2025, 'eu', 50.50), (6, 2025, 'br', 60.60);
""")
    check_explain_parts('item13_subpart_both_levels', "SELECT id FROM t_part_sub WHERE yr = 2024 AND reg = 'eu';", 1)
    check_explain_parts('item13_subpart_top_level', 'SELECT id FROM t_part_sub WHERE yr = 2025;', 3)
    check_explain_parts('item13_subpart_second_level', "SELECT id FROM t_part_sub WHERE reg = 'us';", 2)
    assert_parity('item13_subpart_full', 'SELECT id, yr, reg, amt FROM t_part_sub ORDER BY id;', expect_yaap=True)
    assert_parity('item13_subpart_filtered', "SELECT yr, SUM(amt) FROM t_part_sub WHERE yr = 2024 AND reg = 'eu' GROUP BY yr;", expect_yaap=True)

    # 5. Attached partition with dropped & reordered columns across workers & JIT modes (single-pass + two-pass + runtime filters)
    checked_sql(f"""
CREATE TABLE {SCHEMA}.t_part_reord (
    id int,
    pad text,
    val numeric(10, 2),
    tag text
) PARTITION BY RANGE (id);

CREATE TABLE {SCHEMA}.t_part_reord_p1 PARTITION OF {SCHEMA}.t_part_reord
    FOR VALUES FROM (0) TO (1000);

CREATE TABLE {SCHEMA}.t_part_reord_p2 (
    dropped1 bigint,
    tag text,
    val numeric(10, 2),
    dropped2 int,
    id int,
    pad text
);
ALTER TABLE {SCHEMA}.t_part_reord_p2 DROP COLUMN dropped1, DROP COLUMN dropped2;
ALTER TABLE {SCHEMA}.t_part_reord ATTACH PARTITION {SCHEMA}.t_part_reord_p2
    FOR VALUES FROM (1000) TO (3000);

INSERT INTO {SCHEMA}.t_part_reord
SELECT g, 'p_' || g, ROUND(((g % 100)::numeric / 10), 2)::numeric(10, 2), CASE WHEN g % 3 = 0 THEN 'x' ELSE 'y' END
FROM generate_series(1, 900) g;

INSERT INTO {SCHEMA}.t_part_reord
SELECT 1000 + g, 'q_' || g, ROUND(((g % 100)::numeric / 10), 2)::numeric(10, 2), CASE WHEN g % 4 = 0 THEN 'a' ELSE 'b' END
FROM generate_series(1, 900) g;

INSERT INTO {SCHEMA}.t_part_reord VALUES (999, NULL, 99999.99, 'edge_p1'),
                                       (1999, NULL, -99999.99, 'edge_p2');

CREATE TABLE {SCHEMA}.t_part_reord_dim (
    id int,
    marker text
);
INSERT INTO {SCHEMA}.t_part_reord_dim VALUES (10, 'd10'), (500, 'd500'), (1010, 'd1010'), (1500, 'd1500');
""")
    assert_parity(
        'item13_reordered_full_scan',
        'SELECT id, val, tag FROM t_part_reord ORDER BY id;',
        expect_yaap=True,
        test_jit_modes=True,
    )
    assert_parity(
        'item13_reordered_high_sel_single_pass',
        'SELECT id, val, tag FROM t_part_reord WHERE id >= 100 AND id <= 1900 ORDER BY id;',
        expect_yaap=True,
        test_jit_modes=True,
    )
    assert_parity(
        'item13_reordered_selective_two_pass',
        "SELECT id, tag, val FROM t_part_reord WHERE tag IN ('x', 'a') AND val > 5.0 ORDER BY id;",
        expect_yaap=True,
        test_jit_modes=True,
    )
    assert_parity(
        'item13_reordered_runtime_filter_join',
        'SELECT p.id, p.val, d.marker FROM t_part_reord p JOIN t_part_reord_dim d ON p.id = d.id ORDER BY p.id;',
        expect_yaap=True,
        test_jit_modes=True,
    )

    # 6. Empty partitioned table (0 partitions) + partitioned table with VIRTUAL generated column (PG 18)
    checked_sql(f"""
CREATE TABLE {SCHEMA}.t_part_empty (id int, v text) PARTITION BY RANGE (id);
""")
    check_explain_parts('item13_empty_partitioned_explain', 'SELECT id, v FROM t_part_empty;', 0)
    assert_parity('item13_empty_partitioned_scan', 'SELECT id, v FROM t_part_empty;', expect_yaap=True)
    if int(checked_sql('SHOW server_version_num;').strip()) >= 180000:
        checked_sql(f"""
CREATE TABLE {SCHEMA}.t_part_virt (
    id int,
    k int,
    v int GENERATED ALWAYS AS (id * 10 + k) VIRTUAL
) PARTITION BY LIST (k);
CREATE TABLE {SCHEMA}.t_part_virt_1 PARTITION OF {SCHEMA}.t_part_virt FOR VALUES IN (1);
CREATE TABLE {SCHEMA}.t_part_virt_2 PARTITION OF {SCHEMA}.t_part_virt FOR VALUES IN (2);
INSERT INTO {SCHEMA}.t_part_virt (id, k) VALUES (1, 1), (2, 1), (3, 2), (4, 2);
""")
        assert_parity(
            'item13_virtual_col_partitioned',
            'SELECT id, k, v FROM t_part_virt WHERE v > 15 ORDER BY id;',
            expect_yaap=True,
        )

    # 7. PREPARE/EXECUTE generic plan dynamic pruning + ATTACH PARTITION invalidation
    def make_dyn_sql(suffix):
        tbl = f'{SCHEMA}.t_part_dyn_{suffix}'
        p3 = f't_part_dyn_{suffix}_p3'
        ddl = f"""
CREATE TABLE {tbl} (k int, v int) PARTITION BY RANGE (k);
CREATE TABLE {SCHEMA}.t_part_dyn_{suffix}_p1 PARTITION OF {tbl} FOR VALUES FROM (0) TO (10);
CREATE TABLE {SCHEMA}.t_part_dyn_{suffix}_p2 PARTITION OF {tbl} FOR VALUES FROM (10) TO (20);
CREATE TABLE {SCHEMA}.{p3} (k int, v int);
INSERT INTO {tbl} VALUES (5, 100), (6, 200), (15, 300);
SET plan_cache_mode = force_generic_plan;
PREPARE q_dyn_{suffix} (int) AS SELECT COUNT(*), COALESCE(SUM(v), 0) FROM {tbl} WHERE k = $1;
"""
        explain_part = f"EXPLAIN (COSTS OFF) EXECUTE q_dyn_{suffix}(5);\n"
        exec_part = f"""
EXECUTE q_dyn_{suffix}(5);
EXECUTE q_dyn_{suffix}(15);
EXECUTE q_dyn_{suffix}(25);
ALTER TABLE {tbl} ATTACH PARTITION {SCHEMA}.{p3} FOR VALUES FROM (20) TO (30);
INSERT INTO {tbl} VALUES (25, 999);
EXECUTE q_dyn_{suffix}(25);
EXECUTE q_dyn_{suffix}(5);
"""
        return ddl, explain_part, exec_part

    pg_ddl, _, pg_exec = make_dyn_sql('pg')
    pg_dyn = checked_sql(setup_prefix(workers=1, enabled=False) + pg_ddl + pg_exec)
    pg_lines = [r.strip('\n\x1e') for r in pg_dyn.splitlines() if r.strip('\n\x1e')]
    for workers in (1, 4):
        y_ddl, y_exp, y_exec = make_dyn_sql(f'yaap_w{workers}')
        yaap_exp = checked_sql(setup_prefix(workers=workers, enabled=True) + y_ddl + y_exp)
        if 'Planner: YAAP optimizer' not in yaap_exp:
            raise AssertionError(f'item13_dyn_prune_generic_plan (workers={workers}) fell back to PG:\n{yaap_exp}')
        yaap_dyn = checked_sql(
            setup_prefix(workers=workers, enabled=True)
            + "SET plan_cache_mode = force_generic_plan;\n"
            + f"PREPARE q_dyn_y2_{workers} (int) AS SELECT COUNT(*), COALESCE(SUM(v), 0) FROM {SCHEMA}.t_part_dyn_yaap_w{workers} WHERE k = $1;\n"
            + y_exec.replace(f'q_dyn_yaap_w{workers}', f'q_dyn_y2_{workers}')
        )
        yaap_lines = [r.strip('\n\x1e') for r in yaap_dyn.splitlines() if r.strip('\n\x1e')]
        if yaap_lines != pg_lines or yaap_lines != ['1\t100', '1\t300', '0\t0', '1\t999', '1\t100']:
            raise AssertionError(
                f'item13_dyn_prune_and_attach_inval (workers={workers}) mismatch:\n'
                f'PG: {pg_lines}\nYAAP: {yaap_lines}\nFull:\n{yaap_dyn}'
            )
    print('[PASS] item13_dyn_prune_generic_plan_and_attach_invalidation', flush=True)

    # 8. Legacy INHERITS table (with reordered + dropped column on child via ALTER TABLE INHERIT) + ONLY + RLS fallback
    checked_sql(f"""
CREATE TABLE {SCHEMA}.t_inh_parent (id int, v text);
CREATE TABLE {SCHEMA}.t_inh_child1 (extra int, v text, id int);
ALTER TABLE {SCHEMA}.t_inh_child1 DROP COLUMN extra;
ALTER TABLE {SCHEMA}.t_inh_child1 INHERIT {SCHEMA}.t_inh_parent;
CREATE TABLE {SCHEMA}.t_inh_child2 (more text) INHERITS ({SCHEMA}.t_inh_parent);
INSERT INTO {SCHEMA}.t_inh_parent VALUES (1, 'p1');
INSERT INTO {SCHEMA}.t_inh_child1 VALUES ('c1', 2);
INSERT INTO {SCHEMA}.t_inh_child2 VALUES (3, 'c2', 'extra2');

CREATE TABLE {SCHEMA}.t_part_rls (id int, v text) PARTITION BY RANGE (id);
CREATE TABLE {SCHEMA}.t_part_rls_p1 PARTITION OF {SCHEMA}.t_part_rls FOR VALUES FROM (0) TO (10);
CREATE TABLE {SCHEMA}.t_part_rls_p2 PARTITION OF {SCHEMA}.t_part_rls FOR VALUES FROM (10) TO (20);
ALTER TABLE {SCHEMA}.t_part_rls_p2 ENABLE ROW LEVEL SECURITY;
CREATE POLICY p_allow_all ON {SCHEMA}.t_part_rls_p2 FOR SELECT USING (id >= 15);
INSERT INTO {SCHEMA}.t_part_rls VALUES (1, 'r1'), (12, 'r12'), (16, 'r16');
""")
    assert_parity(
        'item13_legacy_inherits_all',
        'SELECT id, v FROM t_inh_parent ORDER BY id, v;',
        expect_yaap=True,
        test_jit_modes=True,
    )
    assert_parity(
        'item13_legacy_inherits_only',
        'SELECT id, v FROM ONLY t_inh_parent ORDER BY id, v;',
        expect_yaap=True,
    )
    assert_parity(
        'item13_rls_leaf_fallback',
        'SELECT id, v FROM t_part_rls ORDER BY id;',
        expect_yaap=False,
    )


def test_item14():
    # Part A: RowCompareExpr (<, <=, >, >=, =, <>), SQL 3-valued NULLs, subquery inside RowCompareExpr,
    # row-level NullTest (ROW(...) IS [NOT] NULL), and unsupported composite return/whole-row IS NULL fallback.
    checked_sql(f"""
CREATE TABLE {SCHEMA}.t_row14 (
    id int,
    a int,
    b text,
    d date,
    c int,
    e text,
    f date
);
INSERT INTO {SCHEMA}.t_row14 VALUES
    (1, 1, 'aa', '2024-01-01', 2, 'zz', '2024-01-01'),
    (2, 1, 'bb', '2024-01-01', 1, 'cc', '2024-01-01'),
    (3, 2, 'aa', '2024-01-05', 2, 'aa', '2024-01-02'),
    (4, 2, 'aa', '2024-01-01', 2, 'aa', '2024-01-01'),
    (5, 1, NULL, '2024-01-01', 2, 'aa', '2024-01-01'),
    (6, 2, NULL, '2024-01-01', 1, 'zz', '2024-01-01'),
    (7, 1, 'ab', NULL, 1, NULL, '2024-01-01'),
    (8, NULL, 'aa', '2024-01-01', 2, 'aa', '2024-01-01'),
    (9, NULL, 'aa', '2024-01-01', NULL, 'aa', '2024-01-01'),
    (10, NULL, NULL, NULL, NULL, NULL, NULL);

CREATE TABLE {SCHEMA}.t_row14_r (x int, y text);
INSERT INTO {SCHEMA}.t_row14_r VALUES (1, 'aa'), (2, 'aa'), (1, 'bb'), (9, 'zz');
""")

    assert_parity(
        'item14_row_compare_ops_2col_and_3col',
        'SELECT id, '
        '(a, b) < (c, e) AS lt2, '
        '(a, b) <= (c, e) AS le2, '
        '(a, b) > (c, e) AS gt2, '
        '(a, b) >= (c, e) AS ge2, '
        '(a, b) = (c, e) AS eq2, '
        '(a, b) <> (c, e) AS ne2, '
        '(a, b, d) < (c, e, f) AS lt3, '
        '(a, b, d) >= (c, e, f) AS ge3 '
        'FROM t_row14 ORDER BY id;',
        expect_yaap=True,
    )
    assert_parity(
        'item14_row_compare_where_filter',
        'SELECT id FROM t_row14 WHERE (a, b, d) <= (c, e, f) ORDER BY id;',
        expect_yaap=True,
    )
    assert_parity(
        'item14_row_compare_scalar_subquery',
        "SELECT id, (a, b) < ((SELECT MAX(x) FROM t_row14_r WHERE x < 3), 'bb') AS c_lt "
        'FROM t_row14 WHERE (a, b) <= ((SELECT MIN(x) + 1 FROM t_row14_r), b) ORDER BY id;',
        expect_yaap=True,
    )
    assert_parity(
        'item14_row_null_test',
        'SELECT id, '
        'ROW(a, b) IS NULL AS row_is_null, '
        'ROW(a, b) IS NOT NULL AS row_is_not_null, '
        'ROW(a, b, d) IS NULL AS row3_null, '
        'ROW(a, b, d) IS NOT NULL AS row3_not_null, '
        'ROW() IS NULL AS empty_row_null, '
        'ROW() IS NOT NULL AS empty_row_not_null '
        'FROM t_row14 ORDER BY id;',
        expect_yaap=True,
    )
    assert_parity(
        'item14_row_in_subquery',
        'SELECT id FROM t_row14 WHERE (a, b) IN (SELECT x, y FROM t_row14_r) ORDER BY id;',
        expect_yaap=True,
    )
    assert_parity(
        'item14_row_select_fallback',
        'SELECT ROW(a, b) FROM t_row14 ORDER BY id;',
        expect_yaap=False,
    )
    assert_parity(
        'item14_whole_table_is_null_fallback',
        'SELECT id, (t IS NULL) FROM t_row14 t ORDER BY id;',
        expect_yaap=False,
    )

    # Part B: INTERVAL and TIMETZ normalized comparison, hash, agg, join, sort (incl. external spill), TopN, window, GREATEST/LEAST.
    checked_sql(f"""
CREATE TABLE {SCHEMA}.t_temp14_l (id int, grp int, iv interval, tz timetz);
INSERT INTO {SCHEMA}.t_temp14_l VALUES
    (1, 1, '1 day'::interval,      '08:00+00'::timetz),
    (2, 1, '24 hours'::interval,   '09:00+01'::timetz),
    (3, 1, '1 month'::interval,    '08:00+00'::timetz),
    (4, 2, '30 days'::interval,    '10:00-02'::timetz),
    (5, 2, '-1 hour'::interval,    '07:00+00'::timetz),
    (6, 2, '0 seconds'::interval,  NULL),
    (7, 3, '45 days'::interval,    '12:30+03'::timetz),
    (8, 3, NULL,                   '09:00+01'::timetz);

CREATE TABLE {SCHEMA}.t_temp14_r (id int, iv interval, tz timetz);
INSERT INTO {SCHEMA}.t_temp14_r VALUES
    (10, '24 hours'::interval,  '09:00+01'::timetz),
    (20, '30 days'::interval,   '08:00+00'::timetz),
    (30, '0 hours'::interval,   '08:00-01'::timetz),
    (40, '99 days'::interval,   NULL),
    (50, NULL,                  '12:30+03'::timetz);

CREATE TABLE {SCHEMA}.t_sort14_big (id int, iv interval, tz timetz, pad text);
INSERT INTO {SCHEMA}.t_sort14_big
SELECT g,
       CASE WHEN g % 3 = 0 THEN '1 day'::interval
            WHEN g % 3 = 1 THEN '25 hours'::interval
            ELSE '-2 hours'::interval END + ((g % 17) * interval '1 minute'),
       CASE WHEN g % 4 = 0 THEN '08:00+00'::timetz
            WHEN g % 4 = 1 THEN '09:00+01'::timetz
            WHEN g % 4 = 2 THEN '10:00-02'::timetz
            ELSE '07:15+00'::timetz END,
       repeat('p', 600)
FROM generate_series(1, 3500) g;
""")

    assert_parity(
        'item14_interval_scalar_cmp',
        'SELECT l.id, r.id, '
        'l.iv = r.iv AS eq_iv, l.iv <> r.iv AS ne_iv, '
        'l.iv < r.iv AS lt_iv, l.iv <= r.iv AS le_iv, '
        'l.iv > r.iv AS gt_iv, l.iv >= r.iv AS ge_iv, '
        'l.iv IS DISTINCT FROM r.iv AS dist_iv '
        'FROM t_temp14_l l CROSS JOIN t_temp14_r r ORDER BY l.id, r.id;',
        expect_yaap=True,
    )
    assert_parity(
        'item14_timetz_scalar_cmp',
        'SELECT l.id, r.id, '
        'l.tz = r.tz AS eq_tz, l.tz <> r.tz AS ne_tz, '
        'l.tz < r.tz AS lt_tz, l.tz <= r.tz AS le_tz, '
        'l.tz > r.tz AS gt_tz, l.tz >= r.tz AS ge_tz, '
        'l.tz IS DISTINCT FROM r.tz AS dist_tz '
        'FROM t_temp14_l l CROSS JOIN t_temp14_r r ORDER BY l.id, r.id;',
        expect_yaap=True,
    )
    assert_parity(
        'item14_interval_groupby_distinct_minmax',
        'SELECT COUNT(*), COUNT(DISTINCT iv), MIN(iv), MAX(iv) FROM t_temp14_l;',
        expect_yaap=True,
    )
    assert_parity(
        'item14_interval_groupby_buckets',
        'SELECT COUNT(*), SUM(id), MIN(id), MAX(id) FROM t_temp14_l GROUP BY iv ORDER BY MIN(id);',
        expect_yaap=True,
    )
    assert_parity(
        'item14_timetz_groupby_distinct_minmax',
        'SELECT tz, COUNT(*), SUM(id) FROM t_temp14_l GROUP BY tz ORDER BY tz NULLS LAST;',
        expect_yaap=True,
    )
    assert_parity(
        'item14_timetz_agg_distinct_minmax',
        'SELECT COUNT(*), COUNT(DISTINCT tz), MIN(tz), MAX(tz) FROM t_temp14_l;',
        expect_yaap=True,
    )
    assert_parity(
        'item14_interval_hash_join',
        'SELECT l.id, r.id FROM t_temp14_l l JOIN t_temp14_r r ON l.iv = r.iv ORDER BY l.id, r.id;',
        expect_yaap=True,
    )
    assert_parity(
        'item14_timetz_hash_join',
        'SELECT l.id, r.id FROM t_temp14_l l LEFT JOIN t_temp14_r r ON l.tz = r.tz ORDER BY l.id, r.id;',
        expect_yaap=True,
    )
    assert_parity(
        'item14_interval_intersect_except',
        'SELECT COUNT(*), '
        '(SELECT COUNT(*) FROM (SELECT iv FROM t_temp14_l EXCEPT SELECT iv FROM t_temp14_r) e) '
        'FROM (SELECT iv FROM t_temp14_l INTERSECT SELECT iv FROM t_temp14_r) i;',
        expect_yaap=True,
    )
    assert_parity(
        'item14_timetz_intersect_except',
        'SELECT (SELECT COUNT(*) FROM (SELECT tz FROM t_temp14_l INTERSECT SELECT tz FROM t_temp14_r) i), '
        '(SELECT COUNT(*) FROM (SELECT tz FROM t_temp14_l EXCEPT SELECT tz FROM t_temp14_r) e);',
        expect_yaap=True,
    )
    assert_parity(
        'item14_interval_timetz_order_topn',
        'SELECT id, iv, tz FROM t_temp14_l ORDER BY iv NULLS FIRST, tz DESC NULLS LAST, id LIMIT 6;',
        expect_yaap=True,
    )
    spill_extra = "SET pg_yaap.memory_limit = '16MB';\n"
    assert_parity(
        'item14_interval_timetz_external_sort_spill',
        'SELECT id, iv, tz FROM t_sort14_big ORDER BY iv DESC, tz ASC, id LIMIT 25;',
        expect_yaap=True,
        extra_setup=spill_extra,
    )
    assert_parity(
        'item14_interval_timetz_external_full_sort_spill',
        'SELECT id, iv, tz FROM t_sort14_big ORDER BY iv ASC, tz DESC, id;',
        expect_yaap=True,
        extra_setup=spill_extra,
    )
    assert_parity(
        'item14_interval_timetz_window',
        'SELECT id, grp, iv, tz, '
        'EXTRACT(EPOCH FROM MIN(iv) OVER (PARTITION BY grp ORDER BY tz NULLS LAST, id)), '
        "(MIN(iv) OVER (PARTITION BY grp ORDER BY tz NULLS LAST, id) = '1 day'::interval), "
        'MAX(tz) OVER (PARTITION BY grp ORDER BY iv NULLS FIRST, id), '
        'ROW_NUMBER() OVER (PARTITION BY iv ORDER BY id), '
        'RANK() OVER (PARTITION BY tz ORDER BY iv, id) '
        'FROM t_temp14_l ORDER BY id;',
        expect_yaap=True,
    )
    assert_parity(
        'item14_interval_timetz_window_raw_minmax',
        'SELECT id, grp, iv, '
        'MIN(iv) OVER (PARTITION BY grp ORDER BY tz NULLS LAST, id), '
        'MAX(iv) OVER (PARTITION BY grp ORDER BY tz NULLS LAST, id) '
        'FROM t_temp14_l WHERE grp IN (2, 3) ORDER BY id;',
        expect_yaap=True,
    )
    assert_parity(
        'item14_interval_timetz_greatest_least',
        'SELECT id, '
        "GREATEST(iv, '1 day'::interval, NULL::interval) AS g_iv, "
        "LEAST(iv, '25 hours'::interval, '24 hours'::interval) AS l_iv, "
        "GREATEST(tz, '09:00+01'::timetz) AS g_tz, "
        "LEAST(tz, '08:00+00'::timetz, NULL::timetz) AS l_tz "
        'FROM t_temp14_l ORDER BY id;',
        expect_yaap=True,
    )

    # Part C: Non-constant ArrayExpr and dynamic ScalarArrayOpExpr (array_col, ARRAY[a, b], prepared $1)
    checked_sql(f"""
CREATE TABLE {SCHEMA}.t_arr14 (
    id int,
    val int,
    a int,
    b int,
    c int,
    arr int[],
    txt text,
    tarr text[]
);
INSERT INTO {SCHEMA}.t_arr14 VALUES
    (1, 10, 10, 20, 30, ARRAY[10, 20, 30], 'alpha', ARRAY['a%', 'b%']),
    (2, 15, 10, 20, 30, ARRAY[10, NULL, 30], 'beta', ARRAY['b%', NULL]),
    (3, 20, 5, 15, 25, ARRAY[20, NULL, 30], 'gamma', ARRAY['x%', 'y%']),
    (4, 99, 1, 2, 3, ARRAY[]::int[], 'delta', ARRAY[]::text[]),
    (5, NULL, 1, NULL, 3, ARRAY[]::int[], NULL, ARRAY[]::text[]),
    (6, NULL, NULL, 2, 3, ARRAY[10, 20], NULL, ARRAY['z%']),
    (7, 10, 7, 8, 9, NULL, 'eps', NULL),
    (8, 25, 25, NULL, 30, ARRAY[1, 2], 'alpha2', ARRAY[NULL::text, 'z%']);
""")

    assert_parity(
        'item14_array_expr_non_const',
        'SELECT id, '
        'ARRAY[a, b, NULL] AS arr_int, '
        'array_length(ARRAY[a, b, c], 1) AS arr_len, '
        'ARRAY[a, b] || ARRAY[c] AS arr_cat, '
        "ARRAY[txt, 'tag'] AS arr_txt "
        'FROM t_arr14 ORDER BY id;',
        expect_yaap=True,
    )
    assert_parity(
        'item14_scalar_array_op_col_and_inline_select',
        'SELECT id, '
        'val = ANY(arr) AS eq_any_col, '
        'val <> ALL(arr) AS ne_all_col, '
        'val < ANY(arr) AS lt_any_col, '
        'txt LIKE ANY(tarr) AS like_any_col, '
        'val = ANY(ARRAY[a, b, NULL]) AS eq_any_dyn, '
        'val <> ALL(ARRAY[b, c]) AS ne_all_dyn, '
        "txt LIKE ANY(ARRAY['a%', NULL, 'e%']) AS like_any_dyn "
        'FROM t_arr14 ORDER BY id;',
        expect_yaap=True,
    )
    assert_parity(
        'item14_scalar_array_op_where_filters',
        'SELECT id FROM t_arr14 WHERE val = ANY(arr) ORDER BY id;',
        expect_yaap=True,
    )
    assert_parity(
        'item14_scalar_array_op_all_where_filter',
        'SELECT id FROM t_arr14 WHERE val <> ALL(arr) AND val = ANY(ARRAY[a, b, 99]) ORDER BY id;',
        expect_yaap=True,
    )

    prep_saop = (
        'PREPARE p_saop14(int[]) AS '
        'SELECT id, val = ANY($1) AS eq_any_p, val <> ALL($1) AS ne_all_p '
        'FROM t_arr14 ORDER BY id;\n'
    )
    exec_saop = (
        "EXECUTE p_saop14('{10, 20}');\n"
        "EXECUTE p_saop14('{10, NULL}');\n"
        "EXECUTE p_saop14('{}');\n"
        "EXECUTE p_saop14(NULL::int[]);\n"
    )
    for workers in (1, 4):
        for cache_mode in ('force_custom_plan', 'force_generic_plan'):
            exp_saop = checked_sql(
                setup_prefix(workers=workers, enabled=True)
                + f"SET plan_cache_mode = {cache_mode};\n"
                + prep_saop
                + "EXPLAIN (COSTS OFF) EXECUTE p_saop14('{10, 20}');\n"
                + "DEALLOCATE p_saop14;\n"
            )
            if 'Planner: YAAP optimizer' not in exp_saop:
                raise AssertionError(
                    f'item14_prepared_saop (workers={workers}, mode={cache_mode}) fell back to PG:\n{exp_saop}'
                )
            pg_p = checked_sql(
                setup_prefix(workers=1, enabled=False)
                + f"SET plan_cache_mode = {cache_mode};\n"
                + prep_saop + exec_saop + "DEALLOCATE p_saop14;\n"
            )
            yaap_p = checked_sql(
                setup_prefix(workers=workers, enabled=True)
                + f"SET plan_cache_mode = {cache_mode};\n"
                + prep_saop + exec_saop + "DEALLOCATE p_saop14;\n"
            )
            if yaap_p != pg_p:
                raise AssertionError(
                    f'item14_prepared_saop (workers={workers}, mode={cache_mode}) mismatch:\n'
                    f'--- PG ---\n{pg_p}\n--- YAAP ---\n{yaap_p}'
                )
    print('[PASS] item14_prepared_scalar_array_op', flush=True)


def test_item15():
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
DROP TABLE IF EXISTS t_agg15, t_agg15_float, t_agg15_numspec, t_agg15_big;

CREATE TABLE t_agg15 (
    id int,
    grp int,
    a int,
    b int,
    i2 int2,
    i8 bigint,
    f4 float4,
    f8 float8,
    d numeric(10, 2),
    flg bool,
    txt text,
    delim text,
    raw bytea,
    iv interval,
    dt date,
    c1 char(1)
);
INSERT INTO t_agg15 VALUES
    (1,  1, 10, 100, 1::int2,  1000::bigint, 1.5::float4, 1.5::float8, 10.50, true,  'bb', ',',  '\\x6162'::bytea, '1 day'::interval,  '2026-01-01', 'a'),
    (2,  1, 10, 200, 2::int2,  2000::bigint, 2.5::float4, 2.5::float8, 20.50, true,  'aa', ',',  '\\x6364'::bytea, '3 days'::interval, '2026-01-03', 'b'),
    (3,  1, 20, 100, 3::int2,  2000::bigint, 3.5::float4, 3.5::float8, 30.00, false, 'bb', ';',  '\\x6566'::bytea, '2 days'::interval, '2026-01-02', 'a'),
    (4,  1, NULL, 100, NULL,   NULL,         NULL,        NULL,        NULL,  NULL,  NULL, NULL, NULL,             NULL,               NULL,         NULL),
    (5,  1, 30, NULL, -1::int2, 3000::bigint, 4.5::float4, 4.5::float8, 40.00, true, '',  '|',  '\\x00ff'::bytea, '5 days'::interval, '2026-01-05', 'c'),
    (6,  2, -1, -2, -5::int2,  -500::bigint, -1.5::float4, -1.5::float8, -5.25, false, 'cc', '-', '\\x3132'::bytea, '10 hours'::interval, '2026-02-01', 'z'),
    (7,  2, -1, -2, -5::int2,  -500::bigint, -1.5::float4, -1.5::float8, -5.25, false, 'dd', '-', '\\x3334'::bytea, '20 hours'::interval, '2026-02-02', 'z'),
    (8,  2, NULL, NULL, 7::int2, 700::bigint, 2.0::float4, 2.0::float8, 12.75, false, 'aa', NULL, '\\x3536'::bytea, '30 hours'::interval, '2026-02-03', 'y'),
    (9,  3, 42, 42,  4::int2,  42::bigint,   4.0::float4, 4.0::float8, 42.00, true,  'eq', ',',  '\\x6768'::bytea, '1 hour'::interval, '2026-03-01', 'm'),
    (10, 3, 42, 42,  4::int2,  42::bigint,   4.0::float4, 4.0::float8, 42.00, true,  'eq', ',',  '\\x696a'::bytea, '1 hour'::interval, '2026-03-01', 'm'),
    (11, 4, 99, 1,   9::int2,  99::bigint,   9.0::float4, 9.0::float8, 99.00, false, 'single', ',', '\\x6b'::bytea, '4 hours'::interval, '2026-04-01', 's'),
    (12, NULL, 7, 8, 7::int2,  70::bigint,   7.0::float4, 7.0::float8, 7.75,  true,  'nulgrp', ',', '\\x6e'::bytea, '2 hours'::interval, '2026-05-01', 'n');

CREATE TABLE t_agg15_float (grp int, f4 float4, f8 float8);
INSERT INTO t_agg15_float VALUES
    (1, 1.5, 2.0),
    (1, 3.5, 4.0),
    (1, NULL, 6.0),
    (2, '-0.0', '-0.0'),
    (2, '-0.0', '-0.0'),
    (3, 'NaN', 'NaN'),
    (3, 1.0, 2.0),
    (4, 'Infinity', 'Infinity'),
    (4, 1.0, 2.0),
    (5, '-Infinity', '-Infinity'),
    (5, 'Infinity', 'Infinity'),
    (6, 5.0, 5.0);

CREATE TABLE t_agg15_numspec (grp int, d numeric);
INSERT INTO t_agg15_numspec VALUES
    (1, 10.00), (1, 20.00), (1, 30.00),
    (2, 'NaN'), (2, 10.00),
    (3, 'Infinity'), (3, 10.00),
    (4, '-Infinity'), (4, 'Infinity');

CREATE TABLE t_agg15_big AS
SELECT
    g AS id,
    (g % 200) AS grp,
    (g % 17) AS a,
    (g % 13) AS b,
    (g % 5 = 0) AS flg,
    'val_' || (g % 29)::text || '_' || repeat('x', 32) AS txt,
    (g % 100)::numeric(10, 2) AS d
FROM generate_series(1, 5000) AS g;
""")

    # 1. FILTER (WHERE ...) across aggregate kinds, including 100%-filtered and empty table
    assert_parity(
        'item15_filter_all_kinds',
        """
        SELECT
            grp,
            COUNT(*) FILTER (WHERE flg) AS cnt_star_f,
            COUNT(*) FILTER (WHERE false) AS cnt_star_false,
            COUNT(a) FILTER (WHERE id % 2 = 0) AS cnt_col_f,
            SUM(i8) FILTER (WHERE flg IS TRUE) AS sum_i8_f,
            SUM(d) FILTER (WHERE d > 0) AS sum_d_f,
            AVG(d) FILTER (WHERE flg)::numeric(18, 4) AS avg_d_f,
            MIN(txt) FILTER (WHERE txt <> '') AS min_txt_f,
            MAX(i2) FILTER (WHERE a IS NOT NULL) AS max_i2_f,
            BOOL_AND(flg) FILTER (WHERE id <= 10) AS ba_f,
            BOOL_OR(flg) FILTER (WHERE id >= 6) AS bo_f,
            BIT_AND(a) FILTER (WHERE a > 0) AS band_f,
            BIT_OR(a) FILTER (WHERE a > 0) AS bor_f,
            BIT_XOR(a) FILTER (WHERE a IS NOT NULL) AS bxor_f,
            STRING_AGG(txt, ',' ORDER BY id) FILTER (WHERE txt IS NOT NULL AND id <= 8) AS sagg_f,
            ARRAY_AGG(a ORDER BY id) FILTER (WHERE b IS NOT NULL) AS aagg_f,
            PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY a) FILTER (WHERE flg) AS pcont_f,
            PERCENTILE_DISC(0.5) WITHIN GROUP (ORDER BY txt) FILTER (WHERE a IS NOT NULL) AS pdisc_f,
            MODE() WITHIN GROUP (ORDER BY c1) FILTER (WHERE id <= 10) AS mode_f,
            COUNT(DISTINCT a) FILTER (WHERE b IS NOT NULL) AS cd_f,
            SUM(DISTINCT a) FILTER (WHERE flg) AS sd_f
        FROM t_agg15
        GROUP BY grp
        ORDER BY grp NULLS LAST;
        """,
        test_jit_modes=True,
    )
    assert_parity(
        'item15_filter_empty_and_ungrouped',
        """
        SELECT
            COUNT(*) FILTER (WHERE val > 0) AS c_empty,
            SUM(val) FILTER (WHERE val > 0) AS s_empty,
            STRING_AGG(val::text, ',') FILTER (WHERE val > 0) AS sa_empty,
            ARRAY_AGG(val) FILTER (WHERE val > 0) AS aa_empty,
            PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY val) FILTER (WHERE val > 0) AS pc_empty
        FROM t_empty;
        """,
    )

    # 2. General DISTINCT: single shared-distinct + multi-distinct (>8 distinct aggs) + ROW(a, b)
    assert_parity(
        'item15_single_shared_distinct_sum',
        'SELECT SUM(DISTINCT a) FROM t_agg15;',
        test_jit_modes=True,
    )
    assert_parity(
        'item15_single_shared_distinct_filter',
        'SELECT COUNT(DISTINCT a) FILTER (WHERE flg) FROM t_agg15;',
    )
    assert_parity(
        'item15_count_distinct_row',
        'SELECT grp, COUNT(DISTINCT ROW(a, b)), COUNT(DISTINCT ROW(a, b, txt)) FROM t_agg15 GROUP BY grp ORDER BY grp NULLS LAST;',
        test_jit_modes=True,
    )
    assert_parity(
        'item15_count_distinct_row_all_nulls',
        'SELECT COUNT(DISTINCT ROW(a, b)) FROM (VALUES (1, NULL::int), (NULL, 1), (NULL, NULL), (NULL, NULL), (1, NULL)) AS v(a, b);',
    )
    assert_parity(
        'item15_array_agg_distinct_keep_nulls',
        'SELECT grp, ARRAY_AGG(DISTINCT a ORDER BY a ASC NULLS FIRST), STRING_AGG(DISTINCT txt, \',\' ORDER BY txt DESC) FROM t_agg15 GROUP BY grp ORDER BY grp NULLS LAST;',
        test_jit_modes=True,
    )
    assert_parity(
        'item15_multi_distinct_over_8_ungrouped',
        """
        SELECT
            COUNT(DISTINCT a) AS d1,
            COUNT(DISTINCT b) AS d2,
            COUNT(DISTINCT i2) AS d3,
            COUNT(DISTINCT i8) AS d4,
            COUNT(DISTINCT txt) AS d5,
            COUNT(DISTINCT c1) AS d6,
            COUNT(DISTINCT dt) AS d7,
            COUNT(DISTINCT ROW(a, b)) AS d8,
            SUM(DISTINCT a) AS d9,
            SUM(DISTINCT i8) AS d10,
            BOOL_AND(DISTINCT flg) AS d11,
            BIT_XOR(DISTINCT i2) AS d12,
            STRING_AGG(DISTINCT c1, '' ORDER BY c1) AS d13,
            ARRAY_AGG(DISTINCT a ORDER BY a DESC NULLS LAST) AS d14,
            CORR(DISTINCT f8, i8)::numeric(18, 6) AS d15,
            COVAR_SAMP(DISTINCT f8, i8)::numeric(18, 6) AS d16,
            COUNT(*) AS cnt_all,
            SUM(i8) AS sum_all
        FROM t_agg15;
        """,
    )
    assert_parity(
        'item15_multi_distinct_over_8_grouped',
        """
        SELECT
            grp,
            COUNT(DISTINCT a) AS d1,
            COUNT(DISTINCT b) AS d2,
            COUNT(DISTINCT i2) AS d3,
            COUNT(DISTINCT i8) AS d4,
            COUNT(DISTINCT txt) AS d5,
            COUNT(DISTINCT c1) AS d6,
            COUNT(DISTINCT dt) AS d7,
            COUNT(DISTINCT ROW(a, b)) AS d8,
            SUM(DISTINCT a) AS d9,
            BIT_OR(DISTINCT a) FILTER (WHERE a > 0) AS d10,
            ARRAY_AGG(DISTINCT b ORDER BY b ASC NULLS FIRST) AS d11,
            COUNT(*) AS cnt_all
        FROM t_agg15
        GROUP BY grp
        ORDER BY grp NULLS LAST;
        """,
        test_jit_modes=True,
    )

    # 3. Extended built-ins: BOOL_*, EVERY, BIT_*, INT/NUMERIC STDDEV_POP / VAR_*
    assert_parity(
        'item15_bool_and_bit_aggregates',
        """
        SELECT
            grp,
            BOOL_AND(flg) AS ba,
            EVERY(flg) AS ev,
            BOOL_OR(flg) AS bo,
            BIT_AND(i2) AS bi2_a,
            BIT_OR(i2) AS bi2_o,
            BIT_XOR(i2) AS bi2_x,
            BIT_AND(a) AS bi4_a,
            BIT_OR(a) AS bi4_o,
            BIT_XOR(a) AS bi4_x,
            BIT_AND(i8) AS bi8_a,
            BIT_OR(i8) AS bi8_o,
            BIT_XOR(i8) AS bi8_x
        FROM t_agg15
        GROUP BY grp
        ORDER BY grp NULLS LAST;
        """,
        test_jit_modes=True,
    )
    # Perfect-hash GROUP BY tiny integer key with BOOL_*/BIT_*/CORR
    assert_parity(
        'item15_perfect_hash_bool_bit_corr',
        """
        SELECT
            k,
            BOOL_AND(flg) AS ba,
            BOOL_OR(flg) AS bo,
            BIT_XOR(v) AS bx,
            ROUND(COALESCE(CORR(y, x), 0)::numeric, 6) AS cr
        FROM (
            SELECT grp AS k, flg, COALESCE(a, 0) AS v, f8 AS y, b::float8 AS x
            FROM t_agg15
            WHERE grp IS NOT NULL
        ) sub
        GROUP BY k
        ORDER BY k;
        """,
        test_jit_modes=True,
    )
    assert_parity(
        'item15_float_aggregates_and_specials',
        """
        SELECT
            grp,
            SUM(f4) AS sf4,
            AVG(f4) AS af4,
            MIN(f4) AS mnf4,
            MAX(f4) AS mxf4,
            SUM(f8) AS sf8,
            AVG(f8) AS af8,
            MIN(f8) AS mnf8,
            MAX(f8) AS mxf8,
            ROUND((STDDEV_POP(f8) FILTER (WHERE grp IN (1, 2, 6)))::numeric(20, 6), 6) AS sdp_fin,
            ROUND((STDDEV_SAMP(f8) FILTER (WHERE grp IN (1, 2, 6)))::numeric(20, 6), 6) AS sds_fin,
            ROUND((VAR_POP(f8) FILTER (WHERE grp IN (1, 2, 6)))::numeric(20, 6), 6) AS vp_fin,
            ROUND((VAR_SAMP(f8) FILTER (WHERE grp IN (1, 2, 6)))::numeric(20, 6), 6) AS vs_fin,
            STDDEV_POP(f8) FILTER (WHERE grp IN (3, 4, 5)) AS sdp_spec,
            VAR_SAMP(f4) FILTER (WHERE grp IN (3, 4, 5)) AS vs_spec
        FROM t_agg15_float
        GROUP BY grp
        ORDER BY grp;
        """,
    )
    assert_parity(
        'item15_int_and_numeric_stddev_var_specials',
        """
        SELECT
            grp,
            ROUND(STDDEV_POP(a)::numeric, 6) AS a_sdp,
            ROUND(VAR_SAMP(a)::numeric, 6) AS a_vs,
            ROUND(VARIANCE(i8)::numeric, 6) AS i8_var,
            ROUND(VAR_POP(d)::numeric, 6) AS d_vp,
            ROUND(STDDEV_POP(d)::numeric, 6) AS d_sdp,
            ROUND(VAR_SAMP(d)::numeric, 6) AS d_vs
        FROM t_agg15
        GROUP BY grp
        ORDER BY grp NULLS LAST;
        """,
    )
    assert_parity(
        'item15_numeric_specials_stddev_var',
        """
        SELECT
            grp,
            ROUND((SUM(d) FILTER (WHERE grp = 1))::numeric(20, 6), 6) AS sd_fin,
            ROUND((AVG(d) FILTER (WHERE grp = 1))::numeric(20, 6), 6) AS ad_fin,
            ROUND((STDDEV_POP(d) FILTER (WHERE grp = 1))::numeric(20, 6), 6) AS sdp_fin,
            ROUND((VAR_SAMP(d) FILTER (WHERE grp = 1))::numeric(20, 6), 6) AS vs_fin,
            ROUND((VAR_POP(d) FILTER (WHERE grp = 1))::numeric(20, 6), 6) AS vp_fin,
            SUM(d) FILTER (WHERE grp IN (2, 3, 4)) AS sd_spec,
            AVG(d) FILTER (WHERE grp IN (2, 3, 4)) AS ad_spec,
            STDDEV_POP(d) FILTER (WHERE grp IN (2, 3, 4)) AS sdp_spec,
            VAR_SAMP(d) FILTER (WHERE grp IN (2, 3, 4)) AS vs_spec,
            VAR_POP(d) FILTER (WHERE grp IN (2, 3, 4)) AS vp_spec
        FROM t_agg15_numspec
        GROUP BY grp
        ORDER BY grp;
        """,
    )
    assert_parity(
        'item15_corr_and_covar',
        """
        SELECT
            grp,
            ROUND(CORR(f8, b)::numeric(20, 8), 8) AS corr_fb,
            ROUND(COVAR_POP(f8, b)::numeric(20, 8), 8) AS covp_fb,
            ROUND(COVAR_SAMP(f8, b)::numeric(20, 8), 8) AS covs_fb,
            CORR(a, a) AS corr_const_zero_var
        FROM t_agg15
        GROUP BY grp
        ORDER BY grp NULLS LAST;
        """,
        test_jit_modes=True,
    )

    # 4. STRING_AGG & ARRAY_AGG
    assert_parity(
        'item15_string_agg_text_bytea_orderby',
        """
        SELECT
            grp,
            STRING_AGG(txt, ',' ORDER BY a ASC NULLS FIRST, id DESC) AS sa_multi,
            STRING_AGG(txt, delim ORDER BY id) AS sa_var_delim,
            STRING_AGG(txt, NULL ORDER BY id) AS sa_null_delim,
            STRING_AGG(raw, '\\x2d'::bytea ORDER BY id) AS sa_bytea
        FROM t_agg15
        GROUP BY grp
        ORDER BY grp NULLS LAST;
        """,
        test_jit_modes=True,
    )
    assert_parity(
        'item15_array_agg_types_and_orderby',
        """
        SELECT
            grp,
            ARRAY_AGG(a ORDER BY id) AS aa_int,
            ARRAY_AGG(txt ORDER BY txt DESC NULLS LAST, id ASC) AS aa_txt,
            ARRAY_AGG(d ORDER BY id) AS aa_dec,
            ARRAY_AGG(dt ORDER BY id) AS aa_dt,
            ARRAY_AGG(flg ORDER BY id) AS aa_bool,
            ARRAY_AGG(c1 ORDER BY id) AS aa_char1,
            ARRAY_AGG(iv ORDER BY id) AS aa_iv
        FROM t_agg15
        GROUP BY grp
        ORDER BY grp NULLS LAST;
        """,
        test_jit_modes=True,
    )

    # 5. Ordered-set aggregates: PERCENTILE_CONT, PERCENTILE_DISC, MODE
    assert_parity(
        'item15_percentile_cont_disc_mode',
        """
        SELECT
            grp,
            ROUND(PERCENTILE_CONT(0.0) WITHIN GROUP (ORDER BY d)::numeric(20, 6), 6) AS pc_0,
            ROUND(PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY a)::numeric(20, 6), 6) AS pc_25,
            ROUND(PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY f8)::numeric(20, 6), 6) AS pc_50_desc,
            PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY iv) AS pc_iv,
            PERCENTILE_CONT(NULL::float8) WITHIN GROUP (ORDER BY a) AS pc_null,
            PERCENTILE_DISC(0.0) WITHIN GROUP (ORDER BY txt) AS pd_0,
            PERCENTILE_DISC(0.5) WITHIN GROUP (ORDER BY txt) AS pd_50,
            PERCENTILE_DISC(1.0) WITHIN GROUP (ORDER BY txt) AS pd_100,
            PERCENTILE_DISC(0.5) WITHIN GROUP (ORDER BY dt) AS pd_dt,
            PERCENTILE_DISC(0.5) WITHIN GROUP (ORDER BY iv) AS pd_iv,
            PERCENTILE_DISC(0.5) WITHIN GROUP (ORDER BY d) AS pd_d,
            MODE() WITHIN GROUP (ORDER BY c1 ASC) AS mode_c1_asc,
            MODE() WITHIN GROUP (ORDER BY c1 DESC) AS mode_c1_desc,
            MODE() WITHIN GROUP (ORDER BY a ASC) AS mode_a
        FROM t_agg15
        GROUP BY grp
        ORDER BY grp NULLS LAST;
        """,
        test_jit_modes=True,
    )
    assert_parity(
        'item15_percentile_out_of_range_and_empty',
        'SELECT PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY val), MODE() WITHIN GROUP (ORDER BY val) FROM t_empty;',
    )
    assert_error(
        'item15_percentile_neg_error',
        'SELECT PERCENTILE_CONT(-0.1) WITHIN GROUP (ORDER BY a) FROM t_agg15;',
        'between 0 and 1',
        expect_yaap=True,
    )
    assert_error(
        'item15_percentile_over1_error',
        'SELECT PERCENTILE_DISC(1.1) WITHIN GROUP (ORDER BY a) FROM t_agg15;',
        'between 0 and 1',
        expect_yaap=True,
    )
    assert_error(
        'item15_percentile_nan_error',
        "SELECT PERCENTILE_CONT('NaN'::float8) WITHIN GROUP (ORDER BY a) FROM t_agg15;",
        'between 0 and 1',
        expect_yaap=True,
    )
    assert_error(
        'item15_percentile_empty_table_neg_error',
        'SELECT PERCENTILE_CONT(-0.5) WITHIN GROUP (ORDER BY val) FROM t_empty;',
        'between 0 and 1',
        expect_yaap=True,
    )
    assert_error(
        'item15_percentile_filtered_all_out_neg_error',
        'SELECT PERCENTILE_CONT(1.5) WITHIN GROUP (ORDER BY a) FILTER (WHERE false) FROM t_agg15;',
        'between 0 and 1',
        expect_yaap=True,
    )

    # 6. Parallel 1MB soft-limit spill stress on LIST_AGG + DISTINCT + FILTER (and non-distinct LIST_AGG)
    spill_guc = "SET pg_yaap.memory_limit = '16MB';\n"
    assert_parity(
        'item15_spill_1mb_list_agg_distinct_filter',
        """
        SELECT
            grp,
            COUNT(*) AS c,
            COUNT(DISTINCT a) AS cd_a,
            SUM(DISTINCT b) FILTER (WHERE flg) AS sd_b_f,
            STRING_AGG(txt, ',' ORDER BY id) FILTER (WHERE a < 10) AS sa_f,
            ARRAY_AGG(DISTINCT a ORDER BY a) AS aa_d,
            ROUND(PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY d)::numeric(20, 4), 4) AS pc_d,
            MODE() WITHIN GROUP (ORDER BY b) AS m_b
        FROM t_agg15_big
        GROUP BY grp
        ORDER BY grp;
        """,
        extra_setup=spill_guc,
        workers_list=(1, 4),
    )
    assert_parity(
        'item15_spill_1mb_list_agg_nondistinct_parallel',
        """
        SELECT
            grp,
            COUNT(*) AS c,
            STRING_AGG(txt, ',' ORDER BY id) FILTER (WHERE a < 12) AS sa_f,
            ARRAY_AGG(d ORDER BY id DESC) AS aa_d,
            PERCENTILE_DISC(0.5) WITHIN GROUP (ORDER BY d) AS pd_d,
            MODE() WITHIN GROUP (ORDER BY a) AS m_a
        FROM t_agg15_big
        GROUP BY grp
        ORDER BY grp;
        """,
        extra_setup=spill_guc,
        workers_list=(1, 4),
    )

    # 7. Intentional fallback checks
    assert_parity(
        'item15_fallback_2d_array_agg',
        'SELECT ARRAY_AGG(arr ORDER BY arr) FROM (VALUES (ARRAY[1, 2]), (ARRAY[3, 4])) AS v(arr);',
        expect_yaap=False,
    )
    assert_parity(
        'item15_fallback_array_percentile',
        'SELECT PERCENTILE_CONT(ARRAY[0.25, 0.75]) WITHIN GROUP (ORDER BY a) FROM t_agg15;',
        expect_yaap=False,
    )
    assert_parity(
        'item15_fallback_hypothetical_rank',
        'SELECT RANK(20) WITHIN GROUP (ORDER BY a) FROM t_agg15;',
        expect_yaap=False,
    )


def test_item16():
    checked_sql(f"""
SET search_path TO {SCHEMA}, public;
DROP TABLE IF EXISTS t_win16, t_win16_big;

CREATE TABLE t_win16 (
    id int,
    grp int,
    k int,
    v int,
    nth_idx int,
    nb int,
    d numeric(10, 2),
    d30 numeric(30, 4),
    f8 float8,
    flg bool,
    txt text,
    bp char(4),
    c1 char(1),
    dt date,
    iv interval
);
INSERT INTO t_win16 VALUES
    (1,  1, 10,   100, 1,    3, 10.50, 100000000000000000000.1000, 1.5, true,  'short1', 'aa  ', 'a', '2026-01-01', '1 day'::interval),
    (2,  1, 10,   200, 2,    3, 20.25, 200000000000000000000.2000, 2.5, false, 'long_string_alpha', 'ab  ', 'b', '2026-01-02', '2 days'::interval),
    (3,  1, 20,   NULL, 2,   3, NULL,  NULL,                       NULL, true,  NULL, NULL, NULL, '2026-01-03', '3 days'::interval),
    (4,  1, 20,   300, 3,    3, 30.00, 300000000000000000000.3000, 3.5, true,  'long_string_beta!', 'bb  ', 'c', '2026-01-04', '4 days'::interval),
    (5,  1, 20,   400, 10,   3, 40.75, -50.2500,                   4.5, false, 'mid', 'cc  ', 'd', '2026-01-05', '5 days'::interval),
    (6,  1, 30,   500, NULL, 3, 50.00, 60.0000,                    5.5, true,  'z9', 'zz  ', 'z', '2026-01-06', '10 days'::interval),
    (7,  1, NULL, 600, 2,    3, 60.50, 70.0000,                    6.5, true,  'nullk1', 'nk  ', 'n', '2026-01-07', '12 days'::interval),
    (8,  1, NULL, 700, 1,    3, 70.50, 80.0000,                    7.5, false, 'nullk2', 'nk2 ', 'm', '2026-01-08', '15 days'::interval),
    (9,  2, 5,    10,  2,    NULL, 5.00, 5.0000,                   0.5, true,  'g2a', 'g2  ', 'x', '2026-02-01', '1 hour'::interval),
    (10, 2, 5,    20,  1,    3,    5.50, 5.5000,                   1.5, true,  'g2b_very_long_string', 'g2b ', 'y', '2026-02-02', '2 hours'::interval),
    (11, 2, 15,   30,  2,    3,   15.00, 15.0000,                  2.5, false, 'g2c', 'g2c ', 'z', '2026-02-03', '3 hours'::interval),
    (12, 2, 25,   40,  3,    3,   25.00, 25.0000,                  3.5, true,  'g2d', 'g2d ', 'w', '2026-02-04', '4 hours'::interval),
    (13, 3, 1,    999, 1,    5,   99.99, 99.9900,                  9.0, true,  'solo', 's   ', 's', '2026-03-01', '1 second'::interval),
    (14, 4, 1,    11,  1,    NULL, 1.00, 1.0000,                   1.0, false, 'n4a', 'n4a ', 'p', '2026-04-01', '5 minutes'::interval),
    (15, 4, 2,    22,  1,    NULL, 2.00, 2.0000,                   2.0, true,  'n4b', 'n4b ', 'q', '2026-04-02', '10 minutes'::interval);

CREATE TABLE t_win16_big AS
SELECT
    g AS id,
    (g % 80) AS grp,
    ((g / 3) % 25) AS k,
    CASE WHEN g % 11 = 0 THEN NULL ELSE (g % 500) END AS v,
    'wval_' || (g % 31)::text || '_' || repeat('w', 36) AS txt,
    (g % 100)::numeric(10, 2) AS d
FROM generate_series(1, 4000) AS g;
""")

    # 1. FIRST_VALUE, LAST_VALUE, NTH_VALUE across ROWS, RANGE (with offsets), GROUPS, and multiple types
    assert_parity(
        'item16_value_funcs_frames_and_types',
        """
        SELECT
            id, grp,
            FIRST_VALUE(v) OVER w_rows AS fv_v_rows,
            LAST_VALUE(v) OVER w_rows AS lv_v_rows,
            NTH_VALUE(v, 1) OVER w_rows AS nv1_v_rows,
            NTH_VALUE(v, 2) OVER w_rows AS nv2_v_rows,
            NTH_VALUE(v, 100) OVER w_rows AS nv100_v_rows,
            NTH_VALUE(v, nth_idx) OVER w_rows AS nvdyn_v_rows,
            NTH_VALUE(v, NULL::int) OVER w_rows AS nvnull_v_rows,
            FIRST_VALUE(txt) OVER w_def_det AS fv_txt_def,
            LAST_VALUE(txt) OVER w_def_det AS lv_txt_def,
            NTH_VALUE(txt, 2) OVER w_def_det AS nv2_txt_def,
            FIRST_VALUE(k) OVER w_def_ties AS fv_k_ties,
            LAST_VALUE(k) OVER w_def_ties AS lv_k_ties,
            FIRST_VALUE(bp) OVER w_rows AS fv_bp,
            LAST_VALUE(c1) OVER w_rows AS lv_c1,
            NTH_VALUE(d30, 2) OVER w_rows AS nv2_d30,
            FIRST_VALUE(d) OVER (PARTITION BY grp ORDER BY k, id ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) AS fv_full,
            LAST_VALUE(iv) OVER (PARTITION BY grp ORDER BY dt RANGE BETWEEN '2 days'::interval PRECEDING AND '1 day'::interval FOLLOWING) AS lv_iv_range_off,
            FIRST_VALUE(dt) OVER (PARTITION BY grp ORDER BY d NULLS FIRST RANGE BETWEEN 10.0 PRECEDING AND 15.0 FOLLOWING) AS fv_dt_range_num,
            LAST_VALUE(flg) OVER (PARTITION BY grp ORDER BY k, id GROUPS BETWEEN 1 PRECEDING AND 1 FOLLOWING) AS lv_flg_groups
        FROM t_win16
        WINDOW
            w_rows AS (PARTITION BY grp ORDER BY id ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING),
            w_def_det AS (PARTITION BY grp ORDER BY k NULLS FIRST, id),
            w_def_ties AS (PARTITION BY grp ORDER BY k NULLS FIRST)
        ORDER BY id;
        """,
        test_jit_modes=True,
    )

    # 2. NTILE, PERCENT_RANK, CUME_DIST
    assert_parity(
        'item16_ntile_percent_rank_cume_dist',
        """
        SELECT
            id, grp, k,
            NTILE(3) OVER (PARTITION BY grp ORDER BY id) AS nt3,
            NTILE(1) OVER (PARTITION BY grp ORDER BY id) AS nt1,
            NTILE(10) OVER (PARTITION BY grp ORDER BY id) AS nt10,
            NTILE(nb) OVER (PARTITION BY grp ORDER BY id) AS nt_col,
            ROUND(PERCENT_RANK() OVER (PARTITION BY grp ORDER BY k NULLS FIRST)::numeric(20, 10), 10) AS pr_nf,
            ROUND(CUME_DIST() OVER (PARTITION BY grp ORDER BY k NULLS FIRST)::numeric(20, 10), 10) AS cd_nf,
            ROUND(PERCENT_RANK() OVER (PARTITION BY grp ORDER BY k DESC NULLS LAST)::numeric(20, 10), 10) AS pr_desc,
            ROUND(CUME_DIST() OVER (PARTITION BY grp ORDER BY k DESC NULLS LAST)::numeric(20, 10), 10) AS cd_desc,
            ROUND(PERCENT_RANK() OVER ()::numeric(20, 10), 10) AS pr_unord,
            ROUND(CUME_DIST() OVER ()::numeric(20, 10), 10) AS cd_unord
        FROM t_win16
        ORDER BY id;
        """,
        test_jit_modes=True,
    )

    # 3. GROUPS frame mode (bounds, folded expr offsets, INT64_MAX overflow boundary, NULLs)
    assert_parity(
        'item16_groups_frame_mode',
        """
        SELECT
            id, grp, k,
            SUM(v) OVER (PARTITION BY grp ORDER BY k NULLS FIRST GROUPS BETWEEN 1 PRECEDING AND 1 FOLLOWING) AS g_sum_1_1,
            COUNT(*) OVER (PARTITION BY grp ORDER BY k NULLS FIRST GROUPS BETWEEN 2 PRECEDING AND 1 PRECEDING) AS g_cnt_p2_p1,
            COUNT(v) OVER (PARTITION BY grp ORDER BY k NULLS FIRST GROUPS BETWEEN 1 FOLLOWING AND 2 FOLLOWING) AS g_cntv_f1_f2,
            MIN(txt) OVER (PARTITION BY grp ORDER BY k NULLS LAST GROUPS BETWEEN CURRENT ROW AND 1 FOLLOWING) AS g_min_cr_f1,
            MAX(d) OVER (PARTITION BY grp ORDER BY k DESC NULLS FIRST GROUPS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS g_max_up_cr,
            AVG(v) OVER (PARTITION BY grp ORDER BY k NULLS FIRST GROUPS BETWEEN (1 + 1) PRECEDING AND 0 FOLLOWING)::numeric(18, 4) AS g_avg_folded,
            SUM(v) OVER (PARTITION BY grp ORDER BY k GROUPS BETWEEN 9223372036854775807 PRECEDING AND 9223372036854775807 FOLLOWING) AS g_sum_i64max,
            SUM(v) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN 9223372036854775807 PRECEDING AND 9223372036854775807 FOLLOWING) AS r_sum_i64max
        FROM t_win16
        ORDER BY id;
        """,
        test_jit_modes=True,
    )

    # 4. EXCLUDE (NO OTHERS, CURRENT ROW, GROUP, TIES) across ROWS, RANGE (with offset + unordered), GROUPS, and FILTER
    assert_parity(
        'item16_exclude_all_modes_and_frames',
        """
        SELECT
            id, grp, k,
            SUM(v) OVER (w_rows ROWS BETWEEN 1 PRECEDING AND 2 FOLLOWING EXCLUDE NO OTHERS) AS r_ex_no,
            SUM(v) OVER (w_rows ROWS BETWEEN 1 PRECEDING AND 2 FOLLOWING EXCLUDE CURRENT ROW) AS r_ex_cr,
            SUM(v) OVER (w_rows ROWS BETWEEN 1 PRECEDING AND 2 FOLLOWING EXCLUDE GROUP) AS r_ex_grp,
            SUM(v) OVER (w_rows ROWS BETWEEN 1 PRECEDING AND 2 FOLLOWING EXCLUDE TIES) AS r_ex_ties,
            COUNT(*) OVER (w_rows ROWS BETWEEN 1 PRECEDING AND 2 FOLLOWING EXCLUDE CURRENT ROW) AS r_cnt_ex_cr,
            COUNT(v) OVER (w_rows ROWS BETWEEN 1 PRECEDING AND 2 FOLLOWING EXCLUDE GROUP) AS r_cntv_ex_grp,
            FIRST_VALUE(v) OVER (w_rows ROWS BETWEEN 1 PRECEDING AND 2 FOLLOWING EXCLUDE CURRENT ROW) AS r_fv_ex_cr,
            LAST_VALUE(v) OVER (w_rows ROWS BETWEEN 1 PRECEDING AND 2 FOLLOWING EXCLUDE TIES) AS r_lv_ex_ties,
            NTH_VALUE(v, 2) OVER (w_rows ROWS BETWEEN 1 PRECEDING AND 2 FOLLOWING EXCLUDE CURRENT ROW) AS r_nv2_ex_cr,
            NTH_VALUE(txt, nth_idx) OVER (w_groups_det GROUPS BETWEEN 1 PRECEDING AND 1 FOLLOWING EXCLUDE TIES) AS g_nv_ex_ties,
            SUM(d) OVER (w_range_off RANGE BETWEEN 10 PRECEDING AND 10 FOLLOWING EXCLUDE CURRENT ROW) AS ro_sum_ex_cr,
            COUNT(*) OVER (w_range_off RANGE BETWEEN 10 PRECEDING AND 10 FOLLOWING EXCLUDE GROUP) AS ro_cnt_ex_grp,
            SUM(v) FILTER (WHERE flg) OVER (w_range_off RANGE BETWEEN 10 PRECEDING AND 10 FOLLOWING EXCLUDE TIES) AS ro_sum_ex_ties_f,
            SUM(v) OVER (w_groups GROUPS BETWEEN 1 PRECEDING AND 1 FOLLOWING EXCLUDE GROUP) AS g_sum_ex_grp,
            AVG(v) OVER (w_groups GROUPS BETWEEN 1 PRECEDING AND 1 FOLLOWING EXCLUDE TIES)::numeric(18, 4) AS g_avg_ex_ties,
            COUNT(*) OVER (PARTITION BY grp ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING EXCLUDE CURRENT ROW) AS unord_ex_cr,
            COUNT(*) OVER (PARTITION BY grp ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING EXCLUDE GROUP) AS unord_ex_grp,
            COUNT(*) OVER (PARTITION BY grp ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING EXCLUDE TIES) AS unord_ex_ties
        FROM t_win16
        WINDOW
            w_rows AS (PARTITION BY grp ORDER BY k, id),
            w_range_off AS (PARTITION BY grp ORDER BY k),
            w_groups AS (PARTITION BY grp ORDER BY k NULLS FIRST),
            w_groups_det AS (PARTITION BY grp ORDER BY k NULLS FIRST, id)
        ORDER BY id;
        """,
        test_jit_modes=True,
    )

    # 5. Error & boundary behavior parity (zero/negative nth_value & ntile, negative/null frame offsets)
    assert_error(
        'item16_nth_value_zero_error',
        'SELECT NTH_VALUE(v, 0) OVER (ORDER BY id) FROM t_win16;',
        'argument of nth_value must be greater than zero',
        expect_yaap=True,
    )
    assert_error(
        'item16_nth_value_neg_on_empty_excluded_frame_error',
        'SELECT NTH_VALUE(v, -1) OVER (ORDER BY k GROUPS BETWEEN CURRENT ROW AND CURRENT ROW EXCLUDE GROUP) FROM t_win16;',
        'argument of nth_value must be greater than zero',
        expect_yaap=True,
    )
    assert_error(
        'item16_ntile_zero_error',
        'SELECT NTILE(0) OVER (ORDER BY id) FROM t_win16;',
        'argument of ntile must be greater than zero',
        expect_yaap=True,
    )
    assert_error(
        'item16_ntile_negative_error',
        'SELECT NTILE(-2) OVER (ORDER BY id) FROM t_win16;',
        'argument of ntile must be greater than zero',
        expect_yaap=True,
    )
    assert_parity(
        'item16_ntile_zero_empty_table',
        'SELECT NTILE(0) OVER (ORDER BY id), NTH_VALUE(val, 0) OVER (ORDER BY id) FROM t_empty;',
        expect_yaap=True,
    )
    assert_error(
        'item16_negative_rows_offset_fallback_error',
        'SELECT SUM(v) OVER (ORDER BY id ROWS BETWEEN -1 PRECEDING AND CURRENT ROW) FROM t_win16;',
        'frame starting offset must not be negative',
        expect_yaap=False,
    )
    assert_error(
        'item16_negative_groups_offset_fallback_error',
        'SELECT SUM(v) OVER (ORDER BY k GROUPS BETWEEN -1 PRECEDING AND CURRENT ROW) FROM t_win16;',
        'frame starting offset must not be negative',
        expect_yaap=False,
    )
    assert_error(
        'item16_null_groups_offset_fallback_error',
        'SELECT SUM(v) OVER (ORDER BY k GROUPS BETWEEN NULL::int PRECEDING AND CURRENT ROW) FROM t_win16;',
        'frame starting offset must not be null',
        expect_yaap=False,
    )

    # 6. Parallel 1MB soft-limit spill stress over multi-thousand rows
    spill_guc = "SET pg_yaap.memory_limit = '16MB';\n"
    assert_parity(
        'item16_spill_1mb_parallel_window_all',
        """
        SELECT
            id, grp,
            SUM(v) OVER (w_grp GROUPS BETWEEN 1 PRECEDING AND 1 FOLLOWING EXCLUDE CURRENT ROW) AS sum_ex_cr,
            SUM(d) OVER (w_grp GROUPS BETWEEN 1 PRECEDING AND 1 FOLLOWING EXCLUDE GROUP) AS sum_ex_grp,
            COUNT(*) OVER (w_grp GROUPS BETWEEN 1 PRECEDING AND 1 FOLLOWING EXCLUDE TIES) AS cnt_ex_ties,
            FIRST_VALUE(txt) OVER (w_grp_det GROUPS BETWEEN 1 PRECEDING AND 1 FOLLOWING EXCLUDE CURRENT ROW) AS fv_ex_cr,
            LAST_VALUE(d) OVER (w_grp_det GROUPS BETWEEN 1 PRECEDING AND 1 FOLLOWING EXCLUDE TIES) AS lv_ex_ties,
            NTH_VALUE(v, 2) OVER (w_grp_det GROUPS BETWEEN 1 PRECEDING AND 1 FOLLOWING EXCLUDE GROUP) AS nv2_ex_grp,
            NTILE(4) OVER (PARTITION BY grp ORDER BY id) AS nt4,
            ROUND(PERCENT_RANK() OVER (PARTITION BY grp ORDER BY k)::numeric(20, 8), 8) AS pr,
            ROUND(CUME_DIST() OVER (PARTITION BY grp ORDER BY k)::numeric(20, 8), 8) AS cd
        FROM t_win16_big
        WINDOW
            w_grp AS (PARTITION BY grp ORDER BY k),
            w_grp_det AS (PARTITION BY grp ORDER BY k, id)
        ORDER BY id
        LIMIT 250;
        """,
        extra_setup=spill_guc,
        workers_list=(1, 4),
    )


def test_item17():
    print('\n--- Item 17: DISTINCT ON, INTERSECT ALL / EXCEPT ALL, TABLESAMPLE ---', flush=True)
    checked_sql(f"""
    SET search_path TO {SCHEMA}, public;

    CREATE TABLE t_don17 (
        id int NOT NULL,
        grp int,
        subgrp text,
        code char(6),
        iv interval,
        tz timetz,
        val numeric(10, 2),
        num_u numeric,
        extra int,
        pad text
    );
    INSERT INTO t_don17 VALUES
        (1, 1, 'a', 'ab',     '1 day',   '10:00:00+00', 10.50, 'NaN',       100, 'p1'),
        (2, 1, 'a', 'ab    ', '2 days',  '10:00:00+00', 25.00, 5.5,         200, 'p2'),
        (3, 1, 'b', 'ab ',    '1 day',   '09:00:00+00', 25.00, 'Infinity',  50,  'p3'),
        (4, 2, 'a', 'cd',     NULL,      '12:00:00+02', 30.00, '-Infinity', 10,  'p4'),
        (5, 2, 'a', 'cd ',    '3 hours', '12:00:00+02', NULL,  -1.25,       20,  'p5'),
        (6, NULL, NULL, NULL, '1 day',   NULL,          15.00, NULL,        30,  'p6'),
        (7, NULL, NULL, '  ', '2 days',  NULL,          40.00, 'NaN',       40,  'p7'),
        (8, 3, 'x', 'xy',     '0 days',  '00:00:00+00', 7.25,  7.25,        5,   'p8');

    CREATE TABLE t_don17_big (
        id int NOT NULL,
        grp int,
        subgrp int,
        v numeric(12, 2),
        pad text
    );
    INSERT INTO t_don17_big
    SELECT i,
           CASE WHEN i % 100 = 0 THEN NULL ELSE i % 350 END,
           i % 7,
           ((i * 37) % 1000)::numeric / 10.0,
           repeat('w', 200) || '_' || i
    FROM generate_series(1, 15000) AS i;

    CREATE TABLE t_set17_l (
        a int,
        b text,
        c char(5),
        d numeric,
        iv interval,
        tz timetz
    );
    CREATE TABLE t_set17_r (
        a int,
        b text,
        c char(5),
        d numeric,
        iv interval,
        tz timetz
    );
    INSERT INTO t_set17_l VALUES
        (1, 'x', 'aa',   1.5,         '1 day',   '10:00:00+00'),
        (1, 'x', 'aa  ', 1.50,        '24 hours','10:00:00+00'),
        (1, 'x', 'aa ',  1.500,       '1 day',   '10:00:00+00'),
        (2, 'y', 'bb',   'NaN',       NULL,      NULL),
        (2, 'y', 'bb  ', 'NaN',       NULL,      NULL),
        (3, 'z', NULL,   'Infinity',  '2 days',  '12:00:00+02'),
        (NULL, NULL, 'nn', '-Infinity', '3 hours', '01:00:00-03'),
        (NULL, NULL, 'nn ', '-Infinity', '3 hours', '01:00:00-03'),
        (4, 'only_l', 'll', 9.0,      '0 sec',   '00:00:00+00'),
        (4, 'only_l', 'll', 9.0,      '0 sec',   '00:00:00+00');
    INSERT INTO t_set17_r VALUES
        (1, 'x', 'aa',   1.5,         '1 day',   '10:00:00+00'),
        (1, 'x', 'aa ',  1.5,         '1 day',   '10:00:00+00'),
        (2, 'y', 'bb',   'NaN',       NULL,      NULL),
        (2, 'y', 'bb',   'NaN',       NULL,      NULL),
        (2, 'y', 'bb',   'NaN',       NULL,      NULL),
        (NULL, NULL, 'nn', '-Infinity', '3 hours', '01:00:00-03'),
        (5, 'only_r', 'rr', 8.0,      '1 hour',  '02:00:00+00');

    CREATE TABLE t_set17_empty (
        a int,
        b text,
        c char(5),
        d numeric,
        iv interval,
        tz timetz
    );

    CREATE TABLE t_set17_big_l (
        k int,
        tag text,
        v numeric(12, 2),
        pad text
    );
    CREATE TABLE t_set17_big_r (
        k int,
        tag text,
        v numeric(12, 2),
        pad text
    );
    INSERT INTO t_set17_big_l
    SELECT 999999, 'mega', 42.50, 'payload_' || repeat('z', 40)
    FROM generate_series(1, 5000);
    INSERT INTO t_set17_big_l
    SELECT i % 4000, 'tag_' || (i % 50), ((i % 100)::numeric / 2), repeat('a', 120)
    FROM generate_series(1, 14000) AS i;
    INSERT INTO t_set17_big_r
    SELECT 999999, 'mega', 42.50, 'payload_' || repeat('z', 40)
    FROM generate_series(1, 500);
    INSERT INTO t_set17_big_r
    SELECT i % 3000, 'tag_' || (i % 50), ((i % 100)::numeric / 2), repeat('a', 120)
    FROM generate_series(1, 7000) AS i;

    CREATE TABLE t_sample17 (
        id int NOT NULL,
        grp int NOT NULL,
        val numeric(12, 2),
        pad text
    );
    INSERT INTO t_sample17
    SELECT i, i % 17, ((i * 13) % 1000)::numeric / 10.0, repeat('s', 80)
    FROM generate_series(1, 25000) AS i;

    CREATE TABLE t_sample17_part (
        id int NOT NULL,
        grp int NOT NULL,
        val int NOT NULL
    ) PARTITION BY RANGE (id);
    CREATE TABLE t_sample17_p1 PARTITION OF t_sample17_part FOR VALUES FROM (1) TO (10000);
    CREATE TABLE t_sample17_p2 PARTITION OF t_sample17_part FOR VALUES FROM (10000) TO (25001);
    INSERT INTO t_sample17_part
    SELECT i, i % 11, i * 3 FROM generate_series(1, 25000) AS i;
    """)

    # ---- Part A: DISTINCT ON ----
    assert_parity(
        'item17_distinct_on_basic_order_nulls_bpchar',
        """
        SELECT DISTINCT ON (grp, code)
            grp, code, id, val, extra
        FROM t_don17
        ORDER BY grp NULLS FIRST, code, val DESC NULLS LAST, id ASC;
        """,
        test_jit_modes=True,
    )
    assert_parity(
        'item17_distinct_on_resjunk_keys_and_sort',
        """
        SELECT DISTINCT ON (grp, subgrp)
            id, val + 1 AS v1, round(num_u, 2) AS num_r
        FROM t_don17
        ORDER BY subgrp DESC NULLS FIRST, grp ASC NULLS LAST, extra DESC, id ASC;
        """,
        test_jit_modes=True,
    )
    assert_parity(
        'item17_distinct_on_permuted_order_prefix_and_limit_with_ties',
        """
        SELECT DISTINCT ON (code, iv)
            code, iv, tz, id, extra
        FROM t_don17
        ORDER BY iv DESC NULLS LAST, code ASC NULLS FIRST, id DESC
        FETCH FIRST 3 ROWS WITH TIES;
        """,
        test_jit_modes=True,
    )
    assert_parity(
        'item17_distinct_on_interval_timetz_decimal_specials',
        """
        SELECT DISTINCT ON (num_u, tz)
            round(num_u, 2) AS num_r, tz, id
        FROM t_don17
        ORDER BY num_u, tz, id;
        """,
    )
    assert_parity(
        'item17_distinct_on_with_agg_and_subquery',
        """
        SELECT s.grp, s.code, s.cnt
        FROM (
            SELECT DISTINCT ON (grp) grp, code, COUNT(*) AS cnt
            FROM t_don17
            GROUP BY grp, code
            ORDER BY grp NULLS FIRST, COUNT(*) DESC, code ASC NULLS FIRST
        ) s
        ORDER BY s.grp NULLS FIRST;
        """,
    )
    assert_parity(
        'item17_distinct_on_empty_table',
        """
        SELECT DISTINCT ON (id) id, val
        FROM t_don17
        WHERE id < 0
        ORDER BY id, val;
        """,
    )
    assert_parity(
        'item17_distinct_on_no_order_keys_only_parity',
        """
        SELECT COUNT(*) FROM (
            SELECT DISTINCT ON (grp, subgrp) grp, subgrp
            FROM t_don17
        ) t;
        """,
    )

    # Standalone DISTINCT ON without ORDER BY (non-key columns chosen deterministically per key count)
    q_don_no_order = "SELECT DISTINCT ON (grp, subgrp) grp, subgrp, id FROM t_don17;"
    for workers in (1, 4):
        exp = checked_sql(setup_prefix(workers=workers, enabled=True) + f"EXPLAIN (COSTS OFF) {q_don_no_order}")
        if 'Planner: YAAP optimizer' not in exp:
            raise AssertionError(f'item17_distinct_on_no_order (workers={workers}) fell back to PG:\n{exp}')
        yaap_rows = checked_sql(
            setup_prefix(workers=workers, enabled=True)
            + "SELECT grp, subgrp, COUNT(*) FROM ("
            + "SELECT DISTINCT ON (grp, subgrp) grp, subgrp, id FROM t_don17"
            + ") t GROUP BY grp, subgrp ORDER BY grp NULLS FIRST, subgrp NULLS FIRST;"
        )
        pg_rows = checked_sql(
            setup_prefix(workers=workers, enabled=False)
            + "SELECT grp, subgrp, COUNT(*) FROM ("
            + "SELECT DISTINCT ON (grp, subgrp) grp, subgrp, id FROM t_don17"
            + ") t GROUP BY grp, subgrp ORDER BY grp NULLS FIRST, subgrp NULLS FIRST;"
        )
        if yaap_rows != pg_rows:
            raise AssertionError(f'item17_distinct_on_no_order mismatch:\nPG:\n{pg_rows}\nYAAP:\n{yaap_rows}')
    print('[PASS] item17_distinct_on_no_order', flush=True)

    spill_guc = "SET pg_yaap.memory_limit = '16MB';\n"
    assert_parity(
        'item17_distinct_on_spill_1mb_parallel',
        """
        SELECT DISTINCT ON (grp)
            grp, subgrp, id, v, length(pad) AS plen
        FROM t_don17_big
        ORDER BY grp NULLS LAST, v DESC, id ASC
        LIMIT 200;
        """,
        extra_setup=spill_guc,
    )

    # ---- Part B: INTERSECT ALL & EXCEPT ALL ----
    assert_parity(
        'item17_intersect_all_multiplicity_nulls_bpchar_specials',
        """
        SELECT a, b, c, round(d, 2) AS d, iv, tz FROM (
            (SELECT a, b, c, d, iv, tz FROM t_set17_l)
            INTERSECT ALL
            (SELECT a, b, c, d, iv, tz FROM t_set17_r)
        ) s
        ORDER BY a NULLS FIRST, b NULLS FIRST, d, iv NULLS FIRST;
        """,
        test_jit_modes=True,
    )
    assert_parity(
        'item17_except_all_multiplicity_nulls_bpchar_specials',
        """
        SELECT a, b, c, round(d, 2) AS d, iv, tz FROM (
            (SELECT a, b, c, d, iv, tz FROM t_set17_l)
            EXCEPT ALL
            (SELECT a, b, c, d, iv, tz FROM t_set17_r)
        ) s
        ORDER BY a NULLS FIRST, b NULLS FIRST, d, iv NULLS FIRST;
        """,
        test_jit_modes=True,
    )
    assert_parity(
        'item17_except_all_swapped_sides_zero_multiplicity',
        """
        SELECT a, b, c, round(d, 2) AS d, iv, tz FROM (
            (SELECT a, b, c, d, iv, tz FROM t_set17_r)
            EXCEPT ALL
            (SELECT a, b, c, d, iv, tz FROM t_set17_l)
        ) s
        ORDER BY a NULLS FIRST, b NULLS FIRST;
        """,
    )
    assert_parity(
        'item17_setop_all_empty_branches',
        """
        SELECT ord, cnt FROM (
            SELECT 1 AS ord, COUNT(*) AS cnt FROM (
                SELECT a, b, c, d, iv, tz FROM t_set17_l
                EXCEPT ALL
                SELECT a, b, c, d, iv, tz FROM t_set17_empty
            ) t1
            UNION ALL
            SELECT 2 AS ord, COUNT(*) AS cnt FROM (
                SELECT a, b, c, d, iv, tz FROM t_set17_l
                INTERSECT ALL
                SELECT a, b, c, d, iv, tz FROM t_set17_empty
            ) t2
            UNION ALL
            SELECT 3 AS ord, COUNT(*) AS cnt FROM (
                SELECT a, b, c, d, iv, tz FROM t_set17_empty
                EXCEPT ALL
                SELECT a, b, c, d, iv, tz FROM t_set17_r
            ) t3
        ) s
        ORDER BY ord;
        """,
    )
    assert_parity(
        'item17_setop_all_coercion_and_chaining_with_filter',
        """
        SELECT k, round(v::numeric(12, 2), 2) AS vr, t
        FROM (
            (SELECT a::bigint AS k, a::numeric(10, 2) AS v, b::text AS t FROM t_set17_l
             UNION ALL
             SELECT a::bigint AS k, a::numeric(10, 2) AS v, b::text AS t FROM t_set17_l)
            EXCEPT ALL
            SELECT a::int AS k, a::int AS v, c::varchar(10) AS t FROM t_set17_r
            INTERSECT ALL
            SELECT a::bigint AS k, a::numeric(10, 2) AS v, b::text AS t FROM t_set17_l
        ) sub
        WHERE k IS NULL OR k >= 1
        ORDER BY k NULLS FIRST, vr NULLS FIRST, t;
        """,
    )
    assert_parity(
        'item17_except_all_multichunk_expansion_over_2048_and_count_pruning',
        """
        SELECT COUNT(*), SUM(k), SUM(v)::numeric(18, 2)
        FROM (
            SELECT k, tag, v, pad FROM t_set17_big_l
            EXCEPT ALL
            SELECT k, tag, v, pad FROM t_set17_big_r
        ) ex;
        """,
    )
    assert_parity(
        'item17_except_all_multichunk_rows_and_spill_1mb',
        """
        SELECT k, tag, v, length(pad) AS plen
        FROM (
            SELECT k, tag, v, pad FROM t_set17_big_l WHERE k = 999999
            EXCEPT ALL
            SELECT k, tag, v, pad FROM t_set17_big_r WHERE k = 999999
        ) ex
        ORDER BY k, tag
        LIMIT 250;
        """,
        extra_setup=spill_guc,
    )
    assert_parity(
        'item17_intersect_all_spill_1mb_parallel',
        """
        SELECT k, tag, COUNT(*) AS mult
        FROM (
            SELECT k, tag, v, pad FROM t_set17_big_l
            INTERSECT ALL
            SELECT k, tag, v, pad FROM t_set17_big_r
        ) inter
        GROUP BY k, tag
        ORDER BY k, tag
        LIMIT 200;
        """,
        extra_setup=spill_guc,
    )

    # ---- Part C: TABLESAMPLE (SYSTEM & BERNOULLI) ----
    for pct, label in ((0, 'zero'), (100, 'full')):
        for method in ('SYSTEM', 'BERNOULLI'):
            assert_parity(
                f'item17_tablesample_{method.lower()}_{label}',
                f"""
                SELECT COUNT(*), COALESCE(SUM(id), 0), COALESCE(SUM(val), 0)::numeric(18, 2)
                FROM t_sample17 TABLESAMPLE {method}({pct});
                """,
                test_jit_modes=True,
            )

    assert_parity(
        'item17_tablesample_system_repeatable_parity',
        """
        SELECT id, grp, val, length(pad) AS plen
        FROM t_sample17 TABLESAMPLE SYSTEM(35) REPEATABLE(42)
        WHERE id % 5 = 0
        ORDER BY id
        LIMIT 300;
        """,
        test_jit_modes=True,
    )
    assert_parity(
        'item17_tablesample_system_repeatable_edge_seeds',
        """
        SELECT
            (SELECT COUNT(*) FROM t_sample17 TABLESAMPLE SYSTEM(50) REPEATABLE(0)),
            (SELECT COUNT(*) FROM t_sample17 TABLESAMPLE SYSTEM(25) REPEATABLE(1.5)),
            (SELECT COUNT(*) FROM t_sample17 TABLESAMPLE SYSTEM(50) REPEATABLE('NaN'::float8));
        """,
    )
    assert_parity(
        'item17_tablesample_bernoulli_repeatable_parity',
        """
        SELECT id, grp, val
        FROM t_sample17 TABLESAMPLE BERNOULLI(15) REPEATABLE(42)
        ORDER BY id
        LIMIT 300;
        """,
        test_jit_modes=True,
    )
    assert_parity(
        'item17_tablesample_bernoulli_repeatable_neg_seed_and_agg',
        """
        SELECT grp, COUNT(*) AS cnt, SUM(val)::numeric(18, 2) AS sv
        FROM t_sample17 TABLESAMPLE BERNOULLI(25) REPEATABLE(-7)
        GROUP BY grp
        ORDER BY grp;
        """,
    )
    assert_parity(
        'item17_tablesample_partitioned_repeatable_parity',
        """
        SELECT
            (SELECT COALESCE(SUM(id), 0) FROM t_sample17_part TABLESAMPLE SYSTEM(40) REPEATABLE(42)),
            (SELECT COUNT(*) FROM t_sample17_part TABLESAMPLE SYSTEM(40) REPEATABLE(42)),
            (SELECT COALESCE(SUM(id), 0) FROM t_sample17_part TABLESAMPLE BERNOULLI(25) REPEATABLE(42)),
            (SELECT COUNT(*) FROM t_sample17_part TABLESAMPLE BERNOULLI(25) REPEATABLE(42));
        """,
    )
    assert_parity(
        'item17_tablesample_no_cse_merge_different_seeds_and_join',
        """
        SELECT s.seed_grp, COUNT(*) AS cnt, SUM(s.val)::numeric(18, 2) AS sv
        FROM (
            SELECT 1 AS seed_grp, val FROM t_sample17 TABLESAMPLE SYSTEM(40) REPEATABLE(1)
            UNION ALL
            SELECT 2 AS seed_grp, val FROM t_sample17 TABLESAMPLE SYSTEM(40) REPEATABLE(2)
        ) s
        GROUP BY s.seed_grp
        ORDER BY s.seed_grp;
        """,
    )
    assert_parity(
        'item17_tablesample_bernoulli_self_join_repeatable',
        """
        SELECT COUNT(*), COALESCE(SUM(a.id), 0)
        FROM t_sample17 AS a TABLESAMPLE BERNOULLI(10) REPEATABLE(7)
        JOIN t_sample17 AS b TABLESAMPLE BERNOULLI(10) REPEATABLE(8)
          ON a.id = b.id;
        """,
    )

    for method in ('SYSTEM', 'BERNOULLI'):
        q_rand = f"SELECT COUNT(*), MIN(id), MAX(id) FROM t_sample17 TABLESAMPLE {method}(50);"
        for workers in (1, 4):
            exp = checked_sql(setup_prefix(workers=workers, enabled=True) + f"EXPLAIN (COSTS OFF) {q_rand}")
            if 'Planner: YAAP optimizer' not in exp:
                raise AssertionError(f'item17_tablesample_{method.lower()}_random fell back:\n{exp}')
            out = checked_sql(setup_prefix(workers=workers, enabled=True) + q_rand).strip()
            parts = out.split('\t')
            cnt = int(parts[0])
            if not (0 < cnt < 25000):
                raise AssertionError(
                    f'item17_tablesample_{method.lower()}_random (workers={workers}) unexpected count: {out}'
                )
        print(f'[PASS] item17_tablesample_{method.lower()}_non_repeatable', flush=True)

    assert_error(
        'item17_tablesample_neg_pct_fallback_error',
        'SELECT COUNT(*) FROM t_sample17 TABLESAMPLE SYSTEM(-1);',
        'sample percentage must be between 0 and 100',
        expect_yaap=False,
    )
    assert_error(
        'item17_tablesample_gt100_pct_fallback_error',
        'SELECT COUNT(*) FROM t_sample17 TABLESAMPLE BERNOULLI(101);',
        'sample percentage must be between 0 and 100',
        expect_yaap=False,
    )
    assert_error(
        'item17_tablesample_nan_pct_fallback_error',
        "SELECT COUNT(*) FROM t_sample17 TABLESAMPLE SYSTEM('NaN'::float4);",
        'sample percentage must be between 0 and 100',
        expect_yaap=False,
    )
    assert_error(
        'item17_tablesample_null_pct_fallback_error',
        'SELECT COUNT(*) FROM t_sample17 TABLESAMPLE SYSTEM(NULL);',
        'TABLESAMPLE parameter cannot be null',
        expect_yaap=False,
    )
    assert_error(
        'item17_tablesample_null_repeatable_fallback_error',
        'SELECT COUNT(*) FROM t_sample17 TABLESAMPLE SYSTEM(50) REPEATABLE(NULL);',
        'TABLESAMPLE REPEATABLE parameter cannot be null',
        expect_yaap=False,
    )


def test_item18_wave1():
    print('\n--- Item 18 Wave 1: LATERAL, Cross-Level Decorrelation, ARRAY(SELECT ...) ---', flush=True)
    checked_sql(f"""
    SET search_path TO {SCHEMA}, public;

    CREATE TABLE t_lat18_a (
        id int NOT NULL,
        grp int,
        threshold int,
        label text
    );
    INSERT INTO t_lat18_a VALUES
        (1, 1, 150, 'g1_a'),
        (2, 1, 250, 'g1_b'),
        (3, 2, 120, 'g2'),
        (4, 3, 50,  'g3_empty_lt'),
        (5, 999, NULL, 'no_match'),
        (6, NULL, 200, 'null_grp');

    CREATE TABLE t_lat18_b (
        id int NOT NULL,
        k int,
        seq int,
        val int,
        note text,
        num numeric(10, 2)
    );
    INSERT INTO t_lat18_b VALUES
        (10, 1, 10, 100, 'n10', 12.34),
        (20, 1, 20, 200, 'n20', 56.78),
        (30, 1, 20, NULL, NULL, NULL),
        (40, 1, 30, 300, 'n40', -5.00),
        (50, 2, 10, 150, 'n50', 99.90),
        (60, 2, 40, 250, 'n60', 0.50),
        (70, NULL, 10, 777, 'nnull', 42.00);

    CREATE TABLE t_lat18_c (
        id int NOT NULL,
        b_id int,
        a_id int,
        k int,
        score int
    );
    INSERT INTO t_lat18_c VALUES
        (100, 10, 1, 1, 10),
        (101, 10, 1, 1, 20),
        (102, 20, 2, 1, 30),
        (103, 50, 3, 2, 40),
        (104, 70, 6, NULL, 50),
        (105, 40, 99, 1, 60);

    ANALYZE t_lat18_a;
    ANALYZE t_lat18_b;
    ANALYZE t_lat18_c;
    """)

    # Part A: LATERAL subqueries
    assert_parity(
        'item18_lateral_comma_order_limit',
        """
        SELECT a.id, l.bid, l.val
        FROM t_lat18_a a,
             LATERAL (
                 SELECT b.id AS bid, b.val
                 FROM t_lat18_b b
                 WHERE b.k = a.grp
                 ORDER BY b.id DESC
                 LIMIT 2
             ) l
        ORDER BY a.id, l.bid;
        """,
    )
    assert_parity(
        'item18_lateral_comma_limit_offset',
        """
        SELECT a.id, l.bid, l.val
        FROM t_lat18_a a,
             LATERAL (
                 SELECT b.id AS bid, b.val
                 FROM t_lat18_b b
                 WHERE b.k = a.grp
                 ORDER BY b.id ASC
                 LIMIT 2 OFFSET 1
             ) l
        ORDER BY a.id, l.bid;
        """,
    )
    assert_parity(
        'item18_lateral_fetch_with_ties',
        """
        SELECT a.id, l.bid, l.seq, l.val
        FROM t_lat18_a a,
             LATERAL (
                 SELECT b.id AS bid, b.seq, b.val
                 FROM t_lat18_b b
                 WHERE b.k = a.grp
                 ORDER BY b.seq ASC
                 FETCH FIRST 2 ROWS WITH TIES
             ) l
        ORDER BY a.id, l.bid;
        """,
    )
    assert_parity(
        'item18_lateral_left_join_on_true',
        """
        SELECT a.id, a.grp, l.bid, l.val
        FROM t_lat18_a a
        LEFT JOIN LATERAL (
            SELECT b.id AS bid, b.val
            FROM t_lat18_b b
            WHERE b.k = a.grp
            ORDER BY b.id
            LIMIT 2
        ) l ON true
        ORDER BY a.id, l.bid NULLS LAST;
        """,
    )
    assert_parity(
        'item18_lateral_left_join_on_eq_cond_with_nulls',
        """
        SELECT a.id, a.threshold, l.bid, l.k, l.val
        FROM t_lat18_a a
        LEFT JOIN LATERAL (
            SELECT b.id AS bid, b.k, b.val
            FROM t_lat18_b b
            WHERE b.k = a.grp
        ) l ON l.val = a.threshold
        ORDER BY a.id, l.bid NULLS LAST;
        """,
    )
    assert_parity(
        'item18_lateral_inner_join_on_lt_cond',
        """
        SELECT a.id, a.threshold, l.bid, l.val
        FROM t_lat18_a a
        INNER JOIN LATERAL (
            SELECT b.id AS bid, b.val
            FROM t_lat18_b b
            WHERE b.k = a.grp
        ) l ON l.val < a.threshold
        ORDER BY a.id, l.bid;
        """,
    )
    assert_parity(
        'item18_lateral_ungrouped_agg_inner_and_left',
        """
        SELECT a.id,
               lin.cnt AS in_cnt,
               lin.sval AS in_sum,
               lin.csum AS in_csum,
               lleft.cnt AS left_cnt,
               lleft.sval AS left_sum,
               lleft.csum AS left_csum
        FROM t_lat18_a a
        INNER JOIN LATERAL (
            SELECT COUNT(*) AS cnt, SUM(b.val) AS sval, COALESCE(SUM(b.val), 0) AS csum
            FROM t_lat18_b b
            WHERE b.k = a.grp
        ) lin ON true
        LEFT JOIN LATERAL (
            SELECT COUNT(*) AS cnt, SUM(b.val) AS sval, COALESCE(SUM(b.val), 0) AS csum
            FROM t_lat18_b b
            WHERE b.k = a.grp
        ) lleft ON true
        ORDER BY a.id;
        """,
    )
    assert_parity(
        'item18_lateral_group_by',
        """
        SELECT a.id, l.seq, l.cnt, l.sval
        FROM t_lat18_a a,
             LATERAL (
                 SELECT b.seq, COUNT(*) AS cnt, COALESCE(SUM(b.val), 0) AS sval
                 FROM t_lat18_b b
                 WHERE b.k = a.grp
                 GROUP BY b.seq
             ) l
        ORDER BY a.id, l.seq;
        """,
    )
    assert_parity(
        'item18_lateral_union_all',
        """
        SELECT a.id, l.tag, l.bid, l.val
        FROM t_lat18_a a,
             LATERAL (
                 SELECT 1 AS tag, b.id AS bid, b.val
                 FROM t_lat18_b b
                 WHERE b.k = a.grp AND b.seq <= 20
                 UNION ALL
                 SELECT 2 AS tag, b.id AS bid, b.val
                 FROM t_lat18_b b
                 WHERE b.k = a.grp AND b.seq > 20
             ) l
        ORDER BY a.id, l.tag, l.bid;
        """,
    )
    assert_parity(
        'item18_lateral_chained',
        """
        SELECT a.id, b.bid, c.cid, c.score
        FROM t_lat18_a a,
             LATERAL (
                 SELECT tb.id AS bid
                 FROM t_lat18_b tb
                 WHERE tb.k = a.grp
             ) b,
             LATERAL (
                 SELECT tc.id AS cid, tc.score
                 FROM t_lat18_c tc
                 WHERE tc.b_id = b.bid AND tc.a_id = a.id
             ) c
        ORDER BY a.id, b.bid, c.cid;
        """,
    )
    assert_parity(
        'item18_lateral_unnest_fallback',
        """
        SELECT a.id, u.x
        FROM t_lat18_a a,
             LATERAL unnest(ARRAY[1, a.id]) AS u(x)
        ORDER BY a.id, u.x;
        """,
        expect_yaap=False,
    )

    # Part B: Cross-level nested decorrelation
    assert_parity(
        'item18_nested3_exists_grandparent_and_parent',
        """
        SELECT a.id, a.grp
        FROM t_lat18_a a
        WHERE EXISTS (
            SELECT 1
            FROM t_lat18_b b
            WHERE b.k = a.grp
              AND EXISTS (
                  SELECT 1
                  FROM t_lat18_c c
                  WHERE c.b_id = b.id AND c.a_id = a.id
              )
        )
        ORDER BY a.id;
        """,
    )
    assert_parity(
        'item18_nested3_not_exists_grandparent',
        """
        SELECT a.id, a.grp
        FROM t_lat18_a a
        WHERE EXISTS (
            SELECT 1
            FROM t_lat18_b b
            WHERE b.k = a.grp
              AND NOT EXISTS (
                  SELECT 1
                  FROM t_lat18_c c
                  WHERE c.b_id = b.id AND c.a_id = a.id
              )
        )
        ORDER BY a.id;
        """,
    )
    assert_parity(
        'item18_nested3_scalar_agg_grandparent',
        """
        SELECT a.id,
               (
                   SELECT COALESCE(SUM(
                       (
                           SELECT COALESCE(SUM(c.score), 0)
                           FROM t_lat18_c c
                           WHERE c.b_id = b.id AND c.a_id = a.id
                       )
                   ), 0)
                   FROM t_lat18_b b
                   WHERE b.k = a.grp
               ) AS total_score,
               (
                   SELECT COUNT(*)
                   FROM t_lat18_b b
                   WHERE b.k = a.grp
                     AND (
                         SELECT COUNT(*)
                         FROM t_lat18_c c
                         WHERE c.b_id = b.id AND c.k = a.grp
                     ) >= 2
               ) AS cnt_ge2
        FROM t_lat18_a a
        ORDER BY a.id;
        """,
    )
    assert_parity(
        'item18_nested3_exists_null_keys_eq_and_is_not_distinct',
        """
        SELECT a.id,
               EXISTS (
                   SELECT 1 FROM t_lat18_b b
                   WHERE b.k = a.grp
                     AND EXISTS (SELECT 1 FROM t_lat18_c c WHERE c.k = a.grp AND c.b_id = b.id)
               ) AS eq_hit,
               EXISTS (
                   SELECT 1 FROM t_lat18_b b
                   WHERE b.k IS NOT DISTINCT FROM a.grp
                     AND EXISTS (SELECT 1 FROM t_lat18_c c WHERE c.k IS NOT DISTINCT FROM a.grp AND c.b_id = b.id)
               ) AS nd_hit
        FROM t_lat18_a a
        ORDER BY a.id;
        """,
    )
    assert_parity(
        'item18_nested_lateral_and_subquery_multi_level',
        """
        SELECT a.id, l.bid, l.max_score, l.has_match
        FROM t_lat18_a a,
             LATERAL (
                 SELECT b.id AS bid,
                        (SELECT MAX(c.score) FROM t_lat18_c c WHERE c.b_id = b.id AND c.a_id = a.id) AS max_score,
                        EXISTS (SELECT 1 FROM t_lat18_c c WHERE c.b_id = b.id AND c.a_id = a.id) AS has_match
                 FROM t_lat18_b b
                 WHERE b.k = a.grp
             ) l
        ORDER BY a.id, l.bid;
        """,
    )

    # Part C: ARRAY(SELECT ...) (ARRAY_SUBLINK)
    assert_parity(
        'item18_array_sublink_corr_ordered',
        """
        SELECT a.id,
               ARRAY(SELECT b.val FROM t_lat18_b b WHERE b.k = a.grp ORDER BY b.id) AS vals
        FROM t_lat18_a a
        ORDER BY a.id;
        """,
    )
    assert_parity(
        'item18_array_sublink_corr_unordered_unique_and_card',
        """
        SELECT a.id,
               ARRAY(SELECT b.val FROM t_lat18_b b WHERE b.k = a.grp AND b.seq = 10) AS single_val,
               cardinality(ARRAY(SELECT b.val FROM t_lat18_b b WHERE b.k = a.grp)) AS n_vals
        FROM t_lat18_a a
        ORDER BY a.id;
        """,
    )
    assert_parity(
        'item18_array_sublink_corr_outer_expr',
        """
        SELECT a.id,
               ARRAY(SELECT b.val FROM t_lat18_b b WHERE b.k = a.grp + 1 ORDER BY b.id) AS vals
        FROM t_lat18_a a
        ORDER BY a.id;
        """,
    )
    assert_parity(
        'item18_array_sublink_corr_lt_and_limit',
        """
        SELECT a.id,
               ARRAY(SELECT b.val FROM t_lat18_b b WHERE b.k < a.grp ORDER BY b.id) AS lt_all,
               ARRAY(SELECT b.val FROM t_lat18_b b WHERE b.k < a.grp ORDER BY b.id LIMIT 2) AS lt_lim2,
               ARRAY(SELECT b.val FROM t_lat18_b b WHERE b.k = a.grp ORDER BY b.id LIMIT 2) AS eq_lim2
        FROM t_lat18_a a
        ORDER BY a.id;
        """,
    )
    assert_parity(
        'item18_array_sublink_corr_text_and_numeric',
        """
        SELECT a.id,
               ARRAY(SELECT b.note FROM t_lat18_b b WHERE b.k = a.grp ORDER BY b.id) AS notes,
               ARRAY(SELECT b.num FROM t_lat18_b b WHERE b.k = a.grp ORDER BY b.id) AS nums
        FROM t_lat18_a a
        ORDER BY a.id;
        """,
    )
    assert_parity(
        'item18_array_sublink_uncorr_and_empty',
        """
        SELECT ARRAY(SELECT b.val FROM t_lat18_b b WHERE b.k = 1 ORDER BY b.id) AS non_empty,
               ARRAY(SELECT b.val FROM t_lat18_b b WHERE false) AS empty_arr;
        """,
    )
    assert_parity(
        'item18_array_sublink_in_where',
        """
        SELECT a.id
        FROM t_lat18_a a
        WHERE cardinality(ARRAY(SELECT b.val FROM t_lat18_b b WHERE b.k = a.grp ORDER BY b.id)) > 0
        ORDER BY a.id;
        """,
    )


def test_item18_wave2():
    checked_sql(f"""
        SET search_path TO {SCHEMA}, public;
        DROP TABLE IF EXISTS t_rec18_org, t_rec18_edges, t_rec18_nodes64, t_rec18_bpchar;
        CREATE TABLE t_rec18_org (
            id INT,
            parent_id INT,
            name TEXT,
            weight INT
        );
        INSERT INTO t_rec18_org VALUES
            (1, NULL, 'root', 10),
            (2, 1, 'eng', 20),
            (3, 1, 'sales', 15),
            (4, 2, 'db', 30),
            (5, 2, 'opt', 25),
            (6, 4, 'vec', 40),
            (7, 3, 'emea', 12),
            (10, NULL, 'orphan', 5);

        CREATE TABLE t_rec18_edges (
            src INT,
            dst INT,
            label TEXT
        );
        INSERT INTO t_rec18_edges VALUES
            (1, 2, 'e12'),
            (2, 3, 'e23'),
            (3, 1, NULL),
            (2, 4, 'e24'),
            (4, 2, 'e42'),
            (3, 3, 'self');

        CREATE TABLE t_rec18_nodes64 (id INT);
        INSERT INTO t_rec18_nodes64 SELECT g FROM generate_series(1, 64) g;

        CREATE TABLE t_rec18_bpchar (
            code CHAR(4),
            next_code CHAR(4)
        );
        INSERT INTO t_rec18_bpchar VALUES
            ('a   ', 'b '),
            ('b', 'c   '),
            ('c   ', 'a');
    """)

    # 1. Tree traversal with base-table join and path concatenation
    assert_parity(
        'item18_rec_tree_traversal',
        """
        WITH RECURSIVE tree(id, depth, total_w, path) AS (
            SELECT id, 0, weight, name
            FROM t_rec18_org
            WHERE parent_id IS NULL AND id = 1
            UNION ALL
            SELECT o.id, t.depth + 1, t.total_w + o.weight, t.path || '->' || o.name
            FROM t_rec18_org o
            JOIN tree t ON o.parent_id = t.id
        )
        SELECT id, depth, total_w, path
        FROM tree
        ORDER BY id;
        """,
    )

    # 2. VALUES anchor + expressions / string concatenation
    assert_parity(
        'item18_rec_values_anchor',
        """
        WITH RECURSIVE r(n, s) AS (
            VALUES (1, 'a'::text), (2, 'b'::text)
            UNION ALL
            SELECT n + 2, s || 'x'
            FROM r
            WHERE n < 6
        )
        SELECT n, s FROM r ORDER BY n, s;
        """,
    )

    # 3. Deep recursion (> 2048 rounds): small-round compaction without leaks
    assert_parity(
        'item18_rec_deep_2500_rounds',
        """
        WITH RECURSIVE r(n) AS (
            SELECT 1
            UNION ALL
            SELECT n + 1 FROM r WHERE n < 2500
        )
        SELECT count(*), min(n), max(n), sum(n) FROM r;
        """,
    )

    # 4. Wide fan-out round (>= 2048 rows in a single round): zero-copy chain linking
    assert_parity(
        'item18_rec_wide_fanout_4096_rows',
        """
        WITH RECURSIVE r(lvl, x) AS (
            SELECT 0, id FROM t_rec18_nodes64
            UNION ALL
            SELECT r.lvl + 1, k.id * 100 + r.x
            FROM r
            JOIN t_rec18_nodes64 k ON r.lvl = 0
        )
        SELECT lvl, count(*), sum(x)
        FROM r
        GROUP BY lvl
        ORDER BY lvl;
        """,
    )

    # 5. UNION dedup on cyclic graphs, with NULLs and TEXT
    assert_parity(
        'item18_rec_union_cycle_null_text',
        """
        WITH RECURSIVE g(node, tag) AS (
            SELECT 1, NULL::text
            UNION ALL
            SELECT 1, NULL::text
            UNION
            SELECT e.dst, e.label
            FROM g
            JOIN t_rec18_edges e ON e.src = g.node
        )
        SELECT node, tag
        FROM g
        ORDER BY node, tag NULLS LAST;
        """,
    )

    # 6. UNION dedup on cyclic bpchar (trailing-space equality)
    assert_parity(
        'item18_rec_union_cycle_bpchar',
        """
        WITH RECURSIVE b(c) AS (
            SELECT 'a'::char(4)
            UNION
            SELECT p.next_code
            FROM b
            JOIN t_rec18_bpchar p ON p.code = b.c
        )
        SELECT c, length(c) FROM b ORDER BY c;
        """,
    )

    # 7. UNION dedup with NUMERIC
    assert_numeric_parity(
        'item18_rec_union_numeric_cycle',
        """
        WITH RECURSIVE r(v) AS (
            SELECT 1.50::numeric
            UNION
            SELECT CASE WHEN v < 3.00 THEN (v + 0.50)::numeric(10, 2) ELSE 1.50::numeric(10, 2) END
            FROM r
        )
        SELECT v FROM r ORDER BY v;
        """,
    )

    # 8. Empty anchor (0 rows)
    assert_parity(
        'item18_rec_empty_anchor',
        """
        WITH RECURSIVE r(id, name) AS (
            SELECT id, name FROM t_rec18_org WHERE id < 0
            UNION ALL
            SELECT r.id + 1, o.name
            FROM r
            JOIN t_rec18_org o ON o.id = r.id
        )
        SELECT id, name FROM r ORDER BY id;
        """,
    )

    # 9. Multi-reference consumer (self-join, GROUP BY, ORDER BY, LIMIT)
    assert_parity(
        'item18_rec_multi_ref_consumer',
        """
        WITH RECURSIVE r(n, grp) AS (
            SELECT 1, 1 % 2
            UNION ALL
            SELECT n + 1, (n + 1) % 2 FROM r WHERE n < 8
        )
        SELECT a.n, b.n, a.grp
        FROM r a
        JOIN r b ON a.n + 2 = b.n AND a.grp = b.grp
        ORDER BY a.n DESC
        LIMIT 3;
        """,
    )

    # 10. Chained recursive CTEs and mixed MATERIALIZED CTEs
    assert_parity(
        'item18_rec_chained_and_mixed_ctes',
        """
        WITH RECURSIVE
        roots AS MATERIALIZED (
            SELECT id, weight FROM t_rec18_org WHERE parent_id IS NULL
        ),
        r1(id, w) AS (
            SELECT id, weight FROM roots WHERE id = 1
            UNION ALL
            SELECT o.id, o.weight FROM t_rec18_org o JOIN r1 ON o.parent_id = r1.id
        ),
        r2(id, lvl) AS (
            SELECT id, 0 FROM r1 WHERE w >= 20
            UNION ALL
            SELECT id, lvl + 1 FROM r2 WHERE lvl < 2
        )
        SELECT r2.id, count(*), max(r1.w)
        FROM r2
        JOIN r1 ON r1.id = r2.id
        GROUP BY r2.id
        ORDER BY r2.id;
        """,
    )

    # 11. Recursive CTE inside derived table joined with base relation
    assert_parity(
        'item18_rec_derived_table_join',
        """
        SELECT o.name, d.n
        FROM (
            WITH RECURSIVE seq(n) AS (
                SELECT 1
                UNION ALL
                SELECT n + 1 FROM seq WHERE n < 5
            )
            SELECT n FROM seq
        ) d
        JOIN t_rec18_org o ON o.id = d.n
        ORDER BY d.n;
        """,
    )

    # 12. Integer arithmetic promotion and unconstrained NUMERIC + constrained typmod mix
    assert_parity(
        'item18_rec_int_widening',
        """
        WITH RECURSIVE r(x) AS (
            SELECT 1::bigint
            UNION ALL
            SELECT x * 1000 + 2::int2 FROM r WHERE x < 1000000
        )
        SELECT x FROM r ORDER BY x;
        """,
    )
    assert_numeric_parity(
        'item18_rec_numeric_widening',
        """
        WITH RECURSIVE r(x) AS (
            SELECT 1::numeric
            UNION ALL
            SELECT (x + 0.001)::numeric(8, 3) FROM r WHERE x < 1.005
        )
        SELECT x FROM r ORDER BY x;
        """,
    )

    # 13. Duplicate output columns
    assert_parity(
        'item18_rec_duplicate_cols',
        """
        WITH RECURSIVE r(a, b) AS (
            SELECT 1, 1
            UNION ALL
            SELECT a + 1, a + 1 FROM r WHERE a < 4
        )
        SELECT a, b FROM r ORDER BY a;
        """,
    )

    # 14. EXPLAIN (ANALYZE, COSTS OFF) reports YAAP optimizer & RECURSIVE_CTE
    for workers in (1, 4):
        exp = checked_sql(
            setup_prefix(workers=workers, enabled=True)
            + """
            EXPLAIN (ANALYZE, COSTS OFF)
            WITH RECURSIVE r(n) AS (
                SELECT 1
                UNION ALL
                SELECT n + 1 FROM r WHERE n < 5
            )
            SELECT sum(n) FROM r;
            """
        )
        if 'Planner: YAAP optimizer' not in exp or 'RECURSIVE_CTE' not in exp:
            raise AssertionError(
                f'item18_rec_explain_analyze (workers={workers}) missing YAAP/RECURSIVE_CTE:\n{exp}'
            )

    # 15. Correlated LATERAL (WITH RECURSIVE ...) cleanly stays on PostgreSQL
    assert_parity(
        'item18_rec_lateral_fallback',
        """
        SELECT o.id, l.k
        FROM t_rec18_org o
        CROSS JOIN LATERAL (
            WITH RECURSIVE r(k) AS (
                SELECT o.id
                UNION ALL
                SELECT k + 10 FROM r WHERE k < o.id + 20
            )
            SELECT k FROM r
        ) l
        WHERE o.id IN (1, 2)
        ORDER BY o.id, l.k;
        """,
        expect_yaap=False,
    )

    # 16. CYCLE & SEARCH clauses cleanly stay on PostgreSQL
    assert_parity(
        'item18_rec_cycle_clause_fallback',
        """
        WITH RECURSIVE g(node) AS (
            SELECT 1
            UNION ALL
            SELECT e.dst FROM g JOIN t_rec18_edges e ON e.src = g.node
        ) CYCLE node SET is_cycle USING path
        SELECT node, is_cycle FROM g ORDER BY path;
        """,
        expect_yaap=False,
    )
    assert_parity(
        'item18_rec_search_clause_fallback',
        """
        WITH RECURSIVE t(id, name) AS (
            SELECT id, name FROM t_rec18_org WHERE parent_id IS NULL AND id = 1
            UNION ALL
            SELECT o.id, o.name FROM t_rec18_org o JOIN t ON o.parent_id = t.id
        ) SEARCH DEPTH FIRST BY name SET ord
        SELECT id, name FROM t ORDER BY ord;
        """,
        expect_yaap=False,
    )

    # 17. statement_timeout cancellation on infinite recursion & follow-up session recovery
    session_cmd = [
        PSQL, '-X', '-U', PGUSER, '-h', PGHOST, '-p', PGPORT, '-d', PGDATABASE,
        '-qAtF', '\t', '-R', '\x1e', '-P', 'null=<<NULL>>', '-P', 'pager=off',
    ]
    for workers in (1, 4):
        res = subprocess.run(
            session_cmd,
            input=f"""
LOAD {quote(LIBRARY)};
SET search_path TO {SCHEMA}, public;
SET pg_yaap.enabled = on;
SET pg_yaap.routing_mode = 'force';
SET pg_yaap.parallel_max_workers = {workers};
SET pg_yaap.memory_limit = '256MB';
SET statement_timeout = '400ms';
WITH RECURSIVE inf(n) AS (
    SELECT 1
    UNION ALL
    SELECT n + 1 FROM inf
)
SELECT * FROM inf;
SET statement_timeout = '15s';
EXPLAIN (ANALYZE, COSTS OFF)
WITH RECURSIVE ok(n) AS (
    SELECT 1
    UNION ALL
    SELECT n + 1 FROM ok WHERE n < 6
)
SELECT sum(n), count(*) FROM ok;
WITH RECURSIVE ok(n) AS (
    SELECT 1
    UNION ALL
    SELECT n + 1 FROM ok WHERE n < 6
)
SELECT sum(n), count(*) FROM ok;
""",
            text=True,
            capture_output=True,
            timeout=15,
        )
        if res.returncode != 0:
            raise AssertionError(
                f'item18_rec_timeout_recovery (workers={workers}) session died (rc={res.returncode}):\n'
                f'stdout:\n{res.stdout}\nstderr:\n{res.stderr}'
            )
        if 'statement timeout' not in res.stderr:
            raise AssertionError(
                f'item18_rec_timeout_recovery (workers={workers}) missing timeout error:\n{res.stderr}'
            )
        if ('Planner: YAAP optimizer' not in res.stdout or
                'RECURSIVE_CTE' not in res.stdout or
                '21\t6' not in res.stdout):
            raise AssertionError(
                f'item18_rec_timeout_recovery (workers={workers}) follow-up query failed to run on YAAP:\n{res.stdout}'
            )
    print('[PASS] item18_rec_timeout_recovery', flush=True)

    print('  [PASS] test_item18_wave2 (WITH RECURSIVE CTEs)')


def test_pr38_review_regressions():
    print('\n--- PR #38 Review Regressions (P0-1, P0-2, P0-3, P1-1, P1-2) ---', flush=True)

    # P0-1: PG 18 VIRTUAL generated columns under outer joins
    if int(checked_sql('SHOW server_version_num;').strip()) >= 180000:
        checked_sql(f"""
    SET search_path TO {SCHEMA}, public;
    CREATE TABLE t_p01_outer (id int);
    CREATE TABLE t_p01_virt (
        id int,
        a  int,
        v  int GENERATED ALWAYS AS (COALESCE(a, 0) + 10) VIRTUAL
    );
    INSERT INTO t_p01_outer VALUES (1), (2);
    INSERT INTO t_p01_virt (id, a) VALUES (2, 5);
    """)
        assert_parity(
            'pr38_p01_virtual_left_join',
            'SELECT o.id, r.v FROM t_p01_outer o LEFT JOIN t_p01_virt r ON o.id = r.id ORDER BY o.id;',
            expect_yaap=False,
        )
        assert_parity(
            'pr38_p01_virtual_right_join',
            'SELECT o.id, r.v FROM t_p01_virt r RIGHT JOIN t_p01_outer o ON o.id = r.id ORDER BY o.id;',
            expect_yaap=False,
        )
        assert_parity(
            'pr38_p01_virtual_full_join',
            'SELECT o.id, r.v FROM t_p01_outer o FULL JOIN t_p01_virt r ON o.id = r.id ORDER BY COALESCE(o.id, r.id);',
            expect_yaap=False,
        )
        assert_parity(
            'pr38_p01_virtual_corr_subquery',
            'SELECT o.id, (SELECT r.v + 1) AS pv FROM t_p01_outer o LEFT JOIN t_p01_virt r ON o.id = r.id ORDER BY o.id;',
            expect_yaap=False,
        )
        assert_parity(
            'pr38_p01_virtual_lateral_ref',
            'SELECT o.id, lat.x FROM t_p01_outer o LEFT JOIN t_p01_virt r ON o.id = r.id LEFT JOIN LATERAL (SELECT r.v AS x) lat ON true ORDER BY o.id;',
            expect_yaap=False,
        )
        assert_parity(
            'pr38_p01_virtual_on_clause_stays_yaap',
            'SELECT o.id, r.id AS rid FROM t_p01_outer o LEFT JOIN t_p01_virt r ON o.id = r.id AND r.v = 15 ORDER BY o.id;',
            expect_yaap=True,
        )
        assert_parity(
            'pr38_p01_virtual_subquery_stays_yaap',
            'SELECT o.id, s.v FROM t_p01_outer o LEFT JOIN (SELECT id, v FROM t_p01_virt) s ON o.id = s.id ORDER BY o.id;',
            expect_yaap=True,
        )

    # P0-2: PhysicalExpandRows with constant projection + filtered SelectionVector
    checked_sql(f"""
    SET search_path TO {SCHEMA}, public;
    CREATE TABLE t_p02_s1 (a int, flag boolean);
    CREATE TABLE t_p02_s2 (a int, flag boolean);
    INSERT INTO t_p02_s1 VALUES (1, true), (1, true), (1, false), (2, true), (2, true), (3, true);
    INSERT INTO t_p02_s2 VALUES (1, true), (2, true), (2, true), (2, false), (4, true);
    """)
    assert_parity(
        'pr38_p02_intersect_all_const_and_filter',
        "(SELECT 'const_tag'::text AS tag, 7 AS k, NULL::text AS n, a FROM t_p02_s1 WHERE flag) "
        "INTERSECT ALL "
        "(SELECT 'const_tag'::text, 7, NULL::text, a FROM t_p02_s2 WHERE flag) "
        "ORDER BY a;",
        expect_yaap=True,
        test_jit_modes=True,
    )
    assert_parity(
        'pr38_p02_except_all_const_and_filter',
        "(SELECT 'const_tag'::text AS tag, 7 AS k, NULL::text AS n, a FROM t_p02_s1 WHERE flag) "
        "EXCEPT ALL "
        "(SELECT 'const_tag'::text, 7, NULL::text, a FROM t_p02_s2 WHERE flag) "
        "ORDER BY a;",
        expect_yaap=True,
        test_jit_modes=True,
    )

    # P0-3: Chained LATERAL / multi-level correlated subquery reading prior ungrouped COUNT(*) / COALESCE(SUM)
    checked_sql(f"""
    SET search_path TO {SCHEMA}, public;
    CREATE TABLE t_p03_t1 (x int);
    CREATE TABLE t_p03_t2 (x int, v int);
    CREATE TABLE t_p03_t3 (cnt bigint, label text);
    INSERT INTO t_p03_t1 VALUES (42), (99);
    INSERT INTO t_p03_t2 VALUES (99, 10), (99, 10);
    INSERT INTO t_p03_t3 VALUES (0, 'matched_zero'), (2, 'matched_two'), (10, 'matched_ten'), (20, 'matched_twenty');
    """)
    assert_parity(
        'pr38_p03_chained_lateral_count_eq',
        """
        SELECT t1.x, s1.c, s2.label
        FROM t_p03_t1 t1
        LEFT JOIN LATERAL (SELECT count(*) AS c FROM t_p03_t2 t2 WHERE t2.x = t1.x) s1 ON true
        LEFT JOIN LATERAL (SELECT label FROM t_p03_t3 t3 WHERE t3.cnt = s1.c ORDER BY label LIMIT 1) s2 ON true
        ORDER BY t1.x;
        """,
        expect_yaap=True,
    )
    assert_parity(
        'pr38_p03_chained_lateral_non_equi_and_expr',
        """
        SELECT t1.x, s1.c, s2.val
        FROM t_p03_t1 t1
        LEFT JOIN LATERAL (SELECT count(*) AS c FROM t_p03_t2 t2 WHERE t2.x = t1.x) s1 ON true
        LEFT JOIN LATERAL (SELECT s1.c + 100 AS val FROM t_p03_t3 t3 WHERE t3.cnt <= s1.c ORDER BY t3.cnt LIMIT 1) s2 ON true
        ORDER BY t1.x;
        """,
        expect_yaap=True,
    )
    assert_parity(
        'pr38_p03_chained_lateral_nested_dep_count',
        """
        SELECT t1.x, s1.c, s2.label
        FROM t_p03_t1 t1
        LEFT JOIN LATERAL (SELECT count(*) AS c FROM t_p03_t2 t2 WHERE t2.x = t1.x) s1 ON true
        LEFT JOIN LATERAL (
            SELECT t3.label FROM t_p03_t3 t3
            WHERE EXISTS (SELECT 1 FROM t_p03_t3 t3b WHERE t3b.cnt = t3.cnt AND t3b.cnt = s1.c)
        ) s2 ON true
        ORDER BY t1.x;
        """,
        expect_yaap=True,
    )
    assert_parity(
        'pr38_p03_chained_lateral_nested_dep_coalesce_sum',
        """
        SELECT t1.x, s1.c, s2.label
        FROM t_p03_t1 t1
        LEFT JOIN LATERAL (SELECT COALESCE(sum(v), 10) AS c FROM t_p03_t2 t2 WHERE t2.x = t1.x) s1 ON true
        LEFT JOIN LATERAL (
            SELECT t3.label FROM t_p03_t3 t3
            WHERE EXISTS (SELECT 1 FROM t_p03_t3 t3b WHERE t3b.cnt = t3.cnt AND t3b.cnt = s1.c)
        ) s2 ON true
        ORDER BY t1.x;
        """,
        expect_yaap=True,
    )
    assert_parity(
        'pr38_r2_p01_coalesce_count_nonzero_const',
        """
        SELECT t1.x, COALESCE(s1.c, 99), COALESCE(s1.c, 0)
        FROM t_p03_t1 t1
        LEFT JOIN LATERAL (SELECT count(*) AS c FROM t_p03_t2 t2 WHERE t2.x = t1.x) s1 ON true
        ORDER BY t1.x;
        """,
        expect_yaap=True,
    )
    assert_parity(
        'pr38_r2_p01_coalesce_count_outer_col',
        """
        SELECT t1.x, COALESCE(s1.c, t1.x)
        FROM t_p03_t1 t1
        LEFT JOIN LATERAL (SELECT count(*) AS c FROM t_p03_t2 t2 WHERE t2.x = t1.x) s1 ON true
        ORDER BY t1.x;
        """,
        expect_yaap=True,
    )
    assert_parity(
        'pr38_r2_p01_coalesce_count_in_chained_lateral',
        """
        SELECT t1.x, COALESCE(s1.c, 99) AS c1, s2.label
        FROM t_p03_t1 t1
        LEFT JOIN LATERAL (SELECT count(*) AS c FROM t_p03_t2 t2 WHERE t2.x = t1.x) s1 ON true
        LEFT JOIN LATERAL (
            SELECT t3.label FROM t_p03_t3 t3
            WHERE EXISTS (SELECT 1 FROM t_p03_t3 t3b WHERE t3b.cnt = t3.cnt AND t3b.cnt = COALESCE(s1.c, 99))
        ) s2 ON true
        ORDER BY t1.x;
        """,
        expect_yaap=True,
    )

    # P1-1: LIST_AGG AggListBlock early-stop cleanup, tight memory_limit spill/OOM handling, and recursive CTE
    checked_sql(f"""
    SET search_path TO {SCHEMA}, public;
    CREATE TABLE t_p11_list (id int, grp int, txt text);
    INSERT INTO t_p11_list
    SELECT g, g % 16, repeat('x', 2000) || '_' || g
    FROM generate_series(1, 3200) g;
    """)
    assert_parity(
        'pr38_p11_list_agg_early_limit_release',
        """
        SELECT grp, LENGTH(STRING_AGG(txt, ',' ORDER BY id)) AS sa_len, CARDINALITY(ARRAY_AGG(id ORDER BY id)) AS aa_n
        FROM t_p11_list
        GROUP BY grp
        ORDER BY grp
        LIMIT 1;
        """,
        expect_yaap=True,
        workers_list=(1, 4),
    )
    assert_parity(
        'pr38_p11_list_agg_tight_memory_64mb',
        """
        SELECT grp, LENGTH(STRING_AGG(txt, ',' ORDER BY id)) AS sa_len, CARDINALITY(ARRAY_AGG(id ORDER BY id)) AS aa_n
        FROM t_p11_list
        GROUP BY grp
        ORDER BY grp;
        """,
        expect_yaap=True,
        extra_setup="SET pg_yaap.memory_limit = '16MB';\n",
        workers_list=(1, 4),
    )
    res_recov = subprocess.run(
        [
            PSQL, '-X', '-U', PGUSER, '-h', PGHOST, '-p', PGPORT, '-d', PGDATABASE,
            '-qAtF', '\t', '-R', '\x1e', '-P', 'null=<<NULL>>', '-P', 'pager=off',
        ],
        input=(
            setup_prefix(workers=4, enabled=True, extra="SET pg_yaap.memory_limit = '16MB';\n")
            + "SELECT STRING_AGG(repeat(txt, 16), ',') FROM t_p11_list;\n"
            + "SET pg_yaap.memory_limit = '256MB';\n"
            + "SELECT count(*) FROM t_p11_list;\n"
        ),
        text=True,
        capture_output=True,
        timeout=30,
    )
    if res_recov.returncode != 0 or 'shared buffer limit exceeded' not in res_recov.stderr.lower() or '3200' not in res_recov.stdout:
        raise AssertionError(
            f'pr38_p11_list_agg_oom_recovery unexpected:\nrc={res_recov.returncode}\nstdout={res_recov.stdout}\nstderr={res_recov.stderr}'
        )
    print('[PASS] pr38_p11_list_agg_oom_recovery', flush=True)
    assert_parity(
        'pr38_p11_list_agg_recursive_cte',
        """
        WITH RECURSIVE r(n) AS (
            SELECT 1
            UNION ALL
            SELECT n + 1 FROM r WHERE n < 4
        )
        SELECT STRING_AGG(n::text, ',' ORDER BY n), ARRAY_AGG(n ORDER BY n DESC) FROM r;
        """,
        expect_yaap=True,
    )

    # P1-2: PERCENTILE_CONT / PERCENTILE_DISC($1) validation on empty table in Generic Plan
    checked_sql(f"""
    SET search_path TO {SCHEMA}, public;
    CREATE TABLE t_p12_empty (x float8);
    """)
    for fn_name in ('percentile_cont', 'percentile_disc'):
        prep = f'PREPARE p_p12(float8) AS SELECT {fn_name}($1) WITHIN GROUP (ORDER BY x) FROM t_p12_empty;\n'
        for bad_val in ('1.5', '-0.1', "'NaN'::float8"):
            for workers in (1, 4):
                res = run_sql(
                    setup_prefix(workers=workers, enabled=True, extra='SET plan_cache_mode = force_generic_plan;\n')
                    + prep
                    + f'EXECUTE p_p12({bad_val});\n'
                )
                if res.returncode == 0 or 'between 0 and 1' not in res.stderr.lower():
                    raise AssertionError(
                        f'pr38_p12_{fn_name}_empty_bad ({bad_val}, w={workers}) expected "between 0 and 1", got rc={res.returncode}: {res.stderr}'
                    )
        pg_ok = checked_sql(
            setup_prefix(workers=1, enabled=False, extra='SET plan_cache_mode = force_generic_plan;\n')
            + prep + 'EXECUTE p_p12(NULL);\nEXECUTE p_p12(0.5);\nDEALLOCATE p_p12;\n'
        )
        yaap_exp = checked_sql(
            setup_prefix(workers=4, enabled=True, extra='SET plan_cache_mode = force_generic_plan;\n')
            + prep
            + 'EXPLAIN (COSTS OFF) EXECUTE p_p12(0.5);\nDEALLOCATE p_p12;\n'
        )
        yaap_ok = checked_sql(
            setup_prefix(workers=4, enabled=True, extra='SET plan_cache_mode = force_generic_plan;\n')
            + prep + 'EXECUTE p_p12(NULL);\nEXECUTE p_p12(0.5);\nDEALLOCATE p_p12;\n'
        )
        if 'Planner: YAAP optimizer' not in yaap_exp or yaap_ok != pg_ok:
            raise AssertionError(
                f'pr38_p12_{fn_name}_empty_valid unexpected:\nexp={yaap_exp!r}\npg={pg_ok!r}\nyaap={yaap_ok!r}'
            )
    print('[PASS] pr38_p12_percentile_empty_generic_plan', flush=True)


def ensure_utf8_db():
    exists = checked_sql("SELECT 1 FROM pg_database WHERE datname = 'test_utf8';").strip()
    if exists == '1':
        return False
    res = run_sql(
        "CREATE DATABASE test_utf8 ENCODING 'UTF8' LC_COLLATE 'en_US.UTF-8' LC_CTYPE 'en_US.UTF-8' TEMPLATE template0;"
    )
    if res.returncode != 0:
        checked_sql(
            "CREATE DATABASE test_utf8 ENCODING 'UTF8' LOCALE_PROVIDER icu ICU_LOCALE 'en-US' TEMPLATE template0;"
        )
    return True


def main():
    created_utf8_db = ensure_utf8_db()
    setup_schema()
    try:
        test_item01()
        test_item02()
        test_item03()
        test_item04()
        test_item05()
        test_item06()
        test_item07()
        test_item08()
        test_item09()
        test_item10()
        test_item11()
        test_item12()
        test_item13()
        test_item14()
        test_item15()
        test_item16()
        test_item17()
        test_item18_wave1()
        test_item18_wave2()
        test_pr38_review_regressions()
    finally:
        teardown_schema()
        if created_utf8_db:
            run_sql("DROP DATABASE IF EXISTS test_utf8 WITH (FORCE);")
    print('ALL SUPPORT_MORE_FEATURES CHECKS PASSED')


if __name__ == '__main__':
    main()
