#!/usr/bin/env python3
"""Optional LLVM JIT provider, fallback warning, parity, and PG JIT coexistence tests."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PSQL = os.environ.get('PSQL', 'psql')
DEFAULT_LIB_EXT = 'dylib' if sys.platform == 'darwin' else 'so'
LIBRARY = os.environ.get('YAAP_LIBRARY', 'pg_yaap')
PGHOST = os.environ.get('PGHOST', '/tmp')
PGPORT = os.environ.get('PGPORT', '55441')
PGUSER = os.environ.get('PGUSER', 'postgres')
PGDATABASE = os.environ.get('PGDATABASE', 'postgres')
SCHEMA = f'yaap_jit_provider_test_{os.getpid()}'

BASE = [
    PSQL, '-X', '-U', PGUSER, '-h', PGHOST, '-p', PGPORT, '-d', PGDATABASE,
    '-qAtF', '\t', '-v', 'ON_ERROR_STOP=1', '-P', 'pager=off',
]


def quote(val):
    return "'" + str(val).replace("'", "''") + "'"


def run_sql(sql, timeout=60):
    return subprocess.run(BASE, input=sql, text=True, capture_output=True, timeout=timeout)


def checked_sql(sql):
    res = run_sql(sql)
    if res.returncode != 0:
        raise RuntimeError(f'psql failed:\n{res.stderr}\nSQL:\n{sql}')
    return res


def assert_contains(haystack, needle, label):
    if needle not in haystack:
        raise AssertionError(f'{label}: expected {needle!r} in:\n{haystack}')


def setup_data():
    checked_sql(f"""
        DROP SCHEMA IF EXISTS {SCHEMA} CASCADE;
        CREATE SCHEMA {SCHEMA};
        CREATE EXTENSION IF NOT EXISTS pg_yaap;
        SET search_path TO {SCHEMA}, public;
        CREATE TABLE items (
            id integer NOT NULL,
            grp integer,
            flag boolean,
            tag char(1),
            code varchar(16),
            price numeric(12, 2),
            dt date
        );
        INSERT INTO items
        SELECT
            i,
            CASE WHEN i % 7 = 0 THEN NULL ELSE i % 11 END,
            (i % 2 = 0),
            chr(65 + (i % 4)),
            CASE WHEN i % 5 = 0 THEN NULL ELSE 'item_' || (i % 97)::text END,
            ((i % 500) + 0.25)::numeric(12, 2),
            DATE '2024-01-01' + (i % 120)
        FROM generate_series(1, 5000) AS g(i);
        ANALYZE items;
    """)


def teardown_data():
    run_sql(f'DROP SCHEMA IF EXISTS {SCHEMA} CASCADE;')


def test_availability_and_gucs(expect_available):
    res = checked_sql(f"LOAD {quote(LIBRARY)}; SELECT yaap_jit_available();")
    got = res.stdout.strip()
    want = 't' if expect_available else 'f'
    if got != want:
        raise AssertionError(f'yaap_jit_available() returned {got!r}, expected {want!r}')

    res = checked_sql(f"""
        LOAD {quote(LIBRARY)};
        SET pg_yaap.jit = 'off';
        SHOW pg_yaap.jit;
        SET pg_yaap.jit = 'on';
        SHOW pg_yaap.jit;
        SET pg_yaap.jit = 'required';
        SHOW pg_yaap.jit;
        SET pg_yaap.jit = 'auto';
        SHOW pg_yaap.jit;
    """)
    lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
    expected_lines = ['off', 'auto', 'required', 'auto']
    if lines != expected_lines:
        raise AssertionError(f'GUC mismatch: got {lines}, expected {expected_lines}')


def test_explain_paths(expect_available):
    res_off = checked_sql(f"""
        LOAD {quote(LIBRARY)};
        SET search_path TO {SCHEMA}, public;
        SET pg_yaap.enabled = on;
        SET pg_yaap.jit = 'off';
        EXPLAIN SELECT grp, count(*), sum(price) FROM items WHERE id > 10 GROUP BY grp;
    """)
    assert_contains(res_off.stdout, 'Deform Method: Generic', 'EXPLAIN off Deform Method')
    assert_contains(res_off.stdout, "JIT Status: disabled (pg_yaap.jit = 'off')", 'EXPLAIN off status')

    res_auto = checked_sql(f"""
        LOAD {quote(LIBRARY)};
        SET search_path TO {SCHEMA}, public;
        SET pg_yaap.enabled = on;
        SET pg_yaap.jit = 'auto';
        EXPLAIN SELECT grp, count(*), sum(price) FROM items WHERE id > 10 GROUP BY grp;
    """)
    if expect_available:
        assert_contains(res_auto.stdout, 'Deform Method: LLVM JIT', 'EXPLAIN auto Deform Method')
        assert_contains(res_auto.stdout, 'JIT Provider: yaap_llvmjit', 'EXPLAIN auto provider')
    else:
        assert_contains(res_auto.stdout, 'Deform Method: Generic', 'EXPLAIN unavailable Deform Method')
        assert_contains(res_auto.stdout, 'JIT Unavailable Reason:', 'EXPLAIN unavailable reason')


def test_parity(expect_available):
    query = f"""
        SELECT
            coalesce(grp, -1) AS g,
            tag,
            count(*) AS cnt,
            coalesce(sum(price), 0) AS total_price,
            min(dt) AS min_dt,
            max(coalesce(code, '')) AS max_code
        FROM items
        WHERE id >= 100 AND (flag IS TRUE OR grp IS NULL)
        GROUP BY 1, 2
        ORDER BY 1, 2;
    """
    pg_ref = checked_sql(f"""
        LOAD {quote(LIBRARY)};
        SET search_path TO {SCHEMA}, public;
        SET pg_yaap.enabled = off;
        {query}
    """).stdout

    modes = ['off', 'auto', 'required'] if expect_available else ['off', 'auto']
    for mode in modes:
        for workers in (1, 4):
            res = checked_sql(f"""
                LOAD {quote(LIBRARY)};
                SET search_path TO {SCHEMA}, public;
                SET pg_yaap.enabled = on;
                SET pg_yaap.jit = {quote(mode)};
                SET pg_yaap.parallel_max_workers = {workers};
                {query}
            """)
            if res.stdout != pg_ref:
                raise AssertionError(
                    f'Parity mismatch for pg_yaap.jit={mode} workers={workers}\n'
                    f'Expected first lines:\n{pg_ref[:400]}\nGot:\n{res.stdout[:400]}'
                )


def test_missing_provider_fallback_and_required_error():
    res_auto = checked_sql(f"""
        LOAD {quote(LIBRARY)};
        SET search_path TO {SCHEMA}, public;
        SELECT yaap_jit_available();
        SET pg_yaap.jit = 'auto';
        SHOW pg_yaap.jit;
        EXPLAIN SELECT count(*), sum(price) FROM items;
        SELECT count(*), sum(price) FROM items;
    """)
    assert_contains(res_auto.stdout, 'f\n', 'yaap_jit_available false under missing provider')
    assert_contains(res_auto.stdout, 'Deform Method: Generic', 'EXPLAIN fallback Deform Method')
    assert_contains(res_auto.stdout, 'JIT Unavailable Reason:', 'EXPLAIN fallback reason')
    assert_contains(res_auto.stderr, 'WARNING:', 'Missing provider emits WARNING')
    assert_contains(res_auto.stdout, '5000\t1248750.00', 'Fallback query returns exact result')

    res_req = run_sql(f"""
        LOAD {quote(LIBRARY)};
        SET search_path TO {SCHEMA}, public;
        SET pg_yaap.jit = 'required';
        SELECT count(*), sum(price) FROM items;
    """)
    if res_req.returncode == 0:
        raise AssertionError('Expected query to fail with ERROR when pg_yaap.jit = required and provider missing')
    assert_contains(res_req.stderr, 'ERROR:', 'Required mode failure emits ERROR')


def test_pg_jit_coexistence():
    has_pg_llvm = checked_sql("SELECT pg_jit_available();").stdout.strip() == 't'
    res = checked_sql(f"""
        LOAD {quote(LIBRARY)};
        SET search_path TO {SCHEMA}, public;
        SET pg_yaap.enabled = off;
        SET jit = on;
        SET jit_above_cost = 0;
        SET jit_optimize_above_cost = 0;
        SELECT sum(price), count(*) FROM items WHERE id > 50;
        SET pg_yaap.enabled = on;
        SET pg_yaap.jit = 'required';
        SELECT sum(price), count(*) FROM items WHERE id > 50;
        SET pg_yaap.enabled = off;
        SELECT sum(price), count(*) FROM items WHERE id > 50;
    """)
    lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
    if len(lines) != 3 or len(set(lines)) != 1:
        raise AssertionError(f'PG JIT + YAAP JIT coexistence mismatch: {lines}')
    print(f'  PG built-in JIT coexistence verified (pg_jit_available={has_pg_llvm}).')


def test_cross_session_shm_obj_cache():
    checked_sql(f"""
        LOAD {quote(LIBRARY)};
        SET search_path TO {SCHEMA}, public;
        CREATE TABLE shm_cache_probe_t (
            k1 bigint NOT NULL,
            pad_var varchar(64),
            s_short varchar(12),
            s_long text,
            amt numeric(15, 2)
        );
        INSERT INTO shm_cache_probe_t
        SELECT
            i,
            repeat('p', (i % 40) + 1),
            's_' || (i % 999)::text,
            CASE WHEN i % 3 = 0 THEN NULL ELSE 'long_payload_value_' || i::text END,
            ((i % 10000) - 5000 + 0.75)::numeric(15, 2)
        FROM generate_series(1, 4000) AS g(i);
        ANALYZE shm_cache_probe_t;
    """)

    probe_q = """
        SELECT count(*), sum(k1), sum(amt), max(s_short), max(s_long)
        FROM shm_cache_probe_t
        WHERE k1 >= 10;
    """
    pg_ref = checked_sql(f"""
        SET search_path TO {SCHEMA}, public;
        SET pg_yaap.enabled = off;
        {probe_q}
    """).stdout.strip()

    # Session 1 (populates cross-process DSM .o cache on cold compile)
    s1 = checked_sql(f"""
        LOAD {quote(LIBRARY)};
        SET search_path TO {SCHEMA}, public;
        SET pg_yaap.enabled = on;
        SET pg_yaap.jit = 'required';
        SET pg_yaap.parallel_max_workers = 0;
        {probe_q}
    """)
    if s1.stdout.strip() != pg_ref:
        raise AssertionError(f'Session 1 SHM cache warm-up mismatch: {s1.stdout!r} vs {pg_ref!r}')

    # Session 2 (brand-new backend process -> empty L1 cache, must hit DSM .o cache + parallel workers)
    s2 = checked_sql(f"""
        LOAD {quote(LIBRARY)};
        SET search_path TO {SCHEMA}, public;
        SET client_min_messages = 'debug2';
        SET pg_yaap.enabled = on;
        SET pg_yaap.jit = 'required';
        SET pg_yaap.parallel_max_workers = 4;
        {probe_q}
    """)
    if s2.stdout.strip() != pg_ref:
        raise AssertionError(f'Session 2 SHM .o cache hit mismatch: {s2.stdout!r} vs {pg_ref!r}')
    pg_ver = int(checked_sql('SHOW server_version_num;').stdout.strip())
    if pg_ver >= 170000:
        assert_contains(s2.stderr, 'deform JIT SHM .o link hit', 'Cross-session DSM .o cache link hit')

    # Session 3: PL/pgSQL nested SPI + SET LOCAL pg_yaap.jit subtransaction rollback
    #            + Top-N late materialization ExecHeapFetch with deform JIT active
    topn_q = """
        SELECT k1, amt, s_short, s_long
        FROM shm_cache_probe_t
        WHERE k1 >= 10
        ORDER BY k1 DESC, amt DESC
        LIMIT 80;
    """
    topn_ref = checked_sql(f"""
        SET search_path TO {SCHEMA}, public;
        SET pg_yaap.enabled = off;
        {topn_q}
    """).stdout.strip()
    s3 = checked_sql(f"""
        LOAD {quote(LIBRARY)};
        SET search_path TO {SCHEMA}, public;
        SET pg_yaap.enabled = on;
        SET pg_yaap.jit = 'auto';
        DO $$
        DECLARE
            cnt bigint;
        BEGIN
            SELECT count(*) INTO cnt FROM shm_cache_probe_t WHERE k1 >= 10;
            BEGIN
                SET LOCAL pg_yaap.jit = 'off';
                RAISE EXCEPTION 'force subxact rollback';
            EXCEPTION WHEN OTHERS THEN
                NULL;
            END;
            PERFORM sum(amt) FROM shm_cache_probe_t WHERE k1 >= 10;
        END;
        $$;
        {topn_q}
    """)
    # strip DO output prefix
    s3_lines = [ln for ln in s3.stdout.strip().splitlines() if ln and ln != 'DO']
    if '\n'.join(s3_lines) != topn_ref:
        raise AssertionError(f'Session 3 nested GUC rollback + ExecHeapFetch JIT mismatch: {s3.stdout!r} vs {topn_ref!r}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--expect-unavailable', action='store_true',
                        help='Expect yaap_jit_available() to be false in this environment.')
    parser.add_argument('--broken-provider', default=None,
                        help='Optional broken provider name/path to test in addition to nonexistent provider.')
    args = parser.parse_args()

    expect_available = not args.expect_unavailable
    setup_data()
    try:
        test_availability_and_gucs(expect_available)
        print('PASS: availability check & GUC sync')
        test_explain_paths(expect_available)
        print('PASS: EXPLAIN output modes')
        test_parity(expect_available)
        print('PASS: Generic vs LLVM JIT parity')
        if not expect_available:
            test_missing_provider_fallback_and_required_error()
            print('PASS: missing provider fallback warning + required ERROR')
        if expect_available:
            test_pg_jit_coexistence()
            print('PASS: PG JIT + YAAP JIT coexistence')
            test_cross_session_shm_obj_cache()
            print('PASS: cross-session DSM .o cache link hit & parallel parity')
    finally:
        teardown_data()


if __name__ == '__main__':
    main()
