#!/usr/bin/env python3
"""Exercise YAAP's streaming DestReceiver output, limits, sorting, and EXPLAIN instrumentation."""
import hashlib
import os
from pathlib import Path
import re
import subprocess

PSQL = os.environ.get('PSQL', 'psql')
LIBRARY = str(Path(os.environ['YAAP_LIBRARY']).resolve()).replace("'", "''")
SCHEMA = f'yaap_direct_output_{os.getpid()}'
BASE = [PSQL, '-X', '-qAt', '-v', 'ON_ERROR_STOP=1', '-P', 'pager=off']

def run(sql, timeout=120):
    return subprocess.run(BASE, input=sql, text=True, capture_output=True, timeout=timeout)

def checked(sql, timeout=120):
    result = run(sql, timeout=timeout)
    if result.returncode:
        raise AssertionError(result.stderr)
    return result.stdout

def multiset_digest(text):
    rows = text.splitlines()
    return len(rows), sum(int.from_bytes(hashlib.sha256(r.encode()).digest(), 'big') for r in rows)

def assert_ordered_parity(setup, sql):
    baseline = checked(setup + 'SET pg_yaap.enabled=off; ' + sql)
    yaap = checked(setup + sql)
    if yaap != baseline:
        raise AssertionError(
            f'ordered parity mismatch for {sql}\nexpected lines={len(baseline.splitlines())} actual lines={len(yaap.splitlines())}\n'
            f'expected head={baseline.splitlines()[:5]}\nactual head={yaap.splitlines()[:5]}')

def main():
    checked(f'''CREATE SCHEMA {SCHEMA};
        CREATE TABLE {SCHEMA}.items AS SELECT i AS id FROM generate_series(1, 10000) i;
        CREATE TABLE {SCHEMA}.wide_items AS
        SELECT i::int AS id,
               (i::numeric / 7)::numeric(18,3) AS num_val,
               lpad(i::text, 160, 'a') AS c1,
               repeat('z', 160) AS c2
        FROM generate_series(1, 32000) i;
        CREATE TABLE {SCHEMA}.oversized_items AS
        SELECT i::int AS id,
               CASE WHEN i = 1500 THEN repeat('W', 300000) ELSE lpad(i::text, 64, 'p') END AS big_txt
        FROM generate_series(1, 3000) i;
        CREATE TABLE {SCHEMA}.ties_items AS
        SELECT i::int AS id, ((i - 1) / 7)::int AS grp, lpad(i::text, 12, 't') AS lbl
        FROM generate_series(1, 200) i;
        CREATE TABLE {SCHEMA}.resjunk_items AS
        SELECT i::int AS id, (100000 - i)::int AS sort_key, lpad(i::text, 16, 'r') AS payload
        FROM generate_series(1, 5000) i;
        CREATE TABLE {SCHEMA}.large_order AS
        SELECT (80001 - i)::int AS id, (i % 97)::int AS tag
        FROM generate_series(1, 80000) i;
        ANALYZE {SCHEMA}.items;
        ANALYZE {SCHEMA}.wide_items;
        ANALYZE {SCHEMA}.oversized_items;
        ANALYZE {SCHEMA}.ties_items;
        ANALYZE {SCHEMA}.resjunk_items;
        ANALYZE {SCHEMA}.large_order;''')
    try:
        setup = (f"LOAD '{LIBRARY}'; SET pg_yaap.enabled=on; SET pg_yaap.routing_mode='force'; SET work_mem='64kB'; "
                 f'SET search_path TO {SCHEMA}, public; ')
        plan = checked(setup + 'EXPLAIN (ANALYZE, COSTS OFF, TIMING OFF, SUMMARY OFF) SELECT id FROM items;')
        if 'Custom Scan (YaapPlan)' not in plan or not re.search(r'actual rows=10000\b', plan):
            raise AssertionError(f'incorrect EXPLAIN ANALYZE instrumentation: {plan}')
        out = checked(setup + 'SELECT id FROM items ORDER BY id;').splitlines()
        if out != [str(i) for i in range(1, 10001)]:
            raise AssertionError(f'output mismatch: {len(out)} rows')
        if checked(setup + 'SELECT id FROM items WHERE id < 0;').strip():
            raise AssertionError('empty result unexpectedly returned rows')

        # 1. 4-worker streaming wide rows under tight memory_limit & work_mem without temp spills.
        wide_sql = 'SELECT id, num_val, c1, c2 FROM wide_items;'
        wide_expected = multiset_digest(checked(setup + 'SET pg_yaap.enabled=off; ' + wide_sql))
        for lp in ('on', 'off'):
            checked('SELECT pg_stat_force_next_flush();')
            temp_before = int(checked("SELECT coalesce(temp_files, 0) FROM pg_stat_database WHERE datname = current_database();").strip())
            res = run(
                setup +
                f"SET pg_yaap.parallel_max_workers=4; SET pg_yaap.leader_participation={lp}; "
                "SET pg_yaap.memory_limit='64MB'; SET work_mem='64kB'; "
                "SET log_temp_files=0; SET client_min_messages=log; " + wide_sql
            )
            if res.returncode:
                raise AssertionError(f'wide streaming failed (lp={lp}): {res.stderr}')
            if 'temporary file:' in res.stderr:
                raise AssertionError(f'wide streaming spilled temp file (lp={lp}): {res.stderr[-2000:]}')
            checked('SELECT pg_stat_force_next_flush();')
            temp_after = int(checked("SELECT coalesce(temp_files, 0) FROM pg_stat_database WHERE datname = current_database();").strip())
            if temp_after != temp_before:
                raise AssertionError(f'pg_stat_database temp_files increased (lp={lp}): {temp_before} -> {temp_after}')
            got = multiset_digest(res.stdout)
            if got != wide_expected:
                raise AssertionError(f'wide streaming parity mismatch (lp={lp}): expected={wide_expected} got={got}')

        # 2. Oversized single varlena row (>256KB) emitted from background workers (ring grow + shrink).
        big_sql = 'SELECT id, length(big_txt), md5(big_txt) FROM oversized_items;'
        big_expected = multiset_digest(checked(setup + 'SET pg_yaap.enabled=off; ' + big_sql))
        big_actual = checked(
            setup +
            'SET pg_yaap.parallel_max_workers=2; SET pg_yaap.leader_participation=off; ' + big_sql
        )
        if multiset_digest(big_actual) != big_expected:
            raise AssertionError('oversized worker varlena streaming parity mismatch')
        big_direct_sql = 'SELECT id, big_txt FROM oversized_items;'
        if multiset_digest(checked(setup + 'SET pg_yaap.enabled=off; ' + big_direct_sql)) != multiset_digest(
            checked(setup + 'SET pg_yaap.parallel_max_workers=2; SET pg_yaap.leader_participation=off; ' + big_direct_sql)
        ):
            raise AssertionError('oversized raw text streaming parity mismatch')

        # 3. PL/pgSQL loop early stop + explicit cursor early close with 4 workers.
        for lp in ('on', 'off'):
            pl_sql = (
                setup +
                f'SET pg_yaap.parallel_max_workers=4; SET pg_yaap.leader_participation={lp}; '
                '''
                DO $$
                DECLARE
                    rec RECORD;
                    seen int := 0;
                BEGIN
                    FOR rec IN SELECT id, num_val, c1 FROM wide_items LOOP
                        seen := seen + 1;
                        EXIT WHEN seen >= 17;
                    END LOOP;
                    IF seen <> 17 THEN
                        RAISE EXCEPTION 'unexpected loop count: %', seen;
                    END IF;
                END$$;
                BEGIN;
                DECLARE c_early NO SCROLL CURSOR FOR SELECT id, c1 FROM wide_items;
                FETCH 5 FROM c_early;
                CLOSE c_early;
                COMMIT;
                SELECT count(*) FROM items;
                '''
            )
            pl_out = checked(pl_sql).splitlines()
            if len(pl_out) != 6 or pl_out[-1] != '10000':
                raise AssertionError(f'early-stop cursor/loop output unexpected (lp={lp}): {pl_out}')

        # 4. Multi-worker LIMIT / OFFSET top-level + subquery, WITH TIES, >65536 Top-N, resjunk root ORDER BY.
        par_setup = setup + 'SET pg_yaap.parallel_max_workers=4; SET pg_yaap.leader_participation=on; '
        count_only = lambda q: int(checked(par_setup + q).strip())
        base_unsorted = count_only('SELECT count(*) FROM (SELECT id FROM wide_items LIMIT 5000 OFFSET 100) s;')
        if base_unsorted != 5000:
            raise AssertionError(f'subquery LIMIT/OFFSET row count mismatch: {base_unsorted}')
        if len(checked(par_setup + 'SELECT id FROM wide_items LIMIT 1234 OFFSET 77;').splitlines()) != 1234:
            raise AssertionError('top-level multi-worker LIMIT/OFFSET row count mismatch')
        if checked(par_setup + 'SELECT count(*), sum(id) FROM (SELECT id FROM items ORDER BY id LIMIT 100 OFFSET 25) s;') != '100|7550\n':
            raise AssertionError('ordered subquery LIMIT/OFFSET mismatch')
        assert_ordered_parity(par_setup, 'SELECT id, grp, lbl FROM ties_items ORDER BY grp ASC, id ASC LIMIT 100 OFFSET 10;')
        assert_ordered_parity(par_setup, 'SELECT id, grp, lbl FROM ties_items ORDER BY grp ASC, lbl DESC FETCH FIRST 20 ROWS WITH TIES;')
        assert_ordered_parity(par_setup, 'SELECT grp FROM ties_items ORDER BY grp ASC FETCH FIRST 15 ROWS WITH TIES;')
        assert_ordered_parity(par_setup, 'SELECT id, tag FROM large_order ORDER BY id ASC LIMIT 70000 OFFSET 5;')
        large_plan = checked(par_setup + 'EXPLAIN (COSTS OFF) SELECT id, tag FROM large_order ORDER BY id ASC LIMIT 70000 OFFSET 5;')
        if 'ORDER_LIMIT' not in large_plan:
            raise AssertionError(f'expected ORDER_LIMIT in EXPLAIN for >65536 ordered limit: {large_plan}')
        assert_ordered_parity(par_setup, 'SELECT id, payload FROM resjunk_items ORDER BY sort_key ASC LIMIT 25 OFFSET 3;')
        assert_ordered_parity(par_setup, 'SELECT payload FROM resjunk_items ORDER BY sort_key ASC LIMIT 25 OFFSET 3;')
        assert_ordered_parity(par_setup, 'SELECT payload FROM resjunk_items ORDER BY sort_key DESC;')

        # 5. Subquery LIMIT below RIGHT JOIN + encoded-vector EmitChunkDirect & sink_saturated early stop.
        for workers, lp in ((1, 'on'), (4, 'on'), (4, 'off')):
            mode_setup = setup + f'SET pg_yaap.parallel_max_workers={workers}; SET pg_yaap.leader_participation={lp}; '
            rj_sql = 'SELECT count(*), sum(b.id) FROM (SELECT id FROM items LIMIT 5) s RIGHT JOIN (SELECT i AS id FROM generate_series(1, 20) i) b ON s.id = b.id;'
            rj_got = checked(mode_setup + rj_sql).strip()
            if rj_got != '20|210':
                raise AssertionError(f'LIMIT below RIGHT JOIN failed (w={workers}, lp={lp}): {rj_got}')

            enc_sql = 'SELECT id, 42 AS k, c1 FROM wide_items WHERE id % 100 = 1 LIMIT 15 OFFSET 3;'
            enc_rows = [line.split('|') for line in checked(mode_setup + enc_sql).splitlines()]
            if len(enc_rows) != 15:
                raise AssertionError(f'filtered LIMIT/OFFSET row count mismatch (w={workers}, lp={lp}): {len(enc_rows)}')
            for col_id, col_k, col_c1 in enc_rows:
                val_id = int(col_id)
                if val_id % 100 != 1 or col_k != '42' or col_c1 != col_id.rjust(160, 'a'):
                    raise AssertionError(f'encoded direct output row mismatch (w={workers}, lp={lp}): {col_id}, {col_k}, len={len(col_c1)}')

        print('PASS: streaming output, wide 4-worker zero-spill, oversized varlena, early-stop cursor, limits & resjunk sort')
    finally:
        run(f'DROP SCHEMA IF EXISTS {SCHEMA} CASCADE;')

if __name__ == '__main__':
    main()
