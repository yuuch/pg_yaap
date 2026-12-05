#!/usr/bin/env python3
"""Exercise YAAP's direct DestReceiver output and EXPLAIN instrumentation."""
import os
from pathlib import Path
import re
import subprocess

PSQL = os.environ.get('PSQL', 'psql')
LIBRARY = str(Path(os.environ['YAAP_LIBRARY']).resolve()).replace("'", "''")
SCHEMA = f'yaap_direct_output_{os.getpid()}'
BASE = [PSQL, '-X', '-qAt', '-v', 'ON_ERROR_STOP=1', '-P', 'pager=off']

def run(sql):
    return subprocess.run(BASE, input=sql, text=True, capture_output=True, timeout=60)

def checked(sql):
    result = run(sql)
    if result.returncode:
        raise AssertionError(result.stderr)
    return result.stdout

def main():
    checked(f'CREATE SCHEMA {SCHEMA}; CREATE TABLE {SCHEMA}.items AS SELECT i AS id FROM generate_series(1, 10000) i; ANALYZE {SCHEMA}.items;')
    try:
        setup = (f"LOAD '{LIBRARY}'; SET pg_yaap.enabled=on; SET work_mem='64kB'; "
                 f'SET search_path TO {SCHEMA}, public; ')
        plan = checked(setup + 'EXPLAIN (ANALYZE, COSTS OFF, TIMING OFF, SUMMARY OFF) SELECT id FROM items;')
        if 'Custom Scan (YaapPlan)' not in plan or not re.search(r'actual rows=10000\b', plan):
            raise AssertionError(f'incorrect EXPLAIN ANALYZE instrumentation: {plan}')
        out = checked(setup + 'SELECT id FROM items ORDER BY id;').splitlines()
        if out != [str(i) for i in range(1, 10001)]:
            raise AssertionError(f'output mismatch: {len(out)} rows')
        if checked(setup + 'SELECT id FROM items WHERE id < 0;').strip():
            raise AssertionError('empty result unexpectedly returned rows')
        print('PASS: direct output, zero rows, large result and EXPLAIN ANALYZE')
    finally:
        run(f'DROP SCHEMA IF EXISTS {SCHEMA} CASCADE;')

if __name__ == '__main__':
    main()
