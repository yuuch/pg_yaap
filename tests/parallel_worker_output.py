#!/usr/bin/env python3
"""Check PG parallel-worker quota behavior and output spilling."""
import hashlib
import os
import re
from pathlib import Path
import subprocess

PSQL = os.environ.get('PSQL', 'psql')
LIBRARY = Path(os.environ['YAAP_LIBRARY']).resolve()
SCHEMA = f'yaap_parallel_{os.getpid()}'
BASE = [PSQL, '-X', '-qAt', '-v', 'ON_ERROR_STOP=1', '-P', 'pager=off']


def run(sql, timeout=60):
    result = subprocess.run(BASE, input=sql, text=True, capture_output=True, timeout=timeout)
    if result.returncode:
        raise AssertionError(result.stderr)
    return result


def main():
    lib = str(LIBRARY).replace("'", "''")
    run(f'''CREATE SCHEMA {SCHEMA};
        CREATE TABLE {SCHEMA}.items AS
        SELECT i::int AS id, lpad(i::text, 256, 'x') AS payload
        FROM generate_series(1, 30000) i;
        ANALYZE {SCHEMA}.items;''')
    setup = (f"LOAD '{lib}'; SET search_path={SCHEMA},public; "
             "SET pg_yaap.routing_mode='force'; "
             "SET pg_yaap.parallel_max_workers=4; "
             "SET pg_yaap.leader_participation=off; "
             "SET max_parallel_workers=0; "
             "SET pg_yaap.trace_execution_path=on; SET client_min_messages=log; ")
    try:
        query = 'SELECT count(*), sum(id) FROM items;'
        expected = run(setup + 'SET pg_yaap.enabled=off; ' + query).stdout
        plan = run(setup + 'EXPLAIN (COSTS OFF) ' + query).stdout
        if 'YAAP optimizer' not in plan:
            raise AssertionError(f'query did not use YAAP: {plan}')
        result = run(setup + query)
        match = re.search(r'workers requested=(\d+) ready=(\d+)', result.stderr)
        if not match or result.stdout != expected:
            raise AssertionError(f'zero parallel-worker quota returned incorrect result: {result.stderr}')
        if not re.search(r'workers requested=\d+ ready=1 leader_exec=1', result.stderr):
            raise AssertionError(f'zero parallel-worker quota did not fall back to leader: {result.stderr}')
        print('PASS max_parallel_workers=0 uses leader', flush=True)
        positive = run(setup + 'SET max_parallel_workers=4; ' + query)
        match = re.search(r'workers requested=\d+ ready=(\d+) leader_exec=(\d+)', positive.stderr)
        if not match or int(match.group(1)) - int(match.group(2)) < 1 or positive.stdout != expected:
            raise AssertionError(f'parallel-worker quota did not launch workers: {positive.stderr}')
        print('PASS max_parallel_workers=4 launches workers', flush=True)

        # A plain heap scan with no sort/hash avoids operator spill.  The output
        # exceeds work_mem; a CustomScan-wide tuplestore emits a temp-file log.
        # Use commutative row hashes because parallel scans have no ordering.
        scan = 'SELECT id, payload FROM items;'
        baseline = run(setup + "SET work_mem='64kB'; SET pg_yaap.enabled=off; " + scan)
        result = run(setup + "SET work_mem='64kB'; SET log_temp_files=0; " + scan)
        def digest(output):
            rows = output.splitlines()
            return len(rows), sum(int.from_bytes(hashlib.sha256(r.encode()).digest(), 'big') for r in rows)
        if digest(result.stdout) != digest(baseline.stdout):
            raise AssertionError('large unordered result differs from PostgreSQL')
        if 'temporary file:' in result.stderr:
            raise AssertionError(f'plain scan spilled a temporary file with low work_mem: {result.stderr[-3000:]}')
        print('PASS large result parity without whole-result tuplestore spill', flush=True)
    finally:
        run(f'DROP SCHEMA IF EXISTS {SCHEMA} CASCADE;')


if __name__ == '__main__':
    main()
