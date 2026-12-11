#!/usr/bin/env python3
"""Check ExecutorRun timing, tuple accounting and query context through an outer hook."""
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PSQL = os.environ.get('PSQL', 'psql')
PG_CONFIG = os.environ.get('PG_CONFIG', 'pg_config')
LIBRARY = str(Path(os.environ['YAAP_LIBRARY']).resolve()).replace("'", "''")
SCHEMA = f'yaap_instrument_{os.getpid()}'
BASE = [PSQL, '-X', '-qAt', '-v', 'ON_ERROR_STOP=1', '-P', 'pager=off']

def run(sql):
    return subprocess.run(BASE, input=sql, text=True, capture_output=True, check=True, timeout=60)

def main():
    include = subprocess.check_output([PG_CONFIG, '--includedir-server'], text=True).strip()
    with tempfile.TemporaryDirectory(prefix='yaap-instrument-') as directory:
        module = str(Path(directory) / ('probe.dylib' if sys.platform == 'darwin' else 'probe.so'))
        flags = ['-bundle', '-undefined', 'dynamic_lookup'] if sys.platform == 'darwin' else ['-shared', '-fPIC']
        subprocess.run([os.environ.get('CC', 'cc'), *flags, '-I' + include,
                        str(ROOT / 'tests/executor_instrument_probe.c'), '-o', module], check=True)
        try:
            run(f'CREATE SCHEMA {SCHEMA}; CREATE TABLE {SCHEMA}.items AS SELECT generate_series(1,20000)::int AS id; ANALYZE {SCHEMA}.items;')
            q = (f"LOAD '{LIBRARY}'; LOAD '{module}'; SET pg_yaap.enabled=on; SET pg_yaap.routing_mode='force'; "
                 f"EXPLAIN (COSTS OFF) SELECT id FROM {SCHEMA}.items; "
                 f"SELECT id FROM {SCHEMA}.items /* yaap_instrument_probe */;")
            result = run(q)
            if 'YAAP optimizer' not in result.stdout:
                raise AssertionError('query did not use YAAP: ' + result.stdout[:500])
            match = re.search(r'yaap_instrument_probe elapsed=([0-9.]+) processed=(\d+) total=(\d+) context=(\d+)', result.stderr)
            if not match:
                raise AssertionError('missing executor probe: ' + result.stderr)
            elapsed, processed, total, context = match.groups()
            if float(elapsed) <= 0 or (processed, total, context) != ('20000', '20000', '1'):
                raise AssertionError('incorrect executor instrumentation: ' + match.group(0))
            print('PASS: executor timer, row totals and per-query memory context')
        finally:
            run(f'DROP SCHEMA IF EXISTS {SCHEMA} CASCADE')

if __name__ == '__main__':
    main()
