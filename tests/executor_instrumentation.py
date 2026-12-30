#!/usr/bin/env python3
"""Check ExecutorRun timing, tuple accounting and query context through an outer hook."""
import os
from pathlib import Path
import re
import shlex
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

def detect_dlsuffix(include_dir):
    pg_config_h = Path(include_dir) / 'pg_config.h'
    if pg_config_h.is_file():
        m = re.search(r'^#define\s+DLSUFFIX\s+"([^"]+)"',
                      pg_config_h.read_text(encoding='utf-8', errors='replace'),
                      re.MULTILINE)
        if m:
            return m.group(1)
    return '.dylib' if sys.platform == 'darwin' else '.so'

def main():
    include = subprocess.check_output([PG_CONFIG, '--includedir-server'], text=True).strip()
    cppflags = shlex.split(subprocess.check_output([PG_CONFIG, '--cppflags'], text=True).strip())
    with tempfile.TemporaryDirectory(prefix='yaap-instrument-') as directory:
        module = str(Path(directory) / ('probe' + detect_dlsuffix(include)))
        flags = ['-bundle', '-undefined', 'dynamic_lookup'] if sys.platform == 'darwin' else ['-shared', '-fPIC']
        subprocess.run([os.environ.get('CC', 'cc'), *flags, '-I' + include, *cppflags,
                        str(ROOT / 'tests/executor_instrument_probe.c'), '-o', module], check=True)
        try:
            run(f'CREATE SCHEMA {SCHEMA}; CREATE TABLE {SCHEMA}.items AS SELECT generate_series(1,20000)::int AS id; ANALYZE {SCHEMA}.items;')
            # Test BOTH hook registration orders:
            #   1. pg_yaap loaded first, probe loaded second (probe wraps pg_yaap)
            #   2. probe loaded first, pg_yaap loaded second (pg_yaap chains into prev_ExecutorRun!)
            for order_label, load_sql in (
                ('outer_probe', f"LOAD '{LIBRARY}'; LOAD '{module}';"),
                ('prev_ExecutorRun_chained', f"LOAD '{module}'; LOAD '{LIBRARY}';"),
            ):
                q = (f"{load_sql} SET pg_yaap.enabled=on; SET pg_yaap.routing_mode='force'; "
                     f"EXPLAIN (COSTS OFF) SELECT id FROM {SCHEMA}.items; "
                     f"SELECT id FROM {SCHEMA}.items /* yaap_instrument_probe */;")
                result = run(q)
                if 'YAAP optimizer' not in result.stdout:
                    raise AssertionError(f'[{order_label}] query did not use YAAP: ' + result.stdout[:500])
                match = re.search(r'yaap_instrument_probe elapsed=([0-9.]+) processed=(\d+) total=(\d+) context=(\d+)', result.stderr)
                if not match:
                    raise AssertionError(f'[{order_label}] missing executor probe: ' + result.stderr)
                elapsed, processed, total, context = match.groups()
                if float(elapsed) <= 0 or (processed, total, context) != ('20000', '20000', '1'):
                    raise AssertionError(f'[{order_label}] incorrect executor instrumentation: ' + match.group(0))

            # Verify bounded cursor FETCH count chaining when prev_ExecutorRun != NULL
            cursor_q = (
                f"LOAD '{module}'; LOAD '{LIBRARY}'; "
                f"SET pg_yaap.enabled=on; SET pg_yaap.routing_mode='force'; "
                f"BEGIN; "
                f"DECLARE c CURSOR FOR SELECT id FROM {SCHEMA}.items ORDER BY id /* yaap_instrument_probe */; "
                f"FETCH 125 FROM c; "
                f"FETCH 75 FROM c; "
                f"CLOSE c; COMMIT;"
            )
            c_res = run(cursor_q)
            c_matches = re.findall(r'yaap_instrument_probe elapsed=([0-9.]+) processed=(\d+) total=(\d+) context=(\d+)', c_res.stderr)
            if len(c_matches) != 2:
                raise AssertionError(f'expected 2 cursor FETCH probe notices, got {len(c_matches)}: ' + c_res.stderr)
            if (c_matches[0][1], c_matches[0][2], c_matches[0][3]) != ('125', '125', '1'):
                raise AssertionError('unexpected first cursor FETCH probe: ' + str(c_matches[0]))
            server_version_num = int(run('SHOW server_version_num;').stdout.strip())
            expected_second_total = '200' if server_version_num >= 160000 else '75'
            if (c_matches[1][1], c_matches[1][2], c_matches[1][3]) != ('75', expected_second_total, '1'):
                raise AssertionError('unexpected second cursor FETCH probe: ' + str(c_matches[1]))
            print('PASS: executor timer, row totals, per-query memory context, and prev_ExecutorRun hook chaining')
        finally:
            run(f'DROP SCHEMA IF EXISTS {SCHEMA} CASCADE')

if __name__ == '__main__':
    main()
