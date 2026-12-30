#!/usr/bin/env python3
"""Check YAAP host functions in a non-parallel background-worker session.

Requires a running test cluster, a C compiler and PostgreSQL server headers.
Environment: PG_CONFIG, PSQL, YAAP_LIBRARY and standard PG connection variables.
"""
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PG_CONFIG = os.environ.get('PG_CONFIG', 'pg_config')
PSQL = os.environ.get('PSQL', 'psql')
LIBRARY = str(Path(os.environ['YAAP_LIBRARY']).resolve())


def quote(s):
    return "'" + str(s).replace("'", "''") + "'"


def sql(query):
    return subprocess.run([PSQL, '-X', '-qAt', '-v', 'ON_ERROR_STOP=1'], input=query,
                          text=True, capture_output=True, check=True, timeout=60).stdout.strip()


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
    schema = f'yaap_bgworker_test_{os.getpid()}'
    with tempfile.TemporaryDirectory(prefix='yaap-bgworker-') as directory:
        suffix = detect_dlsuffix(include)
        module = str(Path(directory) / ('probe' + suffix))
        command = [os.environ.get('CC', 'cc'), '-I' + include] + cppflags + ['-fPIC']
        command += ['-bundle', '-undefined', 'dynamic_lookup'] if sys.platform == 'darwin' else ['-shared']
        subprocess.run(command + [str(ROOT / 'tests/bgworker_host_probe.c'), '-o', module], check=True)
        try:
            sql(f'''DROP SCHEMA IF EXISTS {schema} CASCADE;
                CREATE SCHEMA {schema};
                CREATE TABLE {schema}.input(v integer);
                INSERT INTO {schema}.input VALUES (42);
                CREATE TABLE {schema}.result(ok boolean);
                CREATE FUNCTION {schema}.host_fn(integer) RETURNS text
                    LANGUAGE plpgsql STABLE PARALLEL SAFE AS $$ BEGIN RETURN 'host:' || $1::text; END $$;
                CREATE FUNCTION {schema}.start(text, text, text) RETURNS void
                    AS {quote(module)}, 'yaap_test_start_bgworker' LANGUAGE C STRICT;''')
            sql(f'SELECT {schema}.start({quote(module)}, {quote(LIBRARY)}, {quote(schema)})')
            actual = sql(f'SELECT count(*) FROM {schema}.result WHERE ok')
            if actual != '1':
                raise AssertionError(f'background worker did not complete YAAP host query: {actual}')
            print('PASS: ordinary background worker executes YAAP host function')
        finally:
            sql(f'DROP SCHEMA IF EXISTS {schema} CASCADE')


if __name__ == '__main__':
    main()
