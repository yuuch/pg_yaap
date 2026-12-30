#!/usr/bin/env python3
"""Check parallel worker scans use the QueryDesc snapshot, not a newer active snapshot."""
import os
from pathlib import Path
import re
import selectors
import shlex
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PSQL = os.environ.get('PSQL', 'psql')
PG_CONFIG = os.environ.get('PG_CONFIG', 'pg_config')
LIBRARY = os.environ['YAAP_LIBRARY']
SCHEMA = f'yaap_snapshot_test_{os.getpid()}'
BASE = [PSQL, '-X', '-qAt', '-v', 'ON_ERROR_STOP=1']

def sql(statement):
    return subprocess.run(BASE, input=statement, text=True, capture_output=True, check=True).stdout.strip()

def detect_dlsuffix(include_dir):
    pg_config_h = Path(include_dir) / 'pg_config.h'
    if pg_config_h.is_file():
        m = re.search(r'^#define\s+DLSUFFIX\s+"([^"]+)"',
                      pg_config_h.read_text(encoding='utf-8', errors='replace'),
                      re.MULTILINE)
        if m:
            return m.group(1)
    return '.dylib' if sys.platform == 'darwin' else '.so'

def compile_helper(output, include):
    cppflags = shlex.split(subprocess.check_output([PG_CONFIG, '--cppflags'], text=True).strip())
    cc = os.environ.get('CC', 'cc')
    flags = ['-bundle', '-undefined', 'dynamic_lookup'] if sys.platform == 'darwin' else ['-shared', '-fPIC']
    subprocess.run([cc, *flags, '-I' + include, *cppflags, '-o', str(output),
                    str(ROOT / 'tests/snapshot_mismatch_helper.c')], check=True)

def main():
    include = subprocess.check_output([PG_CONFIG, '--includedir-server'], text=True).strip()
    with tempfile.TemporaryDirectory(prefix='yaap-snapshot-') as tempdir:
        tmp = Path(tempdir)
        helper = tmp / ('helper' + detect_dlsuffix(include))
        compile_helper(helper, include)
        sql(f"CREATE SCHEMA {SCHEMA}; CREATE TABLE {SCHEMA}.items (id int); "
            f"INSERT INTO {SCHEMA}.items SELECT generate_series(1,10000); "
            f"CREATE FUNCTION {SCHEMA}.run(text, boolean, text, text) RETURNS bigint AS '{helper}', "
            "'yaap_test_snapshot_mismatch' LANGUAGE C VOLATILE PARALLEL UNSAFE;")
        try:
            for enabled in ('off', 'on'):
                for workers in (4, 0):
                    before = int(sql(f'SELECT count(*) FROM {SCHEMA}.items'))
                    ready, resume = tmp / 'ready', tmp / 'resume'
                    os.mkfifo(ready)
                    os.mkfifo(resume)
                    ready_fd = os.open(ready, os.O_RDWR | os.O_NONBLOCK)
                    statement = (f"LOAD '{LIBRARY}'; SET pg_yaap.enabled={enabled}; "
                        "SET client_min_messages=debug1; "
                        f"SET pg_yaap.parallel_max_workers={workers}; "
                        f"SELECT {SCHEMA}.run('SELECT count(*) FROM {SCHEMA}.items', {enabled == 'on'}, '{ready}', '{resume}');")
                    proc = subprocess.Popen(BASE, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                    try:
                        proc.stdin.write(statement)
                        proc.stdin.close()
                        with selectors.DefaultSelector() as selector:
                            selector.register(ready_fd, selectors.EVENT_READ)
                            if not selector.select(timeout=20):
                                raise AssertionError('backend did not acquire its original snapshot')
                            if os.read(ready_fd, 1) != b'x':
                                raise AssertionError('snapshot helper readiness handshake failed')
                        sql(f'INSERT INTO {SCHEMA}.items VALUES (10001)')
                        with open(resume, 'w') as notify:
                            notify.write('x')
                        proc.stdin = None
                        stdout, stderr = proc.communicate(timeout=20)
                        if proc.returncode:
                            raise AssertionError(stderr)
                        actual = int(stdout.strip())
                        if actual != before:
                            raise AssertionError(f'enabled={enabled}, workers={workers}: expected {before}, got {actual}')
                        if enabled == 'on':
                            match = re.search(r'workers requested=\d+ ready=(\d+)', stderr)
                            if not match or int(match.group(1)) < 1:
                                raise AssertionError(f'no parallel worker ran: {stderr}')
                        print(f'PASS enabled={enabled} workers={workers}: {actual}', flush=True)
                    finally:
                        if proc.poll() is None:
                            proc.kill()
                            proc.wait()
                        os.close(ready_fd)
                        ready.unlink()
                        resume.unlink()
        finally:
            sql(f'DROP SCHEMA {SCHEMA} CASCADE')

if __name__ == '__main__':
    main()
