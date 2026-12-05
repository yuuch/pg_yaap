#!/usr/bin/env python3
"""Exercise the global YAAP worker quota on a dedicated PostgreSQL cluster.

Start the test server with max_worker_processes >= 8 and
-c pg_yaap.max_workers=2. The test cancels its own long-running query.
"""
import os
from pathlib import Path
import re
import subprocess
import time

PSQL = os.environ.get('PSQL', 'psql')
LIBRARY = str(Path(os.environ['YAAP_LIBRARY']).resolve()).replace("'", "''")
SCHEMA = f'yaap_quota_{os.getpid()}'
APP = f'yaap_quota_leader_{os.getpid()}'
BASE = [PSQL, '-X', '-qAt', '-v', 'ON_ERROR_STOP=1', '-P', 'pager=off']
SETUP = (f"LOAD '{LIBRARY}'; SET search_path={SCHEMA},public; "
         "SET pg_yaap.parallel_max_workers=2; SET max_parallel_workers=0; "
         "SET pg_yaap.leader_participation=off; SET client_min_messages=log; "
         "SET pg_yaap.trace_execution_path=on; SET statement_timeout='30s'; ")


def run(statement, timeout=40):
    return subprocess.run(BASE, input=statement, text=True, capture_output=True, timeout=timeout)


def checked(statement):
    result = run(statement)
    if result.returncode:
        raise AssertionError(result.stderr)
    return result


def workers():
    return int(checked("SELECT count(*) FROM pg_stat_activity WHERE backend_type = 'YAAP parallel worker';").stdout.strip())


def await_workers(expected, timeout=15):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        count = workers()
        if count == expected:
            return
        time.sleep(.05)
    raise AssertionError(f'expected {expected} YAAP workers, found {count}')


def ready(result):
    match = re.search(r'workers requested=(\d+) ready=(\d+) leader_exec=(\d+)', result.stderr)
    if not match:
        raise AssertionError(f'missing YAAP worker trace: {result.stderr}')
    return int(match.group(2)) - int(match.group(3))


def main():
    setting = checked(f"LOAD '{LIBRARY}'; SHOW pg_yaap.max_workers;").stdout.strip()
    if setting != '2':
        raise AssertionError('test requires a dedicated server started with -c pg_yaap.max_workers=2; got ' + setting)
    if workers() != 0:
        raise AssertionError('test requires no other active YAAP queries')
    checked(f'''CREATE SCHEMA {SCHEMA};
        CREATE TABLE {SCHEMA}.items AS SELECT generate_series(1, 2000)::int id;
        ANALYZE {SCHEMA}.items;
        CREATE FUNCTION {SCHEMA}.slow(int) RETURNS int LANGUAGE plpgsql STABLE PARALLEL SAFE
        AS $$ BEGIN PERFORM pg_sleep(0.03); RETURN $1; END $$;''')
    first = None
    try:
        first = subprocess.Popen(BASE, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL, text=True)
        first.stdin.write(SETUP + f"SET application_name='{APP}'; SELECT sum(slow(id)) FROM items;")
        first.stdin.close()
        await_workers(2)
        query = 'SELECT count(*),sum(id) FROM items;'
        second = checked(SETUP + query)
        if ready(second) != 0 or second.stdout.strip() != '2000|2001000':
            raise AssertionError(f'global quota not enforced or fallback incorrect: {second.stdout} {second.stderr}')
        print('PASS concurrent query obeys YAAP global worker quota', flush=True)
        checked(f"SELECT pg_cancel_backend(pid) FROM pg_stat_activity WHERE application_name='{APP}';")
        first.wait(timeout=20)
        if first.returncode == 0:
            raise AssertionError('cancelled leader unexpectedly succeeded')
        await_workers(0)
        # A fresh query must acquire both slots after abnormal termination.
        third = checked(SETUP + query)
        if ready(third) != 2 or third.stdout.strip() != '2000|2001000':
            raise AssertionError(f'worker slots not reclaimed: {third.stdout} {third.stderr}')
        print('PASS quota reclaimed after cancellation', flush=True)

        first = subprocess.Popen(BASE, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL, text=True)
        first.stdin.write(SETUP + f"SET application_name='{APP}'; SELECT sum(slow(id)) FROM items;")
        first.stdin.close()
        await_workers(2)
        checked(f"SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE application_name='{APP}';")
        first.wait(timeout=20)
        if first.returncode == 0:
            raise AssertionError('terminated leader unexpectedly succeeded')
        await_workers(0)
        fourth = checked(SETUP + query)
        if ready(fourth) != 2 or fourth.stdout.strip() != '2000|2001000':
            raise AssertionError(f'worker slots not reclaimed after leader termination: {fourth.stdout} {fourth.stderr}')
        print('PASS quota reclaimed after leader termination', flush=True)
    finally:
        if first is not None and first.poll() is None:
            run(f"SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE application_name='{APP}';")
            first.wait(timeout=20)
        run(f'DROP SCHEMA IF EXISTS {SCHEMA} CASCADE;')


if __name__ == '__main__':
    main()
