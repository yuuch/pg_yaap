#!/usr/bin/env python3
"""Check PostgreSQL parallel worker diagnostics and message-queue draining."""
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
PSQL = os.environ.get('PSQL', 'psql')
LIBRARY = Path(os.environ.get('YAAP_LIBRARY', ROOT / 'build/pg_yaap.dylib')).resolve()
SCHEMA = f'yaap_worker_messages_{os.getpid()}'
BASE = [PSQL, '-X', '-qAt', '-v', 'ON_ERROR_STOP=1', '-P', 'pager=off']


def run(sql, timeout=30):
    return subprocess.run(BASE, input=sql, text=True, capture_output=True, timeout=timeout)


def checked(sql):
    result = run(sql)
    if result.returncode:
        raise AssertionError(f'psql failed: {result.stderr}')
    return result


def main():
    library = str(LIBRARY).replace("'", "''")
    setup = (f"LOAD '{library}'; SET search_path TO {SCHEMA}, public; "
             "SET pg_yaap.parallel_max_workers=4; SET pg_yaap.leader_participation=off; "
             "SET statement_timeout='15s'; ")
    checked(f'''CREATE SCHEMA {SCHEMA};
        CREATE TABLE {SCHEMA}.items AS SELECT generate_series(1, 1000) AS id;
        ANALYZE {SCHEMA}.items;
        CREATE FUNCTION {SCHEMA}.fail(x int) RETURNS int LANGUAGE plpgsql STABLE PARALLEL SAFE AS
          $$ BEGIN RAISE EXCEPTION USING ERRCODE='22012', MESSAGE='worker error sentinel'; END $$;
        CREATE FUNCTION {SCHEMA}.warn(x int) RETURNS int LANGUAGE plpgsql STABLE PARALLEL SAFE AS
          $$ BEGIN RAISE WARNING 'worker warning sentinel % %', x, repeat('x',100); RETURN x; END $$;''')
    try:
        plan = checked(setup + 'EXPLAIN (COSTS OFF) SELECT sum(fail(id)) FROM items;').stdout
        if 'YAAP optimizer' not in plan:
            raise AssertionError(f'query did not use YAAP: {plan}')
        for _ in range(5):
            result = run('\\set VERBOSITY verbose\n' + setup + 'SELECT sum(fail(id)) FROM items;')
            if result.returncode == 0 or '22012: worker error sentinel' not in result.stderr or 'parallel worker' not in result.stderr:
                raise AssertionError(f'worker error diagnostics lost: {result.stderr}')
        print('PASS: worker SQLSTATE and parallel context', flush=True)
        result = checked(setup + 'SELECT sum(warn(id)) FROM items;')
        count = result.stderr.count('WARNING:  worker warning sentinel')
        if count != 1000 or result.stdout.strip() != '500500':
            raise AssertionError(f'worker warnings lost: {count}, result={result.stdout!r}')
        print('PASS: 1000 worker warnings drained without blocking', flush=True)
    finally:
        run(f'DROP SCHEMA IF EXISTS {SCHEMA} CASCADE;')


if __name__ == '__main__':
    main()
