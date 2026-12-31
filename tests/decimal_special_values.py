#!/usr/bin/env python3
"""NUMERIC special values (-Infinity, Infinity, NaN) in pg_yaap's DECIMAL.

PostgreSQL is the oracle: every query runs with pg_yaap.enabled = off and on
(1 and 4 workers) and must return the same rows, the same NULLs and the same
error.  For the queries pg_yaap is meant to execute, EXPLAIN must show the
YAAP optimizer ("Planner: YAAP optimizer"): a query handed to PostgreSQL would
trivially match.  Queries that are not YAAP's (listed with `any_planner=True`)
only have to match.

Covers, for the 64-bit bank (unconstrained numeric, numeric(10,2), numeric(20,4))
and the 128-bit bank (numeric(38,4), numeric(38,10)):
  - arithmetic with every combination of NaN / Infinity / -Infinity / finite / NULL,
    also across the two banks and with integer constants
  - comparisons, ORDER BY, DISTINCT, GROUP BY and joins (NaN sorts last, equals NaN)
  - casts from float / text and to float / text / int
  - SUM / AVG / MIN / MAX / STDDEV without GROUP BY, with GROUP BY, FILTER, over
    expressions, over aggregate results, HAVING, ORDER BY an aggregate, and as
    window functions
  - table data in different batches, after joins, sorts and subqueries
  - the errors PostgreSQL raises (Infinity / 0, NaN::int)
"""
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PSQL = os.environ.get('PSQL', 'psql')
LIBRARY = Path(os.environ.get('YAAP_LIBRARY', ROOT / 'build/pg_yaap.dylib')).resolve()
PGHOST = os.environ.get('PGHOST', '/tmp')
PGPORT = os.environ.get('PGPORT', '55439')
PGUSER = os.environ.get('PGUSER', 'postgres')
PGDATABASE = os.environ.get('PGDATABASE', 'postgres')
SCHEMA = f'yaap_decimal_special_{os.getpid()}'

BASE = [
    PSQL, '-X', '-U', PGUSER, '-h', PGHOST, '-p', PGPORT, '-d', PGDATABASE,
    '-qAtF', '\t', '-v', 'ON_ERROR_STOP=1', '-P', 'pager=off',
]


def run_sql(sql, timeout=120):
    return subprocess.run(BASE, input=sql, text=True, capture_output=True, timeout=timeout)


def checked_sql(sql):
    res = run_sql(sql)
    if res.returncode != 0:
        raise RuntimeError(f'psql failed:\n{res.stderr}\nSQL:\n{sql}')
    return res.stdout


def prefix(workers, enabled, extra=''):
    load = f"LOAD '{LIBRARY}';\n"
    return (
        load +
        f"SET pg_yaap.enabled = {'on' if enabled else 'off'};\n"
        "SET pg_yaap.routing_mode = 'force';\n"
        "SET pg_yaap.numeric_mode = 'bounded';\n"
        f"SET pg_yaap.parallel_max_workers = {workers};\n"
        "SET pg_yaap.memory_limit = '256MB';\n"
        "SET statement_timeout = '60s';\n"
        f"{extra}"
    )


def yaap_plans(query, workers, extra=''):
    res = checked_sql(prefix(workers, True, extra) + f'EXPLAIN (COSTS OFF) {query}')
    return 'Planner: YAAP optimizer' in res


SPECIALS = ('NaN', 'Infinity', '-Infinity')


def cells_equal(expected, actual):
    """One result value as PostgreSQL printed it and as pg_yaap printed it.

    NULL, NaN and the infinities must be the very same text.  A finite number
    must be the PostgreSQL value up to the scale pg_yaap printed it with:
    pg_yaap keeps fewer decimals of a quotient or an average and truncates
    where PostgreSQL rounds, which is by design and not what this suite is
    about.  Anything further off than one unit of pg_yaap's last printed digit
    is a difference.
    """
    if expected == actual:
        return True
    if expected == '' or actual == '':
        return False
    if expected in SPECIALS or actual in SPECIALS:
        return False
    try:
        e = float(expected)
        a = float(actual)
    except ValueError:
        return False
    frac = actual.split('.')[1] if '.' in actual and 'e' not in actual.lower() else ''
    tol = 10.0 ** (-len(frac)) if frac else 1.0
    return math.isclose(e, a, rel_tol=0.0, abs_tol=1.01 * tol) or math.isclose(e, a, rel_tol=1e-12, abs_tol=0.0)


def rows_differ(expected, actual):
    exp_lines = expected.splitlines()
    act_lines = actual.splitlines()
    diffs = []
    for i in range(max(len(exp_lines), len(act_lines))):
        e = exp_lines[i] if i < len(exp_lines) else '<missing>'
        a = act_lines[i] if i < len(act_lines) else '<missing>'
        e_cells, a_cells = e.split('\t'), a.split('\t')
        same = len(e_cells) == len(a_cells) and all(
            cells_equal(x, y) for x, y in zip(e_cells, a_cells))
        if not same:
            diffs.append(f'  PG  : {e}\n  YAAP: {a}')
        if len(diffs) >= 6:
            break
    return diffs


def first_error_line(stderr):
    for line in stderr.splitlines():
        if line.startswith('ERROR:') or line.startswith('FATAL:'):
            return line.strip()
    return '<no error>'


CHECKS = PASS = 0
FAILURES = []


def report(name, ok, detail=''):
    global PASS
    if ok:
        PASS += 1
        print(f'[PASS] {name}', flush=True)
    else:
        FAILURES.append(name)
        print(f'[FAIL] {name}\n{detail}', flush=True)


def parity(name, query, extra='', any_planner=False):
    """Same rows on pg_yaap and PostgreSQL (rows are in a deterministic order)."""
    global CHECKS
    CHECKS += 1
    try:
        expected = checked_sql(prefix(1, False, extra) + query)
    except RuntimeError as e:
        raise RuntimeError(f'{name}: PostgreSQL itself failed:\n{e}')
    for workers in (1, 4):
        if not any_planner and not yaap_plans(query, workers, extra):
            report(name, False, f'(workers={workers}) was not planned by YAAP\nSQL: {query}')
            return
        res = run_sql(prefix(workers, True, extra) + query)
        if res.returncode != 0:
            report(name, False, f'(workers={workers}) failed: {res.stderr.strip()[:600]}\nSQL: {query}')
            return
        diffs = rows_differ(expected, res.stdout)
        if diffs:
            report(name, False, f'(workers={workers}) rows differ:\n' + '\n'.join(diffs) + f'\nSQL: {query}')
            return
    report(name, True)


def error_parity(name, query, any_planner='auto'):
    """PostgreSQL raises an error: pg_yaap must raise the same one (no result)."""
    global CHECKS
    CHECKS += 1
    pg = run_sql(prefix(1, False) + query)
    if pg.returncode == 0:
        raise RuntimeError(f'{name}: expected PostgreSQL to fail:\n{pg.stdout}\nSQL: {query}')
    pg_err = first_error_line(pg.stderr)
    # PostgreSQL evaluates a query without a table itself.
    if any_planner == 'auto':
        any_planner = not re.search(r'\bfrom\b', query, re.I)
    for workers in (1, 4):
        if not any_planner and not yaap_plans(query, workers):
            report(name, False, f'(workers={workers}) was not planned by YAAP\nSQL: {query}')
            return
        res = run_sql(prefix(workers, True) + query)
        if res.returncode == 0:
            report(name, False, f'(workers={workers}) returned rows instead of an error:\n{res.stdout}\nSQL: {query}')
            return
        err = first_error_line(res.stderr)
        # Known, reported: an error raised in a worker reaches the client as
        # "pg_yaap worker reported failure: worker=.. kind=.. pipeline=..: <error>".
        err = re.sub(r'^ERROR:\s+pg_yaap worker reported failure: [^:]*: ', 'ERROR:  ', err)
        if err != pg_err:
            report(name, False, f'(workers={workers}) error differs:\n  PG  : {pg_err}\n  YAAP: {err}\nSQL: {query}')
            return
    report(name, True)


def finite_or_error(name, query):
    """PostgreSQL returns finite numbers.  pg_yaap must return them (at its own
    scale) or refuse them with an out-of-range error; it must never answer NaN /
    Infinity for a finite input: the three integers next to the limits of a
    DECIMAL bank are the codes of the special values, so a computed number that
    lands there cannot be stored."""
    global CHECKS
    CHECKS += 1
    expected = checked_sql(prefix(1, False) + query)
    if any(c in SPECIALS for c in expected.split()):
        raise RuntimeError(f'{name}: expected finite numbers from PostgreSQL:\n{expected}')
    for workers in (1, 4):
        if not yaap_plans(query, workers):
            report(name, False, f'(workers={workers}) was not planned by YAAP\nSQL: {query}')
            return
        res = run_sql(prefix(workers, True) + query)
        if res.returncode == 0:
            diffs = rows_differ(expected, res.stdout)
            if diffs:
                report(name, False, f'(workers={workers}) rows differ:\n' + '\n'.join(diffs) + f'\nSQL: {query}')
                return
        else:
            err = first_error_line(res.stderr)
            if 'out of range' not in err and 'overflow' not in err:
                report(name, False, f'(workers={workers}) unexpected error: {err}\nSQL: {query}')
                return
    report(name, True)


def yaap_only(name, query, expected, extra=''):
    """pg_yaap does something PostgreSQL does not: it must do exactly that."""
    global CHECKS
    CHECKS += 1
    for workers in (1, 4):
        if not yaap_plans(query, workers, extra):
            report(name, False, f'(workers={workers}) was not planned by YAAP\nSQL: {query}')
            return
        res = run_sql(prefix(workers, True, extra) + query)
        if res.returncode != 0 or res.stdout != expected:
            report(name, False, f'(workers={workers}) expected {expected!r}, got rc={res.returncode} '
                                f'{res.stdout!r} {res.stderr.strip()[:300]!r}\nSQL: {query}')
            return
    report(name, True)


def setup():
    sv = f'{SCHEMA}.sv'
    big = f'{SCHEMA}.big'
    checked_sql(
        "SET pg_yaap.enabled = off;\n"
        f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE;\n"
        f"CREATE SCHEMA {SCHEMA};\n"
        f"CREATE TABLE {sv}(\n"
        "    id int NOT NULL,\n"
        "    g int NOT NULL,\n"
        "    v numeric,\n"                 # 64-bit bank, can hold anything
        "    n10 numeric(10, 2),\n"         # 64-bit bank, NaN only
        "    n20 numeric(20, 4),\n"         # 128-bit bank, NaN only
        "    n38 numeric(38, 4),\n"         # 128-bit bank, NaN only
        "    n38_10 numeric(38, 10),\n"     # 128-bit bank, 10 decimals
        "    i bigint,\n"
        "    f8 float8,\n"
        "    txt text,\n"
        "    ts timestamp,\n"
        "    tz timestamptz,\n"
        "    d date);\n"
        # PostgreSQL refuses Infinity in a NUMERIC(p,s) column: only NaN gets in.
        f"INSERT INTO {sv}(id, g, v, n10, n20, n38, n38_10, i, f8, txt, ts, tz, d) VALUES\n"
        " (1, 1, 'NaN', 'NaN', 'NaN', 'NaN', 'NaN', 1, 'NaN', 'NaN', 'infinity', 'infinity', 'infinity'),\n"
        " (2, 1, 'Infinity', 0, 0, 0, 0, 2, 'Infinity', 'Infinity', '2020-01-01 12:34:56.789012', "
        "'2020-01-01 12:34:56.789012+02', '2020-01-01'),\n"
        " (3, 2, '-Infinity', 0, 0, 0, 0, 3, '-Infinity', '-inf', '-infinity', '-infinity', '-infinity'),\n"
        " (4, 2, 1, 1.00, 1, 1, 1.0000000000, 4, 1, '1.5', '1997-02-10 17:32:01.4', "
        "'1997-02-10 17:32:01.4-05', '1997-02-10'),\n"
        " (5, 3, -2, -2.00, -2, -2, -2.5, 5, -2.5, '-2', '0001-01-03 BC', '0001-01-03 BC', '0001-01-03 BC'),\n"
        " (6, 3, 0, 0.00, 0, 0, 0, 6, 0, '  nan  ', NULL, NULL, NULL),\n"
        " (7, 4, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL),\n"
        " (8, 4, 90071.254, 99999999.99, 1234567890123456.1234, "
        "1234567890123456789012345.6789, -0.0000000001, 8, 15000000000, 'INFINITY', 'infinity', "
        "'infinity', 'infinity'),\n"
        " (9, 5, 0.5, 0.50, -0.0001, -0.0001, 1234567890123456789.1234567891, 9, -0.0, 'iNfInItY', "
        "'2024-02-29 23:59:59.999999', '2024-02-29 23:59:59.999999+00', '2024-02-29');\n"
        # Special values spread over batches: rows 1..N, every 4000th row NaN or an
        # infinity, so a 2048-row batch either has none or exactly one.
        f"ALTER TABLE {sv} ADD COLUMN bt text;\n"
        f"UPDATE {sv} SET bt = '-nan' WHERE id = 1;\n"
        f"UPDATE {sv} SET bt = 'nanx' WHERE id = 2;\n"
        f"UPDATE {sv} SET bt = 'Infinity' WHERE id = 3;\n"
        f"UPDATE {sv} SET bt = '-INF' WHERE id = 4;\n"
        f"CREATE TABLE {big}(id int NOT NULL, g int NOT NULL, v numeric, n38 numeric(38, 4), c varchar(16)) WITH (autovacuum_enabled = false);\n"
        f"INSERT INTO {big}(id, g, v, n38, c)\n"
        "SELECT i,\n"
        "       i % 37,\n"
        "       CASE i % 4000 WHEN 0 THEN 'NaN' WHEN 1000 THEN 'Infinity' WHEN 2000 THEN '-Infinity' "
        "WHEN 3000 THEN NULL ELSE ((i::bigint * 7919) % 1000003 - 500000)::numeric / 100 END,\n"
        "       CASE i % 6000 WHEN 0 THEN 'NaN' ELSE ((i::bigint * 104729) % 1000000007)::numeric / 10000 END,\n"
        "       'c' || (i % 11)\n"
        "FROM generate_series(1, 40000) i;\n"
    )
    return sv, big


def main():
    global CHECKS
    sv, big = setup()
    sv = f'{SCHEMA}.sv'
    s = sv

    # ---------------------------------------------------------------- scalars
    for const in ('NaN', 'Infinity', '-Infinity'):
        parity(f'v op {const} constant',
               f"select id, v + '{const}', v - '{const}', v * '{const}', v / '{const}', v % '{const}' "
               f"from {s} order by id")
    parity('column op column', f"select id, v + v, v - v, v / nullif(v, 0), v % nullif(v, 0), "
                         f"abs(v) * sign(v), v * case when abs(v) < 1000 then v else 1 end from {s} order by id")
    parity('v op 0 / const', f"select id, v + 0, v * 0, v / 2, v % 3, v + 1, v - 1000000 from {s} order by id")
    parity('v op int column', f"select id, v + i, v - i, v * i, v / i, i + v, i - v, i * v from {s} order by id")
    parity('unary', f"select id, -v, abs(v), round(v), round(v, 1), round(v, -1), trunc(v), floor(v), "
                    f"ceil(v), ceiling(v), sign(v) from {s} order by id")
    parity('div / mod functions',
           f"select id, div(v, 2), mod(v, 2), mod(v, 2.0) from {s} order by id", any_planner=True)
    parity('greatest / least',
           f"select id, greatest(v, 1), least(v, 1), greatest(v, 'NaN'), least(v, 'NaN'), "
           f"greatest(v, '-Infinity'), least(v, 'Infinity'), greatest(v, n38), least(n38, v, 0) from {s} order by id",
           any_planner=True)
    parity('constants', "select 'NaN'::numeric + 1, 'Infinity'::numeric * 2, -'Infinity'::numeric, "
                        "abs('-Infinity'::numeric), 'NaN'::numeric = 'NaN', 'Infinity'::numeric / 'NaN', "
                        "1 / 'Infinity'::numeric, 5 % '-Infinity'::numeric, "
                        "'Infinity'::numeric + '-Infinity'::numeric, round('NaN'::numeric, 2)", any_planner=True)
    parity('constants from a table',
           f"select 'NaN'::numeric + 1, 'Infinity'::numeric * 2, -'Infinity'::numeric, abs('-Infinity'::numeric), "
           f"'NaN'::numeric = 'NaN', 'Infinity'::numeric / 'NaN', 1 / 'Infinity'::numeric, "
           f"5 % '-Infinity'::numeric, 'Infinity'::numeric + '-Infinity'::numeric, round('NaN'::numeric, 2), "
           f"'NaN'::numeric + id, 'Infinity'::numeric * (id - 4) from {s} order by id")
    parity('NaN / 0 and NaN % 0', "select 'NaN'::numeric / 0, 'NaN'::numeric % 0, 0 / 'Infinity'::numeric, "
                                  "0 % 'Infinity'::numeric, 'NaN'::numeric / 'NaN'::numeric", any_planner=True)
    parity('NaN / zero column', f"select id, 'NaN'::numeric / id, 'NaN'::numeric % id from {s} where id = 6")
    # A dividend whose scaling by the result scale needs more than 128 bits: by a
    # small divisor column (scale 16, one extra decimal place), by a constant with
    # one decimal, by a large divisor.  The quotient used to be wrong, and the
    # small-divisor case divided by zero once that was fixed.
    dv = f'{SCHEMA}.dv'
    checked_sql(
        "SET pg_yaap.enabled = off;\n"
        f"DROP TABLE IF EXISTS {dv};\n"
        f"CREATE TABLE {dv}(id int, v15 numeric(38, 15), d int, v6 numeric(38, 6), v5 numeric(38, 5), w5 numeric(38, 5));\n"
        f"INSERT INTO {dv} VALUES\n"
        " (1, 40000000000000000000000.000000000000000, 7, 99999999999999999999999999999999.999999, "
        "49000000000000000000000.00001, 3.00000),\n"
        " (2, 99000000000000000000000.000000000000000, 9, -123456789012345678901234567890.123456, "
        "99999999999999999999999.99999, 7000000.00000),\n"
        " (3, 49000000000000000000000.000000000000000, 3, 0.000001, 12345678901234567890123.00001, 7),\n"
        " (4, NULL, NULL, NULL, NULL, NULL),\n"
        " (5, -49000000000000000000000.000000000000000, 3, -2.5, -0.00001, 0.5),\n"
        " (6, 12345.000000000000000, 8, 0, 0, NULL),\n"
        " (7, 0.000000000000001, 1, NULL, NULL, NULL);\n"
    )
    parity('huge dividend / small divisor column', f"select id, v15 / d, v15 % d from {dv} order by id")
    parity('huge dividend / constant with one decimal',
           f"select id, v6 / 7.0, v6 / 3.0, v6 / 9.5, v6 / -2.0, v6 % 7.0 from {dv} order by id")
    parity('huge dividend / large divisor', f"select id, v5 / w5, v5 % w5, w5 / v5, -v5 / w5 from {dv} order by id")
    error_parity('wide Infinity / 0', f"select ('Infinity'::numeric + n38_10) / 0 from {s} where id = 2")

    # ---------------------------------------------------------- both banks
    parity('n10 (numeric(10,2) with NaN)', f"select id, n10, n10 + 1, -n10, abs(n10), n10 * 3, n10 = 'NaN', "
                                           f"n10 > 0 from {s} order by id")
    parity('n20 (128-bit bank with NaN)', f"select id, n20, n20 + 1, -n20, n20 * 2, n20 / 2, n20 = 'NaN', "
                                          f"n20 > 0, n20 % 3 from {s} order by id")
    parity('n38 (128-bit bank with NaN)', f"select id, n38, n38 + 1, -n38, n38 * 2, n38 / 2, n38 = 'NaN', "
                                          f"n38 >= 'Infinity', round(n38, 2) from {s} order by id")
    parity('n38_10 arithmetic', f"select id, n38_10 + 1, n38_10 * 1000, -n38_10, n38_10 = 'NaN', n38_10 % 3.0 "
                                f"from {s} order by id")
    for a, b in (('v', 'n10'), ('v', 'n20'), ('v', 'n38'), ('n10', 'n38'), ('n20', 'n10')):
        b_nz = f'nullif({b}, 0)'
        a_nz = f'nullif({a}, 0)'
        parity(f'{a} with {b}', f"select id, {a} + {b}, {a} - {b}, ({a} % 1000) * 0.000000001 * ({b} % 1000), {a} / {b_nz}, {a} % {b_nz}, "
                                f"{b} / {a_nz}, {b} % {a_nz}, {a} = {b}, {a} < {b}, {a} >= {b}, "
                                f"{a} is distinct from {b} from {s} order by id")
    parity('v = n38 (NaN = NaN)', f"select id, v = n38, v = n20, v = n10 from {s} order by id")
    parity('cast between banks', f"select id, v::numeric(38,10), n38::numeric, n20::numeric(10,2), "
                                 f"v::numeric(20,4), n10::numeric(38,10), v::numeric(10,2)::text "
                                 f"from {s} where id in (1, 4, 5, 6, 9) order by id")

    # -------------------------------------------------------- comparisons
    parity('comparison operators', f"select id, v = 'NaN', v <> 'NaN', v < 'NaN', v <= 'NaN', v > 'NaN', "
                                   f"v >= 'NaN', v = 'Infinity', v = '-Infinity', v > '-Infinity', "
                                   f"v < 'Infinity', v <> 'Infinity' from {s} order by id")
    parity('between / in / distinct from', f"select id, v between 1 and 2, v between '-Infinity' and 'Infinity', "
                                           f"v in (1, 2), v in ('NaN', 'Infinity'), v not in ('NaN'), "
                                           f"v is distinct from 'NaN', v is not distinct from 'NaN' "
                                           f"from {s} order by id")
    parity('filters', f"select id from {s} where v = 'NaN' order by id")
    parity('filter v > 0 (NaN is greater)', f"select id from {s} where v > 0 order by id")
    parity('filter v < 0', f"select id from {s} where v < 0 order by id")
    parity('filter v >= -Infinity (all non-null)', f"select id from {s} where v >= '-Infinity' order by id")
    parity('filter n38 = NaN', f"select id from {s} where n38 = 'NaN'::numeric(38,4) order by id")
    parity('filter n20 > 100', f"select id from {s} where n20 > 100 order by id")
    parity('filter v + 1 = NaN', f"select id from {s} where v + 1 = 'NaN' order by id")
    parity('filter on other scale', f"select id from {s} where v > 0.5 and v * 2 < 1e6 order by id")
    parity('order by v', f"select id from {s} order by v, id")
    parity('order by v desc', f"select id from {s} order by v desc, id")
    parity('order by v nulls first', f"select id from {s} order by v asc nulls first, id")
    parity('order by v limit', f"select id, v from {s} order by v limit 3")
    parity('order by n38 desc', f"select id from {s} order by n38 desc, id")
    parity('distinct', f"select distinct v from {s} order by v")
    parity('distinct on', f"select distinct on (v) id, v from {s} order by v, id")
    parity('group by v', f"select v, count(*), min(id) from {s} group by v order by v")
    parity('group by n38', f"select n38, count(*) from {s} group by n38 order by n38")
    parity('group by v having count > 1', f"select a.v, count(*) from {s} a join {s} b on a.v = b.v "
                                           f"group by a.v order by a.v")

    # ---------------------------------------------------------------- casts
    parity('to text', f"select id, v::text, n10::text, n20::text, n38::text, n38_10::text, (v + 1)::text, "
                      f"(-v)::text, (v * 2)::text from {s} order by id")
    parity('to char / varchar / name',
           f"select id, v::char(3), v::char(9), v::varchar(10), v::bpchar(5), v::varchar(2), v::name, "
           f"v::text::varchar, n38::char(3), n38::varchar(12) from {s} where id in (1, 2, 3) order by id",
           any_planner=True)
    # `numeric || text` (anytextcat) is a known pg_yaap gap independent of special values;
    # finite values print with pg_yaap's scale, so only the special rows are compared.
    parity('concat', f"select id, v::text || 'x', 'v=' || v::text, n38::text || '!' from {s} "
                     f"where id in (1, 2, 3) order by id")
    parity('to float', f"select id, v::float8, v::float4, v::real, n38::float8, n20::float4, (v * 2)::float8, "
                       f"v::float8::text, v::float4::text from {s} order by id")
    parity('to int through text', f"select id, v::text::numeric from {s} order by id")
    error_parity('v::int (NaN row)', f"select v::int from {s}")
    error_parity('v::bigint (NaN row)', f"select v::bigint from {s}")
    error_parity('v::smallint (NaN row)', f"select v::smallint from {s}")
    error_parity('v::int (Infinity row)', f"select v::int from {s} where id in (2, 4)")
    error_parity('n38::bigint (NaN)', f"select n38::bigint from {s} where id in (1, 4)")
    error_parity("constant NaN :: int", "select 'NaN'::numeric::int")
    error_parity("constant -Infinity :: bigint", "select '-Infinity'::numeric::bigint")
    parity('to int, finite rows only', f"select id, v::int, v::bigint, n38::int, round(v)::int from {s} "
                                        f"where id in (4, 5, 6, 9) order by id")
    parity('typmod cast keeps NaN', "select 'NaN'::numeric::numeric(10,2), 'NaN'::numeric(38,10)::text, "
                                    "'nan'::numeric(5,2), 'NaN'::numeric(30,0)::text", any_planner=True)
    parity('typmod cast on column NaN', f"select id, n38::numeric(10,2), v::numeric(20,2)::text from {s} "
                                        f"where id in (1, 4, 9) order by id")
    # Explicit typmod casts reject +/-Infinity with "numeric field overflow" (while keeping NaN).
    error_parity('v::numeric(10,2) rejects Infinity',
                 f"select v::numeric(10,2)::text from {s} where id in (1, 2)")
    error_parity('(v * 1)::numeric(20,4) rejects Infinity',
                 f"select (v * 1)::numeric(20,4)::text from {s} where id in (1, 2)")
    error_parity('v::numeric(10,2) rejects -Infinity',
                 f"select v::numeric(10,2)::text from {s} where id = 3")
    error_parity('f8::numeric(10,2) rejects Infinity',
                 f"select f8::numeric(10,2)::text from {s} where id = 2")
    error_parity('txt::numeric(10,2) rejects -inf',
                 f"select txt::numeric(10,2)::text from {s} where id = 3")
    parity('numeric -> float8 -> numeric', "select 'Infinity'::numeric::float8::numeric::text, "
                                            "'-Infinity'::numeric::float8::numeric::text, "
                                            "'NaN'::numeric::float8::numeric::text", any_planner=True)
    parity('float -> numeric', "select 'NaN'::float8::numeric, 'inf'::float8::numeric, "
                               "'-Infinity'::float8::numeric, 'NaN'::float4::numeric, 1.5::float8::numeric, "
                               "1e10::float8::numeric::text", any_planner=True)
    parity('float column -> numeric', f"select id, f8::numeric, (f8::numeric) + 1, "
                                      f"(f8::numeric) = 'NaN' from {s} order by id")
    parity('float -> numeric in aggregate', f"select sum(f8::numeric), min(f8::numeric), max(f8::numeric), "
                                            f"count(f8::numeric) from {s}")
    parity('text -> numeric', "select 'NaN'::text::numeric, 'inf'::text::numeric, 'INFINITY'::text::numeric, "
                              "'-inf'::text::numeric, '  nan  '::numeric, 'iNfInItY'::text::numeric, "
                              "'+inf'::text::numeric, 'NaN'::char(3)::numeric, "
                              "'Infinity'::varchar(9)::numeric, '1.5'::text::numeric", any_planner=True)
    parity('text column -> numeric', f"select id, txt::numeric, txt::numeric + 1, -(txt::numeric), "
                                     f"txt::numeric = 'NaN' from {s} order by id")
    parity('text column -> numeric, signed', f"select id, bt::numeric, bt::numeric * 2 from {s} where id in (3, 4) order by id")
    parity('text -> numeric in aggregate', f"select sum(txt::numeric), min(txt::numeric), max(txt::numeric), "
                                           f"count(txt::numeric) from {s}")
    error_parity('to_number(NaN)', "select to_number('NaN', '99999999.99')")
    error_parity('bad text -> numeric', "select 'nanx'::text::numeric")
    error_parity('-nan text -> numeric', "select '-nan'::text::numeric")
    error_parity('-nan text column -> numeric', f"select bt::numeric from {s} where id = 1")
    error_parity('nanx text column -> numeric', f"select bt::numeric from {s} where id in (2, 3)")

    # -------------------------------------------------------------- EXTRACT
    parity('extract of infinite timestamp', f"select id, extract(year from ts), extract(epoch from ts)::text, "
                                            f"extract(month from ts), extract(year from tz), extract(year from d) "
                                            f"from {s} order by id")
    parity('1 / extract(year from infinity)',
           f"select a.id, 1 / extract(year from a.ts), extract(year from a.ts) + 1, -extract(year from a.ts), "
           f"extract(year from a.ts) = 'Infinity', extract(year from a.ts) + extract(year from b.ts), "
           f"extract(year from a.ts) * extract(year from b.ts), extract(year from a.ts) = extract(year from b.ts) "
           f"from {s} a join {s} b on a.id = b.id order by id")

    # ----------------------------------------------------------- aggregates
    parity('sum / avg / min / max', f"select sum(v), avg(v), min(v), max(v), count(v), count(*) from {s}")
    parity('sum of other columns', f"select sum(n10), min(n10), max(n10), sum(n20), min(n20), max(n20), "
                                   f"sum(n38), min(n38), max(n38) from {s}")
    parity('avg NaN of other columns', f"select avg(n10), avg(n20), avg(n38), avg(n38_10) from {s}")
    parity('avg finite rows', f"select round(avg(v), 3), round(avg(n10), 3), round(avg(n38), 3) from {s} "
                              f"where id in (4, 5, 6)")
    parity('sum / avg with FILTER', f"select sum(v) filter (where id <> 1), sum(v) filter (where id in (2, 4, 6)), "
                                    f"sum(v) filter (where id in (3, 4, 6)), sum(v) filter (where id in (3, 2)), "
                                    f"sum(v) filter (where id < 0), avg(v) filter (where id in (2, 6)), "
                                    f"avg(v) filter (where id in (3, 6)), avg(v) filter (where id < 0), "
                                    f"sum(v) filter (where v = 'NaN'), sum(v) filter (where v <> 'NaN'), "
                                    f"round(avg(v) filter (where id in (4, 5, 6)), 3), "
                                    f"sum(v) filter (where v > 0) from {s}", any_planner=True)
    parity('min / max of a few rows',
           f"select (select min(v) from {s} where id = 3), (select max(v) from {s} where id = 3), "
           f"(select min(v) from {s} where id = 1), (select max(v) from {s} where id = 1), "
           f"(select min(v) from {s} where id = 2), (select max(v) from {s} where id < 0), "
           f"(select min(v) from {s} where id in (1, 2)), (select max(v) from {s} where id in (1, 3)), "
           f"(select min(n10) from {s} where id = 1), (select max(n20) from {s} where id = 1), "
           f"(select min(n38) from {s} where id in (1, 5))")
    parity('sum / avg over expressions',
           f"select sum(v + 1), sum(v * 0), sum(v * 1), sum(1 - v), sum(-v), sum(abs(v)), sum(v % 3), "
           f"sum(v / 2), max(1 - v), min(v + 1), max(-v), min(abs(v)), max(v * v), min(v * 0), "
           f"avg(v + 1), sum(v * v), sum(nullif(v, 'NaN')), sum(coalesce(v, 5)), "
           f"sum(case when id <> 1 then v end), sum(v) + 1, sum(v) * 2, -sum(v), sum(v) = 'NaN', "
           f"round(avg(case when id in (4, 5, 6) then v end), 3) from {s}")
    parity('sum of a cast', f"select sum(v::numeric), sum(n38::numeric), sum(f8::numeric), "
                            f"sum(txt::numeric), min(f8::numeric), max(txt::numeric) from {s}")
    parity('stddev / variance with a special input', f"select stddev(v), var_pop(v), stddev_pop(v), var_samp(v), "
                                                     f"stddev(n10), stddev(n38) from {s}", any_planner=True)
    parity('stddev of NaN only', f"select stddev(v), var_pop(v) from {s} where id = 1", any_planner=True)
    parity('count', f"select count(v), count(v + 1), count(n38), count(distinct v), count(distinct n38) from {s}")
    parity('group by: sum / avg / min / max',
           f"select g, sum(v), avg(v), min(v), max(v), count(v), count(*) from {s} group by g order by g")
    parity('group by: expressions and HAVING',
           f"select g, sum(v) + 1, sum(v) * 2, -sum(v), sum(v) = 'NaN', sum(v) > 0, sum(v) = 'Infinity', "
           f"sum(v) < 'NaN', min(v) + max(v), round(avg(v), 3), sum(v + 1), sum(v) + sum(n10) "
           f"from {s} group by g order by g")
    parity('HAVING on sum', f"select g from {s} group by g having sum(v) > 0 order by g")
    parity('HAVING sum = NaN', f"select g from {s} group by g having sum(v) = 'NaN' order by g")
    parity('HAVING sum = Infinity', f"select g from {s} group by g having sum(v) = 'Infinity' order by g")
    parity('HAVING min / max', f"select g from {s} group by g having min(v) = '-Infinity' or max(v) = 'NaN' order by g")
    parity('order by aggregate', f"select g, sum(v) from {s} group by g order by 2, 1")
    parity('order by aggregate desc', f"select g, sum(v) from {s} group by g order by 2 desc, 1")
    parity('order by min / max', f"select g, min(v), max(v) from {s} group by g order by max(v), min(v), g")
    parity('order by avg desc nulls last', f"select g, avg(v) from {s} group by g order by 2 desc nulls last, g")
    parity('limit over aggregate order', f"select g, sum(v) from {s} group by g order by 2 desc limit 2")
    parity('group by two columns', f"select g, c, sum(v), min(v), max(v) from {big} group by g, c "
                                   f"having sum(v) <> 'NaN' order by g, c limit 40")
    parity('group by expression of v', f"select v = 'NaN', v > 0, sum(id), min(v) from {s} group by 1, 2 order by 1, 2")
    parity('distinct aggregate: sum(distinct v)', f"select sum(distinct v), sum(distinct n10), "
                                                  f"count(distinct v) from {s}", any_planner=True)
    parity('aggregate of aggregate (subquery)',
           f"select sum(s), max(s), min(s), avg(s) from (select g, sum(v) as s from {s} group by g) t")
    parity('aggregate over union all',
           f"select sum(v), min(v), max(v) from (select v from {s} where id in (1, 2) union all "
           f"select v from {s} where id in (3, 4)) u")
    parity('aggregate over values', f"select sum(x), avg(x), min(x), max(x) from (values ('NaN'::numeric), "
                                    f"('Infinity'::numeric), ('-Infinity'::numeric), (1), (NULL)) t(x)",
           any_planner=True)

    # -------------------------------------------------- window functions
    parity('window sum / avg / min / max over ()',
           f"select id, sum(v) over (), avg(v) over (), min(v) over (), max(v) over (), count(v) over () "
           f"from {s} order by id")
    parity('running sum / avg', f"select id, sum(v) over (order by id rows between unbounded preceding and current row), "
                                f"avg(v) over (order by id rows between unbounded preceding and current row) from {s} order by id")
    parity('running sum 1 preceding', f"select id, sum(v) over (order by id rows between 1 preceding and current row), "
                                      f"sum(v) over (order by id rows between current row and unbounded following) "
                                      f"from {s} order by id")
    parity('running min / max', f"select id, min(v) over (partition by g order by id), max(v) over (partition by g order by id) "
                                f"from {s} order by id")
    parity('partition by sum', f"select id, g, sum(v) over (partition by g), avg(v) over (partition by g) from {s} order by id")
    parity('lag / lead',
           f"select id, lag(v) over (order by id), lead(v) over (order by id), lag(v + 1) over (order by id), "
           f"lag(n38) over (order by id), lag(n10) over (partition by g order by id), "
           f"lead(n38, 2) over (order by id) from {s} order by id")
    parity('first_value / last_value / nth_value',
           f"select id, first_value(v) over (order by id), "
           f"last_value(v) over (order by id rows between unbounded preceding and unbounded following), "
           f"nth_value(v, 2) over (order by id rows between unbounded preceding and unbounded following), "
           f"first_value(n38) over (partition by g order by id), last_value(n20) over (partition by g order by id) "
           f"from {s} order by id")
    parity('lag with a special default', f"select id, lag(v, 2, 'NaN') over (order by id), "
                                          f"lag(v, 1, '-Infinity') over (order by id), lead(v, 1, v) over (order by id) "
                                          f"from {s} order by id", any_planner=True)

    parity('window over expression', f"select id, sum(v + 1) over (order by id), sum(-v) over (), "
                                     f"sum(v) over () + 1, -sum(v) over () from {s} order by id")
    parity('rank over NaN order', f"select id, rank() over (order by v), row_number() over (order by v desc) "
                                  f"from {s} order by id")
    parity('window with filter-free frame on big table',
           f"select g, sum(sum(v)) over (order by g) from {big} group by g order by g limit 12")
    parity('window sum of extract infinity',
           f"select id, sum(extract(year from ts)) over (order by id) from {s} order by id")

    # ------------------------------------------------ joins and subqueries
    parity('join on v = v (NaN matches NaN)', f"select a.id, b.id from {s} a join {s} b on a.v = b.v and a.id <> b.id order by 1, 2")
    parity('left join on v', f"select a.id, b.id from {s} a left join {s} b on a.v = b.v and b.id = 1 order by 1, 2")
    parity('join on NaN key only', f"select a.id, b.id, a.v + b.v, -b.v, b.v * 2, b.v = 'NaN', b.v > 0 "
                                   f"from {s} a join {s} b on a.v = b.v order by 1, 2")
    parity('join then arithmetic on build side',
           f"select a.id, b.id, b.v + 1, b.v * a.v, b.v = 'NaN', b.n38 + 1, b.v = b.n38, -b.v "
           f"from {s} a join {s} b on a.g = b.g order by 1, 2")
    parity('hash join on finite key, decimal payload',
           f"select a.id, b.id, b.v + 1, b.v * 2, b.v = 'NaN', b.v > 0, b.n38 * 3, -b.v from {s} a join {s} b "
           f"on a.id = b.id + 1 order by 1, 2")
    parity('left join unmatched', f"select a.id, b.id, b.v + 1, coalesce(b.v, -1) from {s} a left join {s} b "
                                  f"on a.id = b.id + 1 order by 1, 2")
    parity('join qual across banks: equality',
           f"select a.id, b.id from {s} a join {s} b on a.id = b.id and a.v = b.n38 order by 1, 2")
    parity('join qual across banks: arithmetic',
           f"select a.id, b.id, a.v + b.n38, a.v * b.n20, a.n10 = b.v from {s} a join {s} b "
           f"on a.id = b.id and a.v > b.n38 - 1000 and a.n10 <= b.n38 order by 1, 2")
    parity('join qual with a special constant',
           f"select a.id, b.id from {s} a join {s} b on a.id = b.id and a.v <> 'NaN' and b.n38 <> 'NaN' "
           f"and a.v > '-Infinity' order by 1, 2")
    parity('cross join arithmetic', f"select a.v + b.v, a.v * b.v, a.v = b.v from {s} a, {s} b "
                                    f"where a.id in (1, 2, 3) and b.id in (1, 3, 4) order by 1, 2, 3")
    parity('scalar subquery of sum', f"select id, v, (select sum(v) from {s}), (select max(v) from {s}) "
                                     f"from {s} where id in (2, 3) order by id")
    parity('scalar subquery NaN + 1', f"select id, (select v from {s} where id = 1 limit 1) + 1, "
                                      f"(select v from {s} where id = 2 limit 1) * 2 from {s} where id = 4 order by id")
    parity('IN subquery with NaN', f"select id from {s} where v in (select v from {s} where id in (1, 2)) order by id")
    parity('NOT IN subquery', f"select id from {s} where v not in (select v from {s} where id in (1, 2)) "
                              f"and v is not null order by id")
    parity('comparison with scalar subquery', f"select id from {s} where v > (select avg(v) from {s} where id in (4, 5, 6)) order by id")
    parity('comparison with NaN subquery', f"select id from {s} where v = (select v from {s} where id = 1 limit 1) order by id")
    parity('EXISTS with NaN equality', f"select a.id from {s} a where exists (select 1 from {s} b where b.v = a.v and b.id = 1) order by 1")
    parity('derived table order by limit, then arithmetic',
           f"select s.v + 1, s.v * 2, -s.v, s.v = 'NaN' from (select v from {s} where id in (1, 2, 3, 4) order by v limit 3) s order by 1")
    parity('derived table with sort, then aggregate',
           f"select sum(x), min(x), max(x), sum(x) * 2 from (select v as x from {s} where id <> 7 order by v limit 5) t")
    parity('union all then arithmetic',
           f"select v + 1, v * 2, -v from (select id, v from {s} where id in (1, 2) union all "
           f"select id, v from {s} where id in (3, 4)) u order by 1")
    parity('union (distinct) then arithmetic',
           f"select v + 1 from (select v from {s} where id in (1, 2, 4) union select v from {s} where id in (1, 3, 4)) u order by 1")
    parity('CTE then arithmetic', f"with c as (select id, v from {s} where id in (1, 2, 3)) "
                                  f"select id, v + 1, -v from c order by id")
    parity('CTE used twice', f"with c as (select id, v from {s} where id in (1, 2, 3)) "
                             f"select a.id, b.id, a.v + b.v from c a join c b on a.id < b.id order by 1, 2")
    parity('subquery with limit then join',
           f"select a.id, b.id, a.v + b.v from (select id, v from {s} where id <= 3 order by id limit 3) a "
           f"join {s} b on a.id = b.id + 1 order by 1, 2")
    parity('distinct subquery then sum', f"select sum(v), max(v) from (select distinct v from {s}) d")

    # ------------------------------------------------ CASE / COALESCE / etc.
    parity('case / coalesce / nullif',
           f"select id, case when v = 'NaN' then 'nan' when v > 0 then 'pos' else 'other' end, coalesce(v, -1), "
           f"nullif(v, 'NaN'), coalesce(v + 1, 'NaN'), nullif(v, '-Infinity'), "
           f"case when id > 1 then v else 'NaN'::numeric end + 1, "
           f"case when id % 2 = 0 then v when id % 3 = 0 then 'Infinity'::numeric else n10 end, "
           f"case v when 'NaN' then 1 when 'Infinity' then 2 when '-Infinity' then 3 else 0 end "
           f"from {s} order by id")
    parity('case with wide branches', f"select id, case when id % 2 = 0 then n38 else v end, "
                                      f"case when id % 2 = 0 then v * 1 else n38 end + 1 from {s} order by id")
    parity('greatest / least of columns', f"select id, greatest(v, n10), least(v, n38), greatest(v, n38, -1) "
                                          f"from {s} order by id", any_planner=True)
    parity('coalesce in aggregate', f"select sum(coalesce(v, 0)), sum(coalesce(n38, v)), max(coalesce(v, n10)) from {s}")

    # --------------------------------------------- table data, per batch
    parity('big: sum / avg / min / max', f"select sum(v), avg(v), min(v), max(v), count(v), count(*) from {big}")
    parity('big: sum of wide column', f"select sum(n38), avg(n38), min(n38), max(n38) from {big}")
    parity('big: sum without the special rows', f"select sum(v), min(v), max(v) from {big} where v % 4000 <> 0 and v % 4000 <> 1000 and v % 4000 <> 2000")
    parity('big: arithmetic', f"select id, v + 1, v * 2, v / 4, -v, abs(v), v % 7 from {big} where id % 97 = 1 order by id")
    parity('big: arithmetic on wide column', f"select id, n38 + 1, n38 * 2, -n38, n38 = 'NaN' from {big} where id % 401 = 1 order by id")
    parity('big: filter', f"select count(*) from {big} where v = 'NaN'")
    parity('big: filter v > 0', f"select count(*) from {big} where v > 0")
    parity('big: filter v >= 0 and v <= 1000', f"select count(*), min(id), max(id) from {big} where v >= 0 and v <= 1000")
    parity('big: filter n38 <> NaN', f"select count(*) from {big} where n38 <> 'NaN'")
    parity('big: group by g', f"select g, sum(v), avg(v), min(v), max(v), count(v) from {big} group by g order by g")
    parity('big: group by g, expressions on aggregates', f"select g, sum(v) + 1, -sum(v), sum(v) = 'NaN', "
                                                         f"sum(v) > 0, round(avg(v), 3), min(v) + max(v) "
                                                         f"from {big} group by g order by g")
    parity('big: group by g with HAVING', f"select g from {big} group by g having sum(v) = 'NaN' order by g")
    parity('big: group by c (few groups)', f"select c, sum(v), min(v), max(v), sum(n38) from {big} group by c order by c")
    parity('big: group by two keys, filter', f"select g, c, sum(v), min(v) from {big} where id % 3 = 0 group by g, c order by g, c")
    parity('big: count distinct', f"select count(distinct g), count(distinct v), count(distinct c) from {big}")
    parity('big: distinct g order by sum', f"select distinct g from {big} order by g")
    parity('big: order by v', f"select id, v from {big} order by v, id limit 8")
    parity('big: order by v desc', f"select id, v from {big} order by v desc, id desc limit 8")
    parity('big: top-n of special rows', f"select id, v from {big} where v > 1e6 or v < -1e6 or v = 'NaN' order by v, id limit 10")
    parity('big: self join', f"select count(*), sum(a.v), sum(b.v), sum(a.v + b.v) from {big} a join {big} b on a.id = b.id")
    parity('big: join then arithmetic', f"select a.id, b.v + 1, b.v * 2, -b.v, b.v = 'NaN' from {big} a join {big} b "
                                        f"on a.id = b.id where a.id % 503 = 1 order by 1")
    parity('big: join on g, aggregate', f"select a.g, sum(a.v), sum(b.v), max(b.v) from (select g, v from {big} where id < 600) a "
                                        f"join {big} b on a.g = b.g and b.id < 3000 group by a.g order by 1")
    parity('big: window sum', f"select id, sum(v) over (partition by g order by id), sum(v) over (order by id) "
                              f"from {big} where id < 5000 order by id", extra="SET pg_yaap.memory_limit = '16MB';\n")
    parity('big: sorted output', f"select id, v from {big} order by v, id",
           extra="SET pg_yaap.memory_limit = '16MB';\n")
    parity('big: sorted output with arithmetic', f"select id, v + 1, v * 3, -v from {big} order by v, id",
           extra="SET pg_yaap.memory_limit = '16MB';\n")
    parity('big: sorted output desc', f"select id, v, n38 from {big} order by v desc, n38, id",
           extra="SET pg_yaap.memory_limit = '16MB';\n")
    parity('big: order by aggregate under memory pressure', f"select c, g, sum(v), min(v), max(v) from {big} group by c, g "
                                                            f"order by sum(v), c, g",
           extra="SET pg_yaap.memory_limit = '16MB';\n")
    parity('big: join under memory pressure',
           f"select a.g, sum(a.v), sum(b.v), max(b.v), min(b.n38), count(*) from {big} a join {big} b "
           f"on a.id = b.id where a.id % 3 = 0 group by a.g order by a.g",
           extra="SET pg_yaap.memory_limit = '16MB';\n")
    parity('big: many groups under memory pressure',
           f"select id % 9973 as k, sum(v), min(v), max(v), count(*) from {big} group by 1 order by 1 limit 40",
           extra="SET pg_yaap.memory_limit = '16MB';\n")
    parity('big: distinct v under memory pressure', f"select v, count(*) from {big} group by v order by v limit 7",
           extra="SET pg_yaap.memory_limit = '16MB';\n")

    # --------------------------------------- other entry points and shapes
    # Each query here is planned by pg_yaap too (EXPLAIN is checked).
    parity('IN array of special constants',
           f"select id from {s} where v = any (array['NaN'::numeric, 0, 'Infinity']) order by id")
    parity('INTERSECT', f"select v from {s} where id <= 4 intersect select v from {s} where id >= 2 order by 1")
    parity('EXCEPT', f"select v from {s} where id <= 6 except select v from {s} where id in (2, 4) order by 1")
    parity('host functions with special arguments',
           f"select id, trunc(v, 1), ceil(v), to_char(v, 'FM999990.00'), power(v, 2)::text, sqrt(abs(v))::text, "
           f"log(abs(v) + 1)::text from {s} where id in (2, 3, 4, 6) order by id")
    # scale() reports pg_yaap's own scale for finite values (by design); for specials it is NULL.
    parity('scale of special values', f"select id, scale(v), scale(n38), scale(txt::numeric) from {s} "
                                      f"where id in (1, 2, 3) order by id")
    parity('width_bucket of infinities', f"select id, width_bucket(v, -10, 10, 5) from {s} where id in (2, 3, 4)")
    # CREATE TABLE AS SELECT is planned by pg_yaap: the stored values must be
    # PostgreSQL's, for 1 and 4 workers.
    ctas = f'{SCHEMA}.ctas'
    ctas_select = f"select id, v + 1 as x, -v as y, v = 'NaN' as isnan, n38 * 2 as w, avg(v) over () as a from {s}"
    expected_stored = checked_sql(prefix(1, False) + ctas_select + ' order by id;\n')
    CHECKS += 1
    ok = True
    for workers in (1, 4):
        checked_sql(f"SET pg_yaap.enabled = off;\nDROP TABLE IF EXISTS {ctas};\n")
        checked_sql(prefix(workers, True) + f'create table {ctas} as {ctas_select};\n')
        stored = checked_sql(prefix(1, False) + f'select id, x, y, isnan, w, a from {ctas} order by id;\n')
        diffs = rows_differ(expected_stored, stored)
        if diffs:
            ok = False
            report('create table as select with specials', False, f'(workers={workers}) stored rows differ:\n' + '\n'.join(diffs))
            break
    if ok:
        report('create table as select with specials', True)
    # PostgreSQL plans these (prepared statement, INSERT .. SELECT, partitioned
    # tables, RANGE frames are not pg_yaap's); the rows must match anyway.
    parity('prepared statement with a special parameter',
           f"prepare ps(numeric) as select id, v + $1, v = $1, -($1 * 2) from {s} order by id; "
           f"execute ps('NaN'); execute ps('-Infinity'); deallocate ps;", any_planner=True)
    parity('insert ... select with specials',
           f"drop table if exists {ctas}; create table {ctas} as {ctas_select} where false; "
           f"insert into {ctas} "
           f"select id + 100, v * 2, abs(v), v > 0, n38, null from {s} where id in (1, 2, 3); "
           f"select id, x, y, isnan, w from {ctas} order by id", any_planner=True)
    parity('range frame ordered by a numeric column',
           f"select id, sum(id) over (order by v range between 1 preceding and current row) from {s} order by id",
           any_planner=True)
    sp = f'{SCHEMA}.svp'
    checked_sql(
        "SET pg_yaap.enabled = off;\n"
        f"DROP TABLE IF EXISTS {sp} CASCADE;\n"
        f"CREATE TABLE {sp}(id int primary key, v numeric) PARTITION BY RANGE (id);\n"
        f"CREATE TABLE {sp}1 PARTITION OF {sp} FOR VALUES FROM (1) TO (5);\n"
        f"CREATE TABLE {sp}2 PARTITION OF {sp} FOR VALUES FROM (5) TO (10);\n"
        f"INSERT INTO {sp} SELECT id, v FROM {sv};\n"
    )
    parity('partitioned table: arithmetic', f"select id, v + 1, -v, v = 'NaN', v > 0 from {sp} order by id",
           any_planner=True)
    parity('partitioned table: aggregates', f"select sum(v), min(v), max(v) from {sp}", any_planner=True)
    parity('partitioned table: one partition', f"select id, v * 2 from {sp} where id >= 3 order by id",
           any_planner=True)

    # The result of CASE / NULLIF / COALESCE as an operand of a later expression
    # in the same select list, and again as a plain output (the vector property
    # has to travel with every copy; a lost promise turned NaN into a number).
    parity('CASE / NULLIF result reused by later expressions',
           f"select id, nullif(n20 * 0, 0), 1 % nullif(n20 * 0, 0), nullif(n20 * 0, 0) + 1, -nullif(n20 * 0, 0), "
           f"abs(nullif(n20 * 0, 0)), nullif(n20 * 0, 0) = 'NaN', 1 % (case when n20 = 0 then null else n20 end), "
           f"case when id > 2 then n20 else n38 end * 2 from {s} order by id")
    parity('COALESCE / NULLIF on the 64-bit bank, reused',
           f"select id, nullif(v, 0), 1 % nullif(v, 0), coalesce(nullif(v, 0), -1), coalesce(n10, v) * 2, "
           f"-coalesce(n10, v), sign(nullif(v, 0)) from {s} order by id")
    parity('CASE branches of both banks',
           f"select id, case when id % 2 = 0 then n38 else v end + 1, -case when id % 2 = 0 then v else n38 end, "
           f"(case when id % 2 = 0 then n38 else v end) = 'NaN' from {s} order by id")

    # ------------------------------------------------- seeded random expressions
    # Every combination is hard to enumerate by hand: a few hundred random
    # arithmetic / comparison / rounding expressions over the special values,
    # finite values of both banks and several scales, NULL included.
    #
    # The generator stays inside what pg_yaap can represent, so that only the
    # special-value logic is tested: values are moderate (a product of two
    # unconstrained NUMERICs is kept below 10^11, the 64-bit bank holds 9.2e12
    # of them at the result scale), division is only the outermost operation
    # (pg_yaap truncates a quotient at its own scale and a second division or a
    # step function on top would amplify that by-design difference), and
    # divisors are single values.
    fz = f'{SCHEMA}.fz'
    checked_sql(
        "SET pg_yaap.enabled = off;\n"
        f"DROP TABLE IF EXISTS {fz};\n"
        f"CREATE TABLE {fz}(id int, u numeric, t numeric(10,2), w numeric(38,6));\n"
        f"INSERT INTO {fz}(id, u, t, w) VALUES\n"
        " (1, 'NaN', 'NaN', 'NaN'), (2, 'Infinity', 1.50, 0.000001), (3, '-Infinity', -2.25, -12345.6789),\n"
        " (4, 0, 0.00, 0), (5, 1, 99999999.99, 99999999999.999999), (6, -2.5, NULL, NULL), (7, NULL, 7.75, 2.5),\n"
        " (8, 12345.678, -0.01, -99999999999.999999), (9, -0.001, 3.14, 0.000001), (10, 1000000, 12.34, NULL);\n"
    )
    rnd = random.Random(20261205)
    # (expression, bound on the magnitude of a finite value)
    consts = [("'NaN'::numeric", 0), ("'Infinity'::numeric", 0), ("'-Infinity'::numeric", 0), ("0::numeric", 0),
              ("1::numeric", 1), ("(-2.5)::numeric", 3), ("3.14159::numeric", 4), ("1000000::numeric", 1e6),
              ("0.000001::numeric", 1e-6), ("(-7)::numeric", 7), ("2.0::numeric", 2), ("NULL::numeric", 0),
              ("'1e12'::numeric", 1e12), ("123456789.123::numeric(20,3)", 1.25e8), ("0.5::numeric(38,6)", 1),
              ("99999999999.999999::numeric(38,6)", 1e11), ("(-0.000001)::numeric(38,6)", 1e-6),
              ("99999999.99::numeric(10,2)", 1e8), ("(-99999999.99)::numeric(10,2)", 1e8), ("12345.678::numeric(10,2)", 1.25e4)]
    cols = [("u", 1e6), ("t", 1e8), ("w", 1e11)]
    atoms = cols + consts

    def atom():
        return rnd.choice(atoms)

    def expr(depth):
        """A finite-or-special expression without division: (sql, bound)."""
        if depth == 0 or rnd.random() < 0.3:
            return atom()
        kind = rnd.random()
        a = expr(depth - 1)
        if kind < 0.5:
            op = rnd.choice(['+', '-', '*', '%'])
            b = expr(depth - 1)
            if op == '*':
                # only products the 64-bit bank can hold at the result scale
                if a[1] * b[1] > 1e11:
                    op = rnd.choice(['+', '-'])
                return (f"({a[0]} {op} {b[0]})", max(a[1], b[1]) * (1 if op != '*' else 1))
            if op == '%':
                # a divisor that is a single value (NULL when it is zero)
                d = atom()
                return (f"({a[0]} % nullif({d[0]}, 0))", max(a[1], d[1]))
            return (f"({a[0]} {op} {b[0]})", max(a[1], b[1]) * 2)
        if kind < 0.65:
            return (f"(-{a[0]})", a[1])
        if kind < 0.75:
            return (f"(abs({a[0]}))", a[1])
        if kind < 0.85:
            return (f"(round({a[0]}, {rnd.choice([0, 1, 2, 4])}))", a[1] + 1)
        if kind < 0.92:
            return (f"({rnd.choice(['trunc', 'floor', 'ceil', 'ceiling'])}({a[0]}))", a[1] + 1)
        return (f"sign({a[0]})", 1)

    def top():
        """One select-list expression; division only here, by a single value."""
        a = expr(rnd.choice([1, 2, 2, 3]))
        if rnd.random() < 0.35:
            d = atom()
            return f"({a[0]} / nullif({d[0]}, 0))"
        return a[0]

    def cmp_expr():
        a, b = atom(), atom()
        op = rnd.choice(['=', '<>', '<', '<=', '>', '>=', 'is distinct from', 'is not distinct from'])
        return f"({a[0]} {op} {b[0]})"

    for seed in range(6):
        exprs = [top() for _ in range(10)] + [cmp_expr() for _ in range(4)]
        sql = f"select id, {', '.join(exprs)} from {fz} order by id"
        parity(f'random expressions #{seed + 1}', sql)

    # ------------------------------------------ found while reviewing this work
    # The first four were wrong results before the fix (the first three on
    # unmodified main as well); the last ones are numbers whose integer code is
    # that of a special value.
    fd = f'{SCHEMA}.found'
    checked_sql(
        f"SET pg_yaap.enabled = off;\nDROP TABLE IF EXISTS {fd};\n"
        f"CREATE TABLE {fd} (id int primary key, u numeric(10,2), d date, ts timestamp, tsz timestamptz, "
        f"w numeric(38,0), w2 numeric(38,0), wide numeric);\n"
        f"INSERT INTO {fd} VALUES\n"
        f" (1, 1.25, date '2020-01-02', timestamp '2020-01-01 12:00:00', timestamptz '2020-01-01 12:00:00+00', "
        f"99999999999999999999999999999999999999, 70141183460469231731687303715884105727, 4611686018427387.903),\n"
        f" (2, -2.50, date '2020-01-31', timestamp '2020-01-02 12:00:00', timestamptz '2020-01-02 12:00:00+00', "
        f"9223372036854775806, 1, 4611686018427387.902),\n"
        f" (3, NULL, date '2020-02-29', timestamp '2020-01-03 00:00:00', timestamptz '2020-01-03 00:00:00+00', "
        f"50000000000000000000000000000000000000, 70000000000000000000000000000000000000, 1.5);\n")
    # A native unary DECIMAL function of a constant used to read the unfillled
    # rows of the constant's slot when it ran inside a CASE mask (0.0 / 0.000).
    parity('constant DECIMAL unary function inside CASE / COALESCE / NULLIF',
           f"select id, abs(-3.1::numeric), coalesce(abs(-3.1::numeric), u), nullif(round(3.14159::numeric, 1), 0), "
           f"case when 1 = 2 then null else round(3.14159::numeric, 1) end, "
           f"case when id = 4 then round(3.14159::numeric, 1) else u end, "
           f"case when id = 1 then ceil(3.1::numeric) else u end, "
           f"-3.1::numeric, coalesce(-3.1::numeric, u), coalesce(abs(null::numeric), u), floor(2.7::numeric), "
           f"case when id = 4 then -3.1::numeric end, round(2.5::numeric, 0) from {fd} order by id")
    # A constant date +/- interval whose result is midnight was folded to a date
    # and then read as microseconds (2000-01-01 00:00:00.007307).
    parity('constant date + interval', f"select id, date '2020-01-02' + interval '1 day', "
           f"date '2020-01-31' + interval '1 month', interval '2 days' + date '2020-01-02', "
           f"date '2020-01-02' - interval '1 day', coalesce(date '2020-01-02' + interval '25 hours', ts), "
           f"case when id = 1 then date '2020-01-02' + interval '1 day' else ts end, "
           f"(date '2020-01-02' + interval '1 day')::date, date '2020-02-28' + interval '2 days' from {fd} order by id")
    parity('filter with a constant date + interval', f"select id from {fd} where ts >= date '2020-01-02' + interval '1 day' order by id")
    parity('filter on timestamptz with a constant date + interval', f"select id from {fd} where tsz >= date '2020-01-02' + interval '1 day' order by id")
    # INT64_MIN / INT64_MAX are not special codes: they keep their value (the
    # three values below INT64_MAX are the codes, see the next checks).
    parity('extreme int64 values keep their value', f"select 9223372036854775807::numeric(38,0), -9223372036854775808::numeric(38,0), "
           f"abs(9223372036854775807::numeric(38,0)), 9223372036854775804::numeric(38,0) + 3, -9223372036854775804::numeric(38,0) "
           f"from {fd} where id = 1")
    finite_or_error('64-bit bank: column sum lands on the NaN code', f"select wide + wide from {fd} where id = 1")
    finite_or_error('64-bit bank: column product lands on a special code', f"select wide * 2 from {fd} where id = 1")
    finite_or_error('64-bit bank: neighbours keep their value', f"select wide + wide, wide * 2, -wide, abs(wide) from {fd} where id = 2")
    finite_or_error('64-bit bank: constant product lands on the NaN code',
                    f"select 4611686018427387903::numeric * 2 from {fd} where id = 1")
    finite_or_error('64-bit bank: bigint cast onto the Infinity code',
                    f"select 9223372036854775805::bigint::numeric from {fd} where id = 1")
    finite_or_error('64-bit bank: bigint cast onto the NaN code',
                    f"select 9223372036854775806::numeric(38,0), -9223372036854775807::numeric(38,0) from {fd} where id = 1")
    finite_or_error('64-bit bank: text onto the NaN code',
                    f"select '9223372036854775806'::text::numeric(38,0) + 0::numeric(38,0) from {fd} where id = 1")
    finite_or_error('128-bit bank: sum of two 38-digit values lands on the Infinity code', f"select w + w2 from {fd} where id = 1")
    finite_or_error('128-bit bank: product beyond the bank', f"select w * 2 from {fd} where id = 1")
    finite_or_error('128-bit bank: neighbours keep their value', f"select w + w2, w * 2, -w from {fd} where id = 3")
    # Constant NUMERIC expressions exceeding 128-bit capacity fall back cleanly to PG
    # at bind time (Plan A precheck) so PostgreSQL returns the exact finite product.
    parity('128-bit bank: constant product beyond the bank',
           f"select 170141183460469231731687303715884105725::numeric * 2 from {fd} where id = 1",
           any_planner=True)
    finite_or_error('avg of two 38-digit values does not fit the result scale', f"select avg(w) from {fd} where id in (1, 2)")

    # 64-bit DECIMAL finite bounds (INT64_MIN / INT64_MAX excluded from 64-bit bank, promoted cleanly when unconstrained).
    parity('unconstrained INT64_MAX and INT64_MIN numeric constants promote to 128-bit bank',
           f"select min(9223372036854775807::numeric), max(-9223372036854775808::numeric), "
           f"max('-9223372036854775808'::bigint::numeric), min(4611686018427387.903::numeric) from {fd}")
    parity('unconstrained INT64_MAX and INT64_MIN scaled(3) constants compare finite vs +/-Infinity',
           f"select 9223372036854775.807::numeric < 'Infinity'::numeric, (-9223372036854775.808::numeric) > '-Infinity'::numeric from {fd} where id = 1")
    parity('bigint on 64-bit special codes cast to numeric(38,0)',
           f"select 9223372036854775805::bigint::numeric(38,0), 9223372036854775806::bigint::numeric(38,0), "
           f"('-9223372036854775807'::bigint)::numeric(38,0) from {fd} where id = 1")
    finite_or_error('64-bit bank: column sum lands on INT64_MAX and INT64_MIN',
                    f"select wide + wide + 0.001::numeric, -(wide + wide) - 0.002::numeric from {fd} where id = 1")
    finite_or_error('64-bit bank: min/max over expressions landing on INT64_MAX and INT64_MIN',
                    f"select min(wide + wide + 0.001::numeric), max(-(wide + wide) - 0.002::numeric) from {fd} where id = 1")

    # P1-1 regression: DecodeDatumToEvalConst must encode NaN/Infinity/-Infinity
    # returned by constant PG-dispatched scalar functions using DECIMAL_SPECIAL_*
    # sentinels instead of misinterpreting the raw bit pattern as finite 0.
    parity('constant PG-dispatched numeric functions returning NaN/Infinity/-Infinity',
           f"select id, trunc('NaN'::numeric, 1), ceil('Infinity'::numeric), floor('-Infinity'::numeric), "
           f"trim_scale('NaN'::numeric), trim_scale('Infinity'::numeric), trim_scale('-Infinity'::numeric), "
           f"trunc('NaN'::numeric, 1) = 'NaN'::numeric, "
           f"trim_scale('Infinity'::numeric) > 0::numeric, "
           f"trim_scale('-Infinity'::numeric) < 0::numeric, "
           f"case when id = 1 then trim_scale('Infinity'::numeric) else u end, "
           f"coalesce(trim_scale('NaN'::numeric), u) "
           f"from {fd} order by id")

    # Bare NUMERIC admission is deterministic from column type + pg_yaap.numeric_mode
    # without inspecting pg_statistic / ANALYZE samples: bounded mode maps bare
    # NUMERIC to DECIMAL(18, 3) regardless of ANALYZE, while strict mode falls
    # back to PostgreSQL for exact arbitrary-precision evaluation.
    tz = f'{SCHEMA}.bare_dscale20_zeros'
    sig = f'{SCHEMA}.bare_dscale20_sig'
    checked_sql(
        "SET pg_yaap.enabled = off;\n"
        f"CREATE TABLE {tz}(id int NOT NULL, v numeric) WITH (autovacuum_enabled = false);\n"
        f"INSERT INTO {tz} SELECT i, CASE i % 200 WHEN 0 THEN 'NaN' ELSE ((i % 7 - 3)::numeric) / 100 END "
        "FROM generate_series(1, 2000) i;\n"
        f"ANALYZE {tz};\n"
        f"CREATE TABLE {sig}(id int NOT NULL, v numeric) WITH (autovacuum_enabled = false);\n"
        f"INSERT INTO {sig} SELECT i, 0.12345678901234567891::numeric + (i % 5) * 0.00000000000000000001::numeric "
        "FROM generate_series(1, 200) i;\n"
        f"ANALYZE {sig};\n"
    )
    tz_stats_scale = int(checked_sql(
        "SET pg_yaap.enabled = off;\n"
        "SELECT COALESCE(MAX(scale(x)), 0) FROM pg_stats, unnest(most_common_vals::text::numeric[]) x "
        f"WHERE schemaname = '{SCHEMA}' AND tablename = 'bare_dscale20_zeros' AND attname = 'v';"
    ).strip())
    assert tz_stats_scale > 18, f'Expected trailing-zero dscale > 18 in pg_stats, got {tz_stats_scale}'
    parity('analyzed bare numeric with trailing-zero dscale=20 stays on YAAP',
           f"select count(*), min(v), max(v), sum(v) from {tz} where v <> 'NaN'")
    parity('analyzed bare numeric with >18 fractional digits stays on YAAP in bounded mode',
           f"select count(*), min(v), max(v) from {sig}")
    strict_extra = "SET pg_yaap.numeric_mode = 'strict';\n"
    parity('analyzed bare numeric falls back to PG in strict mode',
           f"select count(*), min(v), max(v) from {sig}", extra=strict_extra, any_planner=True)
    CHECKS += 1
    if yaap_plans(f"select count(*), min(v), max(v) from {sig}", 1, extra=strict_extra):
        report('bare numeric rejected by YAAP in strict mode',
               False, 'expected fallback to PostgreSQL under pg_yaap.numeric_mode = strict')
    else:
        report('bare numeric rejected by YAAP in strict mode', True)

    print(f'\nchecks={CHECKS} pass={PASS} fail={len(FAILURES)}')
    if FAILURES:
        print('failed: ' + ', '.join(FAILURES))
    checked_sql(f"SET pg_yaap.enabled = off;\nDROP SCHEMA {SCHEMA} CASCADE;\n")
    return 1 if FAILURES else 0


if __name__ == '__main__':
    sys.exit(main())
