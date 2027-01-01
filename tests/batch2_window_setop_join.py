#!/usr/bin/env python3
"""Regression suite for Batch 2 ClickBench random/ operators and SQL shapes.

Verifies that YAAP plans and executes Window functions, SetOperations
(UNION ALL / UNION / INTERSECT / EXCEPT), DISTINCT, FULL OUTER JOIN, nested
CTEs, empty-input ungrouped aggregates, correlated scalar COUNT subqueries,
empty-FROM scalar subqueries, zero-key residual ANTI joins, DATE_TRUNC('week'),
modulo (%), int-to-varchar cast, and COUNT(DISTINCT CASE ...), matching native
PostgreSQL row-for-row.
"""
import os
import subprocess

PSQL = os.environ.get('PSQL', 'psql')
PGHOST = os.environ.get('PGHOST', '/tmp')
PGPORT = os.environ.get('PGPORT', '55432')
PGUSER = os.environ.get('PGUSER', 'postgres')
PGDATABASE = os.environ.get('PGDATABASE', 'postgres')
YAAP_LIBRARY = os.environ.get('YAAP_LIBRARY', 'pg_yaap')
BASE = [PSQL, '-X', '-U', PGUSER, '-h', PGHOST, '-p', PGPORT, '-d', PGDATABASE, '-v', 'ON_ERROR_STOP=1']
SCHEMA = f'yaap_batch2_reg_{os.getpid()}'


def run_psql(sql, tuples_only=False):
    cmd = list(BASE)
    if tuples_only:
        cmd += ['-AtF', '\t']
    p = subprocess.run(cmd, input=sql, capture_output=True, text=True, timeout=60)
    if p.returncode != 0:
        raise RuntimeError(f'psql failed:\n{p.stderr}\nSQL:\n{sql}')
    return p.stdout


def strip_meta(out):
    return [l for l in out.splitlines() if l not in ('LOAD', 'SET')]


def main():
    t = f'{SCHEMA}.ev'
    try:
        run_psql(f"""
CREATE SCHEMA {SCHEMA};
CREATE TABLE {t} (
    id int NOT NULL,
    grp text NOT NULL,
    uid bigint NOT NULL,
    dt date NOT NULL,
    ts timestamp NOT NULL,
    val int NOT NULL,
    flag smallint NOT NULL
);
INSERT INTO {t} VALUES
    (1, 'a', 101, '2013-07-01', '2013-07-01 01:15:00', 10, 1),
    (2, 'a', 101, '2013-07-02', '2013-07-02 02:30:00', 20, 0),
    (3, 'a', 102, '2013-07-08', '2013-07-08 03:45:00', 20, 1),
    (4, 'b', 102, '2013-07-08', '2013-07-08 12:00:00', 5,  0),
    (5, 'b', 103, '2013-07-10', '2013-07-10 23:10:00', 15, 1),
    (6, 'c', 104, '2013-07-15', '2013-07-15 00:05:00', 30, 0),
    (7, 'c', 105, '2013-07-22', '2013-07-22 14:20:00', 40, 0);
ANALYZE {t};
""")

        cases = [
            ('window-rank-lag-lead-running',
             f"""SELECT id, grp,
                        ROW_NUMBER() OVER (PARTITION BY grp ORDER BY val DESC, id) AS rn,
                        RANK() OVER (PARTITION BY grp ORDER BY val DESC) AS rk,
                        DENSE_RANK() OVER (PARTITION BY grp ORDER BY val DESC) AS drk,
                        LAG(val, 1, -1) OVER (PARTITION BY grp ORDER BY id) AS prev_v,
                        LEAD(val, 1, -1) OVER (PARTITION BY grp ORDER BY id) AS next_v,
                        SUM(val) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS run_sum,
                        MAX(val) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN 1 PRECEDING AND 1 PRECEDING) AS prev_max,
                        ROUND(AVG(val) OVER (ORDER BY id ROWS BETWEEN 2 PRECEDING AND CURRENT ROW), 1) AS avg3
                 FROM {t}
                 ORDER BY id"""),
            ('setop-3way-union-all-with-window',
             f"""SELECT src, grp, c, ROW_NUMBER() OVER (PARTITION BY src ORDER BY c DESC, grp) AS rn
                 FROM (
                     SELECT 'p1' AS src, grp, COUNT(*) AS c FROM {t} WHERE flag = 1 GROUP BY grp
                     UNION ALL
                     SELECT 'p2' AS src, grp, COUNT(*) AS c FROM {t} WHERE flag = 0 GROUP BY grp
                     UNION ALL
                     SELECT 'p3' AS src, grp, COUNT(*) AS c FROM {t} GROUP BY grp
                 ) u
                 ORDER BY src, rn"""),
            ('setop-union-intersect-except',
             f"""WITH s1 AS (SELECT uid FROM {t} WHERE dt <= '2013-07-08' GROUP BY uid),
                      s2 AS (SELECT uid FROM {t} WHERE dt >= '2013-07-08' GROUP BY uid)
                 SELECT (SELECT COUNT(*) FROM (SELECT uid FROM s1 UNION SELECT uid FROM s2) x) AS u_cnt,
                        (SELECT COUNT(*) FROM (SELECT uid FROM s1 INTERSECT SELECT uid FROM s2) x) AS i_cnt,
                        (SELECT COUNT(*) FROM (SELECT uid FROM s1 EXCEPT SELECT uid FROM s2) x) AS e_cnt
                 ORDER BY u_cnt"""),
            ('distinct-and-count-distinct-case',
             f"""WITH firsts AS (SELECT uid, MIN(dt) AS first_day FROM {t} GROUP BY uid),
                      act AS (SELECT DISTINCT uid, dt FROM {t})
                 SELECT f.first_day,
                        COUNT(DISTINCT f.uid) AS u,
                        COUNT(DISTINCT CASE WHEN a.dt = f.first_day + 1 THEN a.uid END) AS d1
                 FROM firsts f JOIN act a ON a.uid = f.uid
                 GROUP BY f.first_day
                 ORDER BY f.first_day"""),
            ('full-outer-join',
             f"""WITH a AS (SELECT grp, COUNT(*) AS c FROM {t} WHERE dt < '2013-07-10' GROUP BY grp),
                      b AS (SELECT grp, COUNT(*) AS c FROM {t} WHERE dt >= '2013-07-10' GROUP BY grp)
                 SELECT CASE WHEN COALESCE(a.c, 0) > 0 THEN a.grp ELSE b.grp END AS g,
                        COALESCE(a.c, 0) AS ca,
                        COALESCE(b.c, 0) AS cb
                 FROM a FULL OUTER JOIN b ON a.grp = b.grp
                 ORDER BY g"""),
            ('correlated-scalar-count-empty-match',
             f"""SELECT o.grp, o.c,
                        (SELECT COUNT(DISTINCT h.uid) FROM {t} h WHERE h.grp = o.grp AND h.flag = 1) AS flagged
                 FROM (SELECT grp, COUNT(*) AS c FROM {t} GROUP BY grp) o
                 ORDER BY o.grp"""),
            ('empty-ungrouped-count',
             f"""SELECT COUNT(*) AS c, COUNT(DISTINCT uid) AS du FROM {t} WHERE val > 9999"""),
            ('zero-key-anti-residual',
             f"""WITH daily AS (SELECT dt, SUM(val) AS s FROM {t} GROUP BY dt)
                 SELECT d.dt, d.s
                 FROM daily d
                 WHERE NOT EXISTS (SELECT 1 FROM daily p WHERE p.dt < d.dt AND p.s >= d.s)
                 ORDER BY d.dt"""),
            ('date-trunc-week-mod-cast-varchar',
             f"""SELECT DATE_TRUNC('week', ts) AS wk,
                        (EXTRACT(HOUR FROM ts) + 25) % 24 AS hr_mod,
                        grp || ' @' || CAST(val AS VARCHAR) AS lbl
                 FROM {t}
                 ORDER BY id"""),
            ('min-date-join-and-filter',
             f"""WITH fs AS (SELECT uid, MIN(dt) AS first_day FROM {t} GROUP BY uid),
                      d AS (SELECT dt, COUNT(*) AS c FROM {t} GROUP BY dt)
                 SELECT d.dt, EXTRACT(DAY FROM fs.first_day) AS fday, d.c
                 FROM d JOIN fs ON fs.first_day = d.dt
                 WHERE fs.first_day <= '2013-07-15'
                 ORDER BY d.dt, fs.uid"""),
        ]

        for name, sql in cases:
            plan = run_psql(f"LOAD '{YAAP_LIBRARY}'; SET pg_yaap.enabled = on; SET pg_yaap.routing_mode = 'force'; SET pg_yaap.numeric_mode = 'bounded'; EXPLAIN (COSTS OFF) {sql};")
            if 'Planner: YAAP optimizer' not in plan:
                raise AssertionError(f'[{name}] did not use YAAP optimizer:\n{plan}')
            yaap_rows = strip_meta(run_psql(f"LOAD '{YAAP_LIBRARY}'; SET pg_yaap.enabled = on; SET pg_yaap.routing_mode = 'force'; SET pg_yaap.numeric_mode = 'bounded'; {sql};", tuples_only=True))
            pg_rows = strip_meta(run_psql(f"{sql};", tuples_only=True))
            if yaap_rows != pg_rows:
                raise AssertionError(f'[{name}] mismatch:\nYAAP: {yaap_rows}\nPG  : {pg_rows}')
            print(f'PASS {name} ({len(yaap_rows)} rows)')

        # Ensure plain SELECT 1 runs on YAAP under force mode (Item 05 DummyScan) and volatile stays on PG cleanly
        sel1_plan = run_psql(f"LOAD '{YAAP_LIBRARY}'; SET pg_yaap.routing_mode = 'force'; EXPLAIN (COSTS OFF) SELECT 1;")
        assert 'Planner: YAAP optimizer' in sel1_plan, sel1_plan
        vol_plan = run_psql(f"LOAD '{YAAP_LIBRARY}'; SET pg_yaap.routing_mode = 'force'; EXPLAIN (COSTS OFF) SELECT random();")
        assert 'Result' in vol_plan and 'YAAP' not in vol_plan, vol_plan
        print('PASS select-1-and-volatile-routing')
        print(f'\nAll {len(cases) + 1} Batch 2 regression checks passed!')
    finally:
        subprocess.run(BASE + ['-c', f'DROP SCHEMA IF EXISTS {SCHEMA} CASCADE;'], capture_output=True)


if __name__ == '__main__':
    main()
