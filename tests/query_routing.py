#!/usr/bin/env python3
"""Integration tests for pure QueryTree structural query routing (pg_yaap.routing_mode).

Verifies:
  1. GUC behavior: default 'auto', 'force', hidden alias 'all', RESET, invalid enum error.
  2. Under 'auto':
     - Zero-user-table queries (table-free SELECT, VALUES, SRF, unreferenced CTE) stay on PG.
     - System catalog & information_schema queries (even with JOIN/GROUP BY/materialized CTE) stay on PG.
     - Single-user-table non-OLAP & point queries (PK IndexScan, flat views, single-ref CTE,
       derived subqueries, bounded ORDER BY with LIMIT + OFFSET <= 1000) stay on PG.
     - Analytical / multi-table / SubLink / recursive or materialized or multi-ref CTE /
       TABLESAMPLE / full-table or >1000-row ORDER BY queries route to pg_yaap.
     - Both EXPLAIN (COSTS OFF) and EXPLAIN (ANALYZE, COSTS OFF) agree on routing, and
       results match native PostgreSQL (pg_yaap.enabled = off) row-for-row.
  3. PREPARE / EXECUTE across plan_cache_mode = auto / force_custom_plan / force_generic_plan,
     PL/pgSQL mixed OLTP + OLAP SPI functions, and runtime switching between 'auto' and 'force'.
"""

import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PSQL = os.environ.get('PSQL', 'psql')
LIBRARY = Path(os.environ.get('YAAP_LIBRARY', ROOT / 'build/pg_yaap.dylib')).resolve()
PGHOST = os.environ.get('PGHOST', '/tmp')
PGPORT = os.environ.get('PGPORT', '55432')
PGUSER = os.environ.get('PGUSER', 'postgres')
PGDATABASE = os.environ.get('PGDATABASE', 'postgres')
SCHEMA = f'yaap_query_routing_{os.getpid()}'

BASE = [
    PSQL, '-X', '-U', PGUSER, '-h', PGHOST, '-p', PGPORT, '-d', PGDATABASE,
    '-qAtF', '\t', '-R', '\x1e', '-P', 'null=<<NULL>>', '-P', 'pager=off',
    '-v', 'ON_ERROR_STOP=1',
]


def quote(val):
    return "'" + str(val).replace("'", "''") + "'"


def run_sql(sql, timeout=30):
    return subprocess.run(BASE, input=sql, text=True, capture_output=True, timeout=timeout)


def checked_sql(sql, timeout=30):
    res = run_sql(sql, timeout=timeout)
    if res.returncode != 0:
        raise RuntimeError(f'psql failed:\n{res.stderr}\nSQL:\n{sql}')
    return res.stdout


def session_prefix(enabled=True, routing_mode=None, workers=2, extra=''):
    lines = [
        f'LOAD {quote(LIBRARY)};',
        f'SET search_path TO {SCHEMA}, public;',
        f"SET pg_yaap.enabled = {'on' if enabled else 'off'};",
        f'SET pg_yaap.parallel_max_workers = {workers};',
        "SET pg_yaap.memory_limit = '128MB';",
        "SET statement_timeout = '20s';",
    ]
    if routing_mode is not None:
        lines.append(f'SET pg_yaap.routing_mode = {quote(routing_mode)};')
    if extra:
        lines.append(extra)
    return '\n'.join(lines) + '\n'


def assert_routing_and_parity(
    name,
    query,
    expect_yaap,
    routing_mode='auto',
    expect_plan_substr=None,
    ordered=True,
    extra_setup='',
):
    pg_out = checked_sql(session_prefix(enabled=False, extra=extra_setup) + query)

    exp_out = checked_sql(
        session_prefix(enabled=True, routing_mode=routing_mode, extra=extra_setup)
        + f'EXPLAIN (COSTS OFF) {query}'
    )
    exp_an_out = checked_sql(
        session_prefix(enabled=True, routing_mode=routing_mode, extra=extra_setup)
        + f'EXPLAIN (ANALYZE, COSTS OFF, TIMING OFF, SUMMARY OFF) {query}'
    )

    explain_used_yaap = 'Planner: YAAP optimizer' in exp_out
    analyze_used_yaap = (
        'Planner: YAAP optimizer' in exp_an_out
        or 'Custom Scan (YaapPlan)' in exp_an_out
    )

    if explain_used_yaap != expect_yaap:
        raise AssertionError(
            f'[{name}] EXPLAIN routing mismatch (expected yaap={expect_yaap}, mode={routing_mode}):\n'
            f'{exp_out}\nSQL: {query}'
        )
    if analyze_used_yaap != expect_yaap:
        raise AssertionError(
            f'[{name}] EXPLAIN ANALYZE routing mismatch (expected yaap={expect_yaap}, mode={routing_mode}):\n'
            f'{exp_an_out}\nSQL: {query}'
        )
    if expect_yaap and 'YAAP Execution Stats' not in exp_an_out:
        raise AssertionError(
            f'[{name}] EXPLAIN ANALYZE missing YAAP Execution Stats:\n{exp_an_out}\nSQL: {query}'
        )
    if expect_plan_substr is not None:
        if expect_plan_substr not in exp_out or expect_plan_substr not in exp_an_out:
            raise AssertionError(
                f'[{name}] expected {expect_plan_substr!r} in EXPLAIN & EXPLAIN ANALYZE:\n'
                f'--- EXPLAIN ---\n{exp_out}\n--- EXPLAIN ANALYZE ---\n{exp_an_out}'
            )

    actual_out = checked_sql(
        session_prefix(enabled=True, routing_mode=routing_mode, extra=extra_setup) + query
    )
    if ordered:
        if actual_out != pg_out:
            raise AssertionError(
                f'[{name}] ordered result mismatch:\n--- PG ---\n{pg_out}\n--- ACTUAL ---\n{actual_out}'
            )
    else:
        pg_rows = sorted(r for r in pg_out.split('\x1e') if r.strip())
        act_rows = sorted(r for r in actual_out.split('\x1e') if r.strip())
        if act_rows != pg_rows:
            raise AssertionError(
                f'[{name}] multiset result mismatch:\n--- PG ---\n{pg_rows[:5]}\n--- ACTUAL ---\n{act_rows[:5]}'
            )

    route_tag = 'YAAP' if expect_yaap else 'PG'
    print(f'[PASS] {name} -> {route_tag}', flush=True)


def setup_schema():
    checked_sql(f"""
DROP SCHEMA IF EXISTS {SCHEMA} CASCADE;
CREATE SCHEMA {SCHEMA};
SET search_path TO {SCHEMA}, public;

CREATE TABLE user_t (
    id int PRIMARY KEY,
    grp int NOT NULL,
    val bigint NOT NULL,
    note text NOT NULL
);
INSERT INTO user_t
SELECT
    i,
    (i % 20) + 1,
    (i * 10)::bigint,
    'note_' || lpad(i::text, 5, '0')
FROM generate_series(1, 4000) AS g(i);
CREATE INDEX user_t_grp_id_idx ON user_t (grp, id DESC);

CREATE TABLE dim_t (
    grp int PRIMARY KEY,
    label text NOT NULL
);
INSERT INTO dim_t
SELECT g, 'group_' || g FROM generate_series(1, 20) AS g;

CREATE VIEW v_flat AS
SELECT id, grp, val, note FROM user_t WHERE val > 0;

CREATE VIEW v_agg AS
SELECT grp, count(*) AS cnt, sum(val) AS sv FROM user_t GROUP BY grp;

CREATE VIEW v_sec_barrier WITH (security_barrier = true) AS
SELECT grp, count(*) AS cnt FROM user_t GROUP BY grp;

CREATE FUNCTION mixed_spi_fn(p_id int, p_grp int, p_lim int DEFAULT 5)
RETURNS bigint
LANGUAGE plpgsql
AS $$
DECLARE
    v_point bigint;
    v_top   bigint;
    v_bump  bigint;
    v_olap  bigint;
BEGIN
    SELECT val INTO v_point FROM user_t WHERE id = p_id;
    SELECT val INTO v_top FROM user_t WHERE grp = p_grp ORDER BY id DESC LIMIT p_lim;
    v_bump := v_point + v_top + 7;
    SELECT sum(val) INTO v_olap FROM user_t WHERE grp = p_grp;
    RETURN v_bump + v_olap;
END;
$$;

ANALYZE user_t;
ANALYZE dim_t;
""")


def teardown_schema():
    run_sql(f'DROP SCHEMA IF EXISTS {SCHEMA} CASCADE;')


def test_guc_options():
    out = checked_sql(
        f"""
LOAD {quote(LIBRARY)};
SHOW pg_yaap.routing_mode;
SET pg_yaap.routing_mode = 'force';
SHOW pg_yaap.routing_mode;
SET pg_yaap.routing_mode = 'all';
SHOW pg_yaap.routing_mode;
RESET pg_yaap.routing_mode;
SHOW pg_yaap.routing_mode;
"""
    )
    vals = [r.strip() for r in out.replace('\x1e', '\n').splitlines() if r.strip()]
    if vals != ['auto', 'force', 'force', 'auto']:
        raise AssertionError(f'Unexpected pg_yaap.routing_mode GUC outputs: {vals}')

    bad = run_sql(f"LOAD {quote(LIBRARY)};\nSET pg_yaap.routing_mode = 'bogus_mode';\n")
    if bad.returncode == 0 or 'pg_yaap.routing_mode' not in bad.stderr:
        raise AssertionError(f'Expected invalid enum value error, got rc={bad.returncode}: {bad.stderr}')
    print('[PASS] guc_default_force_alias_reset_and_validation', flush=True)


def test_auto_bypass_zero_and_catalog_tables():
    # Table-free & non-relation FROM sources
    assert_routing_and_parity('auto_bypass_select_1', 'SELECT 1;', expect_yaap=False)
    assert_routing_and_parity('auto_bypass_select_exprs', "SELECT 1 + 2, upper('ok');", expect_yaap=False)
    assert_routing_and_parity('auto_bypass_table_free_agg', 'SELECT count(*), sum(1);', expect_yaap=False)
    assert_routing_and_parity(
        'auto_bypass_values_only',
        "VALUES (1, 'a'), (2, 'b') ORDER BY 1;",
        expect_yaap=False,
    )
    assert_routing_and_parity(
        'auto_bypass_srf_only',
        'SELECT x FROM generate_series(1, 5) AS g(x) ORDER BY x;',
        expect_yaap=False,
    )
    assert_routing_and_parity(
        'auto_bypass_unreferenced_user_cte',
        'WITH unused AS (SELECT grp, count(*) FROM user_t GROUP BY grp) SELECT 42;',
        expect_yaap=False,
    )
    assert_routing_and_parity(
        'auto_bypass_chained_unreferenced_user_ctes',
        """
        WITH c1 AS (SELECT grp, count(*) FROM user_t GROUP BY grp),
             c2 AS (SELECT * FROM c1)
        SELECT 1;
        """,
        expect_yaap=False,
    )

    # Pure system-catalog & information_schema queries (even with JOIN / GROUP BY / materialized CTE)
    assert_routing_and_parity(
        'auto_bypass_pg_class_simple',
        "SELECT relname::text FROM pg_catalog.pg_class WHERE relname = 'pg_class';",
        expect_yaap=False,
    )
    assert_routing_and_parity(
        'auto_bypass_pg_catalog_join_groupby',
        """
        SELECT n.nspname::text, count(*) > 0
        FROM pg_catalog.pg_class c
        JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace
        WHERE n.nspname = 'pg_catalog'
        GROUP BY n.nspname;
        """,
        expect_yaap=False,
    )
    assert_routing_and_parity(
        'auto_bypass_information_schema_agg',
        "SELECT count(*) > 0 FROM information_schema.tables WHERE table_schema = 'pg_catalog';",
        expect_yaap=False,
    )
    assert_routing_and_parity(
        'auto_bypass_pg_catalog_materialized_cte_join',
        """
        WITH cat AS MATERIALIZED (
            SELECT oid FROM pg_catalog.pg_namespace WHERE nspname = 'pg_catalog'
        )
        SELECT count(*) FROM cat c1 JOIN cat c2 ON c1.oid = c2.oid;
        """,
        expect_yaap=False,
    )


def test_auto_bypass_single_table_point_queries():
    # Primary key lookup must bypass YAAP and pick native PostgreSQL Index Scan!
    assert_routing_and_parity(
        'auto_bypass_pk_point_lookup_index_scan',
        'SELECT id, grp, val, note FROM user_t WHERE id = 42;',
        expect_yaap=False,
        expect_plan_substr='Index Scan',
    )
    assert_routing_and_parity(
        'auto_bypass_secondary_index_topn',
        'SELECT id, val FROM user_t WHERE grp = 7 ORDER BY id DESC LIMIT 10;',
        expect_yaap=False,
        expect_plan_substr='Index Scan',
    )
    assert_routing_and_parity(
        'auto_bypass_single_table_filter_no_order',
        'SELECT id, val * 2, note FROM user_t WHERE id BETWEEN 10 AND 25;',
        expect_yaap=False,
        ordered=False,
    )
    assert_routing_and_parity(
        'auto_bypass_single_table_unordered_limit',
        'SELECT id, val FROM user_t WHERE id = 99 LIMIT 5;',
        expect_yaap=False,
    )
    # Bounded sort threshold boundary: LIMIT + OFFSET <= 1000 (including int2/int8 coercions & OFFSET NULL)
    assert_routing_and_parity(
        'auto_bypass_order_limit_1000',
        'SELECT id, val FROM user_t ORDER BY id ASC LIMIT 1000;',
        expect_yaap=False,
    )
    assert_routing_and_parity(
        'auto_bypass_order_limit_600_offset_400',
        'SELECT id, val FROM user_t ORDER BY id DESC LIMIT 600 OFFSET 400;',
        expect_yaap=False,
    )
    assert_routing_and_parity(
        'auto_bypass_order_limit_coerced_int2_int8',
        'SELECT id, val FROM user_t ORDER BY id ASC LIMIT 500::int2 OFFSET 500::int8;',
        expect_yaap=False,
    )
    assert_routing_and_parity(
        'auto_bypass_order_limit_20_offset_null',
        'SELECT id, val FROM user_t ORDER BY id ASC LIMIT 20 OFFSET NULL;',
        expect_yaap=False,
    )
    # Expanded single-table view (post-rewrite dummy RTE_RELATION for view must not double-count!)
    assert_routing_and_parity(
        'auto_bypass_single_table_flat_view_index_scan',
        'SELECT id, grp, val FROM v_flat WHERE id = 42;',
        expect_yaap=False,
        expect_plan_substr='Index Scan',
    )
    # Single-ref non-materialized CTE, chained single-ref CTEs, & nested single-table subquery
    assert_routing_and_parity(
        'auto_bypass_single_ref_cte_point_lookup',
        'WITH c AS (SELECT id, val FROM user_t WHERE id = 42) SELECT id, val FROM c;',
        expect_yaap=False,
        expect_plan_substr='Index Scan',
    )
    assert_routing_and_parity(
        'auto_bypass_chained_single_ref_ctes_point_lookup',
        """
        WITH c1 AS (SELECT id, val FROM user_t WHERE id = 42),
             c2 AS (SELECT id, val FROM c1)
        SELECT id, val FROM c2;
        """,
        expect_yaap=False,
        expect_plan_substr='Index Scan',
    )
    assert_routing_and_parity(
        'auto_bypass_live_single_ref_cte_with_dead_sibling',
        """
        WITH c1 AS (SELECT id, val FROM user_t WHERE id = 42),
             unused AS (SELECT * FROM c1)
        SELECT id, val FROM c1;
        """,
        expect_yaap=False,
        expect_plan_substr='Index Scan',
    )
    assert_routing_and_parity(
        'auto_bypass_with_recursive_keyword_non_recursive_cte',
        'WITH RECURSIVE c AS (SELECT id, val FROM user_t WHERE id = 42) SELECT id, val FROM c;',
        expect_yaap=False,
        expect_plan_substr='Index Scan',
    )
    assert_routing_and_parity(
        'auto_bypass_with_recursive_unreferenced_cte_point_lookup',
        """
        WITH RECURSIVE unused(n) AS (
            SELECT min(id) FROM user_t
            UNION ALL
            SELECT n + 1 FROM unused WHERE n < 5
        )
        SELECT id, val FROM user_t WHERE id = 42;
        """,
        expect_yaap=False,
        expect_plan_substr='Index Scan',
    )
    assert_routing_and_parity(
        'auto_bypass_nested_single_table_subquery',
        'SELECT id, v2 FROM (SELECT id, val * 2 AS v2 FROM user_t WHERE id = 42) sub;',
        expect_yaap=False,
        expect_plan_substr='Index Scan',
    )


def test_auto_routes_olap_queries_to_yaap():
    # Aggregates / GROUP BY / GROUPING SETS / HAVING / analytical CTE & View
    assert_routing_and_parity(
        'auto_yaap_ungrouped_agg',
        'SELECT count(*), sum(val), min(val), max(val) FROM user_t;',
        expect_yaap=True,
    )
    assert_routing_and_parity(
        'auto_yaap_group_by',
        'SELECT grp, count(*), sum(val) FROM user_t GROUP BY grp ORDER BY grp;',
        expect_yaap=True,
    )
    assert_routing_and_parity(
        'auto_yaap_grouping_sets',
        'SELECT grp, sum(val) FROM user_t GROUP BY GROUPING SETS ((grp), ()) ORDER BY grp NULLS LAST;',
        expect_yaap=True,
    )
    assert_routing_and_parity(
        'auto_yaap_bare_having',
        'SELECT 1 FROM user_t HAVING true;',
        expect_yaap=True,
    )
    assert_routing_and_parity(
        'auto_yaap_single_ref_cte_with_agg',
        'WITH c AS (SELECT grp, sum(val) AS sv FROM user_t GROUP BY grp) SELECT grp, sv FROM c WHERE grp = 5;',
        expect_yaap=True,
    )
    assert_routing_and_parity(
        'auto_yaap_expanded_agg_view',
        'SELECT grp, cnt, sv FROM v_agg WHERE grp <= 5 ORDER BY grp;',
        expect_yaap=True,
    )

    # Window, DISTINCT, DISTINCT ON
    assert_routing_and_parity(
        'auto_yaap_window_func',
        'SELECT id, grp, sum(val) OVER (PARTITION BY grp ORDER BY id) FROM user_t WHERE id <= 30 ORDER BY id;',
        expect_yaap=True,
    )
    assert_routing_and_parity(
        'auto_yaap_distinct',
        'SELECT DISTINCT grp FROM user_t ORDER BY grp;',
        expect_yaap=True,
    )
    assert_routing_and_parity(
        'auto_yaap_distinct_on',
        'SELECT DISTINCT ON (grp) grp, id, val FROM user_t ORDER BY grp, id;',
        expect_yaap=True,
    )

    # Set operations
    assert_routing_and_parity(
        'auto_yaap_union_all',
        'SELECT id FROM user_t WHERE id <= 3 UNION ALL SELECT id FROM user_t WHERE id BETWEEN 2 AND 4 ORDER BY id;',
        expect_yaap=True,
    )
    assert_routing_and_parity(
        'auto_yaap_intersect',
        'SELECT grp FROM user_t WHERE id <= 30 INTERSECT SELECT grp FROM dim_t WHERE grp <= 10 ORDER BY grp;',
        expect_yaap=True,
    )
    assert_routing_and_parity(
        'auto_yaap_user_union_table_free',
        'SELECT id FROM user_t WHERE id <= 2 UNION ALL SELECT 999 ORDER BY 1;',
        expect_yaap=True,
    )

    # Joins (user+user, comma self-join, user+VALUES, user+pg_catalog)
    assert_routing_and_parity(
        'auto_yaap_join_two_user_tables',
        'SELECT u.id, d.label FROM user_t u JOIN dim_t d ON u.grp = d.grp WHERE u.id = 42;',
        expect_yaap=True,
    )
    assert_routing_and_parity(
        'auto_yaap_comma_self_join',
        'SELECT a.id, b.val FROM user_t a, user_t b WHERE a.id = b.id AND a.id = 42;',
        expect_yaap=True,
    )
    assert_routing_and_parity(
        'auto_yaap_user_join_values',
        "SELECT u.id, v.tag FROM user_t u JOIN (VALUES (42, 'hit')) AS v(id, tag) ON u.id = v.id;",
        expect_yaap=True,
    )
    assert_routing_and_parity(
        'auto_yaap_user_join_pg_catalog',
        "SELECT u.id, n.nspname::text FROM user_t u JOIN pg_catalog.pg_namespace n ON n.nspname = 'public' WHERE u.id = 42;",
        expect_yaap=True,
    )

    # SubLinks (EXISTS, IN, table-free outer with user-table scalar subquery)
    assert_routing_and_parity(
        'auto_yaap_exists_sublink',
        'SELECT u.id FROM user_t u WHERE u.id <= 25 AND EXISTS (SELECT 1 FROM dim_t d WHERE d.grp = u.grp AND d.grp <= 3) ORDER BY u.id;',
        expect_yaap=True,
    )
    assert_routing_and_parity(
        'auto_yaap_in_sublink',
        'SELECT id FROM user_t WHERE id <= 25 AND grp IN (SELECT grp FROM dim_t WHERE grp <= 3) ORDER BY id;',
        expect_yaap=True,
    )
    assert_routing_and_parity(
        'auto_yaap_table_free_outer_with_user_sublink',
        'SELECT (SELECT count(*) FROM user_t);',
        expect_yaap=True,
    )

    # CTEs (RECURSIVE, MATERIALIZED, multi-ref) & TABLESAMPLE
    assert_routing_and_parity(
        'auto_yaap_recursive_cte',
        """
        WITH RECURSIVE r(n) AS (
            SELECT min(id) FROM user_t
            UNION ALL
            SELECT n + 1 FROM r WHERE n < 5
        )
        SELECT sum(n) FROM r;
        """,
        expect_yaap=True,
    )
    assert_routing_and_parity(
        'auto_yaap_materialized_cte',
        'WITH m AS MATERIALIZED (SELECT id, val FROM user_t WHERE id <= 10) SELECT id, val FROM m WHERE id = 5;',
        expect_yaap=True,
    )
    assert_routing_and_parity(
        'auto_yaap_multi_ref_cte',
        'WITH c AS (SELECT id, val FROM user_t WHERE id <= 5) SELECT c1.id, c2.val FROM c c1 JOIN c c2 ON c1.id = c2.id ORDER BY c1.id;',
        expect_yaap=True,
    )
    assert_routing_and_parity(
        'auto_yaap_tablesample',
        'SELECT count(*) FROM user_t TABLESAMPLE SYSTEM (50) REPEATABLE (42);',
        expect_yaap=True,
    )

    # Full-table & >1000-row sorts & WITH TIES
    assert_routing_and_parity(
        'auto_yaap_unbounded_order_by',
        'SELECT id, val FROM user_t WHERE id <= 15 ORDER BY val DESC, id ASC;',
        expect_yaap=True,
    )
    assert_routing_and_parity(
        'auto_yaap_order_offset_without_limit',
        'SELECT id, val FROM user_t WHERE id <= 10 ORDER BY id ASC OFFSET 3;',
        expect_yaap=True,
    )
    assert_routing_and_parity(
        'auto_yaap_order_limit_null',
        'SELECT id, val FROM user_t WHERE id <= 10 ORDER BY id ASC LIMIT NULL;',
        expect_yaap=True,
    )
    assert_routing_and_parity(
        'auto_yaap_order_limit_1001',
        'SELECT id, val FROM user_t ORDER BY id ASC LIMIT 1001;',
        expect_yaap=True,
    )
    assert_routing_and_parity(
        'auto_yaap_order_limit_600_offset_401',
        'SELECT id, val FROM user_t ORDER BY id ASC LIMIT 600 OFFSET 401;',
        expect_yaap=True,
    )
    assert_routing_and_parity(
        'auto_yaap_order_fetch_with_ties',
        'SELECT id, grp FROM user_t ORDER BY grp ASC, id ASC FETCH FIRST 5 ROWS WITH TIES;',
        expect_yaap=True,
    )


def test_prepared_spi_and_force_switch():
    # 1. PREPARE / EXECUTE point query stays on PG Index Scan across custom & generic plan cache modes
    for cache_mode in ('auto', 'force_custom_plan', 'force_generic_plan'):
        script = (
            f'SET plan_cache_mode = {cache_mode};\n'
            'PREPARE p_pt(int) AS SELECT id, val, note FROM user_t WHERE id = $1;\n'
            'EXPLAIN (COSTS OFF) EXECUTE p_pt(42);\n'
            + ''.join(f'EXECUTE p_pt({i});\n' for i in range(1, 11))
            + 'EXPLAIN (COSTS OFF) EXECUTE p_pt(77);\n'
            + 'DEALLOCATE p_pt;\n'
        )
        out = checked_sql(session_prefix(enabled=True, routing_mode='auto') + script)
        if 'Planner: YAAP optimizer' in out or 'Index Scan' not in out:
            raise AssertionError(f'Prepared point query failed under {cache_mode}:\n{out}')

    # 2. PREPARE / EXECUTE OLAP query runs on YAAP across custom & generic plan cache modes
    for cache_mode in ('auto', 'force_custom_plan', 'force_generic_plan'):
        prep_olap = (
            f'SET plan_cache_mode = {cache_mode};\n'
            'PREPARE p_olap(int) AS SELECT grp, count(*), sum(val) FROM user_t WHERE grp <= $1 GROUP BY grp ORDER BY grp;\n'
        )
        runs = ''.join(f'EXECUTE p_olap({(i % 5) + 1});\n' for i in range(10))
        exp_out = checked_sql(
            session_prefix(enabled=True, routing_mode='auto')
            + prep_olap
            + 'EXPLAIN (COSTS OFF) EXECUTE p_olap(3);\n'
            + runs
            + 'EXPLAIN (COSTS OFF) EXECUTE p_olap(4);\n'
            + 'DEALLOCATE p_olap;\n'
        )
        if exp_out.count('Planner: YAAP optimizer') != 2:
            raise AssertionError(f'Prepared OLAP query missed YAAP under {cache_mode}:\n{exp_out}')
        pg_runs = checked_sql(session_prefix(enabled=False) + prep_olap + runs + 'DEALLOCATE p_olap;\n')
        yaap_runs = checked_sql(
            session_prefix(enabled=True, routing_mode='auto') + prep_olap + runs + 'DEALLOCATE p_olap;\n'
        )
        if yaap_runs != pg_runs:
            raise AssertionError(f'Prepared OLAP parity mismatch under {cache_mode}')
    print('[PASS] prepared_point_vs_olap_across_plan_cache_modes', flush=True)

    # 2b. Parameterized ORDER BY ... LIMIT $2 OFFSET $3:
    #     - Small pagination bound (<= 1000) stays on PG Index Scan across all 10 runs
    #       in auto (including run 6+ generic probe), force_custom_plan, and force_generic_plan.
    #     - Large bound (> 1000) and NULL bound route to YAAP across all 10 runs in auto & force_custom_plan.
    for cache_mode in ('auto', 'force_custom_plan', 'force_generic_plan'):
        prep_page = (
            f'SET plan_cache_mode = {cache_mode};\n'
            'PREPARE p_page(int, int, int) AS '
            'SELECT id, val FROM user_t WHERE grp = $1 ORDER BY id DESC LIMIT $2 OFFSET $3;\n'
            'EXPLAIN (COSTS OFF) EXECUTE p_page(7, 10, 0);\n'
            + ''.join(f'EXECUTE p_page({(i % 10) + 1}, 10, 0);\n' for i in range(10))
            + 'EXPLAIN (COSTS OFF) EXECUTE p_page(7, 10, 5);\n'
            + 'DEALLOCATE p_page;\n'
        )
        out_page = checked_sql(session_prefix(enabled=True, routing_mode='auto') + prep_page)
        if 'Planner: YAAP optimizer' in out_page or 'Index Scan' not in out_page:
            raise AssertionError(
                f'Parameterized small ORDER BY LIMIT pagination failed under {cache_mode}:\n{out_page}'
            )

    for cache_mode in ('auto', 'force_custom_plan'):
        prep_big = (
            f'SET plan_cache_mode = {cache_mode};\n'
            'PREPARE p_big_sort(int) AS '
            'SELECT id, val FROM user_t ORDER BY val DESC, id ASC LIMIT $1;\n'
            'EXPLAIN (COSTS OFF) EXECUTE p_big_sort(1500);\n'
            + ''.join('EXECUTE p_big_sort(1500);\n' for _ in range(7))
            + 'EXPLAIN (COSTS OFF) EXECUTE p_big_sort(1500);\n'
            + 'EXPLAIN (COSTS OFF) EXECUTE p_big_sort(NULL);\n'
            + 'DEALLOCATE p_big_sort;\n'
        )
        out_big = checked_sql(session_prefix(enabled=True, routing_mode='auto') + prep_big)
        if out_big.count('Planner: YAAP optimizer') != 3:
            raise AssertionError(
                f'Parameterized large/NULL ORDER BY LIMIT missed YAAP under {cache_mode}:\n{out_big}'
            )
    print('[PASS] prepared_parameterized_limit_small_pg_vs_large_yaap', flush=True)

    # 3. PL/pgSQL mixed SPI function (point lookup + parameterized ORDER BY LIMIT + OLAP agg) under 'auto'
    assert_routing_and_parity(
        'auto_plpgsql_mixed_spi_function',
        'SELECT mixed_spi_fn(42, 3, 5);',
        expect_yaap=False,
    )

    # 3b. Verify RTE_VALUES expression walk & PG-only fast-rejects in C (without entering C++ QueryBinder)
    trace_prefix = session_prefix(
        enabled=True,
        routing_mode='auto',
        extra="SET client_min_messages = debug2;",
    )
    res_val_sub = run_sql(
        trace_prefix + 'SELECT * FROM (VALUES ((SELECT count(*) FROM user_t))) AS v(c);'
    )
    if res_val_sub.returncode != 0 or 'zero user tables' in res_val_sub.stderr:
        raise AssertionError(
            f'VALUES subquery misclassified as zero user tables:\n{res_val_sub.stderr}'
        )

    for label, pg_only_q in (
        ('for_update_join', 'SELECT u.id, d.label FROM user_t u JOIN dim_t d ON u.grp = d.grp WHERE u.id = 42 FOR UPDATE;'),
        ('security_barrier_view', 'SELECT grp, cnt FROM v_sec_barrier WHERE grp <= 3 ORDER BY grp;'),
        ('target_srf_agg', 'SELECT grp, generate_series(1, count(*)::int) FROM user_t WHERE id <= 6 GROUP BY grp ORDER BY 1, 2;'),
        ('srf_from_join', 'SELECT u.id, g.x FROM user_t u JOIN generate_series(1, 3) AS g(x) ON u.id = g.x ORDER BY u.id;'),
        (
            'cte_cycle_clause',
            """
            WITH RECURSIVE r(n) AS (
                SELECT 1
                UNION ALL
                SELECT u.id FROM user_t u JOIN r ON u.id = r.n + 1 WHERE u.id <= 3
            ) CYCLE n SET is_cycle USING path
            SELECT count(*) FROM r;
            """,
        ),
    ):
        res_pgo = run_sql(trace_prefix + f'EXPLAIN (COSTS OFF) {pg_only_q}')
        if res_pgo.returncode != 0:
            raise AssertionError(f'PG-only fast-reject {label} failed:\n{res_pgo.stderr}')
        if 'Planner: YAAP optimizer' in res_pgo.stdout:
            raise AssertionError(f'PG-only fast-reject {label} routed to YAAP:\n{res_pgo.stdout}')
        if 'bypassed query with PostgreSQL-only feature' not in res_pgo.stderr:
            raise AssertionError(
                f'PG-only fast-reject {label} did not short-circuit in C walker:\n{res_pgo.stderr}'
            )
    print('[PASS] values_sublink_profile_and_pg_only_fast_rejects', flush=True)

    # 4. Runtime switch to 'force' routes flat & table-free queries to YAAP, and RESET restores 'auto'
    assert_routing_and_parity('force_routes_select_1', 'SELECT 1;', expect_yaap=True, routing_mode='force')
    assert_routing_and_parity(
        'force_routes_pk_point_lookup',
        'SELECT id, grp, val, note FROM user_t WHERE id = 42;',
        expect_yaap=True,
        routing_mode='force',
    )
    assert_routing_and_parity(
        'force_routes_small_order_limit',
        'SELECT id, val FROM user_t WHERE grp = 7 ORDER BY id DESC LIMIT 10;',
        expect_yaap=True,
        routing_mode='force',
    )

    toggle_out = checked_sql(
        session_prefix(enabled=True, routing_mode='force')
        + 'EXPLAIN (COSTS OFF) SELECT id, val FROM user_t WHERE id = 42;\n'
        + 'RESET pg_yaap.routing_mode;\n'
        + 'EXPLAIN (COSTS OFF) SELECT id, val FROM user_t WHERE id = 42;\n'
    )
    if toggle_out.count('Planner: YAAP optimizer') != 1 or 'Index Scan' not in toggle_out:
        raise AssertionError(f'Runtime force -> RESET toggle unexpected output:\n{toggle_out}')
    print('[PASS] runtime_force_to_reset_auto_toggle', flush=True)


def test_admission_review_fixes():
    s1 = f'{SCHEMA}_s1'
    s2 = f'{SCHEMA}_s2'
    checked_sql(f"""
DROP SCHEMA IF EXISTS {s1} CASCADE;
DROP SCHEMA IF EXISTS {s2} CASCADE;
CREATE SCHEMA {s1};
CREATE SCHEMA {s2};

CREATE TABLE {s1}.same_t (id int PRIMARY KEY, grp int NOT NULL, x bigint NOT NULL);
CREATE TABLE {s2}.same_t (id int PRIMARY KEY, grp int NOT NULL, x bigint NOT NULL);
INSERT INTO {s1}.same_t VALUES (1, 1, 10), (2, 1, 20), (3, 2, 30);
INSERT INTO {s2}.same_t VALUES (1, 1, 100), (2, 1, 200), (3, 2, 300);
ANALYZE {s1}.same_t;
ANALYZE {s2}.same_t;

SET search_path TO {SCHEMA}, public;
CREATE FUNCTION host_tag_fn(v text)
RETURNS text
LANGUAGE sql
IMMUTABLE PARALLEL SAFE
AS 'SELECT ''v1:'' || $1';

CREATE TABLE part_t (
    pkey int NOT NULL,
    id int NOT NULL,
    grp int NOT NULL,
    val bigint NOT NULL,
    note text NOT NULL
) PARTITION BY LIST (pkey);
CREATE TABLE part_t_1 PARTITION OF part_t FOR VALUES IN (1);
CREATE TABLE part_t_2 PARTITION OF part_t FOR VALUES IN (2);
CREATE INDEX part_t_grp_id_idx ON part_t (grp, id);
INSERT INTO part_t
SELECT (i % 2) + 1, i, (i % 5) + 1, (i * 3)::bigint, 'p_' || i::text
FROM generate_series(1, 200) AS g(i);
ANALYZE part_t;
""")

    try:
        # 1. Non-default B-tree ordering operator (text_pattern_ops ~<~) must fall back to PG
        for mode in ('auto', 'force'):
            assert_routing_and_parity(
                f'{mode}_fallback_order_by_using_nondefault_op',
                'SELECT id, note FROM user_t WHERE id <= 25 ORDER BY note USING ~<~, id;',
                expect_yaap=False,
                routing_mode=mode,
            )
            assert_routing_and_parity(
                f'{mode}_fallback_window_order_using_nondefault_op',
                'SELECT id, row_number() OVER (PARTITION BY grp ORDER BY note USING ~<~, id) FROM user_t WHERE id <= 30 ORDER BY id;',
                expect_yaap=False,
                routing_mode=mode,
            )
            assert_routing_and_parity(
                f'{mode}_fallback_distinct_on_order_using_nondefault_op',
                'SELECT DISTINCT ON (grp) grp, note FROM user_t WHERE id <= 30 ORDER BY grp, note USING ~<~, id;',
                expect_yaap=False,
                routing_mode=mode,
            )
            assert_routing_and_parity(
                f'{mode}_fallback_agg_order_using_nondefault_op',
                "SELECT grp, string_agg(note, ',' ORDER BY note USING ~<~) FROM user_t WHERE id <= 30 GROUP BY grp ORDER BY grp;",
                expect_yaap=False,
                routing_mode=mode,
            )

        # Explicit default USING < / USING > still runs on YAAP
        assert_routing_and_parity(
            'auto_yaap_explicit_default_using_gt',
            'SELECT id, row_number() OVER (ORDER BY id USING >) FROM user_t WHERE id <= 20 ORDER BY id USING <;',
            expect_yaap=True,
        )

        # 2. Force-mode early BindQuery fast-reject on hasTargetSRFs
        force_trace = session_prefix(
            enabled=True,
            routing_mode='force',
            extra="SET client_min_messages = debug2;",
        )
        for label, srf_q in (
            ('force_target_srf_top', 'SELECT id, generate_series(1, 2) FROM user_t WHERE id <= 4 ORDER BY 1, 2;'),
            ('force_target_srf_subq_unprojected', 'SELECT id FROM (SELECT id, generate_series(1, 2) AS g FROM user_t WHERE id <= 4) sub ORDER BY 1;'),
            ('force_target_srf_order_junk', 'SELECT id FROM user_t WHERE id <= 4 ORDER BY generate_series(1, 2), id;'),
        ):
            assert_routing_and_parity(label, srf_q, expect_yaap=False, routing_mode='force')
            tr = run_sql(force_trace + f'EXPLAIN (COSTS OFF) {srf_q}')
            if tr.returncode != 0 or 'target-list set-returning function' not in tr.stderr:
                raise AssertionError(f'[{label}] expected BindQuery hasTargetSRFs fast-reject:\n{tr.stderr}')

        # 3. Cross-schema same-named unaliased tables must not collide in ExpressionSemanticKey
        assert_routing_and_parity(
            'cross_schema_same_table_name_agg_no_collision',
            f"""
            SELECT sum({s1}.same_t.x), sum({s2}.same_t.x)
            FROM {s1}.same_t JOIN {s2}.same_t ON {s1}.same_t.id = {s2}.same_t.id;
            """,
            expect_yaap=True,
        )
        assert_routing_and_parity(
            'cross_schema_same_table_name_groupby_no_collision',
            f"""
            SELECT {s1}.same_t.grp, {s2}.same_t.grp, sum({s1}.same_t.x), sum({s2}.same_t.x)
            FROM {s1}.same_t JOIN {s2}.same_t ON {s1}.same_t.id = {s2}.same_t.id
            GROUP BY {s1}.same_t.grp, {s2}.same_t.grp
            ORDER BY 1, 2;
            """,
            expect_yaap=True,
        )
        assert_routing_and_parity(
            'cross_schema_same_table_name_window_no_collision',
            f"""
            SELECT
                {s1}.same_t.id,
                sum({s1}.same_t.x) OVER (ORDER BY {s1}.same_t.id),
                sum({s2}.same_t.x) OVER (ORDER BY {s1}.same_t.id)
            FROM {s1}.same_t JOIN {s2}.same_t ON {s1}.same_t.id = {s2}.same_t.id
            ORDER BY 1;
            """,
            expect_yaap=True,
        )

        # 4. Runtime-compiled partitioned plan + indexed access_path + pre_projections + host UDF invalidation
        prep_sql = """
SET plan_cache_mode = force_generic_plan;
PREPARE p_part_win(int, int) AS
SELECT
    id,
    lag(host_tag_fn(note), 1, 'init') OVER (PARTITION BY grp + 0 ORDER BY id + 0),
    sum(val + 1) FILTER (WHERE val > 10) OVER (PARTITION BY grp + 0 ORDER BY id + 0)
FROM part_t
WHERE pkey = $1 AND grp = $2
ORDER BY id;
"""
        exp_part = checked_sql(
            session_prefix(enabled=True, routing_mode='auto')
            + prep_sql
            + 'EXPLAIN (COSTS OFF) EXECUTE p_part_win(1, 2);\nDEALLOCATE p_part_win;\n'
        )
        if 'Planner: YAAP optimizer' not in exp_part:
            raise AssertionError(f'Expected partitioned generic window query on YAAP:\n{exp_part}')

        inval_script = (
            prep_sql
            + 'EXECUTE p_part_win(1, 2);\n'
            + "CREATE OR REPLACE FUNCTION host_tag_fn(v text) RETURNS text LANGUAGE sql IMMUTABLE PARALLEL SAFE AS 'SELECT ''v2:'' || $1';\n"
            + 'EXECUTE p_part_win(1, 2);\n'
            + 'DEALLOCATE p_part_win;\n'
        )
        yaap_inval = checked_sql(session_prefix(enabled=True, routing_mode='auto') + inval_script)
        checked_sql(
            f"SET search_path TO {SCHEMA}, public;\n"
            "CREATE OR REPLACE FUNCTION host_tag_fn(v text) RETURNS text LANGUAGE sql IMMUTABLE PARALLEL SAFE AS 'SELECT ''v1:'' || $1';\n"
        )
        pg_inval = checked_sql(session_prefix(enabled=False) + inval_script)
        if yaap_inval != pg_inval or 'v2:' not in yaap_inval:
            raise AssertionError(
                f'Partitioned pre_projection host UDF invalidation mismatch:\n--- PG ---\n{pg_inval}\n--- YAAP ---\n{yaap_inval}'
            )
        print('[PASS] admission_review_fixes_ordering_srf_semantic_key_and_pre_proj', flush=True)

        # 5. Selective indexed OLTP 2-table join (large driving table >= 1000 pages + small unique-indexed lookup table)
        checked_sql(f"""
        SET search_path TO {SCHEMA}, public;
        CREATE TABLE oltp_big (
            id int PRIMARY KEY,
            dim_id int NOT NULL,
            pad text NOT NULL
        );
        INSERT INTO oltp_big
        SELECT g, (g % 20) + 1, repeat('x', 220)
        FROM generate_series(1, 36000) AS g;
        ANALYZE oltp_big;
        """)
        assert_routing_and_parity(
            'auto_bypass_selective_indexed_oltp_2table_join',
            'SELECT b.id, d.label FROM oltp_big b JOIN dim_t d ON b.dim_id = d.grp WHERE b.id = 12345;',
            expect_yaap=False,
        )
        assert_routing_and_parity(
            'auto_bypass_selective_indexed_oltp_3table_chain_join',
            'SELECT b.id, d1.label, d2.label FROM oltp_big b JOIN dim_t d1 ON b.dim_id = d1.grp JOIN dim_t d2 ON d1.grp = d2.grp WHERE b.id = 12345;',
            expect_yaap=False,
        )
        assert_routing_and_parity(
            'auto_yaap_disconnected_mutual_pk_4table_join_not_bypassed',
            'SELECT count(*) FROM dim_t d1 JOIN dim_t d2 ON d1.grp = d2.grp, oltp_big b1 JOIN oltp_big b2 ON b1.id = b2.id WHERE d1.grp = 1;',
            expect_yaap=True,
        )
        print('[PASS] selective_oltp_join', flush=True)
    finally:
        run_sql(f'DROP SCHEMA IF EXISTS {s1} CASCADE;\nDROP SCHEMA IF EXISTS {s2} CASCADE;')


def main():
    setup_schema()
    try:
        test_guc_options()
        test_auto_bypass_zero_and_catalog_tables()
        test_auto_bypass_single_table_point_queries()
        test_auto_routes_olap_queries_to_yaap()
        test_prepared_spi_and_force_switch()
        test_admission_review_fixes()
        print('ALL QUERY ROUTING TESTS PASSED', flush=True)
    finally:
        teardown_schema()


if __name__ == '__main__':
    main()
