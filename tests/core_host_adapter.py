#!/usr/bin/env python3
"""Integration suite for Engine Core + PostgreSQL Host Adapter isolation.

Verifies pg_yaap.enabled=on (with 1 and 4 parallel workers, checking EXPLAIN
plan routing) against pg_yaap.enabled=off across:
  - Cross-type numeric/int/float arithmetic and comparisons
  - Division-by-zero SQLSTATE 22012 error propagation (no silent fallback)
  - NaN equality, grouping, ordering, and TopN
  - Short-circuit CASE WHEN, COALESCE, and NULLIF
  - External & host-adapter types: oid, name, uuid, bytea, jsonb, enum, domain
  - bpchar(1) / bpchar(n) / varchar / text operations
  - Deterministic non-C collations via host adapter
  - Clean pre-registration rejection of unsupported array/composite types
"""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PSQL = os.environ.get('PSQL', 'psql')
LIBRARY = Path(os.environ.get('YAAP_LIBRARY', ROOT / 'build/pg_yaap.dylib')).resolve()
PGHOST = os.environ.get('PGHOST', '/tmp')
PGPORT = os.environ.get('PGPORT', '55439')
PGUSER = os.environ.get('PGUSER', 'postgres')
PGDATABASE = os.environ.get('PGDATABASE', 'postgres')
SCHEMA = f'yaap_core_adapter_test_{os.getpid()}'

BASE = [
    PSQL, '-X', '-U', PGUSER, '-h', PGHOST, '-p', PGPORT, '-d', PGDATABASE,
    '-qAtF', '\t', '-v', 'ON_ERROR_STOP=1', '-P', 'pager=off',
]


def quote(val):
    return "'" + str(val).replace("'", "''") + "'"


def run_sql(sql, timeout=60):
    return subprocess.run(BASE, input=sql, text=True, capture_output=True, timeout=timeout)


def checked_sql(sql):
    res = run_sql(sql)
    if res.returncode != 0:
        raise RuntimeError(f'psql failed:\n{res.stderr}\nSQL:\n{sql}')
    return res.stdout


def setup_prefix(workers=4, enabled=True):
    return (
        f"LOAD {quote(LIBRARY)};\n"
        f"SET pg_yaap.enabled = {'on' if enabled else 'off'};\n"
        f"SET pg_yaap.parallel_max_workers = {workers};\n"
        "SET pg_yaap.memory_limit = '256MB';\n"
        "SET statement_timeout = '30s';\n"
    )


def assert_parity(name, query, check_yaap_explain=True):
    expected = checked_sql(setup_prefix(workers=1, enabled=False) + query)
    for workers in (1, 4):
        if check_yaap_explain:
            exp_res = checked_sql(setup_prefix(workers=workers, enabled=True) + f'EXPLAIN (COSTS OFF) {query}')
            if 'Planner: YAAP optimizer' not in exp_res:
                raise AssertionError(
                    f'{name} (workers={workers}) was unexpectedly rejected from YAAP:\n{exp_res}\nSQL:\n{query}'
                )
        actual = checked_sql(setup_prefix(workers=workers, enabled=True) + query)
        if actual != expected:
            raise AssertionError(
                f'{name} (workers={workers}) parity mismatch:\n'
                f'--- expected (PG) ---\n{expected}\n'
                f'--- actual (YAAP) ---\n{actual}\n'
                f'SQL:\n{query}'
            )
    print(f'[PASS] {name}', flush=True)


def assert_pg_fallback_explain(name, query):
    expected = checked_sql(setup_prefix(workers=1, enabled=False) + query)
    exp_res = checked_sql(setup_prefix(workers=4, enabled=True) + f'EXPLAIN (COSTS OFF) {query}')
    if 'Planner: YAAP optimizer' in exp_res:
        raise AssertionError(
            f'{name} should have been rejected before registration, got YAAP plan:\n{exp_res}\nSQL:\n{query}'
        )
    actual = checked_sql(setup_prefix(workers=4, enabled=True) + query)
    if actual != expected:
        raise AssertionError(f'{name} native PG result mismatch:\n{actual}\nvs\n{expected}')
    print(f'[PASS] {name} (rejected cleanly -> PG)', flush=True)


def assert_error_propagated(name, query, expected_sqlstate, expected_substr):
    for workers in (1, 4):
        sql = setup_prefix(workers=workers, enabled=True) + "\\set VERBOSITY verbose\n" + query
        res = run_sql(sql)
        if res.returncode == 0:
            raise AssertionError(
                f'{name} (workers={workers}) unexpectedly succeeded (silent fallback?): stdout={res.stdout!r}'
            )
        err = res.stderr
        # A worker's error reaches the client as "pg_yaap worker reported failure:
        # .." (SQLSTATE XX000) on main up to 0524db6; since ad5e837 it is the
        # error itself, with its own SQLSTATE and a "CONTEXT: parallel worker".
        has_state_or_worker = ((expected_sqlstate in err) or ('pg_yaap worker reported failure' in err)
                               or ('CONTEXT:  parallel worker' in err))
        if not has_state_or_worker or expected_substr not in err:
            raise AssertionError(
                f'{name} (workers={workers}) error mismatch: expected SQLSTATE={expected_sqlstate} '
                f'or worker failure with substr={expected_substr!r}, got stderr:\n{err}'
            )
    print(f'[PASS] {name} (error: {expected_substr})', flush=True)


def find_non_c_deterministic_collation():
    rows = checked_sql(
        "SET pg_yaap.enabled = off;\n"
        "SELECT collname FROM pg_collation "
        "WHERE collisdeterministic AND collname IN ('en-US-x-icu', 'en_US.UTF-8', 'en_US', 'C.UTF-8') "
        "ORDER BY CASE collname "
        "WHEN 'en-US-x-icu' THEN 1 "
        "WHEN 'en_US.UTF-8' THEN 2 "
        "WHEN 'en_US' THEN 3 "
        "ELSE 4 END LIMIT 1;"
    ).strip()
    return rows


def main():
    enum_t = f'{SCHEMA}.mood_enum'
    dom_t = f'{SCHEMA}.pos_int'
    comp_t = f'{SCHEMA}.pair_comp'
    tbl = f'{SCHEMA}.items'
    rhs = f'{SCHEMA}.items_rhs'
    nan_tbl = f'{SCHEMA}.nan_vals'
    big_tbl = f'{SCHEMA}.big_jsonb'
    wide_tbl = f'{SCHEMA}.wide_reg'

    checked_sql(
        f"SET pg_yaap.enabled = off;\n"
        f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE;\n"
        f"CREATE SCHEMA {SCHEMA};\n"
        f"CREATE TYPE {enum_t} AS ENUM ('sad', 'ok', 'happy');\n"
        f"CREATE DOMAIN {dom_t} AS int4 CHECK (VALUE >= 0);\n"
        f"CREATE TYPE {comp_t} AS (a int, b text);\n"
        f"CREATE TABLE {tbl} (\n"
        f"    id int NOT NULL,\n"
        f"    i2 smallint,\n"
        f"    i4 int,\n"
        f"    i8 bigint,\n"
        f"    nullable_int int,\n"
        f"    f4 real,\n"
        f"    f8 double precision,\n"
        f"    num numeric(12, 2),\n"
        f"    oid_col oid,\n"
        f"    name_col name,\n"
        f"    uuid_col uuid,\n"
        f"    bin_col bytea,\n"
        f"    doc jsonb,\n"
        f"    mood {enum_t},\n"
        f"    pos {dom_t},\n"
        f"    c1 char(1),\n"
        f"    c10 char(10),\n"
        f"    vc varchar(20),\n"
        f"    txt text,\n"
        f"    arr int4[],\n"
        f"    comp {comp_t}\n"
        f");\n"
        f"INSERT INTO {tbl} VALUES\n"
        f"  (1, 2, 10, 1000, 77, 1.5, 2.25, 12.50, 100::oid, 'alpha'::name, "
        f"   '11111111-1111-1111-1111-111111111111'::uuid, decode('deadbeef', 'hex'), "
        f"   '{{\"k\": \"ok\", \"v\": \"42\"}}'::jsonb, 'sad', 5, 'A', 'A', 'alpha', 'Alpha', "
        f"   ARRAY[1,2], ROW(1,'x')::{comp_t}),\n"
        f"  (2, -3, 0, 2000, 88, 2.5, 4.50, 3.75, 2147483647::oid, 'beta'::name, "
        f"   '22222222-2222-2222-2222-222222222222'::uuid, decode('001122', 'hex'), "
        f"   '{{\"k\": \"skip\", \"v\": \"10\"}}'::jsonb, 'ok', 0, 'B', 'A   ', 'beta', 'beta', "
        f"   ARRAY[3], ROW(2,'y')::{comp_t}),\n"
        f"  (3, 4, NULL, 3000, NULL, -1.25, 0.5, -4.25, 2147483648::oid, 'gamma'::name, "
        f"   '11111111-1111-1111-1111-111111111111'::uuid, decode('deadbeef', 'hex'), "
        f"   '{{\"k\": \"ok\", \"v\": \"7\"}}'::jsonb, 'happy', 9, 'A', 'gamma', 'gamma', 'Gamma', "
        f"   ARRAY[4,5], ROW(3,'z')::{comp_t}),\n"
        f"  (4, 5, 20, -500, NULL, 0.5, 1.25, 0.00, 4294967295::oid, 'alpha'::name, "
        f"   '33333333-3333-3333-3333-333333333333'::uuid, decode('ff', 'hex'), "
        f"   '{{\"k\": \"badnum\", \"v\": \"not_an_int\"}}'::jsonb, 'happy', 12, ' ', '  ', '  ', 'delta', "
        f"   NULL, NULL),\n"
        f"  (5, NULL, 0, NULL, 55, NULL, NULL, NULL, 1::oid, NULL, "
        f"   NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL);\n"
        f"INSERT INTO {tbl}\n"
        f"SELECT g + 5, (g % 11)::smallint, ((g % 7) + 1)::int, (g * 10)::bigint, "
        f"       CASE WHEN g % 3 = 0 THEN NULL ELSE g END, "
        f"       (g % 5 + 0.5)::real, (g % 9 + 0.25)::double precision, "
        f"       ((g % 100)::numeric / 4.0)::numeric(12,2), "
        f"       ((2147483640::bigint + g))::oid, ('n' || (g % 4))::name, "
        f"       ('11111111-1111-1111-1111-' || lpad(to_hex((g % 4) + 1), 12, '0'))::uuid, "
        f"       decode(lpad(to_hex((g % 6) + 10), 4, '0'), 'hex'), "
        f"       jsonb_build_object('k', CASE WHEN g % 2 = 0 THEN 'ok' ELSE 'other' END, 'v', (g % 10)::text), "
        f"       (ARRAY['sad','ok','happy'])[(g % 3) + 1]::{enum_t}, "
        f"       (g % 20)::{dom_t}, "
        f"       chr(65 + (g % 3))::char(1), ('k' || (g % 3))::char(10), "
        f"       ('v' || (g % 5))::varchar(20), ('T' || (g % 5))::text, "
        f"       ARRAY[g], ROW(g, 'r')::{comp_t}\n"
        f"FROM generate_series(1, 200) g;\n"
        f"CREATE TABLE {rhs} AS\n"
        f"SELECT id, oid_col, uuid_col, bin_col, mood, pos, c1, c10, doc\n"
        f"FROM {tbl} WHERE id <= 40;\n"
        f"CREATE TABLE {nan_tbl} (\n"
        f"    id int NOT NULL,\n"
        f"    f4 real NOT NULL,\n"
        f"    f8 double precision NOT NULL,\n"
        f"    grp text NOT NULL\n"
        f");\n"
        f"INSERT INTO {nan_tbl} VALUES\n"
        f"  (1, 'NaN'::real, 'NaN'::double precision, 'a'),\n"
        f"  (2, 10.5::real, 10.5::double precision, 'a'),\n"
        f"  (3, 'NaN'::real, -2.5::double precision, 'b'),\n"
        f"  (4, -1.0::real, 'NaN'::double precision, 'b'),\n"
        f"  (5, 3.0::real, 3.0::double precision, 'c');\n"
        f"CREATE TABLE {big_tbl} (\n"
        f"    id int NOT NULL,\n"
        f"    vc varchar(32),\n"
        f"    num numeric(12, 2),\n"
        f"    doc jsonb\n"
        f");\n"
        f"INSERT INTO {big_tbl}\n"
        f"SELECT g, 'item_' || (g % 250), (g::numeric / 100.0)::numeric(12, 2),\n"
        f"       jsonb_build_object('k', (g % 10)::text, 'v', g)\n"
        f"FROM generate_series(1, 9000) g;\n"
        f"CREATE TABLE {wide_tbl} (\n"
        f"    id int NOT NULL,\n"
        f"    num numeric(12, 2) NOT NULL,\n"
        f"    rc regclass NOT NULL,\n"
        f"    rt regtype NOT NULL\n"
        f");\n"
        f"INSERT INTO {wide_tbl} VALUES\n"
        f"  (1, 12345.67, 'pg_class'::regclass, 'int4'::regtype),\n"
        f"  (2, 99.50, 'pg_type'::regclass, 'text'::regtype),\n"
        f"  (3, -500.25, 'pg_class'::regclass, 'numeric'::regtype),\n"
        f"  (4, 100.01, 'pg_proc'::regclass, 'int8'::regtype);\n"
        f"ANALYZE {tbl}; ANALYZE {rhs}; ANALYZE {nan_tbl}; ANALYZE {big_tbl}; ANALYZE {wide_tbl};\n"
    )

    try:
        # 1. Cross-type arithmetic & comparisons
        assert_parity(
            'cross_type_arith_cmp',
            f"""
            SELECT id,
                   i2 + i4 AS sum_24,
                   i4 * i8 AS mul_48,
                   ROUND((i8 - num)::numeric, 2) AS diff_8n,
                   ROUND((f4 + f8)::numeric, 3) AS sum_f48,
                   ROUND((num * i2)::numeric, 2) AS mul_n2,
                   i4 % 3 AS mod4
            FROM {tbl}
            WHERE id <= 15
              AND (i2 < i4 OR i4 IS NULL)
              AND (i8 BETWEEN -1000 AND 5000 OR i8 IS NULL)
              AND (i2 IN (2, 4, 5) OR i2 IS NULL)
            ORDER BY id;
            """,
        )

        # 2. Division by zero -> SQLSTATE 22012 (no silent fallback)
        assert_error_propagated(
            'div_by_zero_int',
            f"SELECT id, 100 / i4 FROM {tbl} WHERE id = 2;",
            '22012',
            'division by zero',
        )
        assert_error_propagated(
            'div_by_zero_numeric',
            f"SELECT id, 10.00 / num FROM {tbl} WHERE id = 4;",
            '22012',
            'division by zero',
        )

        # 3. NaN equality, GROUP BY, ORDER BY, and TopN
        assert_parity(
            'nan_eq_groupby_order_topn',
            f"""
            SELECT f8, COUNT(*) AS cnt
            FROM {nan_tbl}
            GROUP BY f8
            ORDER BY f8;
            """,
        )
        assert_parity(
            'nan_eq_filter_and_topn',
            f"""
            SELECT id, f4, f8
            FROM {nan_tbl}
            WHERE f4 = 'NaN'::real OR f8 < 5.0
            ORDER BY f4 DESC, id ASC
            LIMIT 4;
            """,
        )

        # 4. Lazy short-circuiting CASE WHEN, COALESCE, NULLIF
        assert_parity(
            'lazy_case_coalesce_nullif',
            f"""
            SELECT id,
                   CASE WHEN i4 > 0 THEN 100 / i4 ELSE -1 END AS safe_case,
                   COALESCE(nullable_int, CASE WHEN i4 > 0 THEN 100 / i4 ELSE 99 END) AS safe_coalesce_1,
                   COALESCE(nullable_int, 100 / NULLIF(i4, 0), -7) AS safe_coalesce_nullif,
                   CASE WHEN id = 4 THEN 'four'
                        WHEN i4 > 0 THEN 'pos'
                        ELSE CASE WHEN i4 = 0 THEN 'zero' ELSE 'null' END
                   END AS nested_case
            FROM {tbl}
            WHERE id <= 10
            ORDER BY id;
            """,
        )

        # 5. External type: oid (including > INT32_MAX unsigned comparisons) + pg_class
        assert_parity(
            'oid_unsigned_cmp_and_join',
            f"""
            SELECT a.id, a.oid_col
            FROM {tbl} a
            JOIN {rhs} b ON a.oid_col = b.oid_col
            WHERE a.oid_col >= 2147483647::oid AND a.oid_col < 4294967295::oid
            ORDER BY a.oid_col, a.id;
            """,
        )
        assert_parity(
            'oid_pg_class_catalog',
            """
            SELECT relname::text, oid
            FROM pg_class
            WHERE oid > 0::oid AND relkind = 'r'
            ORDER BY oid
            LIMIT 15;
            """,
        )

        # 6. External type: name
        assert_parity(
            'name_filter_group_order',
            f"""
            SELECT name_col, COUNT(*) AS c
            FROM {tbl}
            WHERE name_col IS NOT NULL AND name_col <> 'skip'::name
            GROUP BY name_col
            ORDER BY name_col;
            """,
        )

        # 7. Native UUID
        assert_parity(
            'uuid_filter_join_group_order',
            f"""
            SELECT a.uuid_col, COUNT(*) AS c
            FROM {tbl} a
            JOIN {rhs} b ON a.uuid_col = b.uuid_col
            WHERE a.uuid_col <> '33333333-3333-3333-3333-333333333333'::uuid
            GROUP BY a.uuid_col
            ORDER BY a.uuid_col;
            """,
        )

        # 8. bytea + octet_length
        assert_parity(
            'bytea_join_and_octet_length',
            f"""
            SELECT a.id, octet_length(a.bin_col) AS blen
            FROM {tbl} a
            JOIN {rhs} b ON a.bin_col = b.bin_col
            WHERE a.id <= 10
            ORDER BY a.id, blen;
            """,
        )

        # 9. jsonb pass-through, jsonb_typeof, ->>, COUNT(doc), and host error propagation
        assert_parity(
            'jsonb_host_scalar_and_agg',
            f"""
            SELECT jsonb_typeof(doc) AS jt,
                   doc ->> 'k' AS kv,
                   COUNT(doc) AS cnt
            FROM {tbl}
            WHERE doc ->> 'k' IN ('ok', 'other')
            GROUP BY jsonb_typeof(doc), doc ->> 'k'
            ORDER BY jt, kv;
            """,
        )
        assert_error_propagated(
            'jsonb_host_cast_error_no_fallback',
            f"SELECT id, (doc ->> 'v')::int FROM {tbl} WHERE id = 4;",
            '22P02',
            'invalid input syntax',
        )

        # 10. Custom ENUM and DOMAIN
        # ENUM supports filter (via host comparator), hash join, and GROUP BY via
        # kCapByteHashEq; ORDER BY ENUM is intentionally rejected pre-registration
        # because pg_enum sort order differs from raw Oid order.
        assert_parity(
            'custom_enum_and_domain',
            f"""
            SELECT a.mood, a.pos, SUM(a.id) AS sum_id, COUNT(*) AS c
            FROM {tbl} a
            JOIN {rhs} b ON a.mood = b.mood AND a.pos = b.pos
            WHERE a.mood > 'sad'::{enum_t} AND a.pos >= 5
            GROUP BY a.mood, a.pos
            ORDER BY a.pos, sum_id, c;
            """,
        )
        assert_pg_fallback_explain(
            'unsupported_enum_order_by',
            f"SELECT id, mood FROM {tbl} WHERE id <= 5 ORDER BY mood, id;",
        )
        assert_pg_fallback_explain(
            'unsupported_domain_coercion_with_constraints',
            f"SELECT id, 5::{dom_t} FROM {tbl} WHERE id <= 3 ORDER BY id;",
        )

        # 11. char(1) / char(10) / varchar(20) / text
        assert_parity(
            'char1_bpchar_varchar_text',
            f"""
            SELECT c1,
                   c10,
                   upper(vc) AS uvc,
                   btrim(c10) || ':' || lower(txt) AS combined,
                   MIN(vc) AS min_vc,
                   MAX(c10) AS max_c10,
                   COUNT(*) AS c
            FROM {tbl}
            WHERE c1 IS NOT NULL AND c10 = 'A'::char(10)
            GROUP BY c1, c10, upper(vc), btrim(c10) || ':' || lower(txt)
            ORDER BY c1, c10, uvc;
            """,
        )
        assert_parity(
            'bpchar1_join_and_group',
            f"""
            SELECT a.c1, COUNT(*) AS c
            FROM {tbl} a
            JOIN {rhs} b ON a.c1 = b.c1
            GROUP BY a.c1
            ORDER BY a.c1;
            """,
        )

        # 12. Deterministic non-C collation
        non_c = find_non_c_deterministic_collation()
        if non_c:
            coll_q = '"' + non_c.replace('"', '""') + '"'
            assert_parity(
                f'non_c_collation_{non_c}',
                f"""
                SELECT id, txt, upper(txt COLLATE {coll_q}) AS ut
                FROM {tbl}
                WHERE txt COLLATE {coll_q} >= 'Alpha' COLLATE {coll_q}
                ORDER BY txt COLLATE {coll_q}, id
                LIMIT 20;
                """,
            )
            assert_parity(
                f'non_c_collation_full_order_{non_c}',
                f"""
                SELECT id, txt
                FROM {tbl}
                WHERE id <= 25 AND txt IS NOT NULL
                ORDER BY txt COLLATE {coll_q}, id;
                """,
            )
        else:
            print('[SKIP] no deterministic non-C collation found in pg_collation', flush=True)

        # 13. Opaque varlena pass-through (arrays/composites) + clean pre-registration rejection
        assert_parity(
            'passthrough_array_and_composite_columns',
            f"SELECT id, arr, comp FROM {tbl} WHERE id <= 5 ORDER BY id;",
        )
        assert_pg_fallback_explain(
            'unsupported_array_order_by',
            f"SELECT id, arr FROM {tbl} WHERE id <= 5 ORDER BY arr, id;",
        )
        assert_pg_fallback_explain(
            'unsupported_composite_group_by',
            f"SELECT comp, COUNT(*) FROM {tbl} WHERE id <= 5 GROUP BY comp;",
        )

        # 14. Multi-chunk (> 2048 rows/worker) PgScalarFunction evaluation across batch resets
        assert_parity(
            'multichunk_pg_scalar_across_batches',
            f"""
            SELECT COUNT(*) AS cnt,
                   SUM(length(regexp_replace(vc, '([0-9]+)', 'X'))) AS sum_re_len,
                   SUM(length(doc ->> 'k')) AS sum_jkey_len,
                   SUM(length(to_char(num, 'FM99990.00'))) AS sum_fmt_len,
                   COUNT(jsonb_typeof(doc)) AS cnt_jt
            FROM {big_tbl};
            """,
        )

        # 15. Wide NUMERIC(30, 6) arithmetic/comparisons & REGCLASS / REGTYPE external types
        assert_parity(
            'wide_numeric_30_6_and_regclass_regtype',
            f"""
            SELECT id,
                   num::numeric(30, 6) + 12345678901234567890.123456::numeric(30, 6) AS add_wide,
                   num::numeric(30, 6) * 2.50::numeric(10, 2) AS mul_wide,
                   rc,
                   rt
            FROM {wide_tbl}
            WHERE num::numeric(30, 6) >= 100.000000::numeric(30, 6)
               OR rc = 'pg_class'::regclass
            ORDER BY num, id;
            """,
        )

        # 16. Silent wrong results and a privilege bypass found by running
        #     PostgreSQL's own regression tests with pg_yaap enabled.
        at = f'{SCHEMA}.audit_t'
        adup = f'{SCHEMA}.audit_dup'
        adates = f'{SCHEMA}.audit_dates'
        ai = f'{SCHEMA}.audit_inner'
        checked_sql(
            f"SET pg_yaap.enabled = off;\n"
            f"CREATE TABLE {at}(id int PRIMARY KEY, g int, txt text);\n"
            f"INSERT INTO {at} SELECT s, s % 7, md5(s::text) FROM generate_series(1, 3000) s;\n"
            f"ANALYZE {at};\n"
            # peers of the first ORDER BY key are physically identical rows, so the
            # tied window has a deterministic textual result
            f"CREATE TABLE {adup}(g int, txt text);\n"
            f"INSERT INTO {adup} SELECT s % 7, 'grp' || (s % 7) FROM generate_series(1, 2100) s;\n"
            f"ANALYZE {adup};\n"
            f"CREATE TABLE {adates}(d date PRIMARY KEY);\n"
            f"INSERT INTO {adates} VALUES (date '0001-01-01 BC'), (date '2000-01-01 BC'),\n"
            f"    (date '2040-04-10 BC'), (date '0001-01-01'), (date '2024-02-29');\n"
            f"CREATE TABLE {ai}(c int PRIMARY KEY, v text);\n"
            f"INSERT INTO {ai} VALUES (10, 'x');\n"
        )

        # A2. The WHERE clause of an implicit cross join used to be dropped
        # entirely: the optimizer's join-predicate extraction moved every
        # predicate out of the filter and then returned the emptied filter when
        # no equi-join key could be extracted.
        assert_parity('cross_join_where_false', f"SELECT count(*) FROM {at} a, {at} b WHERE false;")
        assert_parity(
            'cross_join_non_equi_where',
            f"""
            SELECT count(*), sum(a.id + b.id)
            FROM {at} a, {at} b
            WHERE a.id <= 40 AND b.id <= 40 AND a.id > b.id * 2 + a.g;
            """,
        )
        assert_parity(
            'cross_join_single_side_predicates',
            f"SELECT count(*) FROM {at} a, {at} b WHERE a.id > 2990 AND b.id < 5 AND a.g = b.g;",
        )
        assert_parity(
            'cross_join_three_relations_mixed_predicate',
            f"""
            SELECT count(*) FROM {at} a, {at} b, {at} c
            WHERE a.id = b.id AND a.id <= 12 AND b.g > c.g AND c.id <= 6;
            """,
        )

        # A5. HAVING without GROUP BY is one implicit group even without an
        # aggregate function, and PostgreSQL never evaluates FROM / WHERE for it:
        # one row when the HAVING is true, none otherwise.  pg_yaap used to apply
        # it once per input row; the shape is rejected before registration now.
        assert_pg_fallback_explain('having_without_aggregate_true', f"SELECT 1 AS one FROM {at} HAVING 1 < 2;")
        assert_pg_fallback_explain('having_without_aggregate_false', f"SELECT 1 AS one FROM {at} HAVING 1 > 2;")
        assert_pg_fallback_explain(
            'having_without_aggregate_where_never_evaluated',
            f"SELECT 1 AS one FROM (VALUES (0), (1)) d(a) WHERE 1 / a = 1 HAVING 1 < 2;",
        )
        assert_parity('having_with_aggregate_still_runs_on_yaap', f"SELECT count(*) FROM {at} HAVING count(*) > 10;")

        # A6. FETCH FIRST n ROWS WITH TIES returns the peers of the n-th row.
        assert_parity(
            'with_ties_peer_group_at_top_level',
            f"SELECT g, txt FROM {adup} ORDER BY g FETCH FIRST 2 ROWS WITH TIES;",
        )
        assert_parity(
            'with_ties_desc_and_offset',
            f"SELECT g, txt FROM {adup} ORDER BY g DESC OFFSET 5 ROWS FETCH FIRST 2 ROWS WITH TIES;",
        )
        assert_parity('with_ties_unique_key', f"SELECT id FROM {at} ORDER BY id FETCH FIRST 5 ROWS WITH TIES;")
        # A WITH TIES limit nested under another operator cannot be evaluated by
        # the final ordered output: it is rejected before registration (never a
        # silent loss of tie rows) and runs on PostgreSQL.
        assert_pg_fallback_explain(
            'with_ties_nested_is_rejected_cleanly',
            f"SELECT count(*) FROM (SELECT id FROM {at} ORDER BY g FETCH FIRST 2 ROWS WITH TIES) s;",
        )

        # A7. EXTRACT(year) of BC dates reports the AD/BC year (1 BC is -1); the
        # internal calendar year (1 BC is 0) used to leak.
        assert_parity(
            'extract_year_bc_dates',
            f"""
            SELECT d, extract(year from d)::int AS y, date_part('year', d)::int AS py,
                   extract(decade from d)::int AS dec, extract(century from d)::int AS cen
            FROM {adates}
            ORDER BY d;
            """,
        )

        # A8. int8 -> oid is a checked cast in PostgreSQL ("OID out of range"); it
        # used to truncate the value silently to 32 bits.
        assert_error_propagated(
            'cast_bigint_to_oid_overflow',
            f"SELECT CAST(i8 * 1000000000000 AS oid) FROM {tbl} WHERE i8 IS NOT NULL;",
            '22003',
            'OID out of range',
        )
        assert_parity(
            'cast_bigint_to_oid_in_range',
            f"SELECT id, CAST(i8 AS oid), CAST(i8 AS oid)::text FROM {tbl} WHERE i8 > 0 ORDER BY id;",
        )

        # A4. A correlated scalar subquery keeps every outer row: rows whose
        # subquery has no match, or whose extra predicate on the correlated
        # column is false, yield NULL instead of disappearing.  psql's \\d relies
        # on this shape.
        assert_parity(
            'correlated_scalar_subquery_extra_outer_predicate',
            f"""
            SELECT o.id, (SELECT i.v FROM {ai} i WHERE i.c = o.g * 10 AND o.g <> 99) AS sv
            FROM {at} o WHERE o.id <= 14 ORDER BY o.id;
            """,
        )
        assert_parity(
            'correlated_scalar_subquery_join_inside',
            f"""
            SELECT o.id,
                   (SELECT 'C' FROM {ai} i, {ai} j
                    WHERE i.c = o.g * 10 AND j.c = o.g * 10 AND o.g <> 99) AS sv
            FROM {at} o WHERE o.id <= 14 ORDER BY o.id;
            """,
        )
        assert_parity(
            'correlated_scalar_subquery_psql_d_shape',
            f"""
            SELECT a.attname,
                   (SELECT 'C' FROM pg_catalog.pg_collation c, pg_catalog.pg_type t
                    WHERE c.oid = a.attcollation AND t.oid = a.atttypid
                      AND a.attcollation <> t.typcollation) AS collation
            FROM pg_catalog.pg_attribute a
            WHERE a.attrelid = '{at}'::regclass AND a.attnum > 0 AND NOT a.attisdropped
            ORDER BY a.attnum;
            """,
        )

        # 16b. Silent wrong results that surfaced once the fixes above let the
        #      regression suites run further, plus probes for database locales
        #      other than "C".  PostgreSQL is the reference for all of them.
        def assert_parity_any(name, query):
            """Result parity for shapes that may legitimately stay on PostgreSQL
            (rejected before registration) instead of being executed by YAAP."""
            expected = checked_sql(setup_prefix(workers=1, enabled=False) + query)
            for workers in (1, 4):
                actual = checked_sql(setup_prefix(workers=workers, enabled=True) + query)
                if actual != expected:
                    raise AssertionError(
                        f'{name} (workers={workers}) parity mismatch:\n'
                        f'--- expected (PG) ---\n{expected}\n--- actual (YAAP) ---\n{actual}\nSQL:\n{query}'
                    )
            print(f'[PASS] {name}', flush=True)

        off = "SET pg_yaap.enabled = off;\n"

        # A VIRTUAL generated column is not stored in the heap; the binder sees the
        # parse tree before the planner substitutes the generation expression, so
        # a scan used to return the column's NULL placeholder.
        gv = f'{SCHEMA}.audit_gen'
        checked_sql(
            f"{off}DROP TABLE IF EXISTS {gv};\n"
            f"CREATE TABLE {gv}(a int PRIMARY KEY, b int GENERATED ALWAYS AS (a * 2) VIRTUAL,"
            f" c int GENERATED ALWAYS AS (a * 3) STORED);\n"
            f"INSERT INTO {gv}(a) SELECT s FROM generate_series(1, 2000) s;\nANALYZE {gv};\n"
        )
        assert_pg_fallback_explain('virtual_generated_column_select_star', f"SELECT * FROM {gv} ORDER BY a LIMIT 5;")
        assert_pg_fallback_explain('virtual_generated_column_in_where', f"SELECT a FROM {gv} WHERE b > 2000 ORDER BY a LIMIT 3;")
        assert_pg_fallback_explain(
            'virtual_generated_column_in_subquery',
            f"SELECT count(*) FROM (SELECT b AS x FROM {gv}) s WHERE x = 4;",
        )
        assert_parity('stored_generated_column_unreferenced_virtual', f"SELECT count(*), sum(a), min(c) FROM {gv};")

        # A domain over NUMERIC(p, s) was decoded at the default scale and
        # reinterpreted at the domain's scale: values off by a power of ten.
        dom = f'{SCHEMA}.audit_dom'
        dmt = f'{SCHEMA}.audit_dom_t'
        checked_sql(
            f"{off}DROP TABLE IF EXISTS {dmt}; DROP DOMAIN IF EXISTS {dom};\n"
            f"CREATE DOMAIN {dom} AS numeric(8,4);\n"
            f"CREATE TABLE {dmt}(id int, v {dom}, w numeric(8,4));\n"
            f"INSERT INTO {dmt} VALUES (1, 12.3400, 12.3400), (2, 0.5000, 0.5000),"
            f" (3, 123.4567, 123.4567), (4, NULL, NULL);\nANALYZE {dmt};\n"
        )
        assert_parity('domain_numeric_column_value', f"SELECT id, v, w, v::text FROM {dmt} ORDER BY id;")
        assert_parity('domain_numeric_filter', f"SELECT id FROM {dmt} WHERE v > 100 OR v < 0.6 ORDER BY id;")
        assert_parity(
            'domain_numeric_expressions',
            f"SELECT id, (v * 2)::bigint, (abs(v) * 100)::bigint, (w + 1)::bigint FROM {dmt} ORDER BY id;",
        )
        assert_parity(
            'domain_numeric_aggregates',
            f"SELECT sum((v * 10000)::bigint), count(v), count(*), (min(v) * 10)::bigint, (max(w) * 10)::bigint FROM {dmt};",
        )
        assert_parity(
            'domain_numeric_equals_base_column',
            f"SELECT a.id, b.id FROM {dmt} a JOIN {dmt} b ON a.v = b.w ORDER BY 1, 2;",
        )
        assert_parity(
            'domain_numeric_order_by',
            f"SELECT id FROM {dmt} ORDER BY v DESC NULLS LAST, id;",
        )

        # Case mapping follows the collation's ctype, not its sort order: pg_c_utf8
        # orders like C but folds case like C.UTF-8, so lower()/upper()/ILIKE must
        # not take the ASCII kernels there.  btrim()/ltrim()/rtrim() take a set of
        # characters; matching single bytes of a multibyte set tore other
        # characters apart.
        if checked_sql("SELECT count(*) FROM pg_collation WHERE collname = 'pg_c_utf8';").strip() == '1':
            ct = f'{SCHEMA}.audit_ctype'
            checked_sql(
                f"{off}DROP TABLE IF EXISTS {ct};\n"
                f"CREATE TABLE {ct}(id int, u text COLLATE pg_c_utf8, c text COLLATE \"C\");\n"
                f"INSERT INTO {ct} VALUES (1, 'ǄxxǄ ǆxxǅ', 'ǄxxǄ ǆxxǅ'), (2, 'AbC ß', 'AbC ß'),"
                f" (3, 'Λλ 1a １a', 'Λλ 1a １a'), (4, 'ǄXXǄ', 'ǄXXǄ'), (5, 'ÉTÉ ΣΊΣ', 'ÉTÉ ΣΊΣ');\n"
            )
            assert_parity('c_utf8_lower_upper', f"SELECT id, lower(u), upper(u), initcap(u) FROM {ct} ORDER BY id;")
            assert_parity('c_collation_lower_upper', f"SELECT id, lower(c), upper(c) FROM {ct} ORDER BY id;")
            assert_parity('c_utf8_ilike', f"SELECT id FROM {ct} WHERE u ILIKE 'ǆxxǆ' OR u ILIKE 'ǆ%x_' ORDER BY id;")
            assert_parity('c_collation_ilike', f"SELECT id FROM {ct} WHERE c ILIKE 'ǆxxǆ' ORDER BY id;")
            assert_parity('c_utf8_lower_in_group_by', f"SELECT lower(u) AS l, count(*) FROM {ct} GROUP BY lower(u) ORDER BY l;")
            assert_parity('c_utf8_sorts_by_bytes', f"SELECT id FROM {ct} ORDER BY u, id;")
            # MIN/MAX over an explicit C collation only matches PostgreSQL's
            # answer inside a database whose default collation sorts by bytes;
            # elsewhere the shape is rejected before registration.
            assert_parity_any('min_max_explicit_c_collation', f"SELECT min(c), max(c) FROM {ct};")
            assert_parity_any('min_max_pg_c_utf8_collation', f"SELECT min(u), max(u) FROM {ct};")
            assert_parity(
                'trim_multibyte_character_set',
                f"SELECT id, btrim(u, 'Ǆ'), ltrim(u, 'ǅ'), rtrim(u, 'ǅ'), btrim(u, 'ǅ ') FROM {ct} ORDER BY id;",
            )
        trm = f'{SCHEMA}.audit_trim'
        checked_sql(
            f"{off}DROP TABLE IF EXISTS {trm};\n"
            f"CREATE TABLE {trm}(id int, t text, u varchar(30));\n"
            f"INSERT INTO {trm} VALUES (1, 'ǄxxǄ ǆxxǅ', 'ǄxxǄ ǆxxǅ'), (2, 'ǅabǅ', 'ǅabǅ'), (3, 'ǄXXǄ', 'ǄXXǄ'),"
            f" (4, 'aǄb', 'aǄb'), (5, ' ǄabǄ ', ' ǄabǄ ');\nANALYZE {trm};\n"
        )
        assert_parity(
            'trim_multibyte_set_default_collation',
            f"SELECT id, btrim(t, 'Ǆ'), ltrim(t, 'ǅ'), rtrim(t, 'ǆ'), btrim(t, 'ǅ '), ltrim(u, 'Ǆ'), btrim(u) FROM {trm} ORDER BY id;",
        )

        # EXTRACT(second|epoch) from a timestamp keeps the microsecond fraction
        # (it used to be truncated toward zero); EXTRACT from an infinite value
        # reports NULL for the oscillating units and +/-Infinity for the monotonic
        # ones, as PostgreSQL does.
        tst = f'{SCHEMA}.audit_ts'
        checked_sql(
            f"{off}DROP TABLE IF EXISTS {tst};\n"
            f"CREATE TABLE {tst}(id int, d date, ts timestamp);\n"
            f"INSERT INTO {tst} VALUES (1, 'infinity', 'infinity'), (2, '-infinity', '-infinity'),"
            f" (3, '2001-02-03', '2001-02-03 12:05:06.789'), (4, '1997-02-10', '1997-02-10 17:32:01.4'),"
            f" (5, '2024-12-31', '2024-12-31 23:59:59.999999'), (6, '1970-01-01', '1970-01-01 00:00:00.000001');\n"
        )
        assert_parity('extract_second_keeps_fraction', f"SELECT id, extract(second from ts)::text FROM {tst} WHERE id >= 3 ORDER BY id;")
        assert_parity('extract_epoch_keeps_fraction', f"SELECT id, extract(epoch from ts)::text FROM {tst} WHERE id >= 3 ORDER BY id;")
        assert_parity('extract_epoch_date_whole_days', f"SELECT id, extract(epoch from d)::text FROM {tst} WHERE id >= 3 ORDER BY id;")
        assert_parity(
            'date_part_second_epoch_float',
            f"SELECT id, date_part('second', ts)::text, date_part('epoch', ts)::text FROM {tst} WHERE id >= 3 ORDER BY id;",
        )
        assert_parity(
            'extract_second_in_filter_and_order',
            f"SELECT id FROM {tst} WHERE id >= 3 AND extract(second from ts) > 1.2 ORDER BY extract(epoch from ts), id;",
        )
        assert_parity(
            'extract_oscillating_units_of_infinite_are_null',
            f"SELECT id, extract(month from ts), extract(day from ts), extract(hour from ts), extract(dow from d), extract(doy from d) FROM {tst} ORDER BY id;",
        )
        # The monotonic units (year, epoch) of an infinite value are numeric
        # +/-Infinity, like PostgreSQL.  DECIMAL carries them in the 128-bit bank;
        # they used to be arbitrary-looking finite numbers.
        assert_parity(
            'extract_monotonic_units_of_infinite_are_infinite',
            f"SELECT id, extract(year from ts)::text, extract(epoch from ts)::text, extract(year from d)::text, "
            f"extract(epoch from d)::text, date_part('year', ts), date_part('epoch', d) FROM {tst} ORDER BY id;",
        )
        assert_parity(
            'infinite_extract_in_filter_and_order',
            f"SELECT id FROM {tst} WHERE extract(year from ts) > 2000.5 OR extract(epoch from d) < -1 ORDER BY extract(epoch from ts), id;",
        )
        assert_parity(
            'infinite_extract_group_order_min_max',
            f"SELECT extract(year from ts)::text AS y, count(*), min(extract(epoch from ts))::text, max(extract(epoch from ts))::text "
            f"FROM {tst} GROUP BY extract(year from ts) ORDER BY y;",
        )
        assert_parity(
            'infinite_extract_casts',
            f"SELECT id, extract(year from ts)::text, extract(epoch from ts)::float8, extract(year from ts)::varchar FROM {tst} WHERE id <= 2 ORDER BY id;",
        )
        assert_parity(
            'infinite_extract_arithmetic',
            f"SELECT id, (extract(year from ts) + 1)::text, (1 - extract(year from ts))::text, (extract(epoch from ts) * -2)::text, "
            f"(extract(epoch from ts) / 2)::text, (3 % extract(year from ts))::text, "
            f"(- extract(year from ts))::text, abs(extract(year from ts))::text, round(extract(year from ts), 2)::text, "
            f"trunc(extract(epoch from ts), 1)::text, power(extract(year from ts), 3)::text FROM {tst} WHERE id <= 2 ORDER BY id;",
        )
        # Infinity % n is NaN, which DECIMAL carries like PostgreSQL.
        assert_parity('infinite_extract_modulo_is_nan', f"SELECT id, (extract(year from ts) % 3)::text FROM {tst} WHERE id <= 2 ORDER BY id;")
        assert_error_propagated(
            'infinite_extract_cast_to_integer_errors',
            f"SELECT extract(year from ts)::int FROM {tst} WHERE id = 1;",
            'XX000',
            'cannot convert infinity to integer',
        )
        # EXTRACT() of a timestamptz is a host function; it reports PostgreSQL's
        # scale per unit and Infinity for the monotonic units of an infinite value.
        tzt = f'{SCHEMA}.audit_tz'
        checked_sql(
            f"{off}DROP TABLE IF EXISTS {tzt};\n"
            f"CREATE TABLE {tzt}(id int, tz timestamptz);\n"
            f"INSERT INTO {tzt} VALUES (1, 'infinity'), (2, '-infinity'), (3, '2001-02-03 04:05:06.789012+02'), (4, NULL);\n"
        )
        assert_parity(
            'extract_timestamptz_scales_and_infinity',
            f"SELECT id, extract(year from tz)::text, extract(epoch from tz)::text, extract(second from tz)::text, "
            f"extract(microseconds from tz)::text, extract(milliseconds from tz)::text, extract(month from tz) FROM {tzt} ORDER BY id;",
        )
        assert_parity(
            'extract_timestamptz_in_filter_and_arithmetic',
            f"SELECT id, (extract(year from tz) + 1)::text FROM {tzt} WHERE extract(year from tz) > 1000 ORDER BY id;",
        )
        # julian of a timestamp / timestamptz carries the time of day as a
        # fraction of a day.  Rounding it to whole days turned 12:05 into the
        # next day.  PostgreSQL prints the fraction with 20 to 28 decimals and
        # pg_yaap keeps 18, so the comparison rounds to 12 decimals: one
        # microsecond is 1.2e-11 of a day, so nothing of the input is hidden.
        assert_parity(
            'extract_julian_keeps_fraction_of_day',
            f"SELECT id, round(extract(julian from ts), 12)::text, extract(julian from d)::text "
            f"FROM {tst} WHERE id IN (3, 5, 6) ORDER BY id;",
        )
        assert_parity('extract_julian_of_timestamptz_keeps_fraction_of_day', f"SELECT id, round(extract(julian from tz), 12)::text FROM {tzt} WHERE id = 3;")
        assert_parity('extract_julian_of_infinite_is_infinite', f"SELECT id, extract(julian from ts)::text FROM {tst} WHERE id <= 2 ORDER BY id;")

        # Sums of infinities follow PostgreSQL's rules (Infinity + -Infinity is
        # NaN, Infinity + finite is Infinity); see tests/decimal_special_values.py.
        assert_parity('sum_avg_of_infinite_extract', f"SELECT sum(extract(year from ts))::text, round(avg(extract(epoch from ts)), 2)::text FROM {tst};")
        assert_parity('grouped_avg_of_infinite_extract', f"SELECT g, avg(extract(epoch from ts))::text FROM (SELECT id AS g, ts FROM {tst} WHERE id IN (1, 2)) s GROUP BY g ORDER BY g;")
        assert_parity(
            'window_sum_of_infinite_extract',
            f"SELECT id, sum(extract(year from ts)) OVER () FROM {tst} ORDER BY id;",
        )
        assert_parity(
            'sum_of_infinite_extract_result',
            f"SELECT sum(extract(year from ts))::text, round(avg(extract(epoch from ts)), 2)::text FROM {tst} WHERE id IN (1, 3, 5);",
        )
        assert_parity(
            'date_trunc_and_date_arithmetic_on_infinite',
            f"SELECT id, date_trunc('year', ts)::text, date_trunc('day', ts)::text, (d + 1)::text, (d - 3)::text FROM {tst} WHERE id <= 2 ORDER BY id;",
        )
        # date +/- integer keeps PostgreSQL's valid date range (a few days short of
        # the int32 sentinels) instead of producing dates PostgreSQL rejects.
        assert_error_propagated(
            'date_plus_integer_past_last_date_errors',
            f"SELECT (d + 2147483000)::text FROM {tst} WHERE id >= 3;",
            'XX000',
            'date out of range',
        )
        assert_parity('date_plus_integer_in_range', f"SELECT id, (d + 100)::text, (d - 4000)::text FROM {tst} WHERE id >= 3 ORDER BY id;")

        # Float -> text is PostgreSQL's shortest round-tripping decimal, not %.15g.
        flt = f'{SCHEMA}.audit_flt'
        checked_sql(
            f"{off}DROP TABLE IF EXISTS {flt};\n"
            f"CREATE TABLE {flt} AS SELECT s AS id, s * 0.1::float8 + 0.2 AS a, (s * 1000003.0)::float8 AS b,"
            f" (s * 1735689599.999999)::numeric(38, 6)::float8 AS d, 'NaN'::float8 AS n, (-0.0)::float8 AS z"
            f" FROM generate_series(1, 300) s;\nANALYZE {flt};\n"
        )
        assert_parity('float8_to_text_all_digits', f"SELECT id, a::text, b::text, d::text, n::text, z::text FROM {flt} WHERE id <= 5 ORDER BY id;")
        assert_parity('float8_to_varchar', f"SELECT id, a::varchar, b::varchar(20), d::varchar FROM {flt} WHERE id <= 5 ORDER BY id;")
        assert_parity(
            'float8_to_text_coerced_branches',
            f"SELECT id, coalesce(a::text, 'x'), CASE WHEN id % 2 = 1 THEN a::text ELSE 'y' END FROM {flt} WHERE id <= 4 ORDER BY id;",
        )

        # Window functions over string columns: LAG/LEAD/MIN/MAX returned garbage
        # (or NULL) for values of up to 8 bytes, and a FILTER clause was ignored.
        win = f'{SCHEMA}.audit_win'
        checked_sql(
            f"{off}DROP TABLE IF EXISTS {win};\n"
            f"CREATE TABLE {win}(id int, g int, t text, v varchar(10), long text);\n"
            f"INSERT INTO {win} SELECT s, s % 2, 'v' || s, 'v' || s, md5(s::text) FROM generate_series(1, 300) s;\nANALYZE {win};\n"
        )
        assert_parity('window_min_over_short_text', f"SELECT id, min(t) OVER (PARTITION BY g), max(v) OVER () FROM {win} WHERE id <= 8 ORDER BY id;")
        assert_parity(
            'window_lag_lead_over_text',
            f"SELECT id, lag(t) OVER (ORDER BY id), lead(v) OVER (ORDER BY id), lag(v, 2, 'dflt') OVER (PARTITION BY g ORDER BY id) FROM {win} WHERE id <= 8 ORDER BY id;",
        )
        assert_parity(
            'window_min_max_running_frame_text',
            f"SELECT id, max(t) OVER (ORDER BY id ROWS BETWEEN 1 PRECEDING AND CURRENT ROW), min(long) OVER (PARTITION BY g) FROM {win} WHERE id <= 8 ORDER BY id;",
        )
        assert_pg_fallback_explain(
            'window_min_with_filter_rejected',
            f"SELECT id, min(t) FILTER (WHERE id > 1) OVER (PARTITION BY g) FROM {win};",
        )
        assert_pg_fallback_explain(
            'window_sum_with_filter_rejected',
            f"SELECT id, sum(id) FILTER (WHERE id > 1) OVER () FROM {win};",
        )
        assert_parity_any(
            'window_min_with_filter_result',
            f"SELECT id, min(t) FILTER (WHERE id > 1) OVER (PARTITION BY g), sum(id) FILTER (WHERE id > 1) OVER () FROM {win} WHERE id <= 6 ORDER BY id;",
        )
        # A window function wrapped in anything the binder did not look into
        # (an I/O conversion cast such as ::text, GREATEST/LEAST, ...) was never
        # registered, and its stand-in -- a copy of the first argument -- was
        # evaluated instead: lag(id) OVER (...)::text returned id itself.
        assert_parity(
            'window_result_inside_cast_and_functions',
            f"SELECT id, id::text AS id_text, lag(id) OVER (ORDER BY id)::text AS lag_text, rank() OVER (ORDER BY id)::text AS rank_text, "
            f"sum(id) OVER (ORDER BY id)::text AS sum_text, upper(lag(t) OVER (ORDER BY id)) AS up_lag, "
            f"lag(v, 1, 'dflt') OVER (ORDER BY id)::text AS lag_default "
            f"FROM {win} WHERE id <= 8 ORDER BY id;",
        )
        assert_parity(
            'window_result_inside_extract_and_arithmetic',
            f"SELECT id, extract(year from lag(ts) OVER (ORDER BY id))::text, lead(ts) OVER (ORDER BY id)::text, "
            f"(extract(year from ts) - extract(year from lag(ts) OVER (ORDER BY id)))::text FROM {tst} ORDER BY id;",
        )
        assert_parity_any(
            'window_result_inside_greatest_and_array',
            f"SELECT id, greatest(lag(id) OVER (ORDER BY id), 3), array[lag(id) OVER (ORDER BY id), lead(id) OVER (ORDER BY id)] "
            f"FROM {win} WHERE id <= 6 ORDER BY id;",
        )

        # Cursors: a declared cursor is planned by PostgreSQL untouched.  A
        # portal over a pg_yaap plan with a row limit (here the PL/pgSQL
        # SELECT ... INTO) failed outright up to main 0524db6 ("bounded or
        # incremental portal fetch"); since main ad5e837 it is fetched in
        # bounded steps and has to give PostgreSQL's result.
        into_fn = f'{SCHEMA}.audit_select_into'
        checked_sql(
            f"{off}CREATE OR REPLACE FUNCTION {into_fn}() RETURNS bigint LANGUAGE plpgsql AS $$\n"
            f"DECLARE n bigint; BEGIN SELECT count(*) INTO n FROM {at}; RETURN n; END $$;\n"
        )
        inner_plan = checked_sql(setup_prefix(workers=4, enabled=True) + f"EXPLAIN (COSTS OFF) SELECT count(*) FROM {at};")
        if 'Planner: YAAP optimizer' not in inner_plan:
            raise AssertionError(f'the bounded fetch no longer runs on a pg_yaap plan:\n{inner_plan}')
        assert_parity('bounded_portal_fetch_on_yaap_plan', f"SELECT {into_fn}();", check_yaap_explain=False)
        assert_parity('session_healthy_after_bounded_fetch', f"SELECT count(*) FROM {at};")
        cursor_script = (
            f"BEGIN; DECLARE c CURSOR FOR SELECT id FROM {at} ORDER BY id; FETCH 5 FROM c; FETCH 5 FROM c; CLOSE c; "
            f"DECLARE sc SCROLL CURSOR FOR SELECT id FROM {at} WHERE id <= 10 ORDER BY id; "
            f"FETCH FIRST FROM sc; FETCH LAST FROM sc; FETCH BACKWARD 2 FROM sc; CLOSE sc; COMMIT;"
        )
        expected_cursor = checked_sql(setup_prefix(workers=1, enabled=False) + cursor_script)
        for workers in (1, 4):
            actual_cursor = checked_sql(setup_prefix(workers=workers, enabled=True) + cursor_script)
            if actual_cursor != expected_cursor:
                raise AssertionError(
                    f'declared cursors differ between PG and YAAP (workers={workers}):\n{actual_cursor}\nvs\n{expected_cursor}'
                )
        print('[PASS] declared_cursors_forward_and_scroll', flush=True)

        # Batch 1-3 regression suite: state cleanup on failed portal, fast_default
        # attmissingval, unpopulated matview, wide string hash joins, UTF-8 prefix
        # slicing, distinct-over-aggregate, and clean pre-registration rejections
        # for unsupported subselect/limit/window/mark/outer-join shapes.
        miss_t = f'{SCHEMA}.audit_miss_def'
        mv_t = f'{SCHEMA}.audit_unpop_mv'
        wide_str_t = f'{SCHEMA}.audit_wide_str'
        utf_t = f'{SCHEMA}.audit_utf8_toast'
        ji_t = f'{SCHEMA}.audit_ji8'
        checked_sql(
            f"{off}"
            f"CREATE TABLE {miss_t} (id int);\n"
            f"INSERT INTO {miss_t} SELECT g FROM generate_series(1, 50) g;\n"
            f"ALTER TABLE {miss_t} ADD COLUMN m_int int DEFAULT 77;\n"
            f"ALTER TABLE {miss_t} ADD COLUMN m_txt text DEFAULT 'missing_def_ok';\n"
            f"CREATE MATERIALIZED VIEW {mv_t} AS SELECT id FROM {miss_t} WITH NO DATA;\n"
            f"CREATE TABLE {wide_str_t} AS SELECT g AS id, repeat('z', 320000) AS s FROM generate_series(1, 4) g;\n"
            f"CREATE TABLE {utf_t} (c text);\n"
            f"INSERT INTO {utf_t} VALUES (repeat(U&'\\2026', 4000));\n"
            f"CREATE TABLE {ji_t} (q1 bigint, q2 bigint);\n"
            f"INSERT INTO {ji_t} VALUES (123, 456), (123, 123);\n"
            f"ANALYZE {miss_t}, {wide_str_t}, {utf_t}, {ji_t};\n"
        )
        assert_parity('fast_default_attmissingval', f"SELECT id, m_int, m_txt FROM {miss_t} ORDER BY id;")
        assert_error_propagated('unpopulated_matview_errors', f"SELECT * FROM {mv_t};", '55000', 'has not been populated')
        assert_parity('wide_string_hash_join_320kb', f"SELECT length(max(s.s)) FROM {wide_str_t} a LEFT JOIN (SELECT id, coalesce(s, '') || '' AS s FROM {wide_str_t}) s USING (id);")
        assert_parity('utf8_prefix_slice_toast', f"SELECT substring(c FROM 1 FOR 1), octet_length(substring(c FROM 1 FOR 1)), left(c, 2) FROM {utf_t};")
        assert_parity('distinct_over_ungrouped_agg', f"SELECT DISTINCT max(q1) FROM {ji_t};")
        assert_parity(
            'interval_extract_epoch_scale',
            f"SELECT extract(epoch from ('2025-01-02 03:04:05'::timestamp - '2025-01-01 00:00:00'::timestamp))::numeric(18,3);",
            check_yaap_explain=False,
        )
        assert_pg_fallback_explain(
            'correlated_limit_without_partition_key_rejected',
            f"SELECT * FROM {ji_t} t1 LEFT JOIN (SELECT q1 AS x, 42 AS y FROM {ji_t} t2) ss ON t1.q2 = ss.x WHERE 1 = (SELECT 1 FROM {ji_t} t3 WHERE ss.y IS NOT NULL LIMIT 1) ORDER BY 1, 2, 3;",
        )
        assert_pg_fallback_explain(
            'scalar_sublink_non_unique_build_rejected',
            f"SELECT q1 FROM (WITH t_cte AS (SELECT * FROM {ji_t} t) SELECT q1, (SELECT q2 FROM t_cte WHERE t_cte.q1 = i8.q1) AS t_sub FROM {ji_t} i8) ss ORDER BY 1;",
        )
        assert_pg_fallback_explain(
            'nested_case_in_subquery_rejected_cleanly',
            f"SELECT * FROM {ji_t} WHERE (CASE WHEN q1 IN (SELECT q2 FROM {ji_t} a) THEN q1 ELSE NULL END) IN (SELECT q1 FROM {ji_t} b) ORDER BY 1, 2;",
        )
        assert_pg_fallback_explain(
            'window_non_const_lag_offset_rejected',
            f"SELECT lag(q1::int, q2::int, 0) OVER (PARTITION BY q2 ORDER BY q1) FROM {ji_t} ORDER BY 1;",
        )
        assert_pg_fallback_explain(
            'window_lead_default_scale_mismatch_rejected',
            f"SELECT lead(q1 * 2, 1, -1.4) OVER (PARTITION BY q2 ORDER BY q1) FROM {ji_t} ORDER BY 1;",
        )
        assert_pg_fallback_explain(
            'window_range_offset_frame_rejected',
            f"SELECT sum(q1) OVER (ORDER BY q2 RANGE BETWEEN 2::bigint PRECEDING AND 1::smallint PRECEDING) FROM {ji_t} ORDER BY 1;",
        )
        assert_pg_fallback_explain(
            'window_range_current_row_unbounded_following_rejected',
            f"SELECT sum(q1) OVER (ORDER BY q2 RANGE BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING) FROM {ji_t} ORDER BY 1;",
        )
        assert_pg_fallback_explain(
            'window_exclude_clause_rejected',
            f"SELECT sum(q1) OVER (ORDER BY q2 ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING EXCLUDE CURRENT ROW) FROM {ji_t} ORDER BY 1;",
        )
        assert_pg_fallback_explain(
            'having_exists_outer_agg_rejected',
            f"SELECT q1, sum(distinct q2) FROM {ji_t} GROUP BY GROUPING SETS ((q1, q2), (q1)) HAVING EXISTS (SELECT 1 FROM {ji_t} b WHERE sum(distinct {ji_t}.q2) = b.q2) ORDER BY 1, 2;",
        )
        assert_pg_fallback_explain(
            'lateral_subquery_rejected',
            f"SELECT a.q1, ss.x FROM {ji_t} a LEFT JOIN LATERAL (SELECT a.q2 + b.q1 AS x, b.q2 FROM {ji_t} b) ss ON a.q2 = ss.q2 ORDER BY 1, 2;",
        )
        assert_pg_fallback_explain(
            'non_equi_correlated_min_rejected',
            f"SELECT a.q1, (SELECT min(b.q2) FROM {ji_t} b WHERE b.q2 > a.q1) AS gt FROM {ji_t} a ORDER BY 1;",
        )
        assert_pg_fallback_explain(
            'non_equi_correlated_sum_in_subquery_rejected',
            f"SELECT q1, ss1 FROM (SELECT q1, (SELECT sum(b.q1) FROM {ji_t} b WHERE b.q1 >= a.q1) AS ss1 FROM {ji_t} a) ss ORDER BY 1;",
        )
        assert_parity(
            'union_all_except_order_by',
            f"SELECT q1 FROM {ji_t} UNION ALL SELECT q2 FROM {ji_t} EXCEPT SELECT q1 FROM {ji_t} ORDER BY 1;",
        )
        assert_parity(
            'paren_union_all_except_order_by',
            f"(((SELECT q1 FROM {ji_t} UNION ALL SELECT q2 FROM {ji_t}))) EXCEPT SELECT q1 FROM {ji_t} ORDER BY 1;",
        )
        assert_parity(
            'union_all_intersect_order_by',
            f"(SELECT q1 FROM {ji_t} UNION ALL SELECT q2 FROM {ji_t}) INTERSECT SELECT q1 FROM {ji_t} ORDER BY 1;",
        )
        dist_t = f'{SCHEMA}.audit_distinct_ord'
        checked_sql(
            f"{off}"
            f"CREATE TABLE {dist_t} (rowdt timestamp, attribute text);\n"
            f"INSERT INTO {dist_t} VALUES "
            f"('2003-03-01 00:00:00', 'temperature'), "
            f"('2003-03-01 00:00:00', 'temperature'), "
            f"('2003-03-02 00:00:00', 'test_result'), "
            f"('2003-03-01 00:00:00', 'volts');\n"
            f"ANALYZE {dist_t};\n"
        )
        assert_parity(
            'distinct_mixed_types_order_by_2',
            f"SELECT DISTINCT rowdt, attribute FROM {dist_t} ORDER BY 2, 1;",
        )
        assert_parity(
            'distinct_mixed_types_order_by_2_desc',
            f"SELECT DISTINCT rowdt, attribute FROM {dist_t} ORDER BY 2 DESC, 1 ASC;",
        )
        assert_parity(
            'distinct_same_types_order_by_2',
            f"SELECT DISTINCT q1, q2 FROM {ji_t} ORDER BY 2, 1;",
        )
        assert_parity(
            'distinct_same_types_order_by_2_desc',
            f"SELECT DISTINCT q1, q2 FROM {ji_t} ORDER BY 2 DESC, 1 ASC;",
        )
        # Failed portal / statement cleanup: division by zero must clean state_table so the next query works cleanly.
        assert_error_propagated('failed_statement_cleans_state', f"SELECT 1 / 0 FROM {ji_t};", '22012', 'division by zero')
        assert_parity('session_healthy_after_failed_portal', f"SELECT count(*) FROM {ji_t};")

        # Architecture review regressions (Step 1-5 coverage):
        # 1) 16-byte MIN_INT64 / MAX_INT64 state with INT64_MIN, INT64_MAX, and +/-infinity timestamps.
        mm_t = f'{SCHEMA}.arch_minmax_int64'
        mm_big_t = f'{SCHEMA}.arch_minmax_int64_big'
        checked_sql(
            f"{off}"
            f"CREATE TABLE {mm_t} (g int, x bigint, ts timestamp, tstz timestamptz);\n"
            f"INSERT INTO {mm_t} VALUES "
            f"(1, 9223372036854775807, 'infinity', 'infinity'), "
            f"(1, '-9223372036854775808'::bigint, '-infinity', '-infinity'), "
            f"(1, NULL, NULL, NULL), "
            f"(2, 42, '2025-01-01 00:00:00', '2025-01-01 00:00:00+00'), "
            f"(2, -7, '2024-01-01 00:00:00', '2024-01-01 00:00:00+00'), "
            f"(3, NULL, NULL, NULL);\n"
            f"ANALYZE {mm_t};\n"
            f"CREATE TABLE {mm_big_t} AS SELECT g, "
            f"CASE WHEN g % 3 = 0 THEN 9223372036854775807::bigint "
            f"WHEN g % 3 = 1 THEN '-9223372036854775808'::bigint ELSE NULL::bigint END AS x "
            f"FROM generate_series(1, 120) AS g;\n"
            f"ANALYZE {mm_big_t};\n"
        )
        assert_parity(
            'minmax_int64_bounds_ungrouped',
            f"SELECT MIN(x), MAX(x), MIN(ts), MAX(ts), MIN(tstz), MAX(tstz) FROM {mm_t};",
        )
        assert_parity(
            'minmax_int64_bounds_dense_grouped',
            f"SELECT g, MIN(x), MAX(x), MIN(ts), MAX(ts), MIN(tstz), MAX(tstz) FROM {mm_t} GROUP BY g ORDER BY g;",
        )
        assert_parity(
            'minmax_int64_bounds_hash_grouped',
            f"SELECT g, MIN(x), MAX(x) FROM {mm_big_t} GROUP BY g ORDER BY g;",
        )

        # 2) 3VL AND / OR short-circuiting with b=0 and NULLs.
        sc_t = f'{SCHEMA}.arch_short_circuit'
        checked_sql(
            f"{off}"
            f"CREATE TABLE {sc_t} (id int, b int, flag boolean);\n"
            f"INSERT INTO {sc_t} VALUES "
            f"(1, 0, false), (2, 0, NULL), (3, 2, true), (4, 5, false), (5, 0, true);\n"
            f"ANALYZE {sc_t};\n"
        )
        assert_parity(
            'short_circuit_select_exprs',
            f"SELECT id, (b <> 0 AND 100 / b > 1) AS c1, (b = 0 OR 100 / b > 1) AS c2, "
            f"CASE WHEN b = 0 THEN -1 ELSE 100 / b END AS c3 FROM {sc_t} ORDER BY id;",
        )
        assert_parity(
            'short_circuit_where_pred',
            f"SELECT id FROM {sc_t} WHERE (b <> 0 AND 100 / b > 10) OR (flag IS FALSE AND b = 0) ORDER BY id;",
        )
        assert_parity(
            'short_circuit_false_and_div0',
            f"SELECT id, (flag AND 100 / b > 10) AS res FROM {sc_t} WHERE id IN (1, 3, 4) ORDER BY id;",
        )
        assert_error_propagated(
            'short_circuit_null_and_div0_throws',
            f"SELECT id, (flag AND 100 / b > 10) AS res FROM {sc_t} WHERE id = 2;",
            '22012',
            'division by zero',
        )

        # 3) DOUBLE / REAL overflow, underflow, and NaN / 0 semantics.
        fl_t = f'{SCHEMA}.arch_float_sem'
        checked_sql(
            f"{off}"
            f"CREATE TABLE {fl_t} (id int, x double precision, y double precision, r real, zr real);\n"
            f"INSERT INTO {fl_t} VALUES "
            f"(1, 1e308, 1e308, 1.0, 2.0), "
            f"(2, 1e-300, 1e-300, 1.0, 2.0), "
            f"(3, 1e-300, 1e300, 1.0, 2.0), "
            f"(4, 'NaN'::double precision, 0.0::double precision, 'NaN'::real, 0.0::real);\n"
            f"ANALYZE {fl_t};\n"
        )
        assert_error_propagated('float8_add_overflow', f"SELECT x + y FROM {fl_t} WHERE id = 1;", '22003', 'out of range')
        assert_error_propagated('float8_mul_underflow', f"SELECT x * y FROM {fl_t} WHERE id = 2;", '22003', 'out of range')
        assert_error_propagated('float8_div_underflow', f"SELECT x / y FROM {fl_t} WHERE id = 3;", '22003', 'out of range')
        assert_error_propagated('float8_div_const_underflow', f"SELECT x / 1e300::double precision FROM {fl_t} WHERE id = 3;", '22003', 'out of range')
        assert_parity('float_nan_div_zero', f"SELECT id, x / y, r / zr FROM {fl_t} WHERE id = 4 ORDER BY id;")

        # 4) BOOL / SMALLINT / REAL IS [NOT] DISTINCT FROM.
        df_t = f'{SCHEMA}.arch_distinct_types'
        checked_sql(
            f"{off}"
            f"CREATE TABLE {df_t} (id int, b1 boolean, b2 boolean, s1 smallint, s2 smallint, f1 real, f2 real);\n"
            f"INSERT INTO {df_t} VALUES "
            f"(1, true, true, 10, 10, 1.5, 1.5), "
            f"(2, true, false, 10, 20, 1.5, 2.5), "
            f"(3, NULL, NULL, NULL, NULL, NULL, NULL), "
            f"(4, true, NULL, 10, NULL, 'NaN'::real, 'NaN'::real), "
            f"(5, NULL, false, NULL, 20, 'NaN'::real, NULL);\n"
            f"ANALYZE {df_t};\n"
        )
        assert_parity(
            'distinct_bool_smallint_real_proj',
            f"SELECT id, b1 IS DISTINCT FROM b2, b1 IS NOT DISTINCT FROM b2, "
            f"s1 IS DISTINCT FROM s2, s1 IS NOT DISTINCT FROM s2, "
            f"f1 IS DISTINCT FROM f2, f1 IS NOT DISTINCT FROM f2 FROM {df_t} ORDER BY id;",
        )
        assert_parity(
            'distinct_bool_smallint_real_where',
            f"SELECT id FROM {df_t} WHERE (b1 IS DISTINCT FROM b2) AND (f1 IS NOT DISTINCT FROM f2) ORDER BY id;",
        )

        # 5) Intra-expression CSE & >= 8-element IN / NOT IN const-set lowering.
        in_t = f'{SCHEMA}.arch_in_const_set'
        checked_sql(
            f"{off}"
            f"CREATE TABLE {in_t} (id int, big bigint, d numeric, d2 numeric(10, 2), t text, c char(8));\n"
            f"INSERT INTO {in_t} VALUES "
            f"(1, 10000000001, 1.25, 1.25, 'alpha', 'alpha   '), "
            f"(2, 10000000002, 'Infinity'::numeric, 2.50, 'beta', 'beta    '), "
            f"(3, 10000000003, 'NaN'::numeric, 3.75, 'gamma', 'gamma   '), "
            f"(4, 10000000099, 9.99, 9.99, 'other', 'other   '), "
            f"(5, NULL, NULL, NULL, NULL, NULL);\n"
            f"ANALYZE {in_t};\n"
        )
        assert_parity(
            'intra_expr_cse_case',
            f"SELECT id, CASE (id * 2 + 1) WHEN 3 THEN 100 WHEN 5 THEN 200 ELSE (id * 2 + 1) END AS v FROM {in_t} ORDER BY id;",
        )
        assert_parity(
            'in_const_set_where_and_proj',
            f"SELECT id, "
            f"big IN (10000000001, 10000000002, 10000000004, 10000000005, 10000000006, 10000000007, 10000000008, 10000000009) AS big_in, "
            f"big NOT IN (10000000001, 10000000002, 10000000004, 10000000005, 10000000006, 10000000007, 10000000008, NULL) AS big_notin_null, "
            f"d IN (1.25, 2.50, 3.75, 4.00, 5.00, 6.00, 7.00, 'Infinity'::numeric, 'NaN'::numeric) AS dec_in, "
            f"d2 IN (1.25, 2.50, 4.00, 5.00, 6.00, 7.00, 8.00, 9.00) AS dec2_in, "
            f"t IN ('alpha', 'beta', 'd', 'e', 'f', 'g', 'h', 'i') AS txt_in, "
            f"c IN ('alpha', 'delta', 'd', 'e', 'f', 'g', 'h', 'i') AS bp_in "
            f"FROM {in_t} ORDER BY id;",
        )
        assert_parity(
            'in_const_set_where_filter',
            f"SELECT id FROM {in_t} WHERE id <> 101 AND id <> 102 AND id <> 103 AND id <> 104 AND id <> 105 AND id <> 106 AND id <> 107 AND id <> 4 ORDER BY id;",
        )

        # 6) Non-UTF8 (SQL_ASCII) database fallback parity for text functions & LIKE/ILIKE.
        ascii_db = f'yaap_sql_ascii_{os.getpid()}'
        checked_sql(f"SET pg_yaap.enabled = off;\nDROP DATABASE IF EXISTS {ascii_db};\n")
        subprocess.run(
            [PSQL, '-X', '-U', PGUSER, '-h', PGHOST, '-p', PGPORT, '-d', PGDATABASE,
             '-v', 'ON_ERROR_STOP=1', '-c',
             f"CREATE DATABASE {ascii_db} ENCODING 'SQL_ASCII' LC_COLLATE 'C' LC_CTYPE 'C' TEMPLATE template0;"],
            check=True, text=True, capture_output=True, timeout=60,
        )
        try:
            def run_ascii_sql(sql, workers=4, enabled=True):
                res = subprocess.run(
                    [PSQL, '-X', '-U', PGUSER, '-h', PGHOST, '-p', PGPORT, '-d', ascii_db,
                     '-qAtF', '\t', '-v', 'ON_ERROR_STOP=1', '-P', 'pager=off'],
                    input=setup_prefix(workers=workers, enabled=enabled) + sql,
                    text=True, capture_output=True, timeout=60,
                )
                if res.returncode != 0:
                    raise RuntimeError(f'SQL_ASCII query failed:\n{res.stderr}\nSQL:\n{sql}')
                return res.stdout

            run_ascii_sql(
                "CREATE TABLE t_ascii (id int, s text);\n"
                "INSERT INTO t_ascii VALUES "
                "(1, convert_from(decode('8081', 'hex'), 'SQL_ASCII')), "
                "(2, '  abc  '), "
                "(3, 'ABcde'), "
                "(4, convert_from(decode('618062', 'hex'), 'SQL_ASCII'));\n"
                "ANALYZE t_ascii;\n",
                workers=1, enabled=False,
            )
            ascii_query = (
                "SELECT id, length(s), substr(s, 1, 2) = convert_from(decode('8081', 'hex'), 'SQL_ASCII'), "
                "s LIKE '__', s ILIKE 'ab%', "
                "encode(convert_to(replace(btrim(s), 'a', 'z'), 'SQL_ASCII'), 'hex'), "
                "substr(s, 1, 1) IN ('a', 'A', 'b', ' ') "
                "FROM t_ascii ORDER BY id;"
            )
            ascii_expected = run_ascii_sql(ascii_query, workers=1, enabled=False)
            for w in (1, 4):
                ascii_actual = run_ascii_sql(ascii_query, workers=w, enabled=True)
                if ascii_actual != ascii_expected:
                    raise AssertionError(
                        f'sql_ascii_fallback (workers={w}) mismatch:\n'
                        f'expected:\n{ascii_expected}\nactual:\n{ascii_actual}'
                    )
            print('[PASS] sql_ascii_fallback', flush=True)
        finally:
            subprocess.run(
                [PSQL, '-X', '-U', PGUSER, '-h', PGHOST, '-p', PGPORT, '-d', PGDATABASE,
                 '-v', 'ON_ERROR_STOP=1', '-c', f"DROP DATABASE IF EXISTS {ascii_db};"],
                check=False, text=True, capture_output=True, timeout=60,
            )

        # A3. Privileges of relations referenced from a lower query level: only
        # the top-level rangetable was checked, so a derived table, a CTE, a set
        # operation arm, a SubLink or a security_invoker view let a user read a
        # table it holds no privilege on.
        role = f'yaap_adapter_unpriv_{os.getpid()}'
        view = f'{SCHEMA}.audit_def_v'
        inv_view = f'{SCHEMA}.audit_inv_v'
        checked_sql(
            f"SET pg_yaap.enabled = off;\n"
            f"DROP ROLE IF EXISTS {role};\n"
            f"CREATE ROLE {role} NOLOGIN;\n"
            f"GRANT USAGE ON SCHEMA {SCHEMA} TO {role};\n"
            f"GRANT SELECT ON {adup} TO {role};\n"
            f"CREATE VIEW {view} AS SELECT id, txt FROM {at};\n"
            f"CREATE VIEW {inv_view} WITH (security_invoker) AS SELECT id, txt FROM {at};\n"
            f"GRANT SELECT ON {view}, {inv_view} TO {role};\n"
        )

        def run_as_role(script, enabled, workers):
            return setup_prefix(workers=workers, enabled=enabled) + f"SET ROLE {role};\n" + script + "\nRESET ROLE;\n"

        def assert_denied_everywhere(name, query, allowed_shape):
            """`query` must fail with 'permission denied' exactly like PostgreSQL,
            with pg_yaap off and on: it must never return rows.  `allowed_shape`
            is the same query shape over relations the role may read; it has to
            run on YAAP, proving the denied query reached YAAP too."""
            for enabled, workers in ((False, 1), (True, 1), (True, 4)):
                res = run_sql(run_as_role(query, enabled, workers))
                if res.returncode == 0:
                    raise AssertionError(
                        f'{name} (enabled={enabled}): query unexpectedly succeeded '
                        f'(privilege bypass?), stdout={res.stdout!r}\nSQL:\n{query}'
                    )
                if 'permission denied' not in res.stderr:
                    raise AssertionError(f'{name} (enabled={enabled}): unexpected error:\n{res.stderr}')
            shape_plan = checked_sql(
                setup_prefix(workers=4, enabled=True) + f"SET ROLE {role};\nEXPLAIN (COSTS OFF) {allowed_shape}\nRESET ROLE;\n"
            )
            if 'Planner: YAAP optimizer' not in shape_plan:
                raise AssertionError(f'{name}: the query shape did not reach YAAP, the check is vacuous:\n{shape_plan}')
            print(f'[PASS] {name}', flush=True)

        try:
            # A view the role may read keeps working (security definer view).
            definer_query = f"SELECT id, txt FROM {view} WHERE id <= 3 ORDER BY id;"
            reference_rows = checked_sql(run_as_role(definer_query, False, 4))
            for workers in (1, 4):
                secured_rows = checked_sql(run_as_role(definer_query, True, workers))
                if secured_rows != reference_rows:
                    raise AssertionError('security definer view results differ between PG and YAAP')
            print('[PASS] security_definer_view_still_readable', flush=True)

            assert_denied_everywhere('priv_direct_table', f"SELECT count(*) FROM {at};", f"SELECT count(*) FROM {adup};")
            assert_denied_everywhere(
                'priv_derived_table',
                f"SELECT * FROM (SELECT id, txt FROM {at}) s;",
                f"SELECT * FROM (SELECT g, txt FROM {adup}) s;",
            )
            assert_denied_everywhere(
                'priv_cte',
                f"WITH c AS (SELECT id FROM {at}) SELECT * FROM c;",
                f"WITH c AS (SELECT g FROM {adup}) SELECT * FROM c;",
            )
            assert_denied_everywhere(
                'priv_set_operation',
                f"SELECT id FROM {at} UNION ALL SELECT id FROM {at};",
                f"SELECT g FROM {adup} UNION ALL SELECT g FROM {adup};",
            )
            assert_denied_everywhere(
                'priv_scalar_sublink',
                f"SELECT (SELECT max(txt) FROM {at});",
                f"SELECT (SELECT max(txt) FROM {adup});",
            )
            assert_denied_everywhere(
                'priv_exists_sublink',
                f"SELECT id FROM {view} WHERE EXISTS (SELECT 1 FROM {at});",
                f"SELECT g FROM {adup} WHERE EXISTS (SELECT 1 FROM {adup});",
            )
            assert_denied_everywhere(
                'priv_security_invoker_view',
                f"SELECT id FROM {inv_view};",
                f"SELECT id FROM {view};",
            )
            assert_denied_everywhere(
                'priv_invoker_view_joined_to_definer_view',
                f"SELECT * FROM {view} d JOIN {inv_view} i USING (id);",
                f"SELECT * FROM {view} d JOIN {view} i USING (id);",
            )
        finally:
            # The role received grants on objects of the test schema, so drop
            # those objects first (this is the last section of the suite).
            checked_sql(f"RESET ROLE;\nSET pg_yaap.enabled = off;\nDROP SCHEMA IF EXISTS {SCHEMA} CASCADE;\nDROP ROLE IF EXISTS {role};\n")

        print('ALL core_host_adapter checks PASSED', flush=True)
    finally:
        checked_sql(f"SET pg_yaap.enabled = off;\nDROP SCHEMA IF EXISTS {SCHEMA} CASCADE;\n")


if __name__ == '__main__':
    main()
