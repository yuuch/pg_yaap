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
PSQL = os.environ.get('PSQL', '/Users/chenyunwen/proj/postgres/installed-bench/bin/psql')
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
        has_state_or_worker = (expected_sqlstate in err) or ('pg_yaap worker reported failure' in err)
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

        print('ALL core_host_adapter checks PASSED', flush=True)
    finally:
        checked_sql(f"SET pg_yaap.enabled = off;\nDROP SCHEMA IF EXISTS {SCHEMA} CASCADE;\n")


if __name__ == '__main__':
    main()
