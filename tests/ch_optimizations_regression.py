#!/usr/bin/env python3
"""Differential PostgreSQL 18 parity & plan verification suite for ClickHouse-inspired optimizations (Opts 1-6)."""

import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PSQL = os.environ.get('PSQL', 'psql')
LIBRARY = Path(os.environ.get('YAAP_LIBRARY', ROOT / 'build/pg_yaap.dylib')).resolve()
PGHOST = os.environ.get('PGHOST', '/tmp')
PGPORT = os.environ.get('PGPORT', '55891')
PGUSER = os.environ.get('PGUSER', 'postgres')
PGDATABASE = os.environ.get('PGDATABASE', 'postgres')
SCHEMA = f'yaap_ch_opt_test_{os.getpid()}'

BASE = [
    PSQL, '-X', '-U', PGUSER, '-h', PGHOST, '-p', PGPORT, '-d', PGDATABASE,
    '-qAtF', '\t', '-v', 'ON_ERROR_STOP=1', '-P', 'pager=off',
]


def quote(val):
    return "'" + str(val).replace("'", "''") + "'"


def checked_sql(sql, timeout=90, with_schema=True):
    effective_sql = f'SET search_path TO {SCHEMA}, public;\n{sql}' if with_schema else sql
    res = subprocess.run(BASE, input=effective_sql, text=True, capture_output=True, timeout=timeout)
    if res.returncode != 0:
        raise RuntimeError(f'psql failed:\n{res.stderr}\nSQL:\n{effective_sql}')
    return res.stdout


def setup_prefix(workers=4, enabled=True, jit=True):
    return (
        f"LOAD {quote(LIBRARY)};\n"
        f"SET search_path TO {SCHEMA}, public;\n"
        f"SET pg_yaap.enabled = {'on' if enabled else 'off'};\n"
        "SET pg_yaap.routing_mode = 'force';\n"
        "SET pg_yaap.numeric_mode = 'bounded';\n"
        f"SET pg_yaap.parallel_max_workers = {workers};\n"
        f"SET pg_yaap.jit = {'auto' if jit else 'off'};\n"
        "SET pg_yaap.memory_limit = '256MB';\n"
        "SET extra_float_digits = 3;\n"
        "SET statement_timeout = '45s';\n"
    )


def assert_parity(name, query, must_contain_explain=None, must_not_contain_explain=None):
    expected = checked_sql(setup_prefix(workers=1, enabled=False) + query)
    expl = checked_sql(setup_prefix(workers=4, enabled=True, jit=True) + 'EXPLAIN (COSTS OFF) ' + query)
    if 'Planner: YAAP optimizer' not in expl:
        raise AssertionError(f'{name}: query did not route to YAAP optimizer!\n{expl}')
    if must_contain_explain:
        for tok in must_contain_explain:
            if tok not in expl:
                raise AssertionError(f'{name}: EXPLAIN missing expected token {tok!r}:\n{expl}')
    if must_not_contain_explain:
        for tok in must_not_contain_explain:
            if tok in expl:
                raise AssertionError(f'{name}: EXPLAIN unexpectedly contained {tok!r}:\n{expl}')

    for jit in (True, False):
        for workers in (1, 4, 8):
            actual = checked_sql(setup_prefix(workers=workers, enabled=True, jit=jit) + query)
            if actual != expected:
                exp_lines = expected.splitlines()[:12]
                act_lines = actual.splitlines()[:12]
                raise AssertionError(
                    f'{name} MISMATCH (workers={workers}, jit={jit}):\n'
                    f'Expected ({len(expected.splitlines())} rows): {exp_lines}\n'
                    f'Actual   ({len(actual.splitlines())} rows): {act_lines}\n'
                    f'EXPLAIN:\n{expl}'
                )
    print(f'[PASS] {name}')


def main():
    checked_sql(f'DROP SCHEMA IF EXISTS {SCHEMA} CASCADE; CREATE SCHEMA {SCHEMA};', with_schema=False)
    try:
        checked_sql(f"""
        SET search_path TO {SCHEMA}, public;

        -- 1. Tables for Opt 2 + Opt 4 (1:16 fan-out Join + Dictionary binary/agg kernels)
        CREATE TABLE probe_items (
            id int NOT NULL,
            join_k int,
            a int,
            b int,
            dec64 numeric(12,2),
            dec128 numeric(28,4),
            dec_spec numeric(18,2),
            s1 text,
            s2 text
        );
        INSERT INTO probe_items
        SELECT
            g,
            (g % 250) + 1,
            CASE WHEN g % 11 = 0 THEN NULL ELSE (g % 97) - 48 END,
            CASE WHEN g % 13 = 0 THEN NULL ELSE (g % 53) + 1 END,
            CASE WHEN g % 7 = 0 THEN NULL ELSE ((g % 500) - 200)::numeric(12,2) / 10.0 END,
            CASE WHEN g % 9 = 0 THEN NULL ELSE ((g * 1000000000000::bigint) + g)::numeric(28,4) / 100.0 END,
            CASE
                WHEN g % 199 = 0 THEN 'NaN'::numeric(18,2)
                WHEN g % 11 = 0 THEN NULL
                ELSE (g % 1000)::numeric(18,2) / 10.0
            END,
            CASE WHEN g % 17 = 0 THEN NULL ELSE '   Alpha_' || (g % 200)::text || '_LongPayloadString  ' END,
            CASE WHEN g % 19 = 0 THEN NULL ELSE 'Suffix_' || (g % 31)::text END
        FROM generate_series(1, 6000) AS g;

        CREATE TABLE build_fanout (
            join_k int,
            small_cat smallint,
            med_cat int,
            weight int
        );
        INSERT INTO build_fanout
        SELECT
            ((g - 1) % 250) + 1,
            (g % 8)::smallint,
            (g % 180),
            (g % 29) - 10
        FROM generate_series(1, 4000) AS g;
        ANALYZE probe_items;
        ANALYZE build_fanout;

        -- 2. Tables for Opt 3 + Opt 5 (Skewed Agg + Agg Top-N Group-Key Bounded Prefix Pruning)
        CREATE TABLE agg_topn_tbl (
            id int,
            k_i4 int,
            k_i8_tie bigint,
            k_f8 float8,
            sub_k int,
            val bigint,
            dval numeric(14,2)
        );
        INSERT INTO agg_topn_tbl
        SELECT
            g,
            CASE WHEN g % 29 = 0 THEN NULL ELSE (g % 1500) - 750 END,
            -- Craft 64-bit integers that share identical upper 7 bytes and differ ONLY in the lowest byte!
            CASE
                WHEN g % 31 = 0 THEN NULL
                ELSE (1234567890123456::bigint & (~255::bigint)) + (g % 200)
            END,
            CASE
                WHEN g % 41 = 0 THEN NULL
                WHEN g % 43 = 0 THEN 'NaN'::float8
                WHEN g % 47 = 0 THEN 'Infinity'::float8
                WHEN g % 53 = 0 THEN '-Infinity'::float8
                WHEN g % 59 = 0 THEN '-0.0'::float8
                WHEN g % 61 = 0 THEN '0.0'::float8
                ELSE ((g % 1200) - 600)::float8 * 0.25
            END,
            g % 5,
            (g % 100) + 1,
            ((g % 400) - 150)::numeric(14,2) / 10.0
        FROM generate_series(1, 30000) AS g;
        ANALYZE agg_topn_tbl;

        -- 3. Wide Heap + External TOAST + Partitioned Dropped-Column Tables for Opt 6 (Top-N Late Materialization)
        CREATE TABLE wide_late_regular (
            id int NOT NULL,
            status int,
            sort_amt bigint,
            sort_f8 float8,
            eager_tag int,
            def_text text,
            def_toast text,
            def_num128 numeric(38,6),
            def_num_spec numeric
        );
        ALTER TABLE wide_late_regular ALTER COLUMN def_toast SET STORAGE EXTERNAL;

        INSERT INTO wide_late_regular
        SELECT
            g,
            g % 4,
            CASE WHEN g % 37 = 0 THEN NULL ELSE ((g * 7919) % 50000) - 25000 END,
            CASE WHEN g % 53 = 0 THEN 'NaN'::float8 ELSE ((g * 104729) % 40000)::float8 / 100.0 END,
            g % 17,
            CASE WHEN g % 11 = 0 THEN NULL ELSE 'order_note_' || g::text || '_' || repeat('x', 120) END,
            CASE WHEN g % 13 = 0 THEN NULL ELSE 'TOAST_HDR_' || g::text || '_' || repeat(md5(g::text), 220) END,
            CASE WHEN g % 7 = 0 THEN NULL ELSE ((g::numeric * 1000000000000000000::numeric) + g::numeric) / 1000000.0 END,
            CASE
                WHEN g % 23 = 0 THEN 'NaN'::numeric
                WHEN g % 29 = 0 THEN 'Infinity'::numeric
                WHEN g % 31 = 0 THEN '-Infinity'::numeric
                ELSE (g * 3.141)::numeric
            END
        FROM generate_series(1, 12000) AS g;
        ANALYZE wide_late_regular;

        -- Partitioned table with dropped & reordered columns across leaf partitions
        CREATE TABLE wide_late_part (
            id int NOT NULL,
            pkey int NOT NULL,
            sort_score bigint,
            filt_flag int,
            payload_a text,
            payload_toast text,
            payload_num numeric(30,4)
        ) PARTITION BY RANGE (pkey);

        CREATE TABLE wide_late_p1 PARTITION OF wide_late_part FOR VALUES FROM (0) TO (100);

        CREATE TABLE wide_late_p2_raw (
            dropped_before text,
            payload_toast text,
            id int NOT NULL,
            dropped_mid bigint,
            payload_num numeric(30,4),
            sort_score bigint,
            pkey int NOT NULL,
            filt_flag int,
            payload_a text
        );
        ALTER TABLE wide_late_p2_raw ALTER COLUMN payload_toast SET STORAGE EXTERNAL;
        ALTER TABLE wide_late_p2_raw DROP COLUMN dropped_before;
        ALTER TABLE wide_late_p2_raw DROP COLUMN dropped_mid;
        ALTER TABLE wide_late_part ATTACH PARTITION wide_late_p2_raw FOR VALUES FROM (100) TO (200);

        CREATE TABLE wide_late_p3 PARTITION OF wide_late_part FOR VALUES FROM (200) TO (300);
        ALTER TABLE wide_late_p3 ALTER COLUMN payload_toast SET STORAGE EXTERNAL;

        INSERT INTO wide_late_part
        SELECT
            g,
            g % 300,
            CASE WHEN g % 41 = 0 THEN NULL ELSE ((g * 6151) % 30000) END,
            g % 3,
            CASE WHEN g % 9 = 0 THEN NULL ELSE 'part_a_' || g::text || '_' || repeat('p', 90) END,
            CASE WHEN g % 15 = 0 THEN NULL ELSE 'PART_TOAST_' || g::text || '_' || repeat(md5((g * 3)::text), 210) END,
            CASE WHEN g % 11 = 0 THEN NULL ELSE ((g::numeric * 100000000000::numeric) + 77.125) END
        FROM generate_series(1, 9000) AS g;
        ANALYZE wide_late_part;
        """)

        # --- Opt 1: Multi-stage PREWHERE + throw-safety ---
        assert_parity(
            'opt1_multistage_prewhere_and_throw_safety',
            """
            SELECT id, status, sort_amt, length(def_toast)
            FROM wide_late_regular
            WHERE def_text LIKE '%order_note_1%'
              AND (1000 / (status + 1)) > 200
              AND status = 2
              AND sort_amt > 15000
            ORDER BY id;
            """
        )

        # --- Opt 2 + Opt 4: Dictionary-domain Unary + Binary + Single-State / PerfectHash / DenseSmall Aggs ---
        assert_parity(
            'opt4_single_state_agg_dict_const_flat_mixed',
            """
            SELECT
                COUNT(*),
                COUNT(p.a),
                COUNT(p.s1 || p.s2),
                SUM(p.a * p.b + 100),
                SUM(77),
                SUM(NULL::int),
                MIN(p.a - p.b),
                MAX(1000 - p.a),
                SUM(p.dec64 * 2),
                ROUND(AVG(p.dec64), 4),
                SUM(p.dec128),
                SUM(CASE WHEN p.a > p.b THEN length(btrim(lower(p.s1)) || '_' || p.s2) ELSE 0 END),
                SUM(b.weight)
            FROM probe_items p
            JOIN build_fanout b ON p.join_k = b.join_k;
            """
        )

        assert_parity(
            'opt4_perfect_hash_agg_dict_and_const_inputs',
            """
            SELECT
                b.small_cat,
                COUNT(*),
                COUNT(p.a),
                SUM(p.a * p.b),
                SUM(50),
                SUM(p.dec64),
                ROUND(AVG(p.dec64), 4),
                SUM(p.dec128),
                SUM(length(lower(p.s1) || p.s2))
            FROM probe_items p
            JOIN build_fanout b ON p.join_k = b.join_k
            GROUP BY b.small_cat
            ORDER BY b.small_cat;
            """
        )

        assert_parity(
            'opt4_dense_small_hash_agg_dict_and_const_inputs',
            """
            SELECT
                b.med_cat,
                COUNT(*),
                COUNT(p.b),
                SUM(p.a + p.b * 3),
                SUM(19),
                MIN(p.a * 2),
                MAX(p.b + 10),
                SUM(p.dec64),
                SUM(p.dec128)
            FROM probe_items p
            JOIN build_fanout b ON p.join_k = b.join_k
            GROUP BY b.med_cat
            ORDER BY b.med_cat;
            """
        )

        assert_parity(
            'opt4_decimal_special_nan_through_dict_join_agg',
            """
            SELECT
                b.small_cat,
                SUM(p.dec_spec),
                AVG(p.dec_spec),
                COUNT(p.dec_spec)
            FROM probe_items p
            JOIN build_fanout b ON p.join_k = b.join_k
            GROUP BY b.small_cat
            ORDER BY b.small_cat;
            """
        )

        # --- Opt 5: Agg + Top-N Group-Key Bounded Prefix Pruning ---
        for order_spec in (
            'ASC NULLS LAST',
            'ASC NULLS FIRST',
            'DESC NULLS LAST',
            'DESC NULLS FIRST',
        ):
            tag = order_spec.lower().replace(' ', '_')
            assert_parity(
                f'opt5_agg_topn_i4_{tag}',
                f"""
                SELECT k_i4, COUNT(*), SUM(val), SUM(dval)
                FROM agg_topn_tbl
                GROUP BY k_i4
                ORDER BY k_i4 {order_spec}
                LIMIT 25 OFFSET 5;
                """
            )
            assert_parity(
                f'opt5_agg_topn_f8_specials_{tag}',
                f"""
                SELECT k_f8, COUNT(*), SUM(val)
                FROM agg_topn_tbl
                GROUP BY k_f8
                ORDER BY k_f8 {order_spec}
                LIMIT 18 OFFSET 2;
                """
            )

        # Low-byte tie collision test on nullable BIGINT (1B null tag + upper 7B prefix identical across 200 groups!)
        assert_parity(
            'opt5_agg_topn_nullable_bigint_low_byte_prefix_ties',
            """
            SELECT k_i8_tie, COUNT(*), SUM(val)
            FROM agg_topn_tbl
            GROUP BY k_i8_tie
            ORDER BY k_i8_tie ASC NULLS LAST
            LIMIT 30 OFFSET 10;
            """
        )

        # Multi-key GROUP BY (k_i4, sub_k) ordered by leading k_i4 + aggregate tiebreaker
        assert_parity(
            'opt5_agg_topn_multikey_group_leading_order',
            """
            SELECT k_i4, sub_k, COUNT(*), SUM(val) AS sv
            FROM agg_topn_tbl
            GROUP BY k_i4, sub_k
            ORDER BY k_i4 ASC NULLS LAST, sv DESC, sub_k ASC
            LIMIT 35 OFFSET 7;
            """
        )

        # Join upstream of Agg + Top-N (tests SEQ_SCAN + INNER JOIN + HASH_AGG group-key bound)
        assert_parity(
            'opt5_agg_topn_over_inner_join',
            """
            SELECT a.k_i4, COUNT(*), SUM(a.val + b.weight)
            FROM agg_topn_tbl a
            JOIN build_fanout b ON (a.id % 250) + 1 = b.join_k
            WHERE a.k_i4 IS NOT NULL
            GROUP BY a.k_i4
            ORDER BY a.k_i4 DESC
            LIMIT 20;
            """
        )

        # Safety: HAVING filter MUST NOT prematurely prune later groups when early groups fail HAVING!
        assert_parity(
            'opt5_agg_topn_having_safety_guard',
            """
            SELECT k_i4, COUNT(*) AS cnt, SUM(val) AS sv
            FROM agg_topn_tbl
            WHERE k_i4 IS NOT NULL
            GROUP BY k_i4
            HAVING SUM(val) > 1300
            ORDER BY k_i4 ASC
            LIMIT 15;
            """
        )

        # Safety: FETCH FIRST ... WITH TIES on Agg + Top-N
        assert_parity(
            'opt5_agg_topn_with_ties_safety',
            """
            SELECT k_i4, sub_k, SUM(val)
            FROM agg_topn_tbl
            WHERE k_i4 IS NOT NULL
            GROUP BY k_i4, sub_k
            ORDER BY k_i4 ASC
            FETCH FIRST 12 ROWS WITH TIES;
            """
        )

        # --- Opt 6: Cross-Pipeline Top-N Late Materialization (SeqScan -> [Filter] -> TopN -> ExecHeapFetch) ---
        assert_parity(
            'opt6_late_materialization_regular_toast_and_specials',
            """
            SELECT id, status, sort_amt, def_text, md5(def_toast), def_num128, def_num_spec
            FROM wide_late_regular
            WHERE status IN (1, 3)
            ORDER BY sort_amt DESC NULLS LAST, id ASC
            LIMIT 40 OFFSET 10;
            """,
            must_contain_explain=['TOP_N', 'HEAP_FETCH']
        )

        assert_parity(
            'opt6_late_materialization_regular_no_filter_float_nan_ties',
            """
            SELECT id, sort_f8, eager_tag, length(def_toast), right(def_toast, 32), def_num128
            FROM wide_late_regular
            ORDER BY sort_f8 ASC NULLS FIRST, id DESC
            LIMIT 35;
            """,
            must_contain_explain=['TOP_N', 'HEAP_FETCH']
        )

        assert_parity(
            'opt6_late_materialization_with_ties',
            """
            SELECT id, sort_amt, def_text, left(def_toast, 48), def_num_spec
            FROM wide_late_regular
            WHERE sort_amt IS NOT NULL
            ORDER BY (sort_amt / 100) DESC, id ASC
            FETCH FIRST 20 ROWS WITH TIES;
            """,
            must_contain_explain=['TOP_N', 'HEAP_FETCH']
        )

        # Partitioned table with dropped & reordered leaf columns + external TOAST!
        assert_parity(
            'opt6_late_materialization_partitioned_dropped_reordered_cols_and_toast',
            """
            SELECT id, pkey, sort_score, payload_a, md5(payload_toast), length(payload_toast), payload_num
            FROM wide_late_part
            WHERE filt_flag <> 0
            ORDER BY sort_score DESC NULLS LAST, id ASC
            LIMIT 50 OFFSET 5;
            """,
            must_contain_explain=['TOP_N', 'HEAP_FETCH']
        )

        # Review hardening tests:
        # 1) Opt 1 PREWHERE on a table whose leading column is TEXT (non-fixed prefix)
        checked_sql("""
            CREATE TABLE prewhere_leading_text (
                tag text,
                status int4,
                amount int4,
                payload text
            );
            INSERT INTO prewhere_leading_text
            SELECT
                'row_' || g,
                g % 10,
                g % 1000,
                CASE WHEN g % 37 = 0 THEN repeat('refund_hit_', 20) ELSE repeat('normal_', 20) END
            FROM generate_series(1, 20000) g;
            ANALYZE prewhere_leading_text;
        """)
        assert_parity(
            'review_prewhere_leading_text_column',
            """
            SELECT count(*), sum(amount), count(tag)
            FROM prewhere_leading_text
            WHERE status = 3 AND amount > 200 AND payload ILIKE '%refund_hit%';
            """
        )

        # 2) Opt 2/4 Constant-vector projection feeding single-state & grouped aggregates
        assert_parity(
            'review_constant_vector_projection_into_single_state_and_grouped_agg',
            """
            SELECT count(*), sum(c1), sum(c2), min(c1), max(c3), count(c_null)
            FROM (
                SELECT 7::int4 AS c1, (10 + 5)::int8 AS c2, 42::int4 AS c3, NULL::int4 AS c_null
                FROM prewhere_leading_text
                WHERE status < 5
            ) s;
            """
        )

        # 3) Opt 3 + Opt 5 interaction: reverse-ordered high-cardinality stream forcing freeze/bypass + continuous TopN tightening
        checked_sql("""
            CREATE TABLE agg_topn_reverse_highcard (
                k int4,
                v int4
            );
            INSERT INTO agg_topn_reverse_highcard
            SELECT (100000 - (g / 2))::int4, (g % 17)::int4
            FROM generate_series(1, 120000) g;
            ANALYZE agg_topn_reverse_highcard;
        """)
        assert_parity(
            'review_opt3_opt5_reverse_stream_continuous_tightening',
            """
            SELECT k, count(*), sum(v)
            FROM agg_topn_reverse_highcard
            GROUP BY k
            ORDER BY k ASC
            LIMIT 40;
            """
        )

        # 4) Review round 3: unkeyed COUNT(DISTINCT ...) over DICTIONARY & CONSTANT string columns
        #    (covers empty strings '', NULLs, <=12B inline strings, and >12B external strings)
        checked_sql("""
            CREATE TABLE dict_distinct_dim (
                id int4 PRIMARY KEY,
                s text,
                v int4
            );
            INSERT INTO dict_distinct_dim VALUES
                (0, '', 10),
                (1, NULL, 20),
                (2, 'short_a', 30),
                (3, 'short_b', 40),
                (4, 'external_long_dictionary_string_alpha_12345', 50),
                (5, 'external_long_dictionary_string_beta_67890', 60),
                (6, '', 70),
                (7, '   trimmed_external_long_string_value   ', 80);
            CREATE TABLE dict_distinct_fact (
                id int4,
                pad int4
            );
            INSERT INTO dict_distinct_fact
            SELECT (g % 8)::int4, g::int4
            FROM generate_series(1, 12000) g;
            ANALYZE dict_distinct_dim;
            ANALYZE dict_distinct_fact;
        """)
        assert_parity(
            'review_unkeyed_count_distinct_on_join_dictionary_strings',
            """
            SELECT count(DISTINCT d.s)
            FROM dict_distinct_fact f
            JOIN dict_distinct_dim d ON f.id = d.id;
            """
        )
        assert_parity(
            'review_unkeyed_count_distinct_on_projected_dictionary_strings',
            """
            SELECT count(DISTINCT upper(btrim(d.s)))
            FROM dict_distinct_fact f
            JOIN dict_distinct_dim d ON f.id = d.id;
            """
        )
        assert_parity(
            'review_unkeyed_count_distinct_on_constant_empty_and_nonempty_strings',
            """
            SELECT
                (SELECT count(DISTINCT ''::text) FROM dict_distinct_fact WHERE pad <= 3000) AS c_empty,
                (SELECT count(DISTINCT 'const_long_dictionary_test_string_12345'::text) FROM dict_distinct_fact WHERE pad <= 3000) AS c_nonempty,
                (SELECT count(DISTINCT NULL::text) FROM dict_distinct_fact WHERE pad <= 3000) AS c_null;
            """
        )

        # 5) Review round 3: multi-step chained dictionary-domain expressions recycling scratch slots
        assert_parity(
            'review_chained_dictionary_domain_scratch_slot_reuse',
            """
            SELECT
                count(*),
                count(DISTINCT upper(btrim(d.s || '_tail'))),
                sum(((d.v + 7) * 3) - (d.v - 5))
            FROM dict_distinct_fact f
            JOIN dict_distinct_dim d ON f.id = d.id;
            """
        )

        print('=== ALL CH OPTIMIZATIONS (OPTS 1-6) DIFFERENTIAL PARITY CHECKS PASSED ===')
    finally:
        checked_sql(f'DROP SCHEMA IF EXISTS {SCHEMA} CASCADE;', with_schema=False)


if __name__ == '__main__':
    main()
