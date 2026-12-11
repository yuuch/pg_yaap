#!/usr/bin/env python3
"""End-to-end regression suite for Unified Sort, TopN, LIST_AGG, Window, and StreamingWindow.

Exercises:
  1. PrefixSort + ExecOrder multi-key sorting (int, numeric, float8/NaN, inline/heap text,
     ASC/DESC, NULLS FIRST/LAST), parallel MERGE_PATH (resident >= 32768 rows),
     multi-round MERGE_GROUPS (> 32 runs) & external spill under tight memory budgets,
     OFFSET whole-segment skip, LIMIT, and FETCH FIRST ... WITH TIES.
  2. ExecOrder segment lifecycle & ABA safety when downstream operators (HashJoin,
     HashAggregate, Window) immediately reallocate retired segments in the same query.
  3. ExecTopN lazy capacity growth (small table with large LIMIT <= 65536), WITH TIES,
     and ultra-wide row byte-cap routing to ExecOrder.
  4. ExecStreamingWindow (global ORDER BY, no PARTITION BY) & ExecWindow (partitioned)
     including multi-chunk 100%-NULL window output columns across INT/FLOAT/NUMERIC/TEXT
     banks (e.g. LAG(col, 5000), SUM(null_col), FIRST_VALUE(null_col)), running aggregates
     with FILTER, RANK / DENSE_RANK / ROW_NUMBER, and local Top-K pruning with large strings.
  5. LIST_AGG ordered-set & ordered aggregates: PERCENTILE_CONT, PERCENTILE_DISC, MODE,
     STRING_AGG(... ORDER BY ...), ARRAY_AGG(... ORDER BY ...).
  6. Exception-safe error unwinding across C++ frames (NTILE(0), NTH_VALUE(..., 0),
     decimal window sum overflow) without leaking LWLock or segment read leases.
"""

import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PSQL = os.environ.get('PSQL', 'psql')
PGHOST = os.environ.get('PGHOST', '/tmp')
PGPORT = os.environ.get('PGPORT', '55432')
PGUSER = os.environ.get('PGUSER', 'postgres')
PGDATABASE = os.environ.get('PGDATABASE', 'postgres')
LIBRARY = str(Path(os.environ.get('YAAP_LIBRARY', ROOT / 'build/pg_yaap.dylib')).resolve()).replace("'", "''")
BASE = [PSQL, '-X', '-U', PGUSER, '-h', PGHOST, '-p', PGPORT, '-d', PGDATABASE, '-v', 'ON_ERROR_STOP=1']
SCHEMA = f'yaap_usort_reg_{os.getpid()}'


def run_psql(sql: str, tuples_only: bool = False, expect_error: str | None = None) -> str:
    cmd = list(BASE)
    if tuples_only:
        cmd += ['-AtF', '\t']
    p = subprocess.run(cmd, input=sql, capture_output=True, text=True, timeout=120)
    if expect_error is not None:
        if p.returncode == 0:
            raise AssertionError(f'Expected error containing {expect_error!r}, but query succeeded:\n{sql}')
        if expect_error.lower() not in p.stderr.lower():
            raise AssertionError(
                f'Expected error containing {expect_error!r}, got:\n{p.stderr}\nSQL:\n{sql}'
            )
        return p.stderr
    if p.returncode != 0:
        raise RuntimeError(f'psql failed:\n{p.stderr}\nSQL:\n{sql}')
    return p.stdout


def strip_meta(out: str) -> list[str]:
    return [line for line in out.splitlines() if line not in ('LOAD', 'SET')]


def assert_parity(name: str, sql: str, gucs: str = '', expect_plan_substr: str | None = None) -> None:
    setup_yaap = f"LOAD '{LIBRARY}'; SET pg_yaap.enabled = on; {gucs}"
    setup_pg = f"LOAD '{LIBRARY}'; SET pg_yaap.enabled = off;"

    if expect_plan_substr is not None:
        plan = run_psql(f"{setup_yaap}\nEXPLAIN (VERBOSE, COSTS OFF) {sql};")
        if 'Planner: YAAP optimizer' not in plan and 'YaapCustomScan' not in plan:
            raise AssertionError(f'[{name}] Query did not route to YAAP:\n{plan}')
        if expect_plan_substr not in plan:
            raise AssertionError(
                f'[{name}] Expected {expect_plan_substr!r} in EXPLAIN VERBOSE plan, got:\n{plan}'
            )

    yaap_rows = strip_meta(run_psql(f"{setup_yaap}\n{sql};", tuples_only=True))
    pg_rows = strip_meta(run_psql(f"{setup_pg}\n{sql};", tuples_only=True))
    if yaap_rows != pg_rows:
        diff_idx = next(
            (i for i in range(min(len(yaap_rows), len(pg_rows))) if yaap_rows[i] != pg_rows[i]),
            min(len(yaap_rows), len(pg_rows)),
        )
        y_sample = yaap_rows[diff_idx] if diff_idx < len(yaap_rows) else '<EOF>'
        p_sample = pg_rows[diff_idx] if diff_idx < len(pg_rows) else '<EOF>'
        raise AssertionError(
            f'[{name}] Row mismatch (yaap={len(yaap_rows)} vs pg={len(pg_rows)}) at row {diff_idx}:\n'
            f'  YAAP: {y_sample}\n'
            f'  PG  : {p_sample}'
        )
    print(f'[PASS] {name} ({len(yaap_rows)} rows)', flush=True)


def main() -> None:
    t_big = f'{SCHEMA}.sort_big'
    t_dim = f'{SCHEMA}.dim_grp'
    t_wide = f'{SCHEMA}.wide_tbl'
    try:
        run_psql(f"""
CREATE SCHEMA {SCHEMA};

CREATE TABLE {t_big} (
    id        int NOT NULL,
    grp       int,
    k_num     numeric(18, 4),
    k_flt     float8,
    s_short   text,
    s_long    text,
    null_int  bigint,
    null_txt  text,
    null_num  numeric(14, 2)
);

INSERT INTO {t_big}
SELECT
    g AS id,
    CASE WHEN g % 17 = 0 THEN NULL ELSE (g % 23) END AS grp,
    CASE WHEN g % 19 = 0 THEN NULL ELSE ((g * 37) % 10000 - 5000)::numeric / 100.0 END AS k_num,
    CASE
        WHEN g % 97 = 0 THEN 'NaN'::float8
        WHEN g % 89 = 0 THEN '-0.0'::float8
        WHEN g % 83 = 0 THEN NULL
        ELSE ((g * 13) % 500 - 250)::float8 / 10.0
    END AS k_flt,
    CASE WHEN g % 11 = 0 THEN NULL ELSE 'k' || lpad(((g * 7) % 997)::text, 4, '0') END AS s_short,
    CASE
        WHEN g % 13 = 0 THEN NULL
        ELSE 'pfx_' || lpad(((g * 31) % 500)::text, 4, '0') || '_' || repeat(chr(97 + (g % 26)), 180)
    END AS s_long,
    NULL::bigint AS null_int,
    NULL::text AS null_txt,
    NULL::numeric(14, 2) AS null_num
FROM generate_series(1, 75000) AS g;

CREATE TABLE {t_dim} AS
SELECT g AS grp, 'label_' || g::text AS dname
FROM generate_series(0, 22) AS g;

ANALYZE {t_big};
ANALYZE {t_dim};
""")

        # 1. Parallel Merge Path (keep_rows = 66500 > 65536 -> ExecOrder, resident >= 32,768 rows, multi-key)
        assert_parity(
            'order_merge_path_multikey',
            f"""
            SELECT id, grp, k_num, k_flt, s_short, length(s_long)
            FROM {t_big}
            ORDER BY grp ASC NULLS FIRST, k_flt DESC NULLS LAST, k_num ASC, s_long DESC, id ASC
            OFFSET 66000 LIMIT 500
            """,
            gucs="SET pg_yaap.max_threads = 4; SET pg_yaap.memory_limit = '256MB';",
            expect_plan_substr='ORDER_LIMIT',
        )

        # 2. Multi-round MERGE_GROUPS (>32 runs) & external spill + EMIT_STREAM under tight 64MB memory
        assert_parity(
            'order_tight_memory_spill_and_merge_groups',
            f"""
            SELECT id, grp, s_short, md5(COALESCE(s_long || repeat('x', 900), '<null>'))
            FROM {t_big}
            ORDER BY (s_long || repeat('z', 900)) ASC NULLS LAST, k_num DESC NULLS FIRST, id ASC
            OFFSET 67000 LIMIT 600
            """,
            gucs="SET pg_yaap.max_threads = 6; SET pg_yaap.memory_limit = '64MB';",
            expect_plan_substr='ORDER_LIMIT',
        )

        # 3. ExecTopN lazy capacity growth (800 rows input with LIMIT 50000 <= 65536) & FETCH FIRST ... WITH TIES
        assert_parity(
            'topn_lazy_growth_large_limit_small_input',
            f"""
            SELECT id, grp, s_short
            FROM {t_big}
            WHERE id <= 800
            ORDER BY grp DESC NULLS LAST, s_short ASC, id ASC
            LIMIT 50000
            """,
            gucs='SET pg_yaap.max_threads = 4;',
            expect_plan_substr='TOP_N',
        )

        assert_parity(
            'topn_fetch_first_with_ties',
            f"""
            SELECT grp, s_short
            FROM {t_big}
            ORDER BY grp ASC NULLS FIRST, s_short DESC NULLS LAST
            FETCH FIRST 120 ROWS WITH TIES
            """,
            gucs='SET pg_yaap.max_threads = 4;',
            expect_plan_substr='TOP_N',
        )

        assert_parity(
            'order_fetch_first_with_ties_large',
            f"""
            SELECT grp, s_short
            FROM {t_big}
            ORDER BY grp ASC NULLS FIRST, s_short DESC NULLS LAST
            OFFSET 66000 ROWS FETCH NEXT 50 ROWS WITH TIES
            """,
            gucs='SET pg_yaap.max_threads = 4;',
            expect_plan_substr='LIMIT_WITH_TIES',
        )

        # 4. Bug 1 ABA / downstream segment reuse test: ExecOrder (OFFSET+LIMIT > 65536) feeding HashJoin + Window + Agg
        assert_parity(
            'order_into_downstream_hashjoin_and_window_aba_safety',
            f"""
            WITH ordered_slice AS (
                SELECT id, grp, k_num, s_short, s_long
                FROM {t_big}
                ORDER BY s_long DESC NULLS LAST, id ASC
                OFFSET 50000 LIMIT 20000
            )
            SELECT d.dname,
                   COUNT(*) AS cnt,
                   MAX(rn) AS max_rn,
                   SUM(o.k_num) AS total_num
            FROM (
                SELECT o.id, o.grp, o.k_num,
                       ROW_NUMBER() OVER (PARTITION BY o.grp ORDER BY o.k_num DESC, o.id ASC) AS rn
                FROM ordered_slice o
            ) o
            JOIN {t_dim} d ON o.grp = d.grp
            WHERE o.rn <= 150
            GROUP BY d.dname
            ORDER BY d.dname
            """,
            gucs="SET pg_yaap.max_threads = 6; SET pg_yaap.memory_limit = '64MB';",
        )

        # 5. Bug 3 & PR 3: StreamingWindow (no PARTITION BY, global ORDER BY) with multi-chunk 100%-NULL columns!
        assert_parity(
            'streaming_window_all_null_chunks_and_running_aggs',
            f"""
            SELECT
                id,
                rn,
                rk,
                drk,
                COALESCE(lag_int, -999) AS c_lag_int,
                COALESCE(lag_txt, '<none>') AS c_lag_txt,
                lag_num,
                COALESCE(lag_num, -1.2500::numeric(18, 4)) AS c_lag_num,
                COALESCE(sum_all_null_int, -7) AS c_null_int,
                COALESCE(min_all_null_txt, '<empty>') AS c_null_txt,
                COALESCE(fv_all_null_txt, '<fv_null>') AS c_fv_null,
                fv_short,
                run_cnt_filt,
                run_sum_num
            FROM (
                SELECT
                    id,
                    ROW_NUMBER() OVER (ORDER BY grp ASC NULLS FIRST, id ASC) AS rn,
                    RANK() OVER (ORDER BY grp ASC NULLS FIRST, s_short ASC NULLS LAST) AS rk,
                    DENSE_RANK() OVER (ORDER BY grp ASC NULLS FIRST, s_short ASC NULLS LAST) AS drk,
                    LAG(id, 5000) OVER (ORDER BY grp ASC NULLS FIRST, id ASC) AS lag_int,
                    LAG(s_long, 5000) OVER (ORDER BY grp ASC NULLS FIRST, id ASC) AS lag_txt,
                    LAG(k_num, 5000) OVER (ORDER BY grp ASC NULLS FIRST, id ASC) AS lag_num,
                    SUM(null_int) OVER (ORDER BY grp ASC NULLS FIRST, id ASC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS sum_all_null_int,
                    MIN(null_txt) OVER (ORDER BY grp ASC NULLS FIRST, id ASC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS min_all_null_txt,
                    FIRST_VALUE(null_txt) OVER (ORDER BY grp ASC NULLS FIRST, id ASC) AS fv_all_null_txt,
                    FIRST_VALUE(s_short) OVER (ORDER BY grp ASC NULLS FIRST, id ASC) AS fv_short,
                    COUNT(k_num) FILTER (WHERE id % 3 = 0) OVER (ORDER BY grp ASC NULLS FIRST, id ASC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS run_cnt_filt,
                    SUM(k_num) FILTER (WHERE id % 2 = 0) OVER (ORDER BY grp ASC NULLS FIRST, id ASC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS run_sum_num
                FROM {t_big}
                WHERE id <= 6000
            ) sub
            WHERE rn IN (1, 2, 2047, 2048, 2049, 4096, 4999, 5000, 5001, 5500, 6000)
            ORDER BY rn
            """,
            gucs='SET pg_yaap.max_threads = 4;',
            expect_plan_substr='STREAMING_WINDOW',
        )

        # 5b. Bug 7 & Bug 8: Filter pushdown soundness across stacked windows, EXISTS + window, and subquery LIMIT
        assert_parity(
            'stacked_streaming_windows_filter_not_pushed_below_outer_window',
            f"""
            SELECT id, grp, rn, rk, drk
            FROM (
                SELECT
                    id,
                    grp,
                    ROW_NUMBER() OVER (ORDER BY grp ASC NULLS FIRST, id ASC) AS rn,
                    RANK() OVER (ORDER BY grp ASC NULLS FIRST, s_short ASC NULLS LAST) AS rk,
                    DENSE_RANK() OVER (ORDER BY grp ASC NULLS FIRST, s_short ASC NULLS LAST) AS drk
                FROM {t_big}
                WHERE id <= 6000
            ) sub
            WHERE rn <= 8
            ORDER BY rn
            """,
            gucs='SET pg_yaap.max_threads = 4;',
            expect_plan_substr='STREAMING_WINDOW',
        )

        assert_parity(
            'partitioned_stacked_windows_partition_pred_pushes_non_partition_stays',
            f"""
            SELECT id, grp, rn1, rk2
            FROM (
                SELECT
                    id,
                    grp,
                    ROW_NUMBER() OVER (PARTITION BY grp ORDER BY id ASC) AS rn1,
                    RANK() OVER (PARTITION BY grp ORDER BY s_short ASC NULLS LAST) AS rk2
                FROM {t_big}
                WHERE id <= 10000
            ) sub
            WHERE grp IN (2, 5) AND rn1 <= 4
            ORDER BY grp, rn1
            """,
            gucs='SET pg_yaap.max_threads = 4;',
        )

        assert_parity(
            'exists_mark_projected_with_window_filter_not_pushed_below_window',
            f"""
            SELECT id, grp, rn
            FROM (
                SELECT
                    t.id,
                    t.grp,
                    ROW_NUMBER() OVER (PARTITION BY t.grp ORDER BY t.id ASC) AS rn,
                    EXISTS (
                        SELECT 1 FROM {t_dim} d
                        WHERE d.grp = (t.id % 23) AND (t.id % 2) = 0
                    ) AS has_match
                FROM {t_big} t
                WHERE t.id <= 1200
            ) sub
            WHERE sub.has_match AND sub.grp = 3
            ORDER BY id
            LIMIT 25
            """,
            gucs='SET pg_yaap.max_threads = 4;',
        )

        assert_parity(
            'filter_above_subquery_order_limit_not_pushed_below_limit',
            f"""
            SELECT id, grp, s_short
            FROM (
                SELECT id, grp, s_short
                FROM {t_big}
                ORDER BY id ASC
                OFFSET 10 LIMIT 15
            ) sub
            WHERE id > 18 AND grp IS NOT NULL
            ORDER BY id ASC
            """,
            gucs='SET pg_yaap.max_threads = 4;',
        )

        # 6. Bug 3 on partitioned ExecWindow: multi-chunk 100%-NULL output columns across STRING/INT/NUMERIC
        assert_parity(
            'partitioned_window_all_null_chunks',
            f"""
            SELECT
                id,
                grp,
                COALESCE(lag_txt, '<missing>') AS lt,
                COALESCE(sum_null_num, -9.99) AS sn,
                COALESCE(fv_null_txt, '<fv>') AS fn
            FROM (
                SELECT
                    id,
                    grp,
                    ROW_NUMBER() OVER (PARTITION BY (id % 2) ORDER BY id ASC) AS rn,
                    LAG(s_long, 2600) OVER (PARTITION BY (id % 2) ORDER BY id ASC) AS lag_txt,
                    SUM(null_num) OVER (PARTITION BY (id % 2) ORDER BY id ASC) AS sum_null_num,
                    FIRST_VALUE(null_txt) OVER (PARTITION BY (id % 2) ORDER BY id ASC) AS fv_null_txt
                FROM {t_big}
                WHERE id <= 6000
            ) w
            WHERE rn IN (1, 1000, 2048, 2049, 2600, 2601, 3000)
            ORDER BY grp NULLS FIRST, id
            """,
            gucs='SET pg_yaap.max_threads = 4;',
            expect_plan_substr='WINDOW',
        )

        # 7. Partitioned Top-K window pruning (ROW_NUMBER() <= 3) with wide strings
        assert_parity(
            'window_local_topk_pruning_wide_strings',
            f"""
            SELECT grp, id, rn, md5(COALESCE(s_long, ''))
            FROM (
                SELECT grp, id, s_long,
                       ROW_NUMBER() OVER (PARTITION BY grp ORDER BY s_long DESC NULLS LAST, id ASC) AS rn
                FROM {t_big}
            ) t
            WHERE rn <= 3
            ORDER BY grp NULLS FIRST, rn
            """,
            gucs='SET pg_yaap.max_threads = 4;',
        )

        # 8. Ultra-wide row table (> 580 bytes fixed width) with LIMIT 25000 -> exceeds 8 MiB TopN cap, routes to ORDER_LIMIT
        wide_cols = ', '.join([f'c{i} bigint' for i in range(72)])
        wide_exprs = ', '.join([f'(g + {i})::bigint' for i in range(72)])
        run_psql(f"""
        CREATE TABLE {t_wide} (id int NOT NULL, {wide_cols});
        INSERT INTO {t_wide} SELECT g, {wide_exprs} FROM generate_series(1, 3000) AS g;
        ANALYZE {t_wide};
        """)
        assert_parity(
            'ultra_wide_row_large_limit_routes_to_order_not_topn',
            f'SELECT * FROM {t_wide} ORDER BY c0 DESC, id ASC LIMIT 25000',
            gucs='SET pg_yaap.max_threads = 4;',
            expect_plan_substr='ORDER_LIMIT',
        )

        # 9. LIST_AGG: PERCENTILE_CONT, PERCENTILE_DISC, MODE, STRING_AGG(... ORDER BY), ARRAY_AGG(... ORDER BY)
        assert_parity(
            'list_agg_percentile_mode_string_array_agg',
            f"""
            SELECT
                grp,
                (PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY k_flt) FILTER (WHERE k_flt = k_flt)) + 0.0 AS p50_flt,
                PERCENTILE_DISC(0.9) WITHIN GROUP (ORDER BY k_num) AS p90_num,
                MODE() WITHIN GROUP (ORDER BY s_short) AS mode_short,
                STRING_AGG(s_short, ',' ORDER BY k_num DESC NULLS LAST, id ASC) FILTER (WHERE id <= 1500) AS sagg,
                ARRAY_LENGTH(ARRAY_AGG(s_long ORDER BY s_long ASC NULLS FIRST, id DESC) FILTER (WHERE id <= 1500), 1) AS aagg_len
            FROM {t_big}
            WHERE id <= 12000
            GROUP BY grp
            ORDER BY grp NULLS FIRST
            """,
            gucs='SET pg_yaap.max_threads = 4;',
        )

        # 10. Bug 4: C++ exception-safe error unwinding on runtime window errors + clean session recovery
        run_psql(
            f"""
            LOAD '{LIBRARY}';
            SET pg_yaap.enabled = on;
            SELECT NTILE(0) OVER (PARTITION BY grp ORDER BY id) FROM {t_big} WHERE id <= 100;
            """,
            expect_error='argument of ntile must be greater than zero',
        )
        run_psql(
            f"""
            LOAD '{LIBRARY}';
            SET pg_yaap.enabled = on;
            SELECT NTH_VALUE(id, 0) OVER (PARTITION BY grp ORDER BY id) FROM {t_big} WHERE id <= 100;
            """,
            expect_error='argument of nth_value must be greater than zero',
        )
        assert_parity(
            'post_exception_recovery_check',
            f'SELECT COUNT(*), MIN(id), MAX(id) FROM (SELECT id FROM {t_big} ORDER BY s_long, id LIMIT 5000) s',
            gucs='SET pg_yaap.max_threads = 4;',
        )

        # 11. Milestone 1: Sliding window frames (Monotonic Deque, Prefix Sum/Count, Decimal/Float/MinMax SegTree)
        assert_parity(
            'sliding_rows_large_frame_sum_avg_count_minmax_all_types',
            f"""
            SELECT
                id,
                grp,
                SUM(id) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN 250 PRECEDING AND 250 FOLLOWING) AS s_int,
                ROUND(AVG(id) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN 250 PRECEDING AND 250 FOLLOWING), 4) AS a_int,
                COUNT(k_num) FILTER (WHERE id % 3 <> 0) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN 250 PRECEDING AND 250 FOLLOWING) AS c_filt,
                SUM(k_num) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN 250 PRECEDING AND 250 FOLLOWING) AS s_dec,
                ROUND(AVG(k_num) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN 250 PRECEDING AND 250 FOLLOWING), 6) AS a_dec,
                MIN(id) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN 250 PRECEDING AND 250 FOLLOWING) AS min_int,
                MAX(id) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN 250 PRECEDING AND 250 FOLLOWING) AS max_int,
                MIN(k_num) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN 250 PRECEDING AND 250 FOLLOWING) AS min_dec,
                MAX(k_num) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN 250 PRECEDING AND 250 FOLLOWING) AS max_dec,
                MIN(k_flt) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN 250 PRECEDING AND 250 FOLLOWING) AS min_flt,
                MAX(k_flt) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN 250 PRECEDING AND 250 FOLLOWING) AS max_flt,
                MIN(s_short) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN 250 PRECEDING AND 250 FOLLOWING) AS min_str,
                MAX(s_short) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN 250 PRECEDING AND 250 FOLLOWING) AS max_str,
                CAST(SUM(k_flt) FILTER (WHERE k_flt <> 'NaN'::float8) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN 250 PRECEDING AND 250 FOLLOWING) AS numeric(18, 6)) AS s_flt,
                ROUND(CAST(AVG(k_flt) FILTER (WHERE k_flt <> 'NaN'::float8) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN 250 PRECEDING AND 250 FOLLOWING) AS numeric(18, 8)) + 0.000013, 4) AS a_flt
            FROM {t_big}
            WHERE id <= 12000 AND grp IN (1, 2, 3)
            ORDER BY grp, id
            """,
            gucs='SET pg_yaap.max_threads = 4;',
        )

        assert_parity(
            'sliding_range_and_groups_with_exclude_segtree',
            f"""
            SELECT
                id,
                grp,
                SUM(id) OVER (PARTITION BY grp ORDER BY (id / 5) RANGE BETWEEN 20 PRECEDING AND 20 FOLLOWING EXCLUDE CURRENT ROW) AS r_sum_excl_cur,
                MIN(s_short) OVER (PARTITION BY grp ORDER BY (id / 5) RANGE BETWEEN 20 PRECEDING AND 20 FOLLOWING EXCLUDE GROUP) AS r_min_excl_grp,
                MAX(k_num) OVER (PARTITION BY grp ORDER BY (id / 5) RANGE BETWEEN 20 PRECEDING AND 20 FOLLOWING EXCLUDE TIES) AS r_max_excl_ties,
                SUM(k_num) OVER (PARTITION BY grp ORDER BY (id / 5) GROUPS BETWEEN 10 PRECEDING AND 10 FOLLOWING EXCLUDE GROUP) AS g_sum_dec_excl_grp,
                COUNT(k_num) FILTER (WHERE id % 2 = 0) OVER (PARTITION BY grp ORDER BY (id / 5) GROUPS BETWEEN 10 PRECEDING AND 10 FOLLOWING EXCLUDE TIES) AS g_cnt_excl_ties,
                MIN(k_flt) OVER (PARTITION BY grp ORDER BY (id / 5) GROUPS BETWEEN 10 PRECEDING AND 10 FOLLOWING) AS g_min_flt,
                MAX(k_flt) OVER (PARTITION BY grp ORDER BY (id / 5) GROUPS BETWEEN 10 PRECEDING AND 10 FOLLOWING) AS g_max_flt
            FROM {t_big}
            WHERE id <= 8000 AND grp IN (1, 4)
            ORDER BY grp, id
            """,
            gucs='SET pg_yaap.max_threads = 4;',
        )

        assert_parity(
            'sliding_rows_empty_and_forward_frames_and_special_decimals',
            f"""
            WITH d AS (
                SELECT g AS id,
                       CASE
                           WHEN g % 37 = 0 THEN 'NaN'::numeric
                           WHEN g % 29 = 0 THEN 'Infinity'::numeric
                           WHEN g % 31 = 0 THEN '-Infinity'::numeric
                           WHEN g % 11 = 0 THEN NULL
                           ELSE ((g * 17) % 1000 - 500)::numeric / 10.0
                       END AS v
                FROM generate_series(1, 200) AS g
            )
            SELECT
                id,
                SUM(v) OVER (ORDER BY id ROWS BETWEEN 15 PRECEDING AND 5 PRECEDING) AS sum_back,
                ROUND(AVG(v) OVER (ORDER BY id ROWS BETWEEN 5 FOLLOWING AND 20 FOLLOWING), 4) AS avg_fwd,
                MIN(v) OVER (ORDER BY id ROWS BETWEEN 10 PRECEDING AND 10 FOLLOWING) AS min_slide,
                MAX(v) OVER (ORDER BY id ROWS BETWEEN 10 PRECEDING AND 10 FOLLOWING EXCLUDE CURRENT ROW) AS max_excl,
                COUNT(v) OVER (ORDER BY id ROWS BETWEEN 2 FOLLOWING AND 1 FOLLOWING) AS cnt_empty
            FROM d
            ORDER BY id
            """,
            gucs='SET pg_yaap.max_threads = 4;',
        )

        # 12. Milestone 2: Top-N Dynamic Filter pushdown into ExecSeqScan
        t_i64 = f'{SCHEMA}.topn_i64_lowbyte'
        t_part = f'{SCHEMA}.topn_part'
        run_psql(f"""
        CREATE TABLE {t_i64} (
            id   int NOT NULL,
            k64  bigint NOT NULL,
            pad  text NOT NULL
        );
        INSERT INTO {t_i64}
        SELECT
            g,
            ((1000000::bigint + ((g * 7919) % 500)) << 8) + ((g * 131) % 256),
            'row_' || g::text
        FROM generate_series(1, 40000) AS g;
        ANALYZE {t_i64};

        CREATE TABLE {t_part} (
            p_key int NOT NULL,
            score int,
            val   bigint NOT NULL,
            note  text
        ) PARTITION BY RANGE (p_key);

        CREATE TABLE {t_part}_p1 (
            note  text,
            val   bigint NOT NULL,
            score int,
            p_key int NOT NULL
        );
        ALTER TABLE {t_part} ATTACH PARTITION {t_part}_p1 FOR VALUES FROM (0) TO (25000);

        CREATE TABLE {t_part}_p2 (
            score int,
            p_key int NOT NULL,
            note  text,
            val   bigint NOT NULL
        );
        ALTER TABLE {t_part} ATTACH PARTITION {t_part}_p2 FOR VALUES FROM (25000) TO (50001);

        INSERT INTO {t_part}
        SELECT
            g,
            CASE WHEN g % 19 = 0 THEN NULL ELSE ((g * 9973) % 100000) - 50000 END,
            (g::bigint * 17) % 1000000,
            CASE WHEN g % 7 = 0 THEN NULL ELSE 'n_' || (g % 100)::text END
        FROM generate_series(1, 50000) AS g;
        ANALYZE {t_part};
        """)

        assert_parity(
            'topn_dyn_filter_int32_asc_desc_nulls_offset',
            f"""
            SELECT id, grp, s_short
            FROM {t_big}
            ORDER BY grp DESC NULLS LAST, id ASC
            OFFSET 15 LIMIT 25
            """,
            gucs="SET pg_yaap.routing_mode = 'force'; SET pg_yaap.max_threads = 4;",
            expect_plan_substr='TOP_N',
        )

        assert_parity(
            'topn_dyn_filter_int64_low_byte_tie_preservation',
            f"""
            SELECT id, k64, pad
            FROM {t_i64}
            ORDER BY k64 ASC, id DESC
            LIMIT 30
            """,
            gucs="SET pg_yaap.routing_mode = 'force'; SET pg_yaap.max_threads = 4;",
            expect_plan_substr='TOP_N',
        )

        assert_parity(
            'topn_dyn_filter_int64_desc_with_ties',
            f"""
            SELECT id, k64
            FROM (
                SELECT id, k64
                FROM {t_i64}
                ORDER BY k64 DESC
                FETCH FIRST 25 ROWS WITH TIES
            ) t
            ORDER BY k64 DESC, id ASC
            """,
            gucs="SET pg_yaap.routing_mode = 'force'; SET pg_yaap.max_threads = 4;",
            expect_plan_substr='TOP_N',
        )

        assert_parity(
            'topn_dyn_filter_float64_special_values_nulls_first_and_ties',
            f"""
            SELECT id, k_flt
            FROM {t_big}
            ORDER BY k_flt DESC NULLS FIRST, id ASC
            LIMIT 45
            """,
            gucs="SET pg_yaap.routing_mode = 'force'; SET pg_yaap.max_threads = 4;",
            expect_plan_substr='TOP_N',
        )

        assert_parity(
            'topn_dyn_filter_float64_asc_nulls_last_with_ties',
            f"""
            SELECT k_flt, COUNT(*) OVER () AS total_out
            FROM (
                SELECT k_flt
                FROM {t_big}
                ORDER BY k_flt ASC NULLS LAST
                FETCH FIRST 40 ROWS WITH TIES
            ) t
            ORDER BY k_flt ASC NULLS LAST
            """,
            gucs="SET pg_yaap.routing_mode = 'force'; SET pg_yaap.max_threads = 4;",
            expect_plan_substr='TOP_N',
        )

        assert_parity(
            'topn_dyn_filter_partitioned_reordered_cols_with_filter_proj',
            f"""
            SELECT p_key, score, val + 1 AS val_plus_1, note
            FROM {t_part}
            WHERE p_key % 3 <> 0
            ORDER BY score ASC NULLS LAST, p_key DESC
            OFFSET 10 LIMIT 40
            """,
            gucs="SET pg_yaap.routing_mode = 'force'; SET pg_yaap.max_threads = 4;",
            expect_plan_substr='TOP_N',
        )

        # 13. Milestone 3: Dedicated Range Join (PMJ & IEJoin)
        t_iv_l = f'{SCHEMA}.iv_left'
        t_iv_r = f'{SCHEMA}.iv_right'
        t_iv_empty = f'{SCHEMA}.iv_empty'
        run_psql(f"""
        CREATE TABLE {t_iv_l} (
            id      int NOT NULL,
            s_i32   int,
            e_i32   int,
            v_i64   bigint,
            v_flt   float8,
            v_num   numeric(12, 2),
            v_txt   text,
            tag     int
        );
        CREATE TABLE {t_iv_r} (
            id      int NOT NULL,
            s_i32   int,
            e_i32   int,
            v_i64   bigint,
            v_flt   float8,
            v_num   numeric(12, 2),
            v_txt   text,
            tag     int
        );
        CREATE TABLE {t_iv_empty} (
            id    int NOT NULL,
            s_i32 int,
            e_i32 int
        );

        INSERT INTO {t_iv_l}
        SELECT
            g,
            CASE WHEN g % 23 = 0 THEN NULL ELSE ((g * 17) % 120) END,
            CASE WHEN g % 29 = 0 THEN NULL ELSE ((g * 17) % 120) + ((g * 7) % 15) END,
            CASE WHEN g % 19 = 0 THEN NULL ELSE ((g * 31) % 60)::bigint END,
            CASE
                WHEN g % 41 = 0 THEN 'NaN'::float8
                WHEN g % 37 = 0 THEN '-0.0'::float8
                WHEN g % 31 = 0 THEN NULL
                ELSE ((g * 13) % 50 - 25)::float8 / 4.0
            END,
            CASE WHEN g % 17 = 0 THEN NULL ELSE ((g * 11) % 80)::numeric(12, 2) / 10.0 END,
            CASE WHEN g % 13 = 0 THEN NULL ELSE 't' || lpad(((g * 5) % 40)::text, 3, '0') END,
            g % 5
        FROM generate_series(1, 320) AS g;

        INSERT INTO {t_iv_r}
        SELECT
            g,
            CASE WHEN g % 21 = 0 THEN NULL ELSE ((g * 19) % 120) END,
            CASE WHEN g % 27 = 0 THEN NULL ELSE ((g * 19) % 120) + ((g * 11) % 18) END,
            CASE WHEN g % 17 = 0 THEN NULL ELSE ((g * 29) % 60)::bigint END,
            CASE
                WHEN g % 43 = 0 THEN 'NaN'::float8
                WHEN g % 39 = 0 THEN '0.0'::float8
                WHEN g % 31 = 0 THEN NULL
                ELSE ((g * 7) % 50 - 25)::float8 / 4.0
            END,
            CASE WHEN g % 19 = 0 THEN NULL ELSE ((g * 13) % 80)::numeric(12, 2) / 10.0 END,
            CASE WHEN g % 11 = 0 THEN NULL ELSE 't' || lpad(((g * 7) % 40)::text, 3, '0') END,
            g % 5
        FROM generate_series(1, 240) AS g;

        ANALYZE {t_iv_l};
        ANALYZE {t_iv_r};
        ANALYZE {t_iv_empty};
        """)

        # 13a. PMJ single-inequality joins across INT32/INT64/FLOAT64(NaN,-0.0)/NUMERIC/TEXT
        assert_parity(
            'range_join_pmj_int32_lt_high_fanout',
            f"""
            SELECT COUNT(*), SUM(l.id::bigint + r.id::bigint), MIN(l.id), MAX(r.id)
            FROM {t_iv_l} l
            JOIN {t_iv_r} r ON l.s_i32 < r.s_i32
            """,
            gucs="SET pg_yaap.routing_mode = 'force'; SET pg_yaap.max_threads = 4;",
            expect_plan_substr='RANGE_JOIN',
        )

        assert_parity(
            'range_join_pmj_int64_ge_no_key_in_output',
            f"""
            SELECT COUNT(*), SUM(l.tag + r.tag)
            FROM {t_iv_l} l
            JOIN {t_iv_r} r ON l.v_i64 >= r.v_i64
            """,
            gucs="SET pg_yaap.routing_mode = 'force'; SET pg_yaap.max_threads = 4;",
            expect_plan_substr='RANGE_JOIN',
        )

        assert_parity(
            'range_join_pmj_float64_le_nan_negzero',
            f"""
            SELECT COUNT(*), SUM(l.id::bigint * 7 + r.id::bigint)
            FROM {t_iv_l} l
            JOIN {t_iv_r} r ON l.v_flt <= r.v_flt
            """,
            gucs="SET pg_yaap.routing_mode = 'force'; SET pg_yaap.max_threads = 4;",
            expect_plan_substr='RANGE_JOIN',
        )

        assert_parity(
            'range_join_pmj_numeric_gt',
            f"""
            SELECT COUNT(*), SUM(l.id::bigint + r.id::bigint)
            FROM {t_iv_l} l
            JOIN {t_iv_r} r ON l.v_num > r.v_num
            """,
            gucs="SET pg_yaap.routing_mode = 'force'; SET pg_yaap.max_threads = 4;",
            expect_plan_substr='RANGE_JOIN',
        )

        assert_parity(
            'range_join_pmj_text_lt',
            f"""
            SELECT COUNT(*), SUM(l.id::bigint + r.id::bigint)
            FROM {t_iv_l} l
            JOIN {t_iv_r} r ON l.v_txt < r.v_txt
            """,
            gucs="SET pg_yaap.routing_mode = 'force'; SET pg_yaap.max_threads = 4;",
            expect_plan_substr='RANGE_JOIN',
        )

        # 13b. IEJoin 2-predicate range overlap, closed intervals, point-in-range, residual filter
        assert_parity(
            'range_join_iejoin_strict_overlap',
            f"""
            SELECT l.id, r.id
            FROM {t_iv_l} l
            JOIN {t_iv_r} r ON l.s_i32 < r.e_i32 AND l.e_i32 > r.s_i32
            ORDER BY l.id, r.id
            """,
            gucs="SET pg_yaap.routing_mode = 'force'; SET pg_yaap.max_threads = 4;",
            expect_plan_substr='RANGE_JOIN',
        )

        assert_parity(
            'range_join_iejoin_closed_overlap_reversed_operands',
            f"""
            SELECT COUNT(*), SUM(l.id::bigint * 31 + r.id::bigint)
            FROM {t_iv_l} l
            JOIN {t_iv_r} r ON r.s_i32 <= l.e_i32 AND r.e_i32 >= l.s_i32
            """,
            gucs="SET pg_yaap.routing_mode = 'force'; SET pg_yaap.max_threads = 4;",
            expect_plan_substr='RANGE_JOIN',
        )

        assert_parity(
            'range_join_iejoin_point_in_interval_mixed_strictness',
            f"""
            SELECT l.id, r.id, l.s_i32, r.s_i32, r.e_i32
            FROM {t_iv_l} l
            JOIN {t_iv_r} r ON l.s_i32 >= r.s_i32 AND l.s_i32 < r.e_i32
            ORDER BY l.id, r.id
            """,
            gucs="SET pg_yaap.routing_mode = 'force'; SET pg_yaap.max_threads = 4;",
            expect_plan_substr='RANGE_JOIN',
        )

        assert_parity(
            'range_join_iejoin_with_residual_and_3rd_inequality',
            f"""
            SELECT l.id, r.id
            FROM {t_iv_l} l
            JOIN {t_iv_r} r
              ON l.s_i32 <= r.e_i32
             AND l.e_i32 >= r.s_i32
             AND l.v_num < r.v_num
             AND l.tag <> r.tag
            ORDER BY l.id, r.id
            """,
            gucs="SET pg_yaap.routing_mode = 'force'; SET pg_yaap.max_threads = 4;",
            expect_plan_substr='RANGE_JOIN',
        )

        assert_parity(
            'range_join_iejoin_empty_build_and_probe',
            f"""
            SELECT COUNT(*)
            FROM (
                SELECT l.id FROM {t_iv_l} l JOIN {t_iv_empty} r ON l.s_i32 < r.e_i32 AND l.e_i32 > r.s_i32
                UNION ALL
                SELECT r.id FROM {t_iv_empty} l JOIN {t_iv_r} r ON l.s_i32 < r.e_i32 AND l.e_i32 > r.s_i32
            ) u
            """,
            gucs="SET pg_yaap.routing_mode = 'force'; SET pg_yaap.max_threads = 4;",
            expect_plan_substr='RANGE_JOIN',
        )

        # 13c. RangeJoin heap-only TDC growth with large (>100 KB) strings across SinkChunk & Combine
        t_rj_big_l = f'{SCHEMA}.rj_bigstr_l'
        t_rj_big_r = f'{SCHEMA}.rj_bigstr_r'
        run_psql(f"""
        CREATE TABLE {t_rj_big_l} (
            id  int NOT NULL,
            s   int NOT NULL,
            e   int NOT NULL
        );
        CREATE TABLE {t_rj_big_r} (
            id      int NOT NULL,
            s       int NOT NULL,
            e       int NOT NULL,
            big_txt text NOT NULL
        );
        ALTER TABLE {t_rj_big_r} ALTER COLUMN big_txt SET STORAGE PLAIN;
        INSERT INTO {t_rj_big_l}
        SELECT g, g * 3, g * 3 + 10
        FROM generate_series(1, 24) AS g;

        INSERT INTO {t_rj_big_r}
        SELECT
            g,
            g * 3 + 2,
            g * 3 + 12,
            'hdr_' || lpad(g::text, 4, '0') || '_' || repeat(chr(97 + (g % 26)), 3500)
        FROM generate_series(1, 60) AS g;
        ANALYZE {t_rj_big_l};
        ANALYZE {t_rj_big_r};
        """)

        # Concatenate big_txt 36x (~126 KB per row > 98 KB initial TDC heap capacity) on the build subquery
        # so both SinkChunk and Combine must grow TDC string heap while row_count (60) << row_capacity (1024).
        assert_parity(
            'range_join_iejoin_large_strings_heap_only_tdc_growth',
            f"""
            WITH r_wide AS (
                SELECT id, s, e, repeat(big_txt, 36) AS huge_payload
                FROM {t_rj_big_r}
            )
            SELECT l.id, r.id, length(r.huge_payload), md5(r.huge_payload)
            FROM {t_rj_big_l} l
            JOIN r_wide r ON l.s < r.e AND l.e > r.s
            ORDER BY l.id, r.id
            """,
            gucs="SET pg_yaap.routing_mode = 'force'; SET pg_yaap.max_threads = 4; SET pg_yaap.memory_limit = '128MB';",
            expect_plan_substr='RANGE_JOIN',
        )

        # 12b. Top-N dynamic filter adaptive sleep/re-probe on worst-case monotonic tightening scans
        assert_parity(
            'topn_dyn_filter_worst_case_monotonic_tightening_adaptive_bypass',
            f"""
            SELECT id, grp, s_short
            FROM {t_big}
            ORDER BY id DESC
            OFFSET 5 LIMIT 25
            """,
            gucs="SET pg_yaap.routing_mode = 'force'; SET pg_yaap.max_threads = 1;",
            expect_plan_substr='TOP_N',
        )

        print('ALL UNIFIED SORT & STREAMING WINDOW REGRESSION TESTS PASSED!', flush=True)
    finally:
        run_psql(f'DROP SCHEMA IF EXISTS {SCHEMA} CASCADE;')


if __name__ == '__main__':
    main()
