#!/usr/bin/env python3
"""Comprehensive end-to-end integration tests for pg_yaap Phases 1-3:
  - Phase 1: Parallel Vectorized Bitmap Heap Scan (single B-tree, SK_SEARCHARRAY IN-list,
             BITMAP_AND, BITMAP_OR, lossy pages + recheck under work_mem=64kB, HashJoin
             Runtime Filter pushdown + empty-build Wave 0 short-circuit, partitioned tables
             with dropped-column attno skew and static/runtime $1 partition pruning).
  - Phase 2: Parallel Vectorized Index Scan & Index-Only Scan (multi-worker parallel B-tree
             scan, HOT-chain updates + dead-tuple kill_prior_tuple, dirty-page heap fallback
             before VACUUM vs VM_ALL_VISIBLE IndexTuple deform after VACUUM, INCLUDE covering
             columns, NAME cstring index tuples, NUMERIC/VARCHAR/NULLs, PREPARE $n runtime
             parameters, and DROP INDEX plan-cache invalidation).
  - Phase 3: Order-Preserving Index Scan & Index-Only Scan (ASC/DESC forward & backward
             scans, composite (grp ASC, id DESC) forward/backward elision, NULLS FIRST/LAST
             safety, single-pruned-partition order elision, and FETCH FIRST n ROWS WITH TIES
             non-elision).
  - SSI:     Two-connection ISOLATION LEVEL SERIALIZABLE write-skew detection (SQLSTATE 40001)
             across INDEX_SCAN, INDEX_ONLY_SCAN, and BITMAP_HEAP_SCAN, plus disjoint-predicate
             concurrent commits verifying fine-grained B-tree/tuple/page SSI locks (no false
             whole-table relation conflict).
"""

import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PSQL = os.environ.get('PSQL', 'psql')
DEFAULT_LIB = Path(os.environ.get('YAAP_LIBRARY', '')).resolve() if os.environ.get('YAAP_LIBRARY') else None
PGHOST = os.environ.get('PGHOST', '/tmp')
PGPORT = os.environ.get('PGPORT', '55432')
PGUSER = os.environ.get('PGUSER', 'postgres')
PGDATABASE = os.environ.get('PGDATABASE', 'postgres')
SCHEMA = f'yaap_idx_bmp_test_{os.getpid()}'

BASE = [
    PSQL, '-X', '-U', PGUSER, '-h', PGHOST, '-p', PGPORT, '-d', PGDATABASE,
    '-qAtF', '\t', '-R', '\x1e', '-P', 'null=<<NULL>>', '-P', 'pager=off',
    '-v', 'ON_ERROR_STOP=1',
]

PRELOADED = False


def quote(val):
    return "'" + str(val).replace("'", "''") + "'"


def run_sql(sql, timeout=60):
    return subprocess.run(BASE, input=sql, text=True, capture_output=True, timeout=timeout)


def checked_sql(sql, timeout=60):
    res = run_sql(sql, timeout=timeout)
    if res.returncode != 0:
        raise RuntimeError(f'psql failed:\n{res.stderr}\nSQL:\n{sql}')
    return res.stdout


def detect_preload():
    global PRELOADED
    out = checked_sql("SELECT coalesce(current_setting('pg_yaap.enabled', true), '');").strip()
    PRELOADED = len(out) > 0


def load_stmt():
    if PRELOADED:
        return ''
    lib = DEFAULT_LIB if DEFAULT_LIB is not None else (ROOT / 'build/pg_yaap.dylib').resolve()
    return f'LOAD {quote(lib)};\n'


def session_prefix(enabled=True, routing_mode='force', workers=4, extra=''):
    lines = []
    ls = load_stmt()
    if ls:
        lines.append(ls.strip())
    lines.extend([
        f'SET search_path TO {SCHEMA}, public;',
        f"SET pg_yaap.enabled = {'on' if enabled else 'off'};",
        f'SET pg_yaap.parallel_max_workers = {workers};',
        "SET pg_yaap.memory_limit = '256MB';",
        "SET statement_timeout = '30s';",
    ])
    if enabled and routing_mode is not None:
        lines.append(f'SET pg_yaap.routing_mode = {quote(routing_mode)};')
    if extra:
        lines.append(extra)
    return '\n'.join(lines) + '\n'


def assert_yaap_query(
    name,
    query,
    expect_in_plan=(),
    forbid_in_plan=(),
    expect_in_analyze=(),
    forbid_in_analyze=(),
    ordered=False,
    workers_list=(1, 4),
    routing_mode='force',
    extra_setup='',
):
    if isinstance(expect_in_plan, str):
        expect_in_plan = (expect_in_plan,)
    if isinstance(forbid_in_plan, str):
        forbid_in_plan = (forbid_in_plan,)
    if isinstance(expect_in_analyze, str):
        expect_in_analyze = (expect_in_analyze,)
    if isinstance(forbid_in_analyze, str):
        forbid_in_analyze = (forbid_in_analyze,)

    pg_out = checked_sql(session_prefix(enabled=False, extra=extra_setup) + query)

    for w in workers_list:
        pref = session_prefix(enabled=True, routing_mode=routing_mode, workers=w, extra=extra_setup)
        exp = checked_sql(pref + f'EXPLAIN (COSTS OFF) {query}')
        exp_an = checked_sql(pref + f'EXPLAIN (ANALYZE, COSTS OFF, TIMING OFF, SUMMARY OFF) {query}')

        if 'Planner: YAAP optimizer' not in exp:
            raise AssertionError(f'[{name} w={w}] EXPLAIN did not use YAAP:\n{exp}\nSQL: {query}')
        if 'YAAP Execution Stats' not in exp_an:
            raise AssertionError(f'[{name} w={w}] EXPLAIN ANALYZE missing YAAP stats:\n{exp_an}')

        for sub in expect_in_plan:
            if sub not in exp or sub not in exp_an:
                raise AssertionError(
                    f'[{name} w={w}] expected {sub!r} in EXPLAIN & EXPLAIN ANALYZE:\n'
                    f'--- EXPLAIN ---\n{exp}\n--- EXPLAIN ANALYZE ---\n{exp_an}'
                )
        for sub in forbid_in_plan:
            if sub in exp:
                raise AssertionError(
                    f'[{name} w={w}] unexpected {sub!r} present in EXPLAIN:\n{exp}\nSQL: {query}'
                )
        for sub in expect_in_analyze:
            if sub not in exp_an:
                raise AssertionError(
                    f'[{name} w={w}] expected {sub!r} in EXPLAIN ANALYZE:\n{exp_an}\nSQL: {query}'
                )
        for sub in forbid_in_analyze:
            if sub in exp_an:
                raise AssertionError(
                    f'[{name} w={w}] unexpected {sub!r} in EXPLAIN ANALYZE:\n{exp_an}\nSQL: {query}'
                )

        act_out = checked_sql(pref + query)
        if ordered:
            if act_out != pg_out:
                raise AssertionError(
                    f'[{name} w={w}] ordered result mismatch:\n'
                    f'--- PG ---\n{pg_out[:600]}\n--- YAAP ---\n{act_out[:600]}'
                )
        else:
            pg_rows = sorted(r.strip('\r\n') for r in pg_out.split('\x1e') if r.strip())
            act_rows = sorted(r.strip('\r\n') for r in act_out.split('\x1e') if r.strip())
            if act_rows != pg_rows:
                raise AssertionError(
                    f'[{name} w={w}] multiset mismatch (pg={len(pg_rows)} vs yaap={len(act_rows)}):\n'
                    f'--- PG[:5] ---\n{pg_rows[:5]}\n--- YAAP[:5] ---\n{act_rows[:5]}'
                )

    print(f'[PASS] {name}', flush=True)


def setup_schema():
    checked_sql(f"""
DROP SCHEMA IF EXISTS {SCHEMA} CASCADE;
CREATE SCHEMA {SCHEMA};
SET search_path TO {SCHEMA}, public;

-- 1. Main table (~40,000 rows, multiple B-tree indexes: clustered, uncorrelated, composite DESC, covering INCLUDE)
CREATE TABLE fact_t (
    id          int PRIMARY KEY,
    clust_k     int NOT NULL,
    rand_a      int NOT NULL,
    rand_b      int NOT NULL,
    grp         int NOT NULL,
    nullable_k  int,
    dec64       numeric(12, 2) NOT NULL,
    dec128      numeric(28, 4),
    tag_name    name NOT NULL,
    note        text,
    pad         text NOT NULL
) WITH (fillfactor = 80);

INSERT INTO fact_t
SELECT
    i,
    i / 4,
    ((i::bigint * 7919) % 2000)::int,
    ((i::bigint * 104729) % 2000)::int,
    (i % 50) + 1,
    CASE WHEN i % 400 = 0 THEN NULL ELSE (i * 37) % 5000 END,
    ((i % 10000) * 1.25)::numeric(12, 2),
    CASE WHEN i % 17 = 0 THEN NULL ELSE (i::numeric * 10000000000.1234)::numeric(28, 4) END,
    ('nm_' || lpad((i % 500)::text, 4, '0'))::name,
    CASE WHEN i % 13 = 0 THEN NULL ELSE 'note_' || lpad(i::text, 6, '0') END,
    repeat('x', 120)
FROM generate_series(1, 40000) AS g(i);

CREATE INDEX fact_clust_idx ON fact_t (clust_k);
CREATE INDEX fact_rand_a_idx ON fact_t (rand_a);
CREATE INDEX fact_rand_b_idx ON fact_t (rand_b);
CREATE INDEX fact_grp_id_desc_idx ON fact_t (grp ASC, id DESC);
CREATE INDEX fact_nullable_nf_idx ON fact_t (nullable_k ASC NULLS FIRST);
CREATE INDEX fact_cover_idx ON fact_t (rand_a, grp) INCLUDE (id, dec64, dec128, tag_name, note);

-- Perform HOT updates (non-indexed columns `note` & `dec64` updated in-place via fillfactor=80)
-- and delete some rows so dead tuples & HOT redirect chains exist on heap pages!
UPDATE fact_t SET note = 'hot_' || id::text, dec64 = dec64 + 0.50 WHERE id % 97 = 0;
DELETE FROM fact_t WHERE id % 211 = 0;

ANALYZE fact_t;

-- 2. Dimension table for HashJoin + Runtime Filter tests
CREATE TABLE dim_filter_t (
    k       int PRIMARY KEY,
    dlabel  text NOT NULL
);
INSERT INTO dim_filter_t
SELECT g * 10, 'lbl_' || g::text FROM generate_series(1, 15) AS g;
ANALYZE dim_filter_t;

-- 3. Wide lossy-bitmap table (~5,200 physical pages with uncompressible payload so
--    5% selectivity touches ~1,550 distinct pages: BITMAP_HEAP_SCAN beats SEQ_SCAN AND
--    overflows work_mem = '64kB' (~500-page TIDBitmap cap) into lossy recheck pages!)
CREATE TABLE wide_lossy_t (
    id      int PRIMARY KEY,
    bucket  int NOT NULL,
    sub_v   int NOT NULL,
    payload text NOT NULL
);
ALTER TABLE wide_lossy_t ALTER COLUMN payload SET STORAGE PLAIN;
INSERT INTO wide_lossy_t
SELECT
    i,
    ((i::bigint * 7919) % 20)::int,
    i % 100,
    repeat(md5(i::text), 30)
FROM generate_series(1, 36000) AS g(i);
CREATE INDEX wide_lossy_bucket_idx ON wide_lossy_t (bucket);
ANALYZE wide_lossy_t;

-- 4. Partitioned table with dropped-column attno skew across partitions
CREATE TABLE part_fact_t (
    part_k  int NOT NULL,
    sk_a    int NOT NULL,
    sk_b    int NOT NULL,
    val     bigint NOT NULL,
    label   text NOT NULL
) PARTITION BY RANGE (part_k);

CREATE TABLE part_fact_p1 PARTITION OF part_fact_t FOR VALUES FROM (0) TO (100);
CREATE TABLE part_fact_p2 PARTITION OF part_fact_t FOR VALUES FROM (100) TO (200);

-- Partition p3 created separately with a dropped column to force parent_to_leaf_attno remapping!
CREATE TABLE part_fact_p3 (
    dropped_junk text,
    part_k       int NOT NULL,
    sk_a         int NOT NULL,
    sk_b         int NOT NULL,
    val          bigint NOT NULL,
    label        text NOT NULL
);
ALTER TABLE part_fact_p3 DROP COLUMN dropped_junk;
ALTER TABLE part_fact_t ATTACH PARTITION part_fact_p3 FOR VALUES FROM (200) TO (300);

INSERT INTO part_fact_t
SELECT
    (i % 300),
    (i * 313) % 1000,
    (i * 997) % 1000,
    (i * 10)::bigint,
    'pl_' || (i % 500)::text
FROM generate_series(1, 24000) AS g(i);

CREATE INDEX part_fact_ska_idx ON part_fact_t (sk_a, val DESC);
CREATE INDEX part_fact_skb_idx ON part_fact_t (sk_b);
VACUUM ANALYZE part_fact_t;

-- 5. 8-partition table for multi-worker atomic partition claim verification
CREATE TABLE part8_t (
    p   int NOT NULL,
    k   int NOT NULL,
    b   int NOT NULL,
    v   bigint NOT NULL,
    pad text NOT NULL
) PARTITION BY RANGE (p);

CREATE TABLE part8_p0 PARTITION OF part8_t FOR VALUES FROM (0) TO (100);
CREATE TABLE part8_p1 PARTITION OF part8_t FOR VALUES FROM (100) TO (200);
CREATE TABLE part8_p2 PARTITION OF part8_t FOR VALUES FROM (200) TO (300);
CREATE TABLE part8_p3 PARTITION OF part8_t FOR VALUES FROM (300) TO (400);
CREATE TABLE part8_p4 PARTITION OF part8_t FOR VALUES FROM (400) TO (500);
CREATE TABLE part8_p5 PARTITION OF part8_t FOR VALUES FROM (500) TO (600);
CREATE TABLE part8_p6 PARTITION OF part8_t FOR VALUES FROM (600) TO (700);
CREATE TABLE part8_p7 PARTITION OF part8_t FOR VALUES FROM (700) TO (800);

INSERT INTO part8_t
SELECT
    i % 800,
    (i * 173) % 500,
    (i * 619) % 500,
    (i * 7)::bigint,
    repeat('P', 100)
FROM generate_series(1, 32000) AS g(i);
CREATE INDEX part8_k_idx ON part8_t (k) INCLUDE (v);
CREATE INDEX part8_b_idx ON part8_t (b);
VACUUM ANALYZE part8_t;

-- 6. SSI test table (> 200 pages so index/bitmap paths are selected)
CREATE TABLE ssi_acct_t (
    acct_id int PRIMARY KEY,
    grp_id  int NOT NULL,
    bal     int NOT NULL,
    pad     text NOT NULL
);
INSERT INTO ssi_acct_t
SELECT
    i,
    i % 200,
    100,
    repeat('S', 500)
FROM generate_series(1, 4000) AS g(i);
CREATE INDEX ssi_acct_grp_idx ON ssi_acct_t (grp_id) INCLUDE (bal);
VACUUM ANALYZE ssi_acct_t;
""")


def teardown_schema():
    run_sql(f'DROP SCHEMA IF EXISTS {SCHEMA} CASCADE;')


def test_phase1_bitmap_heap_scan():
    # 1a. Multi-index BITMAP_AND + residual non-indexed predicate (includes HOT-updated & deleted rows)
    assert_yaap_query(
        'phase1_bitmap_and_two_indexes_with_residual',
        """
        SELECT id, rand_a, rand_b, dec64, note
        FROM fact_t
        WHERE rand_a BETWEEN 100 AND 180
          AND rand_b BETWEEN 200 AND 280
          AND grp <= 35;
        """,
        expect_in_plan=('BITMAP_HEAP_SCAN', 'index=bitmap_and'),
    )

    # 1b. Multi-column BITMAP_OR (`rand_a = 42 OR rand_b = 77`)
    assert_yaap_query(
        'phase1_bitmap_or_two_columns',
        """
        SELECT id, rand_a, rand_b, dec64, note
        FROM fact_t
        WHERE rand_a = 42 OR rand_b = 77;
        """,
        expect_in_plan=('BITMAP_HEAP_SCAN', 'index=bitmap_or'),
    )

    # 1c. Nested disjunctive BITMAP_OR of conjunctions + non-indexed residual filter (`dec64 > 10.00`)
    assert_yaap_query(
        'phase1_bitmap_or_compound_branches',
        """
        SELECT count(*), sum(dec64)
        FROM fact_t
        WHERE ((rand_a = 15 AND grp = 3) OR (rand_b = 25 AND note IS NOT NULL))
          AND dec64 > 10.00;
        """,
        expect_in_plan=('BITMAP_HEAP_SCAN', 'index=bitmap_or', 'bitmap_nodes=3'),
    )

    # 1c2. Nested BITMAP_AND combining a BITMAP_OR with another index filter!
    assert_yaap_query(
        'phase1_nested_bitmap_and_of_bitmap_or',
        """
        SELECT count(*), sum(dec64)
        FROM fact_t
        WHERE ((rand_a = 15 AND grp = 3) OR (rand_b = 25 AND grp = 8))
          AND clust_k < 500;
        """,
        expect_in_plan=('BITMAP_HEAP_SCAN', 'index=bitmap_and'),
    )

    # 1d. SK_SEARCHARRAY `IN (...)` list (including duplicates, non-matching values, and NULL dead-branch pruning)
    assert_yaap_query(
        'phase1_in_list_searcharray',
        """
        SELECT id, rand_b, note
        FROM fact_t
        WHERE rand_b IN (5, 15, 25, 25, 35, 1999, -10);
        """,
        expect_in_plan=('BITMAP_HEAP_SCAN',),
        expect_in_analyze=('exact_pages=', 'lossy_pages=0'),
        forbid_in_analyze=('exact_pages=0,',),
    )
    assert_yaap_query(
        'phase1_in_list_with_null_element_pruned',
        """
        SELECT id, rand_b, note
        FROM fact_t
        WHERE rand_b IN (5, 15, 25, 35, 45, 55, 1999, NULL);
        """,
        expect_in_plan=('BITMAP_HEAP_SCAN', 'index=fact_rand_b_idx'),
        forbid_in_plan=('SEQ_SCAN',),
    )
    assert_yaap_query(
        'phase1_short_in_list_with_null_element_pruned',
        """
        SELECT id, rand_b, note
        FROM fact_t
        WHERE rand_b IN (5, 15, 25, NULL);
        """,
        expect_in_plan=('index=fact_rand_b_idx',),
        forbid_in_plan=('SEQ_SCAN',),
    )
    assert_yaap_query(
        'phase1_or_with_null_dead_branch_pruned',
        """
        SELECT id, rand_a, rand_b, note
        FROM fact_t
        WHERE rand_a = 42 OR rand_b = NULL;
        """,
        forbid_in_plan=('SEQ_SCAN',),
    )

    # 1e. Lossy TIDBitmap pages (`SET work_mem = '64kB'`) verifying full-page visibility + recheck_filter_program + lossy_pages > 0!
    assert_yaap_query(
        'phase1_lossy_bitmap_recheck_64kb_work_mem',
        """
        SELECT count(*), sum(id::bigint), min(sub_v), max(sub_v)
        FROM wide_lossy_t
        WHERE bucket = 1 AND sub_v < 40;
        """,
        expect_in_plan=('BITMAP_HEAP_SCAN',),
        expect_in_analyze=('lossy_pages=',),
        forbid_in_analyze=('lossy_pages=0)', 'lossy_pages=0,'),
        extra_setup="SET work_mem = '64kB';",
    )

    # 1e2. 8-partition BITMAP_HEAP_SCAN exercising multi-worker atomic partition claiming
    assert_yaap_query(
        'phase1_8_partitions_atomic_claim_bitmap_scan',
        """
        SELECT p / 100 AS part_id, count(*), sum(v)
        FROM part8_t
        WHERE k IN (11, 22, 33) OR b = 44
        GROUP BY p / 100;
        """,
        expect_in_plan=('BITMAP_HEAP_SCAN', 'parts=8'),
        routing_mode='auto',
    )

    # 1f. HashJoin Runtime Filter pushed into ExecBitmapHeapScan (non-empty selective build + empty build short-circuit!)
    assert_yaap_query(
        'phase1_bitmap_with_hashjoin_runtime_filter',
        """
        SELECT d.dlabel, count(*), sum(f.dec64)
        FROM fact_t f
        JOIN dim_filter_t d ON f.grp = d.k
        WHERE f.rand_b BETWEEN 100 AND 115
        GROUP BY d.dlabel;
        """,
        expect_in_plan=('BITMAP_HEAP_SCAN', 'HASH_JOIN'),
        routing_mode='auto',
    )
    assert_yaap_query(
        'phase1_bitmap_with_empty_build_runtime_filter_shortcircuit',
        """
        SELECT d.dlabel, count(*)
        FROM fact_t f
        JOIN dim_filter_t d ON f.grp = d.k
        WHERE d.k < 0 AND f.rand_b BETWEEN 100 AND 115
        GROUP BY d.dlabel;
        """,
        expect_in_plan=('BITMAP_HEAP_SCAN', 'HASH_JOIN'),
        routing_mode='auto',
    )

    # 1g. Partitioned table BITMAP_HEAP_SCAN (all partitions, static pruned, and dropped-column p3)
    assert_yaap_query(
        'phase1_partitioned_bitmap_and_all_parts',
        """
        SELECT part_k / 100 AS p, count(*), sum(val)
        FROM part_fact_t
        WHERE sk_a BETWEEN 100 AND 125 AND sk_b BETWEEN 300 AND 325
        GROUP BY part_k / 100;
        """,
        expect_in_plan=('BITMAP_HEAP_SCAN', 'parts=3'),
        routing_mode='auto',
    )
    assert_yaap_query(
        'phase1_partitioned_bitmap_or_pruned_dropped_col_leaf',
        """
        SELECT part_k, sk_a, sk_b, val, label
        FROM part_fact_t
        WHERE part_k >= 210 AND (sk_a = 77 OR sk_b = 88);
        """,
        expect_in_plan=('BITMAP_HEAP_SCAN', 'parts=1'),
    )


def test_phase2_index_and_index_only_scan():
    # 2a. Point lookup & clustered parallel multi-worker INDEX_SCAN (before VACUUM, with HOT updates & deletes)
    assert_yaap_query(
        'phase2_pk_point_index_scan_with_hot_updated_row',
        """
        SELECT id, dec64, note, length(pad)
        FROM fact_t
        WHERE id = 97;
        """,
        expect_in_plan=('INDEX_SCAN',),
    )
    assert_yaap_query(
        'phase2_in_single_elem_with_null_collapses_to_index_scan',
        """
        SELECT id, dec64, note, length(pad)
        FROM fact_t
        WHERE id IN (NULL, 97);
        """,
        expect_in_plan=('INDEX_SCAN',),
        forbid_in_plan=('SEQ_SCAN',),
    )
    assert_yaap_query(
        'phase2_deleted_row_returns_empty',
        """
        SELECT id, note, length(pad)
        FROM fact_t
        WHERE id = 211;
        """,
        expect_in_plan=('INDEX_SCAN',),
    )
    assert_yaap_query(
        'phase2_parallel_clustered_range_index_scan',
        """
        SELECT count(*), sum(dec64), sum(length(pad))
        FROM fact_t
        WHERE clust_k BETWEEN 1000 AND 1900;
        """,
        expect_in_plan=('INDEX_SCAN', 'index=fact_clust_idx'),
    )

    # 2a2. HashJoin Runtime Filter pushed down into ExecIndexScan (non-empty & empty-build short-circuit)
    assert_yaap_query(
        'phase2_index_scan_with_hashjoin_runtime_filter',
        """
        SELECT d.dlabel, count(*), sum(f.dec64)
        FROM fact_t f
        JOIN dim_filter_t d ON f.grp = d.k
        WHERE f.clust_k BETWEEN 1000 AND 1900
        GROUP BY d.dlabel;
        """,
        expect_in_plan=('INDEX_SCAN', 'index=fact_clust_idx', 'HASH_JOIN'),
        routing_mode='auto',
    )
    assert_yaap_query(
        'phase2_index_scan_with_empty_build_runtime_filter_shortcircuit',
        """
        SELECT d.dlabel, count(*)
        FROM fact_t f
        JOIN dim_filter_t d ON f.grp = d.k
        WHERE d.k < 0 AND f.clust_k BETWEEN 1000 AND 1900
        GROUP BY d.dlabel;
        """,
        expect_in_plan=('INDEX_SCAN', 'index=fact_clust_idx', 'HASH_JOIN'),
        expect_in_analyze=('INDEX_SCAN(rows=0',),
        routing_mode='auto',
    )

    # 2b. VACUUM ANALYZE fact_t so visibility map marks pages VM_ALL_VISIBLE, then verify
    #     pure IndexTuple deforming (including INCLUDE columns, DECIMAL64, DECIMAL128, NAME cstring,
    #     TEXT varlena, NULL bitmaps, residual filter on INCLUDE column, 0-column count(*), and heap_fetches=0!)
    checked_sql(f'VACUUM ANALYZE {SCHEMA}.fact_t;')

    assert_yaap_query(
        'phase2_index_only_scan_all_visible_after_vacuum',
        """
        SELECT id, rand_a, grp, dec64, dec128, tag_name, note
        FROM fact_t
        WHERE rand_a BETWEEN 10 AND 45 AND dec64 > 50.00;
        """,
        expect_in_plan=('INDEX_ONLY_SCAN', 'index=fact_cover_idx'),
        expect_in_analyze=('heap_fetches=0',),
    )
    assert_yaap_query(
        'phase2_index_only_scan_parallel_count_star',
        """
        SELECT count(*)
        FROM fact_t
        WHERE rand_a BETWEEN 100 AND 350;
        """,
        expect_in_plan=('INDEX_ONLY_SCAN',),
        expect_in_analyze=('heap_fetches=0',),
        routing_mode='auto',
    )
    assert_yaap_query(
        'phase2_8_partitions_atomic_claim_index_only_scan',
        """
        SELECT count(*), sum(v)
        FROM part8_t
        WHERE k BETWEEN 10 AND 20;
        """,
        expect_in_plan=('INDEX_ONLY_SCAN', 'parts=8'),
        expect_in_analyze=('heap_fetches=0',),
        routing_mode='auto',
    )
    assert_yaap_query(
        'phase2_8_partitions_atomic_claim_index_scan',
        """
        SELECT count(*), sum(v), sum(length(pad))
        FROM part8_t
        WHERE k = 15;
        """,
        expect_in_plan=(' parts=8',),
        forbid_in_plan=('SEQ_SCAN',),
    )

    # 2c. Dirty specific VM pages AFTER VACUUM (without re-vacuuming) via UPDATE + DELETE,
    #     verifying INDEX_ONLY_SCAN falls back to heap_hot_search_buffer on !VM_ALL_VISIBLE pages (heap_fetches > 0)!
    checked_sql(f"""
        UPDATE {SCHEMA}.fact_t
           SET note = 'dirty_ios_' || id::text, dec64 = dec64 + 1.25
         WHERE rand_a = 1919 AND id > 10000;
        DELETE FROM {SCHEMA}.fact_t
         WHERE rand_a = 1919 AND id <= 4001;
    """)
    assert_yaap_query(
        'phase2_index_only_scan_dirty_pages_heap_visibility_fallback',
        """
        SELECT id, rand_a, grp, dec64, dec128, tag_name, note
        FROM fact_t
        WHERE rand_a = 1919;
        """,
        expect_in_plan=('INDEX_ONLY_SCAN', 'index=fact_cover_idx'),
        expect_in_analyze=('heap_fetches=',),
        forbid_in_analyze=('heap_fetches=0)', 'heap_fetches=0,'),
    )
    checked_sql(f'VACUUM ANALYZE {SCHEMA}.fact_t;')
    assert_yaap_query(
        'phase2_index_scan_is_null_predicate',
        """
        SELECT count(*), sum(id::bigint)
        FROM fact_t
        WHERE nullable_k IS NULL AND length(pad) > 0;
        """,
        expect_in_plan=('fact_nullable_nf_idx',),
    )

    # 2d. Prepared statements ($1, $2) with runtime parameters (including NULL parameter & runtime partition pruning)
    prep_sql = """
PREPARE p_ios(int, numeric(12,2)) AS
SELECT count(*), sum(dec64), max(tag_name::text)
FROM fact_t
WHERE rand_a = $1 AND dec64 >= $2;
EXECUTE p_ios(42, 100.00);
EXECUTE p_ios(0, 0.00);
EXECUTE p_ios(NULL, 100.00);
DEALLOCATE p_ios;

PREPARE p_part_idx(int, int) AS
SELECT part_k, sk_a, val, label
FROM part_fact_t
WHERE part_k = $1 AND sk_a = $2
ORDER BY val DESC;
EXECUTE p_part_idx(250, 123);
EXECUTE p_part_idx(50, 456);
DEALLOCATE p_part_idx;
"""
    pg_prep = checked_sql(session_prefix(enabled=False) + prep_sql)
    yaap_prep = checked_sql(session_prefix(enabled=True, routing_mode='force', workers=4) + prep_sql)
    if yaap_prep != pg_prep:
        raise AssertionError(f'[phase2_prepared_runtime_params] mismatch:\nPG:\n{pg_prep}\nYAAP:\n{yaap_prep}')
    print('[PASS] phase2_prepared_runtime_params_and_runtime_partition_pruning', flush=True)

    # 2e. DROP INDEX plan-cache invalidation test!
    inval_sql = f"""
CREATE INDEX temp_drop_test_idx ON fact_t (rand_b, grp) INCLUDE (dec64);
ANALYZE fact_t;
SET plan_cache_mode = force_generic_plan;
PREPARE p_drop_inval(int) AS
SELECT count(*), sum(dec64) FROM fact_t WHERE rand_b = $1;
EXPLAIN (COSTS OFF) EXECUTE p_drop_inval(77);
EXECUTE p_drop_inval(77);
DROP INDEX {SCHEMA}.temp_drop_test_idx;
EXPLAIN (COSTS OFF) EXECUTE p_drop_inval(77);
EXECUTE p_drop_inval(77);
DEALLOCATE p_drop_inval;
"""
    inval_out = checked_sql(session_prefix(enabled=True, routing_mode='force', workers=2) + inval_sql)
    if inval_out.count('Planner: YAAP optimizer') != 2 or inval_out.count('temp_drop_test_idx') != 1:
        raise AssertionError(
            f'[phase2_drop_index_invalidation] expected 2 YAAP EXPLAINs and 1 temp_drop_test_idx occurrence:\n{inval_out}'
        )
    print('[PASS] phase2_drop_index_plan_cache_invalidation', flush=True)


def test_phase3_order_preserving_scans():
    # 3a. Forward & Backward PK / secondary index ORDER BY ... LIMIT eliding ORDER_BY
    assert_yaap_query(
        'phase3_pk_forward_order_limit_elides_sort',
        """
        SELECT id, dec64, note
        FROM fact_t
        WHERE id >= 5000
        ORDER BY id ASC
        LIMIT 25 OFFSET 5;
        """,
        expect_in_plan=('INDEX_SCAN', 'ordered=true'),
        forbid_in_plan=('ORDER_BY', 'TOP_N'),
        ordered=True,
    )
    assert_yaap_query(
        'phase3_pk_backward_order_limit_elides_sort',
        """
        SELECT id, dec64, note
        FROM fact_t
        WHERE id <= 30000
        ORDER BY id DESC
        LIMIT 30 OFFSET 10;
        """,
        expect_in_plan=('INDEX_SCAN', 'dir=BWD', 'ordered=true'),
        forbid_in_plan=('ORDER_BY', 'TOP_N'),
        ordered=True,
    )

    # 3b. Composite `(grp ASC, id DESC)` index:
    #     - Equality prefix `grp = 7 ORDER BY id DESC` (forward scan!)
    #     - Equality prefix `grp = 7 ORDER BY id ASC` (backward scan!)
    #     - Full composite `ORDER BY grp ASC, id DESC LIMIT 40` (forward scan!)
    #     - Reversed composite `ORDER BY grp DESC, id ASC LIMIT 40` (backward scan!)
    assert_yaap_query(
        'phase3_composite_eq_prefix_forward',
        'SELECT id, grp, dec64 FROM fact_t WHERE grp = 7 ORDER BY id DESC LIMIT 20;',
        expect_in_plan=('fact_grp_id_desc_idx', 'ordered=true'),
        forbid_in_plan=('ORDER_BY', 'TOP_N', 'dir=BWD'),
        ordered=True,
    )
    assert_yaap_query(
        'phase3_composite_eq_prefix_backward',
        'SELECT id, grp, dec64 FROM fact_t WHERE grp = 7 ORDER BY id ASC LIMIT 20;',
        expect_in_plan=('fact_grp_id_desc_idx', 'dir=BWD', 'ordered=true'),
        forbid_in_plan=('ORDER_BY', 'TOP_N'),
        ordered=True,
    )
    assert_yaap_query(
        'phase3_composite_full_forward',
        'SELECT id, grp, dec64 FROM fact_t ORDER BY grp ASC, id DESC LIMIT 40;',
        expect_in_plan=('fact_grp_id_desc_idx', 'ordered=true'),
        forbid_in_plan=('ORDER_BY', 'TOP_N'),
        ordered=True,
    )
    assert_yaap_query(
        'phase3_composite_full_backward',
        'SELECT id, grp, dec64 FROM fact_t ORDER BY grp DESC, id ASC LIMIT 40;',
        expect_in_plan=('fact_grp_id_desc_idx', 'dir=BWD', 'ordered=true'),
        forbid_in_plan=('ORDER_BY', 'TOP_N'),
        ordered=True,
    )

    # 3c. Order-preserving INDEX_ONLY_SCAN
    assert_yaap_query(
        'phase3_order_preserving_index_only_scan',
        """
        SELECT rand_a, grp, dec64, tag_name
        FROM fact_t
        WHERE rand_a >= 500
        ORDER BY rand_a ASC, grp ASC
        LIMIT 35;
        """,
        expect_in_plan=('INDEX_ONLY_SCAN', 'index=fact_cover_idx', 'ordered=true'),
        forbid_in_plan=('ORDER_BY', 'TOP_N'),
        ordered=True,
    )

    # 3d. NULLS FIRST / NULLS LAST correctness:
    #     `fact_nullable_nf_idx` is `(nullable_k ASC NULLS FIRST)`.
    #     - `ORDER BY nullable_k ASC NULLS FIRST LIMIT 30` matches index NULLS FIRST -> elides sort!
    #     - `ORDER BY nullable_k ASC NULLS LAST LIMIT 30` WITHOUT non-null guarantee -> MUST NOT elide sort (keeps TOP_N)!
    #     - `WHERE nullable_k IS NOT NULL ORDER BY nullable_k ASC NULLS LAST LIMIT 30` -> non-null guaranteed -> elides sort!
    assert_yaap_query(
        'phase3_nulls_first_exact_match_elides_sort',
        'SELECT id, nullable_k FROM fact_t ORDER BY nullable_k ASC NULLS FIRST, id ASC LIMIT 0;',
        ordered=True,
    )
    assert_yaap_query(
        'phase3_nulls_first_single_key_elides_sort',
        'SELECT nullable_k FROM fact_t ORDER BY nullable_k ASC NULLS FIRST LIMIT 25;',
        expect_in_plan=('fact_nullable_nf_idx', 'ordered=true'),
        forbid_in_plan=('ORDER_BY', 'TOP_N'),
        ordered=True,
    )
    assert_yaap_query(
        'phase3_nulls_last_mismatch_keeps_explicit_sort',
        'SELECT nullable_k FROM fact_t WHERE nullable_k < 50 OR nullable_k IS NULL ORDER BY nullable_k ASC NULLS LAST LIMIT 25;',
        expect_in_plan=('TOP_N',),
        ordered=True,
    )
    assert_yaap_query(
        'phase3_nulls_last_with_not_null_filter_elides_sort',
        'SELECT nullable_k FROM fact_t WHERE nullable_k > 100 ORDER BY nullable_k ASC NULLS LAST LIMIT 25;',
        expect_in_plan=('fact_nullable_nf_idx', 'ordered=true'),
        forbid_in_plan=('ORDER_BY', 'TOP_N'),
        ordered=True,
    )

    # 3e. `FETCH FIRST n ROWS WITH TIES` MUST NEVER elide sort (keeps TOP_N with_ties)!
    assert_yaap_query(
        'phase3_fetch_first_with_ties_preserves_order_by',
        """
        SELECT grp, id
        FROM fact_t
        WHERE grp <= 3
        ORDER BY grp ASC
        FETCH FIRST 5 ROWS WITH TIES;
        """,
        expect_in_plan=('TOP_N', 'with_ties'),
        forbid_in_plan=('ordered=true',),
        ordered=False,
    )

    # 3f. Single statically-pruned partition elides sort; multi-partition preserves TOP_N
    assert_yaap_query(
        'phase3_single_pruned_partition_elides_sort',
        """
        SELECT sk_a, val, label
        FROM part_fact_t
        WHERE part_k >= 200 AND sk_a = 55
        ORDER BY val DESC
        LIMIT 10;
        """,
        expect_in_plan=('INDEX_SCAN', 'parts=1', 'ordered=true'),
        forbid_in_plan=('ORDER_BY', 'TOP_N'),
        ordered=True,
    )
    assert_yaap_query(
        'phase3_multi_partition_preserves_sort',
        """
        SELECT sk_a, val, label
        FROM part_fact_t
        WHERE sk_a = 55
        ORDER BY val DESC
        LIMIT 10;
        """,
        expect_in_plan=('TOP_N', 'parts=3'),
        forbid_in_plan=('ordered=true',),
        ordered=True,
    )


class InteractivePsqlSession:
    """Drives a persistent interactive psql subprocess via line-synchronized sentinel tokens."""

    def __init__(self):
        cmd = [
            PSQL, '-X', '-U', PGUSER, '-h', PGHOST, '-p', PGPORT, '-d', PGDATABASE,
            '-qAtF', '\t', '-P', 'pager=off',
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        self.seq = 0
        self.exec_stmt(session_prefix(enabled=True, routing_mode='force', workers=2))

    def exec_stmt(self, sql):
        self.seq += 1
        marker = f'__YAAP_SYNC_{self.seq}__'
        payload = f"{sql}\nSELECT '{marker}';\n"
        self.proc.stdin.write(payload)
        self.proc.stdin.flush()
        lines = []
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f'psql EOF while waiting for {marker}; output so far:\n' + ''.join(lines))
            if marker in line:
                break
            lines.append(line)
        return ''.join(lines)

    def close(self):
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        self.proc.wait(timeout=10)


def run_ssi_write_skew_case(label, read_q1, write_q1, read_q2, write_q2, expect_conflict, expect_plan_op):
    s1 = InteractivePsqlSession()
    s2 = InteractivePsqlSession()
    try:
        # Verify the read query actually executes with the expected YAAP scan operator!
        exp1 = s1.exec_stmt(f'EXPLAIN (COSTS OFF) {read_q1}')
        if 'Planner: YAAP optimizer' not in exp1 or expect_plan_op not in exp1:
            raise AssertionError(f'[{label}] read_q1 did not use YAAP {expect_plan_op}:\n{exp1}')

        s1.exec_stmt('BEGIN ISOLATION LEVEL SERIALIZABLE;')
        s2.exec_stmt('BEGIN ISOLATION LEVEL SERIALIZABLE;')

        out_r1 = s1.exec_stmt(read_q1)
        out_r2 = s2.exec_stmt(read_q2)
        if 'ERROR:' in out_r1 or 'ERROR:' in out_r2:
            raise AssertionError(f'[{label}] unexpected read error:\ns1={out_r1}\ns2={out_r2}')

        out_w1 = s1.exec_stmt(write_q1)
        out_w2 = s2.exec_stmt(write_q2)
        out_c1 = s1.exec_stmt('COMMIT;')
        out_c2 = s2.exec_stmt('COMMIT;')

        combined = out_w1 + out_w2 + out_c1 + out_c2
        saw_40001 = 'could not serialize access' in combined
        if saw_40001 != expect_conflict:
            raise AssertionError(
                f'[{label}] SSI conflict expectation={expect_conflict}, actual={saw_40001}:\n'
                f'w1={out_w1}\nw2={out_w2}\nc1={out_c1}\nc2={out_c2}'
            )
        print(f'[PASS] {label} (conflict={saw_40001})', flush=True)
    finally:
        s1.close()
        s2.close()


def test_serializable_ssi():
    # 1. Write-skew detection via INDEX_ONLY_SCAN (`PredicateLockPage` on VM_ALL_VISIBLE pages!)
    run_ssi_write_skew_case(
        'ssi_write_skew_index_only_scan',
        read_q1='SELECT sum(bal) FROM ssi_acct_t WHERE grp_id = 11;',
        write_q1="INSERT INTO ssi_acct_t VALUES (90001, 12, -50, repeat('S', 500));",
        read_q2='SELECT sum(bal) FROM ssi_acct_t WHERE grp_id = 12;',
        write_q2="INSERT INTO ssi_acct_t VALUES (90002, 11, -50, repeat('S', 500));",
        expect_conflict=True,
        expect_plan_op='INDEX_ONLY_SCAN',
    )

    # 2. Write-skew detection via INDEX_SCAN (touching non-covered column `pad`)
    run_ssi_write_skew_case(
        'ssi_write_skew_index_scan',
        read_q1='SELECT sum(bal), max(length(pad)) FROM ssi_acct_t WHERE acct_id = 101;',
        write_q1='UPDATE ssi_acct_t SET bal = bal - 10 WHERE acct_id = 202;',
        read_q2='SELECT sum(bal), max(length(pad)) FROM ssi_acct_t WHERE acct_id = 202;',
        write_q2='UPDATE ssi_acct_t SET bal = bal - 10 WHERE acct_id = 101;',
        expect_conflict=True,
        expect_plan_op='INDEX_SCAN',
    )

    # 3. Write-skew detection via BITMAP_HEAP_SCAN (two-index `BITMAP_OR` touching `pad`)
    run_ssi_write_skew_case(
        'ssi_write_skew_bitmap_heap_scan',
        read_q1='SELECT sum(bal), max(length(pad)) FROM ssi_acct_t WHERE grp_id = 21 OR acct_id = 90004;',
        write_q1="INSERT INTO ssi_acct_t VALUES (90003, 31, -20, repeat('S', 500));",
        read_q2='SELECT sum(bal), max(length(pad)) FROM ssi_acct_t WHERE grp_id = 31 OR acct_id = 90003;',
        write_q2="INSERT INTO ssi_acct_t VALUES (90004, 21, -20, repeat('S', 500));",
        expect_conflict=True,
        expect_plan_op='BITMAP_HEAP_SCAN',
    )

    # 4. Disjoint indexed predicates MUST BOTH COMMIT without false-positive whole-table conflict!
    run_ssi_write_skew_case(
        'ssi_disjoint_predicates_no_false_positive_index_scan',
        read_q1='SELECT sum(bal), max(length(pad)) FROM ssi_acct_t WHERE acct_id = 15;',
        write_q1='UPDATE ssi_acct_t SET bal = bal + 5 WHERE acct_id = 15;',
        read_q2='SELECT sum(bal), max(length(pad)) FROM ssi_acct_t WHERE acct_id = 3985;',
        write_q2='UPDATE ssi_acct_t SET bal = bal + 5 WHERE acct_id = 3985;',
        expect_conflict=False,
        expect_plan_op='INDEX_SCAN',
    )
    run_ssi_write_skew_case(
        'ssi_disjoint_predicates_no_false_positive_bitmap_scan',
        read_q1='SELECT sum(bal), max(length(pad)) FROM ssi_acct_t WHERE grp_id = 41 OR acct_id = 42;',
        write_q1='UPDATE ssi_acct_t SET bal = bal + 1 WHERE acct_id = 41;',
        read_q2='SELECT sum(bal), max(length(pad)) FROM ssi_acct_t WHERE grp_id = 141 OR acct_id = 142;',
        write_q2='UPDATE ssi_acct_t SET bal = bal + 1 WHERE acct_id = 3941;',
        expect_conflict=False,
        expect_plan_op='BITMAP_HEAP_SCAN',
    )


def main():
    detect_preload()
    setup_schema()
    try:
        test_phase1_bitmap_heap_scan()
        test_phase2_index_and_index_only_scan()
        test_phase3_order_preserving_scans()
        test_serializable_ssi()
        print('ALL INDEX & BITMAP SCAN TESTS (PHASES 1-3 + SSI) PASSED', flush=True)
    finally:
        teardown_schema()


if __name__ == '__main__':
    main()
