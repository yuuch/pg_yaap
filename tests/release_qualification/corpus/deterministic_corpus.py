"""Deterministic SQL Correctness Corpus for pg_yaap Release Qualification.

Includes:
- Surgical edge-case datasets (empty, 1-row, chunk boundaries 2047/2048/2049/4097,
  skewed NULLs, wide tables, TOAST/HOT updated tuples, numeric/float/date extremes)
- Mini deterministic TPC-H dataset (small row counts for correctness, not benchmarking)
- SQL cases covering types, 3VL, joins, aggregates, sort/limit/TopN, windows,
  subqueries/CTEs, error parity, expected fallbacks, and TPC-H correctness queries.
"""

from __future__ import annotations

from ..diff_runner import DiffCase

CORPUS_SCHEMA_SQL = r"""
DROP SCHEMA IF EXISTS rq CASCADE;
CREATE SCHEMA rq;
SET search_path TO rq, public;

-- 1. Empty & single-row tables
CREATE TABLE rq.empty_t (id int, grp int, val bigint, txt text);
CREATE TABLE rq.one_t (id int, grp int, val bigint, txt text);
INSERT INTO rq.one_t VALUES (1, 10, 42, 'only_row');

-- 2. Chunk boundary tables (kDefaultChunkCapacity = 2048)
CREATE TABLE rq.chunk_2047 (id int, grp int, val bigint, payload text);
INSERT INTO rq.chunk_2047
SELECT g, g % 13, CASE WHEN g % 7 = 0 THEN NULL ELSE g * 11 - 500 END,
       CASE WHEN g % 5 = 0 THEN NULL ELSE 'p_' || g::text END
FROM generate_series(1, 2047) AS g;

CREATE TABLE rq.chunk_2048 (id int, grp int, val bigint);
INSERT INTO rq.chunk_2048 SELECT g, g % 16, g * 3 FROM generate_series(1, 2048) AS g;

CREATE TABLE rq.chunk_2049 (id int, grp int, val bigint);
INSERT INTO rq.chunk_2049 SELECT g, g % 16, CASE WHEN g % 9 = 0 THEN NULL ELSE g * 5 END FROM generate_series(1, 2049) AS g;

CREATE TABLE rq.chunk_4097 (id int, grp int, val bigint);
INSERT INTO rq.chunk_4097 SELECT g, g % 32, g - 2000 FROM generate_series(1, 4097) AS g;

-- 3. Type extremes (int2/4/8, float8 NaN/Inf/-0, numeric(18,3), numeric(38,6), date, ts, text)
CREATE TABLE rq.type_extremes (
    id int,
    i2 smallint,
    i4 integer,
    i8 bigint,
    f8 double precision,
    d18 numeric(18,3),
    d38 numeric(38,6),
    dt date,
    ts timestamp,
    b boolean,
    s text
);
INSERT INTO rq.type_extremes VALUES
(1,  -32768, -2147483648, -9223372036854775808, '-Infinity'::float8, -999999999999999.999, -12345678901234567890123456.123456, '1970-01-01', '1970-01-01 00:00:00', false, ''),
(2,   32767,  2147483647,  9223372036854775807,  'Infinity'::float8,  999999999999999.999,  12345678901234567890123456.123456, '2099-12-31', '2099-12-31 23:59:59', true,  'normal_ascii'),
(3,       0,           0,                    0,        '-0.0'::float8,                0.000,                             0.000000, '2026-06-15', '2026-06-15 12:34:56', true,  'inline12'),
(4,       1,          -1,                   -1,         '0.0'::float8,               -0.001,                            -0.000001, '2026-06-15', '2026-06-15 12:34:56', false, 'longer_than_12_bytes_heap_string_value'),
(5,      42,         100,                 1000,         'NaN'::float8,              123.456,                           987.654321, '2025-02-28', '2025-02-28 08:00:00', NULL,  'unicode_测试_αβγ'),
(6,    NULL,        NULL,                 NULL,                  NULL,                 NULL,                                 NULL,         NULL,                  NULL, NULL,  NULL);

-- 4. Skewed & NULL-heavy join tables (1:N and M:N)
CREATE TABLE rq.j_left (k int, grp int, v1 int, tag text);
INSERT INTO rq.j_left VALUES
(1, 1, 10, 'a'), (1, 1, 20, 'b'), (2, 1, 30, 'c'),
(3, 2, NULL, 'd'), (4, 2, 40, NULL), (NULL, 2, 50, 'n1'), (NULL, 3, 60, 'n2'),
(5, 3, 70, 'only_left');

CREATE TABLE rq.j_right (k int, grp int, v2 int, label text);
INSERT INTO rq.j_right VALUES
(1, 1, 100, 'r1'), (1, 2, 200, 'r2'), (2, 1, NULL, 'r3'),
(3, 2, 300, 'r4'), (6, 3, 600, 'only_right'), (NULL, 1, 700, 'rn1');

CREATE TABLE rq.j_third (k int, weight numeric(10,2));
INSERT INTO rq.j_third VALUES (1, 1.50), (2, 2.25), (3, NULL), (6, 9.99), (NULL, 0.50);

-- 5. TOAST strings + HOT updates & dead tuples
CREATE TABLE rq.toast_hot (id int, k int, val int, big_txt text);
INSERT INTO rq.toast_hot
SELECT g, g % 20, g * 2,
       CASE WHEN g % 3 = 0 THEN repeat('toast_payload_' || g::text || '_', 250)
            WHEN g % 3 = 1 THEN 'short_' || g::text
            ELSE NULL END
FROM generate_series(1, 300) AS g;
UPDATE rq.toast_hot SET val = val + 7 WHERE id % 4 = 0;
DELETE FROM rq.toast_hot WHERE id % 5 = 0;
UPDATE rq.toast_hot SET big_txt = repeat('updated_toast_', 300) WHERE id % 9 = 0;

-- 6. Wide table (32 columns)
CREATE TABLE rq.wide_t (
    c01 int, c02 int, c03 int, c04 int, c05 int, c06 int, c07 int, c08 int,
    c09 bigint, c10 bigint, c11 bigint, c12 bigint, c13 double precision, c14 double precision, c15 numeric(12,2), c16 numeric(12,2),
    c17 text, c18 text, c19 text, c20 text, c21 boolean, c22 boolean, c23 date, c24 date,
    c25 int, c26 int, c27 int, c28 int, c29 int, c30 int, c31 int, c32 int
);
INSERT INTO rq.wide_t
SELECT g, g+1, g+2, g+3, g+4, g+5, g+6, g+7,
       g*10, g*20, g*30, g*40, g*0.5, g*1.25, (g*1.11)::numeric(12,2), (g*2.22)::numeric(12,2),
       't'||g, 'u'||(g%5), CASE WHEN g%4=0 THEN NULL ELSE 'v'||g END, 'w'||(g%7),
       (g%2=0), (g%3=0), DATE '2025-01-01' + (g % 365), DATE '2026-01-01' + (g % 90),
       g%11, g%13, g%17, g%19, g%23, g%29, g%31, g%37
FROM generate_series(1, 200) AS g;

-- 7. Expected fallback test objects (wide numeric, security_barrier view)
CREATE TABLE rq.wide_numeric_t (id int, huge numeric(50, 10));
INSERT INTO rq.wide_numeric_t VALUES (1, 1234567890123456789012345678901234567890.1234567890), (2, -0.0000000001);

CREATE VIEW rq.sec_barrier_v WITH (security_barrier = true) AS
SELECT id, grp, val FROM rq.chunk_2048 WHERE grp < 4;

-- 8. Mini deterministic TPC-H dataset (correctness corpus, NOT a benchmark)
CREATE TABLE rq.region (r_regionkey int, r_name char(25), r_comment text);
INSERT INTO rq.region VALUES
(0, 'AFRICA', 'r0'), (1, 'AMERICA', 'r1'), (2, 'ASIA', 'r2'), (3, 'EUROPE', 'r3'), (4, 'MIDDLE EAST', 'r4');

CREATE TABLE rq.nation (n_nationkey int, n_name char(25), n_regionkey int, n_comment text);
INSERT INTO rq.nation
SELECT g, 'NATION_' || g::text, g % 5, 'nc_' || g::text FROM generate_series(0, 14) AS g;

CREATE TABLE rq.supplier (s_suppkey int, s_name char(25), s_nationkey int, s_acctbal numeric(12,2));
INSERT INTO rq.supplier
SELECT g, 'SUPP_' || g::text, g % 15, (1000.00 + g * 17.25)::numeric(12,2) FROM generate_series(1, 30) AS g;

CREATE TABLE rq.customer (c_custkey int, c_name text, c_nationkey int, c_mktsegment char(10), c_acctbal numeric(12,2));
INSERT INTO rq.customer
SELECT g, 'CUST_' || g::text, g % 15,
       (ARRAY['BUILDING', 'AUTOMOBILE', 'MACHINERY', 'HOUSEHOLD', 'FURNITURE'])[1 + (g % 5)],
       (-100.00 + g * 23.50)::numeric(12,2)
FROM generate_series(1, 80) AS g;

CREATE TABLE rq.part (p_partkey int, p_name text, p_brand char(10), p_type text, p_size int, p_container char(10), p_retailprice numeric(12,2));
INSERT INTO rq.part
SELECT g, 'PART_' || g::text,
       'Brand#' || (1 + (g % 5))::text || (1 + (g % 3))::text,
       CASE WHEN g % 3 = 0 THEN 'PROMO ANODIZED STEEL' ELSE 'STANDARD POLISHED BRASS' END,
       1 + (g % 50),
       (ARRAY['SM CASE', 'SM BOX', 'MED BAG', 'LG CASE', 'WRAP PACK'])[1 + (g % 5)],
       (900.00 + g * 3.75)::numeric(12,2)
FROM generate_series(1, 60) AS g;

CREATE TABLE rq.orders (o_orderkey int, o_custkey int, o_orderstatus char(1), o_totalprice numeric(12,2), o_orderdate date, o_orderpriority char(15), o_shippriority int);
INSERT INTO rq.orders
SELECT g, 1 + ((g * 7) % 80),
       (ARRAY['O', 'F', 'P'])[1 + (g % 3)],
       (500.00 + (g % 40) * 125.50)::numeric(12,2),
       DATE '1993-01-01' + ((g * 11) % 1800),
       (ARRAY['1-URGENT', '2-HIGH', '3-MEDIUM', '4-NOT SPECIFIED', '5-LOW'])[1 + (g % 5)],
       g % 3
FROM generate_series(1, 240) AS g;

CREATE TABLE rq.lineitem (
    l_orderkey int, l_partkey int, l_suppkey int, l_linenumber int,
    l_quantity numeric(12,2), l_extendedprice numeric(12,2), l_discount numeric(12,2), l_tax numeric(12,2),
    l_returnflag char(1), l_linestatus char(1),
    l_shipdate date, l_commitdate date, l_receiptdate date,
    l_shipinstruct char(25), l_shipmode char(10)
);
INSERT INTO rq.lineitem
SELECT o.o_orderkey,
       1 + ((o.o_orderkey * 3 + ln) % 60),
       1 + ((o.o_orderkey + ln * 5) % 30),
       ln,
       (1 + ((o.o_orderkey + ln * 7) % 50))::numeric(12,2),
       ((1 + ((o.o_orderkey + ln * 7) % 50)) * (95.25 + (ln * 11.50)))::numeric(12,2),
       ((o.o_orderkey + ln) % 11 * 0.01)::numeric(12,2),
       ((o.o_orderkey + ln) % 9 * 0.01)::numeric(12,2),
       (ARRAY['R', 'A', 'N'])[1 + ((o.o_orderkey + ln) % 3)],
       (ARRAY['O', 'F'])[1 + ((o.o_orderkey + ln) % 2)],
       o.o_orderdate + (5 + (ln * 7)),
       o.o_orderdate + (10 + (ln * 5)),
       o.o_orderdate + (12 + (ln * 8)),
       (ARRAY['DELIVER IN PERSON', 'COLLECT COD', 'NONE', 'TAKE BACK RETURN'])[1 + ((o.o_orderkey + ln) % 4)],
       (ARRAY['AIR', 'MAIL', 'SHIP', 'TRUCK', 'RAIL', 'FOB', 'REG AIR'])[1 + ((o.o_orderkey + ln) % 7)]
FROM rq.orders o
CROSS JOIN generate_series(1, 3) AS ln;

-- 9. Chained multi-operator fanout (> 2048 rows HAVE_MORE_OUTPUT regression tables)
CREATE TABLE rq.fanout_src (id int, k1 int, k2 int, k3 int);
INSERT INTO rq.fanout_src SELECT g, g % 50, g % 10, g % 25 FROM generate_series(1, 200) AS g;

CREATE TABLE rq.fanout_j1 (k1 int, v1 int);
INSERT INTO rq.fanout_j1 SELECT g, g * 10 FROM generate_series(0, 49) AS g;

CREATE TABLE rq.fanout_j2 (k2 int, v2 int);
INSERT INTO rq.fanout_j2 SELECT g % 10, g FROM generate_series(1, 300) AS g;

CREATE TABLE rq.fanout_j3 (k3 int, v3 int);
INSERT INTO rq.fanout_j3 SELECT g, g * 100 FROM generate_series(0, 24) AS g;

-- 10. Expanded type matrix (float4, timestamptz, time, timetz, interval, uuid, bytea,
--     "char", varchar(n), ENUM, DOMAIN, arrays, ranges), partitioned table with dropped
--     & physically reordered columns, and ICU deterministic / non-deterministic collations.
CREATE TYPE rq.order_stage_enum AS ENUM ('draft', 'queued', 'shipped', 'cancelled');
CREATE DOMAIN rq.pos_amount_dom AS numeric(12, 2) CHECK (VALUE >= 0);

CREATE TABLE rq.type_matrix (
    id int,
    f4 real,
    tstz timestamptz,
    tm time,
    tmtz timetz,
    iv interval,
    u uuid,
    ba bytea,
    ch1 "char",
    vc20 varchar(20),
    st rq.order_stage_enum,
    dom_amt rq.pos_amount_dom,
    ia int[],
    ir int4range,
    nr numrange
);
INSERT INTO rq.type_matrix VALUES
(1, -0.0::real,       '2026-03-08 09:30:00+00'::timestamptz, '00:00:00'::time, '01:15:00+02'::timetz, '-1 year 2 days 03:04:05'::interval, '00000000-0000-0000-0000-000000000000'::uuid, '\x0001ff'::bytea, 'A', 'alpha',      'draft',     0.00,    ARRAY[1, 2, 3],    '[1,10)'::int4range,  '[0.5,9.25]'::numrange),
(2,  1.25::real,      '2026-03-08 10:30:00+00'::timestamptz, '12:34:56'::time, '14:00:00-05'::timetz, '00:00:00'::interval,                'a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11'::uuid, '\x'::bytea,       'z', 'trim_space  ', 'queued',  19.95,   ARRAY[]::int[],    'empty'::int4range,   'empty'::numrange),
(3, 'Infinity'::real, '2026-11-01 08:30:00+00'::timestamptz, '23:59:59'::time, '23:59:59+00'::timetz, '45 days 12:30:00'::interval,        'ffffffff-ffff-ffff-ffff-ffffffffffff'::uuid, '\xdeadbeef'::bytea, '0', 'unicode_礼', 'shipped', 9999.99, ARRAY[10, NULL, 30], '(,100]'::int4range, '(-10.5,)'::numrange),
(4, 'NaN'::real,      '1970-01-01 00:00:00+00'::timestamptz, '06:05:04'::time, '06:05:04-08'::timetz, '-00:30:00'::interval,               '123e4567-e89b-12d3-a456-426614174000'::uuid, '\x414243'::bytea, '!', '',            'cancelled', 42.50,  NULL,              '[5,5]'::int4range,   '[1.25,1.25]'::numrange),
(5,  NULL,            NULL,                                  NULL,             NULL,                  NULL,                                NULL,                                         NULL,              NULL, NULL,         NULL,        NULL,   NULL,              NULL,                 NULL);

CREATE TABLE rq.part_sales (
    sale_id int NOT NULL,
    dead_root_col text,
    region_id int NOT NULL,
    amount numeric(12, 2),
    sale_ts timestamptz
) PARTITION BY LIST (region_id);
ALTER TABLE rq.part_sales DROP COLUMN dead_root_col;

CREATE TABLE rq.part_sales_p0 PARTITION OF rq.part_sales FOR VALUES IN (0, 1);
CREATE TABLE rq.part_sales_p1 (
    region_id int NOT NULL,
    extra_dropped bigint,
    sale_id int NOT NULL,
    amount numeric(12, 2),
    sale_ts timestamptz
);
ALTER TABLE rq.part_sales_p1 DROP COLUMN extra_dropped;
ALTER TABLE rq.part_sales ATTACH PARTITION rq.part_sales_p1 FOR VALUES IN (2, 3);
CREATE TABLE rq.part_sales_def PARTITION OF rq.part_sales DEFAULT;
CREATE INDEX rq_part_sales_region_amt_idx ON rq.part_sales (region_id, amount);

INSERT INTO rq.part_sales (sale_id, region_id, amount, sale_ts)
SELECT g,
       g % 5,
       CASE WHEN g % 11 = 0 THEN NULL ELSE (g * 3.25)::numeric(12, 2) END,
       TIMESTAMPTZ '2026-03-08 06:00:00+00' + (g || ' hours')::interval
FROM generate_series(1, 160) AS g;

DO $$
BEGIN
  IF EXISTS (SELECT 1 FROM pg_collation WHERE collprovider = 'i') THEN
    EXECUTE 'CREATE COLLATION rq.icu_det_und (provider = icu, locale = ''und-x-icu'', deterministic = true)';
    EXECUTE 'CREATE COLLATION rq.icu_ci_nondet (provider = icu, locale = ''und-u-ks-level2'', deterministic = false)';
    EXECUTE 'CREATE TABLE rq.collation_matrix (id int, grp int, s_c text COLLATE "C", s_icu text COLLATE rq.icu_det_und)';
    EXECUTE 'CREATE TABLE rq.collation_nondet_t (id int, s_ci text COLLATE rq.icu_ci_nondet, val int)';
  ELSE
    EXECUTE 'CREATE TABLE rq.collation_matrix (id int, grp int, s_c text COLLATE "C", s_icu text COLLATE "C")';
    EXECUTE 'CREATE TABLE rq.collation_nondet_t (id int, s_ci text COLLATE "C", val int)';
  END IF;
END $$;

INSERT INTO rq.collation_matrix VALUES
(1, 1, 'Alpha', 'Alpha'),
(2, 1, 'alpha', 'alpha'),
(3, 1, 'ström', 'ström'),
(4, 2, 'strom', 'strom'),
(5, 2, 'Zebra', 'Zebra'),
(6, 2, 'äpfel', 'äpfel'),
(7, 3, '',      ''),
(8, 3, NULL,    NULL);

INSERT INTO rq.collation_nondet_t VALUES
(1, ' Cafe ', 10),
(2, ' cafe ', 20),
(3, 'CAFE',   30),
(4, 'cafe',   40),
(5, NULL,     50);

ANALYZE;
"""


def build_deterministic_cases(profile: str = "full") -> list[DiffCase]:
    """Return deterministic SQL differential test cases."""
    cases: list[DiffCase] = [
        # --- Chunk boundaries & empty/single row ---
        DiffCase("chunk_empty_scan", "chunk_boundary", "SELECT id, val FROM rq.empty_t"),
        DiffCase("chunk_empty_agg", "chunk_boundary", "SELECT COUNT(*), COUNT(val), SUM(val), AVG(val), MIN(val), MAX(val) FROM rq.empty_t", gucs={"pg_yaap.numeric_mode": "bounded"}),
        DiffCase("chunk_empty_groupby", "chunk_boundary", "SELECT grp, COUNT(*), SUM(val) FROM rq.empty_t GROUP BY grp"),
        DiffCase("chunk_one_row", "chunk_boundary", "SELECT id, grp, val, txt FROM rq.one_t WHERE val > 0"),
        DiffCase("chunk_2047_agg", "chunk_boundary", "SELECT grp, COUNT(*), COUNT(val), SUM(val), MIN(val), MAX(val) FROM rq.chunk_2047 GROUP BY grp"),
        DiffCase("chunk_2048_exact", "chunk_boundary", "SELECT COUNT(*), SUM(val) FROM rq.chunk_2048 WHERE id % 2 = 0"),
        DiffCase("chunk_2049_boundary", "chunk_boundary", "SELECT grp, COUNT(*), SUM(val) FROM rq.chunk_2049 WHERE val IS NOT NULL GROUP BY grp"),
        DiffCase("chunk_4097_multi", "chunk_boundary", "SELECT grp, COUNT(*), SUM(val) FROM rq.chunk_4097 WHERE val > -500 GROUP BY grp"),

        # --- Type system & 3VL / expressions ---
        DiffCase("types_int_extremes", "type_system", "SELECT id, i2, i4, i8 FROM rq.type_extremes ORDER BY id", ordered=True),
        DiffCase("types_float_specials", "type_system", "SELECT id, f8, f8 = f8 AS eq_self, f8 IS DISTINCT FROM 'NaN'::float8 AS not_nan FROM rq.type_extremes ORDER BY id", ordered=True),
        DiffCase("types_decimal_18_38", "type_system", "SELECT id, d18, d38, d18 + 0.001 AS d18_plus FROM rq.type_extremes WHERE id IN (3, 4, 5, 6) ORDER BY id", ordered=True),
        DiffCase("types_decimal_sum_avg", "type_system", "SELECT SUM(d18), AVG(d18), MIN(d18), MAX(d18) FROM rq.type_extremes WHERE id IN (3, 4, 5, 6)", gucs={"pg_yaap.numeric_mode": "bounded"}),
        DiffCase("types_date_ts_text", "type_system", "SELECT id, dt, ts, b, s, length(s) FROM rq.type_extremes ORDER BY id", ordered=True),
        DiffCase("expr_3vl_boolean", "expressions", "SELECT id, (b AND true) AS a_t, (b AND false) AS a_f, (b OR true) AS o_t, (b OR false) AS o_f, (NOT b) AS nb FROM rq.type_extremes ORDER BY id", ordered=True),
        DiffCase("expr_case_short_circuit", "expressions", "SELECT id, CASE WHEN i4 IS NOT NULL AND i4 <> 0 THEN 100 / i4 ELSE -1 END AS safe_div FROM rq.type_extremes ORDER BY id", ordered=True),
        DiffCase("expr_coalesce_nullif", "expressions", "SELECT id, COALESCE(i4, -999), NULLIF(i4, 0), i4 BETWEEN -1 AND 100 FROM rq.type_extremes ORDER BY id", ordered=True),
        DiffCase("expr_in_not_in_null", "expressions", "SELECT id, i4 IN (0, 1, NULL) AS in_n, i4 NOT IN (0, 1, NULL) AS notin_n, i4 NOT IN (0, 1) AS notin_clean FROM rq.type_extremes ORDER BY id", ordered=True),
        DiffCase("expr_toast_hot_scan", "expressions", "SELECT COUNT(*), SUM(val), COUNT(big_txt), SUM(length(big_txt)) FROM rq.toast_hot WHERE val > 10"),
        DiffCase("expr_wide_table", "expressions", "SELECT c01, c09, c15, c17, c21, c23, c32 FROM rq.wide_t WHERE c01 <= 20 ORDER BY c01", ordered=True),

        # --- Joins (all types + NULL semantics + multi-way) ---
        DiffCase("join_inner_nulls", "joins", "SELECT l.k, l.v1, r.v2, r.label FROM rq.j_left l INNER JOIN rq.j_right r ON l.k = r.k"),
        DiffCase("join_left_null_ext", "joins", "SELECT l.k, l.v1, r.v2, r.label FROM rq.j_left l LEFT JOIN rq.j_right r ON l.k = r.k"),
        DiffCase("join_left_where_right_null", "joins", "SELECT l.k, l.v1, r.v2 FROM rq.j_left l LEFT JOIN rq.j_right r ON l.k = r.k WHERE r.v2 IS NULL"),
        DiffCase("join_right", "joins", "SELECT l.k, l.v1, r.k, r.v2 FROM rq.j_left l RIGHT JOIN rq.j_right r ON l.k = r.k"),
        DiffCase("join_full", "joins", "SELECT l.k, l.v1, r.k, r.v2 FROM rq.j_left l FULL OUTER JOIN rq.j_right r ON l.k = r.k"),
        DiffCase("join_semi_exists", "joins", "SELECT l.k, l.v1 FROM rq.j_left l WHERE EXISTS (SELECT 1 FROM rq.j_right r WHERE r.k = l.k)"),
        DiffCase("join_anti_not_exists", "joins", "SELECT l.k, l.v1 FROM rq.j_left l WHERE NOT EXISTS (SELECT 1 FROM rq.j_right r WHERE r.k = l.k)"),
        DiffCase("join_not_in_with_null", "joins", "SELECT l.k, l.v1 FROM rq.j_left l WHERE l.k NOT IN (SELECT r.k FROM rq.j_right r)"),
        DiffCase("join_not_in_filtered_null", "joins", "SELECT l.k, l.v1 FROM rq.j_left l WHERE l.k NOT IN (SELECT r.k FROM rq.j_right r WHERE r.k IS NOT NULL)"),
        DiffCase("join_cross", "joins", "SELECT l.k, r.k FROM rq.j_left l CROSS JOIN rq.j_right r WHERE l.grp = 1 AND r.grp = 1"),
        DiffCase("join_non_equi_residual", "joins", "SELECT l.k, l.v1, r.v2 FROM rq.j_left l INNER JOIN rq.j_right r ON l.k = r.k AND COALESCE(l.v1, 0) * 10 <= COALESCE(r.v2, 0)"),
        DiffCase("join_3way_agg", "joins", "SELECT l.grp, COUNT(*), SUM(t.weight) FROM rq.j_left l JOIN rq.j_right r ON l.k = r.k LEFT JOIN rq.j_third t ON r.k = t.k GROUP BY l.grp"),
        DiffCase("join_self", "joins", "SELECT a.k, a.v1, b.v1 FROM rq.j_left a JOIN rq.j_left b ON a.grp = b.grp AND a.v1 < b.v1"),
        DiffCase(
            "join_chained_fanout_over_2048_w1",
            "joins",
            "SELECT COUNT(*), SUM(s.id), SUM(j1.v1), SUM(j2.v2), SUM(j3.v3) "
            "FROM rq.fanout_src s "
            "LEFT JOIN rq.fanout_j1 j1 ON s.k1 = j1.k1 "
            "LEFT JOIN rq.fanout_j2 j2 ON s.k2 = j2.k2 "
            "LEFT JOIN rq.fanout_j3 j3 ON s.k3 = j3.k3",
            gucs={"pg_yaap.parallel_max_workers": "1"},
        ),
        DiffCase(
            "join_chained_fanout_over_2048_no_part_probe",
            "joins",
            "SELECT COUNT(*), SUM(s.id), SUM(j1.v1), SUM(j2.v2), SUM(j3.v3) "
            "FROM rq.fanout_src s "
            "LEFT JOIN rq.fanout_j1 j1 ON s.k1 = j1.k1 "
            "LEFT JOIN rq.fanout_j2 j2 ON s.k2 = j2.k2 "
            "LEFT JOIN rq.fanout_j3 j3 ON s.k3 = j3.k3",
            gucs={"pg_yaap.parallel_max_workers": "1"},
        ),
        DiffCase(
            "join_chained_cross_product_fanout_over_2048",
            "joins",
            "SELECT COUNT(*), SUM(s.id), SUM(j1.v1), SUM(j3.v3) "
            "FROM rq.fanout_src s "
            "CROSS JOIN rq.fanout_j1 j1 "
            "LEFT JOIN rq.fanout_j3 j3 ON s.k3 = j3.k3",
            gucs={"pg_yaap.parallel_max_workers": "1"},
        ),

        # --- Aggregates, DISTINCT, HAVING, FILTER ---
        DiffCase("agg_group_null_key", "aggregates", "SELECT k, COUNT(*), COUNT(v1), SUM(v1), MIN(tag), MAX(tag) FROM rq.j_left GROUP BY k"),
        DiffCase("agg_having_filter", "aggregates", "SELECT grp, COUNT(*) FILTER (WHERE val > 0) AS pos_cnt, SUM(val) FILTER (WHERE val IS NOT NULL) AS s FROM rq.chunk_2047 GROUP BY grp HAVING COUNT(*) > 150"),
        DiffCase("agg_distinct", "aggregates", "SELECT DISTINCT grp, (id % 5) AS m FROM rq.chunk_2048"),
        DiffCase("agg_count_distinct", "aggregates", "SELECT grp, COUNT(DISTINCT (id % 7)) FROM rq.chunk_2048 GROUP BY grp"),
        DiffCase("agg_stddev", "aggregates", "SELECT grp, ROUND(STDDEV_SAMP(val)::numeric, 4) FROM rq.chunk_2048 GROUP BY grp", gucs={"pg_yaap.numeric_mode": "bounded"}),

        # --- Sort, Limit, Offset, TopN ---
        DiffCase("sort_nulls_first", "sort_limit", "SELECT id, val FROM rq.chunk_2047 WHERE id <= 30 ORDER BY val ASC NULLS FIRST, id ASC", ordered=True),
        DiffCase("sort_nulls_last", "sort_limit", "SELECT id, val FROM rq.chunk_2047 WHERE id <= 30 ORDER BY val DESC NULLS LAST, id ASC", ordered=True),
        DiffCase("topn_limit_offset", "sort_limit", "SELECT id, val FROM rq.chunk_2049 ORDER BY val DESC NULLS LAST, id ASC LIMIT 15 OFFSET 5", ordered=True),
        DiffCase("limit_zero", "sort_limit", "SELECT id, val FROM rq.chunk_2048 ORDER BY id LIMIT 0", ordered=True),
        DiffCase("fetch_with_ties", "sort_limit", "SELECT grp, id FROM rq.chunk_2048 WHERE id <= 40 ORDER BY grp ASC FETCH FIRST 5 ROWS WITH TIES", ordered=False),

        # --- Window functions ---
        DiffCase("win_row_number_rank", "window", "SELECT id, grp, ROW_NUMBER() OVER (PARTITION BY grp ORDER BY id), RANK() OVER (PARTITION BY grp ORDER BY val NULLS LAST), DENSE_RANK() OVER (PARTITION BY grp ORDER BY val NULLS LAST) FROM rq.chunk_2047 WHERE id <= 50"),
        DiffCase("win_running_sum_lag", "window", "SELECT id, grp, val, SUM(val) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN 2 PRECEDING AND CURRENT ROW), LAG(val, 1, -1) OVER (PARTITION BY grp ORDER BY id) FROM rq.chunk_2048 WHERE id <= 60"),

        # --- Subqueries, CTEs, SetOps ---
        DiffCase("subq_scalar_corr", "subqueries_cte", "SELECT l.k, l.v1, (SELECT MAX(r.v2) FROM rq.j_right r WHERE r.k = l.k) AS max_v2 FROM rq.j_left l"),
        DiffCase("cte_materialized", "subqueries_cte", "WITH c AS MATERIALIZED (SELECT grp, SUM(val) AS sv FROM rq.chunk_2048 GROUP BY grp) SELECT a.grp, a.sv, b.sv FROM c a JOIN c b ON a.grp = b.grp WHERE a.sv > 0"),
        DiffCase("cte_recursive", "subqueries_cte", "WITH RECURSIVE t(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM t WHERE n < 10) SELECT n FROM t ORDER BY n", ordered=True),
        DiffCase("setop_union_all", "subqueries_cte", "SELECT k, v1 FROM rq.j_left WHERE k IS NOT NULL UNION ALL SELECT k, v2 FROM rq.j_right WHERE k IS NOT NULL"),
        DiffCase("setop_union_distinct", "subqueries_cte", "SELECT grp FROM rq.j_left UNION SELECT grp FROM rq.j_right"),

        # --- Error semantic parity (both PG and YAAP must raise matching SQLSTATE) ---
        DiffCase("err_div_by_zero", "error_parity", "SELECT 100 / i4 FROM rq.type_extremes WHERE id = 3", expected_mode="either"),
        DiffCase("err_int8_overflow", "error_parity", "SELECT i8 + 1 FROM rq.type_extremes WHERE id = 2", expected_mode="either"),
        DiffCase("err_invalid_cast", "error_parity", "SELECT s::int FROM rq.type_extremes WHERE id = 2", expected_mode="either"),

        # --- Expected Fallbacks (by design in plan_capability_validator.cpp) ---
        DiffCase("fb_for_update", "expected_fallback", "SELECT id, val FROM rq.one_t FOR UPDATE", expected_mode="expected_fallback", strict_fallback=True),
        DiffCase("fb_system_col_ctid", "expected_fallback", "SELECT ctid, id FROM rq.one_t", expected_mode="expected_fallback", strict_fallback=True),
        DiffCase("fb_volatile_random", "expected_fallback", "SELECT COUNT(*) FROM rq.one_t WHERE random() >= 0", expected_mode="expected_fallback", strict_fallback=True),
        DiffCase("fb_srf_generate_series", "expected_fallback", "SELECT x FROM generate_series(1, 5) AS x ORDER BY x", ordered=True, expected_mode="expected_fallback", strict_fallback=True),
        DiffCase("fb_security_barrier_view", "expected_fallback", "SELECT COUNT(*), SUM(val) FROM rq.sec_barrier_v", expected_mode="expected_fallback", strict_fallback=True),

        # --- Exact VARNUMERIC parity (supported natively in strict mode) ---
        DiffCase("varnumeric_wide_50", "type_extremes", "SELECT id, huge FROM rq.wide_numeric_t ORDER BY id", ordered=True, expected_mode="yaap"),
        DiffCase("varnumeric_strict_avg", "type_extremes", "SELECT AVG(d18) FROM rq.type_extremes WHERE id IN (3, 4, 5)", expected_mode="yaap"),
        DiffCase("varnumeric_strict_div", "type_extremes", "SELECT d18 / 3.000::numeric(10,3) FROM rq.type_extremes WHERE id = 5", expected_mode="yaap"),

        # --- Mini TPC-H correctness queries (small deterministic dataset) ---
        DiffCase(
            "tpch_q1",
            "tpch_correctness",
            """
            SELECT l_returnflag, l_linestatus,
                   SUM(l_quantity) AS sum_qty,
                   SUM(l_extendedprice) AS sum_base_price,
                   SUM(l_extendedprice * (1 - l_discount)) AS sum_disc_price,
                   SUM(l_extendedprice * (1 - l_discount) * (1 + l_tax)) AS sum_charge,
                   AVG(l_quantity) AS avg_qty,
                   AVG(l_extendedprice) AS avg_price,
                   AVG(l_discount) AS avg_disc,
                   COUNT(*) AS count_order
            FROM rq.lineitem
            WHERE l_shipdate <= DATE '1998-09-02'
            GROUP BY l_returnflag, l_linestatus
            ORDER BY l_returnflag, l_linestatus
            """,
            ordered=True,
            gucs={"pg_yaap.numeric_mode": "bounded"},
        ),
        DiffCase(
            "tpch_q3",
            "tpch_correctness",
            """
            SELECT l.l_orderkey,
                   SUM(l.l_extendedprice * (1 - l.l_discount)) AS revenue,
                   o.o_orderdate, o.o_shippriority
            FROM rq.customer c
            JOIN rq.orders o ON c.c_custkey = o.o_custkey
            JOIN rq.lineitem l ON l.l_orderkey = o.o_orderkey
            WHERE c.c_mktsegment = 'BUILDING'
              AND o.o_orderdate < DATE '1996-03-15'
              AND l.l_shipdate > DATE '1995-01-01'
            GROUP BY l.l_orderkey, o.o_orderdate, o.o_shippriority
            ORDER BY revenue DESC, o.o_orderdate ASC, l.l_orderkey ASC
            LIMIT 10
            """,
            ordered=True,
        ),
        DiffCase(
            "tpch_q4",
            "tpch_correctness",
            """
            SELECT o_orderpriority, COUNT(*) AS order_count
            FROM rq.orders o
            WHERE o_orderdate >= DATE '1993-07-01'
              AND o_orderdate < DATE '1995-07-01'
              AND EXISTS (
                  SELECT 1 FROM rq.lineitem l
                  WHERE l.l_orderkey = o.o_orderkey AND l.l_commitdate < l.l_receiptdate
              )
            GROUP BY o_orderpriority
            ORDER BY o_orderpriority
            """,
            ordered=True,
        ),
        DiffCase(
            "tpch_q5",
            "tpch_correctness",
            """
            SELECT n.n_name, SUM(l.l_extendedprice * (1 - l.l_discount)) AS revenue
            FROM rq.customer c
            JOIN rq.orders o ON c.c_custkey = o.o_custkey
            JOIN rq.lineitem l ON l.l_orderkey = o.o_orderkey
            JOIN rq.supplier s ON l.l_suppkey = s.s_suppkey AND c.c_nationkey = s.s_nationkey
            JOIN rq.nation n ON s.s_nationkey = n.n_nationkey
            JOIN rq.region r ON n.n_regionkey = r.r_regionkey
            WHERE r.r_name = 'ASIA'
              AND o.o_orderdate >= DATE '1993-01-01'
              AND o.o_orderdate < DATE '1998-01-01'
            GROUP BY n.n_name
            ORDER BY revenue DESC, n.n_name ASC
            """,
            ordered=True,
        ),
        DiffCase(
            "tpch_q6",
            "tpch_correctness",
            """
            SELECT SUM(l_extendedprice * l_discount) AS revenue
            FROM rq.lineitem
            WHERE l_shipdate >= DATE '1993-01-01'
              AND l_shipdate < DATE '1998-01-01'
              AND l_discount BETWEEN 0.02 AND 0.08
              AND l_quantity < 30
            """,
        ),
        DiffCase(
            "tpch_q12",
            "tpch_correctness",
            """
            SELECT l.l_shipmode,
                   SUM(CASE WHEN o.o_orderpriority = '1-URGENT' OR o.o_orderpriority = '2-HIGH' THEN 1 ELSE 0 END) AS high_line_count,
                   SUM(CASE WHEN o.o_orderpriority <> '1-URGENT' AND o.o_orderpriority <> '2-HIGH' THEN 1 ELSE 0 END) AS low_line_count
            FROM rq.orders o
            JOIN rq.lineitem l ON o.o_orderkey = l.l_orderkey
            WHERE l.l_shipmode IN ('MAIL', 'SHIP')
              AND l.l_commitdate < l.l_receiptdate
              AND l.l_shipdate < l.l_commitdate
            GROUP BY l.l_shipmode
            ORDER BY l.l_shipmode
            """,
            ordered=True,
        ),
        DiffCase(
            "tpch_q14",
            "tpch_correctness",
            """
            SELECT 100.00 * SUM(CASE WHEN p.p_type LIKE 'PROMO%' THEN l.l_extendedprice * (1 - l.l_discount) ELSE 0 END)
                   / NULLIF(SUM(l.l_extendedprice * (1 - l.l_discount)), 0) AS promo_revenue
            FROM rq.lineitem l
            JOIN rq.part p ON l.l_partkey = p.p_partkey
            WHERE l.l_shipdate >= DATE '1993-01-01' AND l.l_shipdate < DATE '1998-01-01'
            """,
            gucs={"pg_yaap.numeric_mode": "bounded"},
        ),
        DiffCase(
            "tpch_q18",
            "tpch_correctness",
            """
            SELECT c.c_name, c.c_custkey, o.o_orderkey, o.o_orderdate, o.o_totalprice, SUM(l.l_quantity) AS total_qty
            FROM rq.customer c
            JOIN rq.orders o ON c.c_custkey = o.o_custkey
            JOIN rq.lineitem l ON o.o_orderkey = l.l_orderkey
            WHERE o.o_orderkey IN (
                SELECT l_orderkey FROM rq.lineitem GROUP BY l_orderkey HAVING SUM(l_quantity) > 80
            )
            GROUP BY c.c_name, c.c_custkey, o.o_orderkey, o.o_orderdate, o.o_totalprice
            ORDER BY o.o_totalprice DESC, o.o_orderdate ASC, o.o_orderkey ASC
            LIMIT 10
            """,
            ordered=True,
        ),

        # --- DuckDB-style MetaPipeline, Multi-Producer Shared Sink & 3-Role Hybrid Hash Join ---
        DiffCase(
            "meta_union_all_3branch_shared_agg",
            "meta_pipeline",
            """
            SELECT grp, COUNT(*), SUM(val)
            FROM (
                SELECT grp, val FROM rq.chunk_2047 WHERE val IS NOT NULL
                UNION ALL
                SELECT grp, val FROM rq.chunk_2048
                UNION ALL
                SELECT grp % 16 AS grp, val FROM rq.chunk_4097
            ) u
            GROUP BY grp
            ORDER BY grp
            """,
            ordered=True,
            gucs={"pg_yaap.parallel_max_workers": "4"},
        ),
        DiffCase(
            "meta_union_all_window_fusion",
            "meta_pipeline",
            """
            SELECT grp, id, val,
                   ROW_NUMBER() OVER (PARTITION BY grp ORDER BY id ASC, val ASC) AS rn,
                   SUM(val) OVER (PARTITION BY grp ORDER BY id ASC, val ASC) AS rsum
            FROM (
                SELECT id, grp, val FROM rq.chunk_2048 WHERE id <= 40
                UNION ALL
                SELECT id + 10000 AS id, grp, val FROM rq.chunk_2049 WHERE id <= 40 AND val IS NOT NULL
            ) u
            ORDER BY grp, rn
            """,
            ordered=True,
            gucs={"pg_yaap.parallel_max_workers": "4"},
        ),
        DiffCase(
            "meta_union_all_limit_early_saturation",
            "meta_pipeline",
            """
            SELECT COUNT(*) FROM (
                SELECT 1 AS x FROM rq.chunk_2048
                UNION ALL
                SELECT 1 AS x FROM rq.chunk_4097
                LIMIT 17
            ) s
            """,
            gucs={"pg_yaap.parallel_max_workers": "4"},
        ),
        DiffCase(
            "hybrid_chained_3way_fanout_w4",
            "meta_pipeline",
            "SELECT COUNT(*), SUM(s.id), SUM(j1.v1), SUM(j2.v2), SUM(j3.v3) "
            "FROM rq.fanout_src s "
            "LEFT JOIN rq.fanout_j1 j1 ON s.k1 = j1.k1 "
            "LEFT JOIN rq.fanout_j2 j2 ON s.k2 = j2.k2 "
            "LEFT JOIN rq.fanout_j3 j3 ON s.k3 = j3.k3",
            gucs={"pg_yaap.parallel_max_workers": "4"},
        ),
        DiffCase(
            "hybrid_right_full_chained_w4",
            "meta_pipeline",
            """
            SELECT COALESCE(l.k, r.k, t.k, -1) AS ck,
                   COUNT(*),
                   SUM(COALESCE(l.v1, 0)),
                   SUM(COALESCE(r.v2, 0)),
                   COUNT(t.weight),
                   SUM(COALESCE(t.weight, 0.00))
            FROM rq.j_left l
            RIGHT JOIN rq.j_right r ON l.k = r.k
            FULL OUTER JOIN rq.j_third t ON r.k = t.k
            GROUP BY COALESCE(l.k, r.k, t.k, -1)
            ORDER BY ck
            """,
            ordered=True,
            gucs={"pg_yaap.parallel_max_workers": "4"},
        ),
        DiffCase(
            "hybrid_join_limit_early_saturation",
            "meta_pipeline",
            """
            SELECT COUNT(*) FROM (
                SELECT 1 AS one
                FROM rq.chunk_2048 a
                JOIN rq.chunk_4097 b ON a.grp = (b.grp % 16)
                LIMIT 11
            ) q
            """,
            gucs={"pg_yaap.parallel_max_workers": "4"},
        ),
        DiffCase(
            "hybrid_join_limit_zero_cleanup",
            "meta_pipeline",
            "SELECT a.id, b.val FROM rq.chunk_2048 a JOIN rq.chunk_4097 b ON a.id = b.id LIMIT 0",
            ordered=True,
            gucs={"pg_yaap.parallel_max_workers": "4"},
        ),
        DiffCase(
            "multi_consumer_union_into_non_hybrid_join",
            "meta_pipeline",
            """
            SELECT u.grp, COUNT(*), SUM(u.val + j.v1)
            FROM (
                SELECT grp, val FROM rq.chunk_2048 WHERE id <= 200
                UNION ALL
                SELECT grp, val FROM rq.chunk_2049 WHERE id <= 200 AND val IS NOT NULL
            ) u
            JOIN rq.fanout_j1 j ON u.grp = j.k1
            GROUP BY u.grp
            ORDER BY u.grp
            """,
            ordered=True,
            gucs={"pg_yaap.parallel_max_workers": "1"},
        ),

        # --- Expanded type matrix, TimeZone sensitivity, dropped-column partitions & ICU collations ---
        DiffCase(
            "types_matrix_scalar_and_specials",
            "type_system",
            """
            SELECT id, f4, f4 = 0.0::real AS is_zero, tm, ch1, vc20, length(vc20)
            FROM rq.type_matrix
            ORDER BY id
            """,
            ordered=True,
            expected_mode="either",
        ),
        DiffCase(
            "tz_america_los_angeles_dst_extract",
            "session_env",
            """
            SELECT region_id,
                   COUNT(*),
                   SUM(CASE WHEN EXTRACT(HOUR FROM sale_ts) BETWEEN 0 AND 11 THEN 1 ELSE 0 END) AS am_cnt
            FROM rq.part_sales
            GROUP BY region_id
            ORDER BY region_id
            """,
            ordered=True,
            expected_mode="either",
            gucs={"TimeZone": "'America/Los_Angeles'"},
        ),
        DiffCase(
            "tz_asia_tokyo_timestamptz_filter",
            "session_env",
            """
            SELECT sale_id, region_id, amount
            FROM rq.part_sales
            WHERE sale_ts >= '2026-03-09 00:00:00+09'::timestamptz
              AND amount IS NOT NULL
            ORDER BY sale_id
            LIMIT 20
            """,
            ordered=True,
            expected_mode="either",
            gucs={"TimeZone": "'Asia/Tokyo'"},
        ),
        DiffCase(
            "part_dropped_reordered_cols_agg_join",
            "partitioning",
            """
            SELECT p.region_id, COUNT(*), COUNT(p.amount), SUM(COALESCE(p.amount, 0)), MAX(r.r_name)
            FROM rq.part_sales p
            JOIN rq.region r ON p.region_id = r.r_regionkey
            WHERE p.sale_id <= 140
            GROUP BY p.region_id
            ORDER BY p.region_id
            """,
            ordered=True,
        ),
        DiffCase(
            "collation_icu_det_sort_and_group",
            "collation",
            """
            SELECT s_icu, s_c, grp
            FROM rq.collation_matrix
            WHERE s_icu IS NOT NULL
            ORDER BY s_icu ASC, id ASC
            """,
            ordered=True,
            expected_mode="either",
        ),
        DiffCase(
            "collation_icu_nondet_group_parity",
            "collation",
            """
            SELECT s_ci, COUNT(*), SUM(val)
            FROM rq.collation_nondet_t
            WHERE s_ci IS NOT NULL
            GROUP BY s_ci
            """,
            ordered=False,
            expected_mode="either",
        ),
    ]

    if profile == "smoke":
        # Fast curated subset (~18 cases) covering all major layers for Smoke CI
        smoke_ids = {
            "chunk_empty_agg",
            "chunk_2049_boundary",
            "types_float_specials",
            "expr_case_short_circuit",
            "join_left_null_ext",
            "join_anti_not_exists",
            "join_chained_fanout_over_2048_w1",
            "agg_having_filter",
            "topn_limit_offset",
            "win_row_number_rank",
            "cte_recursive",
            "fb_for_update",
            "tpch_q1",
            "tpch_q3",
            "meta_union_all_3branch_shared_agg",
            "meta_union_all_window_fusion",
            "hybrid_chained_3way_fanout_w4",
            "hybrid_right_full_chained_w4",
        }
        return [c for c in cases if c.case_id in smoke_ids]
    return cases
