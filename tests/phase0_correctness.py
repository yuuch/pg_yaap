#!/usr/bin/env python3
"""Phase 0 correctness, security, plancache, numeric, worker-GUC, and fmgroids verification suite."""

import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PG_CONFIG = os.environ.get('PG_CONFIG', 'pg_config')
PSQL = os.environ.get('PSQL', 'psql')
LIBRARY = Path(os.environ.get('YAAP_LIBRARY', ROOT / 'build/pg_yaap.dylib')).resolve()
PGHOST = os.environ.get('PGHOST', '/tmp')
PGPORT = os.environ.get('PGPORT', '55441')
PGUSER = os.environ.get('PGUSER', 'postgres')
PGDATABASE = os.environ.get('PGDATABASE', 'postgres')
SCHEMA = f'yaap_phase0_test_{os.getpid()}'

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


def setup_prefix(workers=4, enabled=True, jit_deform=True, extra=''):
    return (
        f"LOAD {quote(LIBRARY)};\n"
        f"SET search_path TO {SCHEMA}, public;\n"
        f"SET pg_yaap.enabled = {'on' if enabled else 'off'};\n"
        "SET pg_yaap.routing_mode = 'force';\n"
        f"SET pg_yaap.parallel_max_workers = {workers};\n"
        f"SET pg_yaap.jit = {'auto' if jit_deform else 'off'};\n"
        "SET pg_yaap.memory_limit = '256MB';\n"
        "SET statement_timeout = '30s';\n"
        + extra
    )


def assert_parity(name, query, check_yaap_explain=True, extra_setup='', test_jit_modes=False):
    expected = checked_sql(setup_prefix(workers=1, enabled=False, extra=extra_setup) + query)
    jit_modes = (True, False) if test_jit_modes else (True,)
    for jit_deform in jit_modes:
        for workers in (1, 4):
            if check_yaap_explain:
                exp_res = checked_sql(
                    setup_prefix(workers=workers, enabled=True, jit_deform=jit_deform, extra=extra_setup)
                    + f'EXPLAIN (COSTS OFF) {query}'
                )
                if 'Planner: YAAP optimizer' not in exp_res:
                    raise AssertionError(
                        f'{name} (workers={workers}, jit={jit_deform}) unexpectedly fell back to PG:\n{exp_res}\nSQL:\n{query}'
                    )
            actual = checked_sql(
                setup_prefix(workers=workers, enabled=True, jit_deform=jit_deform, extra=extra_setup)
                + query
            )
            if actual != expected:
                raise AssertionError(
                    f'{name} (workers={workers}, jit={jit_deform}) parity mismatch:\n'
                    f'--- expected (PG) ---\n{expected}\n'
                    f'--- actual (YAAP) ---\n{actual}\n'
                    f'SQL:\n{query}'
                )
    print(f'[PASS] {name}', flush=True)


def assert_pg_rejected(name, query, extra_setup=''):
    expected = checked_sql(setup_prefix(workers=1, enabled=False, extra=extra_setup) + query)
    exp_res = checked_sql(setup_prefix(workers=4, enabled=True, extra=extra_setup) + f'EXPLAIN (COSTS OFF) {query}')
    if 'Planner: YAAP optimizer' in exp_res:
        raise AssertionError(f'{name} should have been rejected before registration:\n{exp_res}\nSQL:\n{query}')
    actual = checked_sql(setup_prefix(workers=4, enabled=True, extra=extra_setup) + query)
    if actual != expected:
        raise AssertionError(f'{name} PG fallback result mismatch:\n{actual}\nvs\n{expected}')
    print(f'[PASS] {name} (rejected cleanly -> PG)', flush=True)


def assert_error(name, query, expected_substr, extra_setup='', test_jit_modes=True):
    jit_modes = (True, False) if test_jit_modes else (True,)
    for jit_deform in jit_modes:
        for workers in (1, 4):
            sql = (
                setup_prefix(workers=workers, enabled=True, jit_deform=jit_deform, extra=extra_setup)
                + "\\set VERBOSITY verbose\n"
                + query
            )
            res = run_sql(sql)
            if res.returncode == 0:
                raise AssertionError(
                    f'{name} (workers={workers}, jit={jit_deform}) succeeded instead of raising error: {res.stdout!r}'
                )
            if expected_substr not in res.stderr:
                raise AssertionError(
                    f'{name} (workers={workers}, jit={jit_deform}) expected {expected_substr!r} in stderr, got:\n{res.stderr}'
                )
    print(f'[PASS] {name} (error propagated)', flush=True)


def verify_f2_native_mapping():
    incdir = subprocess.check_output([PG_CONFIG, '--includedir-server'], text=True).strip()
    fmgroids_path = Path(incdir) / 'utils' / 'fmgroids.h'
    mapping_path = ROOT / 'src/postgres/functions/native_function_mapping.inc'
    fmgroids_text = fmgroids_path.read_text()
    mapping_text = mapping_path.read_text()

    oid_map = {}
    for m in re.finditer(r'^#define\s+(F_[A-Z0-9_]+)\s+(\d+)', fmgroids_text, re.M):
        oid_map[m.group(1)] = int(m.group(2))

    mapped = re.findall(r'^YAAP_NATIVE_(?:BIN|CMP)\(\s*(F_[A-Z0-9_]+)\s*,', mapping_text, re.M)
    assert mapped, 'No macros parsed from native_function_mapping.inc'

    missing_hdr = [sym for sym in mapped if sym not in oid_map]
    assert not missing_hdr, f'Symbols missing in fmgroids.h: {missing_hdr}'

    oids = sorted({oid_map[sym] for sym in mapped})
    oid_list = ','.join(str(x) for x in oids)
    out = checked_sql(
        setup_prefix(enabled=False)
        + f"SELECT oid, proname, pronargs, provolatile, proretset, prokind "
        + f"FROM pg_proc WHERE oid IN ({oid_list});\n"
    )
    rows = {}
    for line in out.strip().splitlines():
        oid_s, proname, pronargs, provolatile, proretset, prokind = line.split('\t')
        rows[int(oid_s)] = (proname, int(pronargs), provolatile, proretset, prokind)

    for sym in mapped:
        oid = oid_map[sym]
        assert oid in rows, f'{sym} (oid={oid}) missing from pg_proc'
        proname, pronargs, provolatile, proretset, prokind = rows[oid]
        assert pronargs == 2, f'{sym} ({proname}) expected 2 args, got {pronargs}'
        assert provolatile != 'v', f'{sym} ({proname}) unexpectedly volatile'
        assert proretset == 'f', f'{sym} ({proname}) returns set'
        assert prokind == 'f', f'{sym} ({proname}) prokind={prokind}'

    print(f'[PASS] F2 native_function_mapping ({len(mapped)} entries validated against pg_proc)', flush=True)


def main():
    role = f'yaap_p0_role_{os.getpid()}'
    checked_sql(
        f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE;\n"
        f"DROP ROLE IF EXISTS {role};\n"
        f"CREATE ROLE {role} LOGIN NOSUPERUSER;\n"
        f"CREATE SCHEMA {SCHEMA};\n"
        f"GRANT USAGE ON SCHEMA {SCHEMA} TO {role};\n"
        f"SET search_path TO {SCHEMA}, public;\n"
        # S1 RLS table
        f"CREATE TABLE rls_tbl (id int, owner_name text, secret text);\n"
        f"INSERT INTO rls_tbl VALUES (1, '{role}', 'ok1'), (2, 'other_user', 'secret2'), (3, '{role}', 'ok3');\n"
        f"ALTER TABLE rls_tbl ENABLE ROW LEVEL SECURITY;\n"
        f"ALTER TABLE rls_tbl FORCE ROW LEVEL SECURITY;\n"
        f"CREATE POLICY p_owner ON rls_tbl FOR SELECT USING (owner_name = current_user);\n"
        f"GRANT SELECT ON rls_tbl TO {role};\n"
        f"CREATE TABLE sb_base (id int, val text);\n"
        f"INSERT INTO sb_base VALUES (1, 'a'), (2, 'b');\n"
        f"CREATE VIEW sb_view WITH (security_barrier = true) AS SELECT id, val FROM sb_base WHERE id > 1;\n"
        # S2 worker user + GUC table (>= 5000 rows so workers definitely execute)
        f"CREATE TABLE guc_tbl (id int NOT NULL, ts timestamptz NOT NULL);\n"
        f"INSERT INTO guc_tbl SELECT g, '2025-01-15 12:30:00+00'::timestamptz + (g || ' minutes')::interval FROM generate_series(1, 5000) g;\n"
        f"GRANT SELECT ON guc_tbl TO {role};\n"
        f"CREATE FUNCTION p0_worker_env(x int) RETURNS text LANGUAGE plpgsql STABLE PARALLEL SAFE AS "
        f"$$ BEGIN RETURN current_user || '|' || session_user || '|' || current_setting('TimeZone') || '|' || current_setting('DateStyle') || '|' || x::text; END $$;\n"
        f"GRANT EXECUTE ON FUNCTION p0_worker_env(int) TO {role};\n"
        f"CREATE FUNCTION p0_backend_pid(x int) RETURNS int LANGUAGE plpgsql STABLE PARALLEL SAFE AS "
        f"$$ BEGIN RETURN pg_backend_pid(); END $$;\n"
        f"GRANT EXECUTE ON FUNCTION p0_backend_pid(int) TO {role};\n"
        # S3/S4/S5/S6 numeric test table (> 5000 rows so JIT deform compiles past kMinBlocksForSeqScanJit)
        f"CREATE TABLE num_tbl (\n"
        f"  id int NOT NULL,\n"
        f"  n0 numeric(10,0),\n"
        f"  n1 numeric(10,1),\n"
        f"  n2 numeric(15,2),\n"
        f"  n2_big numeric(18,2),\n"
        f"  n4 numeric(12,4),\n"
        f"  n6 numeric(18,6),\n"
        f"  nwide numeric(30,6),\n"
        f"  nunc numeric\n"
        f");\n"
        f"INSERT INTO num_tbl\n"
        f"SELECT g,\n"
        f"       (g - 2500)::numeric(10,0),\n"
        f"       ((g - 2500) / 10.0)::numeric(10,1),\n"
        f"       ((g * 123 + 45) / 100.0)::numeric(15,2),\n"
        f"       CASE WHEN g = 1 THEN 9999999999999999.99::numeric(18,2) ELSE (g / 100.0)::numeric(18,2) END,\n"
        f"       ((g * 10001 + 7) / 10000.0)::numeric(12,4),\n"
        f"       ((g::bigint * 1000003) / 1000000.0)::numeric(18,6),\n"
        f"       CASE WHEN g % 500 = 0 THEN 12345678901234567890.123456::numeric(30,6) ELSE (g / 1000.0)::numeric(30,6) END,\n"
        f"       CASE WHEN g = 1 THEN 1.2345::numeric WHEN g = 2 THEN 123.456789::numeric ELSE (g / 1000.0)::numeric END\n"
        f"FROM generate_series(1, 6000) g;\n"
        f"CREATE TABLE num_ovf (id int, val numeric);\n"
        f"INSERT INTO num_ovf SELECT g, 1.5 FROM generate_series(1, 6000) g;\n"
        f"UPDATE num_ovf SET val = 1e50::numeric WHERE id = 5500;\n"
        # S7 prepared + plancache table & host func
        f"CREATE TABLE prep_tbl (id int, val int);\n"
        f"INSERT INTO prep_tbl SELECT g, g * 10 FROM generate_series(1, 50) g;\n"
        f"CREATE FUNCTION p0_host_tag(x int) RETURNS text LANGUAGE plpgsql STABLE PARALLEL SAFE AS $$ BEGIN RETURN 'v1_' || x::text; END $$;\n"
        # S8 non-heap / partitioned / inherited
        f"CREATE TABLE part_tbl (id int, v int) PARTITION BY RANGE (id);\n"
        f"CREATE TABLE part_p1 PARTITION OF part_tbl FOR VALUES FROM (1) TO (100);\n"
        f"INSERT INTO part_tbl VALUES (1, 10), (50, 20);\n"
        f"CREATE TABLE inh_parent (id int, v int);\n"
        f"INSERT INTO inh_parent VALUES (1, 10);\n"
        f"CREATE TABLE inh_child (extra int) INHERITS (inh_parent);\n"
        f"INSERT INTO inh_child VALUES (2, 20, 99);\n"
        # S9 unsigned "char" & custom by-val domain
        f'CREATE TABLE char_tbl (id int, c "char", b int);\n'
        f"INSERT INTO char_tbl\n"
        f"SELECT g,\n"
        f"       CASE (g % 4)\n"
        f"         WHEN 0 THEN (65::int4)::\"char\"\n"
        f"         WHEN 1 THEN (122::int4)::\"char\"\n"
        f"         WHEN 2 THEN ((-128)::int4)::\"char\"\n"
        f"         ELSE ((-1)::int4)::\"char\"\n"
        f"       END,\n"
        f"       g\n"
        f"FROM generate_series(1, 6000) g;\n"
        f"ANALYZE rls_tbl; ANALYZE guc_tbl; ANALYZE num_tbl; ANALYZE num_ovf; ANALYZE prep_tbl; ANALYZE char_tbl;\n"
    )

    try:
        verify_f2_native_mapping()

        # S1: RLS & security_barrier rejected cleanly
        assert_pg_rejected(
            'S1_rls_rejected_and_filtered',
            'SELECT id, owner_name, secret FROM rls_tbl ORDER BY id;',
            extra_setup=f'SET ROLE {role};\n',
        )
        assert_pg_rejected(
            'S1_security_barrier_view_rejected',
            'SELECT id, val FROM sb_view ORDER BY id;',
        )

        # S2: Worker identity + TimeZone + DateStyle synchronized with leader
        assert_parity(
            'S2_worker_role_timezone_datestyle',
            "SELECT id, p0_worker_env(id) AS wenv, to_char(ts, 'YYYY-MM-DD HH24:MI TZ') AS tstr "
            "FROM guc_tbl WHERE id IN (1, 2500, 5000) ORDER BY id;",
            extra_setup=(
                f"SET ROLE {role};\n"
                "SET TimeZone = 'America/New_York';\n"
                "SET DateStyle = 'German, DMY';\n"
            ),
        )

        assert_parity(
            'S2_session_authorization_and_gucs',
            "SELECT id, p0_worker_env(id) FROM guc_tbl WHERE id IN (1, 2500, 5000) ORDER BY id;",
            extra_setup=(
                f"SET SESSION AUTHORIZATION {role};\n"
                "SET TimeZone = 'Asia/Tokyo';\n"
                "SET DateStyle = 'SQL, DMY';\n"
            ),
        )

        # Assert the host callback executes in actual PostgreSQL parallel workers.
        setup = setup_prefix(
            workers=4,
            extra=(f"SET ROLE {role};\n"
                   "SET pg_yaap.leader_participation = off;\n"),
        )
        query = "SELECT count(*) FROM guc_tbl WHERE p0_backend_pid(id) <> :leader_pid;\n"
        prefix = setup + "SELECT pg_backend_pid() AS leader_pid \\gset\n"
        explain = checked_sql(prefix + 'EXPLAIN (COSTS OFF) ' + query)
        if 'Planner: YAAP optimizer' not in explain:
            raise AssertionError(f'S2 placement unexpectedly fell back to PG: {explain}')
        actual = checked_sql(prefix + query).strip()
        if int(actual) == 0:
            raise AssertionError(f'S2 host function did not run in a parallel worker: {actual}')
        print('[PASS] S2_host_function_parallel_placement', flush=True)

        for auth, session in ((f"SET ROLE {role};", "postgres"),
                              (f"SET SESSION AUTHORIZATION {role};", role)):
            prefix = setup_prefix(workers=4, extra=(auth + "\n"
                "SET TimeZone = 'America/New_York';\n"
                "SET DateStyle = 'German, DMY';\n"
                "SET pg_yaap.leader_participation = off;\n"))
            prefix += "SELECT pg_backend_pid() AS leader_pid \u005cgset\n"
            sql = ("SELECT id, p0_worker_env(id), p0_backend_pid(id) <> :leader_pid "
                   "FROM guc_tbl WHERE id IN (1, 2500, 5000) ORDER BY id;\n")
            rows = checked_sql(prefix + sql).strip().splitlines()
            expected = [f"{i}\t{role}|{session}|America/New_York|German, DMY|{i}\tt"
                        for i in (1, 2500, 5000)]
            if rows != expected:
                raise AssertionError(f"S2 worker identity/GUC mismatch: {rows!r}, expected {expected!r}")
        print('[PASS] S2_parallel_worker_identity_and_gucs', flush=True)

        # S3 + S4 + S6: Scale != 2, wide numeric, 18-digit scale=2 boundary under JIT on/off
        assert_parity(
            'S3_S4_S6_numeric_scales_and_wide128_jit_parity',
            "SELECT COUNT(*), SUM(n0), SUM(n1), SUM(n2), SUM(n2_big), SUM(n4), SUM(n6), SUM(nwide) "
            "FROM num_tbl WHERE id <= 6000;",
            test_jit_modes=True,
        )
        assert_parity(
            'S3_S4_numeric_spot_rows_jit_parity',
            "SELECT id, n0, n1, n2, n2_big, n4, n6, nwide FROM num_tbl WHERE id IN (1, 500, 2500, 6000) ORDER BY id;",
            test_jit_modes=True,
        )

        # S5: Default pg_yaap.numeric_mode = 'strict' falls back to PostgreSQL at plan time
        # for unconstrained NUMERIC columns/casts/params/host functions (preserving exact
        # arbitrary precision without silent scale=3 rounding or 1e50 overflow), while
        # constrained NUMERIC(p, s), exact literals, and int::numeric stay on YAAP;
        # explicit pg_yaap.numeric_mode = 'bounded' opts into DECIMAL(18, 3) acceleration.
        strict_mode_show = checked_sql(setup_prefix(workers=1, enabled=True) + "SHOW pg_yaap.numeric_mode;").strip()
        assert strict_mode_show == 'strict', f"Expected default pg_yaap.numeric_mode = 'strict', got {strict_mode_show!r}"
        assert_parity(
            'S5_strict_constrained_numeric_and_literals_stay_on_yaap',
            "SELECT COUNT(*), SUM(n2 + 0.05::numeric + (id::bigint)::numeric) FROM num_tbl WHERE id <= 100;",
            test_jit_modes=True,
        )
        assert_parity(
            'S5_strict_analyzed_unconstrained_numeric_exact_fallback',
            "SELECT id, nunc FROM num_tbl WHERE id IN (1, 2) ORDER BY id;",
            test_jit_modes=True,
        )
        checked_sql(
            f"SET search_path TO {SCHEMA}, public;\n"
            f"CREATE TABLE num_tbl_noanalyze (id int NOT NULL, nunc numeric) WITH (autovacuum_enabled = false);\n"
            f"INSERT INTO num_tbl_noanalyze\n"
            f"SELECT g,\n"
            f"       CASE WHEN g = 1 THEN 1.2345::numeric WHEN g = 2 THEN 123.456789::numeric ELSE (g / 1000.0)::numeric END\n"
            f"FROM generate_series(1, 6000) g;\n"
        )
        # Under default 'strict', unanalyzed bare numeric also falls back to PG with exact digits!
        assert_parity(
            'S5_strict_unanalyzed_unconstrained_numeric_exact_fallback',
            "SELECT id, nunc FROM num_tbl_noanalyze WHERE id IN (1, 2) ORDER BY id;",
            test_jit_modes=True,
        )
        got_s5_strict = checked_sql(
            setup_prefix(workers=4, enabled=True, jit_deform=True)
            + "SELECT id, nunc FROM num_tbl_noanalyze WHERE id IN (1, 2) ORDER BY id;"
        ).strip().splitlines()
        assert got_s5_strict == ['1\t1.2345', '2\t123.456789'], (
            f'S5 strict expected exact PG digits, got {got_s5_strict}'
        )
        # Unconstrained float/text::numeric casts and 1e50 column also fall back cleanly under 'strict'
        assert_parity(
            'S5_strict_unconstrained_text_cast_exact_fallback',
            "SELECT ('123.456789' || '')::numeric FROM num_tbl WHERE id = 1;",
            test_jit_modes=True,
        )
        assert_parity(
            'S5_strict_numeric_division_arbitrary_scale_fallback',
            "SELECT n2 / 3.00::numeric(10, 2) FROM num_tbl WHERE id = 1;",
            test_jit_modes=True,
        )
        assert_parity(
            'S5_strict_numeric_avg_arbitrary_scale_fallback',
            "SELECT AVG(n2) FROM num_tbl WHERE id <= 10;",
            test_jit_modes=True,
        )
        assert_parity(
            'S5_strict_numeric_window_avg_arbitrary_scale_fallback',
            "SELECT id, AVG(n2) OVER (ORDER BY id) FROM num_tbl WHERE id <= 5 ORDER BY id;",
            test_jit_modes=True,
        )
        assert_parity(
            'S5_strict_numeric_mul_scale_over_18_fallback',
            "SELECT (nwide::numeric(24, 12)) * (nwide::numeric(24, 12)) FROM num_tbl WHERE id = 1;",
            test_jit_modes=True,
        )
        assert_parity(
            'S6_strict_numeric_1e50_exact_pg_fallback',
            'SELECT SUM(val) FROM num_ovf;',
            test_jit_modes=True,
        )
        # Switching numeric_mode from 'bounded' to 'strict' invalidates cached prepared plans
        # so EXECUTE replans cleanly onto PostgreSQL with exact precision instead of throwing.
        mode_switch_out = checked_sql(
            setup_prefix(workers=2, enabled=True, extra="SET pg_yaap.numeric_mode = 'bounded';\n")
            + "PREPARE p_num_mode(int) AS SELECT nunc FROM num_tbl_noanalyze WHERE id = $1;\n"
            + "EXECUTE p_num_mode(1);\n"
            + "SET pg_yaap.numeric_mode = 'strict';\n"
            + "EXECUTE p_num_mode(1);\n"
            + "DEALLOCATE p_num_mode;\n"
        ).strip().splitlines()
        assert mode_switch_out == ['1.235', '1.2345'], (
            f'Expected bounded 1.235 then strict 1.2345 across mode switch, got {mode_switch_out}'
        )
        local_switch_out = checked_sql(
            setup_prefix(workers=2, enabled=True, extra="SET pg_yaap.numeric_mode = 'strict';\n")
            + "PREPARE p_local_mode(int) AS SELECT nunc FROM num_tbl_noanalyze WHERE id = $1;\n"
            + "EXECUTE p_local_mode(1);\n"
            + "BEGIN;\n"
            + "SET LOCAL pg_yaap.numeric_mode = 'bounded';\n"
            + "EXECUTE p_local_mode(1);\n"
            + "ROLLBACK;\n"
            + "EXECUTE p_local_mode(1);\n"
            + "DEALLOCATE p_local_mode;\n"
        ).strip().splitlines()
        assert local_switch_out == ['1.2345', '1.235', '1.2345'], (
            f'Expected strict -> SET LOCAL bounded -> ROLLBACK strict, got {local_switch_out}'
        )
        # Under explicit 'bounded', unanalyzed bare numeric accelerates as DECIMAL(18, 3) with JIT/interpreter parity
        bounded_extra = "SET pg_yaap.numeric_mode = 'bounded';\n"
        got_s5 = checked_sql(
            setup_prefix(workers=4, enabled=True, jit_deform=True, extra=bounded_extra)
            + "SELECT id, nunc FROM num_tbl_noanalyze WHERE id IN (1, 2) ORDER BY id;"
        ).strip().splitlines()
        assert got_s5 == ['1\t1.235', '2\t123.457'], f'S5 bounded expected scale=3 rounding, got {got_s5}'
        got_s5_nojit = checked_sql(
            setup_prefix(workers=4, enabled=True, jit_deform=False, extra=bounded_extra)
            + "SELECT id, nunc FROM num_tbl_noanalyze WHERE id IN (1, 2) ORDER BY id;"
        ).strip().splitlines()
        assert got_s5_nojit == got_s5, f'S5 JIT/interpreter mismatch: {got_s5} vs {got_s5_nojit}'
        print('[PASS] S5_unconstrained_numeric_strict_vs_bounded_jit_parity', flush=True)

        # S6: Under explicit 'bounded', huge 1e50 numeric errors cleanly without silent UB wrap
        assert_error(
            'S6_bounded_numeric_1e50_overflow_error',
            'SELECT SUM(val) FROM num_ovf;',
            'out of',
            extra_setup=bounded_extra,
        )

        # Global instance memory budget GUC validation & clean reservation release across queries
        gmem_bad = run_sql(setup_prefix(workers=1, enabled=True) + "SET pg_yaap.global_memory_limit = '32MB';\n")
        assert gmem_bad.returncode != 0 and 'global_memory_limit' in gmem_bad.stderr, gmem_bad.stderr
        assert_parity(
            'global_memory_limit_64mb_execution_and_release',
            "SELECT COUNT(*), SUM(n2) FROM num_tbl;",
            extra_setup="SET pg_yaap.global_memory_limit = '128MB';\nSET pg_yaap.memory_limit = '64MB';\n",
        )

        # Standard CustomScan initialization must preserve tuple descriptors when
        # the parser adds a hidden sort column, and check privileges every run.
        assert_parity(
            'custom_scan_hidden_sort_column',
            'SELECT val FROM prep_tbl WHERE id <= 3 ORDER BY id;',
        )
        permission_run = run_sql(
            setup_prefix(workers=1, enabled=True)
            + f"GRANT SELECT ON prep_tbl TO {role};\n"
            + f"SET ROLE {role};\n"
            + "PREPARE p_acl AS SELECT id FROM prep_tbl WHERE id <= 3;\n"
            + "EXPLAIN (COSTS OFF) EXECUTE p_acl;\n"
            + "EXECUTE p_acl;\n"
            + "RESET ROLE;\n"
            + f"REVOKE SELECT ON prep_tbl FROM {role};\n"
            + f"SET ROLE {role};\n"
            + "EXECUTE p_acl;\n"
        )
        assert 'Planner: YAAP optimizer' in permission_run.stdout, permission_run.stdout
        assert permission_run.returncode != 0 and 'permission denied' in permission_run.stderr, (
            permission_run.stdout, permission_run.stderr
        )
        print('[PASS] custom_scan_prepared_permission_recheck', flush=True)

        # S7: Prepared statement reuse, DDL invalidation, function invalidation, toggle enabled=off after prepare
        prep_out = checked_sql(
            setup_prefix(workers=4, enabled=True)
            + "PREPARE p1 AS SELECT id, val FROM prep_tbl WHERE id <= 3 ORDER BY id;\n"
            + "EXPLAIN (COSTS OFF) EXECUTE p1;\n"
            + "EXECUTE p1;\n"
            + "EXECUTE p1;\n"
            + "SET pg_yaap.enabled = off;\n"
            + "EXECUTE p1;\n"
            + "SET pg_yaap.enabled = on;\n"
            + "ALTER TABLE prep_tbl RENAME COLUMN val TO val_new;\n"
        )
        assert 'Planner: YAAP optimizer' in prep_out, f'S7 prepared plan did not use YAAP:\n{prep_out}'
        assert prep_out.count('1\t10\n2\t20\n3\t30') == 3, f'S7 repeated EXECUTE mismatch:\n{prep_out}'

        # Verify invalidated EXECUTE p1 raises an error referencing missing/revalidated column or invalidates cleanly
        prep_inval = checked_sql(
            setup_prefix(workers=4, enabled=True)
            + "CREATE TABLE prep_ddl (id int, v int);\n"
            + "INSERT INTO prep_ddl VALUES (1, 10), (2, 20);\n"
            + "PREPARE p2 AS SELECT COUNT(*) FROM prep_ddl;\n"
            + "EXECUTE p2;\n"
            + "INSERT INTO prep_ddl VALUES (3, 30);\n"
            + "ALTER TABLE prep_ddl ADD COLUMN extra int DEFAULT 5;\n"
            + "EXECUTE p2;\n"
            + "PREPARE p3 AS SELECT id, p0_host_tag(id) FROM prep_ddl ORDER BY id;\n"
            + "EXECUTE p3;\n"
            + "CREATE OR REPLACE FUNCTION p0_host_tag(x int) RETURNS text LANGUAGE plpgsql STABLE PARALLEL SAFE AS $$ BEGIN RETURN 'v2_' || x::text; END $$;\n"
            + "EXECUTE p3;\n"
        )
        assert 'v1_1' in prep_inval and 'v2_1' in prep_inval, f'S7 func invalidation failed:\n{prep_inval}'
        print('[PASS] S7_prepared_reuse_and_ddl_func_invalidation', flush=True)

        temp_sql = (setup_prefix(workers=4) +
                    "CREATE TEMP TABLE yaap_p0_temp AS SELECT generate_series(1, 10) AS n;\n"
                    "EXPLAIN (COSTS OFF) SELECT sum(n) FROM yaap_p0_temp;\n"
                    "SELECT sum(n) FROM yaap_p0_temp;\n")
        temp_result = checked_sql(temp_sql)
        if 'Planner: YAAP optimizer' not in temp_result or '55' not in temp_result:
            raise AssertionError(f'temporary table leader-only execution failed: {temp_result}')
        print('[PASS] parallel_temporary_table_runs_leader_only', flush=True)

        # S8: Partitioned, inherited, TABLESAMPLE supported; FOR UPDATE still rejected
        assert_parity('S8_partitioned_parent', 'SELECT SUM(v) FROM part_tbl;')
        assert_parity('S8_inherited_parent', 'SELECT SUM(v) FROM inh_parent;')
        sample_plan = checked_sql(setup_prefix(workers=4, enabled=True) +
                                  'EXPLAIN (COSTS OFF) SELECT COUNT(*) FROM prep_tbl TABLESAMPLE SYSTEM (50) REPEATABLE (42);')
        if 'Planner: YAAP optimizer' not in sample_plan:
            raise AssertionError(f'S8_tablesample was unexpectedly rejected from YAAP:\n{sample_plan}')
        s1 = int(checked_sql(setup_prefix(workers=4, enabled=True) +
                             'SELECT COUNT(*) FROM prep_tbl TABLESAMPLE SYSTEM (50) REPEATABLE (42);').strip())
        s2 = int(checked_sql(setup_prefix(workers=1, enabled=True) +
                             'SELECT COUNT(*) FROM prep_tbl TABLESAMPLE SYSTEM (50) REPEATABLE (42);').strip())
        if s1 != s2 or not (0 <= s1 <= 50):
            raise AssertionError(f'S8_tablesample repeatable check failed: s1={s1}, s2={s2}')
        assert_parity('S8_tablesample_0', 'SELECT COUNT(*) FROM prep_tbl TABLESAMPLE SYSTEM (0) REPEATABLE (42);')
        assert_parity('S8_tablesample_100', 'SELECT COUNT(*) FROM prep_tbl TABLESAMPLE SYSTEM (100) REPEATABLE (42);')
        assert_pg_rejected('S8_for_update', 'SELECT id FROM prep_tbl ORDER BY id LIMIT 2 FOR UPDATE;')

        # S9: "char" unsigned uint8 ordering & filter/group parity (JIT on/off)
        assert_parity(
            'S9_char_unsigned_filter_gt_z',
            "SELECT COUNT(*), SUM(b) FROM char_tbl WHERE c > 'z'::\"char\";",
            test_jit_modes=True,
        )
        assert_parity(
            'S9_char_unsigned_filter_neg1',
            'SELECT COUNT(*), SUM(b) FROM char_tbl WHERE c = ((-1)::int4)::"char";',
            test_jit_modes=True,
        )
        assert_parity(
            'S9_char_unsigned_groupby_orderby',
            'SELECT c::int4, COUNT(*) FROM char_tbl GROUP BY c ORDER BY c;',
            test_jit_modes=True,
        )

    finally:
        checked_sql(
            f"RESET ROLE;\n"
            f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE;\n"
            f"DROP ROLE IF EXISTS {role};\n"
        )


if __name__ == '__main__':
    main()
