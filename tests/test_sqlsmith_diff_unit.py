#!/usr/bin/env python3
"""Unit tests for SQLsmith mixed-workload differential fuzzing & issue reporter."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import report_sqlsmith_issues as rsi  # noqa: E402
from tests.release_qualification.sqlsmith_diff import (  # noqa: E402
    BUG_CRASH,
    BUG_ERROR_MISMATCH,
    BUG_HANG_TIMEOUT,
    BUG_INTERNAL_ERROR,
    BUG_WRONG_RESULT,
    FLOAT8OID,
    NUMERICOID,
    NUMMULTIRANGEOID,
    NUMRANGEOID,
    PsycopgSession,
    STATUS_PASS,
    STATUS_SKIP_EMPTY_SHORT_CIRCUIT,
    STATUS_SKIP_NON_DETERMINISTIC,
    STATUS_SKIP_ORDER_TIE,
    STATUS_SKIP_STRICT_ACL,
    STATUS_SKIP_UNORDERED_LIMIT,
    STATUS_TIMEOUT_ORACLE,
    SessionResult,
    SqlsmithHarness,
    _canonical_sort_key,
    _classify_psycopg_error,
    cell_values_equal,
    analyze_sql_determinism,
    compare_sqlsmith_results,
    compute_bug_fingerprint,
    iter_sql_statements,
    minimize_sqlsmith_query,
    minimize_with_sqlreduce,
)


class TestSqlStreamLexer(unittest.TestCase):
    def test_splits_complex_statements_safely(self) -> None:
        stream = io.StringIO(
            """
            -- comment with ; inside
            SELECT 'a;b''c;' AS s1, "col;name""x" FROM rq.one_t;
            /* outer /* nested ; comment */ still comment ; */
            WITH c AS (SELECT $tag$hello; world;$tag$ AS v)
            INSERT INTO rq.one_t VALUES (99, 1, 2, 'x');
            UPDATE rq.one_t SET txt = 'updated' RETURNING id;
            DELETE FROM rq.one_t WHERE id = 1 RETURNING *;
            SELECT incomplete_without_semicolon
            """
        )
        stmts_no_trail = list(iter_sql_statements(stream, yield_trailing=False))
        self.assertEqual(len(stmts_no_trail), 4)
        self.assertIn("'a;b''c;'", stmts_no_trail[0])
        self.assertIn("$tag$hello; world;$tag$", stmts_no_trail[1])
        self.assertTrue(stmts_no_trail[2].startswith("UPDATE"))
        self.assertTrue(stmts_no_trail[3].startswith("DELETE"))

        stream.seek(0)
        stmts_with_trail = list(iter_sql_statements(stream, yield_trailing=True))
        self.assertEqual(len(stmts_with_trail), 5)
        self.assertEqual(stmts_with_trail[4], "SELECT incomplete_without_semicolon")


class TestDeterminismAnalyzer(unittest.TestCase):
    def test_statement_kinds_and_limit_rules(self) -> None:
        p1 = analyze_sql_determinism("SELECT ROW_NUMBER() OVER (ORDER BY id), id FROM rq.chunk_2048 LIMIT 25")
        self.assertEqual(p1.stmt_kind, "select")
        self.assertFalse(p1.has_top_level_order_by)
        self.assertEqual(p1.top_level_limit, 25)
        self.assertFalse(p1.has_inner_unordered_limit)

        p2 = analyze_sql_determinism("SELECT id FROM rq.chunk_2048 ORDER BY id LIMIT 25")
        self.assertTrue(p2.has_top_level_order_by)
        self.assertEqual(p2.top_level_limit, 25)

        p3 = analyze_sql_determinism("SELECT * FROM (SELECT id FROM rq.chunk_2048 LIMIT 10) sub")
        self.assertTrue(p3.has_inner_unordered_limit)
        self.assertIsNone(p3.top_level_limit)

        p4 = analyze_sql_determinism("SELECT * FROM (SELECT id FROM rq.chunk_2048 ORDER BY id LIMIT 10) sub")
        self.assertFalse(p4.has_inner_unordered_limit)

        p5 = analyze_sql_determinism("SELECT id FROM rq.chunk_2048 TABLESAMPLE bernoulli(10)")
        self.assertTrue(p5.has_tablesample)
        self.assertTrue(p5.has_non_repeatable_tablesample)

        p5_rep = analyze_sql_determinism("SELECT id FROM rq.chunk_2048 TABLESAMPLE system(10) REPEATABLE(42)")
        self.assertTrue(p5_rep.has_tablesample)
        self.assertFalse(p5_rep.has_non_repeatable_tablesample)

        for v_sql in (
            "UPDATE rq.orders SET o_shippriority = pg_catalog.pg_backend_pid() RETURNING o_shippriority",
            "SELECT pg_catalog.pg_my_temp_schema()",
            "SELECT pg_catalog.pg_log_standby_snapshot()",
        ):
            pv = analyze_sql_determinism(v_sql)
            self.assertTrue(pv.has_volatile_hint, msg=v_sql)

        p6 = analyze_sql_determinism("SELECT name, setting FROM pg_settings WHERE name = 'pg_yaap.enabled'")
        self.assertTrue(p6.touches_guc_introspection)

        p7 = analyze_sql_determinism("MERGE INTO rq.one_t t USING rq.chunk_2048 s ON t.id = s.id WHEN MATCHED THEN DELETE")
        self.assertEqual(p7.stmt_kind, "merge")


class TestFalsePositiveGuards(unittest.TestCase):
    def test_classify_psycopg_error(self) -> None:
        # Normal OperationalError SQL errors (e.g. 55000 recovery/lastval) must NOT look like crashes
        crashed, timed_out, admin_term = _classify_psycopg_error(
            is_interface_error=False,
            conn_closed=False,
            sqlstate="55000",
            msg="ERROR:  recovery is not in progress",
        )
        self.assertFalse(crashed)
        self.assertFalse(timed_out)
        self.assertFalse(admin_term)

        # Statement timeout (57014)
        crashed, timed_out, admin_term = _classify_psycopg_error(
            is_interface_error=False,
            conn_closed=False,
            sqlstate="57014",
            msg="ERROR:  canceling statement due to statement timeout",
        )
        self.assertFalse(crashed)
        self.assertTrue(timed_out)
        self.assertFalse(admin_term)

        # Self-termination via pg_terminate_backend (57P01) closes connection without crashing server
        crashed, timed_out, admin_term = _classify_psycopg_error(
            is_interface_error=False,
            conn_closed=True,
            sqlstate="57P01",
            msg="FATAL:  terminating connection due to administrator command",
        )
        self.assertFalse(crashed)
        self.assertFalse(timed_out)
        self.assertTrue(admin_term)

        # Unexpected connection drop is a real backend crash
        crashed, timed_out, admin_term = _classify_psycopg_error(
            is_interface_error=False,
            conn_closed=True,
            sqlstate="",
            msg="server closed the connection unexpectedly",
        )
        self.assertTrue(crashed)

    def _make_mock_harness(self, pg_res: SessionResult, yaap_res: SessionResult, explain_res: SessionResult) -> SqlsmithHarness:
        class FakeCluster:
            @staticmethod
            def is_alive() -> bool:
                return True

        class FakeSession:
            def __init__(self, exec_res: SessionResult, exp_res: Optional[SessionResult] = None) -> None:
                self.exec_res = exec_res
                self.exp_res = exp_res

            def execute(self, _sql: str, timeout_ms: int = 5000, explain: bool = False) -> SessionResult:
                if explain and self.exp_res is not None:
                    return self.exp_res
                return self.exec_res

        h = SqlsmithHarness.__new__(SqlsmithHarness)
        h.cluster = FakeCluster()
        h.pg_session = FakeSession(pg_res)
        h.yaap_session = FakeSession(yaap_res, explain_res)
        h.timeout_ms = 5000
        h.numeric_mode = "strict"
        return h

    def test_pg_alloc_request_size_vs_yaap_data_error_parity(self) -> None:
        exp = SessionResult(ok=True, rows=[("Planner: YAAP optimizer",)])
        sql = "SELECT repeat('x', i4), CAST(s AS char(0)) FROM rq.type_extremes"

        # PG palloc MaxAllocSize failure (XX000: invalid memory alloc request size)
        # on one row vs valid YAAP SQL data error (e.g. 22001) on another row is valid
        # unordered multi-error evaluation parity.
        h_ok = self._make_mock_harness(
            pg_res=SessionResult(
                ok=False,
                sqlstate="XX000",
                error_msg="invalid memory alloc request size 2147483647",
            ),
            yaap_res=SessionResult(
                ok=False,
                sqlstate="22001",
                error_msg="value too long for type character(0)",
            ),
            explain_res=exp,
        )
        out_ok = h_ok.evaluate_statement(sql, analyze_sql_determinism(sql), recover_on_crash=False)
        self.assertEqual(out_ok.category, STATUS_PASS)
        self.assertIsNone(out_ok.bug_status)

        # Unrelated PG XX000 errors must still report BUG_ERROR_MISMATCH.
        h_bad = self._make_mock_harness(
            pg_res=SessionResult(
                ok=False,
                sqlstate="XX000",
                error_msg="unexpected planner failure",
            ),
            yaap_res=SessionResult(
                ok=False,
                sqlstate="22001",
                error_msg="value too long for type character(0)",
            ),
            explain_res=exp,
        )
        out_bad = h_bad.evaluate_statement(sql, analyze_sql_determinism(sql), recover_on_crash=False)
        self.assertEqual(out_bad.bug_status, BUG_ERROR_MISMATCH)

    def test_skips_non_repeatable_tablesample_and_volatile_content_diffs(self) -> None:
        exp = SessionResult(ok=True, rows=[("Planner: YAAP optimizer",)])

        sql_ts = "SELECT id FROM rq.chunk_4097 TABLESAMPLE system(2.3)"
        h1 = self._make_mock_harness(
            pg_res=SessionResult(ok=True, rows=[]),
            yaap_res=SessionResult(ok=True, rows=[("1",), ("2",)]),
            explain_res=exp,
        )
        out1 = h1.evaluate_statement(sql_ts, analyze_sql_determinism(sql_ts), recover_on_crash=False)
        self.assertEqual(out1.category, STATUS_SKIP_NON_DETERMINISTIC)
        self.assertIsNone(out1.bug_status)

        sql_pid = "UPDATE rq.orders SET o_shippriority = pg_catalog.pg_backend_pid() RETURNING o_shippriority"
        h2 = self._make_mock_harness(
            pg_res=SessionResult(ok=True, rows=[("32908",)]),
            yaap_res=SessionResult(ok=True, rows=[("32909",)]),
            explain_res=SessionResult(ok=True, rows=[("Update on orders",)]),
        )
        out2 = h2.evaluate_statement(sql_pid, analyze_sql_determinism(sql_pid), recover_on_crash=False)
        self.assertEqual(out2.category, STATUS_SKIP_NON_DETERMINISTIC)
        self.assertIsNone(out2.bug_status)

    def test_still_reports_internal_errors_and_skips_tablesample_single_sided_errors(self) -> None:
        exp = SessionResult(ok=True, rows=[("Planner: YAAP optimizer",)])
        sql_ts = "SELECT NULL FROM rq.chunk_4097 TABLESAMPLE system(2.3) WHERE NULL !~~ to_char(val, version())"

        # XX000 internal error must still be flagged even on non-repeatable TABLESAMPLE
        h_xx = self._make_mock_harness(
            pg_res=SessionResult(ok=True, rows=[]),
            yaap_res=SessionResult(ok=False, sqlstate="XX000", error_msg="MASK_BOOL_STEP requires UINT8 operand"),
            explain_res=exp,
        )
        out_xx = h_xx.evaluate_statement(sql_ts, analyze_sql_determinism(sql_ts), recover_on_crash=False)
        self.assertEqual(out_xx.bug_status, BUG_INTERNAL_ERROR)

        # Single-sided non-XX runtime errors (55000, 42501, 42601) on non-repeatable
        # TABLESAMPLE are skipped because one engine may sample 0 rows while the other >= 1.
        for code, pg_ok, yaap_ok in (
            ("55000", False, True),
            ("42501", True, False),
            ("42601", True, False),
        ):
            pg_res = SessionResult(ok=True, rows=[]) if pg_ok else SessionResult(ok=False, sqlstate=code, error_msg="err")
            yaap_res = (
                SessionResult(ok=True, rows=[])
                if yaap_ok
                else SessionResult(ok=False, sqlstate=code, error_msg="err")
            )
            h_skip = self._make_mock_harness(pg_res=pg_res, yaap_res=yaap_res, explain_res=exp)
            out_skip = h_skip.evaluate_statement(sql_ts, analyze_sql_determinism(sql_ts), recover_on_crash=False)
            self.assertEqual(out_skip.category, STATUS_SKIP_NON_DETERMINISTIC)
            self.assertIsNone(out_skip.bug_status)

        # Without non-repeatable TABLESAMPLE (normal scan or REPEATABLE), single-sided
        # 42601 error mismatch must still be reported as BUG_ERROR_MISMATCH.
        for sql_det in (
            "SELECT to_char(val, 'SSS') FROM rq.chunk_4097",
            "SELECT to_char(val, 'SSS') FROM rq.chunk_4097 TABLESAMPLE system(10) REPEATABLE(7)",
        ):
            h_err = self._make_mock_harness(
                pg_res=SessionResult(ok=True, rows=[]),
                yaap_res=SessionResult(ok=False, sqlstate="42601", error_msg='cannot use "S" twice'),
                explain_res=exp,
            )
            out_err = h_err.evaluate_statement(sql_det, analyze_sql_determinism(sql_det), recover_on_crash=False)
            self.assertEqual(out_err.category, BUG_ERROR_MISMATCH)
            self.assertEqual(out_err.bug_status, BUG_ERROR_MISMATCH)

    def test_skips_non_deterministic_pg_fallback_xx000_only(self) -> None:
        exp_pg = SessionResult(ok=True, rows=[("Sample Scan on nation sample_0",)])
        exp_yaap = SessionResult(ok=True, rows=[("Planner: YAAP optimizer",)])

        # pg_fallback + non-repeatable TABLESAMPLE + PG's own XX000 (acldefault) -> skipped
        sql_ts = (
            "SELECT pg_catalog.acldefault(pg_catalog.char(n_regionkey), 0) "
            "FROM rq.nation TABLESAMPLE bernoulli(2.7)"
        )
        h_skip = self._make_mock_harness(
            pg_res=SessionResult(ok=True, rows=[]),
            yaap_res=SessionResult(ok=False, sqlstate="XX000", error_msg="unrecognized object type abbreviation:"),
            explain_res=exp_pg,
        )
        out_skip = h_skip.evaluate_statement(sql_ts, analyze_sql_determinism(sql_ts), recover_on_crash=False)
        self.assertEqual(out_skip.category, STATUS_SKIP_NON_DETERMINISTIC)
        self.assertIsNone(out_skip.bug_status)

        # Known vanilla PG C user-input elog(ERROR) XX000 (acldefault / interval_scale)
        # invoked via YAAP host adapter on non-repeatable TABLESAMPLE is also skipped,
        # while any unrecognized XX000 on YAAP still reports BUG_INTERNAL_ERROR.
        h_yaap_pg_builtin = self._make_mock_harness(
            pg_res=SessionResult(ok=True, rows=[]),
            yaap_res=SessionResult(ok=False, sqlstate="XX000", error_msg="unrecognized object type abbreviation: a"),
            explain_res=exp_yaap,
        )
        out_yaap_pg_builtin = h_yaap_pg_builtin.evaluate_statement(
            sql_ts, analyze_sql_determinism(sql_ts), recover_on_crash=False
        )
        self.assertEqual(out_yaap_pg_builtin.category, STATUS_SKIP_NON_DETERMINISTIC)
        self.assertIsNone(out_yaap_pg_builtin.bug_status)

        h_yaap_unknown_xx = self._make_mock_harness(
            pg_res=SessionResult(ok=True, rows=[]),
            yaap_res=SessionResult(ok=False, sqlstate="XX000", error_msg="unexpected executor invariant failure"),
            explain_res=exp_yaap,
        )
        out_yaap_unknown_xx = h_yaap_unknown_xx.evaluate_statement(
            sql_ts, analyze_sql_determinism(sql_ts), recover_on_crash=False
        )
        self.assertEqual(out_yaap_unknown_xx.category, BUG_INTERNAL_ERROR)
        self.assertEqual(out_yaap_unknown_xx.bug_status, BUG_INTERNAL_ERROR)

        # pg_fallback with pg_yaap-originated XX000 must still report BUG_INTERNAL_ERROR
        h_hook = self._make_mock_harness(
            pg_res=SessionResult(ok=True, rows=[]),
            yaap_res=SessionResult(ok=False, sqlstate="XX000", error_msg="pg_yaap: unexpected hook state"),
            explain_res=exp_pg,
        )
        out_hook = h_hook.evaluate_statement(sql_ts, analyze_sql_determinism(sql_ts), recover_on_crash=False)
        self.assertEqual(out_hook.category, BUG_INTERNAL_ERROR)
        self.assertEqual(out_hook.bug_status, BUG_INTERNAL_ERROR)

        # Deterministic pg_fallback query (no TABLESAMPLE/volatile/unordered LIMIT) still reports XX000
        sql_det = "SELECT pg_catalog.acldefault('x', 0) FROM rq.nation"
        h_det = self._make_mock_harness(
            pg_res=SessionResult(ok=True, rows=[]),
            yaap_res=SessionResult(ok=False, sqlstate="XX000", error_msg="unrecognized object type abbreviation:"),
            explain_res=exp_pg,
        )
        out_det = h_det.evaluate_statement(sql_det, analyze_sql_determinism(sql_det), recover_on_crash=False)
        self.assertEqual(out_det.category, BUG_INTERNAL_ERROR)
        self.assertEqual(out_det.bug_status, BUG_INTERNAL_ERROR)

    def test_skips_single_sided_error_mismatch_on_volatile_hint(self) -> None:
        exp_insert = SessionResult(ok=True, rows=[("Insert on wide_numeric_t",)])
        err_23505 = SessionResult(
            ok=False,
            sqlstate="23505",
            error_msg='duplicate key value violates unique constraint "rq_wide_numeric_pk"',
        )

        # Volatile/session-dependent query (pg_backend_pid) can hit PK conflict on one session only
        sql_pid = "INSERT INTO rq.wide_numeric_t VALUES (pg_catalog.gcd(pg_catalog.pg_backend_pid(), 59))"
        h_pid = self._make_mock_harness(
            pg_res=SessionResult(ok=True, rows=[]),
            yaap_res=err_23505,
            explain_res=exp_insert,
        )
        out_pid = h_pid.evaluate_statement(sql_pid, analyze_sql_determinism(sql_pid), recover_on_crash=False)
        self.assertEqual(out_pid.category, STATUS_SKIP_NON_DETERMINISTIC)
        self.assertIsNone(out_pid.bug_status)

        # Deterministic INSERT with single-sided 23505 mismatch must still report BUG_ERROR_MISMATCH
        sql_det = "INSERT INTO rq.wide_numeric_t VALUES (1)"
        h_det = self._make_mock_harness(
            pg_res=SessionResult(ok=True, rows=[]),
            yaap_res=err_23505,
            explain_res=exp_insert,
        )
        out_det = h_det.evaluate_statement(sql_det, analyze_sql_determinism(sql_det), recover_on_crash=False)
        self.assertEqual(out_det.category, BUG_ERROR_MISMATCH)
        self.assertEqual(out_det.bug_status, BUG_ERROR_MISMATCH)

    def test_dual_non_internal_error_parity_and_volatile_advisory_markers(self) -> None:
        exp_yaap = SessionResult(ok=True, rows=[("Planner: YAAP optimizer",)])
        sql_multi_err = "SELECT daterange(make_date(-1, 99, 1), CURRENT_DATE, 'invalid_flags') FROM rq.one_t"

        # Both PG and YAAP fail with valid non-internal SQLSTATEs from different subexpressions
        h_pass = self._make_mock_harness(
            pg_res=SessionResult(ok=False, sqlstate="22008", error_msg="date field value out of range"),
            yaap_res=SessionResult(ok=False, sqlstate="22023", error_msg="range lower bound must be less than or equal"),
            explain_res=exp_yaap,
        )
        out_pass = h_pass.evaluate_statement(sql_multi_err, analyze_sql_determinism(sql_multi_err), recover_on_crash=False)
        self.assertEqual(out_pass.category, STATUS_PASS)
        self.assertIsNone(out_pass.bug_status)

        # Cross-class valid runtime vs syntax/format error (22008 vs 42601) also passes
        h_cross = self._make_mock_harness(
            pg_res=SessionResult(ok=False, sqlstate="22008", error_msg="date field value out of range"),
            yaap_res=SessionResult(ok=False, sqlstate="42601", error_msg='cannot use "S" twice'),
            explain_res=exp_yaap,
        )
        out_cross = h_cross.evaluate_statement(sql_multi_err, analyze_sql_determinism(sql_multi_err), recover_on_crash=False)
        self.assertEqual(out_cross.category, STATUS_PASS)
        self.assertIsNone(out_cross.bug_status)

        # Privilege mismatch (42501 vs non-42501) MUST still report BUG_ERROR_MISMATCH
        h_acl = self._make_mock_harness(
            pg_res=SessionResult(ok=False, sqlstate="42501", error_msg="permission denied for function"),
            yaap_res=SessionResult(ok=False, sqlstate="22012", error_msg="division by zero"),
            explain_res=exp_yaap,
        )
        out_acl = h_acl.evaluate_statement(sql_multi_err, analyze_sql_determinism(sql_multi_err), recover_on_crash=False)
        self.assertEqual(out_acl.category, BUG_ERROR_MISMATCH)
        self.assertEqual(out_acl.bug_status, BUG_ERROR_MISMATCH)

        # YAAP internal error (XX000 or pg_yaap message) MUST still report BUG_INTERNAL_ERROR
        h_xx = self._make_mock_harness(
            pg_res=SessionResult(ok=False, sqlstate="22012", error_msg="division by zero"),
            yaap_res=SessionResult(ok=False, sqlstate="XX000", error_msg="pg_yaap: internal assertion"),
            explain_res=exp_yaap,
        )
        out_xx = h_xx.evaluate_statement(sql_multi_err, analyze_sql_determinism(sql_multi_err), recover_on_crash=False)
        self.assertEqual(out_xx.category, BUG_INTERNAL_ERROR)
        self.assertEqual(out_xx.bug_status, BUG_INTERNAL_ERROR)

        # Resource/cancel/unsupported/catalog errors MUST still report BUG_ERROR_MISMATCH
        for bad_state, bad_msg in (
            ("53200", "out of memory"),
            ("57014", "canceling statement due to user request"),
            ("0A000", "feature not supported"),
            ("42703", "column does not exist"),
        ):
            h_bad = self._make_mock_harness(
                pg_res=SessionResult(ok=False, sqlstate="22012", error_msg="division by zero"),
                yaap_res=SessionResult(ok=False, sqlstate=bad_state, error_msg=bad_msg),
                explain_res=exp_yaap,
            )
            out_bad = h_bad.evaluate_statement(
                sql_multi_err, analyze_sql_determinism(sql_multi_err), recover_on_crash=False
            )
            self.assertEqual(out_bad.category, BUG_ERROR_MISMATCH, bad_state)
            self.assertEqual(out_bad.bug_status, BUG_ERROR_MISMATCH, bad_state)

        # current_query() and pg_advisory_* / pg_try_advisory_* are recognized as volatile
        for v_sql in (
            "SELECT pg_catalog.current_query()",
            "SELECT pg_catalog.pg_advisory_xact_lock(1)",
            "SELECT pg_catalog.pg_try_advisory_lock_shared(42)",
        ):
            self.assertTrue(analyze_sql_determinism(v_sql).has_volatile_hint, v_sql)

        # Non-repeatable TABLESAMPLE sampling different error-producing rows across two runs
        # skips non-internal/non-resource dual-error differences, while still flagging 53*/57*.
        sql_ts_dual = "SELECT to_ascii(payload, id) FROM rq.chunk_2048 TABLESAMPLE bernoulli(6.9)"
        h_ts_dual = self._make_mock_harness(
            pg_res=SessionResult(ok=False, sqlstate="42704", error_msg="46 is not a valid encoding code"),
            yaap_res=SessionResult(ok=False, sqlstate="0A000", error_msg="encoding conversion not supported"),
            explain_res=SessionResult(ok=True, rows=[("Sample Scan on chunk_2048",)]),
        )
        out_ts_dual = h_ts_dual.evaluate_statement(
            sql_ts_dual, analyze_sql_determinism(sql_ts_dual), recover_on_crash=False
        )
        self.assertEqual(out_ts_dual.category, STATUS_SKIP_NON_DETERMINISTIC)
        self.assertIsNone(out_ts_dual.bug_status)

        h_ts_oom = self._make_mock_harness(
            pg_res=SessionResult(ok=False, sqlstate="22012", error_msg="division by zero"),
            yaap_res=SessionResult(ok=False, sqlstate="53200", error_msg="out of memory"),
            explain_res=exp_yaap,
        )
        out_ts_oom = h_ts_oom.evaluate_statement(
            sql_ts_dual, analyze_sql_determinism(sql_ts_dual), recover_on_crash=False
        )
        self.assertEqual(out_ts_oom.category, BUG_ERROR_MISMATCH)
        self.assertEqual(out_ts_oom.bug_status, BUG_ERROR_MISMATCH)

    def test_strict_acl_and_unordered_limit_runtime_error_boundary(self) -> None:
        exp_yaap = SessionResult(ok=True, rows=[("Planner: YAAP optimizer",)])

        # 1. YAAP strictly enforcing ACL (42501) where PG skipped via dummy-rel heuristic
        #    is classified as STATUS_SKIP_STRICT_ACL, NOT a bug.
        sql_acl = (
            "SELECT sub.c0 FROM rq.one_t a, "
            "LATERAL (SELECT subconninfo AS c0 FROM pg_catalog.pg_subscription LIMIT 5) sub "
            "WHERE a.id IS NULL"
        )
        h_strict = self._make_mock_harness(
            pg_res=SessionResult(ok=True, rows=[]),
            yaap_res=SessionResult(ok=False, sqlstate="42501", error_msg="permission denied for table pg_subscription"),
            explain_res=exp_yaap,
        )
        out_strict = h_strict.evaluate_statement(sql_acl, analyze_sql_determinism(sql_acl), recover_on_crash=False)
        self.assertEqual(out_strict.category, STATUS_SKIP_STRICT_ACL)
        self.assertIsNone(out_strict.bug_status)

        # 2. Reverse direction (PG raises 42501 while YAAP succeeds) is a security bug -> BUG_ERROR_MISMATCH!
        h_bypass = self._make_mock_harness(
            pg_res=SessionResult(ok=False, sqlstate="42501", error_msg="permission denied for table pg_subscription"),
            yaap_res=SessionResult(ok=True, rows=[]),
            explain_res=exp_yaap,
        )
        out_bypass = h_bypass.evaluate_statement(sql_acl, analyze_sql_determinism(sql_acl), recover_on_crash=False)
        self.assertEqual(out_bypass.category, BUG_ERROR_MISMATCH)
        self.assertEqual(out_bypass.bug_status, BUG_ERROR_MISMATCH)

        # 3. Unordered LIMIT with row-driven lookup error (42P01 / 42704) skips as STATUS_SKIP_UNORDERED_LIMIT.
        sql_ulim = "SELECT pg_catalog.pg_get_serial_sequence(txt, 'id') FROM rq.one_t LIMIT 5"
        h_ulim = self._make_mock_harness(
            pg_res=SessionResult(ok=True, rows=[(None,)]),
            yaap_res=SessionResult(ok=False, sqlstate="42P01", error_msg='relation "no_such_rel" does not exist'),
            explain_res=exp_yaap,
        )
        out_ulim = h_ulim.evaluate_statement(sql_ulim, analyze_sql_determinism(sql_ulim), recover_on_crash=False)
        self.assertEqual(out_ulim.category, STATUS_SKIP_UNORDERED_LIMIT)
        self.assertIsNone(out_ulim.bug_status)

        # 4. Ordered LIMIT with 42P01 mismatch still reports BUG_ERROR_MISMATCH.
        sql_olim = "SELECT pg_catalog.pg_get_serial_sequence(txt, 'id') FROM rq.one_t ORDER BY id LIMIT 5"
        h_olim = self._make_mock_harness(
            pg_res=SessionResult(ok=True, rows=[(None,)]),
            yaap_res=SessionResult(ok=False, sqlstate="42P01", error_msg='relation "no_such_rel" does not exist'),
            explain_res=exp_yaap,
        )
        out_olim = h_olim.evaluate_statement(sql_olim, analyze_sql_determinism(sql_olim), recover_on_crash=False)
        self.assertEqual(out_olim.category, BUG_ERROR_MISMATCH)
        self.assertEqual(out_olim.bug_status, BUG_ERROR_MISMATCH)

        # 5. Unordered LIMIT with row-driven UTF8->ASCII encoding error (0A000) or dual-sided
        #    divergent row errors (42P01 vs 0A000) skips cleanly.
        sql_ulim_enc = "SELECT pg_catalog.to_ascii(txt), pg_catalog.pg_get_serial_sequence(txt, 'id') FROM rq.one_t LIMIT 5"
        h_ulim_dual = self._make_mock_harness(
            pg_res=SessionResult(ok=False, sqlstate="42P01", error_msg='relation "bad" does not exist'),
            yaap_res=SessionResult(ok=False, sqlstate="0A000", error_msg="encoding conversion from UTF8 to ASCII not supported"),
            explain_res=exp_yaap,
        )
        out_ulim_dual = h_ulim_dual.evaluate_statement(
            sql_ulim_enc, analyze_sql_determinism(sql_ulim_enc), recover_on_crash=False
        )
        self.assertEqual(out_ulim_dual.category, STATUS_SKIP_UNORDERED_LIMIT)
        self.assertIsNone(out_ulim_dual.bug_status)

        # 6. Empty-input / unused-window short-circuiting across subquery/window blocks:
        #    PG raises 21000/22023 while YAAP returns 0 rows -> STATUS_SKIP_EMPTY_SHORT_CIRCUIT.
        sql_win_empty = (
            "SELECT NULL FROM (SELECT min(NULL) OVER () AS w WHERE NULL) s "
            "WHERE (SELECT id FROM rq.chunk_2048) IS NULL"
        )
        h_win_empty = self._make_mock_harness(
            pg_res=SessionResult(
                ok=False,
                sqlstate="21000",
                error_msg="more than one row returned by a subquery used as an expression",
            ),
            yaap_res=SessionResult(ok=True, rows=[]),
            explain_res=exp_yaap,
        )
        out_win_empty = h_win_empty.evaluate_statement(
            sql_win_empty, analyze_sql_determinism(sql_win_empty), recover_on_crash=False
        )
        self.assertEqual(out_win_empty.category, STATUS_SKIP_EMPTY_SHORT_CIRCUIT)
        self.assertIsNone(out_win_empty.bug_status)

        # 7. Single-block query (no subquery/window) where PG raises 22012 and YAAP returns 0 rows
        #    MUST still report BUG_ERROR_MISMATCH so real expression bugs are never hidden.
        sql_single_block = "SELECT 1 FROM rq.one_t WHERE 1 / 0 = 1"
        h_single_block = self._make_mock_harness(
            pg_res=SessionResult(ok=False, sqlstate="22012", error_msg="division by zero"),
            yaap_res=SessionResult(ok=True, rows=[]),
            explain_res=exp_yaap,
        )
        out_single_block = h_single_block.evaluate_statement(
            sql_single_block, analyze_sql_determinism(sql_single_block), recover_on_crash=False
        )
        self.assertEqual(out_single_block.category, BUG_ERROR_MISMATCH)
        self.assertEqual(out_single_block.bug_status, BUG_ERROR_MISMATCH)

        # 8. YAAP strict ACL (42501) vs PG runtime 0A000/42704 skips as STATUS_SKIP_STRICT_ACL.
        h_strict_vs_0a = self._make_mock_harness(
            pg_res=SessionResult(ok=False, sqlstate="0A000", error_msg="encoding conversion from UTF8 to ASCII not supported"),
            yaap_res=SessionResult(ok=False, sqlstate="42501", error_msg="permission denied for table pg_subscription"),
            explain_res=exp_yaap,
        )
        out_strict_vs_0a = h_strict_vs_0a.evaluate_statement(
            sql_acl, analyze_sql_determinism(sql_acl), recover_on_crash=False
        )
        self.assertEqual(out_strict_vs_0a.category, STATUS_SKIP_STRICT_ACL)
        self.assertIsNone(out_strict_vs_0a.bug_status)

        # 9. YAAP strict ACL enforced during EXPLAIN (actual_path="error", exp_res=42501)
        #    vs PG ok / 22000 / 22023 skips as STATUS_SKIP_STRICT_ACL (PR #192 EXPLAIN ACL).
        exp_42501 = SessionResult(
            ok=False, sqlstate="42501", error_msg="permission denied for function pg_current_logfile"
        )
        for pg_res in (
            SessionResult(ok=True, rows=[]),
            SessionResult(ok=False, sqlstate="22000", error_msg="range constructor flags argument must not be null"),
            SessionResult(ok=False, sqlstate="22023", error_msg="argument list must have even number of elements"),
        ):
            h_exp_acl = self._make_mock_harness(
                pg_res=pg_res,
                yaap_res=SessionResult(
                    ok=False, sqlstate="42501", error_msg="permission denied for function pg_current_logfile"
                ),
                explain_res=exp_42501,
            )
            out_exp_acl = h_exp_acl.evaluate_statement(
                "SELECT CASE WHEN TRUE THEN NULL ELSE pg_catalog.pg_current_logfile() END",
                analyze_sql_determinism("SELECT CASE WHEN TRUE THEN NULL ELSE pg_catalog.pg_current_logfile() END"),
                recover_on_crash=False,
            )
            self.assertEqual(out_exp_acl.category, STATUS_SKIP_STRICT_ACL)
            self.assertIsNone(out_exp_acl.bug_status)

        # 10. Non-42501 EXPLAIN error must NOT excuse a YAAP 42501 mismatch, and
        #     PG 42501 vs YAAP ok under EXPLAIN error must remain BUG_ERROR_MISMATCH.
        h_exp_other = self._make_mock_harness(
            pg_res=SessionResult(ok=True, rows=[]),
            yaap_res=SessionResult(ok=False, sqlstate="42501", error_msg="permission denied for function f"),
            explain_res=SessionResult(ok=False, sqlstate="42601", error_msg="syntax error"),
        )
        out_exp_other = h_exp_other.evaluate_statement(
            sql_acl, analyze_sql_determinism(sql_acl), recover_on_crash=False
        )
        self.assertEqual(out_exp_other.category, BUG_ERROR_MISMATCH)
        self.assertEqual(out_exp_other.bug_status, BUG_ERROR_MISMATCH)

        h_exp_bypass = self._make_mock_harness(
            pg_res=SessionResult(ok=False, sqlstate="42501", error_msg="permission denied for function f"),
            yaap_res=SessionResult(ok=True, rows=[]),
            explain_res=exp_42501,
        )
        out_exp_bypass = h_exp_bypass.evaluate_statement(
            sql_acl, analyze_sql_determinism(sql_acl), recover_on_crash=False
        )
        self.assertEqual(out_exp_bypass.category, BUG_ERROR_MISMATCH)
        self.assertEqual(out_exp_bypass.bug_status, BUG_ERROR_MISMATCH)

    def test_sqlsmith_52562551095_oracle_volatile_lo_and_nonrep_tablesample_timeout(self) -> None:
        exp_yaap = SessionResult(ok=True, rows=[("Planner: YAAP optimizer",)])
        exp_fb = SessionResult(ok=True, rows=[("Seq Scan on chunk_2048",)])

        # 1. lo_creat() is volatile -> pg_fallback timeout skips as STATUS_SKIP_NON_DETERMINISTIC.
        sql_lo = "SELECT pg_catalog.lo_creat(id) FROM rq.chunk_2048"
        props_lo = analyze_sql_determinism(sql_lo)
        self.assertTrue(props_lo.has_volatile_hint)
        h_lo = self._make_mock_harness(
            pg_res=SessionResult(ok=True, rows=[("1",)], elapsed_ms=17.0),
            yaap_res=SessionResult(ok=False, timed_out=True, sqlstate="57014", error_msg="canceling statement due to statement timeout"),
            explain_res=exp_fb,
        )
        out_lo = h_lo.evaluate_statement(sql_lo, props_lo, recover_on_crash=False)
        self.assertEqual(out_lo.category, STATUS_SKIP_NON_DETERMINISTIC)
        self.assertIsNone(out_lo.bug_status)

        # 2. Non-repeatable TABLESAMPLE cleanly obeying statement_timeout (not hard_hung)
        #    on recheck skips as STATUS_SKIP_NON_DETERMINISTIC because PG and YAAP execute
        #    different random samples.
        sql_ts = "SELECT a.id FROM rq.chunk_4097 a, rq.fanout_j2 TABLESAMPLE BERNOULLI (5.7) b LIMIT 38"
        props_ts = analyze_sql_determinism(sql_ts)
        self.assertTrue(props_ts.has_non_repeatable_tablesample)
        h_ts_to = self._make_mock_harness(
            pg_res=SessionResult(ok=True, rows=[("1",)], elapsed_ms=50.0),
            yaap_res=SessionResult(ok=False, timed_out=True, hard_hung=False, sqlstate="57014", error_msg="canceling statement due to statement timeout"),
            explain_res=exp_yaap,
        )
        out_ts_to = h_ts_to.evaluate_statement(sql_ts, props_ts, recover_on_crash=False)
        self.assertEqual(out_ts_to.category, STATUS_SKIP_NON_DETERMINISTIC)
        self.assertIsNone(out_ts_to.bug_status)

        # 3. Genuine hard_hung deadlock on a non-repeatable TABLESAMPLE query MUST STILL
        #    report BUG_HANG_TIMEOUT (never masked!).
        h_ts_hang = self._make_mock_harness(
            pg_res=SessionResult(ok=True, rows=[("1",)], elapsed_ms=50.0),
            yaap_res=SessionResult(ok=False, timed_out=True, hard_hung=True, error_msg="Backend hard-hung", backtrace="#0 Spin"),
            explain_res=exp_yaap,
        )
        h_ts_hang.cluster.read_log_tail = lambda _n=80: ""  # type: ignore[attr-defined]
        out_ts_hang = h_ts_hang.evaluate_statement(sql_ts, props_ts, recover_on_crash=False)
        self.assertEqual(out_ts_hang.category, BUG_HANG_TIMEOUT)
        self.assertEqual(out_ts_hang.bug_status, BUG_HANG_TIMEOUT)


class TestResultComparator(unittest.TestCase):
    def test_strict_38_digit_decimal_precision(self) -> None:
        a = [("12345678901234567890123456789012.123456",)]
        b = [("12345678901234567890123456789012.123457",)]
        eq, _ = compare_sqlsmith_results(a, b, col_type_oids=(NUMERICOID,), numeric_mode="strict")
        self.assertFalse(eq)

        eq_norm, _ = compare_sqlsmith_results(
            [("1.500",), ("-0.00",), ("NaN",), ("Infinity",)],
            [("1.5",), ("0",), ("NaN",), ("Infinity",)],
            col_type_oids=(NUMERICOID,),
            ordered=True,
            numeric_mode="strict",
        )
        self.assertTrue(eq_norm)

    def test_bounded_numeric_and_float_tolerance(self) -> None:
        eq_bounded, _ = compare_sqlsmith_results(
            [("0.3333333333",)],
            [("0.333",)],
            col_type_oids=(NUMERICOID,),
            numeric_mode="bounded",
        )
        self.assertTrue(eq_bounded)

        eq_nr_bounded, _ = compare_sqlsmith_results(
            [("[69.4262198308391266,)",)],
            [("[69.4262198308391296,)",)],
            col_type_oids=(NUMRANGEOID,),
            numeric_mode="bounded",
        )
        self.assertTrue(eq_nr_bounded)

        eq_nr_strict, _ = compare_sqlsmith_results(
            [("[69.4262198308391266,)",)],
            [("[69.4262198308391296,)",)],
            col_type_oids=(NUMRANGEOID,),
            numeric_mode="strict",
        )
        self.assertFalse(eq_nr_strict)

        eq_float, _ = compare_sqlsmith_results(
            [("NaN",), ("-Infinity",), ("1.000001",), (None,)],
            [("NaN",), ("-Infinity",), ("1.000002",), (None,)],
            col_type_oids=(FLOAT8OID,),
            ordered=True,
        )
        self.assertTrue(eq_float)

        neq_null, _ = compare_sqlsmith_results([(None,)], [("",)], ordered=True)
        self.assertFalse(neq_null)


class TestFingerprintAndMinimization(unittest.TestCase):
    def test_fingerprint_stability(self) -> None:
        fp1, sum1 = compute_bug_fingerprint(
            BUG_CRASH,
            "yaap",
            backtrace="#0 raise\n#1 abort\n#2 yaap_eval_expr\n#3 ExecScan\n#4 standard_ExecutorRun",
        )
        fp2, _ = compute_bug_fingerprint(
            BUG_CRASH,
            "yaap",
            backtrace="#0 __GI_raise\n#1 ExceptionalCondition\n#2 yaap_eval_expr\n#3 ExecScan\n#4 standard_ExecutorRun",
        )
        self.assertEqual(fp1, fp2)
        self.assertIn("yaap_eval_expr", sum1)

        efp1, _ = compute_bug_fingerprint(
            BUG_ERROR_MISMATCH, "yaap", pg_sqlstate="22012", yaap_sqlstate="", yaap_error='ERROR: col "x1" = 42'
        )
        efp2, _ = compute_bug_fingerprint(
            BUG_ERROR_MISMATCH, "yaap", pg_sqlstate="22012", yaap_sqlstate="", yaap_error='ERROR: col "y9" = 999'
        )
        self.assertEqual(efp1, efp2)

        wfp, wsum = compute_bug_fingerprint(
            BUG_WRONG_RESULT,
            "yaap",
            explain_text="Custom Scan (YAAP)\n  Planner: YAAP optimizer\n  -> HashJoin\n    -> SeqScan",
        )
        self.assertEqual(len(wfp), 12)
        self.assertIn("HashJoin", wsum)

    def test_minimize_sqlsmith_query(self) -> None:
        sql = (
            "WITH cte1 AS (SELECT id FROM rq.one_t), cte2 AS (SELECT id FROM rq.chunk_2048) "
            "SELECT a, b, special_col, c FROM rq.chunk_2048 "
            "WHERE a > 0 AND bad_pred = 1 AND c < 10 "
            "ORDER BY a LIMIT 5 FOR UPDATE"
        )
        minimized = minimize_sqlsmith_query(
            sql,
            repro_fn=lambda q: ("special_col" in q and "bad_pred" in q),
            max_probes=40,
            max_seconds=5.0,
        )
        self.assertLess(len(minimized), len(sql))
        self.assertIn("special_col", minimized)
        self.assertIn("bad_pred", minimized)
        self.assertNotIn("FOR UPDATE", minimized)
        self.assertNotIn("cte1", minimized)

    def test_minimize_with_sqlreduce_happy_path_and_restore(self) -> None:
        class FakePglast:
            @staticmethod
            def parse_sql(sql: str) -> dict[str, str]:
                return {"sql": sql.strip()}

        class FakeRawStream:
            def __call__(self, tree: dict[str, str]) -> str:
                return tree["sql"]

        orig_sentinel = object()

        class FakeSqlreduce:
            run_query = orig_sentinel

            @classmethod
            def reduce_loop(cls, state: dict) -> None:
                for cand in (
                    "SELECT unrelated FROM t",
                    "SELECT bad_col FROM t",
                    "SELECT bad_col",
                ):
                    if cls.run_query(state, cand) == state["expected_error"]:
                        state["parsetree"] = {"sql": cand}

        calls: list[str] = []

        def repro(q: str) -> bool:
            calls.append(q)
            return "bad_col" in q and "FROM t" in q

        reduced = minimize_with_sqlreduce(
            "SELECT a, bad_col, b FROM t WHERE x = 1;",
            repro_fn=repro,
            max_probes=20,
            max_seconds=5.0,
            sqlreduce_mod=FakeSqlreduce,
            pglast_mod=FakePglast,
            raw_stream_cls=FakeRawStream,
        )
        self.assertEqual(reduced, "SELECT bad_col FROM t")
        self.assertIs(FakeSqlreduce.run_query, orig_sentinel)
        self.assertEqual(len(calls), 4)  # 1 initial check + 3 loop probes

    def test_minimize_with_sqlreduce_budget_cap(self) -> None:
        class FakePglast:
            @staticmethod
            def parse_sql(sql: str) -> dict[str, str]:
                return {"sql": sql}

        class FakeRawStream:
            def __call__(self, tree: dict[str, str]) -> str:
                return tree["sql"]

        orig_sentinel = object()

        class FakeSqlreduce:
            run_query = orig_sentinel

            @classmethod
            def reduce_loop(cls, state: dict) -> None:
                for i in range(1, 10):
                    cand = f"SELECT step_{i}"
                    if cls.run_query(state, cand) == state["expected_error"]:
                        state["parsetree"] = {"sql": cand}

        reduced = minimize_with_sqlreduce(
            "SELECT step_0",
            repro_fn=lambda q: True,
            max_probes=3,
            max_seconds=10.0,
            sqlreduce_mod=FakeSqlreduce,
            pglast_mod=FakePglast,
            raw_stream_cls=FakeRawStream,
        )
        self.assertEqual(reduced, "SELECT step_3")
        self.assertIs(FakeSqlreduce.run_query, orig_sentinel)

    def test_minimize_with_sqlreduce_fallback_on_error_or_missing(self) -> None:
        self.assertIsNone(
            minimize_with_sqlreduce(
                "SELECT 1",
                lambda q: True,
                sqlreduce_mod=None,
                pglast_mod=None,
                raw_stream_cls=None,
            )
        )

        class BrokenPglast:
            @staticmethod
            def parse_sql(_sql: str):
                raise ValueError("syntax error")

        class FakeRawStream:
            def __call__(self, tree: dict[str, str]) -> str:
                return tree["sql"]

        class FakeSqlreduce:
            run_query = None

            @staticmethod
            def reduce_loop(_state: dict) -> None:
                raise AssertionError("should not run when parse fails")

        self.assertIsNone(
            minimize_with_sqlreduce(
                "SELECT ???",
                lambda q: True,
                sqlreduce_mod=FakeSqlreduce,
                pglast_mod=BrokenPglast,
                raw_stream_cls=FakeRawStream,
            )
        )

        class OkPglast:
            @staticmethod
            def parse_sql(sql: str) -> dict[str, str]:
                return {"sql": sql}

        self.assertIsNone(
            minimize_with_sqlreduce(
                "SELECT 1",
                lambda q: False,
                sqlreduce_mod=FakeSqlreduce,
                pglast_mod=OkPglast,
                raw_stream_cls=FakeRawStream,
            )
        )


class TestIssueReporter(unittest.TestCase):
    def test_cross_shard_merge_and_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            results = root / "results"
            (results / "shard1").mkdir(parents=True)
            (results / "shard2").mkdir(parents=True)

            s1 = {
                "meta": {"shard": "auto_strict", "driver": "psycopg2", "elapsed_seconds": 12.3},
                "stats": {"total_queries": 100, "yaap_claimed": 45, "pg_fallback": 55, "crashes": 1},
                "bugs": [
                    {
                        "fingerprint": "aaaa1111bbbb",
                        "status": "CRASH",
                        "summary": "yaap_crash_fn",
                        "actual_path": "yaap",
                        "stmt_kind": "select",
                        "count": 2,
                        "shard": "auto_strict",
                        "seed": 1,
                        "query_index": 10,
                        "original_sql": "SELECT 1, 2 FROM rq.chunk_2048",
                        "minimized_sql": "SELECT 1, 2 FROM rq.chunk_2048",
                        "backtrace": "#0 yaap_crash_fn",
                        "gucs": {"pg_yaap.routing_mode": "auto"},
                    },
                    {
                        "fingerprint": "cccc2222dddd",
                        "status": "WRONG_RESULT",
                        "summary": "already open bug",
                        "actual_path": "yaap",
                        "stmt_kind": "select",
                        "count": 5,
                        "shard": "auto_strict",
                        "seed": 1,
                        "query_index": 20,
                        "original_sql": "SELECT COUNT(*) FROM rq.one_t",
                        "minimized_sql": "SELECT COUNT(*) FROM rq.one_t",
                        "gucs": {"pg_yaap.routing_mode": "auto"},
                    },
                ],
            }
            s2 = {
                "meta": {"shard": "force_parallel_jit", "driver": "psycopg2", "elapsed_seconds": 10.0},
                "stats": {"total_queries": 80, "yaap_claimed": 75, "pg_fallback": 5, "crashes": 1},
                "bugs": [
                    {
                        "fingerprint": "aaaa1111bbbb",
                        "status": "CRASH",
                        "summary": "yaap_crash_fn",
                        "actual_path": "yaap",
                        "stmt_kind": "select",
                        "count": 3,
                        "shard": "force_parallel_jit",
                        "seed": 1001,
                        "query_index": 4,
                        "original_sql": "SELECT 1 FROM rq.chunk_2048",
                        "minimized_sql": "SELECT 1 FROM rq.chunk_2048",
                        "gucs": {"pg_yaap.routing_mode": "force"},
                    }
                ],
            }
            (results / "shard1" / "summary.json").write_text(json.dumps(s1))
            (results / "shard2" / "summary.json").write_text(json.dumps(s2))

            existing_json = root / "open_issues.json"
            existing_json.write_text(
                json.dumps(
                    [
                        {
                            "number": 77,
                            "title": "[SQLsmith] WRONG_RESULT: old",
                            "body": "<!-- sqlsmith-fingerprint: cccc2222dddd -->\ninfo",
                        }
                    ]
                )
            )
            plan_out = root / "plan.json"
            summary_md = root / "summary.md"

            rc = rsi.main(
                [
                    "--results-dir",
                    str(results),
                    "--summary-out",
                    str(summary_md),
                    "--plan-out",
                    str(plan_out),
                    "--commit",
                    "abc1234",
                    "--create-issues",
                    "--dry-run",
                    "--existing-issues-json",
                    str(existing_json),
                    "--max-new-issues",
                    "5",
                ]
            )
            self.assertEqual(rc, 0)
            actions = json.loads(plan_out.read_text())
            by_fp = {a["fingerprint"]: a for a in actions}
            self.assertEqual(by_fp["aaaa1111bbbb"]["action"], "would_create")
            self.assertEqual(by_fp["cccc2222dddd"]["action"], "skipped_duplicate")
            self.assertEqual(by_fp["cccc2222dddd"]["existing_issue"], 77)
            self.assertIn("total hits: 5", by_fp["aaaa1111bbbb"]["body"])
            self.assertIn("SELECT 1 FROM rq.chunk_2048", by_fp["aaaa1111bbbb"]["body"])


class TestNonUtf8AndBoundedLogTail(unittest.TestCase):
    def test_bounded_read_log_tail_handles_large_and_non_utf8_logs(self) -> None:
        from tests.release_qualification.common import DisposablePGCluster

        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "postgres.log"
            prefix = (b"line_prefix_0123456789\n" * 20000) + b"bad_bytes:\xff\xfe\x80\n"
            tail_lines = "\n".join(f"tail_line_{i}" for i in range(10)).encode("utf-8") + b"\n"
            log_path.write_bytes(prefix + tail_lines)

            cluster = DisposablePGCluster.__new__(DisposablePGCluster)
            cluster.log_file = log_path
            tail = cluster.read_log_tail(lines=12, max_bytes=8192)
            self.assertIn("tail_line_0", tail)
            self.assertIn("tail_line_9", tail)
            self.assertIn("bad_bytes:", tail)

    def test_psql_session_decodes_non_utf8_stdout_without_crashing(self) -> None:
        from unittest import mock
        from tests.release_qualification.common import FIELD_SEP, ROW_SEP
        from tests.release_qualification.sqlsmith_diff import PsqlSession

        class DummyCluster:
            shared_preload = True
            yaap_lib = Path("/tmp/fake_yaap.dylib")

            @staticmethod
            def psql_base_cmd(user: str = "yaap_fuzz") -> list[str]:
                return ["psql", "-U", user]

        raw_stdout = (
            b"__YAAP_SQLSMITH_BEGIN__\n"
            + b"ascii"
            + FIELD_SEP.encode("utf-8")
            + b"\x80\xffraw_bytea"
            + ROW_SEP.encode("utf-8")
            + b"\n__YAAP_SQLSMITH_END__\n"
        )
        completed = mock.Mock(returncode=0, stdout=raw_stdout, stderr=b"")
        sess = PsqlSession(DummyCluster(), {"pg_yaap.enabled": "off"})  # type: ignore[arg-type]
        with mock.patch("subprocess.run", return_value=completed):
            res = sess.execute("SELECT 'x'::bytea")
        self.assertTrue(res.ok)
        self.assertEqual(len(res.rows), 1)
        self.assertEqual(res.rows[0][0], "ascii")
        self.assertIn("\\x80\\xffraw_bytea", res.rows[0][1] or "")


    def test_nummultirange_bounded_and_sort_key(self) -> None:
        a = "{[1.0000000,2.5000000),[10.00000,20.00005]}"
        b = "{[1.0,2.5),[10,20.0001]}"
        self.assertTrue(
            cell_values_equal(a, b, type_oid=NUMMULTIRANGEOID, numeric_mode="bounded")
        )
        self.assertTrue(
            cell_values_equal(a, b, type_oid=None, numeric_mode="bounded")
        )
        self.assertFalse(
            cell_values_equal(a, b, type_oid=NUMMULTIRANGEOID, numeric_mode="strict")
        )
        k1 = _canonical_sort_key(("{[1.0000000,2.5000000),[10.00000,20.000]}",), (NUMMULTIRANGEOID,))
        k2 = _canonical_sort_key(("{[1.0,2.5),[10,20]}",), (NUMMULTIRANGEOID,))
        self.assertEqual(k1, k2)




class TestSqlsmithRun50097And50099Fixes(unittest.TestCase):
    def test_raw_memcmp_comparators_marked_volatile(self):
        from tests.release_qualification.sqlsmith_diff import analyze_sql_determinism
        for fn in ("gin_compare_jsonb", "bttextcmp", "bpcharcmp", "byteacmp"):
            props = analyze_sql_determinism(f"SELECT pg_catalog.{fn}(NULL, NULL)")
            self.assertTrue(props.has_volatile_hint, fn)


class TestSqlsmithRun50510291486Fixes(unittest.TestCase):
    def _make_harness(
        self,
        pg_res: SessionResult,
        yaap_res: SessionResult,
        pg_exp_res: Optional[SessionResult] = None,
    ) -> SqlsmithHarness:
        class FakeCluster:
            @staticmethod
            def is_alive() -> bool:
                return True

        class FakeSession:
            def __init__(self, exec_res: SessionResult, exp_res: Optional[SessionResult] = None) -> None:
                self.exec_res = exec_res
                self.exp_res = exp_res

            def execute(self, _sql: str, timeout_ms: int = 5000, explain: bool = False) -> SessionResult:
                if explain and self.exp_res is not None:
                    return self.exp_res
                return self.exec_res

        exp = SessionResult(ok=True, rows=[("Planner: YAAP optimizer",)])
        pg_exp_default = (
            pg_exp_res
            if pg_exp_res is not None
            else SessionResult(ok=True, rows=[("Seq Scan on t",)])
        )
        h = SqlsmithHarness.__new__(SqlsmithHarness)
        h.cluster = FakeCluster()
        h.pg_session = FakeSession(pg_res, pg_exp_default)
        h.yaap_session = FakeSession(yaap_res, exp)
        h.timeout_ms = 5000
        h.numeric_mode = "strict"
        return h

    def test_54000_program_limit_vs_data_error_eval_order_parity(self) -> None:
        # 70d25a3c144f: row 1 passes WHERE and raises 22000/42601 in int4range under PG
        # volcano execution, while vectorized batch WHERE hits 54000 on row 2 rpad(s, INT_MAX).
        sql = "SELECT pg_catalog.int4range(ref_0.id, ref_0.i4) FROM rq.type_extremes ref_0 WHERE pg_catalog.rpad(ref_0.s, ref_0.i4) !~ pg_catalog.version()"
        for pg_code, pg_msg in (
            ("22000", "range lower bound must be less than or equal to range upper bound"),
            ("42601", "invalid range bound flags"),
        ):
            h = self._make_harness(
                pg_res=SessionResult(ok=False, sqlstate=pg_code, error_msg=pg_msg),
                yaap_res=SessionResult(ok=False, sqlstate="54000", error_msg="requested length too large"),
            )
            out = h.evaluate_statement(sql, analyze_sql_determinism(sql), recover_on_crash=False)
            self.assertEqual(out.category, STATUS_PASS)
            self.assertIsNone(out.bug_status)

        # Symmetric MaxAllocSize XX000 on YAAP vs 22000 on PG (and role name "yaap_fuzz" in error message).
        h_sym = self._make_harness(
            pg_res=SessionResult(ok=False, sqlstate="22000", error_msg="range lower bound must be less than or equal"),
            yaap_res=SessionResult(ok=False, sqlstate="XX000", error_msg="invalid memory alloc request size 2147483647"),
        )
        out_sym = h_sym.evaluate_statement(sql, analyze_sql_determinism(sql), recover_on_crash=False)
        self.assertEqual(out_sym.category, STATUS_PASS)
        self.assertIsNone(out_sym.bug_status)

        h_role = self._make_harness(
            pg_res=SessionResult(ok=False, sqlstate="22012", error_msg="division by zero"),
            yaap_res=SessionResult(ok=False, sqlstate="42804", error_msg='role "yaap_fuzz" datatype mismatch'),
        )
        out_role = h_role.evaluate_statement(sql, analyze_sql_determinism(sql), recover_on_crash=False)
        self.assertEqual(out_role.category, STATUS_PASS)
        self.assertIsNone(out_role.bug_status)

        # Unrecognized or YAAP-originated 54000 must NOT be masked as eval-order parity.
        for bad_msg in (
            "pg_yaap string length exceeds PostgreSQL varlena limit while materializing ColumnVector",
            "statement program limit exceeded: unexpected",
        ):
            h_bad = self._make_harness(
                pg_res=SessionResult(ok=False, sqlstate="22000", error_msg="range lower bound must be less than or equal"),
                yaap_res=SessionResult(ok=False, sqlstate="54000", error_msg=bad_msg),
            )
            out_bad = h_bad.evaluate_statement(sql, analyze_sql_determinism(sql), recover_on_crash=False)
            self.assertEqual(out_bad.bug_status, BUG_ERROR_MISMATCH)

        # Same SQLSTATE (54000) must NOT mask a pg_yaap-prefixed engine error against a normal PG error.
        h_same_state_yaap = self._make_harness(
            pg_res=SessionResult(ok=False, sqlstate="54000", error_msg="requested length too large"),
            yaap_res=SessionResult(
                ok=False,
                sqlstate="54000",
                error_msg="pg_yaap: CompiledPlanArena capacity exceeded",
            ),
        )
        out_same_state_yaap = h_same_state_yaap.evaluate_statement(
            sql, analyze_sql_determinism(sql), recover_on_crash=False
        )
        self.assertEqual(out_same_state_yaap.bug_status, BUG_ERROR_MISMATCH)

    def test_second_cut_vectorized_step_order_and_empty_short_circuit(self) -> None:
        # Vectorized batch evaluation raises 22012 (step 0) while PG volcano raises 22023 (step 1).
        sql_vec = (
            "SELECT (10 / s.denom)::text || pg_catalog.int4range(1, 2, s.flags)::text "
            "FROM (SELECT rn, denom, flags FROM t ORDER BY rn LIMIT ALL) s"
        )
        h_vec = self._make_harness(
            pg_res=SessionResult(ok=False, sqlstate="22023", error_msg="invalid range bound flags"),
            yaap_res=SessionResult(ok=False, sqlstate="22012", error_msg="division by zero"),
        )
        out_vec = h_vec.evaluate_statement(sql_vec, analyze_sql_determinism(sql_vec), recover_on_crash=False)
        self.assertEqual(out_vec.category, STATUS_PASS)
        self.assertIsNone(out_vec.bug_status)

        # Empty-subquery short-circuiting across 0A000 encoding / 21000 cardinality / 42704 GUC /
        # known PG data-dependent XX000 (invalid memory alloc request size).
        sql_empty = (
            "SELECT sub.id FROM (SELECT id FROM t WHERE FALSE ORDER BY id LIMIT 5) sub "
            "WHERE (SELECT bad_flags FROM t ORDER BY id LIMIT 1) IS NOT NULL"
        )
        for pg_code, pg_msg in (
            ("0A000", "encoding conversion from UTF8 to ASCII not supported"),
            ("21000", "more than one row returned by a subquery used as an expression"),
            ("3F000", 'schema "15" does not exist'),
            ("42704", 'unrecognized configuration parameter "bad_flags"'),
            ("XX000", "invalid memory alloc request size 2147483647"),
        ):
            h_sc = self._make_harness(
                pg_res=SessionResult(ok=False, sqlstate=pg_code, error_msg=pg_msg),
                yaap_res=SessionResult(ok=True, rows=[]),
            )
            out_sc = h_sc.evaluate_statement(sql_empty, analyze_sql_determinism(sql_empty), recover_on_crash=False)
            self.assertEqual(out_sc.category, STATUS_SKIP_EMPTY_SHORT_CIRCUIT, pg_code)
            self.assertIsNone(out_sc.bug_status)

        # #172: Known PG C built-in data-dependent XX000 (bpchar -> palloc(INT_MAX)) inside a
        # subquery query skips cleanly, while real YAAP XX000 invariant violations still fail.
        sql_pg_builtin_xx = (
            "SELECT NULL FROM t WHERE pg_catalog.bpchar((SELECT txt FROM t LIMIT 1), t.id, true) ~>~ (SELECT NULL)"
        )
        h_bi = self._make_harness(
            pg_res=SessionResult(ok=True, rows=[]),
            yaap_res=SessionResult(ok=False, sqlstate="XX000", error_msg="invalid memory alloc request size 2147483647"),
        )
        out_bi = h_bi.evaluate_statement(sql_pg_builtin_xx, analyze_sql_determinism(sql_pg_builtin_xx), recover_on_crash=False)
        self.assertEqual(out_bi.category, STATUS_SKIP_UNORDERED_LIMIT)
        self.assertIsNone(out_bi.bug_status)

        h_real_xx = self._make_harness(
            pg_res=SessionResult(ok=True, rows=[]),
            yaap_res=SessionResult(
                ok=False,
                sqlstate="XX000",
                error_msg="pg_yaap: internal plan invariant violation: unresolved column binding",
            ),
        )
        out_real_xx = h_real_xx.evaluate_statement(sql_pg_builtin_xx, analyze_sql_determinism(sql_pg_builtin_xx), recover_on_crash=False)
        self.assertEqual(out_real_xx.category, BUG_INTERNAL_ERROR)
        self.assertEqual(out_real_xx.bug_status, BUG_INTERNAL_ERROR)

        # Deterministic subquery returning non-empty rows in PG must NOT excuse a host XX000 on YAAP.
        sql_det_nonempty_subq = (
            "SELECT t.id FROM t WHERE pg_catalog.bpchar('abc', (SELECT max(id) FROM t), true) = 'abc'"
        )
        h_det_xx = self._make_harness(
            pg_res=SessionResult(ok=True, rows=[(1,)]),
            yaap_res=SessionResult(ok=False, sqlstate="XX000", error_msg="invalid memory alloc request size 2147483647"),
        )
        out_det_xx = h_det_xx.evaluate_statement(
            sql_det_nonempty_subq, analyze_sql_determinism(sql_det_nonempty_subq), recover_on_crash=False
        )
        self.assertEqual(out_det_xx.category, BUG_INTERNAL_ERROR)
        self.assertEqual(out_det_xx.bug_status, BUG_INTERNAL_ERROR)

        # #176: Self-terminating backend functions (pg_terminate_backend) are skipped before execution.
        sql_term = "VALUES (pg_catalog.pg_terminate_backend(pg_catalog.pg_backend_pid()))"
        term_props = analyze_sql_determinism(sql_term)
        self.assertTrue(term_props.has_self_terminating_fn)
        h_term = self._make_harness(
            pg_res=SessionResult(ok=False, crashed=True),
            yaap_res=SessionResult(ok=True, rows=[]),
        )
        out_term = h_term.evaluate_statement(sql_term, term_props, recover_on_crash=False)
        self.assertEqual(out_term.category, STATUS_SKIP_NON_DETERMINISTIC)
        self.assertIsNone(out_term.bug_status)

        # #177: pg_get_acl() bare elog(ERROR) XX000 under non-repeatable TABLESAMPLE skips cleanly.
        sql_acl_xx = "SELECT pg_catalog.pg_get_acl(1, 2, 3) FROM pg_ts_template TABLESAMPLE bernoulli(9.4)"
        h_acl_xx = self._make_harness(
            pg_res=SessionResult(ok=True, rows=[]),
            yaap_res=SessionResult(ok=False, sqlstate="XX000", error_msg="unrecognized class ID: 12000"),
        )
        out_acl_xx = h_acl_xx.evaluate_statement(sql_acl_xx, analyze_sql_determinism(sql_acl_xx), recover_on_crash=False)
        self.assertEqual(out_acl_xx.category, STATUS_SKIP_NON_DETERMINISTIC)
        self.assertIsNone(out_acl_xx.bug_status)

        # Deferred e43005fa: pg=54000 null character not permitted vs yaap=22003 "char" out of range.
        sql_nul = "SELECT NULL FROM t WHERE pg_catalog.char(t.id) ~~* pg_catalog.chr(t.id)"
        h_nul = self._make_harness(
            pg_res=SessionResult(ok=False, sqlstate="54000", error_msg="null character not permitted"),
            yaap_res=SessionResult(ok=False, sqlstate="22003", error_msg='"char" out of range'),
        )
        out_nul = h_nul.evaluate_statement(sql_nul, analyze_sql_determinism(sql_nul), recover_on_crash=False)
        self.assertEqual(out_nul.category, STATUS_PASS)
        self.assertIsNone(out_nul.bug_status)

        # #185 / #180 / def_a160d38d: Runtime-empty JOIN evaluation order without CASE/COALESCE/NULLIF
        # skips cleanly, while broken CASE short-circuiting and 21000 cardinality violations still fail.
        sql_empty_join = (
            "SELECT NULL FROM rq.chunk_2048 r0 LEFT JOIN rq.type_extremes r1 ON r0.grp IS NULL "
            "WHERE pg_catalog.acosd(r1.f8) IS NOT NULL"
        )
        for err_state, err_msg in (
            ("22003", "input is out of range"),
            ("22023", 'invalid value for parameter "start": 0'),
            ("42602", "invalid name syntax"),
        ):
            h_ej = self._make_harness(
                pg_res=SessionResult(ok=True, rows=[]),
                yaap_res=SessionResult(ok=False, sqlstate=err_state, error_msg=err_msg),
            )
            out_ej = h_ej.evaluate_statement(sql_empty_join, analyze_sql_determinism(sql_empty_join), recover_on_crash=False)
            self.assertEqual(out_ej.category, STATUS_SKIP_EMPTY_SHORT_CIRCUIT, err_state)
            self.assertIsNone(out_ej.bug_status)

        # Must still catch JOIN_SINGLE cardinality violation (21000) and CASE short-circuit bugs!
        h_card = self._make_harness(
            pg_res=SessionResult(ok=True, rows=[]),
            yaap_res=SessionResult(ok=False, sqlstate="21000", error_msg="more than one row returned by a subquery"),
        )
        out_card = h_card.evaluate_statement(sql_empty_join, analyze_sql_determinism(sql_empty_join), recover_on_crash=False)
        self.assertEqual(out_card.category, BUG_ERROR_MISMATCH)

        sql_case_join = (
            "SELECT NULL FROM a JOIN b ON a.id = b.id "
            "WHERE CASE WHEN a.id = 0 THEN 1 / a.id > 0 ELSE false END"
        )
        h_case = self._make_harness(
            pg_res=SessionResult(ok=True, rows=[]),
            yaap_res=SessionResult(ok=False, sqlstate="22012", error_msg="division by zero"),
        )
        out_case = h_case.evaluate_statement(sql_case_join, analyze_sql_determinism(sql_case_join), recover_on_crash=False)
        self.assertEqual(out_case.category, BUG_ERROR_MISMATCH)

        # #188: pg_describe_object() bare elog(ERROR) XX000 ("unsupported object class: <n>") skips cleanly.
        sql_desc_xx = (
            "SELECT NULL FROM pg_catalog.pg_ts_config_map s TABLESAMPLE system(9.9) "
            "WHERE (SELECT NULL::jsonb) ? pg_catalog.pg_describe_object(s.mapcfg, s.mapcfg, s.maptokentype)"
        )
        h_desc_xx = self._make_harness(
            pg_res=SessionResult(ok=True, rows=[]),
            yaap_res=SessionResult(ok=False, sqlstate="XX000", error_msg="unsupported object class: 13274"),
        )
        out_desc_xx = h_desc_xx.evaluate_statement(sql_desc_xx, analyze_sql_determinism(sql_desc_xx), recover_on_crash=False)
        self.assertEqual(out_desc_xx.category, STATUS_SKIP_NON_DETERMINISTIC)
        self.assertIsNone(out_desc_xx.bug_status)

        # #190: Undefined OR evaluation order without CASE/COALESCE/NULLIF skips cleanly,
        # while broken CASE short-circuiting with OR and 21000 cardinality violations still fail.
        sql_or_eval = (
            "SELECT NULL FROM rq.fanout_j1 r0 "
            "WHERE pg_catalog.tsrange(NULL, (SELECT ts FROM rq.type_extremes)) @> pg_catalog.tsmultirange() "
            "OR r0.k1 IS NOT NULL"
        )
        h_or = self._make_harness(
            pg_res=SessionResult(ok=True, rows=[("1",)]),
            yaap_res=SessionResult(ok=False, sqlstate="42601", error_msg="invalid range bound flags"),
        )
        out_or = h_or.evaluate_statement(sql_or_eval, analyze_sql_determinism(sql_or_eval), recover_on_crash=False)
        self.assertEqual(out_or.category, STATUS_SKIP_EMPTY_SHORT_CIRCUIT)
        self.assertIsNone(out_or.bug_status)

        h_or_card = self._make_harness(
            pg_res=SessionResult(ok=True, rows=[("1",)]),
            yaap_res=SessionResult(ok=False, sqlstate="21000", error_msg="more than one row returned by a subquery"),
        )
        out_or_card = h_or_card.evaluate_statement(sql_or_eval, analyze_sql_determinism(sql_or_eval), recover_on_crash=False)
        self.assertEqual(out_or_card.category, BUG_ERROR_MISMATCH)

        sql_or_case = "SELECT NULL FROM t WHERE (CASE WHEN t.id = 0 THEN 1 / t.id > 0 ELSE false END) OR t.id > 0"
        h_or_case = self._make_harness(
            pg_res=SessionResult(ok=True, rows=[("1",)]),
            yaap_res=SessionResult(ok=False, sqlstate="22012", error_msg="division by zero"),
        )
        out_or_case = h_or_case.evaluate_statement(sql_or_case, analyze_sql_determinism(sql_or_case), recover_on_crash=False)
        self.assertEqual(out_or_case.category, BUG_ERROR_MISMATCH)

        # 92d59c109849: Undefined OR evaluation order with PG array_lt missing type cmp
        # (aclitem[] < aclitem[]) skips cleanly, while unrelated 42883 still fails.
        sql_or_acl = (
            "SELECT NULL AS c0 FROM pg_catalog.pg_database AS ref_0 "
            "WHERE ref_0.datacl < ref_0.datacl OR ref_0.datname IS NOT NULL"
        )
        h_or_acl = self._make_harness(
            pg_res=SessionResult(ok=True, rows=[("",)]),
            yaap_res=SessionResult(
                ok=False,
                sqlstate="42883",
                error_msg="could not identify a comparison function for type aclitem",
            ),
        )
        out_or_acl = h_or_acl.evaluate_statement(sql_or_acl, analyze_sql_determinism(sql_or_acl), recover_on_crash=False)
        self.assertEqual(out_or_acl.category, STATUS_SKIP_EMPTY_SHORT_CIRCUIT)
        self.assertIsNone(out_or_acl.bug_status)

        h_or_42883 = self._make_harness(
            pg_res=SessionResult(ok=True, rows=[("",)]),
            yaap_res=SessionResult(ok=False, sqlstate="42883", error_msg="function foo(int4) does not exist"),
        )
        out_or_42883 = h_or_42883.evaluate_statement(sql_or_acl, analyze_sql_determinism(sql_or_acl), recover_on_crash=False)
        self.assertEqual(out_or_42883.category, BUG_ERROR_MISMATCH)

        # #265: Undefined AND conjunction order on JOIN where PG throws 42602 (has_column_privilege)
        # before an always-NULL/FALSE conjunct while YAAP returns 0 rows skips cleanly.
        sql_join_42602 = (
            "SELECT NULL FROM rq.type_extremes AS ref_0 INNER JOIN rq.j_left AS ref_1 "
            "ON ref_1.k >= ref_0.id "
            "WHERE pg_catalog.has_column_privilege(ref_0.s, ref_0.i2, ref_1.tag) "
            "AND COALESCE(NULL::float4, NULL::float4) < NULL::float4"
        )
        h_265 = self._make_harness(
            pg_res=SessionResult(ok=False, sqlstate="42602", error_msg="invalid name syntax"),
            yaap_res=SessionResult(ok=True, rows=[]),
        )
        out_265 = h_265.evaluate_statement(sql_join_42602, analyze_sql_determinism(sql_join_42602), recover_on_crash=False)
        self.assertEqual(out_265.category, STATUS_SKIP_EMPTY_SHORT_CIRCUIT)
        self.assertIsNone(out_265.bug_status)

        # Must still catch PG 42501 ACL error or 22012 data error vs YAAP OK on plain JOIN!
        for must_fail_code, must_fail_msg in (
            ("42501", "permission denied for table t"),
            ("22012", "division by zero"),
        ):
            h_265_fail = self._make_harness(
                pg_res=SessionResult(ok=False, sqlstate=must_fail_code, error_msg=must_fail_msg),
                yaap_res=SessionResult(ok=True, rows=[]),
            )
            out_265_fail = h_265_fail.evaluate_statement(sql_join_42602, analyze_sql_determinism(sql_join_42602), recover_on_crash=False)
            self.assertEqual(out_265_fail.category, BUG_ERROR_MISMATCH, must_fail_code)

        # #267: PG regexicsel plan-time 2201B on provably-NULL NULLIF(x, x) ~* pattern skips cleanly,
        # while non-self NULLIF(a, b) ~* pattern and direct pattern matches still fail.
        sql_267 = (
            "SELECT NULL AS c3 FROM pg_catalog.pg_user AS ref_0 "
            "WHERE NULLIF(ref_0.usename, ref_0.usename) ~* ref_0.passwd"
        )
        h_267 = self._make_harness(
            pg_res=SessionResult(ok=False, sqlstate="2201B", error_msg="invalid regular expression: quantifier operand invalid"),
            yaap_res=SessionResult(ok=True, rows=[]),
        )
        out_267 = h_267.evaluate_statement(sql_267, analyze_sql_determinism(sql_267), recover_on_crash=False)
        self.assertEqual(out_267.category, STATUS_SKIP_EMPTY_SHORT_CIRCUIT)
        self.assertIsNone(out_267.bug_status)

        sql_267_nonself = (
            "SELECT NULL AS c3 FROM pg_catalog.pg_user AS ref_0 "
            "WHERE NULLIF(ref_0.usename, ref_0.passwd) ~* ref_0.passwd"
        )
        h_267_ns = self._make_harness(
            pg_res=SessionResult(ok=False, sqlstate="2201B", error_msg="invalid regular expression: quantifier operand invalid"),
            yaap_res=SessionResult(ok=True, rows=[]),
        )
        out_267_ns = h_267_ns.evaluate_statement(sql_267_nonself, analyze_sql_determinism(sql_267_nonself), recover_on_crash=False)
        self.assertEqual(out_267_ns.category, BUG_ERROR_MISMATCH)

        sql_267_direct = (
            "SELECT NULL AS c3 FROM pg_catalog.pg_user AS ref_0 "
            "WHERE ref_0.usename ~* ref_0.passwd"
        )
        h_267_dir = self._make_harness(
            pg_res=SessionResult(ok=False, sqlstate="2201B", error_msg="invalid regular expression: quantifier operand invalid"),
            yaap_res=SessionResult(ok=True, rows=[]),
        )
        out_267_dir = h_267_dir.evaluate_statement(sql_267_direct, analyze_sql_determinism(sql_267_direct), recover_on_crash=False)
        self.assertEqual(out_267_dir.category, BUG_ERROR_MISMATCH)

    def test_sqlsmith_run_52729176724_collation_oracle_parity(self) -> None:
        err_42p22 = SessionResult(
            ok=False,
            sqlstate="42P22",
            error_msg="could not determine which collation to use for string comparison",
        )
        err_0a000_ilike = SessionResult(
            ok=False,
            sqlstate="0A000",
            error_msg="nondeterministic collations are not supported for ILIKE",
        )
        err_0a000_regex = SessionResult(
            ok=False,
            sqlstate="0A000",
            error_msg="nondeterministic collations are not supported for regular expressions",
        )
        err_0a000_substr = SessionResult(
            ok=False,
            sqlstate="0A000",
            error_msg="nondeterministic collations are not supported for substring searches",
        )

        # 1. #303 runtime 42P22 bypass (PG EXPLAIN succeeds) MUST STILL FAIL as BUG_ERROR_MISMATCH,
        #    even when YAAP returns 0 rows or query has subqueries!
        for sql_303_bug in (
            "SELECT NULLIF(ref_0.s_c, ref_0.s_icu) AS c0 FROM rq.collation_matrix AS ref_0",
            "SELECT NULL AS c0 FROM rq.collation_matrix AS ref_0 WHERE ref_0.s_c <> ref_0.s_icu",
            'SELECT NULL AS c0 WHERE pg_catalog."session_user"() !~~ (SELECT s_ci FROM rq.collation_nondet_t LIMIT 1)',
        ):
            h_bug = self._make_harness(
                pg_res=err_42p22,
                yaap_res=SessionResult(ok=True, rows=[]),
                pg_exp_res=SessionResult(ok=True, rows=[("Seq Scan",)]),
            )
            out_bug = h_bug.evaluate_statement(
                sql_303_bug, analyze_sql_determinism(sql_303_bug), recover_on_crash=False
            )
            self.assertEqual(out_bug.category, BUG_ERROR_MISMATCH, sql_303_bug)

        # 2. #303 debug_strict_w2 / debug_bounded_w2: PG EXPLAIN itself fails with 42P22
        #    (scalarineqsel plan-time selectivity estimation) on a subquery/join query where
        #    YAAP returns 0 rows -> STATUS_SKIP_EMPTY_SHORT_CIRCUIT; standalone single-table
        #    query without subquery/join still fails.
        sql_303_plantime = (
            'SELECT ref_0.grp FROM rq.collation_matrix AS ref_0 '
            'WHERE (pg_catalog.session_user() > ref_0.s_icu) '
            'AND ((SELECT ts FROM rq.type_extremes LIMIT 1 OFFSET 5) '
            '< (SELECT sale_ts FROM rq.part_sales_p0 LIMIT 1 OFFSET 1))'
        )
        h_pt = self._make_harness(
            pg_res=err_42p22,
            yaap_res=SessionResult(ok=True, rows=[]),
            pg_exp_res=err_42p22,
        )
        out_pt = h_pt.evaluate_statement(
            sql_303_plantime, analyze_sql_determinism(sql_303_plantime), recover_on_crash=False
        )
        self.assertEqual(out_pt.category, STATUS_SKIP_EMPTY_SHORT_CIRCUIT)
        self.assertIsNone(out_pt.bug_status)

        sql_303_plain = "SELECT ref_0.grp FROM rq.collation_matrix AS ref_0 WHERE pg_catalog.session_user() > ref_0.s_icu"
        h_plain = self._make_harness(
            pg_res=err_42p22,
            yaap_res=SessionResult(ok=True, rows=[]),
            pg_exp_res=err_42p22,
        )
        out_plain = h_plain.evaluate_statement(
            sql_303_plain, analyze_sql_determinism(sql_303_plain), recover_on_crash=False
        )
        self.assertEqual(out_plain.category, BUG_ERROR_MISMATCH)

        # 3. #304 empty-subquery 0A000 (nondet collation) -> SKIP_EMPTY_SHORT_CIRCUIT,
        #    while generic 0A000 ("feature not supported") STILL fails.
        sql_304_empty = (
            "SELECT NULL FROM rq.collation_nondet_t AS ref_0, "
            "LATERAL (SELECT WHERE NULL LIMIT ALL) AS subq_1 WHERE ref_0.s_ci ^@ ref_0.s_ci"
        )
        h_304e = self._make_harness(pg_res=err_0a000_substr, yaap_res=SessionResult(ok=True, rows=[]))
        out_304e = h_304e.evaluate_statement(
            sql_304_empty, analyze_sql_determinism(sql_304_empty), recover_on_crash=False
        )
        self.assertEqual(out_304e.category, STATUS_SKIP_EMPTY_SHORT_CIRCUIT)

        h_304_gen = self._make_harness(
            pg_res=SessionResult(ok=False, sqlstate="0A000", error_msg="feature not supported"),
            yaap_res=SessionResult(ok=True, rows=[]),
        )
        out_304_gen = h_304_gen.evaluate_statement(
            sql_304_empty, analyze_sql_determinism(sql_304_empty), recover_on_crash=False
        )
        self.assertEqual(out_304_gen.category, BUG_ERROR_MISMATCH)

        # 4. #304 force_bounded_w4: reverse OR short-circuit (PG 0A000 nondet vs YAAP OK rows>0)
        #    skips cleanly (with or without inner unordered LIMIT), while standalone query
        #    without OR STILL fails.
        sql_304_or_lim = (
            "SELECT NULL FROM rq.fanout_j3 AS ref_0 "
            "WHERE (SELECT o_orderstatus FROM rq.orders LIMIT 1) !~~* "
            "CASE WHEN ref_0.v3 IS NOT NULL THEN (SELECT c17 FROM rq.wide_t LIMIT 1) "
            "ELSE (SELECT s_ci FROM rq.collation_nondet_t LIMIT 1) END "
            "OR (SELECT pg_catalog.min(l_shipdate) FROM rq.lineitem) <= (SELECT sale_ts FROM rq.part_sales LIMIT 1)"
        )
        h_304or_lim = self._make_harness(pg_res=err_0a000_ilike, yaap_res=SessionResult(ok=True, rows=[("",)] * 25))
        out_304or_lim = h_304or_lim.evaluate_statement(
            sql_304_or_lim, analyze_sql_determinism(sql_304_or_lim), recover_on_crash=False
        )
        self.assertEqual(out_304or_lim.category, STATUS_SKIP_UNORDERED_LIMIT)
        self.assertIsNone(out_304or_lim.bug_status)

        sql_304_or = (
            "SELECT NULL FROM rq.collation_nondet_t AS ref_0 "
            "WHERE ref_0.s_ci !~~* ref_0.s_ci OR ref_0.id > 0"
        )
        h_304or = self._make_harness(pg_res=err_0a000_ilike, yaap_res=SessionResult(ok=True, rows=[("",)] * 5))
        out_304or = h_304or.evaluate_statement(
            sql_304_or, analyze_sql_determinism(sql_304_or), recover_on_crash=False
        )
        self.assertEqual(out_304or.category, STATUS_SKIP_EMPTY_SHORT_CIRCUIT)
        self.assertIsNone(out_304or.bug_status)

        sql_304_no_or = "SELECT NULL FROM rq.collation_nondet_t AS ref_0 WHERE ref_0.s_ci ~~* ref_0.s_ci"
        h_304no = self._make_harness(pg_res=err_0a000_ilike, yaap_res=SessionResult(ok=True, rows=[("",)]))
        out_304no = h_304no.evaluate_statement(
            sql_304_no_or, analyze_sql_determinism(sql_304_no_or), recover_on_crash=False
        )
        self.assertEqual(out_304no.category, BUG_ERROR_MISMATCH)

        # 5. #305 & 56cc9c40e099: empty-result JOIN with PG OK vs YAAP 0A000 nondet collation
        #    and an UNRELATED CASE in SELECT skips cleanly, while CASE guarding ~~*/^@ STILL fails!
        sql_305 = (
            "SELECT CASE WHEN false THEN ref_1.id ELSE 1 END AS c0 "
            "FROM rq.orders AS ref_0 INNER JOIN rq.collation_nondet_t AS ref_1 "
            "ON (ref_1.s_ci ~~* ref_1.s_ci) WHERE ref_0.o_orderstatus IS NULL"
        )
        h_305 = self._make_harness(pg_res=SessionResult(ok=True, rows=[]), yaap_res=err_0a000_ilike)
        out_305 = h_305.evaluate_statement(sql_305, analyze_sql_determinism(sql_305), recover_on_crash=False)
        self.assertEqual(out_305.category, STATUS_SKIP_EMPTY_SHORT_CIRCUIT)

        sql_56cc = (
            "SELECT CASE WHEN false THEN 1 ELSE 2 END FROM "
            "(SELECT n_comment AS c2 FROM rq.nation WHERE n_comment >= pg_catalog.getpgusername()) subq_0 "
            "RIGHT JOIN rq.collation_nondet_t AS ref_1 ON ref_1.s_ci ^@ ref_1.s_ci WHERE subq_0.c2 IS NOT NULL"
        )
        h_56cc = self._make_harness(pg_res=SessionResult(ok=True, rows=[]), yaap_res=err_0a000_substr)
        out_56cc = h_56cc.evaluate_statement(sql_56cc, analyze_sql_determinism(sql_56cc), recover_on_crash=False)
        self.assertEqual(out_56cc.category, STATUS_SKIP_EMPTY_SHORT_CIRCUIT)

        sql_case_bug_nondet = (
            "SELECT NULL FROM rq.orders AS ref_0 INNER JOIN rq.collation_nondet_t AS ref_1 ON true "
            "WHERE CASE WHEN false THEN ref_1.s_ci ~~* ref_1.s_ci ELSE false END"
        )
        h_cb = self._make_harness(pg_res=SessionResult(ok=True, rows=[]), yaap_res=err_0a000_ilike)
        out_cb = h_cb.evaluate_statement(
            sql_case_bug_nondet, analyze_sql_determinism(sql_case_bug_nondet), recover_on_crash=False
        )
        self.assertEqual(out_cb.category, BUG_ERROR_MISMATCH)

        # 6. Dual-sided divergent eval-order errors (#306, 7b7c78dec253, 9c41b9b6a8ff,
        #    c5c0c7854dda, f8173af16a07) -> STATUS_PASS.
        for pg_err, yaap_err in (
            (SessionResult(ok=False, sqlstate="22003", error_msg="money out of range"), err_0a000_ilike),
            (err_0a000_regex, SessionResult(ok=False, sqlstate="22023", error_msg='time zone " Cafe " not recognized')),
            (err_42p22, err_0a000_substr),
            (err_42p22, SessionResult(ok=False, sqlstate="22000", error_msg="range lower bound must be less than or equal to range upper bound")),
            (err_42p22, err_0a000_regex),
        ):
            sql_dual = "SELECT NULL FROM rq.collation_nondet_t WHERE s_ci ~~* s_ci"
            h_dual = self._make_harness(pg_res=pg_err, yaap_res=yaap_err)
            out_dual = h_dual.evaluate_statement(
                sql_dual, analyze_sql_determinism(sql_dual), recover_on_crash=False
            )
            self.assertEqual(out_dual.category, STATUS_PASS)
            self.assertIsNone(out_dual.bug_status)

    def test_run_52790298479_oracle_classifications(self) -> None:
        err_42p22_cmp = SessionResult(
            ok=False,
            sqlstate="42P22",
            error_msg="could not determine which collation to use for string comparison",
        )
        err_42p22_ilike = SessionResult(
            ok=False,
            sqlstate="42P22",
            error_msg="could not determine which collation to use for ILIKE",
        )
        err_42p22_regex = SessionResult(
            ok=False,
            sqlstate="42P22",
            error_msg="could not determine which collation to use for regular expression",
        )
        err_3d000 = SessionResult(
            ok=False,
            sqlstate="3D000",
            error_msg='database "short_1" does not exist',
        )
        err_22023 = SessionResult(
            ok=False,
            sqlstate="22023",
            error_msg="argument list must have even number of elements",
        )
        err_21000 = SessionResult(
            ok=False,
            sqlstate="21000",
            error_msg="more than one row returned by a subquery used as an expression",
        )
        err_42501 = SessionResult(
            ok=False,
            sqlstate="42501",
            error_msg="permission denied for table secret",
        )

        # 1. #313 (0bd5f42c32b0): PG 3D000 (has_database_privilege nonexistent DB)
        #    short-circuited by YAAP to 0 rows on subquery/join -> SKIP_EMPTY_SHORT_CIRCUIT,
        #    while standalone query without subquery/join STILL fails.
        sql_313 = (
            "SELECT NULL FROM (SELECT id FROM rq.toast_hot WHERE "
            "pg_catalog.has_database_privilege(big_txt, 'CONNECT') LIMIT ALL) subq_0 "
            "WHERE EXISTS (SELECT 1 FROM rq.toast_hot WHERE false)"
        )
        h_313 = self._make_harness(pg_res=err_3d000, yaap_res=SessionResult(ok=True, rows=[]))
        out_313 = h_313.evaluate_statement(sql_313, analyze_sql_determinism(sql_313), recover_on_crash=False)
        self.assertEqual(out_313.category, STATUS_SKIP_EMPTY_SHORT_CIRCUIT)

        sql_313_plain = "SELECT pg_catalog.has_database_privilege('short_1', 'CONNECT')"
        h_313_p = self._make_harness(pg_res=err_3d000, yaap_res=SessionResult(ok=True, rows=[]))
        out_313_p = h_313_p.evaluate_statement(
            sql_313_plain, analyze_sql_determinism(sql_313_plain), recover_on_crash=False
        )
        self.assertEqual(out_313_p.category, BUG_ERROR_MISMATCH)

        # 2. #310 (4de97cfae543): PG 42P22 vs YAAP OK (0 rows) skips when YAAP statically
        #    folded empty input ([rows=0, / EMPTY_RESULT) OR PG EXPLAIN uses a Join, while
        #    genuine non-empty/standalone 42P22 bypasses (e.g. name <> name) STILL fail!
        sql_310_empty = (
            "SELECT NULL FROM (SELECT WHERE NULL LIMIT ALL) subq_0 "
            "WHERE pg_catalog.current_database() = (SELECT pg_catalog.max(s_ci) FROM rq.collation_nondet_t)"
        )
        h_310e = self._make_harness(
            pg_res=err_42p22_cmp,
            yaap_res=SessionResult(ok=True, rows=[]),
            pg_exp_res=SessionResult(ok=True, rows=[("Result",)]),
        )
        h_310e.yaap_session.exp_res = SessionResult(
            ok=True,
            rows=[
                ("Planner: YAAP optimizer",),
                ("YAAP Physical Plan:",),
                ("PROJECTION [rows=0, cols=1, exprs=1]",),
            ],
        )
        out_310e = h_310e.evaluate_statement(
            sql_310_empty, analyze_sql_determinism(sql_310_empty), recover_on_crash=False
        )
        self.assertEqual(out_310e.category, STATUS_SKIP_EMPTY_SHORT_CIRCUIT)

        # Child node with `[rows=0,` (e.g. LIMIT 1 OFFSET 99) under a non-empty root
        # must NOT be mistaken for a statically empty plan.
        sql_310_child_zero = (
            "SELECT NULL FROM rq.collation_matrix ref_0 "
            "WHERE ref_0.s_c = ref_0.s_icu AND (SELECT id FROM rq.type_extremes LIMIT 1 OFFSET 99) IS NULL"
        )
        h_310_cz = self._make_harness(
            pg_res=err_42p22_cmp,
            yaap_res=SessionResult(ok=True, rows=[]),
            pg_exp_res=SessionResult(ok=True, rows=[("Seq Scan",)]),
        )
        h_310_cz.yaap_session.exp_res = SessionResult(
            ok=True,
            rows=[
                ("Planner: YAAP optimizer",),
                ("YAAP Physical Plan:",),
                ("PROJECTION [rows=8, cols=1, exprs=1]",),
                ("`- HASH_JOIN [rows=8, cols=2, type=SINGLE, build=right]",),
                ("   |- TABLE_SCAN [rows=8, cols=1, table=ref_0]",),
                ("   `- LIMIT [rows=0, cols=1, has_offset=true]",),
            ],
        )
        out_310_cz = h_310_cz.evaluate_statement(
            sql_310_child_zero, analyze_sql_determinism(sql_310_child_zero), recover_on_crash=False
        )
        self.assertEqual(out_310_cz.category, BUG_ERROR_MISMATCH)

        sql_310_join = (
            "SELECT NULL FROM (SELECT ref_0.s_icu AS c1 FROM rq.collation_matrix ref_0 "
            "INNER JOIN rq.type_extremes ref_1 ON ref_0.grp < ref_1.i8 "
            "WHERE (SELECT id FROM rq.empty_t) <= ref_1.i2) subq_0 "
            "WHERE pg_catalog.pg_client_encoding() = subq_0.c1"
        )
        h_310j = self._make_harness(
            pg_res=err_42p22_cmp,
            yaap_res=SessionResult(ok=True, rows=[]),
        )
        out_310j = h_310j.evaluate_statement(
            sql_310_join, analyze_sql_determinism(sql_310_join), recover_on_crash=False
        )
        self.assertEqual(out_310j.category, STATUS_SKIP_EMPTY_SHORT_CIRCUIT)

        sql_310_name_bug = (
            "SELECT NULL FROM rq.collation_matrix ref_0 "
            "WHERE pg_catalog.getdatabaseencoding() <> pg_catalog.name(ref_0.s_icu)"
        )
        h_310_bug = self._make_harness(
            pg_res=err_42p22_cmp,
            yaap_res=SessionResult(ok=True, rows=[("",)] * 7),
        )
        out_310_bug = h_310_bug.evaluate_statement(
            sql_310_name_bug, analyze_sql_determinism(sql_310_name_bug), recover_on_crash=False
        )
        self.assertEqual(out_310_bug.category, BUG_ERROR_MISMATCH)

        # 3. #310 OR shards + fc95aefcb8dd: reverse OR short-circuit (PG 42P22 / 22023 vs
        #    YAAP OK rows > 0) skips cleanly, while PG 21000 / 42501 / non-OR STILL fail.
        sql_or_42p22 = "SELECT NULL FROM rq.collation_matrix ref_0 WHERE ref_0.s_c < ref_0.s_icu OR ref_0.s_icu IS NOT NULL"
        h_or42 = self._make_harness(pg_res=err_42p22_cmp, yaap_res=SessionResult(ok=True, rows=[("",)] * 7))
        self.assertEqual(
            h_or42.evaluate_statement(sql_or_42p22, analyze_sql_determinism(sql_or_42p22), recover_on_crash=False).category,
            STATUS_SKIP_EMPTY_SHORT_CIRCUIT,
        )

        sql_or_22023 = (
            "SELECT NULL FROM rq.wide_numeric_t ref_0 INNER JOIN rq.wide_t ref_1 ON TRUE "
            "WHERE pg_catalog.jsonb_build_object() >= pg_catalog.jsonb_build_object(ref_0.huge) "
            "OR ref_1.c10 IS NOT NULL"
        )
        h_or22 = self._make_harness(pg_res=err_22023, yaap_res=SessionResult(ok=True, rows=[("",)] * 10))
        self.assertEqual(
            h_or22.evaluate_statement(sql_or_22023, analyze_sql_determinism(sql_or_22023), recover_on_crash=False).category,
            STATUS_SKIP_EMPTY_SHORT_CIRCUIT,
        )

        for must_fail_err in (err_21000, err_42501):
            h_mf = self._make_harness(pg_res=must_fail_err, yaap_res=SessionResult(ok=True, rows=[("",)] * 5))
            self.assertEqual(
                h_mf.evaluate_statement(sql_or_22023, analyze_sql_determinism(sql_or_22023), recover_on_crash=False).category,
                BUG_ERROR_MISMATCH,
            )

        # 4. #311 / #312 hit 1 / 4dd6c1fdab9c: PG OK (0 rows) vs YAAP 42P22 on JOIN/LATERAL/
        #    subquery skips cleanly (including unrelated CASE/NULLIF on point/circle), while
        #    CASE/COALESCE dead-branch bugs guarding the collation op STILL fail!
        sql_311 = (
            "SELECT NULL FROM rq.collation_matrix ref_0 "
            "RIGHT JOIN rq.fanout_j2 ref_1 ON ref_1.v2 IS NULL "
            "WHERE ref_0.s_icu !~~* ref_0.s_c"
        )
        h_311 = self._make_harness(pg_res=SessionResult(ok=True, rows=[]), yaap_res=err_42p22_ilike)
        self.assertEqual(
            h_311.evaluate_statement(sql_311, analyze_sql_determinism(sql_311), recover_on_crash=False).category,
            STATUS_SKIP_EMPTY_SHORT_CIRCUIT,
        )

        sql_312_lat = (
            "SELECT NULLIF(CASE WHEN NULL::point >^ NULL::point THEN 1 ELSE 2 END, 3) "
            "FROM rq.collation_nondet_t ref_0, "
            "LATERAL (SELECT ref_0.id WHERE NULL) subq_1 "
            'WHERE pg_catalog."current_user"() !~ ref_0.s_ci'
        )
        h_312l = self._make_harness(pg_res=SessionResult(ok=True, rows=[]), yaap_res=err_42p22_regex)
        self.assertEqual(
            h_312l.evaluate_statement(sql_312_lat, analyze_sql_determinism(sql_312_lat), recover_on_crash=False).category,
            STATUS_SKIP_EMPTY_SHORT_CIRCUIT,
        )

        sql_case_dead_42p22 = (
            "SELECT NULL FROM rq.collation_matrix ref_0 "
            "RIGHT JOIN rq.fanout_j2 ref_1 ON ref_1.v2 IS NULL "
            "WHERE CASE WHEN false THEN ref_0.s_icu !~~* ref_0.s_c ELSE false END"
        )
        h_cd42 = self._make_harness(pg_res=SessionResult(ok=True, rows=[]), yaap_res=err_42p22_ilike)
        self.assertEqual(
            h_cd42.evaluate_statement(
                sql_case_dead_42p22, analyze_sql_determinism(sql_case_dead_42p22), recover_on_crash=False
            ).category,
            BUG_ERROR_MISMATCH,
        )

        # 5. #312 hit 2 (force_spill_bounded_w2): PG OK (rows > 0) vs YAAP 42P22 under
        #    undefined AND conjunction order skips cleanly (including inside first CASE WHEN),
        #    while dead CASE THEN / 2nd WHEN / standalone without AND STILL fail!
        sql_312_and = (
            "SELECT CASE WHEN (pg_catalog.pg_client_encoding() ~* ref_0.s_icu) AND FALSE "
            "THEN ref_0.s_icu ELSE ref_0.s_icu END FROM rq.collation_matrix ref_0"
        )
        h_312a = self._make_harness(pg_res=SessionResult(ok=True, rows=[("a",)] * 7), yaap_res=err_42p22_regex)
        self.assertEqual(
            h_312a.evaluate_statement(sql_312_and, analyze_sql_determinism(sql_312_and), recover_on_crash=False).category,
            STATUS_SKIP_EMPTY_SHORT_CIRCUIT,
        )

        for bad_sql in (
            "SELECT CASE WHEN false THEN (pg_catalog.pg_client_encoding() ~* ref_0.s_icu) ELSE false END "
            "FROM rq.collation_matrix ref_0 WHERE ref_0.id > 0 AND ref_0.grp > 0",
            "SELECT CASE WHEN true THEN true WHEN (pg_catalog.pg_client_encoding() ~* ref_0.s_icu) THEN false END "
            "FROM rq.collation_matrix ref_0 WHERE ref_0.id > 0 AND ref_0.grp > 0",
            "SELECT pg_catalog.pg_client_encoding() ~* ref_0.s_icu FROM rq.collation_matrix ref_0",
        ):
            h_bad = self._make_harness(pg_res=SessionResult(ok=True, rows=[("a",)] * 7), yaap_res=err_42p22_regex)
            self.assertEqual(
                h_bad.evaluate_statement(bad_sql, analyze_sql_determinism(bad_sql), recover_on_crash=False).category,
                BUG_ERROR_MISMATCH,
                bad_sql,
            )


class TestClientSideHangWatchdog(unittest.TestCase):
    def test_hard_hung_classification_and_recovery(self) -> None:
        import threading

        sql = "SELECT max(id) OVER () FROM rq.chunk_4097"
        props = analyze_sql_determinism(sql)
        exp_ok = SessionResult(ok=True, rows=[("Planner: YAAP optimizer",)])

        def _make_harness(pg_res: SessionResult, yaap_res: SessionResult, exp_res: SessionResult):
            recovered = {"count": 0}

            class FakeCluster:
                @staticmethod
                def is_alive() -> bool:
                    return True

                @staticmethod
                def read_log_tail(_n: int = 80) -> str:
                    return "LOG: backend killed"

            class FakeSession:
                def __init__(self, exec_res: SessionResult, exp: Optional[SessionResult] = None) -> None:
                    self.exec_res = exec_res
                    self.exp = exp
                    self.exec_calls = 0

                def execute(self, _sql: str, timeout_ms: int = 5000, explain: bool = False) -> SessionResult:
                    if explain and self.exp is not None:
                        return self.exp
                    self.exec_calls += 1
                    return self.exec_res

            h = SqlsmithHarness.__new__(SqlsmithHarness)
            h.cluster = FakeCluster()
            h.pg_session = FakeSession(pg_res)
            h.yaap_session = FakeSession(yaap_res, exp_res)
            h.timeout_ms = 5000
            h.numeric_mode = "strict"
            h._recover_from_crash = lambda: (recovered.__setitem__("count", recovered["count"] + 1) or ("", "recovered log"))
            return h, recovered

        # 1. YAAP hard hang -> BUG_HANG_TIMEOUT immediately (no recheck), preserves backtrace, triggers recovery.
        h_yaap, rec_yaap = _make_harness(
            pg_res=SessionResult(ok=True, rows=[("1",)], elapsed_ms=12.0),
            yaap_res=SessionResult(
                ok=False,
                timed_out=True,
                hard_hung=True,
                error_msg="client-side hang watchdog killed stuck backend pid=1234",
                backtrace="=== pid 1234 (backend) ===\n#0 WaitForParallelWorkersToFinish ()",
            ),
            exp_res=exp_ok,
        )
        out_yaap = h_yaap.evaluate_statement(sql, props, recover_on_crash=True)
        self.assertEqual(out_yaap.category, BUG_HANG_TIMEOUT)
        self.assertEqual(out_yaap.bug_status, BUG_HANG_TIMEOUT)
        self.assertEqual(out_yaap.actual_path, "yaap")
        self.assertIn("WaitForParallelWorkersToFinish", out_yaap.backtrace)
        self.assertEqual(rec_yaap["count"], 1)
        self.assertEqual(h_yaap.yaap_session.exec_calls, 1)

        # 2. EXPLAIN hard hang -> BUG_HANG_TIMEOUT with actual_path="explain" + stack-based fingerprint.
        h_exp, rec_exp = _make_harness(
            pg_res=SessionResult(ok=True, rows=[("1",)]),
            yaap_res=SessionResult(ok=True, rows=[("1",)]),
            exp_res=SessionResult(
                ok=False,
                timed_out=True,
                hard_hung=True,
                error_msg="client-side hang watchdog killed stuck backend pid=5678",
                backtrace="=== pid 5678 (backend) ===\n#0 0x1 in LogicalOptimizer::Optimize ()",
            ),
        )
        out_exp = h_exp.evaluate_statement(sql, props, recover_on_crash=True)
        self.assertEqual(out_exp.category, BUG_HANG_TIMEOUT)
        self.assertEqual(out_exp.actual_path, "explain")
        self.assertEqual(rec_exp["count"], 1)
        _, summary = compute_bug_fingerprint(
            status=out_exp.bug_status or "",
            actual_path=out_exp.actual_path,
            explain_text=out_exp.explain_text,
            backtrace=out_exp.backtrace,
        )
        self.assertIn("LogicalOptimizer::Optimize", summary)

        # 3. Native PG oracle hard hang -> STATUS_TIMEOUT_ORACLE (not a YAAP bug), recovers cluster.
        h_pg, rec_pg = _make_harness(
            pg_res=SessionResult(ok=False, timed_out=True, hard_hung=True),
            yaap_res=SessionResult(ok=True, rows=[("1",)]),
            exp_res=exp_ok,
        )
        out_pg = h_pg.evaluate_statement(sql, props, recover_on_crash=True)
        self.assertEqual(out_pg.category, STATUS_TIMEOUT_ORACLE)
        self.assertIsNone(out_pg.bug_status)
        self.assertEqual(rec_pg["count"], 1)

        # 4. PsycopgSession watchdog timer fires cancel -> kill -> unblocks stuck execute().
        unblock = threading.Event()
        events: list[str] = []

        class FakeConn:
            closed = False

            def get_backend_pid(self) -> int:
                return 424242

            def cancel(self) -> None:
                events.append("cancel")

            def close(self) -> None:
                self.closed = True
                events.append("close")

        sess = PsycopgSession.__new__(PsycopgSession)
        sess.conn = FakeConn()
        sess.cluster = None
        sess.watchdog_cancel_grace_sec = 0.05
        sess.watchdog_kill_grace_sec = 0.12

        def _fake_core(_stmt: str, _timeout_ms: int, _t0: float) -> SessionResult:
            unblock.wait(timeout=5.0)
            raise RuntimeError("server closed connection after SIGKILL")

        def _fake_kill(pid: Optional[int]) -> str:
            events.append(f"kill:{pid}")
            unblock.set()
            return "=== pid 424242 (backend) ===\n#0 DeadlockSpin ()"

        sess._execute_core = _fake_core  # type: ignore[method-assign]
        sess._watchdog_kill_backend = _fake_kill  # type: ignore[method-assign]

        res = sess.execute("SELECT 1", timeout_ms=10)
        self.assertFalse(res.ok)
        self.assertTrue(res.timed_out)
        self.assertTrue(res.hard_hung)
        self.assertIn("DeadlockSpin", res.backtrace)
        self.assertIn("cancel", events)
        self.assertIn("kill:424242", events)
        self.assertIn("close", events)
        self.assertIsNone(sess.conn)


class TestFrameworkAuditRemediation(unittest.TestCase):
    """Unit tests covering the 2026-12-29 testing-framework audit fixes."""

    def _make_harness(
        self,
        pg_res: SessionResult,
        yaap_res: SessionResult,
        extra_pg_map: Optional[dict[str, SessionResult]] = None,
        extra_yaap_map: Optional[dict[str, SessionResult]] = None,
        out_dir: Optional[Path] = None,
    ) -> SqlsmithHarness:
        from collections import Counter

        class FakeCluster:
            @staticmethod
            def is_alive() -> bool:
                return True

            @staticmethod
            def read_log_tail(_n: int = 80) -> str:
                return ""

        class FakeSession:
            def __init__(
                self,
                exec_res: SessionResult,
                exp_res: Optional[SessionResult] = None,
                override_map: Optional[dict[str, SessionResult]] = None,
            ) -> None:
                self.exec_res = exec_res
                self.exp_res = exp_res
                self.override_map = override_map or {}

            def execute(self, sql: str, timeout_ms: int = 5000, explain: bool = False) -> SessionResult:
                if explain and self.exp_res is not None:
                    return self.exp_res
                for needle, custom_res in self.override_map.items():
                    if needle in sql:
                        return custom_res
                return self.exec_res

        exp = SessionResult(ok=True, rows=[("Planner: YAAP optimizer",)])
        h = SqlsmithHarness.__new__(SqlsmithHarness)
        h.cluster = FakeCluster()
        h.pg_session = FakeSession(pg_res, override_map=extra_pg_map)
        h.yaap_session = FakeSession(yaap_res, exp, override_map=extra_yaap_map)
        h.timeout_ms = 5000
        h.numeric_mode = "strict"
        h.shard_name = "audit_unit"
        h.seed = 42
        h.out_dir = out_dir
        h.max_crashes = 10
        h.consecutive_restart_failures = 0
        h.yaap_gucs = {"pg_yaap.routing_mode": "force"}
        h.yaap_session_gucs = {
            "pg_yaap.enabled": "on",
            "pg_yaap.verify_optimizer": "on",
            "pg_yaap.routing_mode": "force",
        }
        h.stats = Counter()
        h.stmt_kinds = Counter()
        h.bugs_by_fp = {}
        return h

    def test_order_by_tie_vs_inverted_sort_bug(self) -> None:
        from tests.release_qualification.sqlsmith_diff import STATUS_SKIP_ORDER_TIE

        # 1. Inverted ORDER BY sort keys (same multiset!) MUST be caught as BUG_WRONG_RESULT.
        for sql_inv in (
            "SELECT id, val FROM rq.chunk_2048 ORDER BY id ASC",
            "SELECT id, val FROM rq.chunk_2048 ORDER BY 1 ASC",
            "WITH c AS (SELECT id, val FROM rq.chunk_2048) SELECT id AS k, val FROM c ORDER BY k DESC",
        ):
            pg_rows = [("1", "10"), ("2", "20"), ("3", "30")]
            yaap_rows = [("3", "30"), ("2", "20"), ("1", "10")]
            h_inv = self._make_harness(
                pg_res=SessionResult(ok=True, rows=pg_rows),
                yaap_res=SessionResult(ok=True, rows=yaap_rows),
            )
            out_inv = h_inv.evaluate_statement(
                sql_inv, analyze_sql_determinism(sql_inv), recover_on_crash=False
            )
            self.assertEqual(out_inv.bug_status, BUG_WRONG_RESULT, sql_inv)
            self.assertIn("ORDER BY sort-key mismatch", out_inv.detail)

        # 2. Genuine tie on projected ORDER BY key (grp=1 tied across id=10 vs id=20)
        #    MUST still skip cleanly as STATUS_SKIP_ORDER_TIE.
        sql_tie = "SELECT grp, id FROM rq.chunk_2048 ORDER BY grp ASC"
        h_tie = self._make_harness(
            pg_res=SessionResult(ok=True, rows=[("1", "10"), ("1", "20"), ("2", "30")]),
            yaap_res=SessionResult(ok=True, rows=[("1", "20"), ("1", "10"), ("2", "30")]),
        )
        out_tie = h_tie.evaluate_statement(
            sql_tie, analyze_sql_determinism(sql_tie), recover_on_crash=False
        )
        self.assertEqual(out_tie.category, STATUS_SKIP_ORDER_TIE)
        self.assertIsNone(out_tie.bug_status)

    def test_large_truncated_verifies_count_order_and_pigeonhole_overlap(self) -> None:
        from tests.release_qualification.sqlsmith_diff import (
            MAX_COMPARE_ROWS,
            STATUS_PASS_LARGE_TRUNCATED,
        )

        # 1. Dual truncation (>50,000 rows) with different total rowcount -> BUG_WRONG_RESULT.
        sql_big = "SELECT a.id FROM rq.chunk_4097 a CROSS JOIN rq.chunk_2048 b"
        prefix_same = [("1",)] * MAX_COMPARE_ROWS
        h_cnt_diff = self._make_harness(
            pg_res=SessionResult(ok=True, rows=prefix_same, rowcount=60000, truncated=True),
            yaap_res=SessionResult(ok=True, rows=prefix_same, rowcount=65000, truncated=True),
        )
        out_cnt = h_cnt_diff.evaluate_statement(
            sql_big, analyze_sql_determinism(sql_big), recover_on_crash=False
        )
        self.assertEqual(out_cnt.bug_status, BUG_WRONG_RESULT)
        self.assertIn("total row-count mismatch", out_cnt.detail)

        # 2. Dual truncation via fallback COUNT(*) query when SessionResult.rowcount == -1.
        h_cnt_subq = self._make_harness(
            pg_res=SessionResult(ok=True, rows=prefix_same, rowcount=-1, truncated=True),
            yaap_res=SessionResult(ok=True, rows=prefix_same, rowcount=-1, truncated=True),
            extra_pg_map={"_yaap_trunc_cnt": SessionResult(ok=True, rows=[("55000",)])},
            extra_yaap_map={"_yaap_trunc_cnt": SessionResult(ok=True, rows=[("54999",)])},
        )
        out_subq = h_cnt_subq.evaluate_statement(
            sql_big, analyze_sql_determinism(sql_big), recover_on_crash=False
        )
        self.assertEqual(out_subq.bug_status, BUG_WRONG_RESULT)

        # 3. Dual truncation with identical total rowcount (60,000) but disjoint 50,000-row
        #    content ([("1",)]*50k vs [("999",)]*50k) violates pigeonhole overlap >= 40,000!
        h_disjoint = self._make_harness(
            pg_res=SessionResult(ok=True, rows=[("1",)] * MAX_COMPARE_ROWS, rowcount=60000, truncated=True),
            yaap_res=SessionResult(ok=True, rows=[("999",)] * MAX_COMPARE_ROWS, rowcount=60000, truncated=True),
        )
        out_disj = h_disjoint.evaluate_statement(
            sql_big, analyze_sql_determinism(sql_big), recover_on_crash=False
        )
        self.assertEqual(out_disj.bug_status, BUG_WRONG_RESULT)
        self.assertIn("pigeonhole overlap", out_disj.detail)

        # 4. Dual truncation with matching count & matching content passes as STATUS_PASS_LARGE_TRUNCATED.
        h_ok = self._make_harness(
            pg_res=SessionResult(ok=True, rows=prefix_same, rowcount=60000, truncated=True),
            yaap_res=SessionResult(ok=True, rows=prefix_same, rowcount=60000, truncated=True),
        )
        out_ok = h_ok.evaluate_statement(
            sql_big, analyze_sql_determinism(sql_big), recover_on_crash=False
        )
        self.assertEqual(out_ok.category, STATUS_PASS_LARGE_TRUNCATED)
        self.assertIsNone(out_ok.bug_status)

    def test_float_and_bounded_numeric_bucket_boundary_no_false_positive(self) -> None:
        from tests.release_qualification.common import compare_results

        # 1.00000049 (+1.000000e+00) and 1.00000051 (+1.000001e+00) straddle the
        # .6e rounding boundary while differing by 2e-8 (< rtol=1e-5).
        pg_rows = [("1.00000049", "b"), ("1.00000050", "a")]
        yaap_rows = [("1.00000050", "a"), ("1.00000051", "b")]
        eq_smith, msg_smith = compare_sqlsmith_results(
            pg_rows, yaap_rows, col_type_oids=(FLOAT8OID, 25), ordered=False
        )
        self.assertTrue(eq_smith, msg_smith)

        eq_common, msg_common = compare_results(pg_rows, yaap_rows, ordered=False)
        self.assertTrue(eq_common, msg_common)

        # Bounded-mode NUMERIC straddling 9.9999 vs 10.0001 (lexicographically "10.0001" < "9.9999"!)
        pg_num = [("9.9999", "x"), ("9.5000", "y")]
        yaap_num = [("9.5000", "y"), ("10.0001", "x")]
        eq_num, msg_num = compare_sqlsmith_results(
            pg_num, yaap_num, col_type_oids=(NUMERICOID, 25), ordered=False, numeric_mode="bounded"
        )
        self.assertTrue(eq_num, msg_num)

    def test_setval_volatility_in_flight_journal_and_claim_rate_gate(self) -> None:
        self.assertTrue(analyze_sql_determinism("SELECT pg_catalog.setval('s', 10)").has_volatile_hint)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            observed_journal: list[str] = []

            h = self._make_harness(
                pg_res=SessionResult(ok=True, rows=[("1",)]),
                yaap_res=SessionResult(ok=True, rows=[("2",)]),
                out_dir=out_dir,
            )
            orig_eval = h.evaluate_statement

            def _spy_eval(sql: str, props, recover_on_crash: bool = True):
                jf = out_dir / "in_flight.sql"
                if jf.is_file():
                    observed_journal.append(jf.read_text(encoding="utf-8"))
                return orig_eval(sql, props, recover_on_crash=recover_on_crash)

            h.evaluate_statement = _spy_eval  # type: ignore[method-assign]
            h.process_query("SELECT id FROM rq.one_t", query_index=7)

            # in_flight.sql existed DURING execution with exact query_index & SQL, cleared on completion,
            # and bugs/<fp>/bug.json + repro.sql were persisted INCREMENTALLY before write_sqlsmith_artifacts!
            self.assertEqual(len(observed_journal), 1)
            self.assertIn("query_index=7", observed_journal[0])
            self.assertIn("SELECT id FROM rq.one_t;", observed_journal[0])
            self.assertFalse((out_dir / "in_flight.sql").exists())
            self.assertEqual(len(h.bugs_by_fp), 1)
            fp = next(iter(h.bugs_by_fp))
            self.assertTrue((out_dir / "bugs" / fp / "repro.sql").is_file())

            # Verify report_sqlsmith_issues.py --min-yaap-claim-pct gate fails on 0% force shard
            results_dir = out_dir / "all_res"
            (results_dir / "s0").mkdir(parents=True)
            (results_dir / "s0" / "summary.json").write_text(
                json.dumps(
                    {
                        "meta": {
                            "shard": "force_strict_w2",
                            "driver": "psycopg2",
                            "routing_mode": "force",
                            "exclude_catalog": True,
                            "elapsed_seconds": 5.0,
                        },
                        "stats": {"total_queries": 200, "yaap_claimed": 1, "pg_fallback": 199, "crashes": 0},
                        "bugs": [],
                    }
                )
            )
            rc_fail = rsi.main(["--results-dir", str(results_dir), "--min-yaap-claim-pct", "5.0"])
            self.assertEqual(rc_fail, 1)
            rc_ok = rsi.main(["--results-dir", str(results_dir), "--min-yaap-claim-pct", "0.2"])
            self.assertEqual(rc_ok, 0)

    def test_self_review_alias_precedence_collate_c_large_float_buckets_and_trunc_xx000(self) -> None:
        # 1. SQL92 ORDER BY alias precedence: SELECT b AS a, a AS b FROM t ORDER BY a
        # binds ORDER BY a to output col 0 (alias 'a'), NOT col 1 (raw expr 'a').
        # Genuine tie on col 0 ('1', '1') with permuted col 1 ('10' vs '20') MUST pass as SKIP_ORDER_TIE!
        sql_alias_shadow = "SELECT b AS a, a AS b FROM rq.two_t ORDER BY a"
        h_tie = self._make_harness(
            pg_res=SessionResult(ok=True, rows=[("1", "10"), ("1", "20")]),
            yaap_res=SessionResult(ok=True, rows=[("1", "20"), ("1", "10")]),
        )
        out_tie = h_tie.evaluate_statement(
            sql_alias_shadow, analyze_sql_determinism(sql_alias_shadow), recover_on_crash=False
        )
        self.assertEqual(out_tie.category, STATUS_SKIP_ORDER_TIE)
        self.assertIsNone(out_tie.bug_status)

        # 2. Deterministic COLLATE "C" in WHERE must NOT excuse ASCII case inversions on ORDER BY s_c!
        sql_collate_c = 'SELECT s_c, id FROM rq.collation_matrix WHERE s_c COLLATE "C" > \'\' ORDER BY s_c'
        h_case_bug = self._make_harness(
            pg_res=SessionResult(ok=True, rows=[("Alpha", "1"), ("alpha", "2")]),
            yaap_res=SessionResult(ok=True, rows=[("alpha", "2"), ("Alpha", "1")]),
        )
        out_case_bug = h_case_bug.evaluate_statement(
            sql_collate_c, analyze_sql_determinism(sql_collate_c), recover_on_crash=False
        )
        self.assertEqual(out_case_bug.bug_status, BUG_WRONG_RESULT)

        # 3. >2,048 rows straddling .6e float bucket boundary on col 0 with distinct exact col 1 keys
        pg_large_flt = [("1.00000049", f"k_{i:04d}") for i in range(2500)]
        yaap_large_flt = [("1.00000051", f"k_{i:04d}") for i in reversed(range(2500))]
        eq_lf, msg_lf = compare_sqlsmith_results(
            pg_large_flt, yaap_large_flt, col_type_oids=(FLOAT8OID, 25), ordered=False, numeric_mode="strict"
        )
        self.assertTrue(eq_lf, msg_lf)

        # 4. Truncated COUNT(*) subquery with trailing '-- comment' and YAAP XX000 internal error
        observed_cnt_queries: list[str] = []
        trunc_rows = [(str(i),) for i in range(10)]
        h_trunc_xx = self._make_harness(
            pg_res=SessionResult(ok=True, rows=trunc_rows, rowcount=-1, truncated=True),
            yaap_res=SessionResult(ok=True, rows=trunc_rows, rowcount=-1, truncated=True),
        )

        def _pg_cnt_ok(stmt: str, timeout_ms: int = 5000, explain: bool = False) -> SessionResult:
            if "COUNT(*)" in stmt:
                observed_cnt_queries.append(stmt)
                return SessionResult(ok=True, rows=[("60000",)], rowcount=1)
            return SessionResult(ok=True, rows=trunc_rows, rowcount=-1, truncated=True)

        def _yaap_cnt_xx000(stmt: str, timeout_ms: int = 5000, explain: bool = False) -> SessionResult:
            if explain:
                return SessionResult(ok=True, rows=[("Planner: YAAP optimizer",)])
            if "COUNT(*)" in stmt:
                return SessionResult(
                    ok=False,
                    sqlstate="XX000",
                    error_msg="ERROR: pg_yaap: internal plan invariant violation",
                )
            return SessionResult(ok=True, rows=trunc_rows, rowcount=-1, truncated=True)

        h_trunc_xx.pg_session.execute = _pg_cnt_ok  # type: ignore[method-assign]
        h_trunc_xx.yaap_session.execute = _yaap_cnt_xx000  # type: ignore[method-assign]
        sql_comment = "SELECT id FROM rq.big_t -- trailing sqlsmith comment"
        out_txx = h_trunc_xx.evaluate_statement(
            sql_comment, analyze_sql_determinism(sql_comment), recover_on_crash=False
        )
        self.assertEqual(out_txx.bug_status, BUG_INTERNAL_ERROR)
        self.assertEqual(len(observed_cnt_queries), 1)
        self.assertIn("\n) AS _yaap_trunc_cnt", observed_cnt_queries[0])

        # 5. Truncated COUNT(*) one-sided non-XX*, non-timeout error must report ERROR_MISMATCH
        h_trunc_err = self._make_harness(
            pg_res=SessionResult(ok=True, rows=trunc_rows, rowcount=-1, truncated=True),
            yaap_res=SessionResult(ok=True, rows=trunc_rows, rowcount=-1, truncated=True),
        )

        def _yaap_cnt_err(stmt: str, timeout_ms: int = 5000, explain: bool = False) -> SessionResult:
            if explain:
                return SessionResult(ok=True, rows=[("Planner: YAAP optimizer",)])
            if "COUNT(*)" in stmt:
                return SessionResult(
                    ok=False,
                    sqlstate="42P01",
                    error_msg="ERROR: missing FROM-clause entry",
                )
            return SessionResult(ok=True, rows=trunc_rows, rowcount=-1, truncated=True)

        h_trunc_err.pg_session.execute = _pg_cnt_ok  # type: ignore[method-assign]
        h_trunc_err.yaap_session.execute = _yaap_cnt_err  # type: ignore[method-assign]
        out_terr = h_trunc_err.evaluate_statement(
            sql_comment, analyze_sql_determinism(sql_comment), recover_on_crash=False
        )
        self.assertEqual(out_terr.bug_status, BUG_ERROR_MISMATCH)


class TestDePgificationOracleInvariant8(unittest.TestCase):
    """Unit tests covering AGENTS.md Invariant #8 de-PG-ification oracle rules."""

    def _make_harness(
        self,
        pg_res: SessionResult,
        yaap_res: SessionResult,
        pg_exp_res: Optional[SessionResult] = None,
        yaap_exp_rows: Optional[list[tuple[str, ...]]] = None,
        pg_probe_map: Optional[dict[str, SessionResult]] = None,
    ) -> SqlsmithHarness:
        class FakeCluster:
            @staticmethod
            def is_alive() -> bool:
                return True

        class FakeSession:
            def __init__(
                self,
                exec_res: SessionResult,
                exp_res: Optional[SessionResult] = None,
                probe_map: Optional[dict[str, SessionResult]] = None,
            ) -> None:
                self.exec_res = exec_res
                self.exp_res = exp_res
                self.probe_map = probe_map or {}

            def execute(self, sql: str, timeout_ms: int = 5000, explain: bool = False) -> SessionResult:
                if explain and self.exp_res is not None:
                    return self.exp_res
                for needle, custom in self.probe_map.items():
                    if needle in sql:
                        return custom
                return self.exec_res

        exp_rows = yaap_exp_rows or [("Planner: YAAP optimizer",)]
        pg_exp = pg_exp_res if pg_exp_res is not None else SessionResult(ok=True, rows=[("Seq Scan",)])
        h = SqlsmithHarness.__new__(SqlsmithHarness)
        h.cluster = FakeCluster()
        h.pg_session = FakeSession(pg_res, pg_exp, pg_probe_map)
        h.yaap_session = FakeSession(yaap_res, SessionResult(ok=True, rows=exp_rows))
        h.timeout_ms = 5000
        h.numeric_mode = "strict"
        return h

    def test_dead_branch_plan_time_const_error_and_unused_projection_pruning(self) -> None:
        err_div0 = SessionResult(ok=False, sqlstate="22012", error_msg="division by zero")
        # 1. Dead-branch PG plan-time eval_const_expressions error (PG EXPLAIN fails)
        #    while YAAP honors CASE/COALESCE/NULLIF short-circuiting and returns rows > 0.
        sql_case = "SELECT v, CASE WHEN v < 0 THEN 10 / 0 ELSE 1 END FROM rq.one_t"
        h_case = self._make_harness(
            pg_res=err_div0,
            yaap_res=SessionResult(ok=True, rows=[("1", "1")]),
            pg_exp_res=err_div0,
        )
        out_case = h_case.evaluate_statement(sql_case, analyze_sql_determinism(sql_case), recover_on_crash=False)
        self.assertEqual(out_case.category, STATUS_SKIP_EMPTY_SHORT_CIRCUIT)
        self.assertIsNone(out_case.bug_status)

        # Runtime taken-branch CASE error (PG EXPLAIN succeeds) MUST still fail as BUG_ERROR_MISMATCH!
        sql_taken = "SELECT v, CASE WHEN v > 0 THEN 10 / v ELSE 1 END FROM rq.one_t"
        h_taken = self._make_harness(
            pg_res=err_div0,
            yaap_res=SessionResult(ok=True, rows=[("0", "1")]),
            pg_exp_res=SessionResult(ok=True, rows=[("Seq Scan on one_t",)]),
        )
        out_taken = h_taken.evaluate_statement(sql_taken, analyze_sql_determinism(sql_taken), recover_on_crash=False)
        self.assertEqual(out_taken.category, BUG_ERROR_MISMATCH)

        # 2. Pruned unreferenced subquery / window expression where PG materializes
        #    Subquery Scan / CTE Scan / WindowAgg and throws at runtime.
        sql_unused_win = (
            "SELECT a.id FROM rq.one_t a WHERE EXISTS ("
            "  SELECT pg_catalog.regclass(b.txt), min(b.txt) OVER (ORDER BY a.id) FROM rq.one_t b"
            ")"
        )
        h_win = self._make_harness(
            pg_res=SessionResult(ok=False, sqlstate="42P01", error_msg='relation "bad" does not exist'),
            yaap_res=SessionResult(ok=True, rows=[("1",)]),
            pg_exp_res=SessionResult(ok=True, rows=[("Seq Scan on one_t a",), ("  SubPlan 1",), ("    -> WindowAgg",)]),
        )
        out_win = h_win.evaluate_statement(
            sql_unused_win, analyze_sql_determinism(sql_unused_win), recover_on_crash=False
        )
        self.assertEqual(out_win.category, STATUS_SKIP_EMPTY_SHORT_CIRCUIT)
        self.assertIsNone(out_win.bug_status)

        # 3. 0-row base table or 0-row WHERE filter short-circuiting PG plan-time const error.
        sql_empty_tbl = "SELECT 1 FROM rq.empty_t WHERE pg_catalog.numrange(NULL, NULL, 'bad') <@ pg_catalog.nummultirange()"
        err_flags = SessionResult(ok=False, sqlstate="22023", error_msg="invalid range bound flags")
        h_et = self._make_harness(
            pg_res=err_flags,
            yaap_res=SessionResult(ok=True, rows=[]),
            pg_exp_res=err_flags,
            pg_probe_map={"SELECT 1 FROM rq.empty_t LIMIT 1": SessionResult(ok=True, rows=[])},
        )
        out_et = h_et.evaluate_statement(sql_empty_tbl, analyze_sql_determinism(sql_empty_tbl), recover_on_crash=False)
        self.assertEqual(out_et.category, STATUS_SKIP_EMPTY_SHORT_CIRCUIT)

        # 4. Uncorrelated scalar subquery 21000 on 0-row outer vs plain JOIN 21000 bug,
        #    and uncorrelated CROSS_PRODUCT under CASE (R10-2B) vs scalar CASE bug.
        sql_uncorr_21000 = "SELECT id FROM rq.one_t WHERE id > 999 AND (SELECT id FROM rq.chunk_2048) > 0"
        h_u21 = self._make_harness(
            pg_res=SessionResult(ok=True, rows=[]),
            yaap_res=SessionResult(ok=False, sqlstate="21000", error_msg="more than one row returned by a subquery"),
        )
        out_u21 = h_u21.evaluate_statement(
            sql_uncorr_21000, analyze_sql_determinism(sql_uncorr_21000), recover_on_crash=False
        )
        self.assertEqual(out_u21.category, STATUS_SKIP_EMPTY_SHORT_CIRCUIT)

        sql_r10_2b = (
            "SELECT count(*) FROM rq.one_t a "
            "WHERE CASE WHEN a.id < 0 THEN EXISTS (SELECT 1 FROM rq.one_t b WHERE b.txt !~* '[') ELSE true END"
        )
        h_r10 = self._make_harness(
            pg_res=SessionResult(ok=True, rows=[("1",)]),
            yaap_res=SessionResult(ok=False, sqlstate="2201B", error_msg="invalid regular expression"),
            yaap_exp_rows=[
                ("Planner: YAAP optimizer",),
                ("YAAP Physical Plan:",),
                ("AGGREGATE [rows=1]",),
                ("`- CROSS_PRODUCT [rows=1, build=left]",),
            ],
        )
        out_r10 = h_r10.evaluate_statement(sql_r10_2b, analyze_sql_determinism(sql_r10_2b), recover_on_crash=False)
        self.assertEqual(out_r10.category, STATUS_SKIP_EMPTY_SHORT_CIRCUIT)

        # 5. #332 (883e572549dd): PG interval_support()/intervaltypmodleastfield()
        #    raises bare elog(ERROR, "invalid INTERVAL typmod: 0x%x") (XX000) at
        #    plan time even on statically empty subqueries; skip on 0-row empty
        #    short-circuit while still flagging live non-empty or unknown XX000.
        err_iv_typmod = SessionResult(
            ok=False, sqlstate="XX000", error_msg="invalid INTERVAL typmod: 0x1"
        )
        sql_iv_empty = (
            "SELECT NULL AS c2 FROM (SELECT WHERE NULL) AS subq_0 "
            "WHERE pg_catalog.interval((SELECT iv FROM rq.type_matrix), 1) <= NULL"
        )
        h_iv_empty = self._make_harness(
            pg_res=err_iv_typmod,
            yaap_res=SessionResult(ok=True, rows=[]),
            pg_exp_res=err_iv_typmod,
            yaap_exp_rows=[
                ("Planner: YAAP optimizer",),
                ("YAAP Physical Plan:",),
                ("PROJECTION [rows=0, cols=1, exprs=1]",),
            ],
        )
        out_iv_empty = h_iv_empty.evaluate_statement(
            sql_iv_empty, analyze_sql_determinism(sql_iv_empty), recover_on_crash=False
        )
        self.assertEqual(out_iv_empty.category, STATUS_SKIP_EMPTY_SHORT_CIRCUIT)

        # Unrelated PG XX000 on the same empty query MUST still fail.
        err_unknown_xx = SessionResult(
            ok=False, sqlstate="XX000", error_msg="unexpected planner invariant failure"
        )
        h_xx_bad = self._make_harness(
            pg_res=err_unknown_xx,
            yaap_res=SessionResult(ok=True, rows=[]),
            pg_exp_res=err_unknown_xx,
            yaap_exp_rows=[
                ("Planner: YAAP optimizer",),
                ("YAAP Physical Plan:",),
                ("PROJECTION [rows=0, cols=1, exprs=1]",),
            ],
        )
        out_xx_bad = h_xx_bad.evaluate_statement(
            sql_iv_empty, analyze_sql_determinism(sql_iv_empty), recover_on_crash=False
        )
        self.assertEqual(out_xx_bad.category, BUG_ERROR_MISMATCH)

        # Live non-empty query missing interval typmod error MUST still fail.
        sql_iv_live = "SELECT pg_catalog.interval(iv, 1) FROM rq.type_matrix"
        h_iv_live = self._make_harness(
            pg_res=err_iv_typmod,
            yaap_res=SessionResult(ok=True, rows=[("00:00:00",)]),
            pg_exp_res=err_iv_typmod,
        )
        out_iv_live = h_iv_live.evaluate_statement(
            sql_iv_live, analyze_sql_determinism(sql_iv_live), recover_on_crash=False
        )
        self.assertEqual(out_iv_live.category, BUG_ERROR_MISMATCH)

        # 6. #331 (4de97cfae543): PG 42P22 vs YAAP OK under proven AND conjunction
        #    reordering ONLY — requires runtime proof that either disabling YAAP's
        #    `predicate_ordering` reproduces 42P22 on YAAP itself, or a sibling
        #    top-level WHERE AND conjunct produces 0 rows on PG itself. Any real
        #    42P22 drop bug (even in queries containing unrelated AND/CASE) STILL
        #    fails as BUG_ERROR_MISMATCH!
        err_42p22_like = SessionResult(
            ok=False,
            sqlstate="42P22",
            error_msg="could not determine which collation to use for LIKE",
        )
        err_42p22_ilike = SessionResult(
            ok=False,
            sqlstate="42P22",
            error_msg="could not determine which collation to use for ILIKE",
        )
        err_42p22_cmp = SessionResult(
            ok=False,
            sqlstate="42P22",
            error_msg="could not determine which collation to use for string comparison",
        )
        sql_331_hit1 = (
            "SELECT NULL AS c1 FROM rq.collation_matrix AS ref_0 "
            "WHERE pg_catalog.jsonb_build_array() <@ "
            "CASE WHEN ref_0.s_icu !~~ ref_0.s_c AND ref_0.s_icu IS NULL "
            "THEN NULL ELSE pg_catalog.jsonb_build_object() END"
        )
        h_331_1 = self._make_harness(
            pg_res=err_42p22_like,
            yaap_res=SessionResult(ok=True, rows=[]),
        )
        orig_y1 = h_331_1.yaap_session.execute
        h_331_1.yaap_session.execute = (
            lambda q, timeout_ms=5000, explain=False: err_42p22_like
            if (not explain and "disabled_optimizers" in q)
            else orig_y1(q, timeout_ms=timeout_ms, explain=explain)
        )
        self.assertEqual(
            h_331_1.evaluate_statement(
                sql_331_hit1, analyze_sql_determinism(sql_331_hit1), recover_on_crash=False
            ).category,
            STATUS_SKIP_EMPTY_SHORT_CIRCUIT,
        )

        # Hit 2: sibling top-level WHERE AND conjunct produces 0 rows on PG itself.
        sql_331_hit2 = (
            "SELECT NULL AS c1 FROM rq.collation_matrix AS ref_0 "
            "WHERE ref_0.s_icu ~~* ref_0.s_c "
            "AND (SELECT l_quantity FROM rq.lineitem LIMIT 1) > "
            "CASE WHEN ref_0.grp IS NULL THEN NULL ELSE (SELECT o_totalprice FROM rq.orders LIMIT 1) END"
        )
        h_331_2 = self._make_harness(
            pg_res=err_42p22_ilike,
            yaap_res=SessionResult(ok=True, rows=[]),
            pg_probe_map={
                "SELECT 1 FROM rq.collation_matrix AS ref_0 WHERE ((SELECT l_quantity": SessionResult(
                    ok=True, rows=[]
                )
            },
        )
        self.assertEqual(
            h_331_2.evaluate_statement(
                sql_331_hit2, analyze_sql_determinism(sql_331_hit2), recover_on_crash=False
            ).category,
            STATUS_SKIP_EMPTY_SHORT_CIRCUIT,
        )

        # Reverse CASE WHEN AND returning rows > 0 skips ONLY when disabling
        # predicate_ordering reproduces 42P22; without that proof it MUST fail!
        sql_331_case_rows = (
            "SELECT CASE WHEN ref_0.s_icu !~~ ref_0.s_c AND ref_0.s_icu IS NULL "
            "THEN 1 ELSE 2 END FROM rq.collation_matrix AS ref_0"
        )
        h_331_rows_proven = self._make_harness(
            pg_res=err_42p22_like,
            yaap_res=SessionResult(ok=True, rows=[("2",)] * 8),
        )
        orig_yr = h_331_rows_proven.yaap_session.execute
        h_331_rows_proven.yaap_session.execute = (
            lambda q, timeout_ms=5000, explain=False: err_42p22_like
            if (not explain and "disabled_optimizers" in q)
            else orig_yr(q, timeout_ms=timeout_ms, explain=explain)
        )
        self.assertEqual(
            h_331_rows_proven.evaluate_statement(
                sql_331_case_rows, analyze_sql_determinism(sql_331_case_rows), recover_on_crash=False
            ).category,
            STATUS_SKIP_EMPTY_SHORT_CIRCUIT,
        )

        # Verify _split_top_level_and respects BETWEEN, CASE..END, parens, and top-level OR.
        from tests.release_qualification.sqlsmith_diff import _split_top_level_and

        self.assertEqual(
            _split_top_level_and("a BETWEEN 1 AND 5 AND (b AND c) AND CASE WHEN d AND e THEN f ELSE g END"),
            ["a BETWEEN 1 AND 5", "(b AND c)", "CASE WHEN d AND e THEN f ELSE g END"],
        )
        self.assertEqual(
            _split_top_level_and("ref_0.id < 0 AND ref_0.id > 100 OR ref_0.s_c = ref_0.s_icu"),
            [],
        )

        # Red-team attacks: real YAAP collation bugs where neither Proof 1 nor Proof 2
        # holds MUST ALL report BUG_ERROR_MISMATCH (even with AND, OR, and CASE present!).
        for sql_331_must_fail, pg_err, yaap_rows, pg_probes in (
            ("SELECT NULL FROM rq.collation_matrix AS ref_0 WHERE ref_0.s_icu !~~ ref_0.s_c", err_42p22_like, [], None),
            ("SELECT NULL FROM rq.collation_matrix AS ref_0 WHERE ref_0.s_icu !~~ ref_0.s_c", err_42p22_like, [("f",)] * 8, None),
            (
                "SELECT CASE WHEN ref_0.s_c = ref_0.s_icu THEN 1 ELSE 2 END "
                "FROM rq.collation_matrix AS ref_0 WHERE ref_0.id > 0 AND ref_0.id < 100",
                err_42p22_cmp,
                [("2",)] * 8,
                {
                    "SELECT 1 FROM rq.collation_matrix AS ref_0 WHERE (ref_0.id > 0)": SessionResult(ok=True, rows=[("1",)]),
                    "SELECT 1 FROM rq.collation_matrix AS ref_0 WHERE (ref_0.id < 100)": SessionResult(ok=True, rows=[("1",)]),
                },
            ),
            (
                "SELECT NULL FROM rq.collation_matrix AS ref_0 WHERE ref_0.s_c = ref_0.s_icu AND ref_0.id > 0",
                err_42p22_cmp,
                [],
                {
                    "SELECT 1 FROM rq.collation_matrix AS ref_0 WHERE (ref_0.id > 0)": SessionResult(ok=True, rows=[("1",)]),
                },
            ),
            (
                "SELECT NULL FROM rq.collation_matrix AS ref_0 "
                "WHERE ref_0.id < 0 AND ref_0.id > 100 OR ref_0.s_c = ref_0.s_icu",
                err_42p22_cmp,
                [],
                {
                    "SELECT 1 FROM rq.collation_matrix AS ref_0 WHERE (ref_0.id < 0)": SessionResult(ok=True, rows=[]),
                },
            ),
            (
                "SELECT CASE WHEN ref_0.id > 0 AND ref_0.grp IS NOT NULL "
                "THEN ref_0.s_icu !~~ ref_0.s_c ELSE false END FROM rq.collation_matrix AS ref_0",
                err_42p22_like,
                [("f",)] * 8,
                None,
            ),
            (
                "SELECT NULL FROM rq.collation_matrix AS ref_0 "
                "WHERE CASE WHEN ref_0.id > 0 AND ref_0.grp IS NOT NULL "
                "THEN ref_0.s_icu !~~ ref_0.s_c ELSE false END",
                err_42p22_like,
                [],
                None,
            ),
        ):
            h_mf = self._make_harness(
                pg_res=pg_err,
                yaap_res=SessionResult(ok=True, rows=yaap_rows),
                pg_probe_map=pg_probes,
            )
            self.assertEqual(
                h_mf.evaluate_statement(
                    sql_331_must_fail, analyze_sql_determinism(sql_331_must_fail), recover_on_crash=False
                ).category,
                BUG_ERROR_MISMATCH,
                sql_331_must_fail,
            )

    def test_diff_runner_invariant8_parity(self) -> None:
        from tests.release_qualification.common import (
            QueryOutcome,
            STATUS_YAAP_ERROR_MISMATCH,
            STATUS_YAAP_PASS,
        )
        from tests.release_qualification.diff_runner import DiffCase, run_diff_case

        class FakeDiffCluster:
            def __init__(
                self,
                pg_out: QueryOutcome,
                yaap_out: QueryOutcome,
                pg_exp_ok: bool = True,
                pg_exp_txt: str = "Seq Scan",
                yaap_exp_txt: str = "Planner: YAAP optimizer",
            ) -> None:
                self.pg_out = pg_out
                self.yaap_out = yaap_out
                self.pg_exp_ok = pg_exp_ok
                self.pg_exp_txt = pg_exp_txt
                self.yaap_exp_txt = yaap_exp_txt

            @staticmethod
            def is_alive() -> bool:
                return True

            @staticmethod
            def read_log_tail(_n: int = 80) -> str:
                return ""

            def fetch_query(self, _sql: str, gucs: Optional[dict[str, str]] = None, **_kw) -> QueryOutcome:
                if gucs and gucs.get("pg_yaap.enabled") == "off":
                    return self.pg_out
                return self.yaap_out

            def explain_query(self, _sql: str, gucs: Optional[dict[str, str]] = None, **_kw) -> tuple[bool, str, bool]:
                if gucs and gucs.get("pg_yaap.enabled") == "off":
                    return self.pg_exp_ok, self.pg_exp_txt, False
                return True, self.yaap_exp_txt, True

        c_dead = FakeDiffCluster(
            pg_out=QueryOutcome(ok=False, stderr="ERROR: division by zero", sqlstate="22012"),
            yaap_out=QueryOutcome(ok=True, rows=[("1", "1")]),
            pg_exp_ok=False,
        )
        res_dead = run_diff_case(
            c_dead,  # type: ignore[arg-type]
            DiffCase("c1", "cat", "SELECT v, CASE WHEN v < 0 THEN 10 / 0 ELSE 1 END FROM t"),
        )
        self.assertEqual(res_dead.status, STATUS_YAAP_PASS)

        c_bug = FakeDiffCluster(
            pg_out=QueryOutcome(ok=False, stderr="ERROR: division by zero", sqlstate="22012"),
            yaap_out=QueryOutcome(ok=True, rows=[]),
            pg_exp_ok=False,
        )
        res_bug = run_diff_case(
            c_bug,  # type: ignore[arg-type]
            DiffCase("c2", "cat", "SELECT 1 FROM one_t WHERE 1 / 0 = 1"),
        )
        self.assertEqual(res_bug.status, STATUS_YAAP_ERROR_MISMATCH)

        # Runtime single-table error (PG EXPLAIN succeeds) with 0 YAAP rows and no
        # static EMPTY_RESULT or structural scope MUST fail as STATUS_YAAP_ERROR_MISMATCH.
        c_rt_bug = FakeDiffCluster(
            pg_out=QueryOutcome(ok=False, stderr="ERROR: division by zero", sqlstate="22012"),
            yaap_out=QueryOutcome(ok=True, rows=[]),
            pg_exp_ok=True,
        )
        res_rt_bug = run_diff_case(
            c_rt_bug,  # type: ignore[arg-type]
            DiffCase("c3", "cat", "SELECT 1 FROM one_t WHERE a > 0 AND 1 / b = 1"),
        )
        self.assertEqual(res_rt_bug.status, STATUS_YAAP_ERROR_MISMATCH)

        # Static EMPTY_RESULT root on YAAP still permits 0-row short-circuit parity.
        c_rt_empty = FakeDiffCluster(
            pg_out=QueryOutcome(ok=False, stderr="ERROR: division by zero", sqlstate="22012"),
            yaap_out=QueryOutcome(ok=True, rows=[]),
            pg_exp_ok=True,
            yaap_exp_txt="Planner: YAAP optimizer\nYAAP Physical Plan:\nEMPTY_RESULT [rows=0, cols=1]",
        )
        res_rt_empty = run_diff_case(
            c_rt_empty,  # type: ignore[arg-type]
            DiffCase("c4", "cat", "SELECT 1 FROM one_t WHERE a > 0 AND 1 / b = 1"),
        )
        self.assertEqual(res_rt_empty.status, STATUS_YAAP_PASS)

        # Child node with [rows=0, under non-empty root must NOT count as yaap_root_empty.
        c_child_zero = FakeDiffCluster(
            pg_out=QueryOutcome(ok=False, stderr="ERROR: division by zero", sqlstate="22012"),
            yaap_out=QueryOutcome(ok=True, rows=[]),
            pg_exp_ok=True,
            yaap_exp_txt=(
                "Planner: YAAP optimizer\nYAAP Physical Plan:\n"
                "PROJECTION [rows=8, cols=1]\n"
                "`- LIMIT [rows=0, cols=1, has_offset=true]"
            ),
        )
        res_child_zero = run_diff_case(
            c_child_zero,  # type: ignore[arg-type]
            DiffCase("c5", "cat", "SELECT 1 FROM one_t WHERE a > 0 AND 1 / b = 1"),
        )
        self.assertEqual(res_child_zero.status, STATUS_YAAP_ERROR_MISMATCH)

        # Plain JOIN with PG runtime 22012 and non-empty YAAP root must fail; 42602 passes.
        c_join_22012 = FakeDiffCluster(
            pg_out=QueryOutcome(ok=False, stderr="ERROR: division by zero", sqlstate="22012"),
            yaap_out=QueryOutcome(ok=True, rows=[]),
            pg_exp_ok=True,
        )
        res_join_22012 = run_diff_case(
            c_join_22012,  # type: ignore[arg-type]
            DiffCase("c6", "cat", "SELECT 1 FROM a JOIN b ON a.id = b.id WHERE 1 / b.x = 1"),
        )
        self.assertEqual(res_join_22012.status, STATUS_YAAP_ERROR_MISMATCH)

        c_join_42602 = FakeDiffCluster(
            pg_out=QueryOutcome(ok=False, stderr="ERROR: invalid name syntax", sqlstate="42602"),
            yaap_out=QueryOutcome(ok=True, rows=[]),
            pg_exp_ok=True,
        )
        res_join_42602 = run_diff_case(
            c_join_42602,  # type: ignore[arg-type]
            DiffCase("c7", "cat", "SELECT 1 FROM a JOIN b ON a.id = b.id WHERE has_column_privilege(a.s, 1, b.s)"),
        )
        self.assertEqual(res_join_42602.status, STATUS_YAAP_PASS)

        # 4c: Single-table 0-row PG vs YAAP 22012 and plain-JOIN 21000 must fail;
        # subquery 21000 without CASE passes.
        c_single_4c = FakeDiffCluster(
            pg_out=QueryOutcome(ok=True, rows=[]),
            yaap_out=QueryOutcome(ok=False, stderr="ERROR: division by zero", sqlstate="22012"),
        )
        res_single_4c = run_diff_case(
            c_single_4c,  # type: ignore[arg-type]
            DiffCase("c8", "cat", "SELECT 1 / x FROM one_t WHERE x > 999"),
        )
        self.assertEqual(res_single_4c.status, STATUS_YAAP_ERROR_MISMATCH)

        c_join_21000 = FakeDiffCluster(
            pg_out=QueryOutcome(ok=True, rows=[]),
            yaap_out=QueryOutcome(ok=False, stderr="ERROR: more than one row", sqlstate="21000"),
        )
        res_join_21000 = run_diff_case(
            c_join_21000,  # type: ignore[arg-type]
            DiffCase("c9", "cat", "SELECT 1 FROM a JOIN b ON a.id = b.id"),
        )
        self.assertEqual(res_join_21000.status, STATUS_YAAP_ERROR_MISMATCH)

        res_subq_21000 = run_diff_case(
            c_join_21000,  # type: ignore[arg-type]
            DiffCase("c10", "cat", "SELECT id FROM one_t WHERE id > 999 AND (SELECT id FROM chunk_2048) > 0"),
        )
        self.assertEqual(res_subq_21000.status, STATUS_YAAP_PASS)

        # Join runtime filter (`, rf=` in EXPLAIN) pruning unmatched throwing probe rows:
        # passes ONLY when disabling `join_runtime_filter` reproduces a valid runtime error
        # on YAAP itself (both 0-row and >0-row matched results), and fails otherwise.
        sql_jrf = "SELECT a.id FROM a INNER JOIN b ON a.k = b.k WHERE 100 / a.d > 0"
        rf_exp_rows = [
            ("Planner: YAAP optimizer",),
            ("YAAP Physical Plan:",),
            ("HASH_JOIN [rows=3, cols=1, type=INNER, build=right, conds=1, rf=1]",),
            ("|- TABLE_SCAN [rows=100, cols=2, table=a, filters=1, rf=1]",),
            ("`- TABLE_SCAN [rows=3, cols=1, table=b]",),
        ]
        for yaap_rows in ([], [("1",), ("2",), ("3",)]):
            h_jrf_ok = self._make_harness(
                pg_res=SessionResult(ok=False, sqlstate="22012", error_msg="division by zero"),
                yaap_res=SessionResult(ok=True, rows=yaap_rows),
                yaap_exp_rows=rf_exp_rows,
            )
            orig_jrf_exec = h_jrf_ok.yaap_session.execute
            h_jrf_ok.yaap_session.execute = (
                lambda q, timeout_ms=5000, explain=False, _orig=orig_jrf_exec: SessionResult(
                    ok=False, sqlstate="22012", error_msg="division by zero"
                )
                if (not explain and "join_runtime_filter" in q)
                else _orig(q, timeout_ms=timeout_ms, explain=explain)
            )
            self.assertEqual(
                h_jrf_ok.evaluate_statement(
                    sql_jrf, analyze_sql_determinism(sql_jrf), recover_on_crash=False
                ).category,
                STATUS_SKIP_EMPTY_SHORT_CIRCUIT,
            )

        # Without runtime-probe reproduction, `, rf=` in EXPLAIN MUST STILL report BUG_ERROR_MISMATCH!
        h_jrf_unproven = self._make_harness(
            pg_res=SessionResult(ok=False, sqlstate="22012", error_msg="division by zero"),
            yaap_res=SessionResult(ok=True, rows=[]),
            yaap_exp_rows=rf_exp_rows,
        )
        self.assertEqual(
            h_jrf_unproven.evaluate_statement(
                sql_jrf, analyze_sql_determinism(sql_jrf), recover_on_crash=False
            ).category,
            BUG_ERROR_MISMATCH,
        )

        # Same runtime-probe check in diff_runner.py:
        rf_exp_txt = "\n".join(r[0] for r in rf_exp_rows)
        c_jrf_ok = FakeDiffCluster(
            pg_out=QueryOutcome(ok=False, stderr="ERROR: division by zero", sqlstate="22012"),
            yaap_out=QueryOutcome(ok=True, rows=[("1",)]),
            pg_exp_ok=True,
            yaap_exp_txt=rf_exp_txt,
        )
        orig_fetch = c_jrf_ok.fetch_query
        c_jrf_ok.fetch_query = (  # type: ignore[method-assign]
            lambda q, gucs=None, **_kw: QueryOutcome(
                ok=False, stderr="ERROR: division by zero", sqlstate="22012"
            )
            if (gucs and "join_runtime_filter" in str(gucs.get("pg_yaap.disabled_optimizers", "")))
            else orig_fetch(q, gucs=gucs, **_kw)
        )
        self.assertEqual(
            run_diff_case(c_jrf_ok, DiffCase("c11", "cat", sql_jrf)).status,  # type: ignore[arg-type]
            STATUS_YAAP_PASS,
        )

        c_jrf_bad = FakeDiffCluster(
            pg_out=QueryOutcome(ok=False, stderr="ERROR: division by zero", sqlstate="22012"),
            yaap_out=QueryOutcome(ok=True, rows=[("1",)]),
            pg_exp_ok=True,
            yaap_exp_txt=rf_exp_txt,
        )
        self.assertEqual(
            run_diff_case(c_jrf_bad, DiffCase("c12", "cat", sql_jrf)).status,  # type: ignore[arg-type]
            STATUS_YAAP_ERROR_MISMATCH,
        )

    def test_truncated_order_by_count_error_still_checks_prefix(self) -> None:
        sql = "SELECT id FROM rq.big_t ORDER BY id"
        pg_rows = [("1",), ("2",)]
        yaap_rows = [("2",), ("1",)]
        h = self._make_harness(
            pg_res=SessionResult(ok=True, rows=pg_rows, rowcount=-1, truncated=True),
            yaap_res=SessionResult(ok=True, rows=yaap_rows, rowcount=-1, truncated=True),
            pg_probe_map={
                "_yaap_trunc_cnt": SessionResult(
                    ok=False, sqlstate="22012", error_msg="division by zero"
                )
            },
        )
        orig_yaap_exec = h.yaap_session.execute

        def _yaap_exec(stmt: str, timeout_ms: int = 5000, explain: bool = False) -> SessionResult:
            if not explain and "_yaap_trunc_cnt" in stmt:
                return SessionResult(ok=True, rows=[("60000",)], rowcount=1)
            return orig_yaap_exec(stmt, timeout_ms=timeout_ms, explain=explain)

        h.yaap_session.execute = _yaap_exec  # type: ignore[method-assign]
        out = h.evaluate_statement(sql, analyze_sql_determinism(sql), recover_on_crash=False)
        self.assertEqual(out.category, BUG_WRONG_RESULT)
        self.assertEqual(out.bug_status, BUG_WRONG_RESULT)
        self.assertIn("ORDER BY", out.detail)

    def test_run_52998601891_343_cross_where_42p22_and_344_date_bin_0a000(self) -> None:
        # #343: cross-WHERE subquery/window pushdown without syntactic AND skips
        # ONLY when disabling predicate_ordering reproduces 42P22 on YAAP itself.
        sql_343 = (
            "SELECT NULL AS c0 FROM ("
            "SELECT pg_catalog.min(NULL) OVER () AS c3, ref_0.id AS c8 "
            "FROM rq.collation_matrix AS ref_0 WHERE ref_0.s_icu !~ ref_0.s_c"
            ") AS subq_0 WHERE subq_0.c8 IS NULL"
        )
        err_42p22_regex = SessionResult(
            ok=False,
            sqlstate="42P22",
            error_msg="could not determine which collation to use for regular expression",
        )
        h_343_ok = self._make_harness(
            pg_res=err_42p22_regex,
            yaap_res=SessionResult(ok=True, rows=[]),
        )
        orig_yaap_343 = h_343_ok.yaap_session.execute
        h_343_ok.yaap_session.execute = (  # type: ignore[method-assign]
            lambda q, timeout_ms=5000, explain=False, _orig=orig_yaap_343: err_42p22_regex
            if (not explain and "predicate_ordering" in q)
            else _orig(q, timeout_ms=timeout_ms, explain=explain)
        )
        self.assertEqual(
            h_343_ok.evaluate_statement(
                sql_343, analyze_sql_determinism(sql_343), recover_on_crash=False
            ).category,
            STATUS_SKIP_EMPTY_SHORT_CIRCUIT,
        )

        # Without predicate_ordering reproducing 42P22, #343 MUST still fail!
        h_343_bad = self._make_harness(
            pg_res=err_42p22_regex,
            yaap_res=SessionResult(ok=True, rows=[]),
        )
        self.assertEqual(
            h_343_bad.evaluate_statement(
                sql_343, analyze_sql_determinism(sql_343), recover_on_crash=False
            ).category,
            BUG_ERROR_MISMATCH,
        )

        # #344: data-dependent date_bin 0A000 skips under OR / subquery eval-order
        # short-circuiting, while standalone date_bin and generic 0A000 still fail.
        err_0a000_date_bin = SessionResult(
            ok=False,
            sqlstate="0A000",
            error_msg="timestamps cannot be binned into intervals containing months or years",
        )
        err_0a000_generic = SessionResult(
            ok=False,
            sqlstate="0A000",
            error_msg="feature not supported",
        )
        sql_344_or = (
            "SELECT NULL FROM rq.part_sales_def ref_0 "
            "WHERE pg_catalog.date_bin((SELECT min(iv) FROM rq.type_matrix), "
            "(SELECT min(ts) FROM rq.type_extremes), (SELECT max(ts) FROM rq.type_extremes)) <> "
            "(SELECT max(ts) FROM rq.type_extremes) OR TRUE"
        )
        h_344_or = self._make_harness(
            pg_res=err_0a000_date_bin,
            yaap_res=SessionResult(ok=True, rows=[("",)] * 5),
        )
        self.assertEqual(
            h_344_or.evaluate_statement(
                sql_344_or, analyze_sql_determinism(sql_344_or), recover_on_crash=False
            ).category,
            STATUS_SKIP_EMPTY_SHORT_CIRCUIT,
        )
        h_344_gen = self._make_harness(
            pg_res=err_0a000_generic,
            yaap_res=SessionResult(ok=True, rows=[("",)] * 5),
        )
        self.assertEqual(
            h_344_gen.evaluate_statement(
                sql_344_or, analyze_sql_determinism(sql_344_or), recover_on_crash=False
            ).category,
            BUG_ERROR_MISMATCH,
        )
        sql_344_standalone = (
            "SELECT pg_catalog.date_bin(INTERVAL '1 month', TIMESTAMP '2026-01-01', TIMESTAMP '2026-01-01')"
        )
        h_344_st = self._make_harness(
            pg_res=err_0a000_date_bin,
            yaap_res=SessionResult(ok=True, rows=[]),
        )
        self.assertEqual(
            h_344_st.evaluate_statement(
                sql_344_standalone, analyze_sql_determinism(sql_344_standalone), recover_on_crash=False
            ).category,
            BUG_ERROR_MISMATCH,
        )

    def test_pr348_retire_onetime_gate_oracle_sync(self) -> None:
        from tests.release_qualification.common import (
            QueryOutcome,
            STATUS_YAAP_ERROR_MISMATCH,
            STATUS_YAAP_PASS,
            yaap_explain_has_uncorrelated_subquery_join,
        )
        from tests.release_qualification.diff_runner import DiffCase, run_diff_case

        # 1. Physical EXPLAIN detector distinguishes uncorrelated subquery joins
        #    (CROSS_PRODUCT, uncorrelated SINGLE/MARK/SEMI/ANTI, conditionless broadcast INNER)
        #    from correlated *_DELIM_HASH_JOIN and keyed INNER joins.
        for pos_exp in (
            "`- CROSS_PRODUCT [rows=1, cols=2, build=left]",
            "`- HASH_JOIN [rows=8, cols=2, type=SINGLE, build=right]",
            "|- HASH_JOIN [rows=8, cols=2, type=MARK, build=right]",
            "|- HASH_JOIN [rows=8, cols=1, type=SEMI, build=right, output=probe]",
            "`- HASH_JOIN [rows=1, cols=2, type=INNER, build=right]",
        ):
            self.assertTrue(yaap_explain_has_uncorrelated_subquery_join(pos_exp), pos_exp)

        for neg_exp in (
            "`- LEFT_DELIM_HASH_JOIN [rows=8, cols=2, type=SINGLE, build=right, conds=1, corr=1]",
            "`- RIGHT_DELIM_HASH_JOIN [rows=8, cols=1, type=RIGHT_SEMI, build=left, output=build, conds=1, corr=1]",
            "`- HASH_JOIN [rows=8, cols=2, type=SINGLE, build=right, dependent=true]",
            "`- HASH_JOIN [rows=8, cols=2, type=INNER, build=right, conds=1]",
            "PROJECTION [rows=8, cols=1, exprs=1]\n`- TABLE_SCAN [rows=8, cols=1, table=one_t]",
        ):
            self.assertFalse(yaap_explain_has_uncorrelated_subquery_join(neg_exp), neg_exp)

        # 2. Exact r50510_58a3de_outer_false_gate_short_circuits_cleanly shape:
        #    PG short-circuits outer empty InitPlan (0 rows) while YAAP evaluates
        #    inner uncorrelated subquery raising 0A000 encoding conversion or 3F000.
        sql_58a3de = (
            "SELECT NULL AS c0 FROM ("
            "  SELECT (SELECT NULL) AS c1 FROM rq.one_t AS ref_0 "
            "  WHERE pg_catalog.pg_client_encoding() ~~* "
            "        pg_catalog.to_ascii((SELECT txt FROM rq.one_t WHERE id = 1))"
            ") AS subq_0 "
            "WHERE (SELECT id FROM rq.one_t OFFSET 10) IS NOT NULL"
        )
        for yaap_err in (
            SessionResult(
                ok=False,
                sqlstate="0A000",
                error_msg="encoding conversion from UTF8 to ASCII not supported",
            ),
            SessionResult(
                ok=False,
                sqlstate="3F000",
                error_msg='schema "no_such" does not exist',
            ),
        ):
            h_58 = self._make_harness(
                pg_res=SessionResult(ok=True, rows=[]),
                yaap_res=yaap_err,
            )
            self.assertEqual(
                h_58.evaluate_statement(
                    sql_58a3de, analyze_sql_determinism(sql_58a3de), recover_on_crash=False
                ).category,
                STATUS_SKIP_EMPTY_SHORT_CIRCUIT,
                yaap_err.sqlstate,
            )

        # Generic 0A000 ("feature not supported") must STILL report BUG_ERROR_MISMATCH.
        h_58_gen = self._make_harness(
            pg_res=SessionResult(ok=True, rows=[]),
            yaap_res=SessionResult(ok=False, sqlstate="0A000", error_msg="feature not supported"),
        )
        self.assertEqual(
            h_58_gen.evaluate_statement(
                sql_58a3de, analyze_sql_determinism(sql_58a3de), recover_on_crash=False
            ).category,
            BUG_ERROR_MISMATCH,
        )

        # 3. Uncorrelated HASH_JOIN [type=SINGLE] under CASE/COALESCE skips cleanly
        #    (both 0-row and >0-row PG results), while correlated LEFT_DELIM_HASH_JOIN,
        #    21000 cardinality violations under CASE, and CASE guarding nondet 0A000 STILL fail!
        sql_uncorr_case = (
            "SELECT CASE WHEN a.id < 0 THEN (SELECT pg_catalog.to_ascii(b.txt) FROM rq.one_t b WHERE b.id = 1) "
            "ELSE 'ok' END FROM rq.one_t a"
        )
        uncorr_single_exp = [
            ("Planner: YAAP optimizer",),
            ("YAAP Physical Plan:",),
            ("PROJECTION [rows=1, cols=1, exprs=1]",),
            ("`- HASH_JOIN [rows=1, cols=2, type=SINGLE, build=right]",),
        ]
        corr_single_exp = [
            ("Planner: YAAP optimizer",),
            ("YAAP Physical Plan:",),
            ("PROJECTION [rows=1, cols=1, exprs=1]",),
            ("`- LEFT_DELIM_HASH_JOIN [rows=1, cols=2, type=SINGLE, build=right, conds=1, corr=1]",),
        ]
        for pg_rows in ([], [("ok",)]):
            for code, msg in (
                ("22012", "division by zero"),
                ("0A000", "encoding conversion from UTF8 to ASCII not supported"),
                ("3F000", 'schema "no_such" does not exist'),
                ("42704", 'tablespace "no_such_spc" does not exist'),
            ):
                h_uc = self._make_harness(
                    pg_res=SessionResult(ok=True, rows=pg_rows),
                    yaap_res=SessionResult(ok=False, sqlstate=code, error_msg=msg),
                    yaap_exp_rows=uncorr_single_exp,
                )
                self.assertEqual(
                    h_uc.evaluate_statement(
                        sql_uncorr_case, analyze_sql_determinism(sql_uncorr_case), recover_on_crash=False
                    ).category,
                    STATUS_SKIP_EMPTY_SHORT_CIRCUIT,
                    f"pg_rows={pg_rows} code={code}",
                )

            # Correlated LEFT_DELIM_HASH_JOIN with broken CASE short-circuit MUST fail!
            h_corr_fail = self._make_harness(
                pg_res=SessionResult(ok=True, rows=pg_rows),
                yaap_res=SessionResult(ok=False, sqlstate="22012", error_msg="division by zero"),
                yaap_exp_rows=corr_single_exp,
            )
            self.assertEqual(
                h_corr_fail.evaluate_statement(
                    sql_uncorr_case, analyze_sql_determinism(sql_uncorr_case), recover_on_crash=False
                ).category,
                BUG_ERROR_MISMATCH,
            )

            # 21000 cardinality violation inside dead CASE branch MUST STILL fail!
            h_21_fail = self._make_harness(
                pg_res=SessionResult(ok=True, rows=pg_rows),
                yaap_res=SessionResult(
                    ok=False,
                    sqlstate="21000",
                    error_msg="more than one row returned by a subquery used as an expression",
                ),
                yaap_exp_rows=uncorr_single_exp,
            )
            self.assertEqual(
                h_21_fail.evaluate_statement(
                    sql_uncorr_case, analyze_sql_determinism(sql_uncorr_case), recover_on_crash=False
                ).category,
                BUG_ERROR_MISMATCH,
            )

        # Guarded nondeterministic collation op inside dead CASE branch MUST STILL fail
        # even if the query also has an uncorrelated HASH_JOIN [type=SINGLE]!
        sql_guarded_nondet = (
            "SELECT CASE WHEN false THEN a.s_ci ~~* a.s_ci ELSE (SELECT TRUE FROM rq.one_t WHERE id = 1) END "
            "FROM rq.collation_nondet_t a"
        )
        for pg_rows_gn in ([], [("t",)]):
            h_gn_fail = self._make_harness(
                pg_res=SessionResult(ok=True, rows=pg_rows_gn),
                yaap_res=SessionResult(
                    ok=False,
                    sqlstate="0A000",
                    error_msg="nondeterministic collations are not supported for ILIKE",
                ),
                yaap_exp_rows=uncorr_single_exp,
            )
            self.assertEqual(
                h_gn_fail.evaluate_statement(
                    sql_guarded_nondet, analyze_sql_determinism(sql_guarded_nondet), recover_on_crash=False
                ).category,
                BUG_ERROR_MISMATCH,
            )

        # 4. diff_runner parity on uncorrelated HASH_JOIN [type=SINGLE] vs correlated LEFT_DELIM_HASH_JOIN
        class _MiniDiffCluster:
            def __init__(self, pg_out: QueryOutcome, yaap_out: QueryOutcome, exp_txt: str) -> None:
                self.pg_out = pg_out
                self.yaap_out = yaap_out
                self.exp_txt = exp_txt

            @staticmethod
            def is_alive() -> bool:
                return True

            @staticmethod
            def read_log_tail(_n: int = 80) -> str:
                return ""

            def fetch_query(self, _sql: str, gucs: Optional[dict[str, str]] = None, **_kw) -> QueryOutcome:
                return self.pg_out if (gucs and gucs.get("pg_yaap.enabled") == "off") else self.yaap_out

            def explain_query(self, _sql: str, gucs: Optional[dict[str, str]] = None, **_kw) -> tuple[bool, str, bool]:
                if gucs and gucs.get("pg_yaap.enabled") == "off":
                    return True, "Seq Scan", False
                return True, self.exp_txt, True

        dc_uncorr = _MiniDiffCluster(
            pg_out=QueryOutcome(ok=True, rows=[("ok",)]),
            yaap_out=QueryOutcome(
                ok=False,
                stderr="ERROR: encoding conversion from UTF8 to ASCII not supported",
                sqlstate="0A000",
            ),
            exp_txt="\n".join(r[0] for r in uncorr_single_exp),
        )
        self.assertEqual(
            run_diff_case(dc_uncorr, DiffCase("pr348_u", "cat", sql_uncorr_case)).status,  # type: ignore[arg-type]
            STATUS_YAAP_PASS,
        )
        dc_corr = _MiniDiffCluster(
            pg_out=QueryOutcome(ok=True, rows=[("ok",)]),
            yaap_out=QueryOutcome(ok=False, stderr="ERROR: division by zero", sqlstate="22012"),
            exp_txt="\n".join(r[0] for r in corr_single_exp),
        )
        self.assertEqual(
            run_diff_case(dc_corr, DiffCase("pr348_c", "cat", sql_uncorr_case)).status,  # type: ignore[arg-type]
            STATUS_YAAP_ERROR_MISMATCH,
        )

        # Guarded nondeterministic collation op inside dead CASE/COALESCE/NULLIF branch
        # MUST ALSO fail in diff_runner even when an uncorrelated subquery join is present,
        # while an unguarded nondet collation op on 0-row join with an unrelated CASE passes.
        for bad_nondet_sql in (
            sql_guarded_nondet,
            "SELECT COALESCE('ok', CASE WHEN false THEN 'a' END, "
            "(SELECT 'b' FROM rq.one_t WHERE id = 1 AND a.s_ci ~~* a.s_ci)) FROM rq.collation_nondet_t a",
            "SELECT NULLIF(a.s_ci ~~* a.s_ci, (SELECT TRUE FROM rq.one_t WHERE id = 1)) FROM rq.collation_nondet_t a",
        ):
            dc_gn_fail = _MiniDiffCluster(
                pg_out=QueryOutcome(ok=True, rows=[("t",)]),
                yaap_out=QueryOutcome(
                    ok=False,
                    stderr="ERROR: nondeterministic collations are not supported for ILIKE",
                    sqlstate="0A000",
                ),
                exp_txt="\n".join(r[0] for r in uncorr_single_exp),
            )
            self.assertEqual(
                run_diff_case(dc_gn_fail, DiffCase("pr348_gn", "cat", bad_nondet_sql)).status,  # type: ignore[arg-type]
                STATUS_YAAP_ERROR_MISMATCH,
                bad_nondet_sql,
            )

        sql_unrelated_case_nondet = (
            "SELECT CASE WHEN false THEN 1 ELSE (SELECT id FROM rq.one_t WHERE id = 1) END "
            "FROM rq.orders ref_0 INNER JOIN rq.collation_nondet_t ref_1 "
            "ON (ref_1.s_ci ~~* ref_1.s_ci) WHERE ref_0.o_orderstatus IS NULL"
        )
        dc_unguarded_ok = _MiniDiffCluster(
            pg_out=QueryOutcome(ok=True, rows=[]),
            yaap_out=QueryOutcome(
                ok=False,
                stderr="ERROR: nondeterministic collations are not supported for ILIKE",
                sqlstate="0A000",
            ),
            exp_txt="\n".join(r[0] for r in uncorr_single_exp),
        )
        self.assertEqual(
            run_diff_case(
                dc_unguarded_ok,  # type: ignore[arg-type]
                DiffCase("pr348_ug", "cat", sql_unrelated_case_nondet),
            ).status,
            STATUS_YAAP_PASS,
        )

        # 5. Dead-branch 42P22 indeterminate-collation leaks (=, NULLIF, IS DISTINCT FROM,
        #    and double-quoted pg_catalog."texticlike"(...)) MUST fail in both diff_runner
        #    and sqlsmith_diff even when an uncorrelated subquery join is present.
        for bad_42p22_sql, err_detail in (
            (
                "SELECT CASE WHEN false THEN a.s_c = a.s_icu "
                "ELSE (SELECT TRUE FROM rq.one_t WHERE id = 1) END FROM rq.collation_matrix a",
                "could not determine which collation to use for string comparison",
            ),
            (
                "SELECT CASE WHEN false THEN NULLIF(a.s_c, a.s_icu) "
                "ELSE (SELECT 'ok' FROM rq.one_t WHERE id = 1) END FROM rq.collation_matrix a",
                "could not determine which collation to use for string comparison",
            ),
            (
                "SELECT COALESCE((SELECT TRUE FROM rq.one_t WHERE id = 1), "
                "a.s_c IS DISTINCT FROM a.s_icu) FROM rq.collation_matrix a",
                "could not determine which collation to use for string comparison",
            ),
            (
                'SELECT CASE WHEN false THEN pg_catalog."texticlike"(a.s_c, a.s_icu) '
                "ELSE (SELECT TRUE FROM rq.one_t WHERE id = 1) END FROM rq.collation_matrix a",
                "could not determine which collation to use for ILIKE",
            ),
        ):
            dc_42p22_fail = _MiniDiffCluster(
                pg_out=QueryOutcome(ok=True, rows=[("t",)]),
                yaap_out=QueryOutcome(ok=False, stderr=f"ERROR: {err_detail}", sqlstate="42P22"),
                exp_txt="\n".join(r[0] for r in uncorr_single_exp),
            )
            self.assertEqual(
                run_diff_case(dc_42p22_fail, DiffCase("pr351_42p22", "cat", bad_42p22_sql)).status,  # type: ignore[arg-type]
                STATUS_YAAP_ERROR_MISMATCH,
                bad_42p22_sql,
            )
            h_42p22_fail = self._make_harness(
                pg_res=SessionResult(ok=True, rows=[("t",)]),
                yaap_res=SessionResult(ok=False, sqlstate="42P22", error_msg=err_detail),
                yaap_exp_rows=uncorr_single_exp,
            )
            self.assertEqual(
                h_42p22_fail.evaluate_statement(
                    bad_42p22_sql, analyze_sql_determinism(bad_42p22_sql), recover_on_crash=False
                ).category,
                BUG_ERROR_MISMATCH,
                bad_42p22_sql,
            )

        # Unguarded 42P22 outside dead CASE branch (including when dead CASE text only
        # appears inside nested block comments, dollar-quoted literals, or a quoted column
        # identifier like a."replace") still passes cleanly on 0-row uncorrelated subquery join.
        for unguarded_sql, ug_code, ug_msg in (
            (
                "/* outer /* CASE WHEN false THEN a.s_ci ~~* a.s_ci END */ still comment */ "
                "SELECT $tag$CASE WHEN false THEN a.s_ci ~~* a.s_ci END$tag$, "
                'CASE WHEN false THEN a."replace" ELSE (SELECT txt FROM rq.one_t WHERE id = 1) END '
                "FROM rq.orders o INNER JOIN rq.collation_nondet_t a ON (a.s_ci ~~* a.s_ci) "
                "WHERE o.o_orderstatus IS NULL",
                "0A000",
                "nondeterministic collations are not supported for ILIKE",
            ),
            (
                "SELECT NULLIF(a.s_c, a.s_icu), (SELECT id FROM rq.one_t OFFSET 10) "
                "FROM rq.collation_matrix a WHERE (SELECT id FROM rq.one_t OFFSET 10) IS NOT NULL",
                "42P22",
                "could not determine which collation to use for string comparison",
            ),
        ):
            dc_ug_ok = _MiniDiffCluster(
                pg_out=QueryOutcome(ok=True, rows=[]),
                yaap_out=QueryOutcome(ok=False, stderr=f"ERROR: {ug_msg}", sqlstate=ug_code),
                exp_txt="\n".join(r[0] for r in uncorr_single_exp),
            )
            self.assertEqual(
                run_diff_case(dc_ug_ok, DiffCase("pr351_ug", "cat", unguarded_sql)).status,  # type: ignore[arg-type]
                STATUS_YAAP_PASS,
                unguarded_sql,
            )

    def test_run_53124499011_361_42p22_scalarineqsel_and_onetime_filter(self) -> None:
        err_42p22 = SessionResult(
            ok=False,
            sqlstate="42P22",
            error_msg="could not determine which collation to use for string comparison",
        )
        uncorr_single_exp = [
            ("Planner: YAAP optimizer",),
            ("YAAP Physical Plan:",),
            ("PROJECTION [rows=1, cols=1, exprs=1]",),
            ("`- FILTER [rows=1, cols=2, preds=1]",),
            ("   `- HASH_JOIN [rows=1, cols=2, type=SINGLE, build=right]",),
        ]

        # 1. #361 Hit 1 (force_spill_strict_w1): PG EXPLAIN fails at plan time
        #    (scalarineqsel) with 42P22 on `WHERE s_ci IS NULL AND session_user() <= s_ci`.
        #    Skips ONLY when reversing top-level WHERE AND conjuncts with
        #    predicate_ordering disabled reproduces 42P22 on YAAP itself.
        sql_hit1 = (
            "SELECT NULL AS c0 FROM rq.collation_nondet_t AS ref_0 "
            'WHERE ref_0.s_ci IS NULL AND pg_catalog."session_user"() <= ref_0.s_ci'
        )
        h_hit1_ok = self._make_harness(
            pg_res=err_42p22,
            yaap_res=SessionResult(ok=True, rows=[]),
            pg_exp_res=err_42p22,
        )
        orig_yaap_hit1 = h_hit1_ok.yaap_session.execute
        h_hit1_ok.yaap_session.execute = (  # type: ignore[method-assign]
            lambda q, timeout_ms=5000, explain=False, _orig=orig_yaap_hit1: err_42p22
            if (
                not explain
                and "predicate_ordering" in q
                and 'WHERE (pg_catalog."session_user"() <= ref_0.s_ci) AND (ref_0.s_ci IS NULL)' in q
            )
            else _orig(q, timeout_ms=timeout_ms, explain=explain)
        )
        self.assertEqual(
            h_hit1_ok.evaluate_statement(
                sql_hit1, analyze_sql_determinism(sql_hit1), recover_on_crash=False
            ).category,
            STATUS_SKIP_EMPTY_SHORT_CIRCUIT,
        )

        # Negative: without YAAP reproducing 42P22 on reversed WHERE AND, MUST still fail!
        h_hit1_bad = self._make_harness(
            pg_res=err_42p22,
            yaap_res=SessionResult(ok=True, rows=[]),
            pg_exp_res=err_42p22,
        )
        self.assertEqual(
            h_hit1_bad.evaluate_statement(
                sql_hit1, analyze_sql_determinism(sql_hit1), recover_on_crash=False
            ).category,
            BUG_ERROR_MISMATCH,
        )

        # Negative: PG EXPLAIN succeeds (runtime 42P22 drop) MUST still fail even if
        # reversed AND would raise 42P22.
        h_hit1_runtime = self._make_harness(
            pg_res=err_42p22,
            yaap_res=SessionResult(ok=True, rows=[]),
            pg_exp_res=SessionResult(ok=True, rows=[("Seq Scan on collation_nondet_t",)]),
        )
        self.assertEqual(
            h_hit1_runtime.evaluate_statement(
                sql_hit1, analyze_sql_determinism(sql_hit1), recover_on_crash=False
            ).category,
            BUG_ERROR_MISMATCH,
        )

        # 2. #361 Hits 2-4: PG lifts outer uncorrelated-subquery predicate into
        #    Result -> One-Time Filter ahead of a runtime-empty FROM (...) subquery,
        #    while YAAP lowers it to an uncorrelated HASH_JOIN [type=SINGLE] and
        #    short-circuits on the 0-row FROM stream (matching DuckDB).
        sql_hit4 = (
            "SELECT NULL AS c4 FROM ("
            "SELECT WHERE (SELECT f4 FROM rq.type_matrix OFFSET 5) > "
            "(SELECT pg_catalog.sum(f4) FROM rq.type_matrix) LIMIT ALL"
            ") AS subq_0 "
            "WHERE pg_catalog.pg_client_encoding() <= (SELECT s_ci FROM rq.collation_nondet_t LIMIT 1)"
        )
        pg_exp_onetime = SessionResult(
            ok=True,
            rows=[
                ("Result",),
                ("  One-Time Filter: (pg_client_encoding() <= (InitPlan expr_1).col1)",),
                ("  ->  Result",),
            ],
        )
        h_hit4_ok = self._make_harness(
            pg_res=err_42p22,
            yaap_res=SessionResult(ok=True, rows=[]),
            yaap_exp_rows=uncorr_single_exp,
            pg_exp_res=pg_exp_onetime,
            pg_probe_map={"SELECT 1 FROM (SELECT WHERE": SessionResult(ok=True, rows=[])},
        )
        self.assertEqual(
            h_hit4_ok.evaluate_statement(
                sql_hit4, analyze_sql_determinism(sql_hit4), recover_on_crash=False
            ).category,
            STATUS_SKIP_EMPTY_SHORT_CIRCUIT,
        )

        # Negative: non-empty FROM table with One-Time Filter MUST still fail!
        sql_nonempty_from = (
            "SELECT NULL FROM rq.one_t AS ref_0 "
            "WHERE pg_catalog.pg_client_encoding() <= (SELECT s_ci FROM rq.collation_nondet_t LIMIT 1)"
        )
        h_nonempty = self._make_harness(
            pg_res=err_42p22,
            yaap_res=SessionResult(ok=True, rows=[]),
            yaap_exp_rows=uncorr_single_exp,
            pg_exp_res=pg_exp_onetime,
            pg_probe_map={"SELECT 1 FROM rq.one_t": SessionResult(ok=True, rows=[("1",)])},
        )
        self.assertEqual(
            h_nonempty.evaluate_statement(
                sql_nonempty_from, analyze_sql_determinism(sql_nonempty_from), recover_on_crash=False
            ).category,
            BUG_ERROR_MISMATCH,
        )

        # Negative: no FROM clause at all with One-Time Filter MUST still fail!
        sql_no_from = (
            "SELECT NULL WHERE pg_catalog.pg_client_encoding() <= "
            "(SELECT s_ci FROM rq.collation_nondet_t LIMIT 1)"
        )
        h_no_from = self._make_harness(
            pg_res=err_42p22,
            yaap_res=SessionResult(ok=True, rows=[]),
            yaap_exp_rows=uncorr_single_exp,
            pg_exp_res=pg_exp_onetime,
        )
        self.assertEqual(
            h_no_from.evaluate_statement(
                sql_no_from, analyze_sql_determinism(sql_no_from), recover_on_crash=False
            ).category,
            BUG_ERROR_MISMATCH,
        )

        # Negative: empty FROM without PG One-Time Filter MUST still fail!
        h_no_onetime = self._make_harness(
            pg_res=err_42p22,
            yaap_res=SessionResult(ok=True, rows=[]),
            yaap_exp_rows=uncorr_single_exp,
            pg_exp_res=SessionResult(ok=True, rows=[("Seq Scan on orders",)]),
            pg_probe_map={"SELECT 1 FROM (SELECT WHERE": SessionResult(ok=True, rows=[])},
        )
        self.assertEqual(
            h_no_onetime.evaluate_statement(
                sql_hit4, analyze_sql_determinism(sql_hit4), recover_on_crash=False
            ).category,
            BUG_ERROR_MISMATCH,
        )

    def test_run_53165054078_oracle_classifications(self) -> None:
        # 1. #368: unordered array_agg(sale_id) over partitioned table returns identical
        #    element multiset in parallel partition completion order -> skip non-det.
        sql_368 = (
            "SELECT (SELECT pg_catalog.array_agg(sale_id) FROM rq.part_sales) AS c0, "
            "ref_0.id AS c1 FROM rq.collation_matrix AS ref_0"
        )
        h_368_ok = self._make_harness(
            pg_res=SessionResult(ok=True, rows=[("{1,5,2,3,4,9}", "1")]),
            yaap_res=SessionResult(ok=True, rows=[("{1,5,4,9,2,3}", "1")]),
        )
        self.assertEqual(
            h_368_ok.evaluate_statement(
                sql_368, analyze_sql_determinism(sql_368), recover_on_crash=False
            ).category,
            STATUS_SKIP_NON_DETERMINISTIC,
        )
        # Negative: corrupted/missing element in unordered array_agg MUST still fail!
        h_368_bad_elem = self._make_harness(
            pg_res=SessionResult(ok=True, rows=[("{1,5,2,3,4,9}", "1")]),
            yaap_res=SessionResult(ok=True, rows=[("{1,5,4,9,2,999}", "1")]),
        )
        self.assertEqual(
            h_368_bad_elem.evaluate_statement(
                sql_368, analyze_sql_determinism(sql_368), recover_on_crash=False
            ).category,
            BUG_WRONG_RESULT,
        )
        # Negative: ordered array_agg(sale_id ORDER BY sale_id) MUST still fail on order mismatch!
        sql_368_ordered = (
            "SELECT (SELECT pg_catalog.array_agg(sale_id ORDER BY sale_id) FROM rq.part_sales) AS c0 "
            "FROM rq.collation_matrix AS ref_0"
        )
        h_368_ord = self._make_harness(
            pg_res=SessionResult(ok=True, rows=[("{1,2,3}",)]),
            yaap_res=SessionResult(ok=True, rows=[("{3,2,1}",)]),
        )
        self.assertEqual(
            h_368_ord.evaluate_statement(
                sql_368_ordered, analyze_sql_determinism(sql_368_ordered), recover_on_crash=False
            ).category,
            BUG_WRONG_RESULT,
        )

        # 2. #369: empty FROM subquery (`WHERE FALSE LIMIT 60`) statically empty root
        #    short-circuits PG 42602 (`regclass('')` invalid name syntax).
        sql_369 = (
            "SELECT subq_1.c0 FROM ("
            "SELECT ref_0.k AS c0 FROM rq.j_third AS ref_0 WHERE FALSE LIMIT 60"
            ") AS subq_1 "
            "WHERE pg_catalog.regclass(CAST((SELECT pg_catalog.min(s_c) FROM rq.collation_matrix) AS text)) IS NULL "
            "LIMIT 39"
        )
        empty_root_exp = [
            ("Planner: YAAP optimizer",),
            ("YAAP Physical Plan:",),
            ("LIMIT [rows=0, cols=1]",),
            ("`- TABLE_SCAN [rows=0, cols=1, table=ref_0, filters=1]",),
        ]
        h_369_ok = self._make_harness(
            pg_res=SessionResult(ok=False, sqlstate="42602", error_msg="invalid name syntax"),
            yaap_res=SessionResult(ok=True, rows=[]),
            yaap_exp_rows=empty_root_exp,
        )
        self.assertEqual(
            h_369_ok.evaluate_statement(
                sql_369, analyze_sql_determinism(sql_369), recover_on_crash=False
            ).category,
            STATUS_SKIP_UNORDERED_LIMIT,
        )
        # Also verify 42602 on an empty YAAP root WITHOUT unordered LIMIT hits STATUS_SKIP_EMPTY_SHORT_CIRCUIT.
        sql_369_no_limit = (
            "SELECT subq_1.c0 FROM ("
            "SELECT ref_0.k AS c0 FROM rq.j_third AS ref_0 WHERE FALSE"
            ") AS subq_1 "
            "WHERE pg_catalog.regclass(CAST((SELECT pg_catalog.min(s_c) FROM rq.collation_matrix) AS text)) IS NULL"
        )
        self.assertEqual(
            h_369_ok.evaluate_statement(
                sql_369_no_limit,
                analyze_sql_determinism(sql_369_no_limit),
                recover_on_crash=False,
            ).category,
            STATUS_SKIP_EMPTY_SHORT_CIRCUIT,
        )
        # Negative: PG 42501 ACL bypass on empty root MUST NEVER be excused!
        h_369_acl = self._make_harness(
            pg_res=SessionResult(ok=False, sqlstate="42501", error_msg="permission denied"),
            yaap_res=SessionResult(ok=True, rows=[]),
            yaap_exp_rows=empty_root_exp,
        )
        self.assertEqual(
            h_369_acl.evaluate_statement(
                sql_369, analyze_sql_determinism(sql_369), recover_on_crash=False
            ).category,
            BUG_ERROR_MISMATCH,
        )

        # 3. #370: pg=OK (0 rows) vs yaap=42P22 under WHERE AND (DuckDB == YAAP != PG).
        #    (a) Minimized query has geometric `<<` inside CASE ELSE — must NOT be
        #        misparsed as string `<` comparison guarding 42P22.
        err_42p22_cmp = SessionResult(
            ok=False,
            sqlstate="42P22",
            error_msg="could not determine which collation to use for string comparison",
        )
        sql_370_min = (
            "SELECT NULL AS c0 FROM rq.collation_matrix AS ref_0 "
            "WHERE ref_0.s_c < ref_0.s_icu AND "
            "CASE WHEN (SELECT pg_catalog.min(sale_ts) FROM rq.part_sales_p0) > "
            "(SELECT ts FROM rq.type_extremes LIMIT 1) THEN NULL "
            "ELSE CASE WHEN NULL << CAST(NULL AS point) THEN "
            "(SELECT dt FROM rq.type_extremes LIMIT 1 OFFSET 2) ELSE CAST(NULL AS date) END END "
            "> (SELECT sale_ts FROM rq.part_sales_p1 LIMIT 1 OFFSET 3)"
        )
        props_370_min = analyze_sql_determinism(sql_370_min)
        self.assertFalse(props_370_min.has_case_branch_guarding_collation_op)
        h_370_min = self._make_harness(
            pg_res=SessionResult(ok=True, rows=[]),
            yaap_res=err_42p22_cmp,
        )
        self.assertEqual(
            h_370_min.evaluate_statement(
                sql_370_min, props_370_min, recover_on_crash=False
            ).category,
            STATUS_SKIP_EMPTY_SHORT_CIRCUIT,
        )

        #    (b) Original query has unrelated date/timestamp `>` inside NULLIF/CASE in
        #        the sibling conjunct: runtime probe proves conjunct 1 raises 42P22 on PG
        #        itself while conjunct 2 filters to 0 rows on PG itself.
        sql_370_orig = (
            "SELECT ref_0.s_icu AS c0 FROM rq.collation_matrix AS ref_0 "
            "WHERE (CASE WHEN ref_0.id < ref_0.id THEN ref_0.s_c ELSE ref_0.s_c END < ref_0.s_icu) "
            "AND (CAST(NULLIF(DATE '2026-01-01', CASE WHEN DATE '2026-01-01' > DATE '2026-01-02' "
            "THEN DATE '2026-01-01' ELSE NULL END) AS date) > DATE '2099-01-01')"
        )
        h_370_orig = self._make_harness(
            pg_res=SessionResult(ok=True, rows=[]),
            yaap_res=err_42p22_cmp,
            pg_probe_map={
                "SELECT 1 FROM rq.collation_matrix AS ref_0 WHERE ((CASE": err_42p22_cmp,
                "SELECT 1 FROM rq.collation_matrix AS ref_0 WHERE ((CAST(NULLIF": SessionResult(ok=True, rows=[]),
            },
        )
        self.assertEqual(
            h_370_orig.evaluate_statement(
                sql_370_orig, analyze_sql_determinism(sql_370_orig), recover_on_crash=False
            ).category,
            STATUS_SKIP_EMPTY_SHORT_CIRCUIT,
        )

        #    (c) Negative: genuine broken CASE short-circuit (42P22 inside dead THEN branch)
        #        does NOT raise 42P22 when probed on PG -> MUST still fail!
        sql_370_broken_case = (
            "SELECT NULL FROM rq.collation_matrix AS ref_0 "
            "WHERE (CASE WHEN FALSE THEN ref_0.s_c < ref_0.s_icu ELSE TRUE END) "
            "AND (ref_0.id < 0)"
        )
        h_370_broken = self._make_harness(
            pg_res=SessionResult(ok=True, rows=[]),
            yaap_res=err_42p22_cmp,
            pg_probe_map={
                "SELECT 1 FROM rq.collation_matrix AS ref_0 WHERE ((CASE WHEN FALSE": SessionResult(ok=True, rows=[("1",)]),
                "SELECT 1 FROM rq.collation_matrix AS ref_0 WHERE ((ref_0.id < 0": SessionResult(ok=True, rows=[]),
            },
        )
        self.assertEqual(
            h_370_broken.evaluate_statement(
                sql_370_broken_case,
                analyze_sql_determinism(sql_370_broken_case),
                recover_on_crash=False,
            ).category,
            BUG_ERROR_MISMATCH,
        )

        # 4. #372: EXISTS (... WHERE inner_pred OR outer_col !~* outer_col) — pg=OK (rows>0)
        #    via NestLoop Semi short-circuit on row 1 vs yaap=42P22 (and DuckDB ERROR)
        #    via vectorized DELIM SEMI HASH JOIN.
        err_42p22_regex = SessionResult(
            ok=False,
            sqlstate="42P22",
            error_msg="could not determine which collation to use for regular expression",
        )
        sql_372_orig = (
            "SELECT ref_0.grp AS c0 FROM rq.collation_matrix AS ref_0 "
            "WHERE EXISTS (SELECT 1 FROM rq.part_sales_p0 AS ref_1 "
            "WHERE (ref_1.sale_id <= ref_1.region_id) "
            "OR (CASE WHEN CAST(NULL AS float8) <> (SELECT pg_catalog.min(f4) FROM rq.type_matrix) "
            "THEN ref_0.s_icu ELSE ref_0.s_icu END !~* ref_0.s_c))"
        )
        h_372_ok = self._make_harness(
            pg_res=SessionResult(ok=True, rows=[("g1",)]),
            yaap_res=err_42p22_regex,
        )
        self.assertEqual(
            h_372_ok.evaluate_statement(
                sql_372_orig, analyze_sql_determinism(sql_372_orig), recover_on_crash=False
            ).category,
            STATUS_SKIP_EMPTY_SHORT_CIRCUIT,
        )

        #    Negative: `!~*` guarded inside a dead CASE branch under OR MUST still fail!
        sql_372_guarded = (
            "SELECT ref_0.grp AS c0 FROM rq.collation_matrix AS ref_0 "
            "WHERE (ref_0.id > 0) OR (CASE WHEN FALSE THEN ref_0.s_icu !~* ref_0.s_c ELSE FALSE END)"
        )
        h_372_bad = self._make_harness(
            pg_res=SessionResult(ok=True, rows=[("g1",)]),
            yaap_res=err_42p22_regex,
        )
        self.assertEqual(
            h_372_bad.evaluate_statement(
                sql_372_guarded, analyze_sql_determinism(sql_372_guarded), recover_on_crash=False
            ).category,
            BUG_ERROR_MISMATCH,
        )


if __name__ == "__main__":
    unittest.main()
