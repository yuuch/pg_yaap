"""SQL Differential Testing Engine (PostgreSQL Native Oracle vs pg_yaap)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

from .common import (
    CaseResult,
    DisposablePGCluster,
    STATUS_CRASH,
    STATUS_EXPECTED_FALLBACK,
    STATUS_FALLBACK_ERROR,
    STATUS_TIMEOUT,
    STATUS_UNEXPECTED_FALLBACK,
    STATUS_YAAP_ERROR_MISMATCH,
    STATUS_YAAP_PASS,
    STATUS_YAAP_WRONG_RESULT,
    compare_results,
    export_failure_bundle,
    has_yaap_engine_error_marker,
    is_pg_indeterminate_collation_error,
    is_pg_nondet_collation_error,
    is_valid_invariant8_eval_order_error,
    sql_has_case_guarding_indet_collation_op,
    sql_has_case_guarding_nondet_op,
    yaap_explain_has_uncorrelated_subquery_join,
    yaap_explain_root_is_empty,
)


@dataclass
class DiffCase:
    case_id: str
    category: str
    sql: str
    ordered: bool = False
    expected_mode: str = "yaap"  # "yaap" | "expected_fallback" | "either"
    strict_fallback: bool = False  # If True and expected_mode=="expected_fallback", YAAP must NOT claim plan
    gucs: dict[str, str] = field(default_factory=dict)
    timeout: float = 25.0
    float_rtol: float = 1e-5
    float_atol: float = 1e-8


def run_diff_case(
    cluster: DisposablePGCluster,
    case: DiffCase,
    suite: str = "sql_diff",
    extra_yaap_gucs: Optional[dict[str, str]] = None,
    dbname: str = "postgres",
    out_dir: Optional[Path] = None,
    schema_sql: str = "",
) -> CaseResult:
    """Execute one SQL query against PG Native (oracle) and YAAP, and classify strictly."""
    yaap_gucs = {
        "pg_yaap.enabled": "on",
        "pg_yaap.routing_mode": "force",
        "pg_yaap.verify_optimizer": "on",
    }
    yaap_gucs.update(case.gucs)
    if extra_yaap_gucs:
        yaap_gucs.update(extra_yaap_gucs)

    pg_gucs = {"pg_yaap.enabled": "off"}
    # Keep all non-pg_yaap.* GUCs (from both case.gucs and extra_yaap_gucs) identical across oracle and YAAP
    for k, v in yaap_gucs.items():
        if not k.startswith("pg_yaap."):
            pg_gucs[k] = v

    # 1. Run PostgreSQL native oracle
    pg_out = cluster.fetch_query(
        case.sql,
        dbname=dbname,
        timeout=case.timeout,
        load_yaap=True,
        gucs=pg_gucs,
    )
    if pg_out.crashed or not cluster.is_alive():
        res = CaseResult(
            case_id=case.case_id,
            suite=suite,
            category=case.category,
            sql=case.sql,
            status=STATUS_CRASH,
            expected_mode=case.expected_mode,
            actual_path="error",
            detail=f"PostgreSQL crashed during oracle run: {pg_out.stderr.strip()[:400]}",
            pg_sqlstate=pg_out.sqlstate,
            elapsed_ms=pg_out.elapsed_ms,
            gucs=yaap_gucs,
        )
        if out_dir:
            export_failure_bundle(out_dir, res, schema_sql=schema_sql, pg_log_tail=cluster.read_log_tail(80))
        return res

    if pg_out.timed_out:
        res = CaseResult(
            case_id=case.case_id,
            suite=suite,
            category=case.category,
            sql=case.sql,
            status=STATUS_TIMEOUT,
            expected_mode=case.expected_mode,
            actual_path="error",
            detail="PostgreSQL oracle timed out",
            elapsed_ms=pg_out.elapsed_ms,
            gucs=yaap_gucs,
        )
        return res

    # 2. Check EXPLAIN (COSTS OFF) under YAAP to observe execution path
    exp_ok, exp_text, used_yaap = cluster.explain_query(
        case.sql,
        dbname=dbname,
        timeout=case.timeout,
        load_yaap=True,
        gucs=yaap_gucs,
    )
    actual_path = "yaap" if (exp_ok and used_yaap) else ("pg_fallback" if exp_ok else "error")

    # 3. Execute under YAAP
    yaap_out = cluster.fetch_query(
        case.sql,
        dbname=dbname,
        timeout=case.timeout,
        load_yaap=True,
        gucs=yaap_gucs,
    )
    total_ms = pg_out.elapsed_ms + yaap_out.elapsed_ms

    if yaap_out.crashed or not cluster.is_alive():
        res = CaseResult(
            case_id=case.case_id,
            suite=suite,
            category=case.category,
            sql=case.sql,
            status=STATUS_CRASH,
            expected_mode=case.expected_mode,
            actual_path=actual_path,
            detail=f"Server crashed under YAAP: {yaap_out.stderr.strip()[:400]}",
            pg_sqlstate=pg_out.sqlstate,
            yaap_sqlstate=yaap_out.sqlstate,
            elapsed_ms=total_ms,
            gucs=yaap_gucs,
            explain_snippet=exp_text[:600],
        )
        if out_dir:
            export_failure_bundle(out_dir, res, schema_sql=schema_sql, pg_log_tail=cluster.read_log_tail(100))
        return res

    if yaap_out.timed_out:
        res = CaseResult(
            case_id=case.case_id,
            suite=suite,
            category=case.category,
            sql=case.sql,
            status=STATUS_TIMEOUT,
            expected_mode=case.expected_mode,
            actual_path=actual_path,
            detail="Query timed out under YAAP",
            elapsed_ms=total_ms,
            gucs=yaap_gucs,
            explain_snippet=exp_text[:600],
        )
        if out_dir:
            export_failure_bundle(out_dir, res, schema_sql=schema_sql, pg_log_tail=cluster.read_log_tail(80))
        return res

    # 4. Error parity check
    if not pg_out.ok or not yaap_out.ok:
        if (not pg_out.ok) and (not yaap_out.ok):
            # Both errored: check SQLSTATE (exact match, or same 2-char class except privilege 42501 / internal XXxxx)
            if (
                pg_out.sqlstate == "42501"
                or yaap_out.sqlstate == "42501"
                or pg_out.sqlstate.startswith("XX")
                or yaap_out.sqlstate.startswith("XX")
            ):
                same_state = bool(pg_out.sqlstate) and (pg_out.sqlstate == yaap_out.sqlstate)
            else:
                same_state = (
                    (bool(pg_out.sqlstate) and pg_out.sqlstate == yaap_out.sqlstate)
                    or (
                        len(pg_out.sqlstate) >= 2
                        and len(yaap_out.sqlstate) >= 2
                        and pg_out.sqlstate[:2] == yaap_out.sqlstate[:2]
                    )
                )
            both_valid_eval_errors = (
                is_valid_invariant8_eval_order_error(pg_out.sqlstate, pg_out.stderr)
                and is_valid_invariant8_eval_order_error(yaap_out.sqlstate, yaap_out.stderr)
            )
            if (same_state and not has_yaap_engine_error_marker(yaap_out.stderr)) or both_valid_eval_errors:
                status = (
                    STATUS_EXPECTED_FALLBACK
                    if (case.expected_mode == "expected_fallback" and not used_yaap)
                    else STATUS_YAAP_PASS
                )
                return CaseResult(
                    case_id=case.case_id,
                    suite=suite,
                    category=case.category,
                    sql=case.sql,
                    status=status,
                    expected_mode=case.expected_mode,
                    actual_path=actual_path,
                    detail=f"Matched error SQLSTATE={pg_out.sqlstate}/{yaap_out.sqlstate}",
                    pg_sqlstate=pg_out.sqlstate,
                    yaap_sqlstate=yaap_out.sqlstate,
                    elapsed_ms=total_ms,
                    gucs=yaap_gucs,
                    explain_snippet=exp_text[:400],
                )
            # Invariant #8: stricter uniform ACL enforcement on YAAP (YAAP 42501 vs PG non-42501 error)
            if (
                yaap_out.sqlstate == "42501"
                and not has_yaap_engine_error_marker(yaap_out.stderr)
                and not pg_out.sqlstate.startswith(("53", "57", "XX"))
            ):
                return CaseResult(
                    case_id=case.case_id,
                    suite=suite,
                    category=case.category,
                    sql=case.sql,
                    status=STATUS_YAAP_PASS,
                    expected_mode=case.expected_mode,
                    actual_path=actual_path,
                    detail="Invariant #8 uniform strict ACL enforcement on YAAP (42501)",
                    pg_sqlstate=pg_out.sqlstate,
                    yaap_sqlstate=yaap_out.sqlstate,
                    elapsed_ms=total_ms,
                    gucs=yaap_gucs,
                    explain_snippet=exp_text[:400],
                )
            res = CaseResult(
                case_id=case.case_id,
                suite=suite,
                category=case.category,
                sql=case.sql,
                status=STATUS_YAAP_ERROR_MISMATCH,
                expected_mode=case.expected_mode,
                actual_path=actual_path,
                detail=(
                    f"SQLSTATE mismatch: pg={pg_out.sqlstate} ({pg_out.stderr.strip()[:160]}) "
                    f"vs yaap={yaap_out.sqlstate} ({yaap_out.stderr.strip()[:160]})"
                ),
                pg_sqlstate=pg_out.sqlstate,
                yaap_sqlstate=yaap_out.sqlstate,
                elapsed_ms=total_ms,
                gucs=yaap_gucs,
                explain_snippet=exp_text[:400],
            )
            if out_dir:
                export_failure_bundle(out_dir, res, schema_sql=schema_sql)
            return res

        # One succeeded and the other failed: check AGENTS.md Invariant #8 exemptions
        if not (case.expected_mode == "expected_fallback" and case.strict_fallback):
            # 4a. Stricter uniform ACL enforcement (YAAP 42501 vs PG ok)
            if (
                pg_out.ok
                and (not yaap_out.ok)
                and yaap_out.sqlstate == "42501"
                and not has_yaap_engine_error_marker(yaap_out.stderr)
            ):
                return CaseResult(
                    case_id=case.case_id,
                    suite=suite,
                    category=case.category,
                    sql=case.sql,
                    status=STATUS_YAAP_PASS,
                    expected_mode=case.expected_mode,
                    actual_path=actual_path,
                    detail="Invariant #8 uniform strict ACL enforcement on YAAP (42501)",
                    pg_sqlstate=pg_out.sqlstate,
                    yaap_sqlstate=yaap_out.sqlstate,
                    pg_rows=len(pg_out.rows),
                    elapsed_ms=total_ms,
                    gucs=yaap_gucs,
                    explain_snippet=exp_text[:400],
                )
            # 4b. PG plan-time / dead-branch / empty-short-circuit / unused-projection error vs YAAP ok
            sql_up = case.sql.upper()
            yaap_root_empty = yaap_explain_root_is_empty(exp_text)
            has_join = "JOIN" in sql_up
            has_subquery_or_window = any(
                kw in sql_up
                for kw in ("LATERAL", "OVER", "(SELECT", "WITH ")
            )
            has_structural_scope = has_join or has_subquery_or_window
            has_short_circuit_shape = (
                has_structural_scope
                or yaap_root_empty
                or any(
                    kw in sql_up
                    for kw in (
                        "CASE",
                        "COALESCE",
                        "NULLIF",
                        " AND ",
                        " OR ",
                        "WHERE FALSE",
                        "WHERE NULL",
                    )
                )
            )
            if (
                used_yaap
                and (not pg_out.ok)
                and yaap_out.ok
                and has_short_circuit_shape
                and (not pg_out.sqlstate.startswith("21") or len(yaap_out.rows) == 0)
                and is_valid_invariant8_eval_order_error(pg_out.sqlstate, pg_out.stderr)
            ):
                pg_exp_ok, pg_exp_txt, _ = cluster.explain_query(
                    case.sql, dbname=dbname, timeout=case.timeout, load_yaap=True, gucs=pg_gucs
                )
                pg_exp_low = pg_exp_txt.lower()
                rf_pruned_unmatched = False
                if (
                    has_join
                    and (", rf=" in exp_text)
                    and not pg_out.sqlstate.startswith("21")
                ):
                    cur_dis = str(yaap_gucs.get("pg_yaap.disabled_optimizers", "")).strip()
                    rf_dis = (
                        f"{cur_dis},join_runtime_filter"
                        if (cur_dis and cur_dis.lower() not in ("none", "all"))
                        else "join_runtime_filter"
                    )
                    rf_gucs = dict(yaap_gucs)
                    rf_gucs["pg_yaap.disabled_optimizers"] = rf_dis
                    rf_probe = cluster.fetch_query(
                        case.sql,
                        dbname=dbname,
                        timeout=case.timeout,
                        load_yaap=True,
                        gucs=rf_gucs,
                    )
                    rf_pruned_unmatched = (
                        (not rf_probe.crashed)
                        and (not rf_probe.timed_out)
                        and (not rf_probe.ok)
                        and is_valid_invariant8_eval_order_error(
                            rf_probe.sqlstate, rf_probe.stderr
                        )
                    )
                if (
                    (not pg_exp_ok)
                    or rf_pruned_unmatched
                    or (
                        len(yaap_out.rows) == 0
                        and (
                            (yaap_root_empty and not pg_out.sqlstate.startswith("21"))
                            or has_subquery_or_window
                            or (has_join and pg_out.sqlstate in {"3D000", "3F000", "42602", "42P01", "42704"})
                        )
                    )
                    or any(m in pg_exp_low for m in ("subquery scan", "cte scan", "windowagg"))
                ):
                    return CaseResult(
                        case_id=case.case_id,
                        suite=suite,
                        category=case.category,
                        sql=case.sql,
                        status=STATUS_YAAP_PASS,
                        expected_mode=case.expected_mode,
                        actual_path=actual_path,
                        detail=f"Invariant #8 dead-branch/empty short-circuit (pg={pg_out.sqlstate}, yaap_rows={len(yaap_out.rows)})",
                        pg_sqlstate=pg_out.sqlstate,
                        yaap_rows=len(yaap_out.rows),
                        elapsed_ms=total_ms,
                        gucs=yaap_gucs,
                        explain_snippet=exp_text[:400],
                    )
            # 4c. PG 0-row NestedLoop/InitPlan short-circuit (or uncorrelated subquery join) vs YAAP valid eval-order error
            has_case_or_coalesce = any(kw in sql_up for kw in ("CASE", "COALESCE", "NULLIF"))
            has_uncorr_subq_join = yaap_explain_has_uncorrelated_subquery_join(exp_text) and "(SELECT" in sql_up
            if (
                used_yaap
                and pg_out.ok
                and (not yaap_out.ok)
                and (
                    (not yaap_out.sqlstate.startswith("21"))
                    or (has_subquery_or_window and not has_case_or_coalesce)
                )
                and (
                    (
                        len(pg_out.rows) == 0
                        and has_structural_scope
                        and ((not has_case_or_coalesce) or has_uncorr_subq_join)
                    )
                    or (has_uncorr_subq_join and not yaap_out.sqlstate.startswith("21"))
                )
                and (
                    not is_pg_nondet_collation_error(yaap_out.sqlstate, yaap_out.stderr)
                    or not sql_has_case_guarding_nondet_op(case.sql)
                )
                and (
                    not is_pg_indeterminate_collation_error(yaap_out.sqlstate, yaap_out.stderr)
                    or not sql_has_case_guarding_indet_collation_op(case.sql, yaap_out.stderr)
                )
                and is_valid_invariant8_eval_order_error(yaap_out.sqlstate, yaap_out.stderr)
            ):
                return CaseResult(
                    case_id=case.case_id,
                    suite=suite,
                    category=case.category,
                    sql=case.sql,
                    status=STATUS_YAAP_PASS,
                    expected_mode=case.expected_mode,
                    actual_path=actual_path,
                    detail=f"Invariant #8 empty-result/uncorrelated eval-order difference (pg_rows={len(pg_out.rows)}, yaap={yaap_out.sqlstate})",
                    yaap_sqlstate=yaap_out.sqlstate,
                    pg_rows=len(pg_out.rows),
                    elapsed_ms=total_ms,
                    gucs=yaap_gucs,
                    explain_snippet=exp_text[:400],
                )

        res = CaseResult(
            case_id=case.case_id,
            suite=suite,
            category=case.category,
            sql=case.sql,
            status=STATUS_YAAP_ERROR_MISMATCH if used_yaap else STATUS_FALLBACK_ERROR,
            expected_mode=case.expected_mode,
            actual_path=actual_path,
            detail=(
                f"Execution outcome mismatch: pg_ok={pg_out.ok} (sqlstate={pg_out.sqlstate}) "
                f"vs yaap_ok={yaap_out.ok} (sqlstate={yaap_out.sqlstate}); "
                f"pg_err={pg_out.stderr.strip()[:160]} yaap_err={yaap_out.stderr.strip()[:160]}"
            ),
            pg_sqlstate=pg_out.sqlstate,
            yaap_sqlstate=yaap_out.sqlstate,
            pg_rows=len(pg_out.rows),
            yaap_rows=len(yaap_out.rows),
            elapsed_ms=total_ms,
            gucs=yaap_gucs,
            explain_snippet=exp_text[:400],
        )
        if out_dir:
            export_failure_bundle(out_dir, res, schema_sql=schema_sql)
        return res

    # 5. Both succeeded -> compare result sets
    eq, diff_msg = compare_results(
        pg_out.rows,
        yaap_out.rows,
        ordered=case.ordered,
        float_rtol=case.float_rtol,
        float_atol=case.float_atol,
    )
    if not eq:
        status = STATUS_YAAP_WRONG_RESULT if used_yaap else STATUS_FALLBACK_ERROR
        res = CaseResult(
            case_id=case.case_id,
            suite=suite,
            category=case.category,
            sql=case.sql,
            status=status,
            expected_mode=case.expected_mode,
            actual_path=actual_path,
            detail=diff_msg,
            pg_rows=len(pg_out.rows),
            yaap_rows=len(yaap_out.rows),
            elapsed_ms=total_ms,
            gucs=yaap_gucs,
            explain_snippet=exp_text[:400],
        )
        if out_dir:
            export_failure_bundle(out_dir, res, schema_sql=schema_sql)
        return res

    # 6. Results match -> verify execution path matches expectation
    if case.expected_mode == "yaap" and not used_yaap:
        res = CaseResult(
            case_id=case.case_id,
            suite=suite,
            category=case.category,
            sql=case.sql,
            status=STATUS_UNEXPECTED_FALLBACK,
            expected_mode=case.expected_mode,
            actual_path=actual_path,
            detail="Query expected to run on YAAP fell back to native PostgreSQL",
            pg_rows=len(pg_out.rows),
            yaap_rows=len(yaap_out.rows),
            elapsed_ms=total_ms,
            gucs=yaap_gucs,
            explain_snippet=exp_text[:600],
        )
        if out_dir:
            export_failure_bundle(out_dir, res, schema_sql=schema_sql)
        return res

    if case.expected_mode == "expected_fallback" and case.strict_fallback and used_yaap:
        res = CaseResult(
            case_id=case.case_id,
            suite=suite,
            category=case.category,
            sql=case.sql,
            status=STATUS_YAAP_ERROR_MISMATCH,
            expected_mode=case.expected_mode,
            actual_path=actual_path,
            detail="Query required to fall back to PostgreSQL was unexpectedly claimed by YAAP",
            pg_rows=len(pg_out.rows),
            yaap_rows=len(yaap_out.rows),
            elapsed_ms=total_ms,
            gucs=yaap_gucs,
            explain_snippet=exp_text[:600],
        )
        if out_dir:
            export_failure_bundle(out_dir, res, schema_sql=schema_sql)
        return res

    final_status = STATUS_YAAP_PASS if used_yaap else STATUS_EXPECTED_FALLBACK
    return CaseResult(
        case_id=case.case_id,
        suite=suite,
        category=case.category,
        sql=case.sql,
        status=final_status,
        expected_mode=case.expected_mode,
        actual_path=actual_path,
        pg_rows=len(pg_out.rows),
        yaap_rows=len(yaap_out.rows),
        elapsed_ms=total_ms,
        gucs=yaap_gucs,
        explain_snippet=exp_text[:300],
    )


def run_diff_suite(
    cluster: DisposablePGCluster,
    cases: Sequence[DiffCase],
    suite: str = "sql_diff",
    extra_yaap_gucs: Optional[dict[str, str]] = None,
    dbname: str = "postgres",
    out_dir: Optional[Path] = None,
    schema_sql: str = "",
) -> list[CaseResult]:
    results: list[CaseResult] = []
    for case in cases:
        res = run_diff_case(
            cluster,
            case,
            suite=suite,
            extra_yaap_gucs=extra_yaap_gucs,
            dbname=dbname,
            out_dir=out_dir,
            schema_sql=schema_sql,
        )
        results.append(res)
        if res.status == STATUS_CRASH and not cluster.is_alive():
            break
    return results
