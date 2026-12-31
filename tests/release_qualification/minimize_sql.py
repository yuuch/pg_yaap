"""Automatic SQL Minimizer for failing pg_yaap differential test cases.

Takes a failing SQL query and shrinks WHERE clauses, SELECT expressions,
HAVING / ORDER BY / LIMIT clauses, and whitespace while strictly preserving
the target failure status (e.g. YAAP_WRONG_RESULT, UNEXPECTED_FALLBACK, CRASH).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from .common import DisposablePGCluster
from .diff_runner import DiffCase, run_diff_case


def _candidate_reductions(sql: str) -> list[str]:
    """Generate simpler SQL candidates by removing optional clauses/predicates."""
    cands: list[str] = []
    s = " ".join(sql.split())

    for pat in [
        r"\s+OFFSET\s+\d+",
        r"\s+LIMIT\s+\d+",
        r"\s+HAVING\s+[^;]+?(?=\s+ORDER\s+BY|\s+LIMIT|$)",
        r"\s+ORDER\s+BY\s+[^;]+?(?=\s+LIMIT|\s+OFFSET|$)",
    ]:
        new_s = re.sub(pat, "", s, flags=re.IGNORECASE).strip()
        if new_s and new_s != s:
            cands.append(new_s)

    m = re.search(r"\bWHERE\b(.*?)(\bGROUP\s+BY\b|\bORDER\s+BY\b|\bLIMIT\b|$)", s, flags=re.IGNORECASE)
    if m:
        where_body = m.group(1).strip()
        no_where = (s[: m.start()] + " " + s[m.end(1) :]).strip()
        cands.append(" ".join(no_where.split()))
        parts = [p.strip() for p in re.split(r"\s+AND\s+", where_body, flags=re.IGNORECASE) if p.strip()]
        if len(parts) > 1:
            for i in range(len(parts)):
                reduced = " AND ".join(parts[:i] + parts[i + 1 :])
                cand = s[: m.start(1)] + " " + reduced + " " + s[m.end(1) :]
                cands.append(" ".join(cand.split()))

    ms = re.match(r"^SELECT\s+(DISTINCT\s+)?(.*?)\s+FROM\s+(.*)$", s, flags=re.IGNORECASE)
    if ms:
        dist = ms.group(1) or ""
        proj_str = ms.group(2)
        rest = ms.group(3)
        cols: list[str] = []
        depth = 0
        cur: list[str] = []
        for ch in proj_str:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth = max(0, depth - 1)
            if ch == "," and depth == 0:
                cols.append("".join(cur).strip())
                cur = []
            else:
                cur.append(ch)
        if cur:
            cols.append("".join(cur).strip())
        if len(cols) > 1:
            for i in range(len(cols)):
                reduced_cols = ", ".join(cols[:i] + cols[i + 1 :])
                cands.append(f"SELECT {dist}{reduced_cols} FROM {rest}")

    seen: set[str] = set()
    uniq: list[str] = []
    for c in cands:
        if c not in seen and len(c) < len(s):
            seen.add(c)
            uniq.append(c)
    return uniq


def minimize_failing_sql(
    cluster: DisposablePGCluster,
    sql: str,
    target_status: str,
    ordered: bool = False,
    expected_mode: str = "yaap",
    gucs: Optional[dict[str, str]] = None,
    max_rounds: int = 12,
) -> str:
    """Iteratively shrink SQL while preserving target_status."""
    best = " ".join(sql.split())
    for _ in range(max_rounds):
        improved = False
        for cand in _candidate_reductions(best):
            if not cluster.is_alive():
                return best
            res = run_diff_case(
                cluster,
                DiffCase(
                    case_id="minimize_probe",
                    category="minimize",
                    sql=cand,
                    ordered=ordered,
                    expected_mode=expected_mode,
                    gucs=dict(gucs or {}),
                ),
            )
            if res.status == target_status:
                best = cand
                improved = True
                break
        if not improved:
            break
    return best


ALL_OPTIMIZER_PASSES: tuple[str, ...] = (
    "constant_simplification",
    "mark_join_simplification",
    "outer_join_simplification",
    "join_predicate_extraction",
    "filter_pushdown",
    "onetime_gate_extraction",
    "single_join_placement",
    "empty_result_pullup",
    "predicate_propagation",
    "window_rank_pushdown",
    "scan_filter_folding",
    "remove_unused_columns",
    "empty_projection_elimination",
    "semi_join_simplification",
    "join_order",
    "eager_aggregation",
    "scalar_aggregate_fusion",
    "correlated_aggregate_reuse",
    "self_join_aggregate_rewrite",
    "common_subplan_elimination",
    "limit_pushdown",
    "residual_join_filter_folding",
    "predicate_ordering",
    "partition_pruning",
    "join_runtime_filter",
)


def bisect_culprit_optimizer_pass(
    cluster: DisposablePGCluster,
    sql: str,
    target_status: str,
    ordered: bool = False,
    expected_mode: str = "yaap",
    gucs: Optional[dict[str, str]] = None,
) -> Optional[str]:
    """Identify the single optimizer pass whose disabling eliminates target_status.

    Returns:
      - Pass name (e.g. "filter_pushdown") if disabling that single pass fixes the failure.
      - "multiple" if disabling all passes fixes it, but no single pass suffices.
      - None if disabling all passes still reproduces the failure (not a logical optimizer pass bug).
    """
    if not cluster.is_alive():
        return None
    base_gucs = dict(gucs or {})

    def _still_fails(disabled_csv: str) -> bool:
        if not cluster.is_alive():
            return False
        probe_gucs = dict(base_gucs)
        probe_gucs["pg_yaap.disabled_optimizers"] = disabled_csv
        res = run_diff_case(
            cluster,
            DiffCase(
                case_id="bisect_probe",
                category="bisect",
                sql=sql,
                ordered=ordered,
                expected_mode=expected_mode,
                gucs=probe_gucs,
            ),
        )
        return res.status == target_status

    if _still_fails("all"):
        return None

    # Binary search over ALL_OPTIMIZER_PASSES for a single culprit pass.
    candidates = list(ALL_OPTIMIZER_PASSES)
    while len(candidates) > 1:
        mid = len(candidates) // 2
        left = candidates[:mid]
        if not _still_fails(",".join(left)):
            candidates = left
        else:
            candidates = candidates[mid:]

    if candidates and not _still_fails(candidates[0]):
        return candidates[0]

    # Fallback linear scan in case pass interactions masked the binary split.
    for p in ALL_OPTIMIZER_PASSES:
        if not _still_fails(p):
            return p
    return "multiple"


def write_regression_case(
    out_path: Path,
    case_id: str,
    status: str,
    minimized_sql: str,
    original_sql: str,
    detail: str,
    culprit_optimizer_pass: Optional[str] = None,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    culprit_line = (
        f"-- Culprit optimizer pass: {culprit_optimizer_pass}\n"
        if culprit_optimizer_pass
        else ""
    )
    out_path.write_text(
        f"-- Auto-minimized regression case: {case_id}\n"
        f"-- Failure class: {status}\n"
        f"{culprit_line}"
        f"-- Detail: {detail}\n"
        f"-- Original SQL:\n--   {' '.join(original_sql.split())}\n\n"
        f"{minimized_sql.rstrip(';')};\n"
    )
