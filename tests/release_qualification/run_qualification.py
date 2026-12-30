#!/usr/bin/env python3
"""Unified pg_yaap Release Qualification Orchestrator & Release Gate.

Usage:
    python3 -m tests.release_qualification.run_qualification --profile smoke
    python3 -m tests.release_qualification.run_qualification --profile pr --output-dir build/rq_out
    python3 -m tests.release_qualification.run_qualification --profile release --minimize-failures
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .common import (
    CaseResult,
    DisposablePGCluster,
    STATUS_CRASH,
    STATUS_EXPECTED_FALLBACK,
    STATUS_YAAP_PASS,
    STATUS_YAAP_WRONG_RESULT,
    default_repo_root,
    discover_pg_bin,
    discover_yaap_lib,
    git_commit_sha,
    write_json_report,
    write_junit_xml,
)
from .corpus.deterministic_corpus import CORPUS_SCHEMA_SQL, build_deterministic_cases
from .diff_runner import run_diff_suite
from .minimize_sql import minimize_failing_sql, write_regression_case
from .random_sql import run_random_suite
from .run_sanitizers import run_sanitizer_suite
from .test_extension_stability import run_extension_stability_suite
from .test_fault_injection import run_fault_injection_suite
from .test_mvcc_isolation import run_mvcc_suite
from .test_parallel_spill_reliability import run_parallel_spill_suite

PROFILE_MODULES = {
    "smoke": ["unit", "corpus", "mvcc", "parallel_spill"],
    "pr": ["unit", "corpus", "random", "mvcc", "parallel_spill", "fault_injection", "extension_stability"],
    "nightly": ["unit", "corpus", "random", "mvcc", "parallel_spill", "fault_injection", "extension_stability", "sanitizers"],
    "release": ["unit", "corpus", "random", "mvcc", "parallel_spill", "fault_injection", "extension_stability", "sanitizers"],
}

PROFILE_RANDOM_COUNTS = {
    "smoke": (10, 4),
    "pr": (40, 8),
    "nightly": (120, 20),
    "release": (80, 16),
}


def run_meson_unit_tests(repo_root: Path, build_dir: Path) -> list[CaseResult]:
    t0 = time.monotonic()
    cmd = ["meson", "test", "-C", str(build_dir), "--print-errorlogs"]
    proc = subprocess.run(cmd, cwd=str(repo_root), capture_output=True, text=True, timeout=180)
    elapsed = (time.monotonic() - t0) * 1000.0
    ok = proc.returncode == 0
    return [
        CaseResult(
            case_id="meson_cpp_unit_tests",
            suite="unit",
            category="cpp_unit",
            sql=" ".join(cmd),
            status=STATUS_YAAP_PASS if ok else STATUS_YAAP_WRONG_RESULT,
            actual_path="yaap",
            detail=(proc.stdout.strip()[-800:] if ok else (proc.stdout[-500:] + "\n" + proc.stderr[-500:])),
            elapsed_ms=elapsed,
        )
    ]


def compute_release_gate(
    all_results: list[CaseResult],
    requested_modules: list[str],
    executed_modules: list[str],
) -> tuple[str, list[str]]:
    """Compute strict Release Gate verdict: PASS, FAIL, or INCOMPLETE."""
    reasons: list[str] = []
    missing = [m for m in requested_modules if m not in executed_modules]
    failures = [r for r in all_results if not r.passed]

    if failures:
        by_status = Counter(r.status for r in failures)
        reasons.append(f"{len(failures)} failed case(s): {dict(by_status)}")
        return "FAIL", reasons
    if missing:
        reasons.append(f"Requested module(s) did not execute: {missing}")
        return "INCOMPLETE", reasons
    if not all_results:
        reasons.append("Zero test cases executed")
        return "INCOMPLETE", reasons
    return "PASS", ["All executed qualification gates passed with zero regressions or unexpected fallbacks."]


def render_markdown_report(
    verdict: str,
    reasons: list[str],
    meta: dict,
    all_results: list[CaseResult],
    minimized_notes: list[dict],
) -> str:
    by_status = Counter(r.status for r in all_results)
    by_suite: dict[str, Counter] = {}
    for r in all_results:
        by_suite.setdefault(r.suite, Counter())[r.status] += 1

    lines: list[str] = [
        "# pg_yaap Release Qualification Report",
        "",
        f"- **Release Gate Verdict**: **{verdict}**",
        f"- **Git Commit**: `{meta['git_commit']}`",
        f"- **Profile**: `{meta['profile']}`",
        f"- **Timestamp (UTC)**: `{meta['timestamp_utc']}`",
        f"- **Platform**: `{meta['platform']}`",
        f"- **PostgreSQL**: `{meta['pg_version']}`",
        f"- **Seed**: `{meta['seed']}`",
        f"- **Total Cases**: `{len(all_results)}` (`{sum(1 for r in all_results if r.passed)}` passed, `{sum(1 for r in all_results if not r.passed)}` failed)",
        "",
        "## Gate Evaluation",
        "",
    ]
    for reason in reasons:
        lines.append(f"- {reason}")

    lines += [
        "",
        "## Status Breakdown (10-Category Taxonomy)",
        "",
        "| Status | Count |",
        "| --- | ---: |",
    ]
    for st, cnt in sorted(by_status.items()):
        lines.append(f"| `{st}` | {cnt} |")

    lines += [
        "",
        "## Suite Summary",
        "",
        "| Suite | Passed | Expected Fallback | Failed | Total |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for suite, counts in by_suite.items():
        yaap_ok = counts.get(STATUS_YAAP_PASS, 0)
        exp_fb = counts.get(STATUS_EXPECTED_FALLBACK, 0)
        tot = sum(counts.values())
        failed = tot - yaap_ok - exp_fb
        lines.append(f"| `{suite}` | {yaap_ok} | {exp_fb} | {failed} | {tot} |")

    failures = [r for r in all_results if not r.passed]
    if failures:
        lines += ["", "## Failure Details & Bug Reports", ""]
        for f in failures:
            lines += [
                f"### `{f.case_id}` (`{f.status}`)",
                f"- **Suite / Category**: `{f.suite}` / `{f.category}`",
                f"- **Expected Mode**: `{f.expected_mode}` | **Actual Path**: `{f.actual_path}`",
                f"- **Detail**: {f.detail}",
                "```sql",
                f.sql.strip(),
                "```",
                "",
            ]

    if minimized_notes:
        lines += ["## Auto-Minimized Regression Cases", ""]
        for m in minimized_notes:
            lines.append(f"- `{m['case_id']}` (`{m['status']}`): saved to `{m['path']}` -> `{m['minimized_sql']}`")

    lines.append("")
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="pg_yaap Release Qualification Runner")
    parser.add_argument("--profile", choices=list(PROFILE_MODULES.keys()), default="pr")
    parser.add_argument("--modules", default="", help="Comma-separated modules overriding profile")
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--random-count", type=int, default=0, help="Override random SQL count")
    parser.add_argument("--pg-bin", default="", help="Path to PostgreSQL bin directory")
    parser.add_argument("--yaap-lib", default="", help="Path to pg_yaap shared library")
    parser.add_argument("--build-dir", default="build", help="Meson build directory for C++ unit tests")
    parser.add_argument("--output-dir", default="build/release_qualification_results")
    parser.add_argument("--minimize-failures", action="store_true", help="Run SQL minimizer on failing differential queries")
    args = parser.parse_args(argv)

    repo_root = default_repo_root()
    pg_bin = discover_pg_bin(args.pg_bin or None)
    yaap_lib = discover_yaap_lib(args.yaap_lib or None, repo_root=repo_root)
    build_dir = (repo_root / args.build_dir) if not Path(args.build_dir).is_absolute() else Path(args.build_dir)
    out_dir = (repo_root / args.output_dir) if not Path(args.output_dir).is_absolute() else Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    modules = (
        [m.strip() for m in args.modules.split(",") if m.strip()]
        if args.modules
        else list(PROFILE_MODULES[args.profile])
    )
    pg_ver = subprocess.check_output([str(pg_bin / "postgres"), "--version"], text=True).strip()

    all_results: list[CaseResult] = []
    executed_modules: list[str] = []
    minimized_notes: list[dict] = []

    print(f"[pg_yaap RQ] profile={args.profile} modules={modules} seed={args.seed}")
    print(f"[pg_yaap RQ] commit={git_commit_sha(repo_root)} pg='{pg_ver}' lib={yaap_lib}")

    # 1. C++ Unit Tests (no PG server required)
    if "unit" in modules:
        print("[pg_yaap RQ] Running C++ unit tests...")
        res = run_meson_unit_tests(repo_root, build_dir)
        all_results.extend(res)
        executed_modules.append("unit")
        print(f"  -> unit: {res[0].status} ({res[0].elapsed_ms:.0f} ms)")

    # 2. PG-backed suites run in a fresh disposable cluster
    pg_modules = [m for m in modules if m in ("corpus", "random", "mvcc", "parallel_spill", "fault_injection", "extension_stability")]
    if pg_modules:
        with DisposablePGCluster(pg_bin=pg_bin, yaap_lib=yaap_lib) as cluster:
            # Load corpus schema once if corpus or random is requested
            if "corpus" in pg_modules or "random" in pg_modules:
                init_out = cluster.exec_sql(CORPUS_SCHEMA_SQL, timeout=60.0)
                if not init_out.ok:
                    raise RuntimeError(f"Failed to initialize corpus schema:\n{init_out.stderr}")

            if "corpus" in pg_modules:
                print("[pg_yaap RQ] Running deterministic SQL correctness corpus...")
                cases = build_deterministic_cases(profile=args.profile)
                res = run_diff_suite(
                    cluster,
                    cases,
                    suite="deterministic_corpus",
                    extra_yaap_gucs={"pg_yaap.parallel_max_workers": "2"},
                    out_dir=out_dir,
                    schema_sql=CORPUS_SCHEMA_SQL,
                )
                all_results.extend(res)
                executed_modules.append("corpus")
                p_cnt = sum(1 for r in res if r.passed)
                print(f"  -> corpus: {p_cnt}/{len(res)} passed")

            if "random" in pg_modules and cluster.is_alive():
                rcnt, tlp_cnt = PROFILE_RANDOM_COUNTS[args.profile]
                if args.random_count > 0:
                    rcnt = args.random_count
                print(f"[pg_yaap RQ] Running randomized SQL + metamorphic suite (seed={args.seed}, n={rcnt}, tlp={tlp_cnt})...")
                res = run_random_suite(
                    cluster,
                    seed=args.seed,
                    count=rcnt,
                    tlp_count=tlp_cnt,
                    out_dir=out_dir,
                    schema_sql=CORPUS_SCHEMA_SQL,
                )
                all_results.extend(res)
                executed_modules.append("random")
                p_cnt = sum(1 for r in res if r.passed)
                print(f"  -> random: {p_cnt}/{len(res)} passed")

            if args.minimize_failures and cluster.is_alive():
                diff_fails = [
                    r for r in all_results
                    if (not r.passed) and r.suite in ("deterministic_corpus", "random_sql") and r.status != STATUS_CRASH
                ]
                for f in diff_fails[:5]:
                    min_sql = minimize_failing_sql(
                        cluster,
                        f.sql,
                        target_status=f.status,
                        expected_mode=f.expected_mode,
                        gucs=f.gucs,
                    )
                    reg_path = out_dir / "regressions" / f"{f.case_id}.sql"
                    write_regression_case(reg_path, f.case_id, f.status, min_sql, f.sql, f.detail)
                    minimized_notes.append({"case_id": f.case_id, "status": f.status, "path": str(reg_path), "minimized_sql": min_sql})

            if "mvcc" in pg_modules and cluster.is_alive():
                print("[pg_yaap RQ] Running MVCC & transaction isolation suite...")
                res = run_mvcc_suite(cluster, out_dir=out_dir)
                all_results.extend(res)
                executed_modules.append("mvcc")
                print(f"  -> mvcc: {sum(1 for r in res if r.passed)}/{len(res)} passed")

            if "parallel_spill" in pg_modules and cluster.is_alive():
                print("[pg_yaap RQ] Running parallel worker, spill & concurrency suite...")
                res = run_parallel_spill_suite(cluster, profile=args.profile, out_dir=out_dir)
                all_results.extend(res)
                executed_modules.append("parallel_spill")
                print(f"  -> parallel_spill: {sum(1 for r in res if r.passed)}/{len(res)} passed")

            if "fault_injection" in pg_modules and cluster.is_alive():
                print("[pg_yaap RQ] Running fault injection & recovery suite...")
                res = run_fault_injection_suite(cluster, out_dir=out_dir)
                all_results.extend(res)
                executed_modules.append("fault_injection")
                print(f"  -> fault_injection: {sum(1 for r in res if r.passed)}/{len(res)} passed")

            if "extension_stability" in pg_modules and cluster.is_alive():
                print("[pg_yaap RQ] Running extension compatibility & repeated execution stability suite...")
                res = run_extension_stability_suite(cluster, profile=args.profile, out_dir=out_dir)
                all_results.extend(res)
                executed_modules.append("extension_stability")
                print(f"  -> extension_stability: {sum(1 for r in res if r.passed)}/{len(res)} passed")

    # 3. ASan + UBSan Sanitizer build, unit tests & live-PG UBSan smoke
    if "sanitizers" in modules:
        print("[pg_yaap RQ] Running ASan + UBSan sanitizer build, unit tests & live-PG UBSan smoke...")
        res = run_sanitizer_suite(repo_root=repo_root, pg_bin=pg_bin)
        all_results.extend(res)
        executed_modules.append("sanitizers")
        s_ok = sum(1 for r in res if r.passed)
        s_ms = sum(r.elapsed_ms for r in res)
        print(f"  -> sanitizers: {s_ok}/{len(res)} passed ({s_ms:.0f} ms)")

    verdict, reasons = compute_release_gate(all_results, modules, executed_modules)
    meta = {
        "git_commit": git_commit_sha(repo_root),
        "profile": args.profile,
        "modules_requested": modules,
        "modules_executed": executed_modules,
        "seed": args.seed,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": f"{platform.system()} {platform.machine()} ({platform.release()})",
        "pg_version": pg_ver,
        "yaap_lib": str(yaap_lib),
        "verdict": verdict,
        "reasons": reasons,
    }

    write_json_report(
        out_dir / "summary.json",
        {"meta": meta, "results": [asdict(r) for r in all_results], "minimized": minimized_notes},
    )
    write_junit_xml(out_dir / "junit.xml", f"pg_yaap_rq_{args.profile}", all_results)
    md = render_markdown_report(verdict, reasons, meta, all_results, minimized_notes)
    (out_dir / "RELEASE_QUALIFICATION_REPORT.md").write_text(md)

    print(f"\n[pg_yaap RQ] === RELEASE GATE: {verdict} ===")
    for r in reasons:
        print(f"[pg_yaap RQ]   - {r}")
    print(f"[pg_yaap RQ] Report: {out_dir / 'RELEASE_QUALIFICATION_REPORT.md'}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
