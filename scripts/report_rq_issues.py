#!/usr/bin/env python3
"""Aggregate Release Qualification CI results and file deduplicated GitHub issues.

Scans downloaded qualification artifacts (summary.json from qualification-suite,
sanitizer-check, and failed build-compatibility-matrix jobs) plus any failed
workflow jobs without a JSON report, groups failures by a stable fingerprint,
writes a Markdown summary, and optionally creates deduplicated GitHub issues
using the `gh` CLI.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

PASSING_STATUSES = {"YAAP_PASS", "EXPECTED_FALLBACK"}
FINGERPRINT_RE = re.compile(r"<!--\s*rq-fingerprint:\s*([a-f0-9]+)\s*-->")
RANDOM_ID_RE = re.compile(r"^(?:rand|random|tlp)[_-]\d+", re.IGNORECASE)

LABEL_COLOR = "0e8a16"
LABEL_DESC = "Automated failures from daily Release Qualification CI"


def normalize_signature_text(text: str) -> str:
    """Normalize volatile tokens (numbers, hex addrs, temp paths, samples) for deduplication."""
    if not text:
        return ""
    s = text.strip().splitlines()[0]
    # Drop sample row payloads that vary per seed
    s = re.split(r";\s*pg_sample=", s, maxsplit=1)[0]
    s = re.split(r":\s*pg=\(", s, maxsplit=1)[0]
    s = re.sub(r"0x[0-9a-fA-F]+", "<hex>", s)
    s = re.sub(r"/tmp/pg_yaap_rq_[A-Za-z0-9_.-]+", "/tmp/<rq_tmp>", s)
    s = re.sub(r"\bport=\d+\b", "port=<N>", s)
    s = re.sub(r"\bpid\s+\d+\b", "pid <N>", s, flags=re.IGNORECASE)
    s = re.sub(r"\b\d+\b", "<N>", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s[:200]


def is_randomized_case(suite: str, case_id: str) -> bool:
    if suite.lower() in {"random", "randomized", "tlp"}:
        return True
    return bool(RANDOM_ID_RE.match(case_id or ""))


def compute_case_fingerprint(case: dict[str, Any]) -> str:
    suite = str(case.get("suite") or "unknown")
    category = str(case.get("category") or "unknown")
    status = str(case.get("status") or "UNKNOWN")
    case_id = str(case.get("case_id") or "")

    if is_randomized_case(suite, case_id):
        actual_path = str(case.get("actual_path") or "")
        pg_sqlstate = str(case.get("pg_sqlstate") or "")
        yaap_sqlstate = str(case.get("yaap_sqlstate") or "")
        norm_detail = normalize_signature_text(str(case.get("detail") or ""))
        raw = (
            f"random|{suite}|{category}|{status}|{actual_path}|"
            f"{pg_sqlstate}|{yaap_sqlstate}|{norm_detail}"
        )
    else:
        raw = f"case|{suite}|{category}|{status}|{case_id}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


def compute_incomplete_fingerprint(report_name: str, reasons: list[str]) -> str:
    norm = normalize_signature_text("; ".join(reasons))
    raw = f"incomplete|{report_name}|{norm}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


def compute_job_fingerprint(job_name: str) -> str:
    raw = f"job|{job_name}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


@dataclass
class FailureGroup:
    fingerprint: str
    kind: str  # "case" | "incomplete" | "job"
    suite: str
    category: str
    status: str
    title: str
    report_names: set[str] = field(default_factory=set)
    case_ids: list[str] = field(default_factory=list)
    count: int = 0
    sample_sql: str = ""
    minimized_sql: str = ""
    detail: str = ""
    expected_mode: str = ""
    actual_path: str = ""
    pg_sqlstate: str = ""
    yaap_sqlstate: str = ""
    explain_snippet: str = ""
    profile: str = ""
    seed: str = ""
    pg_version: str = ""


def load_summaries(results_dir: Path) -> list[tuple[str, dict[str, Any]]]:
    summaries: list[tuple[str, dict[str, Any]]] = []
    if not results_dir.exists():
        return summaries
    for path in sorted(results_dir.rglob("summary.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"WARNING: failed to parse {path}: {exc}", file=sys.stderr)
            continue
        rel_parent = path.parent.relative_to(results_dir)
        report_name = str(rel_parent) if str(rel_parent) != "." else "root"
        summaries.append((report_name, data))
    return summaries


def aggregate_failures(
    summaries: list[tuple[str, dict[str, Any]]],
    failed_jobs: list[str],
    default_profile: str = "",
    default_seed: str = "",
    default_pg_major: str = "",
) -> tuple[dict[str, FailureGroup], dict[str, Any]]:
    groups: dict[str, FailureGroup] = {}
    stats: dict[str, Any] = {
        "reports_scanned": len(summaries),
        "total_cases": 0,
        "passed_cases": 0,
        "failed_cases": 0,
        "incomplete_reports": 0,
        "failed_jobs": list(failed_jobs),
        "reports": [],
    }

    covered_report_keywords: set[str] = set()

    for report_name, data in summaries:
        meta = data.get("meta") or {}
        results = data.get("results") or []
        minimized_list = data.get("minimized") or []
        minimized_by_id = {
            str(item.get("case_id")): str(item.get("minimized_sql") or "")
            for item in minimized_list
            if item.get("case_id")
        }

        verdict = str(meta.get("verdict") or "UNKNOWN")
        profile = str(meta.get("profile") or default_profile)
        seed = str(meta.get("seed") if meta.get("seed") is not None else default_seed)
        pg_version = str(meta.get("pg_version") or (f"PG {default_pg_major}" if default_pg_major else ""))
        reasons = [str(r) for r in (meta.get("reasons") or [])]

        report_failed = 0
        report_passed = 0
        for case in results:
            status = str(case.get("status") or "UNKNOWN")
            if status in PASSING_STATUSES:
                report_passed += 1
                continue
            report_failed += 1
            fp = compute_case_fingerprint(case)
            case_id = str(case.get("case_id") or "unknown")
            suite = str(case.get("suite") or "unknown")
            category = str(case.get("category") or "unknown")
            min_sql = minimized_by_id.get(case_id, "")

            if fp not in groups:
                if is_randomized_case(suite, case_id):
                    title = f"[RQ] {status} in {suite}/{category}"
                else:
                    title = f"[RQ] {status} in {suite}/{category}: {case_id}"
                groups[fp] = FailureGroup(
                    fingerprint=fp,
                    kind="case",
                    suite=suite,
                    category=category,
                    status=status,
                    title=title[:140],
                    sample_sql=str(case.get("sql") or ""),
                    minimized_sql=min_sql,
                    detail=str(case.get("detail") or ""),
                    expected_mode=str(case.get("expected_mode") or ""),
                    actual_path=str(case.get("actual_path") or ""),
                    pg_sqlstate=str(case.get("pg_sqlstate") or ""),
                    yaap_sqlstate=str(case.get("yaap_sqlstate") or ""),
                    explain_snippet=str(case.get("explain_snippet") or ""),
                    profile=profile,
                    seed=seed,
                    pg_version=pg_version,
                )
            grp = groups[fp]
            grp.count += 1
            grp.report_names.add(report_name)
            if case_id not in grp.case_ids and len(grp.case_ids) < 20:
                grp.case_ids.append(case_id)
            if min_sql and not grp.minimized_sql:
                grp.minimized_sql = min_sql

        if verdict == "INCOMPLETE" or (verdict != "PASS" and report_failed == 0):
            stats["incomplete_reports"] += 1
            fp = compute_incomplete_fingerprint(report_name, reasons)
            if fp not in groups:
                groups[fp] = FailureGroup(
                    fingerprint=fp,
                    kind="incomplete",
                    suite="qualification",
                    category=report_name,
                    status=verdict,
                    title=f"[RQ] {verdict} in {report_name}"[:140],
                    detail="\n".join(reasons) if reasons else f"Verdict={verdict} with 0 failing cases recorded.",
                    profile=profile,
                    seed=seed,
                    pg_version=pg_version,
                )
            groups[fp].count += 1
            groups[fp].report_names.add(report_name)

        if report_failed > 0 or verdict != "PASS":
            lower = report_name.lower()
            if "sanitizer" in lower:
                covered_report_keywords.add("sanitizer-check")
            elif "matrix" in lower:
                covered_report_keywords.add("build-compatibility-matrix")
            elif "qualification" in lower or "rq_results" in lower:
                covered_report_keywords.add("qualification-suite")

        stats["total_cases"] += len(results)
        stats["passed_cases"] += report_passed
        stats["failed_cases"] += report_failed
        stats["reports"].append(
            {
                "report": report_name,
                "verdict": verdict,
                "profile": profile,
                "seed": seed,
                "total": len(results),
                "passed": report_passed,
                "failed": report_failed,
            }
        )

    # Record job-level failures that produced no summary.json (e.g. build break, slt-differential)
    for job in failed_jobs:
        job = job.strip()
        if not job or job in covered_report_keywords:
            continue
        fp = compute_job_fingerprint(job)
        if fp not in groups:
            groups[fp] = FailureGroup(
                fingerprint=fp,
                kind="job",
                suite="ci-job",
                category=job,
                status="JOB_FAILED",
                title=f"[RQ] CI job failed: {job}"[:140],
                detail=(
                    f"Workflow job `{job}` failed without a structured failure record in "
                    f"`summary.json`. Inspect the Actions run logs for details."
                ),
                profile=default_profile,
                seed=default_seed,
                pg_version=f"PG {default_pg_major}" if default_pg_major else "",
            )
        groups[fp].count += 1
        groups[fp].report_names.add(job)

    return groups, stats


def render_issue_body(
    grp: FailureGroup,
    commit: str,
    run_url: str,
    pg_major: str,
) -> str:
    lines: list[str] = [
        f"<!-- rq-fingerprint: {grp.fingerprint} -->",
        "",
        "Automated failure detected by **Release Qualification** CI.",
        "",
        "| Field | Value |",
        "| --- | --- |",
        f"| Fingerprint | `{grp.fingerprint}` |",
        f"| Suite / Category | `{grp.suite}` / `{grp.category}` |",
        f"| Status | `{grp.status}` |",
        f"| Occurrences (this run) | `{grp.count}` |",
        f"| Profile | `{grp.profile or 'unknown'}` |",
        f"| Seed | `{grp.seed or 'unknown'}` |",
        f"| PostgreSQL | `{grp.pg_version or (f'PG {pg_major}' if pg_major else 'unknown')}` |",
        f"| Commit | `{commit or 'unknown'}` |",
        f"| Workflow Run | {run_url or 'N/A'} |",
    ]
    if grp.report_names:
        lines.append(f"| Artifacts / Jobs | `{', '.join(sorted(grp.report_names))}` |")
    if grp.case_ids:
        sample_ids = ", ".join(f"`{cid}`" for cid in grp.case_ids[:10])
        lines.append(f"| Sample Case IDs | {sample_ids} |")
    if grp.expected_mode or grp.actual_path:
        lines.append(
            f"| Execution Path | expected=`{grp.expected_mode or '-'}` actual=`{grp.actual_path or '-'}` |"
        )
    if grp.pg_sqlstate or grp.yaap_sqlstate:
        lines.append(
            f"| SQLSTATE | pg=`{grp.pg_sqlstate or '-'}` yaap=`{grp.yaap_sqlstate or '-'}` |"
        )

    if grp.detail:
        lines += [
            "",
            "### Failure Detail",
            "```text",
            grp.detail[:3000],
            "```",
        ]

    if grp.minimized_sql:
        lines += [
            "",
            "### Minimized SQL",
            "```sql",
            grp.minimized_sql.strip()[:4000],
            "```",
        ]

    if grp.sample_sql and grp.sample_sql.strip() != grp.minimized_sql.strip():
        lines += [
            "",
            "### Original SQL",
            "```sql",
            grp.sample_sql.strip()[:4000],
            "```",
        ]

    if grp.explain_snippet:
        lines += [
            "",
            "### EXPLAIN Snippet",
            "```text",
            grp.explain_snippet.strip()[:2000],
            "```",
        ]

    if grp.kind == "case" and grp.suite not in {"ci-job", "qualification"}:
        profile_arg = grp.profile or "nightly"
        seed_arg = grp.seed or "20261209"
        lines += [
            "",
            "### Local Reproduction",
            "```bash",
            "python3 -m tests.release_qualification.run_qualification \\",
            f"  --profile {profile_arg} \\",
            f"  --modules {grp.suite} \\",
            f"  --seed {seed_arg} \\",
            "  --minimize-failures",
            "```",
        ]

    return "\n".join(lines) + "\n"


def fetch_existing_open_issues(label: str) -> list[dict[str, Any]]:
    cmd = [
        "gh",
        "issue",
        "list",
        "--label",
        label,
        "--state",
        "open",
        "--limit",
        "200",
        "--json",
        "number,title,body",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"WARNING: gh issue list failed: {res.stderr.strip()}", file=sys.stderr)
        return []
    try:
        return json.loads(res.stdout or "[]")
    except json.JSONDecodeError:
        return []


def index_existing_fingerprints(issues: list[dict[str, Any]]) -> dict[str, int]:
    mapping: dict[str, int] = {}
    for issue in issues:
        body = str(issue.get("body") or "")
        match = FINGERPRINT_RE.search(body)
        if match:
            mapping[match.group(1)] = int(issue.get("number") or 0)
    return mapping


def ensure_label(label: str, dry_run: bool) -> None:
    if dry_run:
        return
    subprocess.run(
        [
            "gh",
            "label",
            "create",
            label,
            "--color",
            LABEL_COLOR,
            "--description",
            LABEL_DESC,
            "--force",
        ],
        capture_output=True,
        text=True,
    )


def create_github_issue(title: str, body: str, label: str, dry_run: bool) -> Optional[str]:
    if dry_run:
        return "dry-run"
    res = subprocess.run(
        ["gh", "issue", "create", "--title", title, "--body", body, "--label", label],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        print(f"ERROR: gh issue create failed: {res.stderr.strip()}", file=sys.stderr)
        return None
    return res.stdout.strip()


def render_markdown_summary(
    stats: dict[str, Any],
    groups: dict[str, FailureGroup],
    plan: list[dict[str, Any]],
    profile: str,
    seed: str,
    pg_major: str,
) -> str:
    lines: list[str] = [
        "## Release Qualification Summary",
        "",
        f"- **PostgreSQL**: PG {pg_major or 'unknown'}",
        f"- **Profile**: `{profile or 'unknown'}`",
        f"- **Seed**: `{seed or 'unknown'}`",
        f"- **Reports Scanned**: {stats['reports_scanned']}",
        f"- **Cases**: {stats['passed_cases']} passed / {stats['failed_cases']} failed (total {stats['total_cases']})",
    ]
    if stats["failed_jobs"]:
        lines.append(f"- **Failed Jobs**: `{', '.join(stats['failed_jobs'])}`")

    if stats["reports"]:
        lines += [
            "",
            "| Report | Verdict | Profile | Seed | Passed | Failed | Total |",
            "| --- | --- | --- | --- | ---: | ---: | ---: |",
        ]
        for rep in stats["reports"]:
            lines.append(
                f"| `{rep['report']}` | `{rep['verdict']}` | `{rep['profile']}` | "
                f"`{rep['seed']}` | {rep['passed']} | {rep['failed']} | {rep['total']} |"
            )

    if groups:
        lines += [
            "",
            "### Deduplicated Failure Groups",
            "",
            "| Fingerprint | Suite / Category | Status | Count | Issue Action |",
            "| --- | --- | --- | ---: | --- |",
        ]
        plan_by_fp = {item["fingerprint"]: item for item in plan}
        for fp, grp in sorted(groups.items(), key=lambda kv: (-kv[1].count, kv[0])):
            p = plan_by_fp.get(fp, {})
            action = p.get("action", "none")
            if p.get("existing_issue"):
                action = f"duplicate of #{p['existing_issue']}"
            elif p.get("created_url"):
                action = f"created ({p['created_url']})"
            lines.append(
                f"| `{fp}` | `{grp.suite}/{grp.category}` | `{grp.status}` | {grp.count} | {action} |"
            )
    else:
        lines += ["", "All release qualification checks passed with zero failures."]

    return "\n".join(lines) + "\n"


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate Release Qualification results and file deduplicated GitHub issues."
    )
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--failed-jobs", default="", help="Comma-separated failed job names")
    parser.add_argument("--summary-out", type=Path, default=None)
    parser.add_argument("--plan-out", type=Path, default=None)
    parser.add_argument("--commit", default="")
    parser.add_argument("--run-url", default="")
    parser.add_argument("--profile", default="")
    parser.add_argument("--seed", default="")
    parser.add_argument("--pg-major", default="")
    parser.add_argument("--label", default="release-qualification")
    parser.add_argument("--max-new-issues", type=int, default=10)
    parser.add_argument("--create-issues", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--existing-issues-json", type=Path, default=None)
    parser.add_argument("--fail-on-failures", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    failed_jobs = [j.strip() for j in args.failed_jobs.split(",") if j.strip()]
    summaries = load_summaries(args.results_dir)
    groups, stats = aggregate_failures(
        summaries,
        failed_jobs=failed_jobs,
        default_profile=args.profile,
        default_seed=args.seed,
        default_pg_major=args.pg_major,
    )

    existing_issues: list[dict[str, Any]] = []
    if args.existing_issues_json and args.existing_issues_json.exists():
        existing_issues = json.loads(args.existing_issues_json.read_text(encoding="utf-8"))
    elif args.create_issues and not args.dry_run and groups:
        existing_issues = fetch_existing_open_issues(args.label)

    existing_fps = index_existing_fingerprints(existing_issues)

    if args.create_issues and groups:
        ensure_label(args.label, dry_run=args.dry_run)

    plan: list[dict[str, Any]] = []
    created_count = 0
    for fp, grp in sorted(groups.items(), key=lambda kv: (-kv[1].count, kv[0])):
        entry: dict[str, Any] = {
            "fingerprint": fp,
            "title": grp.title,
            "status": grp.status,
            "count": grp.count,
            "action": "report-only",
        }
        if fp in existing_fps:
            entry["action"] = "skip-duplicate"
            entry["existing_issue"] = existing_fps[fp]
        elif args.create_issues:
            if created_count >= args.max_new_issues:
                entry["action"] = "skip-cap"
            else:
                body = render_issue_body(grp, args.commit, args.run_url, args.pg_major)
                url = create_github_issue(grp.title, body, args.label, dry_run=args.dry_run)
                if url:
                    entry["action"] = "dry-run-create" if args.dry_run else "created"
                    entry["created_url"] = url
                    created_count += 1
                else:
                    entry["action"] = "create-failed"
        plan.append(entry)

    md = render_markdown_summary(
        stats,
        groups,
        plan,
        profile=args.profile,
        seed=args.seed,
        pg_major=args.pg_major,
    )
    if args.summary_out:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(md, encoding="utf-8")
    else:
        print(md)

    if args.plan_out:
        args.plan_out.parent.mkdir(parents=True, exist_ok=True)
        args.plan_out.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

    if args.fail_on_failures and (groups or failed_jobs):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
