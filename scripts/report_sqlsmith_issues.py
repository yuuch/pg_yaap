#!/usr/bin/env python3
"""Aggregate multi-shard SQLsmith differential results and file deduplicated GitHub Issues."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

FINGERPRINT_RE = re.compile(r"<!--\s*sqlsmith-fingerprint:\s*([0-9a-fA-F]+)\s*-->")

STATUS_PRIORITY = {
    "CRASH": 0,
    "YAAP_INTERNAL_ERROR": 1,
    "HANG_TIMEOUT": 2,
    "WRONG_RESULT": 3,
    "ERROR_MISMATCH": 4,
}


@dataclass
class AggregatedBug:
    fingerprint: str
    status: str
    summary: str
    actual_path: str
    stmt_kind: str
    total_count: int
    shards: list[str] = field(default_factory=list)
    seed: int = 0
    query_index: int = 0
    minimized_sql: str = ""
    original_sql: str = ""
    pg_sqlstate: str = ""
    yaap_sqlstate: str = ""
    pg_error: str = ""
    yaap_error: str = ""
    detail: str = ""
    explain_text: str = ""
    backtrace: str = ""
    pg_log_tail: str = ""
    gucs: dict[str, str] = field(default_factory=dict)
    intermittent: bool = False


def load_shard_results(results_dir: Path) -> tuple[list[dict[str, Any]], dict[str, AggregatedBug]]:
    summary_files = sorted(results_dir.rglob("summary.json"))
    shards: list[dict[str, Any]] = []
    merged: dict[str, AggregatedBug] = {}

    def _merge_bug(b: dict[str, Any], shard_name: str) -> None:
        fp = str(b.get("fingerprint", "")).strip()
        if not fp:
            return
        cnt = int(b.get("count", 1))
        cur = merged.get(fp)
        if cur is None:
            merged[fp] = AggregatedBug(
                fingerprint=fp,
                status=str(b.get("status", "UNKNOWN")),
                summary=str(b.get("summary", "")),
                actual_path=str(b.get("actual_path", "unknown")),
                stmt_kind=str(b.get("stmt_kind", "other")),
                total_count=cnt,
                shards=[shard_name],
                seed=int(b.get("seed", 0)),
                query_index=int(b.get("query_index", 0)),
                minimized_sql=str(b.get("minimized_sql", b.get("original_sql", ""))),
                original_sql=str(b.get("original_sql", "")),
                pg_sqlstate=str(b.get("pg_sqlstate", "")),
                yaap_sqlstate=str(b.get("yaap_sqlstate", "")),
                pg_error=str(b.get("pg_error", "")),
                yaap_error=str(b.get("yaap_error", "")),
                detail=str(b.get("detail", "")),
                explain_text=str(b.get("explain_text", "")),
                backtrace=str(b.get("backtrace", "")),
                pg_log_tail=str(b.get("pg_log_tail", "")),
                gucs=dict(b.get("gucs") or {}),
                intermittent=bool(b.get("intermittent", False)),
            )
            return

        cur.total_count += cnt
        if shard_name not in cur.shards:
            cur.shards.append(shard_name)
        cand_min = str(b.get("minimized_sql", b.get("original_sql", "")))
        if cand_min and (not cur.minimized_sql or len(cand_min) < len(cur.minimized_sql)):
            cur.minimized_sql = cand_min
            cur.original_sql = str(b.get("original_sql", cur.original_sql))
            cur.seed = int(b.get("seed", cur.seed))
            cur.query_index = int(b.get("query_index", cur.query_index))
            cur.gucs = dict(b.get("gucs") or cur.gucs)
        if not cur.backtrace and b.get("backtrace"):
            cur.backtrace = str(b["backtrace"])
        if not cur.explain_text and b.get("explain_text"):
            cur.explain_text = str(b["explain_text"])
        if not cur.pg_log_tail and b.get("pg_log_tail"):
            cur.pg_log_tail = str(b["pg_log_tail"])

    for sf in summary_files:
        data = json.loads(sf.read_text(encoding="utf-8"))
        meta = data.get("meta") or {}
        stats = data.get("stats") or {}
        shard_name = str(meta.get("shard") or sf.parent.name)
        shards.append({"meta": meta, "stats": stats, "stmt_kinds": data.get("stmt_kinds") or {}, "path": str(sf)})
        for b in data.get("bugs") or []:
            _merge_bug(b, shard_name)

    return shards, merged


def extract_open_fingerprints(issues: list[dict[str, Any]]) -> dict[str, int]:
    """Map fingerprint -> open issue number from GitHub issue JSON records."""
    found: dict[str, int] = {}
    for item in issues:
        body = str(item.get("body") or "")
        num = int(item.get("number", 0))
        for m in FINGERPRINT_RE.finditer(body):
            fp = m.group(1).lower()
            if fp not in found:
                found[fp] = num
    return found


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 25] + "\n... (truncated) ..."


def format_issue_title(bug: AggregatedBug) -> str:
    summary = " ".join(bug.summary.split())
    title = f"[SQLsmith] {bug.status}: {summary}"
    return title[:120] if len(title) > 120 else title


def format_issue_body(bug: AggregatedBug, commit: str, run_url: str) -> str:
    guc_lines = "\n".join(f"SET {k} = '{v}';" for k, v in sorted(bug.gucs.items()))
    shards_str = ", ".join(f"`{s}`" for s in bug.shards)
    repro_block = (
        f"SET pg_yaap.enabled = on;\n"
        f"{guc_lines}\n"
        f"BEGIN;\n"
        f"{_truncate(bug.minimized_sql.strip().rstrip(';'), 6000)};\n"
        f"ROLLBACK;"
    )

    sections = [
        f"<!-- sqlsmith-fingerprint: {bug.fingerprint} -->",
        "Automated bug discovered by **Nightly SQLsmith Differential Fuzzing**.",
        "",
        "| Field | Value |",
        "| --- | --- |",
        f"| **Fingerprint** | `{bug.fingerprint}` |",
        f"| **Class / Path** | `{bug.status}` / `{bug.actual_path}` (`{bug.stmt_kind}`) |",
        f"| **Commit** | `{commit}` |",
        f"| **Shards** | {shards_str} (total hits: {bug.total_count}) |",
        f"| **Seed / Query Index** | `{bug.seed}` / `{bug.query_index}` |",
        f"| **PG vs YAAP SQLSTATE** | `{bug.pg_sqlstate or 'OK'}` vs `{bug.yaap_sqlstate or 'OK'}` |",
    ]
    if run_url:
        sections.append(f"| **Workflow Run** | {run_url} |")

    sections += [
        "",
        "### Failure Summary",
        f"`{bug.detail or bug.summary}`",
        "",
        "### Minimized Reproducer",
        "```sql",
        repro_block,
        "```",
    ]

    if bug.original_sql and bug.original_sql.strip() != bug.minimized_sql.strip():
        sections += [
            "",
            "<details>",
            "<summary>Original SQLsmith Query</summary>",
            "",
            "```sql",
            _truncate(bug.original_sql.strip().rstrip(";") + ";", 8000),
            "```",
            "</details>",
        ]

    if bug.pg_error or bug.yaap_error:
        sections += [
            "",
            "### Error Output",
            "```text",
            _truncate(f"PG: {bug.pg_error}\nYAAP: {bug.yaap_error}".strip(), 4000),
            "```",
        ]

    if bug.explain_text:
        sections += [
            "",
            "<details>",
            "<summary>EXPLAIN (COSTS OFF) under pg_yaap</summary>",
            "",
            "```text",
            _truncate(bug.explain_text.strip(), 5000),
            "```",
            "</details>",
        ]

    if bug.backtrace:
        sections += [
            "",
            "<details>",
            "<summary>GDB Backtrace</summary>",
            "",
            "```text",
            _truncate(bug.backtrace.strip(), 12000),
            "```",
            "</details>",
        ]

    if bug.pg_log_tail:
        sections += [
            "",
            "<details>",
            "<summary>PostgreSQL Log Tail</summary>",
            "",
            "```text",
            _truncate(bug.pg_log_tail.strip(), 6000),
            "```",
            "</details>",
        ]

    sections += [
        "",
        "### Local Replay Hint",
        "```bash",
        (
            f"python3 -m tests.release_qualification.sqlsmith_diff "
            f"--shard {bug.shards[0]} --seed {bug.seed} "
            f"--max-queries {max(bug.query_index, 1)} --duration-seconds 120"
        ),
        "```",
    ]
    return _truncate("\n".join(sections) + "\n", 62000)


def render_markdown_summary(
    shards: list[dict[str, Any]],
    bugs: list[AggregatedBug],
    commit: str,
    run_url: str,
    issue_actions: list[dict[str, Any]],
    claim_gate_failures: Optional[list[str]] = None,
) -> str:
    lines = [
        "# Nightly SQLsmith Differential Fuzzing Summary",
        "",
        f"- **Commit**: `{commit}`",
        f"- **Shards Reported**: `{len(shards)}`",
        f"- **Unique Bugs**: `{len(bugs)}`",
    ]
    if claim_gate_failures:
        lines.append(f"- **Claim-Rate Gate Failures**: `{len(claim_gate_failures)}`")
    if run_url:
        lines.append(f"- **Run URL**: {run_url}")
    lines += [
        "",
        "## Per-Shard Metrics",
        "",
        "| Shard | Driver | Queries | YAAP Claimed | Claim % | Fallback | Unordered/ND Skips | Crashes | Unique Bugs | Elapsed |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in shards:
        m = s["meta"]
        st = s["stats"]
        skips = (
            st.get("cat:SKIP_NON_DETERMINISTIC", 0)
            + st.get("cat:SKIP_UNORDERED_LIMIT", 0)
            + st.get("cat:SKIP_ORDER_TIE", 0)
            + st.get("cat:SKIP_ENV_GUC", 0)
            + st.get("cat:SKIP_STRICT_ACL", 0)
            + st.get("cat:SKIP_EMPTY_SHORT_CIRCUIT", 0)
        )
        total_q = int(st.get("total_queries", 0))
        claimed_q = int(st.get("yaap_claimed", 0))
        claim_pct = (100.0 * claimed_q / total_q) if total_q > 0 else 0.0
        shard_bugs = sum(1 for b in bugs if m.get("shard") in b.shards)
        lines.append(
            f"| `{m.get('shard', '?')}` | `{m.get('driver', '?')}` | "
            f"{total_q} | {claimed_q} | {claim_pct:.2f}% | "
            f"{st.get('pg_fallback', 0)} | {skips} | {st.get('crashes', 0)} | "
            f"{shard_bugs} | {m.get('elapsed_seconds', 0)}s |"
        )
    if claim_gate_failures:
        lines += ["", "## YAAP Claim-Rate Gate Failures", ""]
        for msg in claim_gate_failures:
            lines.append(f"- {msg}")

    if bugs:
        lines += [
            "",
            "## Unique Bugs",
            "",
            "| Fingerprint | Status | Path | Hits | Shards | Summary |",
            "| --- | --- | --- | ---: | --- | --- |",
        ]
        for b in bugs:
            shards_str = ", ".join(b.shards)
            summary = " ".join(b.summary.split()).replace("|", "\\|")[:90]
            lines.append(
                f"| `{b.fingerprint}` | `{b.status}` | `{b.actual_path}` | "
                f"{b.total_count} | `{shards_str}` | {summary} |"
            )

    if issue_actions:
        lines += ["", "## GitHub Issue Actions", ""]
        for act in issue_actions:
            lines.append(f"- `{act['fingerprint']}`: **{act['action']}** — {act['detail']}")

    lines.append("")
    return "\n".join(lines)


def process_issues(
    bugs: list[AggregatedBug],
    commit: str,
    run_url: str,
    label: str,
    max_new_issues: int,
    dry_run: bool,
    existing_issues_json: Optional[Path] = None,
) -> list[dict[str, Any]]:
    if existing_issues_json is not None:
        raw = json.loads(existing_issues_json.read_text(encoding="utf-8"))
        open_fps = extract_open_fingerprints(raw)
    elif dry_run:
        open_fps = {}
    else:
        subprocess.run(
            [
                "gh",
                "label",
                "create",
                label,
                "--color",
                "d73a4a",
                "--description",
                "Automated bug detected by Nightly SQLsmith Differential Fuzzing",
                "--force",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        proc = subprocess.run(
            [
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
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        open_fps = extract_open_fingerprints(json.loads(proc.stdout or "[]"))

    actions: list[dict[str, Any]] = []
    created_count = 0
    for bug in bugs:
        fp = bug.fingerprint.lower()
        if fp in open_fps:
            actions.append(
                {
                    "fingerprint": bug.fingerprint,
                    "action": "skipped_duplicate",
                    "detail": f"Matches open issue #{open_fps[fp]}",
                    "existing_issue": open_fps[fp],
                }
            )
            continue

        if created_count >= max_new_issues:
            actions.append(
                {
                    "fingerprint": bug.fingerprint,
                    "action": "deferred_cap",
                    "detail": f"Reached --max-new-issues={max_new_issues}",
                }
            )
            continue

        title = format_issue_title(bug)
        body = format_issue_body(bug, commit=commit, run_url=run_url)
        created_count += 1
        open_fps[fp] = -1

        if dry_run:
            actions.append(
                {
                    "fingerprint": bug.fingerprint,
                    "action": "would_create",
                    "detail": title,
                    "title": title,
                    "body": body,
                }
            )
        else:
            res = subprocess.run(
                [
                    "gh",
                    "issue",
                    "create",
                    "--title",
                    title,
                    "--body",
                    body,
                    "--label",
                    label,
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            issue_url = res.stdout.strip()
            actions.append(
                {
                    "fingerprint": bug.fingerprint,
                    "action": "created",
                    "detail": issue_url or title,
                    "issue_url": issue_url,
                }
            )
    return actions


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Aggregate SQLsmith results and report GitHub Issues")
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--summary-out", default="")
    parser.add_argument("--plan-out", default="", help="Optional JSON output path for issue actions")
    parser.add_argument("--commit", default="unknown")
    parser.add_argument("--run-url", default="")
    parser.add_argument("--create-issues", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--existing-issues-json", default="", help="Optional mock open-issues JSON for tests")
    parser.add_argument("--max-new-issues", type=int, default=10)
    parser.add_argument("--label", default="sqlsmith")
    parser.add_argument("--fail-on-bugs", action="store_true")
    parser.add_argument(
        "--min-yaap-claim-pct",
        type=float,
        default=0.0,
        help="Minimum required YAAP claim percentage on force-routing non-catalog shards",
    )
    args = parser.parse_args(argv)

    results_dir = Path(args.results_dir)
    shards, merged = load_shard_results(results_dir)
    ordered_bugs = sorted(
        merged.values(),
        key=lambda b: (STATUS_PRIORITY.get(b.status, 99), -b.total_count, b.fingerprint),
    )

    claim_gate_failures: list[str] = []
    for s in shards:
        m = s["meta"]
        st = s["stats"]
        shard_name = str(m.get("shard", "?"))
        total_q = int(st.get("total_queries", 0))
        claimed_q = int(st.get("yaap_claimed", 0))
        claim_pct = (100.0 * claimed_q / total_q) if total_q > 0 else 0.0
        if bool(m.get("claim_rate_gate_failed", False)):
            req = float(m.get("min_yaap_claim_pct", 0.0))
            claim_gate_failures.append(
                f"Shard `{shard_name}` YAAP claim rate {claim_pct:.2f}% ({claimed_q}/{total_q}) < shard gate {req:.2f}%"
            )
        elif (
            args.min_yaap_claim_pct > 0.0
            and str(m.get("routing_mode", "")) == "force"
            and bool(m.get("exclude_catalog", True))
        ):
            if total_q == 0 or claim_pct < args.min_yaap_claim_pct:
                claim_gate_failures.append(
                    f"Shard `{shard_name}` YAAP claim rate {claim_pct:.2f}% ({claimed_q}/{total_q}) < --min-yaap-claim-pct {args.min_yaap_claim_pct:.2f}%"
                )

    actions: list[dict[str, Any]] = []
    if args.create_issues and ordered_bugs:
        existing_json = Path(args.existing_issues_json) if args.existing_issues_json else None
        actions = process_issues(
            bugs=ordered_bugs,
            commit=args.commit,
            run_url=args.run_url,
            label=args.label,
            max_new_issues=args.max_new_issues,
            dry_run=args.dry_run,
            existing_issues_json=existing_json,
        )

    md = render_markdown_summary(
        shards=shards,
        bugs=ordered_bugs,
        commit=args.commit,
        run_url=args.run_url,
        issue_actions=actions,
        claim_gate_failures=claim_gate_failures,
    )
    print(md)
    if args.summary_out:
        out_path = Path(args.summary_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(md, encoding="utf-8")
    if args.plan_out:
        plan_path = Path(args.plan_out)
        plan_path.parent.mkdir(parents=True, exist_ok=True)
        plan_path.write_text(json.dumps(actions, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if claim_gate_failures:
        return 1
    if args.fail_on_bugs and (len(ordered_bugs) > 0 or len(shards) == 0):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
