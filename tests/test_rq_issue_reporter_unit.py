#!/usr/bin/env python3
"""Unit tests for scripts/report_rq_issues.py."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import report_rq_issues as rq  # noqa: E402


class TestRQIssueReporter(unittest.TestCase):
    def test_random_case_fingerprint_deduplicates_across_seeds(self) -> None:
        c1 = {
            "case_id": "rand_0017",
            "suite": "random",
            "category": "tlp_where",
            "status": "YAAP_WRONG_RESULT",
            "actual_path": "yaap",
            "pg_sqlstate": "",
            "yaap_sqlstate": "",
            "detail": "row count mismatch: pg=12 vs yaap=11; pg_sample=[(1,)] yaap_sample=[(2,)]",
        }
        c2 = {
            "case_id": "rand_0089",
            "suite": "random",
            "category": "tlp_where",
            "status": "YAAP_WRONG_RESULT",
            "actual_path": "yaap",
            "pg_sqlstate": "",
            "yaap_sqlstate": "",
            "detail": "row count mismatch: pg=45 vs yaap=44; pg_sample=[(9,)] yaap_sample=[(8,)]",
        }
        self.assertEqual(rq.compute_case_fingerprint(c1), rq.compute_case_fingerprint(c2))

    def test_deterministic_cases_keep_distinct_fingerprints(self) -> None:
        c1 = {
            "case_id": "corpus_join_01",
            "suite": "corpus",
            "category": "join",
            "status": "YAAP_WRONG_RESULT",
        }
        c2 = {
            "case_id": "corpus_join_02",
            "suite": "corpus",
            "category": "join",
            "status": "YAAP_WRONG_RESULT",
        }
        self.assertNotEqual(rq.compute_case_fingerprint(c1), rq.compute_case_fingerprint(c2))

    def test_cli_dry_run_dedup_cap_and_job_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            results_dir = root / "artifacts"
            qual_dir = results_dir / "pg-yaap-release-qualification-report"
            qual_dir.mkdir(parents=True)

            summary = {
                "meta": {
                    "profile": "nightly",
                    "seed": 20261230,
                    "pg_version": "PostgreSQL 19.0",
                    "verdict": "FAIL",
                    "reasons": [],
                },
                "results": [
                    {
                        "case_id": "ok_1",
                        "suite": "corpus",
                        "category": "agg",
                        "sql": "SELECT 1",
                        "status": "YAAP_PASS",
                    },
                    {
                        "case_id": "rand_0001",
                        "suite": "random",
                        "category": "tlp_where",
                        "sql": "SELECT * FROM t WHERE a > 1",
                        "status": "YAAP_WRONG_RESULT",
                        "actual_path": "yaap",
                        "detail": "row count mismatch: pg=5 vs yaap=4",
                    },
                    {
                        "case_id": "corpus_crash_1",
                        "suite": "corpus",
                        "category": "window",
                        "sql": "SELECT rank() OVER () FROM t",
                        "status": "CRASH",
                        "actual_path": "error",
                        "detail": "server closed the connection unexpectedly",
                    },
                    {
                        "case_id": "corpus_crash_2",
                        "suite": "corpus",
                        "category": "join",
                        "sql": "SELECT * FROM a JOIN b ON a.id = b.id",
                        "status": "CRASH",
                        "actual_path": "error",
                        "detail": "TRAP: FailedAssertion",
                    },
                ],
                "minimized": [
                    {
                        "case_id": "rand_0001",
                        "status": "YAAP_WRONG_RESULT",
                        "path": "yaap",
                        "minimized_sql": "SELECT a FROM t WHERE a > 1",
                    }
                ],
            }
            (qual_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

            dup_fp = rq.compute_case_fingerprint(summary["results"][1])
            existing = [
                {
                    "number": 42,
                    "title": "[RQ] YAAP_WRONG_RESULT in random/tlp_where",
                    "body": f"<!-- rq-fingerprint: {dup_fp} -->\nexisting issue",
                }
            ]
            existing_path = root / "existing.json"
            existing_path.write_text(json.dumps(existing), encoding="utf-8")

            summary_out = root / "summary.md"
            plan_out = root / "plan.json"

            rc = rq.main(
                [
                    "--results-dir",
                    str(results_dir),
                    "--failed-jobs",
                    "qualification-suite,slt-differential",
                    "--existing-issues-json",
                    str(existing_path),
                    "--summary-out",
                    str(summary_out),
                    "--plan-out",
                    str(plan_out),
                    "--profile",
                    "nightly",
                    "--seed",
                    "20261230",
                    "--pg-major",
                    "19",
                    "--commit",
                    "deadbeef",
                    "--run-url",
                    "actions/runs/123",
                    "--create-issues",
                    "--dry-run",
                    "--max-new-issues",
                    "2",
                    "--fail-on-failures",
                ]
            )
            self.assertEqual(rc, 1)

            plan = json.loads(plan_out.read_text(encoding="utf-8"))
            by_fp = {item["fingerprint"]: item for item in plan}
            # 3 case groups + 1 slt-differential job group (qualification-suite is covered by summary.json)
            self.assertEqual(len(plan), 4)
            self.assertEqual(by_fp[dup_fp]["action"], "skip-duplicate")
            self.assertEqual(by_fp[dup_fp]["existing_issue"], 42)
            created = [p for p in plan if p["action"] == "dry-run-create"]
            capped = [p for p in plan if p["action"] == "skip-cap"]
            self.assertEqual(len(created), 2)
            self.assertEqual(len(capped), 1)

            md = summary_out.read_text(encoding="utf-8")
            self.assertIn("20261230", md)
            self.assertIn("duplicate of #42", md)
            self.assertIn("slt-differential", md)

    def test_clean_pass_returns_zero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            qual_dir = root / "artifacts" / "pg-yaap-release-qualification-report"
            qual_dir.mkdir(parents=True)
            summary = {
                "meta": {"profile": "nightly", "seed": 20261230, "verdict": "PASS", "reasons": []},
                "results": [
                    {"case_id": "ok_1", "suite": "corpus", "category": "agg", "sql": "SELECT 1", "status": "YAAP_PASS"}
                ],
                "minimized": [],
            }
            (qual_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
            rc = rq.main(
                [
                    "--results-dir",
                    str(root / "artifacts"),
                    "--profile",
                    "nightly",
                    "--seed",
                    "20261230",
                    "--pg-major",
                    "19",
                    "--fail-on-failures",
                ]
            )
            self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
