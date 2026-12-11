#!/usr/bin/env python3
"""Unified runner for pg_yaap Python integration test suites.

Used by both GitHub Actions CI (.github/workflows/pg_yaap-ci.yml) and local
developer verification against a running PostgreSQL 18 instance.

Environment variables honoured by the individual test scripts:
  PSQL, PGHOST, PGPORT, PGUSER, PGDATABASE, YAAP_LIBRARY,
  YAAP_SELFTEST_LIBRARY, YAAP_TEST_OUTPUT
"""

import argparse
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = ROOT / 'tests'

FULL_SUITE = [
    ('phase0_correctness.py', []),
    ('core_host_adapter.py', []),
    ('batch2_window_setop_join.py', []),
    ('unified_sort_window_regression.py', []),
    ('hybrid_hash_join.py', []),
    ('right_outer_hash_join.py', []),
    ('memory_runtime.py', []),
    ('pipeline_scheduling.py', []),
    ('pipeline_stage_plans.py', []),
    ('delim_reuse.py', []),
    ('decimal_special_values.py', []),
    ('compat_bugfixes.py', []),
    ('cpp_pg_memory_exception_safety.py', []),
    ('support_more_features.py', []),
    ('read_stream.py', []),
    ('pipeline_stage3_4.py', []),
    ('execution_trace.py', ['--abnormal']),
    ('parallel_worker_messages.py', []),
    ('bgworker_host_function.py', []),
    ('snapshot_mismatch.py', []),
    ('parallel_worker_output.py', []),
    ('direct_output.py', []),
    ('bounded_portal.py', []),
    ('executor_instrumentation.py', []),
    ('query_routing.py', []),
]

NO_LLVM_SUITE = [
    ('phase0_correctness.py', []),
    ('decimal_special_values.py', []),
    ('cpp_pg_memory_exception_safety.py', []),
    ('parallel_worker_messages.py', []),
    ('bgworker_host_function.py', []),
    ('snapshot_mismatch.py', []),
    ('parallel_worker_output.py', []),
    ('direct_output.py', []),
    ('bounded_portal.py', []),
    ('executor_instrumentation.py', []),
    ('query_routing.py', []),
]


def parse_args():
    parser = argparse.ArgumentParser(
        description='Run pg_yaap Python integration test suites.'
    )
    parser.add_argument(
        '--suite',
        choices=['full', 'no-llvm'],
        default='full',
        help='Which integration suite to run (default: full).',
    )
    parser.add_argument(
        '--broken-provider',
        default=None,
        help='Path to a broken LLVM provider shared library for tests/jit_provider.py.',
    )
    parser.add_argument(
        '--skip-jit-provider',
        action='store_true',
        help='Skip tests/jit_provider.py.',
    )
    return parser.parse_args()


def build_plan(args):
    plan = []
    if not args.skip_jit_provider:
        if args.suite == 'no-llvm':
            plan.append(('jit_provider.py', ['--expect-unavailable']))
        else:
            jit_args = []
            if args.broken_provider:
                jit_args = ['--broken-provider', args.broken_provider]
            plan.append(('jit_provider.py', jit_args))
    plan.extend(FULL_SUITE if args.suite == 'full' else NO_LLVM_SUITE)
    return plan


def main():
    args = parse_args()
    plan = build_plan(args)
    total_start = time.monotonic()

    for idx, (script, extra_args) in enumerate(plan, start=1):
        cmd = [sys.executable, str(TESTS_DIR / script), *extra_args]
        label = ' '.join([f'tests/{script}', *extra_args])
        print(f'=== [{idx}/{len(plan)}] Running {label} ===', flush=True)
        t0 = time.monotonic()
        res = subprocess.run(cmd, cwd=ROOT)
        elapsed = time.monotonic() - t0
        if res.returncode != 0:
            print(
                f'FAIL: {label} exited with code {res.returncode} after {elapsed:.2f}s',
                file=sys.stderr,
                flush=True,
            )
            return res.returncode
        print(f'PASS: {label} ({elapsed:.2f}s)', flush=True)

    total_elapsed = time.monotonic() - total_start
    print(
        f'All {len(plan)} integration test suites passed in {total_elapsed:.2f}s.',
        flush=True,
    )
    return 0


if __name__ == '__main__':
    sys.exit(main())
