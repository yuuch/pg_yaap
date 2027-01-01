#!/usr/bin/env python3
"""Unified runner and inventory gate for pg_yaap Python test suites.

Orchestrates both Python test tiers in CI (.github/workflows/pg_yaap-ci.yml,
release-qualification.yml, nightly-sqlsmith.yml) and local verification:
  1. Pure Python harness/oracle unit tests (`tests/test_*_unit.py`, no PG required)
  2. Standalone PostgreSQL-backed integration suites (`tests/*.py`)
  3. Release Qualification deterministic/MVCC/spill smoke gate
     (`python3 -m tests.release_qualification.run_qualification --profile smoke`)

Also enforces a 100% file inventory check across top-level `tests/*.py` so newly
added Python test scripts cannot be accidentally omitted from CI.

Environment variables honoured:
  PSQL, PG_BIN, PG_CONFIG, PGHOST, PGPORT, PGUSER, PGDATABASE,
  YAAP_LIBRARY, PG_YAAP_LIB, YAAP_SELFTEST_LIBRARY, YAAP_TEST_OUTPUT
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = ROOT / 'tests'

# 1. Pure Python unit tests (no running PostgreSQL server required).
UNIT_SUITE = [
    ('test_pg_boundary_ratchet_unit.py', []),
    ('test_rq_issue_reporter_unit.py', []),
    ('test_sqlsmith_diff_unit.py', []),
]

# 2. JIT provider verification script (prepended to full/compat unless skipped).
JIT_PROVIDER_SCRIPT = 'jit_provider.py'

# 3. Full PG-backed integration test suite (run on primary PG major in CI).
FULL_SUITE = [
    ('phase0_correctness.py', []),
    ('core_host_adapter.py', []),
    ('batch2_window_setop_join.py', []),
    ('unified_sort_window_regression.py', []),
    ('hybrid_hash_join.py', []),
    ('right_outer_hash_join.py', []),
    ('index_bitmap_scan.py', []),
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
    ('ch_optimizations_regression.py', []),
    ('force_routing_diff_regressions.py', []),
]

# 4. Cross-version PG compatibility subset (run across PG 15-18 in pg-compat-matrix).
COMPAT_SUITE = [
    ('phase0_correctness.py', []),
    ('index_bitmap_scan.py', []),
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
    ('ch_optimizations_regression.py', []),
]

# 5. Explicitly exempted manual/benchmark scripts (require external datasets).
STANDALONE_MANUAL_SCRIPTS = {
    'tpch22_worker12.py',
}

RQ_SMOKE_MODULES = 'corpus,mvcc,parallel_spill'


def verify_test_inventory() -> None:
    """Ensure every top-level tests/*.py file is registered and no entry is stale."""
    on_disk = {p.name for p in TESTS_DIR.glob('*.py') if p.is_file()}

    unit_names = [s for s, _ in UNIT_SUITE]
    full_names = [s for s, _ in FULL_SUITE]
    compat_names = [s for s, _ in COMPAT_SUITE]

    for label, seq in (
        ('UNIT_SUITE', unit_names),
        ('FULL_SUITE', full_names),
        ('COMPAT_SUITE', compat_names),
    ):
        if len(seq) != len(set(seq)):
            dupes = sorted({x for x in seq if seq.count(x) > 1})
            raise RuntimeError(f'Duplicate entries in {label}: {dupes}')

    compat_not_in_full = sorted(set(compat_names) - set(full_names))
    if compat_not_in_full:
        raise RuntimeError(
            f'COMPAT_SUITE scripts missing from FULL_SUITE: {compat_not_in_full}'
        )

    registered = (
        set(unit_names)
        | {JIT_PROVIDER_SCRIPT}
        | set(full_names)
        | STANDALONE_MANUAL_SCRIPTS
    )

    missing_on_disk = sorted(registered - on_disk)
    if missing_on_disk:
        raise RuntimeError(
            f'Registered test script(s) do not exist under tests/: {missing_on_disk}'
        )

    unregistered = sorted(on_disk - registered)
    if unregistered:
        raise RuntimeError(
            'Unregistered Python test script(s) under tests/: '
            f'{unregistered}. Add each new script to UNIT_SUITE, FULL_SUITE '
            '(and COMPAT_SUITE if applicable), or STANDALONE_MANUAL_SCRIPTS in '
            'scripts/run_integration_tests.py.'
        )


def resolve_pg_bin() -> Optional[str]:
    env_bin = os.environ.get('PG_BIN')
    if env_bin:
        return str(Path(env_bin).resolve())
    psql_env = os.environ.get('PSQL')
    if psql_env:
        psql_path = Path(psql_env)
        if psql_path.is_file():
            return str(psql_path.resolve().parent)
        which_psql = shutil.which(psql_env)
        if which_psql:
            return str(Path(which_psql).resolve().parent)
    pg_cfg = shutil.which(os.environ.get('PG_CONFIG', 'pg_config'))
    if pg_cfg:
        try:
            out = subprocess.check_output([pg_cfg, '--bindir'], text=True).strip()
            if out:
                return str(Path(out).resolve())
        except Exception:
            pass
    return None


def resolve_yaap_lib() -> Optional[str]:
    for var in ('PG_YAAP_LIB', 'YAAP_LIBRARY'):
        val = os.environ.get(var)
        if val and Path(val).exists():
            return str(Path(val).resolve())
    for rel in ('build/pg_yaap.dylib', 'build/pg_yaap.so'):
        cand = ROOT / rel
        if cand.exists():
            return str(cand.resolve())
    return None


def build_rq_smoke_step(rq_out_dir: Path) -> tuple[str, list[str]]:
    cmd = [
        sys.executable,
        '-m',
        'tests.release_qualification.run_qualification',
        '--profile',
        'smoke',
        '--modules',
        RQ_SMOKE_MODULES,
        '--output-dir',
        str(rq_out_dir),
    ]
    pg_bin = resolve_pg_bin()
    if pg_bin:
        cmd.extend(['--pg-bin', pg_bin])
    yaap_lib = resolve_yaap_lib()
    if yaap_lib:
        cmd.extend(['--yaap-lib', yaap_lib])
    label = (
        'tests.release_qualification.run_qualification '
        f'--profile smoke --modules {RQ_SMOKE_MODULES}'
    )
    return label, cmd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run pg_yaap Python unit, integration, and RQ smoke test suites.'
    )
    parser.add_argument(
        '--suite',
        choices=['full', 'compat', 'unit', 'rq-smoke'],
        default='full',
        help='Which test suite tier to run (default: full).',
    )
    parser.add_argument(
        '--skip-jit-provider',
        action='store_true',
        help='Skip tests/jit_provider.py in full/compat suites.',
    )
    parser.add_argument(
        '--skip-unit',
        action='store_true',
        help='Skip pure Python unit tests (tests/test_*_unit.py) in full/compat suites.',
    )
    parser.add_argument(
        '--skip-rq-smoke',
        action='store_true',
        help='Skip Release Qualification smoke gate at the end of --suite full.',
    )
    parser.add_argument(
        '--check-inventory',
        action='store_true',
        help='Verify that every top-level tests/*.py file is registered and exit.',
    )
    return parser.parse_args()


def build_plan(args: argparse.Namespace, rq_out_dir: Path) -> list[tuple[str, list[str]]]:
    plan: list[tuple[str, list[str]]] = []

    if args.suite == 'unit':
        for script, extra_args in UNIT_SUITE:
            label = ' '.join([f'tests/{script}', *extra_args])
            plan.append(
                (label, [sys.executable, '-m', 'unittest', f'tests/{script}', *extra_args])
            )
        return plan

    if args.suite == 'rq-smoke':
        plan.append(build_rq_smoke_step(rq_out_dir))
        return plan

    if not args.skip_unit:
        for script, extra_args in UNIT_SUITE:
            label = ' '.join([f'tests/{script}', *extra_args])
            plan.append(
                (label, [sys.executable, '-m', 'unittest', f'tests/{script}', *extra_args])
            )

    if not args.skip_jit_provider:
        plan.append(
            (f'tests/{JIT_PROVIDER_SCRIPT}', [sys.executable, str(TESTS_DIR / JIT_PROVIDER_SCRIPT)])
        )

    pg_suites = FULL_SUITE if args.suite == 'full' else COMPAT_SUITE
    pg_bin = resolve_pg_bin()
    yaap_lib = resolve_yaap_lib()
    for script, extra_args in pg_suites:
        effective_args = list(extra_args)
        if script == 'force_routing_diff_regressions.py':
            if pg_bin and '--pg-bin' not in effective_args:
                effective_args.extend(['--pg-bin', pg_bin])
            if yaap_lib and '--yaap-lib' not in effective_args:
                effective_args.extend(['--yaap-lib', yaap_lib])
        label = ' '.join([f'tests/{script}', *effective_args])
        plan.append((label, [sys.executable, str(TESTS_DIR / script), *effective_args]))

    if args.suite == 'full' and not args.skip_rq_smoke:
        plan.append(build_rq_smoke_step(rq_out_dir))

    return plan


def main() -> int:
    args = parse_args()
    verify_test_inventory()
    if args.check_inventory:
        print(
            f'Inventory OK: {len(UNIT_SUITE)} unit + 1 jit + {len(FULL_SUITE)} integration '
            f'({len(COMPAT_SUITE)} compat) + {len(STANDALONE_MANUAL_SCRIPTS)} standalone '
            'scripts registered.',
            flush=True,
        )
        return 0

    base_out = os.environ.get('YAAP_TEST_OUTPUT')
    temp_rq_ctx = None
    if base_out:
        rq_out_dir = Path(base_out) / 'rq_smoke'
    else:
        temp_rq_ctx = tempfile.TemporaryDirectory(prefix='pg_yaap_rq_smoke_')
        rq_out_dir = Path(temp_rq_ctx.name)

    try:
        plan = build_plan(args, rq_out_dir)
        total_start = time.monotonic()

        for idx, (label, cmd) in enumerate(plan, start=1):
            print(f'=== [{idx}/{len(plan)}] Running {label} ===', flush=True)
            t0 = time.monotonic()
            res = subprocess.run(cmd, cwd=ROOT)
            elapsed = time.monotonic() - t0
            if res.returncode != 0:
                rq_report = rq_out_dir / 'RELEASE_QUALIFICATION_REPORT.md'
                if 'release_qualification' in label and rq_report.is_file():
                    print(
                        '\n--- Release Qualification Failure Report ---\n'
                        + rq_report.read_text(encoding='utf-8', errors='replace'),
                        file=sys.stderr,
                        flush=True,
                    )
                print(
                    f'FAIL: {label} exited with code {res.returncode} after {elapsed:.2f}s',
                    file=sys.stderr,
                    flush=True,
                )
                return res.returncode
            print(f'PASS: {label} ({elapsed:.2f}s)', flush=True)

        total_elapsed = time.monotonic() - total_start
        print(
            f'All {len(plan)} Python test steps ({args.suite}) passed in {total_elapsed:.2f}s.',
            flush=True,
        )
        return 0
    finally:
        if temp_rq_ctx is not None:
            temp_rq_ctx.cleanup()


if __name__ == '__main__':
    sys.exit(main())
