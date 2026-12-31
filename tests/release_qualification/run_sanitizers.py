"""ASan + UBSan Sanitizer Build & C++ Unit Test Runner for pg_yaap."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import time
from pathlib import Path
from typing import Optional

from .common import (
    CaseResult,
    DisposablePGCluster,
    STATUS_YAAP_PASS,
    STATUS_YAAP_WRONG_RESULT,
    default_repo_root,
    discover_pg_bin,
)
from .corpus.deterministic_corpus import CORPUS_SCHEMA_SQL, build_deterministic_cases
from .diff_runner import run_diff_suite


def _run_live_ubsan_pg_smoke(
    root: Path,
    pgb: Path,
    env: dict[str, str],
    extra_c_args: list[str],
    extra_link_args: list[str],
    ubsan_build_dir_name: str = "build/sanitizer-ubsan-pg",
) -> CaseResult:
    """Build a UBSan-instrumented pg_yaap shared library and run the multi-process smoke corpus inside PostgreSQL."""
    t0 = time.monotonic()
    pg_config = pgb / "pg_config"
    ubsan_dir = root / ubsan_build_dir_name
    if ubsan_dir.exists():
        shutil.rmtree(ubsan_dir, ignore_errors=True)

    setup_cmd = [
        "meson",
        "setup",
        str(ubsan_dir),
        "-Dbuildtype=debugoptimized",
        "-Db_sanitize=undefined",
        f"-Dpg_config={pg_config}",
    ]
    llvm_config = env.get("LLVM_CONFIG")
    if llvm_config:
        setup_cmd.append(f"-Dllvm_config={llvm_config}")
    if extra_c_args:
        setup_cmd += [
            f"-Dc_args={' '.join(extra_c_args)}",
            f"-Dcpp_args={' '.join(extra_c_args)}",
        ]
    if extra_link_args:
        setup_cmd += [
            f"-Dc_link_args={' '.join(extra_link_args)}",
            f"-Dcpp_link_args={' '.join(extra_link_args)}",
        ]

    res_setup = subprocess.run(setup_cmd, cwd=str(root), env=env, capture_output=True, text=True, timeout=90)
    if res_setup.returncode != 0:
        return CaseResult(
            case_id="sanitizer_ubsan_live_pg_setup",
            suite="sanitizers",
            category="ubsan_live_pg",
            sql=" ".join(setup_cmd),
            status=STATUS_YAAP_WRONG_RESULT,
            actual_path="error",
            detail=f"UBSan meson setup failed:\n{res_setup.stdout[-400:]}\n{res_setup.stderr[-400:]}",
            elapsed_ms=(time.monotonic() - t0) * 1000.0,
        )

    ext = ".dylib" if platform.system() == "Darwin" else ".so"
    res_compile = subprocess.run(
        ["meson", "compile", "-C", str(ubsan_dir), "pg_yaap"],
        cwd=str(root),
        env=env,
        capture_output=True,
        text=True,
        timeout=3600,
    )
    yaap_ubsan_lib = ubsan_dir / f"pg_yaap{ext}"
    if res_compile.returncode != 0 or not yaap_ubsan_lib.exists():
        return CaseResult(
            case_id="sanitizer_ubsan_live_pg_compile",
            suite="sanitizers",
            category="ubsan_live_pg",
            sql=f"meson compile -C {ubsan_dir} pg_yaap",
            status=STATUS_YAAP_WRONG_RESULT,
            actual_path="error",
            detail=f"UBSan pg_yaap compile failed:\n{res_compile.stdout[-400:]}\n{res_compile.stderr[-400:]}",
            elapsed_ms=(time.monotonic() - t0) * 1000.0,
        )

    ubsan_env = {"UBSAN_OPTIONS": "print_stacktrace=1:halt_on_error=1:abort_on_error=1"}
    cluster = DisposablePGCluster(pg_bin=pgb, yaap_lib=yaap_ubsan_lib, shared_preload=True)
    try:
        cluster.sock_dir.mkdir(parents=True, exist_ok=True)
        init_cmd = [
            str(pgb / "initdb"),
            "-D",
            str(cluster.data_dir),
            "-U",
            "postgres",
            "--no-locale",
            "--encoding=UTF8",
        ]
        if platform.system() == "Darwin":
            init_cmd += ["-c", "shared_memory_type=mmap", "-c", "dynamic_shared_memory_type=mmap"]
        init_res = subprocess.run(init_cmd, capture_output=True, text=True)
        if init_res.returncode != 0:
            return CaseResult(
                case_id="sanitizer_ubsan_live_pg_initdb",
                suite="sanitizers",
                category="ubsan_live_pg",
                sql=" ".join(init_cmd),
                status=STATUS_YAAP_WRONG_RESULT,
                actual_path="error",
                detail=f"initdb failed:\n{init_res.stderr[-400:]}",
                elapsed_ms=(time.monotonic() - t0) * 1000.0,
            )
        cluster.start_server(extra_env=ubsan_env)
        ddl_res = cluster.exec_sql(CORPUS_SCHEMA_SQL, timeout=60.0)
        if not ddl_res.ok:
            return CaseResult(
                case_id="sanitizer_ubsan_live_pg_schema",
                suite="sanitizers",
                category="ubsan_live_pg",
                sql="CORPUS_SCHEMA_SQL",
                status=STATUS_YAAP_WRONG_RESULT,
                actual_path="error",
                detail=f"Schema load failed under UBSan:\n{ddl_res.stderr[-400:]}",
                elapsed_ms=(time.monotonic() - t0) * 1000.0,
            )
        smoke_cases = build_deterministic_cases(profile="smoke")
        diff_results = run_diff_suite(
            cluster,
            smoke_cases,
            suite="sanitizers",
            extra_yaap_gucs={
                "pg_yaap.routing_mode": "'force'",
                "pg_yaap.parallel_max_workers": "2",
            },
        )
        pg_log = cluster.read_log_tail(200)
        failed = [r for r in diff_results if not r.passed]
        ubsan_hit = "runtime error:" in pg_log or "UndefinedBehaviorSanitizer" in pg_log
        elapsed = (time.monotonic() - t0) * 1000.0
        if failed or ubsan_hit:
            fail_summary = "; ".join(f"{r.case_id}:{r.status}({r.detail[:120]})" for r in failed[:5])
            return CaseResult(
                case_id="sanitizer_ubsan_live_pg_smoke",
                suite="sanitizers",
                category="ubsan_live_pg",
                sql=f"smoke corpus ({len(smoke_cases)} queries) under live PG + UBSan",
                status=STATUS_YAAP_WRONG_RESULT,
                actual_path="yaap",
                detail=f"failed={len(failed)} ubsan_hit={ubsan_hit}; {fail_summary}\nPG LOG:\n{pg_log[-500:]}",
                elapsed_ms=elapsed,
            )
        return CaseResult(
            case_id="sanitizer_ubsan_live_pg_smoke",
            suite="sanitizers",
            category="ubsan_live_pg",
            sql=f"smoke corpus ({len(smoke_cases)} queries) under live PG + UBSan",
            status=STATUS_YAAP_PASS,
            actual_path="yaap",
            detail=f"Executed {len(diff_results)} multi-process smoke queries under live PG with UBSan cleanly",
            elapsed_ms=elapsed,
        )
    finally:
        cluster.stop()


def run_sanitizer_suite(
    repo_root: Optional[Path] = None,
    pg_bin: Optional[Path] = None,
    build_dir_name: str = "build/sanitizer-asan-ubsan",
) -> list[CaseResult]:
    """Configure an ASan+UBSan Meson build, compile C++ unit tests, and run them."""
    root = repo_root or default_repo_root()
    pgb = pg_bin or discover_pg_bin()
    pg_config = pgb / "pg_config"
    bdir = root / build_dir_name

    env = os.environ.copy()
    env["CCACHE_DISABLE"] = "1"
    env["ASAN_OPTIONS"] = "detect_leaks=0:halt_on_error=1:abort_on_error=1"
    env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"

    extra_c_args: list[str] = []
    extra_link_args: list[str] = []
    if platform.system() == "Darwin":
        clt_cc = Path("/Library/Developer/CommandLineTools/usr/bin/clang")
        clt_cxx = Path("/Library/Developer/CommandLineTools/usr/bin/clang++")
        if clt_cc.exists() and clt_cxx.exists():
            env["CC"] = str(clt_cc)
            env["CXX"] = str(clt_cxx)
        sdk = Path("/Library/Developer/CommandLineTools/SDKs/MacOSX27.2.sdk")
        if sdk.exists():
            env["SDKROOT"] = str(sdk)
            extra_c_args += ["-isysroot", str(sdk)]
            extra_link_args += ["-isysroot", str(sdk)]
        icu = Path("/opt/homebrew/opt/icu4c/include")
        if icu.exists():
            extra_c_args += [f"-I{icu}"]

    t0 = time.monotonic()
    setup_cmd = [
        "meson",
        "setup",
        str(bdir),
        "-Dbuildtype=debugoptimized",
        "-Db_sanitize=address,undefined",
        f"-Dpg_config={pg_config}",
    ]
    llvm_config = env.get("LLVM_CONFIG")
    if llvm_config:
        setup_cmd.append(f"-Dllvm_config={llvm_config}")
    if extra_c_args:
        setup_cmd += [
            f"-Dc_args={' '.join(extra_c_args)}",
            f"-Dcpp_args={' '.join(extra_c_args)}",
        ]
    if extra_link_args:
        setup_cmd += [
            f"-Dc_link_args={' '.join(extra_link_args)}",
            f"-Dcpp_link_args={' '.join(extra_link_args)}",
        ]
    if bdir.exists():
        shutil.rmtree(bdir, ignore_errors=True)

    res_setup = subprocess.run(setup_cmd, cwd=str(root), env=env, capture_output=True, text=True, timeout=90)
    if res_setup.returncode != 0:
        return [
            CaseResult(
                case_id="sanitizer_meson_setup",
                suite="sanitizers",
                category="asan_ubsan",
                sql=" ".join(setup_cmd),
                status=STATUS_YAAP_WRONG_RESULT,
                actual_path="error",
                detail=f"meson setup failed:\n{res_setup.stdout[-400:]}\n{res_setup.stderr[-400:]}",
                elapsed_ms=(time.monotonic() - t0) * 1000.0,
            )
        ]

    # Compile and run all C++ unit tests under ASan + UBSan
    res_compile = subprocess.run(
        ["meson", "compile", "-C", str(bdir)],
        cwd=str(root),
        env=env,
        capture_output=True,
        text=True,
        timeout=3600,
    )
    if res_compile.returncode != 0:
        combined_out = (res_compile.stdout or "") + "\n" + (res_compile.stderr or "")
        err_lines = [
            ln for ln in combined_out.splitlines()
            if ("FAILED:" in ln or "error:" in ln or "undefined reference" in ln)
        ]
        err_excerpt = "\n".join(err_lines[:20])
        tail_excerpt = f"{res_compile.stdout[-400:]}\n{res_compile.stderr[-400:]}"
        detail_msg = (
            f"ASan/UBSan compile failed:\n{err_excerpt}\n---\n{tail_excerpt}"
            if err_excerpt
            else f"ASan/UBSan compile failed:\n{tail_excerpt}"
        )
        return [
            CaseResult(
                case_id="sanitizer_compile",
                suite="sanitizers",
                category="asan_ubsan",
                sql=f"meson compile -C {bdir}",
                status=STATUS_YAAP_WRONG_RESULT,
                actual_path="error",
                detail=detail_msg,
                elapsed_ms=(time.monotonic() - t0) * 1000.0,
            )
        ]

    res_test = subprocess.run(
        ["meson", "test", "-C", str(bdir), "--print-errorlogs"],
        cwd=str(root),
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    elapsed = (time.monotonic() - t0) * 1000.0
    ok = res_test.returncode == 0
    unit_res = CaseResult(
        case_id="sanitizer_asan_ubsan_unit_tests",
        suite="sanitizers",
        category="asan_ubsan",
        sql=f"meson test -C {bdir} --print-errorlogs (ASan+UBSan)",
        status=STATUS_YAAP_PASS if ok else STATUS_YAAP_WRONG_RESULT,
        actual_path="yaap",
        detail=(res_test.stdout.strip()[-600:] if ok else (res_test.stdout[-500:] + "\n" + res_test.stderr[-500:])),
        elapsed_ms=elapsed,
    )
    live_pg_res = _run_live_ubsan_pg_smoke(
        root=root,
        pgb=pgb,
        env=env,
        extra_c_args=extra_c_args,
        extra_link_args=extra_link_args,
    )
    return [unit_res, live_pg_res]
