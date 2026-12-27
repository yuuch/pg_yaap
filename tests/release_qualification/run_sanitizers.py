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
    STATUS_YAAP_PASS,
    STATUS_YAAP_WRONG_RESULT,
    default_repo_root,
    discover_pg_bin,
)


def run_sanitizer_suite(
    repo_root: Optional[Path] = None,
    pg_bin: Optional[Path] = None,
    build_dir_name: str = "build-asan-ubsan",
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
        "-Djit=disabled",
    ]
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
    return [
        CaseResult(
            case_id="sanitizer_asan_ubsan_unit_tests",
            suite="sanitizers",
            category="asan_ubsan",
            sql=f"meson test -C {bdir} --print-errorlogs (ASan+UBSan)",
            status=STATUS_YAAP_PASS if ok else STATUS_YAAP_WRONG_RESULT,
            actual_path="yaap",
            detail=(res_test.stdout.strip()[-600:] if ok else (res_test.stdout[-500:] + "\n" + res_test.stderr[-500:])),
            elapsed_ms=elapsed,
        )
    ]
