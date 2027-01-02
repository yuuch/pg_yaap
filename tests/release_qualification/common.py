"""Shared infrastructure for pg_yaap Release Qualification tests.

Provides:
- Disposable PostgreSQL cluster lifecycle (safe on macOS/Linux CI runners)
- psql execution helper with SQLSTATE capture, timeouts, and GUC setup
- EXPLAIN (COSTS OFF) YAAP vs native PG execution path detector
- Exact / multiset / float-tolerant / NaN-aware result comparator
- Structured JSON and JUnit XML report writers
"""

from __future__ import annotations

import json
import math
import os
import platform
import re
import shutil
import socket
import subprocess
import tempfile
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence


# Standardized 10-category classification required by the Release Qualification spec.
STATUS_YAAP_PASS = "YAAP_PASS"
STATUS_YAAP_WRONG_RESULT = "YAAP_WRONG_RESULT"
STATUS_YAAP_ERROR_MISMATCH = "YAAP_ERROR_MISMATCH"
STATUS_EXPECTED_FALLBACK = "EXPECTED_FALLBACK"
STATUS_UNEXPECTED_FALLBACK = "UNEXPECTED_FALLBACK"
STATUS_FALLBACK_ERROR = "FALLBACK_ERROR"
STATUS_CRASH = "CRASH"
STATUS_HANG = "HANG"
STATUS_TIMEOUT = "TIMEOUT"
STATUS_INVALID_TEST_CASE = "INVALID_TEST_CASE"

PASSING_STATUSES = {STATUS_YAAP_PASS, STATUS_EXPECTED_FALLBACK}
FAILING_STATUSES = {
    STATUS_YAAP_WRONG_RESULT,
    STATUS_YAAP_ERROR_MISMATCH,
    STATUS_UNEXPECTED_FALLBACK,
    STATUS_FALLBACK_ERROR,
    STATUS_CRASH,
    STATUS_HANG,
    STATUS_TIMEOUT,
    STATUS_INVALID_TEST_CASE,
}

# Explicit NULL sentinel unlikely to collide with ordinary string data
NULL_SENTINEL = "\x01__YAAP_NULL__\x02"
FIELD_SEP = "\x1f"
ROW_SEP = "\x1e"


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def discover_pg_bin(explicit: Optional[str] = None) -> Path:
    if explicit:
        return Path(explicit)
    env = os.environ.get("PG_BIN")
    if env:
        return Path(env)
    pg_config = shutil.which("pg_config")
    if pg_config:
        out = subprocess.check_output([pg_config, "--bindir"], text=True).strip()
        if out:
            return Path(out)
    # Fallback common local build path
    candidate = Path("/Users/chenyunwen/sloud_ws/pg_install/bin")
    if candidate.is_dir():
        return candidate
    raise RuntimeError("Could not locate PostgreSQL binaries; pass --pg-bin or set PG_BIN")


def discover_yaap_lib(explicit: Optional[str] = None, repo_root: Optional[Path] = None) -> Path:
    if explicit:
        return Path(explicit)
    env = os.environ.get("PG_YAAP_LIB")
    if env:
        return Path(env)
    root = repo_root or default_repo_root()
    ext = ".dylib" if platform.system() == "Darwin" else ".so"
    for rel in [f"build/pg_yaap{ext}", f"build-release/pg_yaap{ext}", f"build-debug/pg_yaap{ext}"]:
        p = root / rel
        if p.exists():
            return p
    raise RuntimeError(f"Could not locate pg_yaap{ext}; pass --yaap-lib or build the project first")


def git_commit_sha(repo_root: Optional[Path] = None) -> str:
    root = repo_root or default_repo_root()
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


@dataclass
class QueryOutcome:
    ok: bool
    rows: list[tuple[str, ...]] = field(default_factory=list)
    stdout: str = ""
    stderr: str = ""
    sqlstate: str = ""
    timed_out: bool = False
    crashed: bool = False
    elapsed_ms: float = 0.0


@dataclass
class CaseResult:
    case_id: str
    suite: str
    category: str
    sql: str
    status: str
    expected_mode: str = "yaap"  # "yaap" | "expected_fallback" | "either"
    actual_path: str = "unknown"  # "yaap" | "pg_fallback" | "error"
    detail: str = ""
    pg_sqlstate: str = ""
    yaap_sqlstate: str = ""
    pg_rows: int = 0
    yaap_rows: int = 0
    elapsed_ms: float = 0.0
    gucs: dict[str, str] = field(default_factory=dict)
    explain_snippet: str = ""

    @property
    def passed(self) -> bool:
        return self.status in PASSING_STATUSES


class DisposablePGCluster:
    """Manages a disposable local PostgreSQL instance for isolated testing."""

    def __init__(
        self,
        pg_bin: Path,
        yaap_lib: Path,
        port: Optional[int] = None,
        shared_preload: bool = False,
        extra_pg_opts: Optional[Sequence[str]] = None,
        keep_dir: bool = False,
        prefix: str = "pg_yaap_rq_",
    ) -> None:
        self.pg_bin = Path(pg_bin)
        self.yaap_lib = Path(yaap_lib).resolve()
        self.port = port or find_free_port()
        self.shared_preload = shared_preload
        self.extra_pg_opts = list(extra_pg_opts or [])
        self.keep_dir = keep_dir
        self.base_dir = Path(tempfile.mkdtemp(prefix=prefix, dir="/tmp"))
        self.data_dir = self.base_dir / "data"
        self.sock_dir = self.base_dir / "sock"
        self.log_file = self.base_dir / "postgres.log"
        self.started = False

    def _pg_start_opts(self) -> list[str]:
        opts = [
            f"-p {self.port}",
            f"-k {self.sock_dir}",
            "-c listen_addresses=''",
            "-c shared_buffers=128MB",
            "-c max_connections=64",
            "-c max_worker_processes=32",
            "-c max_parallel_workers=12",
            "-c max_parallel_workers_per_gather=4",
            "-c log_min_messages=warning",
            "-c logging_collector=off",
            "-c pg_yaap.verify_optimizer=on",
            f"-c dynamic_library_path='{self.yaap_lib.parent}:$libdir'",
        ]
        if platform.system() == "Darwin":
            opts.append("-c shared_memory_type=mmap")
            opts.append("-c dynamic_shared_memory_type=mmap")
        if self.shared_preload:
            opts.append(f"-c shared_preload_libraries='{self.yaap_lib}'")
        opts.extend(self.extra_pg_opts)
        return opts

    def start_server(self, extra_env: Optional[dict[str, str]] = None) -> None:
        pg_ctl = str(self.pg_bin / "pg_ctl")
        opts = self._pg_start_opts()
        start_cmd = [
            pg_ctl,
            "-D",
            str(self.data_dir),
            "-l",
            str(self.log_file),
            "-w",
            "-t",
            "30",
            "start",
            "-o",
            " ".join(opts),
        ]
        env = os.environ.copy()
        if extra_env:
            env.update(extra_env)
        res = subprocess.run(start_cmd, env=env, capture_output=True, text=True)
        if res.returncode != 0:
            log_tail = self.read_log_tail(80)
            raise RuntimeError(
                f"pg_ctl start failed:\n{res.stdout}\n{res.stderr}\n--- PG LOG ---\n{log_tail}"
            )
        self.started = True

    def start(self) -> "DisposablePGCluster":
        self.sock_dir.mkdir(parents=True, exist_ok=True)
        initdb = str(self.pg_bin / "initdb")

        init_cmd = [
            initdb,
            "-D",
            str(self.data_dir),
            "-U",
            "postgres",
            "--no-locale",
            "--encoding=UTF8",
        ]
        # Avoid SysV shm EPERM in macOS sandboxes / constrained CI containers
        if platform.system() == "Darwin":
            init_cmd += ["-c", "shared_memory_type=mmap", "-c", "dynamic_shared_memory_type=mmap"]

        res = subprocess.run(init_cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"initdb failed:\n{res.stdout}\n{res.stderr}")

        self.start_server()
        return self

    def restart(self, immediate: bool = True) -> None:
        """Stop and restart PostgreSQL on the same data directory (e.g., after a crash)."""
        pg_ctl = str(self.pg_bin / "pg_ctl")
        mode = "immediate" if immediate else "fast"
        subprocess.run(
            [pg_ctl, "-D", str(self.data_dir), "-m", mode, "-w", "-t", "15", "stop"],
            capture_output=True,
            text=True,
        )
        status_res = subprocess.run(
            [pg_ctl, "-D", str(self.data_dir), "status"],
            capture_output=True,
            text=True,
        )
        pid_file = self.data_dir / "postmaster.pid"
        if status_res.returncode != 0 and pid_file.exists():
            pid_file.unlink(missing_ok=True)
        self.started = False
        self.start_server()

    def pg_conninfo(self, dbname: str = "postgres", user: str = "postgres") -> str:
        return f"host={self.sock_dir} port={self.port} dbname={dbname} user={user}"

    def stop(self, immediate: bool = False) -> None:
        if self.started:
            pg_ctl = str(self.pg_bin / "pg_ctl")
            mode = "immediate" if immediate else "fast"
            subprocess.run(
                [pg_ctl, "-D", str(self.data_dir), "-m", mode, "-w", "-t", "15", "stop"],
                capture_output=True,
                text=True,
            )
            self.started = False
        if not self.keep_dir and self.base_dir.exists():
            shutil.rmtree(self.base_dir, ignore_errors=True)

    def __enter__(self) -> "DisposablePGCluster":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    def is_alive(self) -> bool:
        pg_isready = str(self.pg_bin / "pg_isready")
        res = subprocess.run(
            [pg_isready, "-h", str(self.sock_dir), "-p", str(self.port), "-U", "postgres"],
            capture_output=True,
            text=True,
        )
        return res.returncode == 0

    def read_log_tail(self, lines: int = 120, max_bytes: int = 262144) -> str:
        if not self.log_file.exists():
            return ""
        try:
            with self.log_file.open("rb") as fh:
                fh.seek(0, os.SEEK_END)
                size = fh.tell()
                fh.seek(max(0, size - max(4096, max_bytes)), os.SEEK_SET)
                raw = fh.read()
        except OSError:
            return ""
        content = raw.decode("utf-8", errors="replace").splitlines()
        return "\n".join(content[-lines:])

    def count_temp_files(self) -> int:
        base_tmp = self.data_dir / "base" / "pgsql_tmp"
        if not base_tmp.exists():
            return 0
        return sum(1 for _ in base_tmp.rglob("*") if _.is_file())

    def psql_base_cmd(self, dbname: str = "postgres", user: str = "postgres") -> list[str]:
        return [
            str(self.pg_bin / "psql"),
            "-X",
            "-h",
            str(self.sock_dir),
            "-p",
            str(self.port),
            "-U",
            user,
            "-d",
            dbname,
            "-v",
            "ON_ERROR_STOP=1",
        ]

    def exec_sql(
        self,
        sql: str,
        dbname: str = "postgres",
        user: str = "postgres",
        timeout: float = 30.0,
        load_yaap: bool = False,
        gucs: Optional[dict[str, str]] = None,
    ) -> QueryOutcome:
        """Execute DDL/DML/arbitrary SQL script without row framing."""
        prefix_lines: list[str] = []
        if load_yaap and not self.shared_preload:
            prefix_lines.append(f"LOAD '{self.yaap_lib}';")
        for k, v in (gucs or {}).items():
            prefix_lines.append(f"SET {k} = {v};")
        full_sql = "\n".join(prefix_lines) + ("\n" if prefix_lines else "") + sql + "\n"

        t0 = time.monotonic()
        cmd = self.psql_base_cmd(dbname=dbname, user=user) + ["-q", "-t", "-A"]
        try:
            proc = subprocess.run(
                cmd,
                input=full_sql,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            elapsed = (time.monotonic() - t0) * 1000.0
            sqlstate = _extract_sqlstate(proc.stderr)
            crashed = _looks_like_crash(proc.stderr)
            return QueryOutcome(
                ok=(proc.returncode == 0),
                stdout=proc.stdout,
                stderr=proc.stderr,
                sqlstate=sqlstate,
                crashed=crashed,
                elapsed_ms=elapsed,
            )
        except subprocess.TimeoutExpired as e:
            elapsed = (time.monotonic() - t0) * 1000.0
            return QueryOutcome(
                ok=False,
                stdout=(e.stdout or "") if isinstance(e.stdout, str) else "",
                stderr=(e.stderr or "") if isinstance(e.stderr, str) else "",
                timed_out=True,
                elapsed_ms=elapsed,
            )

    def fetch_query(
        self,
        query: str,
        dbname: str = "postgres",
        user: str = "postgres",
        timeout: float = 30.0,
        load_yaap: bool = True,
        gucs: Optional[dict[str, str]] = None,
    ) -> QueryOutcome:
        """Run a single SELECT query and capture structured rows + SQLSTATE."""
        clean_q = query.strip().rstrip(";")
        setup_lines: list[str] = [
            "\\set VERBOSITY verbose",
            f"\\pset null '{NULL_SENTINEL}'",
            f"\\pset fieldsep '{FIELD_SEP}'",
            f"\\pset recordsep '{ROW_SEP}'",
            "\\pset tuples_only on",
            "\\pset format unaligned",
            "\\pset footer off",
            "SET lc_messages = 'C';",
            "SET TimeZone = 'UTC';",
            "SET datestyle = 'ISO, MDY';",
            "SET intervalstyle = 'postgres';",
            "SET extra_float_digits = 0;",
        ]
        if load_yaap and not self.shared_preload:
            setup_lines.append(f"LOAD '{self.yaap_lib}';")
        for k, v in (gucs or {}).items():
            setup_lines.append(f"SET {k} = {v};")

        # Emit a clean marker before executing the actual query so LOAD/SET output is never mixed
        marker = "__YAAP_RESULT_BEGIN__"
        script = (
            "\n".join(setup_lines)
            + f"\n\\echo {marker}\n"
            + clean_q
            + ";\n"
        )

        t0 = time.monotonic()
        cmd = self.psql_base_cmd(dbname=dbname, user=user) + ["-q"]
        try:
            proc = subprocess.run(
                cmd,
                input=script,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            elapsed = (time.monotonic() - t0) * 1000.0
            sqlstate = _extract_sqlstate(proc.stderr)
            crashed = _looks_like_crash(proc.stderr)
            if proc.returncode != 0:
                return QueryOutcome(
                    ok=False,
                    stdout=proc.stdout,
                    stderr=proc.stderr,
                    sqlstate=sqlstate,
                    crashed=crashed,
                    elapsed_ms=elapsed,
                )
            payload = proc.stdout
            idx = payload.find(marker + "\n")
            if idx != -1:
                payload = payload[idx + len(marker) + 1 :]
            # psql unaligned mode always appends one trailing newline after the final record
            if payload.endswith("\n"):
                payload = payload[:-1]
            rows: list[tuple[str, ...]] = []
            if payload:
                raw_rows = payload.split(ROW_SEP)
                # Strip trailing empty record if recordsep terminated the stream
                if raw_rows and raw_rows[-1] == "":
                    raw_rows.pop()
                for rr in raw_rows:
                    rows.append(tuple(rr.split(FIELD_SEP)))
            return QueryOutcome(
                ok=True,
                rows=rows,
                stdout=payload,
                stderr=proc.stderr,
                sqlstate="",
                elapsed_ms=elapsed,
            )
        except subprocess.TimeoutExpired as e:
            elapsed = (time.monotonic() - t0) * 1000.0
            return QueryOutcome(
                ok=False,
                stderr=(e.stderr or "") if isinstance(e.stderr, str) else "",
                timed_out=True,
                elapsed_ms=elapsed,
            )

    def explain_query(
        self,
        query: str,
        dbname: str = "postgres",
        user: str = "postgres",
        timeout: float = 20.0,
        load_yaap: bool = True,
        gucs: Optional[dict[str, str]] = None,
    ) -> tuple[bool, str, bool]:
        """Return (ok, explain_text, used_yaap)."""
        clean_q = query.strip().rstrip(";")
        out = self.exec_sql(
            f"EXPLAIN (COSTS OFF) {clean_q};",
            dbname=dbname,
            user=user,
            timeout=timeout,
            load_yaap=load_yaap,
            gucs=gucs,
        )
        if not out.ok:
            return False, out.stderr, False
        used_yaap = ("Planner: YAAP optimizer" in out.stdout) or (
            "Compiled Pipelines (" in out.stdout
        )
        return True, out.stdout, used_yaap


def _extract_sqlstate(stderr: str) -> str:
    # With \set VERBOSITY verbose, PostgreSQL prints: ERROR:  22012: division by zero
    for line in stderr.splitlines():
        if "ERROR:" in line or "FATAL:" in line:
            parts = line.split(":")
            for p in parts[1:]:
                tok = p.strip()
                if len(tok) == 5 and tok.isalnum():
                    return tok
    return ""


def _looks_like_crash(stderr: str) -> bool:
    needles = (
        "server closed the connection unexpectedly",
        "terminating connection because of crash of another server process",
        "segmentation fault",
        "AddressSanitizer",
        "UndefinedBehaviorSanitizer",
        "TRAP:",
        "FailedAssertion",
    )
    low = stderr.lower()
    return any(n.lower() in low for n in needles)


def _try_parse_float(val: str) -> Optional[float]:
    if val == NULL_SENTINEL:
        return None
    low = val.strip().lower()
    if low == "nan":
        return float("nan")
    if low in ("infinity", "+infinity", "inf", "+inf"):
        return float("inf")
    if low in ("-infinity", "-inf"):
        return float("-inf")
    # Only treat strings with decimal point or scientific notation as floats
    if "." in low or "e" in low:
        try:
            return float(low)
        except ValueError:
            return None
    return None


def values_equal(a: str, b: str, float_rtol: float = 1e-6, float_atol: float = 1e-9) -> bool:
    if a == b:
        return True
    if a == NULL_SENTINEL or b == NULL_SENTINEL:
        return False
    fa = _try_parse_float(a)
    fb = _try_parse_float(b)
    if fa is not None and fb is not None:
        if math.isnan(fa) and math.isnan(fb):
            return True
        if math.isinf(fa) or math.isinf(fb):
            return fa == fb
        return math.isclose(fa, fb, rel_tol=float_rtol, abs_tol=float_atol)
    return False


def _canonical_sort_key(row: tuple[str, ...]) -> tuple[tuple[int, str], ...]:
    out = []
    for cell in row:
        if cell == NULL_SENTINEL:
            out.append((2, ""))
        else:
            f = _try_parse_float(cell)
            if f is not None:
                if math.isnan(f):
                    out.append((1, "nan"))
                elif math.isinf(f):
                    out.append((0, "+inf" if f > 0 else "-inf"))
                else:
                    # Round to 5 sig figs for bucket alignment; exact values_equal verifies match
                    out.append((0, f"{f:+.6e}"))
            else:
                out.append((0, cell))
    return tuple(out)


def compare_results(
    pg_rows: list[tuple[str, ...]],
    yaap_rows: list[tuple[str, ...]],
    ordered: bool = False,
    float_rtol: float = 1e-6,
    float_atol: float = 1e-9,
) -> tuple[bool, str]:
    if len(pg_rows) != len(yaap_rows):
        return (
            False,
            f"row count mismatch: pg={len(pg_rows)} vs yaap={len(yaap_rows)}; "
            f"pg_sample={pg_rows[:3]} yaap_sample={yaap_rows[:3]}",
        )
    if not pg_rows:
        return True, ""

    if ordered:
        for i, (r1, r2) in enumerate(zip(pg_rows, yaap_rows)):
            if len(r1) != len(r2) or not all(
                values_equal(c1, c2, float_rtol, float_atol) for c1, c2 in zip(r1, r2)
            ):
                return (
                    False,
                    f"ordered mismatch at row {i}: pg={r1} vs yaap={r2}",
                )
        return True, ""

    # Unordered multiset comparison: fast exact check first, then canonical sort + float tolerance
    if sorted(pg_rows) == sorted(yaap_rows):
        return True, ""

    s1 = sorted(pg_rows, key=_canonical_sort_key)
    s2 = sorted(yaap_rows, key=_canonical_sort_key)
    first_mismatch: Optional[tuple[int, tuple[str, ...], tuple[str, ...]]] = None
    for i, (r1, r2) in enumerate(zip(s1, s2)):
        if len(r1) != len(r2) or not all(
            values_equal(c1, c2, float_rtol, float_atol) for c1, c2 in zip(r1, r2)
        ):
            first_mismatch = (i, r1, r2)
            break
    if first_mismatch is None:
        return True, ""

    # Fallback for float rounding bucket-boundary splits in _canonical_sort_key
    # (e.g., 1.00000049 -> +1.000000e+00 vs 1.00000051 -> +1.000001e+00):
    # group exact non-numeric cells first so float bucket splits on earlier columns
    # never displace matching exact payload keys across hundreds of rows.
    def _exact_first_key(row: tuple[str, ...]) -> tuple[tuple[tuple[int, int, str], ...], tuple[tuple[int, float], ...]]:
        exact_part: list[tuple[int, int, str]] = []
        fuzzy_part: list[tuple[int, float]] = []
        for idx, cell in enumerate(row):
            if cell == NULL_SENTINEL:
                exact_part.append((idx, 2, ""))
                continue
            f = _try_parse_float(cell)
            if f is not None:
                if math.isnan(f):
                    exact_part.append((idx, 1, "nan"))
                else:
                    fuzzy_part.append((idx, 0.0 if f == 0.0 else f))
            else:
                exact_part.append((idx, 0, cell))
        return (tuple(exact_part), tuple(fuzzy_part))

    n1 = sorted(pg_rows, key=_exact_first_key)
    n2 = sorted(yaap_rows, key=_exact_first_key)
    used = [False] * len(n2)
    full_scan = len(n2) <= 2048
    window = len(n2) if full_scan else 512
    for i, r1 in enumerate(n1):
        lo = 0 if full_scan else max(0, i - window)
        hi = len(n2) if full_scan else min(len(n2), i + window + 1)
        matched = False
        for j in range(lo, hi):
            if not used[j] and len(r1) == len(n2[j]) and all(
                values_equal(c1, c2, float_rtol, float_atol) for c1, c2 in zip(r1, n2[j])
            ):
                used[j] = True
                matched = True
                break
        if not matched:
            mi, mr1, mr2 = first_mismatch
            return (
                False,
                f"unordered mismatch at sorted row {mi}: pg={mr1} vs yaap={mr2}",
            )
    return True, ""


def write_json_report(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def write_junit_xml(path: Path, suite_name: str, results: Iterable[CaseResult]) -> None:
    items = list(results)
    failures = sum(1 for r in items if not r.passed)
    total_sec = sum(r.elapsed_ms for r in items) / 1000.0
    ts = ET.Element(
        "testsuite",
        attrib={
            "name": suite_name,
            "tests": str(len(items)),
            "failures": str(failures),
            "errors": "0",
            "time": f"{total_sec:.3f}",
        },
    )
    for r in items:
        tc = ET.SubElement(
            ts,
            "testcase",
            attrib={
                "classname": f"{r.suite}.{r.category}",
                "name": r.case_id,
                "time": f"{r.elapsed_ms / 1000.0:.4f}",
            },
        )
        if not r.passed:
            fail = ET.SubElement(
                tc,
                "failure",
                attrib={"type": r.status, "message": (r.detail or r.status)[:500]},
            )
            fail.text = (
                f"Status: {r.status}\n"
                f"Expected: {r.expected_mode}, Actual path: {r.actual_path}\n"
                f"PG SQLSTATE: {r.pg_sqlstate}, YAAP SQLSTATE: {r.yaap_sqlstate}\n"
                f"SQL:\n{r.sql}\n"
                f"Detail:\n{r.detail}\n"
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(ts).write(path, encoding="utf-8", xml_declaration=True)


def export_failure_bundle(
    out_dir: Path,
    case: CaseResult,
    schema_sql: str = "",
    pg_log_tail: str = "",
    extra: Optional[dict[str, Any]] = None,
) -> Path:
    bundle_dir = out_dir / "failures" / case.case_id.replace("/", "_")
    bundle_dir.mkdir(parents=True, exist_ok=True)
    (bundle_dir / "case.json").write_text(
        json.dumps({**asdict(case), **(extra or {})}, indent=2, ensure_ascii=False) + "\n"
    )
    (bundle_dir / "repro.sql").write_text(
        f"-- Case: {case.case_id} ({case.status})\n"
        f"-- Expected: {case.expected_mode}, Actual: {case.actual_path}\n"
        + (f"\n-- Schema / Setup\n{schema_sql}\n" if schema_sql else "")
        + f"\n-- Failing Query\n{case.sql.strip().rstrip(';')};\n"
    )
    if pg_log_tail:
        (bundle_dir / "postgres_log_tail.txt").write_text(pg_log_tail + "\n")
    return bundle_dir


_KNOWN_PG_DATA_DEPENDENT_XX000_SUBSTRINGS = (
    "unrecognized object type abbreviation:",
    "unrecognized class id:",
    "unsupported object class:",
    "unrecognized interval typmod:",
    "invalid interval typmod:",
    "unrecognized privilege type:",
    "invalid memory alloc request size",
)

_KNOWN_PG_DATA_DEPENDENT_54000_SUBSTRINGS = (
    "requested length too large",
    "null character not permitted",
)

_KNOWN_PG_DATA_DEPENDENT_0A000_SUBSTRINGS = (
    "nondeterministic collations are not supported",
    "timestamps cannot be binned into intervals containing months or years",
)

_NONDET_COLLATION_OP_WORDS = frozenset({
    "ilike",
    "like",
    "starts_with",
    "text_starts_with",
    "strpos",
    "position",
    "replace",
    "regexp_match",
    "regexp_matches",
    "regexp_replace",
    "regexp_like",
    "regexp_count",
    "regexp_instr",
    "regexp_substr",
    "texticlike",
    "texticnlike",
    "bpchariclike",
    "bpcharicnlike",
    "nameiclike",
    "nameicnlike",
})


def has_yaap_engine_error_marker(error_msg: str) -> bool:
    return bool(re.search(r"\bpg_yaap\b|\byaap\b(?!_fuzz\b)", (error_msg or "").lower()))


def is_pg_nondet_collation_error(sqlstate: str, error_msg: str) -> bool:
    return (
        sqlstate == "0A000"
        and not has_yaap_engine_error_marker(error_msg)
        and "nondeterministic collations are not supported" in (error_msg or "").lower()
    )


def is_pg_indeterminate_collation_error(sqlstate: str, error_msg: str) -> bool:
    return (
        sqlstate == "42P22"
        and not has_yaap_engine_error_marker(error_msg)
        and "could not determine which collation to use" in (error_msg or "").lower()
    )


def _match_dollar_tag(text: str, pos: int) -> Optional[str]:
    if pos >= len(text) or text[pos] != "$":
        return None
    end = pos + 1
    if end < len(text) and text[end] == "$":
        return "$$"
    if end < len(text) and (text[end].isalpha() or text[end] == "_"):
        end += 1
        while end < len(text) and (text[end].isalnum() or text[end] == "_"):
            end += 1
        if end < len(text) and text[end] == "$":
            return text[pos : end + 1]
    return None


_PG_MULTI_OP_CHARS = frozenset("~!@#^&|?<>=")
_NONDET_COLLATION_OP_STRINGS = frozenset({"~", "~*", "!~", "!~*", "~~", "~~*", "!~~", "!~~*", "^@"})
_CMP_OP_STRINGS = frozenset({"=", "<>", "!=", "<", "<=", ">", ">="})


def _tokenize_sql_for_guard_check(sql: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            nl = sql.find("\n", i + 2)
            i = n if nl < 0 else nl + 1
            continue
        if ch == "/" and i + 1 < n and sql[i + 1] == "*":
            depth = 1
            i += 2
            while i < n and depth > 0:
                if sql[i : i + 2] == "/*":
                    depth += 1
                    i += 2
                elif sql[i : i + 2] == "*/":
                    depth -= 1
                    i += 2
                else:
                    i += 1
            continue
        if ch == "'":
            i += 1
            while i < n:
                if sql[i] == "'":
                    if i + 1 < n and sql[i + 1] == "'":
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            tokens.append(("LIT", ""))
            continue
        if ch == '"':
            start = i + 1
            i += 1
            closed = False
            while i < n:
                if sql[i] == '"':
                    if i + 1 < n and sql[i + 1] == '"':
                        i += 2
                        continue
                    closed = True
                    i += 1
                    break
                i += 1
            raw_ident = sql[start : i - 1] if closed else sql[start:i]
            tokens.append(("QIDENT", raw_ident.replace('""', '"').lower()))
            continue
        if ch == "$":
            tag = _match_dollar_tag(sql, i)
            if tag:
                end = sql.find(tag, i + len(tag))
                tokens.append(("LIT", ""))
                if end < 0:
                    break
                i = end + len(tag)
                continue
        if ch in ("(", ")", ",", ";"):
            tokens.append(("PUNCT", ch))
            i += 1
            continue
        if ch.isalpha() or ch == "_":
            start = i
            while i < n and (sql[i].isalnum() or sql[i] in "_$"):
                i += 1
            tokens.append(("WORD", sql[start:i].lower()))
            continue
        if ch in _PG_MULTI_OP_CHARS:
            start = i
            while i < n and (
                sql[i] in _PG_MULTI_OP_CHARS
                or (sql[i] == "*" and i > start and sql[i - 1] == "~")
            ):
                i += 1
            tokens.append(("OP", sql[start:i]))
            continue
        tokens.append(("OP", ch))
        i += 1
    return tokens


def _has_case_branch_guarding_ops(
    tokens: list[tuple[str, str]],
    include_cmp_ops: bool,
) -> bool:
    ntok = len(tokens)
    guard_stack: list[list[object]] = []
    paren_depth = 0
    for i, (kind, val) in enumerate(tokens):
        if kind == "PUNCT" and val == "(":
            paren_depth += 1
            continue
        if kind == "PUNCT" and val == ")":
            if (
                guard_stack
                and guard_stack[-1][0] in ("coalesce", "nullif")
                and guard_stack[-1][1] == paren_depth
            ):
                guard_stack.pop()
            paren_depth = max(0, paren_depth - 1)
            continue
        if kind == "PUNCT" and val == ",":
            if (
                guard_stack
                and guard_stack[-1][0] == "coalesce"
                and guard_stack[-1][1] == paren_depth
            ):
                guard_stack[-1][2] = True
            continue
        is_fn_call = (
            (kind == "WORD" or kind == "QIDENT")
            and i + 1 < ntok
            and tokens[i + 1] == ("PUNCT", "(")
        )
        if kind == "WORD":
            if val == "case":
                guard_stack.append(["case", paren_depth, False, 0])
                continue
            if (
                val == "when"
                and guard_stack
                and guard_stack[-1][0] == "case"
                and guard_stack[-1][1] == paren_depth
            ):
                wcnt = int(guard_stack[-1][3]) + 1
                guard_stack[-1][3] = wcnt
                if wcnt >= 2:
                    guard_stack[-1][2] = True
                continue
            if (
                val in ("then", "else")
                and guard_stack
                and guard_stack[-1][0] == "case"
                and guard_stack[-1][1] == paren_depth
            ):
                guard_stack[-1][2] = True
                continue
            if (
                val == "end"
                and guard_stack
                and guard_stack[-1][0] == "case"
                and guard_stack[-1][1] == paren_depth
            ):
                guard_stack.pop()
                continue
        if is_fn_call and val == "coalesce":
            guard_stack.append(["coalesce", paren_depth + 1, False, 0])
            continue
        if is_fn_call and val == "nullif":
            if include_cmp_ops and any(bool(entry[2]) for entry in guard_stack):
                return True
            guard_stack.append(["nullif", paren_depth + 1, True, 0])
            continue
        if not any(bool(entry[2]) for entry in guard_stack):
            continue
        if kind == "OP":
            if val in _NONDET_COLLATION_OP_STRINGS:
                return True
            if include_cmp_ops and val in _CMP_OP_STRINGS:
                return True
        elif include_cmp_ops and kind == "WORD" and val == "is":
            if (i + 1 < ntok and tokens[i + 1] == ("WORD", "distinct")) or (
                i + 2 < ntok
                and tokens[i + 1] == ("WORD", "not")
                and tokens[i + 2] == ("WORD", "distinct")
            ):
                return True
        elif (kind == "WORD" or is_fn_call) and val in _NONDET_COLLATION_OP_WORDS:
            return True
    return False


def sql_has_case_guarding_nondet_op(sql: str) -> bool:
    """Return True when a guarded CASE branch (THEN, ELSE, or 2nd+ WHEN),
    a non-first COALESCE argument, or NULLIF wraps a pattern/regex operator
    that can raise PG 0A000 nondeterministic-collation errors."""
    tokens = _tokenize_sql_for_guard_check(sql or "")
    return _has_case_branch_guarding_ops(tokens, include_cmp_ops=False)


def sql_has_case_guarding_indet_collation_op(sql: str, error_msg: str) -> bool:
    """Return True when a guarded CASE/COALESCE branch wraps a collation-sensitive
    comparison/pattern operator that can raise PG 42P22 indeterminate-collation errors."""
    low = (error_msg or "").lower()
    tokens = _tokenize_sql_for_guard_check(sql or "")
    if any(k in low for k in ("for regular expression", "for like", "for ilike")):
        return _has_case_branch_guarding_ops(tokens, include_cmp_ops=False)
    return _has_case_branch_guarding_ops(tokens, include_cmp_ops=True)


_UNCORR_SUBQUERY_JOIN_EXPLAIN_RE = re.compile(
    r"(?:^|[^A-Z_])(?:"
    r"CROSS_PRODUCT\b"
    r"|HASH_JOIN\s*\[[^\]]*\btype=(?:SINGLE|MARK|SEMI|ANTI|RIGHT_SEMI)\b(?![^\]]*\b(?:corr=|dependent=true))"
    r"|HASH_JOIN\s*\[(?![^\]]*\b(?:conds=|corr=|dependent=true))[^\]]*\btype=INNER\b"
    r")",
    flags=re.MULTILINE,
)


def yaap_explain_has_uncorrelated_subquery_join(explain_text: str) -> bool:
    """Return True when YAAP's physical EXPLAIN plan contains an uncorrelated
    subquery join (`CROSS_PRODUCT`, uncorrelated `HASH_JOIN` with
    `type=SINGLE|MARK|SEMI|ANTI|RIGHT_SEMI`, or conditionless scalar-broadcast
    `HASH_JOIN` with `type=INNER` and no `conds=`), excluding `*_DELIM_HASH_JOIN`,
    `corr=`, and `dependent=true`."""
    return bool(_UNCORR_SUBQUERY_JOIN_EXPLAIN_RE.search(explain_text or ""))


def yaap_explain_root_is_empty(explain_text: str) -> bool:
    """Return True only when the YAAP physical plan's root operator itself is
    statically empty (`EMPTY_RESULT` or `[rows=0,`), never matching an inner
    child node such as `LIMIT [rows=0, cols=1, has_offset=true]`."""
    marker = "YAAP Physical Plan:"
    idx = explain_text.find(marker)
    if idx < 0:
        return False
    for line in explain_text[idx + len(marker) :].splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        return "EMPTY_RESULT" in stripped or "[rows=0," in stripped
    return False


def is_valid_invariant8_eval_order_error(sqlstate: str, error_msg: str) -> bool:
    """Return True for non-internal SQL data/cast/syntax/collation/cardinality errors
    that can legitimately differ across evaluation orders (AGENTS.md Invariant #8).
    Never matches 42501 ACL, 53*/57* resource/cancel, or YAAP engine errors.
    """
    if not sqlstate or has_yaap_engine_error_marker(error_msg):
        return False
    low = (error_msg or "").lower()
    if sqlstate.startswith(("22", "21")) or sqlstate in {"42601", "42804", "42846"}:
        return True
    if sqlstate == "0A000":
        return (
            any(sub in low for sub in _KNOWN_PG_DATA_DEPENDENT_0A000_SUBSTRINGS)
            or "encoding conversion" in low
        )
    if sqlstate == "42P22":
        return "could not determine which collation to use" in low
    if sqlstate == "42883":
        return "could not identify a comparison function for type" in low
    if sqlstate == "54000":
        return any(sub in low for sub in _KNOWN_PG_DATA_DEPENDENT_54000_SUBSTRINGS)
    if sqlstate == "XX000":
        return any(sub in low for sub in _KNOWN_PG_DATA_DEPENDENT_XX000_SUBSTRINGS)
    return sqlstate in {"3D000", "3F000", "42602", "42P01", "42704", "55000"}
