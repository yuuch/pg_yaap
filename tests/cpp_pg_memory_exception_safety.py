#!/usr/bin/env python3
"""Regression suite for C++/PostgreSQL MemoryContext & Exception-Safety fixes.

Covers all 7 audited failure modes:
  1. >16 MiB TOAST varlena Gather across Order, Aggregate, HashJoin, Window, and CTE DelimScan
  2. C++ exceptions inside PG_TRY() / PG_ENSURE_ERROR_CLEANUP() (leader & parallel workers)
  3. Planning-time PostgreSQL ereport(ERROR) unwinding across C++ frames (InvokePgKernelCall)
  4. RAII ScopedRelation / ScopedSysCacheTuple zero relcache/catcache leak on planner error
  5. Executor runtime state & CoreHostVector MemoryContext reclamation on error / cancel
  6. Complete C++-to-PG exception firewall at extern "C" boundaries
  7. Preservation of active errordata during pg_yaap_delete_plan on transaction abort
"""
import os
from pathlib import Path
import select
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PSQL = os.environ.get("PSQL", "psql")
LIBRARY = Path(os.environ.get("YAAP_LIBRARY", ROOT / "build/pg_yaap.dylib")).resolve()
SCHEMA = f"yaap_mem_eh_safety_{os.getpid()}"
BASE = [PSQL, "-X", "-qAt", "-P", "pager=off"]


def run_psql(sql: str, on_error_stop: bool = True, timeout: int = 120) -> subprocess.CompletedProcess:
    cmd = list(BASE)
    if on_error_stop:
        cmd.extend(["-v", "ON_ERROR_STOP=1"])
    return subprocess.run(cmd, input=sql, text=True, capture_output=True, timeout=timeout)


def checked(sql: str, timeout: int = 120) -> str:
    res = run_psql(sql, on_error_stop=True, timeout=timeout)
    if res.returncode != 0:
        raise AssertionError(f"psql failed (rc={res.returncode}):\n{res.stderr}\nSQL:\n{sql[:500]}")
    return res.stdout


def lib_sql() -> str:
    escaped = str(LIBRARY).replace("'", "''")
    return f"LOAD '{escaped}'; SET search_path TO {SCHEMA}, public; "


class PersistentPsqlSession:
    """Drives a single persistent PostgreSQL backend to measure RSS & leak warnings."""

    def __init__(self) -> None:
        self.proc = subprocess.Popen(
            [PSQL, "-X", "-qAt", "-P", "pager=off"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        os.set_blocking(self.proc.stderr.fileno(), False)
        self.backend_pid = int(self.query_scalar("SELECT pg_backend_pid();"))

    def drain_stderr(self) -> str:
        assert self.proc.stderr is not None
        fd = self.proc.stderr.fileno()
        chunks = []
        while True:
            try:
                data = os.read(fd, 65536)
            except BlockingIOError:
                break
            if not data:
                break
            chunks.append(data.decode("utf-8", errors="replace"))
        return "".join(chunks)

    def send_and_sync(self, sql: str) -> tuple[str, str]:
        sentinel = f"__YAAP_SYNC_{time.monotonic_ns()}__"
        assert self.proc.stdin is not None and self.proc.stdout is not None and self.proc.stderr is not None
        self.proc.stdin.write(f"{sql}\nSELECT '{sentinel}';\n")
        self.proc.stdin.flush()
        out_fd = self.proc.stdout.fileno()
        err_fd = self.proc.stderr.fileno()
        os.set_blocking(out_fd, False)
        out_buf = ""
        err_chunks: list[str] = []
        out_lines: list[str] = []
        found_sentinel = False
        while not found_sentinel:
            ready, _, _ = select.select([out_fd, err_fd], [], [], 1.0)
            if err_fd in ready:
                err_chunks.append(self.drain_stderr())
            if out_fd in ready:
                try:
                    data = os.read(out_fd, 65536)
                except BlockingIOError:
                    data = b""
                if not data:
                    err_chunks.append(self.drain_stderr())
                    raise AssertionError(
                        f"Backend PID {self.backend_pid} died unexpectedly!\nstderr:\n{''.join(err_chunks)}"
                    )
                out_buf += data.decode("utf-8", errors="replace")
                while "\n" in out_buf:
                    line, out_buf = out_buf.split("\n", 1)
                    if line == sentinel:
                        found_sentinel = True
                        break
                    out_lines.append(line)
        time.sleep(0.002)
        err_chunks.append(self.drain_stderr())
        return "\n".join(out_lines), "".join(err_chunks)

    def query_scalar(self, sql: str) -> str:
        out, err = self.send_and_sync(sql)
        if "ERROR:" in err or "FATAL:" in err or "PANIC:" in err:
            raise AssertionError(f"Unexpected error on {sql}:\n{err}")
        return out.strip()

    def rss_kb(self) -> int:
        try:
            ps = subprocess.run(
                ["ps", "-o", "rss=", "-p", str(self.backend_pid)],
                text=True,
                capture_output=True,
                check=True,
            )
            return int(ps.stdout.strip())
        except PermissionError:
            val = self.query_scalar(
                "SELECT (COALESCE(sum(total_bytes), 0) / 1024)::bigint "
                "FROM pg_backend_memory_contexts;"
            )
            return int(val)

    def close(self) -> None:
        if self.proc.stdin:
            try:
                self.proc.stdin.close()
            except Exception:
                pass
        self.proc.wait(timeout=10)
        if self.proc.stdout:
            self.proc.stdout.close()
        if self.proc.stderr:
            self.proc.stderr.close()


def test_large_toast_varlena_gather() -> None:
    """Issue 1: >16 MiB TOAST varlena strings through Order, Agg, Join, Window, and CTE."""
    setup_on = (
        lib_sql()
        + "SET pg_yaap.enabled = on; "
        + "SET pg_yaap.parallel_max_workers = 2; "
        + "SET pg_yaap.memory_limit = '512MB'; "
    )
    setup_off = f"SET search_path TO {SCHEMA}, public; SET pg_yaap.enabled = off; "

    queries = {
        "order_by": (
            "SELECT id, length(payload), md5(payload) "
            "FROM (SELECT id, payload FROM toast_big ORDER BY grp DESC, id ASC) s;"
        ),
        "hash_agg": (
            "SELECT grp, count(*), length(min(payload)), md5(min(payload)) "
            "FROM toast_big GROUP BY grp ORDER BY grp;"
        ),
        "hash_join": (
            "SELECT a.id, length(b.payload), md5(b.payload) "
            "FROM toast_probe a JOIN toast_big b ON a.id = b.id ORDER BY a.id;"
        ),
        "window": (
            "SELECT id, rn, length(payload), md5(payload) FROM ("
            "  SELECT id, payload, row_number() OVER (PARTITION BY grp ORDER BY id) AS rn "
            "  FROM toast_big"
            ") w ORDER BY id;"
        ),
        "cte_delim": (
            "WITH c AS MATERIALIZED (SELECT id, grp, payload FROM toast_big WHERE id <= 3) "
            "SELECT c1.id, length(c1.payload), md5(c2.payload) "
            "FROM c c1 JOIN c c2 ON c1.id = c2.id ORDER BY c1.id;"
        ),
        "multi_row_same_page_scan": (
            "SELECT id, length(payload), md5(payload) "
            "FROM toast_multi_page ORDER BY id;"
        ),
        "multi_row_same_page_filtered": (
            "SELECT id, length(payload), md5(payload) "
            "FROM toast_multi_page WHERE id >= 2 ORDER BY id;"
        ),
    }

    for name, q in queries.items():
        plan = checked(setup_on + "EXPLAIN (COSTS OFF) " + q)
        if "YAAP optimizer" not in plan:
            raise AssertionError(f"TOAST query '{name}' fell back instead of using YAAP:\n{plan}")
        expected = checked(setup_off + q)
        actual = checked(setup_on + q)
        if actual != expected:
            raise AssertionError(
                f"TOAST query '{name}' mismatch!\nExpected:\n{expected}\nActual:\n{actual}"
            )
        if "20971520" not in actual:
            raise AssertionError(f"Expected 20 MiB (20971520) payload in '{name}', got:\n{actual}")
    print("PASS [Issue 1]: 20 MiB TOAST varlena Gather across Order/Agg/HashJoin/Window/CTE", flush=True)


def test_runtime_exception_bridge_and_memory() -> None:
    """Issues 2, 5, 6, 7: C++ exception across PG_TRY & PG_ENSURE_ERROR_CLEANUP + flat RSS."""
    sess = PersistentPsqlSession()
    try:
        sess.send_and_sync(
            "\\set VERBOSITY verbose\n"
            + lib_sql()
            + "SET client_min_messages = warning;\n"
            + "SET pg_yaap.enabled = on;\n"
            + "SET pg_yaap.parallel_max_workers = 4;\n"
            + "SET pg_yaap.memory_limit = '128MB';"
        )

        # Verify both failing queries genuinely use YAAP optimizer.
        q_agg_err = "SELECT sum(1000000 / (id - 5000)) FROM err_t1;"
        q_join_err = (
            "SELECT sum(a.v / (b.id - 2500)) "
            "FROM err_t1 a JOIN err_t2 b ON a.k = b.k WHERE a.id <= 3000;"
        )
        for label, q in (("agg_err", q_agg_err), ("join_err", q_join_err)):
            plan, err = sess.send_and_sync("EXPLAIN (COSTS OFF) " + q)
            if "YAAP optimizer" not in plan or "ERROR:" in err:
                raise AssertionError(f"{label} did not plan with YAAP:\n{plan}\n{err}")

        for workers in (0, 4):
            sess.send_and_sync(f"SET pg_yaap.parallel_max_workers = {workers};")
            rss_after_warmup = 0
            total_iters = 80
            for i in range(total_iters):
                q = q_agg_err if (i % 2 == 0) else q_join_err
                _, err = sess.send_and_sync(q)
                if "22012:" not in err:
                    raise AssertionError(
                        f"Expected SQLSTATE 22012 on iter {i} (workers={workers}), got:\n{err}"
                    )
                if "reference leak" in err:
                    raise AssertionError(f"Relcache/catcache leak detected:\n{err}")
                if i == 15:
                    rss_after_warmup = sess.rss_kb()
            rss_end = sess.rss_kb()
            drift_kb = rss_end - rss_after_warmup
            if drift_kb > 16 * 1024:
                raise AssertionError(
                    f"Excessive RSS growth ({drift_kb} KB) across runtime exceptions "
                    f"(workers={workers})"
                )
            # Confirm backend and YAAP remain healthy immediately after 80 exceptions.
            ok_val = sess.query_scalar("SELECT sum(id) FROM err_t1;")
            if ok_val != "50005000":
                raise AssertionError(f"Post-error recovery query returned wrong sum: {ok_val}")
            print(
                f"PASS [Issues 2,5,6,7]: {total_iters} runtime C++ exceptions "
                f"(workers={workers}, RSS drift={drift_kb} KB)",
                flush=True,
            )
    finally:
        sess.close()


def test_statement_cancel_unwinding() -> None:
    """Issue 5: statement_timeout interrupt unwinding during parallel YAAP execution."""
    sess = PersistentPsqlSession()
    try:
        sess.send_and_sync(
            "\\set VERBOSITY verbose\n"
            + lib_sql()
            + "SET client_min_messages = warning;\n"
            + "SET pg_yaap.enabled = on;\n"
            + "SET pg_yaap.parallel_max_workers = 4;\n"
            + "SET pg_yaap.memory_limit = '128MB';"
        )
        heavy_q = (
            "SELECT a.k, sum(a.v + b.v + c.v) "
            "FROM err_t1 a JOIN err_t2 b ON a.k = b.k JOIN err_t2 c ON b.k = c.k "
            "GROUP BY a.k ORDER BY a.k;"
        )
        rss_warmup = 0
        timeouts_seen = 0
        for i in range(30):
            _, err = sess.send_and_sync(
                f"SET statement_timeout = '5ms'; {heavy_q}\nSET statement_timeout = '60s';"
            )
            if "57014:" in err:
                timeouts_seen += 1
            elif "ERROR:" in err:
                raise AssertionError(f"Unexpected error during statement_timeout test:\n{err}")
            if "reference leak" in err:
                raise AssertionError(f"Reference leak during cancel:\n{err}")
            if i == 5:
                rss_warmup = sess.rss_kb()
        rss_end = sess.rss_kb()
        drift_kb = rss_end - rss_warmup
        if timeouts_seen == 0:
            raise AssertionError("statement_timeout did not fire even once on heavy join")
        if drift_kb > 16 * 1024:
            raise AssertionError(f"Excessive RSS growth ({drift_kb} KB) across query cancellations")
        ok_val = sess.query_scalar("SELECT count(*) FROM err_t1;")
        if ok_val != "10000":
            raise AssertionError(f"Post-cancel query failed: {ok_val}")
        print(
            f"PASS [Issue 5 Cancel]: {timeouts_seen}/30 cancellations cleanly unwound "
            f"(RSS drift={drift_kb} KB)",
            flush=True,
        )
    finally:
        sess.close()


def test_planner_pg_error_raii_unwinding() -> None:
    """Issues 3 & 4: Planning-time PG ereport(ERROR) across C++ frames & zero relcache leak."""
    locker = PersistentPsqlSession()
    victim = PersistentPsqlSession()
    try:
        # Pre-warm victim with pg_yaap loaded and t1 cached, while locker holds AccessExclusiveLock
        # on t2 so QueryBinder opens & populates t1 in C++ and hits ereport(ERROR) (55P03) on t2!
        victim.send_and_sync(
            "\\set VERBOSITY verbose\n"
            + lib_sql()
            + "SET client_min_messages = warning;\n"
            + "SET pg_yaap.enabled = on;\n"
            + "SET lock_timeout = '8ms';"
        )
        # Warm relcache once before locking so t1 bindings execute fully before t2 lock fails.
        warm = victim.query_scalar("SELECT count(*) FROM err_t1 JOIN err_t2 ON err_t1.id = err_t2.id;")
        if warm != "5000":
            raise AssertionError(f"Unexpected warmup join count: {warm}")

        locker.send_and_sync(f"BEGIN; LOCK TABLE {SCHEMA}.err_t2 IN ACCESS EXCLUSIVE MODE;")

        rss_warmup = 0
        iters = 100
        for i in range(iters):
            _, err = victim.send_and_sync(
                "SELECT sum(err_t1.v + err_t2.v) FROM err_t1 JOIN err_t2 ON err_t1.id = err_t2.id;"
            )
            if "55P03:" not in err:
                raise AssertionError(f"Expected 55P03 lock_not_available on iter {i}, got:\n{err}")
            if "reference leak" in err or "WARNING:" in err:
                raise AssertionError(
                    f"Relcache/catcache reference leak or warning on iter {i}:\n{err}"
                )
            if i == 15:
                rss_warmup = victim.rss_kb()

        rss_end = victim.rss_kb()
        drift_kb = rss_end - rss_warmup
        if drift_kb > 8 * 1024:
            raise AssertionError(
                f"Excessive RSS growth ({drift_kb} KB) across {iters} planner ereport(ERROR) unwinds"
            )

        locker.send_and_sync("ROLLBACK;")
        victim.send_and_sync("SET lock_timeout = '30s';")
        recovered = victim.query_scalar(
            "SELECT count(*) FROM err_t1 JOIN err_t2 ON err_t1.id = err_t2.id;"
        )
        if recovered != "5000":
            raise AssertionError(f"Victim session failed after lock release: {recovered}")
        print(
            f"PASS [Issues 3,4]: {iters} planning-time ereport(ERROR) unwinds with zero "
            f"relcache/catcache leaks (RSS drift={drift_kb} KB)",
            flush=True,
        )
    finally:
        try:
            locker.send_and_sync("ROLLBACK;")
        except Exception:
            pass
        locker.close()
        victim.close()


def test_spilled_segment_reload_cancel_safety() -> None:
    """Bugs 1 & 3: Cancel / LIMIT during spilled segment reload must not SIGSEGV or raise XX000."""
    sess = PersistentPsqlSession()
    try:
        _, setup_err = sess.send_and_sync(
            "\\set VERBOSITY verbose\n"
            + lib_sql()
            + "SET client_min_messages = warning;\n"
            + "SET pg_yaap.enabled = on;\n"
            + "SET pg_yaap.parallel_max_workers = 4;\n"
            + "SET pg_yaap.memory_limit = '24MB';"
        )
        if "ERROR:" in setup_err:
            raise AssertionError(f"Setup failed in spill cancel test:\n{setup_err}")

        # 1. Early LIMIT shutdown under tight memory (triggers shutdown_requested).
        limit_queries = {
            "spilled_hash_agg_limit": (
                "SELECT k, count(*), sum(v), min(payload) "
                "FROM spill_t GROUP BY k LIMIT 5;"
            ),
            "spilled_perfect_hash_agg_limit": (
                "SELECT k_small, count(*), sum(v) "
                "FROM spill_t GROUP BY k_small LIMIT 5;"
            ),
            "spilled_delim_cte_limit": (
                "WITH c AS MATERIALIZED (SELECT id, k, payload FROM spill_t WHERE id <= 6000) "
                "SELECT a.id, length(b.payload) "
                "FROM c a JOIN c b ON a.id = b.id LIMIT 5;"
            ),
            "spilled_hash_join_limit": (
                "SELECT a.id, length(b.payload) "
                "FROM spill_t a JOIN spill_t b ON a.id = b.id LIMIT 5;"
            ),
        }
        for name, q in limit_queries.items():
            out, err = sess.send_and_sync(q)
            if "ERROR:" in err or "FATAL:" in err or "PANIC:" in err:
                raise AssertionError(f"Unexpected error on {name}:\n{err}")
            rows = [line for line in out.splitlines() if line]
            if len(rows) != 5:
                raise AssertionError(f"{name} expected 5 rows, got {len(rows)}:\n{out}")

        # 2. Repeated statement_timeout cancellations during spilled reload/retire loops.
        cancel_queries = [
            (
                "spilled_hash_agg_cancel",
                "SELECT k, count(*), sum(v), min(payload) FROM spill_t GROUP BY k ORDER BY k;",
            ),
            (
                "spilled_perfect_hash_agg_cancel",
                "SELECT k_small, count(*), sum(v), min(payload) FROM spill_t GROUP BY k_small;",
            ),
            (
                "spilled_delim_cancel",
                "WITH c AS MATERIALIZED (SELECT id, k, payload FROM spill_t WHERE id <= 8000) "
                "SELECT count(*) FROM c a JOIN c b ON a.k = b.k;",
            ),
            (
                "spilled_hash_join_cancel",
                "SELECT count(*), sum(a.v + b.v) "
                "FROM spill_t a JOIN spill_t b ON a.k = b.k WHERE a.id <= 4000 AND b.id <= 4000;",
            ),
            (
                "spilled_cross_product_cancel",
                "SELECT count(*) FROM (SELECT id, payload FROM spill_t WHERE id <= 800) a "
                "CROSS JOIN (SELECT id, payload FROM spill_t WHERE id <= 800) b;",
            ),
        ]

        timeouts_seen = 0
        for name, q in cancel_queries:
            for i in range(6):
                _, err = sess.send_and_sync(
                    f"SET statement_timeout = '3ms'; {q}\nSET statement_timeout = '60s';"
                )
                if "XX000:" in err or "FATAL:" in err or "PANIC:" in err:
                    raise AssertionError(
                        f"Internal error/crash during {name} cancel iter {i}:\n{err}"
                    )
                if "57014:" in err:
                    timeouts_seen += 1
                elif "ERROR:" in err:
                    raise AssertionError(f"Unexpected error during {name} iter {i}:\n{err}")
                if "reference leak" in err:
                    raise AssertionError(f"Reference leak during {name} iter {i}:\n{err}")

        ok_val = sess.query_scalar("SELECT count(*) FROM spill_t;")
        if ok_val != "24000":
            raise AssertionError(f"Post-spill-cancel recovery failed: {ok_val}")
        print(
            f"PASS [Bugs 1,3 Spill Cancel]: LIMIT + {timeouts_seen} spilled cancellations "
            f"unwound cleanly with zero XX000/SIGSEGV",
            flush=True,
        )
    finally:
        sess.close()


def _has_unexpected_warning(err: str) -> bool:
    for line in err.splitlines():
        if (
            "WARNING:" in line
            and "LLVM deform JIT is unavailable" not in line
            and "pg_yaap.global_memory_limit is query-local" not in line
        ):
            return True
    return False


def test_scan_operator_pg_error_unwinding() -> None:
    """Bug 2: PG ereport(ERROR) / cancel inside SeqScan, IndexScan, IndexOnlyScan, BitmapHeapScan."""
    sess = PersistentPsqlSession()
    try:
        sess.send_and_sync(
            "\\set VERBOSITY verbose\n"
            + lib_sql()
            + "SET client_min_messages = warning;\n"
            + "SET pg_yaap.enabled = on;\n"
            + "SET pg_yaap.parallel_max_workers = 4;\n"
            + "SET pg_yaap.memory_limit = '64MB';"
        )

        # Exercise SERIALIZABLE visibility + predicate locking paths across scan types.
        scan_queries = [
            (
                "seq_scan",
                "SELECT count(*), sum(v) FROM scan_err_t WHERE grp >= 0;",
            ),
            (
                "index_scan",
                "SELECT count(*), sum(v) FROM scan_err_t WHERE id BETWEEN 1 AND 8000 AND length(payload) > 0;",
            ),
            (
                "index_only_scan",
                "SELECT count(*), sum(grp) FROM scan_err_t WHERE id BETWEEN 1 AND 8000;",
            ),
            (
                "bitmap_heap_scan",
                "SELECT count(*), sum(v) FROM scan_err_t WHERE grp IN (1, 3, 5, 7, 9) AND length(payload) > 0;",
            ),
        ]

        # 1. Verify SERIALIZABLE scans succeed cleanly with no buffer/pin leaks.
        for name, q in scan_queries:
            out, err = sess.send_and_sync(
                f"BEGIN ISOLATION LEVEL SERIALIZABLE; {q} COMMIT;"
            )
            if "ERROR:" in err or _has_unexpected_warning(err):
                raise AssertionError(f"SERIALIZABLE {name} failed:\n{err}")
            if not out.strip():
                raise AssertionError(f"SERIALIZABLE {name} returned empty output")

        # 2. Repeated statement_timeout interrupts during scan execution.
        heavy_scans = [
            (
                "seq_scan_cancel",
                "SELECT count(*) FROM scan_err_t a JOIN scan_err_t b ON a.grp = b.grp;",
            ),
            (
                "index_scan_cancel",
                "SELECT sum(length(payload)) FROM scan_err_t WHERE id BETWEEN 1 AND 12000;",
            ),
            (
                "bitmap_scan_cancel",
                "SELECT sum(v) FROM scan_err_t WHERE grp IN (0, 2, 4, 6, 8, 10, 12, 14) AND length(payload) > 0;",
            ),
        ]
        for name, q in heavy_scans:
            for i in range(6):
                _, err = sess.send_and_sync(
                    f"SET statement_timeout = '2ms'; {q}\nSET statement_timeout = '60s';"
                )
                if _has_unexpected_warning(err) or "XX000:" in err or "FATAL:" in err or "PANIC:" in err:
                    raise AssertionError(f"Scan cancel warning/crash in {name} iter {i}:\n{err}")
                if "ERROR:" in err and "57014:" not in err:
                    raise AssertionError(f"Unexpected error in {name} iter {i}:\n{err}")

        ok_val = sess.query_scalar("SELECT count(*) FROM scan_err_t;")
        if ok_val != "12000":
            raise AssertionError(f"Post-scan-cancel recovery failed: {ok_val}")
        print(
            "PASS [Bug 2 Scan Unwinding]: SeqScan/IndexScan/IndexOnlyScan/BitmapHeapScan "
            "clean under SERIALIZABLE & cancel",
            flush=True,
        )
    finally:
        sess.close()


def test_output_ring_tight_memory_and_error_release() -> None:
    """Bug 4: OutputRing tight-memory (slot_count <= workers) parity & slot release on worker error."""
    setup_on = (
        lib_sql()
        + "SET pg_yaap.enabled = on; "
        + "SET pg_yaap.parallel_max_workers = 6; "
        + "SET pg_yaap.memory_limit = '16MB'; "
    )
    setup_off = f"SET search_path TO {SCHEMA}, public; SET pg_yaap.enabled = off; "

    # 1. Exact parity under tight memory with 6 parallel workers emitting wide rows.
    wide_q = (
        "SELECT id, k, length(payload) "
        "FROM spill_t WHERE id <= 4000 ORDER BY id;"
    )
    expected = checked(setup_off + wide_q, timeout=60)
    actual = checked(setup_on + wide_q, timeout=60)
    if actual != expected:
        raise AssertionError("Tight-memory parallel OutputRing query result mismatch!")

    # 2. Repeated mid-stream worker exceptions & timeouts under tight OutputRing.
    sess = PersistentPsqlSession()
    try:
        _, setup_err = sess.send_and_sync(
            "\\set VERBOSITY verbose\n"
            + lib_sql()
            + "SET client_min_messages = warning;\n"
            + "SET pg_yaap.enabled = on;\n"
            + "SET pg_yaap.parallel_max_workers = 6;\n"
            + "SET pg_yaap.memory_limit = '16MB';"
        )
        if "ERROR:" in setup_err:
            raise AssertionError(f"Setup failed in OutputRing test:\n{setup_err}")
        err_q = "SELECT id, 1000000 / (id - 3500), payload FROM spill_t WHERE id <= 6000;"
        for i in range(15):
            _, err = sess.send_and_sync(err_q)
            if "22012:" not in err:
                raise AssertionError(
                    f"Expected 22012 in tight OutputRing iter {i}, got:\n{err}"
                )
            if _has_unexpected_warning(err) or "XX000:" in err:
                raise AssertionError(
                    f"Unexpected warning/internal error in tight OutputRing iter {i}:\n{err}"
                )

        # Immediately verify normal wide output completes with no leaked/starved ring slots.
        cnt = sess.query_scalar("SELECT count(*) FROM (SELECT id, payload FROM spill_t WHERE id <= 3000) s;")
        if cnt != "3000":
            raise AssertionError(f"Post-OutputRing-error recovery failed: {cnt}")
        print(
            "PASS [Bug 4 OutputRing]: tight-memory parallel parity & 15 mid-stream worker "
            "exceptions released leased slots cleanly",
            flush=True,
        )
    finally:
        sess.close()


def test_multi_epoch_recursive_error_and_cancel() -> None:
    """R1/R2/R5: Multi-epoch WITH RECURSIVE error ordering, epoch-drain barrier, and cancel."""
    sess = PersistentPsqlSession()
    try:
        _, setup_err = sess.send_and_sync(
            "\\set VERBOSITY verbose\n"
            + lib_sql()
            + "SET client_min_messages = warning;\n"
            + "SET pg_yaap.enabled = on;\n"
            + "SET pg_yaap.parallel_max_workers = 4;\n"
            + "SET pg_yaap.memory_limit = '64MB';"
        )
        if "ERROR:" in setup_err:
            raise AssertionError(f"Setup failed in multi-epoch test:\n{setup_err}")

        rec_err_q = (
            "WITH RECURSIVE r AS ("
            "  SELECT id, k, v, 1 AS depth FROM err_t1 WHERE id <= 200 "
            "  UNION ALL "
            "  SELECT e.id, e.k, (r.v + 1000000 / (r.depth - 8))::bigint, r.depth + 1 "
            "  FROM r JOIN err_t2 e ON e.id = r.id WHERE r.depth < 12"
            ") SELECT count(*), sum(v) FROM r;"
        )
        plan, plan_err = sess.send_and_sync("EXPLAIN (COSTS OFF) " + rec_err_q)
        if "YAAP optimizer" not in plan or "ERROR:" in plan_err:
            raise AssertionError(f"Recursive multi-epoch query did not plan with YAAP:\n{plan}\n{plan_err}")

        rss_warmup = 0
        for i in range(25):
            _, err = sess.send_and_sync(rec_err_q)
            if "22012:" not in err:
                raise AssertionError(f"Expected 22012 on multi-epoch iter {i}, got:\n{err}")
            if _has_unexpected_warning(err) or "XX000:" in err:
                raise AssertionError(f"Unexpected warning/internal error on multi-epoch iter {i}:\n{err}")
            if i == 5:
                rss_warmup = sess.rss_kb()

        # Interrupt multi-epoch execution across epoch transitions via statement_timeout.
        rec_heavy_q = (
            "WITH RECURSIVE r AS ("
            "  SELECT id, k, v, 1 AS depth FROM err_t1 WHERE id <= 1500 "
            "  UNION ALL "
            "  SELECT e.id, e.k, r.v + e.v, r.depth + 1 "
            "  FROM r JOIN err_t2 e ON e.k = r.k WHERE e.id <= 120 AND r.depth < 15"
            ") SELECT count(*), sum(v) FROM r;"
        )
        for i in range(10):
            _, err = sess.send_and_sync(
                f"SET statement_timeout = '3ms'; {rec_heavy_q}\nSET statement_timeout = '60s';"
            )
            if _has_unexpected_warning(err) or "XX000:" in err or "FATAL:" in err or "PANIC:" in err:
                raise AssertionError(f"Multi-epoch cancel crash/warning on iter {i}:\n{err}")
            if "ERROR:" in err and "57014:" not in err:
                raise AssertionError(f"Unexpected error on multi-epoch cancel iter {i}:\n{err}")

        rss_drift = sess.rss_kb() - rss_warmup
        if rss_drift > 16 * 1024:
            raise AssertionError(f"Excessive RSS drift ({rss_drift} KB) across multi-epoch errors/cancels")

        rec_ok_q = (
            "WITH RECURSIVE r AS ("
            "  SELECT id, v, 1 AS depth FROM err_t1 WHERE id <= 50 "
            "  UNION ALL "
            "  SELECT e.id, r.v + e.v, r.depth + 1 "
            "  FROM r JOIN err_t2 e ON e.id = r.id WHERE r.depth < 6"
            ") SELECT count(*), sum(v) FROM r;"
        )
        yaap_res = sess.query_scalar(rec_ok_q)
        sess.send_and_sync("SET pg_yaap.enabled = off;")
        pg_res = sess.query_scalar(rec_ok_q)
        if yaap_res != pg_res:
            raise AssertionError(f"Post-error multi-epoch result mismatch: yaap={yaap_res} vs pg={pg_res}")
        print(
            f"PASS [R1/R2/R5 Multi-Epoch]: 25 mid-epoch worker errors + 10 epoch-transition cancels "
            f"recovered cleanly (RSS drift={rss_drift} KB)",
            flush=True,
        )
    finally:
        sess.close()


def test_materialize_multi_consumer_zero_row_gate() -> None:
    """R7: Multi-consumer MATERIALIZED CTE under tight memory where one consumer short-circuits."""
    setup_on = (
        lib_sql()
        + "SET client_min_messages = warning; "
        + "SET pg_yaap.enabled = on; "
        + "SET pg_yaap.parallel_max_workers = 4; "
        + "SET pg_yaap.memory_limit = '24MB'; "
    )
    setup_off = f"SET search_path TO {SCHEMA}, public; SET pg_yaap.enabled = off; "

    cte_q = (
        "WITH mat AS MATERIALIZED ("
        "  SELECT id, k, k_small, v, payload FROM spill_t WHERE id <= 16000"
        ") "
        "SELECT tag, cnt, total FROM ("
        "  SELECT 1 AS tag, count(*) AS cnt, COALESCE(sum(mat.v), 0)::bigint AS total "
        "  FROM mat JOIN (SELECT k FROM err_t2 WHERE id < 0) empty_build ON mat.k = empty_build.k "
        "  UNION ALL "
        "  SELECT 2 AS tag, count(*) AS cnt, COALESCE(sum(v), 0)::bigint AS total "
        "  FROM mat "
        "  UNION ALL "
        "  SELECT 3 AS tag, count(*) AS cnt, COALESCE(sum(length(payload)), 0)::bigint AS total "
        "  FROM mat WHERE k_small < 8"
        ") u ORDER BY tag;"
    )

    plan = checked(setup_on + "EXPLAIN (COSTS OFF) " + cte_q)
    if "YAAP optimizer" not in plan:
        raise AssertionError(f"Multi-consumer MATERIALIZED CTE query did not plan with YAAP:\n{plan}")
    expected = checked(setup_off + cte_q)

    sess = PersistentPsqlSession()
    try:
        sess.send_and_sync("\\set VERBOSITY verbose\n" + setup_on)
        for i in range(6):
            out, err = sess.send_and_sync(cte_q)
            if "ERROR:" in err or _has_unexpected_warning(err):
                raise AssertionError(
                    f"Multi-consumer Materialize zero-row-gate failed/warned on iter {i}:\n{err}"
                )
            if out.strip() != expected.strip():
                raise AssertionError(
                    f"Multi-consumer Materialize mismatch on iter {i}!\nExpected:\n{expected}\nActual:\n{out}"
                )
        print(
            "PASS [R7 Materialize Short-Circuit]: 3-consumer spilled CTE with zero-row-gated "
            "branch retired cleanly with exact parity",
            flush=True,
        )
    finally:
        sess.close()


def test_parallel_coordination_and_subxact_recovery() -> None:
    """Parallel execution & coordination audit fixes:
      1. Recursive CTE cursor + SAVEPOINT / ROLLBACK TO SAVEPOINT (TopMemoryContext dsa_area).
      2. Multi-segment DSA (>4 MiB) worker exception inside PL/pgSQL EXCEPTION subtransaction
         with active trace export failure on PG_CATCH (preserves SQLSTATE & caller mcxt).
      3. Global memory budget (pg_yaap.global_memory_limit) parallel worker attach & zero-drift
         release across repeated parallel worker exceptions.
      4. Zero-launched-bgworker fallback (max_parallel_workers=0 with parallel_max_workers=4)
         exiting ParallelMode cleanly before single-process leader execution.
    """
    sess = PersistentPsqlSession()
    try:
        _, setup_err = sess.send_and_sync(
            "\\set VERBOSITY verbose\n"
            + lib_sql()
            + "SET client_min_messages = warning;\n"
            + "SET pg_yaap.enabled = on;\n"
            + "SET pg_yaap.parallel_max_workers = 4;\n"
            + "SET pg_yaap.memory_limit = '64MB';"
        )
        if "ERROR:" in setup_err:
            raise AssertionError(f"Setup failed in parallel coordination test:\n{setup_err}")

        # 1. Recursive CTE inside DECLARE CURSOR + SAVEPOINT + FETCH ALL + ROLLBACK TO SAVEPOINT
        #    and failing recursive CTE inside SAVEPOINT across 12 iterations.
        rec_cursor_sql = (
            "BEGIN;\n"
            "DECLARE rec_cur CURSOR FOR "
            "  WITH RECURSIVE r AS ("
            "    SELECT id, v, 1 AS depth FROM err_t1 WHERE id <= 40 "
            "    UNION ALL "
            "    SELECT e.id, r.v + e.v, r.depth + 1 "
            "    FROM r JOIN err_t2 e ON e.id = r.id WHERE r.depth < 5"
            "  ) SELECT count(*), sum(v) FROM r;\n"
            "SAVEPOINT sp_rec;\n"
            "FETCH ALL FROM rec_cur;\n"
            "ROLLBACK TO SAVEPOINT sp_rec;\n"
            "CLOSE rec_cur;\n"
            "COMMIT;"
        )
        rec_fail_subxact_sql = (
            "BEGIN;\n"
            "SAVEPOINT sp_fail;\n"
            "WITH RECURSIVE r AS ("
            "  SELECT id, v, 1 AS depth FROM err_t1 WHERE id <= 80 "
            "  UNION ALL "
            "  SELECT e.id, (r.v + 1000000 / (r.depth - 4))::bigint, r.depth + 1 "
            "  FROM r JOIN err_t2 e ON e.id = r.id WHERE r.depth < 7"
            ") SELECT count(*), sum(v) FROM r;\n"
            "ROLLBACK TO SAVEPOINT sp_fail;\n"
            "SELECT count(*) FROM err_t1 WHERE id <= 10;\n"
            "COMMIT;"
        )
        for i in range(12):
            out, err = sess.send_and_sync(rec_cursor_sql)
            if "ERROR:" in err or _has_unexpected_warning(err):
                raise AssertionError(f"Recursive cursor SAVEPOINT failed on iter {i}:\n{err}")
            if "200|65600" not in out:
                raise AssertionError(f"Unexpected recursive cursor output on iter {i}:\n{out}")

            out2, err2 = sess.send_and_sync(rec_fail_subxact_sql)
            if "22012:" not in err2 or "XX000:" in err2 or _has_unexpected_warning(err2):
                raise AssertionError(
                    f"Recursive failing subtransaction unexpected stderr on iter {i}:\n{err2}"
                )
            if out2.strip().splitlines()[-1] != "10":
                raise AssertionError(
                    f"Post-ROLLBACK TO SAVEPOINT query failed on iter {i}:\n{out2}"
                )

        # 2. Multi-segment DSA (>4 MiB) worker exception inside PL/pgSQL EXCEPTION block
        #    while trace_mode='basic' attempts export to a non-existent directory on PG_CATCH
        #    and debug_path=on + client_min_messages=debug1 exercises DestroyRuntimeDsm DEBUG1
        #    logging & spill cleanup during error teardown.
        plpgsql_subxact = f"""
        CREATE OR REPLACE FUNCTION {SCHEMA}.catch_parallel_multi_seg_err(iters int)
        RETURNS int LANGUAGE plpgsql AS $$
        DECLARE
            caught int := 0;
            v_cnt bigint;
        BEGIN
            FOR i IN 1..iters LOOP
                BEGIN
                    SELECT sum(a.v / (b.id - 23999)) + sum(length(a.payload) + length(b.payload))
                    INTO v_cnt
                    FROM {SCHEMA}.spill_t a
                    JOIN {SCHEMA}.spill_t b ON a.id = b.id;
                EXCEPTION WHEN division_by_zero THEN
                    caught := caught + 1;
                END;
            END LOOP;
            RETURN caught;
        END;
        $$;
        """
        sess.send_and_sync(plpgsql_subxact)
        sess.send_and_sync(
            "SET pg_yaap.trace_mode = 'basic';\n"
            "SET pg_yaap.trace_output_dir = '/nonexistent_yaap_trace_dir_for_catch_test';\n"
            "SET pg_yaap.debug_path = on;\n"
            "SET client_min_messages = debug1;"
        )
        out_pl, err_pl = sess.send_and_sync(
            f"SELECT {SCHEMA}.catch_parallel_multi_seg_err(10);"
        )
        sess.send_and_sync(
            "RESET pg_yaap.trace_mode; RESET pg_yaap.trace_output_dir; "
            "RESET pg_yaap.debug_path; SET client_min_messages = warning;"
        )
        if "ERROR:" in err_pl or "FATAL:" in err_pl or "PANIC:" in err_pl:
            raise AssertionError(f"PL/pgSQL subtransaction catch with trace/debug_path failed:\n{err_pl}")
        if "pg_yaap memory resident=" not in err_pl:
            raise AssertionError(
                f"Expected DestroyRuntimeDsm DEBUG1 memory summary during error teardown:\n{err_pl[:1000]}"
            )
        if out_pl.strip() != "10":
            raise AssertionError(f"Expected 10 caught division_by_zero exceptions, got: {out_pl}")

        # Verify no captured ErrorData child contexts leaked under TopMemoryContext
        # across the 10 subtransaction PG_CATCH cycles.
        leaked_edata_ctx = sess.query_scalar(
            "SELECT count(*) FROM pg_backend_memory_contexts "
            "WHERE name = 'pg_yaap captured ErrorData';"
        )
        if leaked_edata_ctx != "0":
            raise AssertionError(
                f"Expected 0 residual 'pg_yaap captured ErrorData' contexts, found {leaked_edata_ctx}"
            )

        # 2b. Non-recursive cursor declared inside SAVEPOINT and rolled back without FETCH
        #     (exercises AtSubAbort_Portals -> MemoryContextResetCallback -> pg_yaap_delete_plan
        #     -> noexcept DestroyRuntimeDsm) with debug_path=on and global_memory_limit set.
        sess.send_and_sync(
            "SET pg_yaap.global_memory_limit = '64MB';\n"
            "SET pg_yaap.debug_path = on;"
        )
        subxact_unfetched_cursor_sql = (
            "BEGIN;\n"
            "SAVEPOINT sp_cur;\n"
            "DECLARE unfetched_cur CURSOR FOR "
            "  SELECT a.k, sum(a.v + b.v) FROM err_t1 a JOIN err_t2 b ON a.id = b.id GROUP BY a.k;\n"
            "ROLLBACK TO SAVEPOINT sp_cur;\n"
            "SAVEPOINT sp_cur_fail;\n"
            "DECLARE failing_cur CURSOR FOR "
            "  SELECT sum(a.v / (b.id - 2500)) FROM err_t1 a JOIN err_t2 b ON a.id = b.id;\n"
            "FETCH ALL FROM failing_cur;\n"
            "ROLLBACK TO SAVEPOINT sp_cur_fail;\n"
            "SELECT count(*) FROM err_t1 WHERE id <= 15;\n"
            "COMMIT;"
        )
        local_fallback_warnings = 0
        for i in range(8):
            out_uc, err_uc = sess.send_and_sync(subxact_unfetched_cursor_sql)
            local_fallback_warnings += err_uc.count("pg_yaap.global_memory_limit is query-local")
            if "22012:" not in err_uc or "XX000:" in err_uc or _has_unexpected_warning(err_uc):
                raise AssertionError(
                    f"Subxact cursor rollback/fail iter {i} unexpected stderr:\n{err_uc}"
                )
            if out_uc.strip().splitlines()[-1] != "15":
                raise AssertionError(
                    f"Post-subxact cursor rollback query failed on iter {i}:\n{out_uc}"
                )
        sess.send_and_sync("RESET pg_yaap.debug_path; RESET pg_yaap.global_memory_limit;")

        # 3. Global memory budget enforcement & zero-drift release across parallel worker errors.
        sess.send_and_sync(
            "SET pg_yaap.global_memory_limit = '64MB';\n"
            "SET pg_yaap.memory_limit = '64MB';\n"
            "SET pg_yaap.parallel_max_workers = 4;"
        )
        for i in range(12):
            _, g_err = sess.send_and_sync(
                "SELECT sum(a.v / (b.id - 23500)) + sum(length(a.payload)) "
                "FROM spill_t a JOIN spill_t b ON a.id = b.id;"
            )
            local_fallback_warnings += g_err.count("pg_yaap.global_memory_limit is query-local")
            if "22012:" not in g_err or "XX000:" in g_err or _has_unexpected_warning(g_err):
                raise AssertionError(f"Global budget worker error iter {i} failed:\n{g_err}")
        if local_fallback_warnings > 1:
            raise AssertionError(
                f"Expected at most 1 query-local global_memory_limit warning per session "
                f"(never repeated by parallel workers), got {local_fallback_warnings}"
            )

        g_ok = sess.query_scalar(
            "SELECT count(*) FROM (SELECT k, sum(v), min(payload) FROM spill_t GROUP BY k) s;"
        )
        if g_ok != "6000":
            raise AssertionError(f"Global memory budget drifted or failed after worker errors: {g_ok}")
        sess.send_and_sync("RESET pg_yaap.global_memory_limit;")

        # 4. Zero-bgworker fallback (max_parallel_workers = 0 while parallel_max_workers = 4)
        #    must exit ParallelMode cleanly so SPI + subsequent DML in the same transaction succeed.
        try:
            sess.send_and_sync("SET max_parallel_workers = 0;")
            zero_bg_sql = f"""
            DO $$
            DECLARE
                v_sum bigint;
            BEGIN
                CREATE TEMP TABLE IF NOT EXISTS yaap_zero_bg_sink(v bigint) ON COMMIT DROP;
                SELECT sum(a.v + b.v) INTO v_sum
                FROM {SCHEMA}.err_t1 a JOIN {SCHEMA}.err_t2 b ON a.id = b.id;
                IF v_sum IS NULL OR v_sum <= 0 THEN
                    RAISE EXCEPTION 'unexpected sum %', v_sum;
                END IF;
                INSERT INTO yaap_zero_bg_sink VALUES (v_sum);
            END;
            $$;
            """
            _, zb_err = sess.send_and_sync("BEGIN;\n" + zero_bg_sql + "\nCOMMIT;")
            if "ERROR:" in zb_err or _has_unexpected_warning(zb_err):
                raise AssertionError(f"Zero-bgworker fallback left ParallelMode active or failed:\n{zb_err}")
            exp_zb, exp_err = sess.send_and_sync(
                "EXPLAIN ANALYZE SELECT sum(a.v + b.v) FROM err_t1 a JOIN err_t2 b ON a.id = b.id;"
            )
            if "ERROR:" in exp_err or "Workers: 1 (bgworkers=0, leader=on)" not in exp_zb:
                raise AssertionError(
                    f"Expected zero-bgworker leader fallback in EXPLAIN ANALYZE, got:\n{exp_zb}\n{exp_err}"
                )
        finally:
            sess.send_and_sync("RESET max_parallel_workers;")

        print(
            "PASS [Parallel Coordination]: recursive cursor/SAVEPOINT, PL/pgSQL multi-seg DSA "
            "catch + trace error, global budget release, and 0-bgworker ParallelMode exit",
            flush=True,
        )
    finally:
        sess.close()


def test_segmented_agg_temp_file_limit_and_string_join_cleanup() -> None:
    """F-01/F-04/F-05/F-07 regression: temp_file_limit PG ereport(ERROR) during
    segmented HashAggregate spill under LWLock must unwind without asserting
    InterruptHoldoffCount > 0 or wedging interrupts, and string-key flat
    HashJoin combine must eagerly free local flat TDCs with exact parity."""
    setup_on = (
        lib_sql()
        + "SET client_min_messages = warning; "
        + "SET pg_yaap.enabled = on; "
        + "SET pg_yaap.parallel_max_workers = 4; "
    )
    setup_off = f"SET search_path TO {SCHEMA}, public; SET pg_yaap.enabled = off; "

    # 1. Segmented HashAggregate forced to spill into temp_file_limit error.
    spill_agg_q = (
        "SELECT a.id, b.id AS bid, a.payload || b.payload AS bigp, count(*), sum(a.v + b.v) "
        "FROM spill_t a CROSS JOIN (SELECT id, v, payload FROM spill_t WHERE id <= 6) b "
        "GROUP BY a.id, b.id, a.payload || b.payload ORDER BY a.id, bid LIMIT 10;"
    )
    plan = checked(setup_on + "SET pg_yaap.memory_limit = '16MB'; EXPLAIN (COSTS OFF) " + spill_agg_q)
    if "YAAP optimizer" not in plan:
        raise AssertionError(f"Spill agg query did not plan with YAAP:\n{plan}")

    sess = PersistentPsqlSession()
    try:
        sess.send_and_sync("\\set VERBOSITY verbose\n" + setup_on)
        sess.send_and_sync("SET pg_yaap.memory_limit = '16MB';")
        saw_temp_limit = False
        for i in range(6):
            _, err = sess.send_and_sync(
                f"SET temp_file_limit = '64kB'; {spill_agg_q}\nSET temp_file_limit = -1;"
            )
            if "53400:" in err:
                saw_temp_limit = True
            elif "53200:" in err:
                # Tight memory_limit may also report OOM before spilling; both test
                # PG/C++ error unwinding under AhtLwLockGuard.
                pass
            elif "ERROR:" in err:
                raise AssertionError(
                    f"Unexpected error on temp_file_limit segmented agg iter {i}:\n{err}"
                )
            if "reference leak" in err:
                raise AssertionError(f"Reference leak on temp_file_limit iter {i}:\n{err}")
        if not saw_temp_limit:
            raise AssertionError(
                "Expected at least one 53400 (temp_file_limit exceeded) error during segmented agg spill"
            )

        # Verify backend interrupts (statement_timeout -> 57014) still work cleanly
        # after repeated temp_file_limit unwinds (proves InterruptHoldoffCount == 0).
        sess.send_and_sync("SET pg_yaap.memory_limit = '64MB';")
        heavy_q = (
            "SELECT a.k, sum(a.v + b.v + c.v) "
            "FROM err_t1 a JOIN err_t2 b ON a.k = b.k JOIN err_t2 c ON b.k = c.k "
            "GROUP BY a.k ORDER BY a.k;"
        )
        _, err = sess.send_and_sync(
            f"SET statement_timeout = '5ms'; {heavy_q}\nSET statement_timeout = '60s';"
        )
        if "57014:" not in err:
            raise AssertionError(
                f"Expected statement_timeout (57014) after temp_file_limit recovery, got:\n{err}"
            )

        # 2. String-key flat single-partition HashJoin parity + eager local TDC cleanup.
        str_join_q = (
            "SELECT count(*), sum(a.v + b.v) "
            "FROM (SELECT id, payload || '_' || (id % 500)::text AS sk, v FROM spill_t WHERE id <= 6000) a "
            "JOIN (SELECT id, payload || '_' || (id % 500)::text AS sk, v FROM spill_t WHERE id <= 4000) b "
            "ON a.sk = b.sk;"
        )
        str_plan = checked(setup_on + "SET pg_yaap.memory_limit = '64MB'; EXPLAIN (COSTS OFF) " + str_join_q)
        if "YAAP optimizer" not in str_plan:
            raise AssertionError(f"String-key HashJoin query did not plan with YAAP:\n{str_plan}")
        expected_str = checked(setup_off + str_join_q).strip()
        for workers in (0, 4):
            sess.send_and_sync(f"SET pg_yaap.parallel_max_workers = {workers};")
            out, err = sess.send_and_sync(str_join_q)
            if "ERROR:" in err or _has_unexpected_warning(err):
                raise AssertionError(f"String-key HashJoin failed (workers={workers}):\n{err}")
            if out.strip() != expected_str:
                raise AssertionError(
                    f"String-key HashJoin mismatch (workers={workers}): "
                    f"expected={expected_str!r}, actual={out.strip()!r}"
                )
        print(
            "PASS [R8 LWLock/temp_file_limit & String-Key Join]: temp_file_limit unwind + "
            "post-error interrupts + string-key flat HashJoin parity verified",
            flush=True,
        )
    finally:
        sess.close()


def main() -> None:
    if not LIBRARY.exists():
        raise SystemExit(f"Missing library: {LIBRARY}")

    checked(
        f"""
        DROP SCHEMA IF EXISTS {SCHEMA} CASCADE;
        CREATE SCHEMA {SCHEMA};
        CREATE TABLE {SCHEMA}.toast_big (
            id int NOT NULL,
            grp int NOT NULL,
            payload text NOT NULL
        );
        ALTER TABLE {SCHEMA}.toast_big ALTER COLUMN payload SET STORAGE EXTERNAL;
        INSERT INTO {SCHEMA}.toast_big VALUES
            (1, 10, repeat('a', 20 * 1024 * 1024)),
            (2, 10, repeat('b', 1024)),
            (3, 20, 'short_inline'),
            (4, 20, repeat('c', 65536));
        CREATE TABLE {SCHEMA}.toast_probe AS SELECT id, grp FROM {SCHEMA}.toast_big;
        CREATE TABLE {SCHEMA}.toast_multi_page (
            id int NOT NULL,
            grp int NOT NULL,
            payload text NOT NULL
        );
        ALTER TABLE {SCHEMA}.toast_multi_page ALTER COLUMN payload SET STORAGE EXTERNAL;
        INSERT INTO {SCHEMA}.toast_multi_page
        SELECT g, g % 2, repeat(chr(96 + g), 20 * 1024 * 1024)
        FROM generate_series(1, 6) g;
        ANALYZE {SCHEMA}.toast_big;
        ANALYZE {SCHEMA}.toast_probe;
        ANALYZE {SCHEMA}.toast_multi_page;

        CREATE TABLE {SCHEMA}.err_t1 AS
        SELECT i::int AS id, (i % 50)::int AS k, (i * 10)::bigint AS v
        FROM generate_series(1, 10000) g(i);
        CREATE TABLE {SCHEMA}.err_t2 AS
        SELECT i::int AS id, (i % 50)::int AS k, (i * 3)::bigint AS v
        FROM generate_series(1, 5000) g(i);
        ANALYZE {SCHEMA}.err_t1;
        ANALYZE {SCHEMA}.err_t2;

        CREATE TABLE {SCHEMA}.spill_t AS
        SELECT i::int AS id,
               (i % 6000)::int AS k,
               (i % 16)::int AS k_small,
               (i * 7)::bigint AS v,
               repeat(chr(97 + (i % 26)), 256) AS payload
        FROM generate_series(1, 24000) g(i);
        ANALYZE {SCHEMA}.spill_t;

        CREATE TABLE {SCHEMA}.scan_err_t AS
        SELECT i::int AS id,
               (i % 32)::int AS grp,
               (i * 5)::bigint AS v,
               repeat(chr(65 + (i % 26)), 128) AS payload
        FROM generate_series(1, 12000) g(i);
        CREATE INDEX scan_err_t_id_grp_idx ON {SCHEMA}.scan_err_t (id, grp);
        CREATE INDEX scan_err_t_grp_idx ON {SCHEMA}.scan_err_t (grp);
        VACUUM ANALYZE {SCHEMA}.scan_err_t;
        """
    )
    try:
        test_large_toast_varlena_gather()
        test_runtime_exception_bridge_and_memory()
        test_statement_cancel_unwinding()
        test_planner_pg_error_raii_unwinding()
        test_spilled_segment_reload_cancel_safety()
        test_scan_operator_pg_error_unwinding()
        test_output_ring_tight_memory_and_error_release()
        test_multi_epoch_recursive_error_and_cancel()
        test_materialize_multi_consumer_zero_row_gate()
        test_parallel_coordination_and_subxact_recovery()
        test_segmented_agg_temp_file_limit_and_string_join_cleanup()
        print("ALL C++/PG MEMORY & EXCEPTION-SAFETY REGRESSION TESTS PASSED!", flush=True)
    finally:
        run_psql(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE;", on_error_stop=False)


if __name__ == "__main__":
    main()
