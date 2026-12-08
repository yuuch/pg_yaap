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
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(f"{sql}\nSELECT '{sentinel}';\n")
        self.proc.stdin.flush()
        out_lines = []
        while True:
            line = self.proc.stdout.readline()
            if line == "":
                err = self.drain_stderr()
                raise AssertionError(
                    f"Backend PID {self.backend_pid} died unexpectedly!\nstderr:\n{err}"
                )
            stripped = line.rstrip("\n")
            if stripped == sentinel:
                break
            out_lines.append(stripped)
        time.sleep(0.002)
        err = self.drain_stderr()
        return "\n".join(out_lines), err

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

        for leader_part in ("on", "off"):
            sess.send_and_sync(f"SET pg_yaap.leader_participation = {leader_part};")
            rss_after_warmup = 0
            total_iters = 80
            for i in range(total_iters):
                q = q_agg_err if (i % 2 == 0) else q_join_err
                _, err = sess.send_and_sync(q)
                if "22012:" not in err:
                    raise AssertionError(
                        f"Expected SQLSTATE 22012 on iter {i} (leader_participation={leader_part}), got:\n{err}"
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
                    f"(leader_participation={leader_part})"
                )
            # Confirm backend and YAAP remain healthy immediately after 80 exceptions.
            ok_val = sess.query_scalar("SELECT sum(id) FROM err_t1;")
            if ok_val != "50005000":
                raise AssertionError(f"Post-error recovery query returned wrong sum: {ok_val}")
            print(
                f"PASS [Issues 2,5,6,7]: {total_iters} runtime C++ exceptions "
                f"(leader_participation={leader_part}, RSS drift={drift_kb} KB)",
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
            _, err = sess.send_and_sync(f"SET statement_timeout = '5ms'; {heavy_q}")
            sess.send_and_sync("SET statement_timeout = '60s';")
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
        """
    )
    try:
        test_large_toast_varlena_gather()
        test_runtime_exception_bridge_and_memory()
        test_statement_cancel_unwinding()
        test_planner_pg_error_raii_unwinding()
        print("ALL C++/PG MEMORY & EXCEPTION-SAFETY REGRESSION TESTS PASSED!", flush=True)
    finally:
        run_psql(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE;", on_error_stop=False)


if __name__ == "__main__":
    main()
