#!/usr/bin/env python3
"""Vanilla SQLsmith Mixed-Workload Differential Fuzzer for pg_yaap.

Streams mixed SQL statements (SELECT, WITH, SELECT ... FOR UPDATE, INSERT,
UPSERT, UPDATE ... RETURNING, DELETE ... RETURNING, MERGE, TABLESAMPLE, etc.)
from upstream `sqlsmith --dry-run` (or a `--sql-file` replay input) and runs
every statement inside a rolled-back transaction against both native PostgreSQL
(`pg_yaap.enabled = off`) and `pg_yaap` (`pg_yaap.enabled = on`).

Key capabilities:
- Zero YAAP-only filtering: tests YAAP execution, optimizer admission, and
  PostgreSQL fallback / hook safety together in realistic mixed workloads.
- False-positive suppression: PG self-consistency re-check for non-determinism,
  unordered-LIMIT rules, GUC-introspection guards, and generous timeout re-check
  while NEVER suppressing crashes or `XX000` internal errors.
- Automatic crash recovery: captures gdb backtraces from core dumps + PG logs,
  restarts the disposable cluster on the same data directory, and keeps fuzzing.
- Failure deduplication (by crash/error/EXPLAIN fingerprint) and automatic
  structural SQL minimization.
"""

from __future__ import annotations

import argparse
import dataclasses
import decimal
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Callable, IO, Iterator, Optional, Sequence

from .common import (
    DisposablePGCluster,
    FIELD_SEP,
    NULL_SENTINEL,
    ROW_SEP,
    _extract_sqlstate,
    _looks_like_crash,
    default_repo_root,
    discover_pg_bin,
    discover_yaap_lib,
    git_commit_sha,
    has_yaap_engine_error_marker,
    write_json_report,
    yaap_explain_has_uncorrelated_subquery_join,
    yaap_explain_root_is_empty,
)
from .corpus.deterministic_corpus import CORPUS_SCHEMA_SQL
from .minimize_sql import ALL_OPTIMIZER_PASSES

try:
    import psycopg2
    import psycopg2.extensions

    HAS_PSYCOPG2 = True
except ImportError:
    psycopg2 = None  # type: ignore[assignment]
    HAS_PSYCOPG2 = False

try:
    import pglast
    from pglast.stream import RawStream
    import sqlreduce as _sqlreduce_mod

    HAS_SQLREDUCE = True
except ImportError:
    pglast = None  # type: ignore[assignment]
    RawStream = None  # type: ignore[assignment]
    _sqlreduce_mod = None  # type: ignore[assignment]
    HAS_SQLREDUCE = False


# OIDs from PostgreSQL catalog/pg_type_d.h
NUMERICOID = 1700
NUMRANGEOID = 3906
NUMMULTIRANGEOID = 4532
FLOAT4OID = 700
FLOAT8OID = 701

MAX_COMPARE_ROWS = 50000
FUZZ_DB_USER = "yaap_fuzz"

# Additional constraints, indexes, and dedicated non-superuser role so vanilla
# SQLsmith generates UPSERTs, MERGEs, and indexed OLTP lookups while lacking
# dangerous superuser-only admin/backup functions.
SQLSMITH_EXTRA_SCHEMA_SQL = r"""
ALTER TABLE rq.one_t ADD CONSTRAINT rq_one_t_pk PRIMARY KEY (id);
ALTER TABLE rq.chunk_2047 ADD CONSTRAINT rq_chunk_2047_pk PRIMARY KEY (id);
ALTER TABLE rq.chunk_2048 ADD CONSTRAINT rq_chunk_2048_pk PRIMARY KEY (id);
ALTER TABLE rq.chunk_2049 ADD CONSTRAINT rq_chunk_2049_pk PRIMARY KEY (id);
ALTER TABLE rq.chunk_4097 ADD CONSTRAINT rq_chunk_4097_pk PRIMARY KEY (id);
ALTER TABLE rq.type_extremes ADD CONSTRAINT rq_type_extremes_pk PRIMARY KEY (id);
ALTER TABLE rq.toast_hot ADD CONSTRAINT rq_toast_hot_pk PRIMARY KEY (id);
ALTER TABLE rq.wide_t ADD CONSTRAINT rq_wide_t_pk PRIMARY KEY (c01);
ALTER TABLE rq.wide_numeric_t ADD CONSTRAINT rq_wide_numeric_pk PRIMARY KEY (id);
ALTER TABLE rq.region ADD CONSTRAINT rq_region_pk PRIMARY KEY (r_regionkey);
ALTER TABLE rq.nation ADD CONSTRAINT rq_nation_pk PRIMARY KEY (n_nationkey);
ALTER TABLE rq.supplier ADD CONSTRAINT rq_supplier_pk PRIMARY KEY (s_suppkey);
ALTER TABLE rq.customer ADD CONSTRAINT rq_customer_pk PRIMARY KEY (c_custkey);
ALTER TABLE rq.part ADD CONSTRAINT rq_part_pk PRIMARY KEY (p_partkey);
ALTER TABLE rq.orders ADD CONSTRAINT rq_orders_pk PRIMARY KEY (o_orderkey);
ALTER TABLE rq.lineitem ADD CONSTRAINT rq_lineitem_pk PRIMARY KEY (l_orderkey, l_linenumber);
ALTER TABLE rq.fanout_src ADD CONSTRAINT rq_fanout_src_pk PRIMARY KEY (id);
ALTER TABLE rq.fanout_j1 ADD CONSTRAINT rq_fanout_j1_pk PRIMARY KEY (k1);
ALTER TABLE rq.fanout_j3 ADD CONSTRAINT rq_fanout_j3_pk PRIMARY KEY (k3);

CREATE INDEX rq_chunk_2048_grp_idx ON rq.chunk_2048 (grp);
CREATE INDEX rq_chunk_4097_grp_idx ON rq.chunk_4097 (grp);
CREATE INDEX rq_orders_custkey_idx ON rq.orders (o_custkey);
CREATE INDEX rq_lineitem_partkey_idx ON rq.lineitem (l_partkey);
CREATE INDEX rq_lineitem_suppkey_idx ON rq.lineitem (l_suppkey);
ALTER TABLE rq.type_matrix ADD CONSTRAINT rq_type_matrix_pk PRIMARY KEY (id);
ALTER TABLE rq.collation_matrix ADD CONSTRAINT rq_collation_matrix_pk PRIMARY KEY (id);
ALTER TABLE rq.collation_nondet_t ADD CONSTRAINT rq_collation_nondet_pk PRIMARY KEY (id);

DO $$
BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'yaap_fuzz') THEN
    CREATE ROLE yaap_fuzz LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE;
  END IF;
  EXECUTE format('REVOKE TEMP ON DATABASE %I FROM PUBLIC', current_database());
  EXECUTE format('REVOKE TEMP ON DATABASE %I FROM yaap_fuzz', current_database());
END $$;
GRANT USAGE ON SCHEMA rq TO yaap_fuzz;
GRANT USAGE ON TYPE rq.order_stage_enum, rq.pos_amount_dom TO yaap_fuzz;
GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA rq TO yaap_fuzz;
GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA rq TO yaap_fuzz;

ANALYZE;
"""

STATUS_PASS = "PASS"
STATUS_PASS_LARGE_TRUNCATED = "PASS_LARGE_TRUNCATED"
STATUS_SKIP_NON_DETERMINISTIC = "SKIP_NON_DETERMINISTIC"
STATUS_SKIP_UNORDERED_LIMIT = "SKIP_UNORDERED_LIMIT"
STATUS_SKIP_ORDER_TIE = "SKIP_ORDER_TIE"
STATUS_SKIP_ENV_GUC = "SKIP_ENV_GUC"
STATUS_SKIP_STRICT_ACL = "SKIP_STRICT_ACL"
STATUS_SKIP_EMPTY_SHORT_CIRCUIT = "SKIP_EMPTY_SHORT_CIRCUIT"
STATUS_TIMEOUT_ORACLE = "TIMEOUT_ORACLE"
STATUS_TIMEOUT_YAAP_SLOW = "TIMEOUT_YAAP_SLOW"

BUG_CRASH = "CRASH"
BUG_INTERNAL_ERROR = "YAAP_INTERNAL_ERROR"
BUG_WRONG_RESULT = "WRONG_RESULT"
BUG_ERROR_MISMATCH = "ERROR_MISMATCH"
BUG_HANG_TIMEOUT = "HANG_TIMEOUT"

ALL_BUG_STATUSES = {
    BUG_CRASH,
    BUG_INTERNAL_ERROR,
    BUG_WRONG_RESULT,
    BUG_ERROR_MISMATCH,
    BUG_HANG_TIMEOUT,
}

VOLATILE_IDENTIFIERS = {
    "random",
    "setseed",
    "now",
    "clock_timestamp",
    "statement_timestamp",
    "transaction_timestamp",
    "timeofday",
    "txid_current",
    "txid_current_if_assigned",
    "txid_current_snapshot",
    "txid_status",
    "pg_current_xact_id",
    "pg_current_xact_id_if_assigned",
    "pg_current_snapshot",
    "pg_snapshot_xmin",
    "pg_snapshot_xmax",
    "pg_xact_status",
    "pg_backend_pid",
    "pg_my_temp_schema",
    "pg_is_other_temp_schema",
    "pg_log_standby_snapshot",
    "pg_current_wal_lsn",
    "pg_current_wal_insert_lsn",
    "pg_current_wal_flush_lsn",
    "pg_switch_wal",
    "pg_backup_start",
    "pg_backup_stop",
    "pg_postmaster_start_time",
    "pg_conf_load_time",
    "inet_client_addr",
    "inet_client_port",
    "inet_server_addr",
    "inet_server_port",
    "pg_listening_channels",
    "pg_notification_queue_usage",
    "pg_safe_snapshot_blocking_pids",
    "pg_blocking_pids",
    "pg_trigger_depth",
    "pg_control_system",
    "pg_control_checkpoint",
    "pg_control_recovery",
    "pg_control_init",
    "pg_ls_waldir",
    "pg_ls_tmpdir",
    "pg_ls_logdir",
    "pg_ls_dir",
    "gen_random_uuid",
    "uuidv4",
    "uuidv7",
    "pg_export_snapshot",
    "uuid_generate_v1",
    "uuid_generate_v4",
    "nextval",
    "currval",
    "lastval",
    "setval",
    # Large object catalog-mutating / session-state volatile functions
    "lo_creat",
    "lo_create",
    "lo_unlink",
    "lo_import",
    "lo_export",
    "lo_open",
    "lo_close",
    "lo_from_bytea",
    "lo_put",
    "lo_get",
    "loread",
    "lowrite",
    "lo_truncate",
    "lo_truncate64",
    "lo_lseek",
    "lo_lseek64",
    "lo_tell",
    "lo_tell64",
    "pg_locks",
    "pg_cursors",
    "pg_backend_memory_contexts",
    "pg_stat_activity",
    "pg_stat_database",
    "pg_stat_user_tables",
    "pg_stat_all_tables",
    "current_query",
    # PostgreSQL B-tree / GIN index comparison support functions return raw libc
    # memcmp()/varstr_cmp() int32 magnitudes whose sign is deterministic (<0/0/>0)
    # but whose exact magnitude (-1 vs byte-diff b1-b2) depends on 4 KiB page-offset
    # alignment of palloc buffers on glibc AVX2/EVEX.
    "gin_compare_jsonb",
    "gin_cmp_tslexeme",
    "gin_cmp_prefix",
    "bttextcmp",
    "btnamecmp",
    "bttextnamecmp",
    "btnametextcmp",
    "bpcharcmp",
    "byteacmp",
    "btarraycmp",
    "btrecordcmp",
    "btrecordimagecmp",
    "jsonb_cmp",
}

VOLATILE_PREFIXES = ("pg_stat_", "pg_wal_", "pg_get_shmem", "pg_advisory_", "pg_try_advisory_")

_KNOWN_PG_DATA_DEPENDENT_XX000_SUBSTRINGS = (
    # PostgreSQL C built-ins (acl.c acldefault/convert_priv_string, pg_get_acl,
    # pg_describe_object, timestamp.c interval_scale/intervaltypmodleastfield,
    # mcxt.c MemoryContextAlloc) that validate arbitrary SQL data inputs via
    # bare elog(ERROR, ...) (SQLSTATE XX000).
    "unrecognized object type abbreviation:",
    "unrecognized class id:",
    "unsupported object class:",
    "unrecognized interval typmod:",
    "invalid interval typmod:",
    "unrecognized privilege type:",
    "invalid memory alloc request size",
)


_KNOWN_PG_DATA_DEPENDENT_54000_SUBSTRINGS = (
    # PostgreSQL C built-ins (e.g. varlena.c rpad/lpad/repeat, chr()) that reject
    # huge SQL-data length arguments or NUL characters with ERRCODE_PROGRAM_LIMIT_EXCEEDED (54000).
    "requested length too large",
    "null character not permitted",
)

_KNOWN_PG_DATA_DEPENDENT_0A000_SUBSTRINGS = (
    # PostgreSQL timestamp.c timestamp_bin/timestamptz_bin reject month/year
    # interval stride arguments at runtime with ERRCODE_FEATURE_NOT_SUPPORTED (0A000),
    # and ascii.c to_ascii rejects UTF8->ASCII conversion on non-ASCII data rows
    # with 0A000 ("encoding conversion from UTF8 to ASCII not supported").
    "timestamps cannot be binned into intervals containing months or years",
    "encoding conversion",
)

_SELF_TERMINATING_FUNCTIONS = {
    "pg_terminate_backend",
    "pg_cancel_backend",
}


def _has_yaap_engine_error_marker(error_msg: str) -> bool:
    return has_yaap_engine_error_marker(error_msg)


def _is_known_pg_data_dependent_xx000(error_msg: str) -> bool:
    if _has_yaap_engine_error_marker(error_msg):
        return False
    low = error_msg.lower()
    return any(sub in low for sub in _KNOWN_PG_DATA_DEPENDENT_XX000_SUBSTRINGS)


def _is_known_pg_data_dependent_54000(error_msg: str) -> bool:
    if _has_yaap_engine_error_marker(error_msg):
        return False
    low = error_msg.lower()
    return any(sub in low for sub in _KNOWN_PG_DATA_DEPENDENT_54000_SUBSTRINGS)


def _is_known_pg_data_dependent_0a000(error_msg: str) -> bool:
    if _has_yaap_engine_error_marker(error_msg):
        return False
    low = (error_msg or "").lower()
    return any(sub in low for sub in _KNOWN_PG_DATA_DEPENDENT_0A000_SUBSTRINGS)

GUC_INTROSPECTION_IDENTIFIERS = {
    "pg_settings",
    "pg_show_all_settings",
    "current_setting",
    "pg_file_settings",
}


# ---------------------------------------------------------------------------
# SQL Lexer, Stream Splitter & Determinism Analyzer
# ---------------------------------------------------------------------------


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


def iter_sql_statements(stream: IO[str], yield_trailing: bool = False) -> Iterator[str]:
    """Incrementally split a streaming SQL input at top-level semicolons.

    Properly handles single-quoted strings (with '' escapes), double-quoted
    identifiers (with "" escapes), -- line comments, nested /* ... */ block
    comments, and $tag$...$tag$ dollar-quoted strings across lines.
    """
    state = "NORMAL"
    block_depth = 0
    dollar_tag = ""
    buf: list[str] = []

    for line in stream:
        i = 0
        n = len(line)
        while i < n:
            ch = line[i]
            if state == "NORMAL":
                if ch == "'":
                    buf.append(ch)
                    state = "SINGLE"
                    i += 1
                elif ch == '"':
                    buf.append(ch)
                    state = "DOUBLE"
                    i += 1
                elif ch == "-" and i + 1 < n and line[i + 1] == "-":
                    buf.append(line[i:])
                    break
                elif ch == "/" and i + 1 < n and line[i + 1] == "*":
                    buf.append("/*")
                    block_depth = 1
                    state = "BLOCK"
                    i += 2
                elif ch == "$":
                    tag = _match_dollar_tag(line, i)
                    if tag:
                        buf.append(tag)
                        dollar_tag = tag
                        state = "DOLLAR"
                        i += len(tag)
                    else:
                        buf.append(ch)
                        i += 1
                elif ch == ";":
                    stmt = "".join(buf).strip()
                    buf.clear()
                    if stmt:
                        yield stmt
                    i += 1
                else:
                    buf.append(ch)
                    i += 1
            elif state == "SINGLE":
                buf.append(ch)
                if ch == "'":
                    if i + 1 < n and line[i + 1] == "'":
                        buf.append("'")
                        i += 2
                        continue
                    state = "NORMAL"
                i += 1
            elif state == "DOUBLE":
                buf.append(ch)
                if ch == '"':
                    if i + 1 < n and line[i + 1] == '"':
                        buf.append('"')
                        i += 2
                        continue
                    state = "NORMAL"
                i += 1
            elif state == "BLOCK":
                if ch == "/" and i + 1 < n and line[i + 1] == "*":
                    buf.append("/*")
                    block_depth += 1
                    i += 2
                elif ch == "*" and i + 1 < n and line[i + 1] == "/":
                    buf.append("*/")
                    block_depth -= 1
                    i += 2
                    if block_depth <= 0:
                        state = "NORMAL"
                else:
                    buf.append(ch)
                    i += 1
            elif state == "DOLLAR":
                if line.startswith(dollar_tag, i):
                    buf.append(dollar_tag)
                    i += len(dollar_tag)
                    dollar_tag = ""
                    state = "NORMAL"
                else:
                    buf.append(ch)
                    i += 1

    if yield_trailing:
        stmt = "".join(buf).strip()
        if stmt:
            yield stmt


def _tokenize_sql(sql: str) -> list[tuple[str, str]]:
    """Tokenize SQL outside comments/whitespace into (kind, value) tokens."""
    tokens: list[tuple[str, str]] = []
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            nl = sql.find("\n", i)
            i = n if nl == -1 else nl + 1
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
            start = i
            i += 1
            while i < n:
                if sql[i] == "'":
                    if i + 1 < n and sql[i + 1] == "'":
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            tokens.append(("STR", sql[start:i]))
            continue
        if ch == '"':
            start = i
            i += 1
            while i < n:
                if sql[i] == '"':
                    if i + 1 < n and sql[i + 1] == '"':
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            tokens.append(("QIDENT", sql[start:i]))
            continue
        if ch == "$":
            tag = _match_dollar_tag(sql, i)
            if tag:
                end = sql.find(tag, i + len(tag))
                if end == -1:
                    tokens.append(("STR", sql[i:]))
                    break
                tokens.append(("STR", sql[i : end + len(tag)]))
                i = end + len(tag)
                continue
        if ch in "(),;":
            tokens.append(("PUNCT", ch))
            i += 1
            continue
        if ch.isdigit():
            start = i
            while i < n and (sql[i].isalnum() or sql[i] == "."):
                i += 1
            tok = sql[start:i]
            tokens.append(("INT" if tok.isdigit() else "NUM", tok))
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


_PG_MULTI_OP_CHARS = frozenset("~!@#^&|?<>=")
_NONDET_COLLATION_OP_STRINGS = frozenset({"~", "~*", "!~", "!~*", "~~", "~~*", "!~~", "!~~*", "^@"})
_REGEX_OP_STRINGS = frozenset({"~", "~*", "!~", "!~*"})
_CMP_OP_STRINGS = frozenset({"=", "<>", "!=", "<", "<=", ">", ">="})
_ORDER_SENSITIVE_AGG_NAMES = frozenset({"array_agg", "string_agg", "json_agg", "jsonb_agg", "xmlagg"})


@dataclass
class SqlProperties:
    stmt_kind: str = "other"
    has_tablesample: bool = False
    has_non_repeatable_tablesample: bool = False
    has_volatile_hint: bool = False
    touches_guc_introspection: bool = False
    has_top_level_order_by: bool = False
    top_level_limit: Optional[int] = None
    has_top_level_limit_expr: bool = False
    has_inner_unordered_limit: bool = False
    has_subquery_or_window: bool = False
    has_self_terminating_fn: bool = False
    has_join: bool = False
    has_or: bool = False
    has_and: bool = False
    has_case_or_coalesce: bool = False
    has_case_guarding_nondet_op: bool = False
    has_case_branch_guarding_collation_op: bool = False
    has_nullif_self_eq: bool = False
    has_regex_op: bool = False
    has_unordered_order_sensitive_agg: bool = False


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


def _has_case_branch_guarding_ops(
    tokens: list[tuple[str, str]],
    include_cmp_ops: bool,
) -> bool:
    """Return True if a guarded CASE branch (THEN, ELSE, or 2nd+ WHEN),
    a non-first COALESCE argument, or NULLIF spans a pattern/regex op
    (and, when include_cmp_ops=True, a comparison operator =, <>, <, >)
    that can raise PG 0A000 / 42P22.

    The first WHEN condition of a CASE and the first argument of COALESCE are
    always evaluated (not short-circuited by CASE/COALESCE), so an AND/OR
    evaluation-order difference inside them is distinguished from broken
    dead-branch short-circuiting.
    """
    ntok = len(tokens)
    # Entries: [kind, paren_depth, guarded, when_count]
    #   kind == "case": guarded becomes True on THEN, ELSE, or 2nd+ WHEN
    #   kind == "coalesce": guarded becomes True after the first top-level comma
    #   kind == "nullif": guarded is always True (compares its two arguments)
    guard_stack: list[list[object]] = []
    paren_depth = 0
    for i, tok in enumerate(tokens):
        kind, val = tok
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
        fn_name = (
            val[1:-1].replace('""', '"').lower()
            if kind == "QIDENT"
            else val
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
        if is_fn_call and fn_name == "coalesce":
            guard_stack.append(["coalesce", paren_depth + 1, False, 0])
            continue
        if is_fn_call and fn_name == "nullif":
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
        elif (kind == "WORD" or is_fn_call) and fn_name in _NONDET_COLLATION_OP_WORDS:
            return True
    return False


def _is_case_guarding_indet_collation_err(props: "SqlProperties", error_msg: str) -> bool:
    low = (error_msg or "").lower()
    if any(k in low for k in ("for regular expression", "for like", "for ilike")):
        return props.has_case_guarding_nondet_op
    return props.has_case_branch_guarding_collation_op


def _yaap_explain_root_is_empty(explain_text: str) -> bool:
    return yaap_explain_root_is_empty(explain_text)


def _has_nullif_self_arg(tokens: list[tuple[str, str]]) -> bool:
    """Return True if SQL contains a syntactic NULLIF(expr, expr) with identical args."""
    ntok = len(tokens)
    for i in range(ntok - 4):
        if tokens[i] != ("WORD", "nullif") or tokens[i + 1] != ("PUNCT", "("):
            continue
        depth = 0
        comma_idx = -1
        close_idx = -1
        for j in range(i + 2, ntok):
            tok = tokens[j]
            if tok == ("PUNCT", "("):
                depth += 1
            elif tok == ("PUNCT", ")"):
                if depth == 0:
                    close_idx = j
                    break
                depth -= 1
            elif tok == ("PUNCT", ",") and depth == 0:
                if comma_idx != -1:
                    comma_idx = -1
                    break
                comma_idx = j
        if comma_idx != -1 and close_idx != -1:
            lhs = tokens[i + 2 : comma_idx]
            rhs = tokens[comma_idx + 1 : close_idx]
            if lhs and lhs == rhs:
                return True
    return False


@dataclass
class _ScopeState:
    has_order_by: bool = False
    has_limit: bool = False


def _has_unordered_order_sensitive_agg(tokens: list[tuple[str, str]]) -> bool:
    """Return True if SQL calls an order-sensitive aggregate (array_agg,
    string_agg, json_agg, jsonb_agg, xmlagg) without an inline ORDER BY."""
    ntok = len(tokens)
    for i, (kind, val) in enumerate(tokens):
        if kind not in ("WORD", "QIDENT"):
            continue
        name = val[1:-1].replace('""', '"').lower() if kind == "QIDENT" else val
        if name not in _ORDER_SENSITIVE_AGG_NAMES:
            continue
        if i + 1 >= ntok or tokens[i + 1] != ("PUNCT", "("):
            continue
        depth = 1
        j = i + 2
        has_order_by = False
        while j < ntok and depth > 0:
            tk, tv = tokens[j]
            if tk == "PUNCT" and tv == "(":
                depth += 1
            elif tk == "PUNCT" and tv == ")":
                depth -= 1
            elif (
                depth == 1
                and tk == "WORD"
                and tv == "order"
                and j + 1 < ntok
                and tokens[j + 1] == ("WORD", "by")
            ):
                has_order_by = True
            j += 1
        if not has_order_by:
            return True
    return False


def _parse_pg_array_elements(text: str) -> Optional[list[str]]:
    """Parse a 1D PostgreSQL array literal `{e1,e2,...}` into raw element tokens."""
    if len(text) < 2 or text[0] != "{" or text[-1] != "}":
        return None
    inner = text[1:-1]
    if not inner:
        return []
    elems: list[str] = []
    buf: list[str] = []
    in_quote = False
    brace_depth = 0
    i = 0
    n = len(inner)
    while i < n:
        ch = inner[i]
        if in_quote:
            buf.append(ch)
            if ch == "\\" and i + 1 < n:
                i += 1
                buf.append(inner[i])
            elif ch == '"':
                in_quote = False
        else:
            if ch == '"':
                in_quote = True
                buf.append(ch)
            elif ch == "{":
                brace_depth += 1
                buf.append(ch)
            elif ch == "}":
                if brace_depth == 0:
                    return None
                brace_depth -= 1
                buf.append(ch)
            elif ch == "," and brace_depth == 0:
                elems.append("".join(buf))
                buf = []
            else:
                buf.append(ch)
        i += 1
    if in_quote or brace_depth != 0:
        return None
    elems.append("".join(buf))
    return elems


def _canonicalize_unordered_agg_cell(val: Optional[str]) -> Optional[str]:
    if val is None or len(val) < 2:
        return val
    if val[0] == "{" and val[-1] == "}":
        elems = _parse_pg_array_elements(val)
        if elems is not None:
            return "{" + ",".join(sorted(elems)) + "}"
    if val[0] == "[" and val[-1] == "]":
        try:
            parsed = json.loads(val)
        except Exception:
            parsed = None
        if isinstance(parsed, list):
            canon = sorted(json.dumps(item, sort_keys=True) for item in parsed)
            return "[" + ",".join(canon) + "]"
    return val


def _rows_match_with_unordered_agg_cells(
    pg_rows: Sequence[tuple[Optional[str], ...]],
    yaap_rows: Sequence[tuple[Optional[str], ...]],
    col_type_oids: tuple[int, ...] = (),
    numeric_mode: str = "strict",
) -> bool:
    if len(pg_rows) != len(yaap_rows):
        return False
    canon_pg = [tuple(_canonicalize_unordered_agg_cell(c) for c in r) for r in pg_rows]
    canon_yaap = [tuple(_canonicalize_unordered_agg_cell(c) for c in r) for r in yaap_rows]
    eq, _ = compare_sqlsmith_results(
        canon_pg,
        canon_yaap,
        col_type_oids=col_type_oids,
        ordered=False,
        numeric_mode=numeric_mode,
    )
    return eq


def analyze_sql_determinism(sql: str) -> SqlProperties:
    """Analyze statement kind and non-determinism / unordered-LIMIT properties."""
    tokens = _tokenize_sql(sql)
    props = SqlProperties()
    if not tokens:
        return props

    # Determine leading statement kind (skip leading parens like '(SELECT ...)')
    first_word = ""
    for kind, val in tokens:
        if kind == "WORD":
            first_word = val
            break
        if not (kind == "PUNCT" and val == "("):
            break
    if first_word in ("select", "with", "insert", "update", "delete", "merge"):
        props.stmt_kind = first_word
    props.has_nullif_self_eq = _has_nullif_self_arg(tokens)
    props.has_case_guarding_nondet_op = _has_case_branch_guarding_ops(tokens, include_cmp_ops=False)
    props.has_case_branch_guarding_collation_op = _has_case_branch_guarding_ops(tokens, include_cmp_ops=True)
    props.has_regex_op = any(kind == "OP" and val in _REGEX_OP_STRINGS for kind, val in tokens)
    props.has_unordered_order_sensitive_agg = _has_unordered_order_sensitive_agg(tokens)

    scopes: list[_ScopeState] = [_ScopeState()]
    between_depth: list[int] = []
    idx = 0
    ntok = len(tokens)
    while idx < ntok:
        kind, val = tokens[idx]
        if kind == "PUNCT" and val == "(":
            scopes.append(_ScopeState())
            idx += 1
            continue
        if kind == "PUNCT" and val == ")":
            if len(scopes) > 1:
                closed = scopes.pop()
                if closed.has_limit and not closed.has_order_by:
                    props.has_inner_unordered_limit = True
            idx += 1
            continue

        if kind == "QIDENT":
            unquoted = val[1:-1].replace('""', '"').lower()
            if unquoted in GUC_INTROSPECTION_IDENTIFIERS:
                props.touches_guc_introspection = True
            if unquoted in VOLATILE_IDENTIFIERS or unquoted.startswith(VOLATILE_PREFIXES):
                props.has_volatile_hint = True
            if unquoted in _SELF_TERMINATING_FUNCTIONS:
                props.has_self_terminating_fn = True
            idx += 1
            continue

        if kind == "WORD":
            if val == "tablesample":
                props.has_tablesample = True
                scan = idx + 1
                if scan < ntok and tokens[scan][0] == "WORD":
                    scan += 1
                if scan < ntok and tokens[scan] == ("PUNCT", "("):
                    pdepth = 1
                    scan += 1
                    while scan < ntok and pdepth > 0:
                        if tokens[scan] == ("PUNCT", "("):
                            pdepth += 1
                        elif tokens[scan] == ("PUNCT", ")"):
                            pdepth -= 1
                        scan += 1
                if not (scan < ntok and tokens[scan] == ("WORD", "repeatable")):
                    props.has_non_repeatable_tablesample = True
            if val in VOLATILE_IDENTIFIERS or val.startswith(VOLATILE_PREFIXES):
                props.has_volatile_hint = True
            if val in _SELF_TERMINATING_FUNCTIONS:
                props.has_self_terminating_fn = True
            if val in ("join", "cross", "lateral"):
                props.has_join = True
            if val == "between":
                between_depth.append(len(scopes))
            if val == "and":
                if between_depth and between_depth[-1] == len(scopes):
                    between_depth.pop()
                else:
                    props.has_and = True
            if val == "or":
                props.has_or = True
            if val in ("case", "coalesce", "nullif"):
                props.has_case_or_coalesce = True
            if val in GUC_INTROSPECTION_IDENTIFIERS:
                props.touches_guc_introspection = True
            if val in ("over", "with") or (val == "select" and len(scopes) > 1):
                props.has_subquery_or_window = True

            # Detect ORDER BY within the current paren scope only
            if val == "order" and idx + 1 < ntok and tokens[idx + 1] == ("WORD", "by"):
                scopes[-1].has_order_by = True
                if len(scopes) == 1:
                    props.has_top_level_order_by = True
                idx += 2
                continue

            # Detect LIMIT / FETCH FIRST|NEXT
            if val == "limit":
                next_tok = tokens[idx + 1] if idx + 1 < ntok else ("", "")
                if next_tok == ("WORD", "all"):
                    idx += 2
                    continue
                scopes[-1].has_limit = True
                if len(scopes) == 1:
                    if next_tok[0] == "INT":
                        props.top_level_limit = int(next_tok[1])
                    else:
                        props.has_top_level_limit_expr = True
                idx += 1
                continue

            if val == "fetch" and idx + 1 < ntok and tokens[idx + 1] in (("WORD", "first"), ("WORD", "next")):
                scopes[-1].has_limit = True
                if len(scopes) == 1:
                    after = tokens[idx + 2] if idx + 2 < ntok else ("", "")
                    if after[0] == "INT":
                        props.top_level_limit = int(after[1])
                    else:
                        props.has_top_level_limit_expr = True
                idx += 2
                continue

        idx += 1

    return props


# ---------------------------------------------------------------------------
# Precision-Aware Result Comparison
# ---------------------------------------------------------------------------


def _parse_decimal(val: str) -> Optional[Decimal]:
    low = val.strip().lower()
    if low in ("nan", "infinity", "+infinity", "inf", "+inf", "-infinity", "-inf"):
        try:
            return Decimal(low.replace("infinity", "Inf"))
        except InvalidOperation:
            return None
    if not low:
        return None
    try:
        return Decimal(low)
    except InvalidOperation:
        return None


def _parse_float(val: str) -> Optional[float]:
    low = val.strip().lower()
    if not low:
        return None
    if low == "nan":
        return float("nan")
    if low in ("infinity", "+infinity", "inf", "+inf"):
        return float("inf")
    if low in ("-infinity", "-inf"):
        return float("-inf")
    if "." in low or "e" in low:
        try:
            return float(low)
        except ValueError:
            return None
    return None


def _decimals_equal(da: Decimal, db: Decimal, numeric_mode: str) -> bool:
    if da.is_nan() and db.is_nan():
        return True
    if da.is_nan() or db.is_nan():
        return False
    if da.is_infinite() or db.is_infinite():
        return da == db
    if da == db:
        return True
    if numeric_mode == "bounded":
        diff = abs(da - db)
        bound = max(Decimal("1e-3"), Decimal("1e-4") * max(abs(da), abs(db)))
        return diff <= bound
    return False


def _floats_equal(fa: float, fb: float, rtol: float = 1e-5, atol: float = 1e-8) -> bool:
    if math.isnan(fa) and math.isnan(fb):
        return True
    if math.isinf(fa) or math.isinf(fb):
        return fa == fb
    return math.isclose(fa, fb, rel_tol=rtol, abs_tol=atol)


def _looks_like_range_literal(s: str) -> bool:
    return len(s) >= 3 and s[0] in "[(" and s[-1] in "])" and s.count(",") == 1


def _split_multirange_elements(val: str) -> Optional[list[str]]:
    s = val.strip()
    if len(s) < 2 or s[0] != "{" or s[-1] != "}":
        return None
    inner = s[1:-1].strip()
    if not inner:
        return []
    elems: list[str] = []
    i = 0
    n = len(inner)
    while i < n:
        while i < n and inner[i].isspace():
            i += 1
        if i >= n or inner[i] not in "[(":
            return None
        start = i
        while i < n and inner[i] not in "])":
            i += 1
        if i >= n:
            return None
        elem = inner[start : i + 1].strip()
        if not _looks_like_range_literal(elem):
            return None
        elems.append(elem)
        i += 1
        while i < n and inner[i].isspace():
            i += 1
        if i < n:
            if inner[i] != ",":
                return None
            i += 1
            if i >= n:
                return None
    return elems


def _canonicalize_numrange_str(val: str) -> Optional[str]:
    s = val.strip()
    if not _looks_like_range_literal(s):
        return None
    lo_s, hi_s = s[1:-1].split(",", 1)
    norm_parts: list[str] = []
    for p in (lo_s.strip(), hi_s.strip()):
        if p == "":
            norm_parts.append("")
        else:
            d = _parse_decimal(p)
            if d is None:
                return None
            if d.is_nan():
                norm_parts.append("nan")
            elif d.is_infinite():
                norm_parts.append("+inf" if d > 0 else "-inf")
            else:
                norm_parts.append(f"{float(d):+.6e}")
    return f"{s[0]}{norm_parts[0]},{norm_parts[1]}{s[-1]}"


def cell_values_equal(
    a: Optional[str],
    b: Optional[str],
    type_oid: Optional[int] = None,
    numeric_mode: str = "strict",
) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if a == b:
        return True

    if type_oid == NUMERICOID:
        da = _parse_decimal(a)
        db = _parse_decimal(b)
        if da is not None and db is not None:
            return _decimals_equal(da, db, numeric_mode=numeric_mode)
        return False

    if type_oid == NUMRANGEOID or (type_oid is None and numeric_mode == "bounded"):
        sa = a.strip()
        sb = b.strip()
        if (
            _looks_like_range_literal(sa)
            and _looks_like_range_literal(sb)
            and sa[0] == sb[0]
            and sa[-1] == sb[-1]
        ):
            la, ua = sa[1:-1].split(",", 1)
            lb, ub = sb[1:-1].split(",", 1)
            bounds_ok = True
            for pa, pb in ((la.strip(), lb.strip()), (ua.strip(), ub.strip())):
                if pa == "" or pb == "":
                    if pa != pb:
                        bounds_ok = False
                        break
                else:
                    da = _parse_decimal(pa)
                    db = _parse_decimal(pb)
                    if da is None or db is None or not _decimals_equal(da, db, numeric_mode=numeric_mode):
                        bounds_ok = False
                        break
            if bounds_ok:
                return True
        if type_oid == NUMRANGEOID:
            return False

    if type_oid == NUMMULTIRANGEOID or (type_oid is None and numeric_mode == "bounded"):
        elems_a = _split_multirange_elements(a)
        elems_b = _split_multirange_elements(b)
        if elems_a is not None and elems_b is not None:
            if len(elems_a) == len(elems_b) and all(
                cell_values_equal(ea, eb, type_oid=NUMRANGEOID, numeric_mode=numeric_mode)
                for ea, eb in zip(elems_a, elems_b)
            ):
                return True
        if type_oid == NUMMULTIRANGEOID:
            return False

    if type_oid in (FLOAT4OID, FLOAT8OID):
        try:
            fa = float(a.strip().lower().replace("infinity", "inf"))
            fb = float(b.strip().lower().replace("infinity", "inf"))
        except ValueError:
            return False
        rtol = 1e-4 if type_oid == FLOAT4OID else 1e-5
        atol = 1e-6 if type_oid == FLOAT4OID else 1e-8
        return _floats_equal(fa, fb, rtol=rtol, atol=atol)

    if type_oid is None:
        # Type-OID-free fallback (e.g., psql session): allow exact Decimal match
        # (including trailing-zero normalization) and float-like tolerance when bounded or sci-notation.
        da = _parse_decimal(a)
        db = _parse_decimal(b)
        if da is not None and db is not None and da == db:
            return True
        fa = _parse_float(a)
        fb = _parse_float(b)
        if fa is not None and fb is not None:
            if numeric_mode == "bounded" or ("e" in a.lower() or "e" in b.lower()):
                return _floats_equal(fa, fb)
    return False


def _canonical_sort_key(
    row: tuple[Optional[str], ...],
    col_type_oids: tuple[int, ...] = (),
) -> tuple[tuple[int, str], ...]:
    out: list[tuple[int, str]] = []
    for idx, cell in enumerate(row):
        if cell is None:
            out.append((2, ""))
            continue
        oid = col_type_oids[idx] if idx < len(col_type_oids) else None
        if oid == NUMERICOID:
            d = _parse_decimal(cell)
            if d is not None:
                if d.is_nan():
                    out.append((1, "nan"))
                elif d.is_infinite():
                    out.append((0, "+inf" if d > 0 else "-inf"))
                else:
                    norm = d.normalize()
                    out.append((0, f"{norm:f}" if not norm.is_zero() else "0"))
                continue
        elif oid == NUMRANGEOID:
            canon_r = _canonicalize_numrange_str(cell)
            if canon_r is not None:
                out.append((0, canon_r))
                continue
        elif oid == NUMMULTIRANGEOID:
            elems = _split_multirange_elements(cell)
            if elems is not None:
                canon_elems: list[str] = []
                ok = True
                for elem in elems:
                    ce = _canonicalize_numrange_str(elem)
                    if ce is None:
                        ok = False
                        break
                    canon_elems.append(ce)
                if ok:
                    out.append((0, "{" + ",".join(canon_elems) + "}"))
                    continue
        elif oid in (FLOAT4OID, FLOAT8OID) or oid is None:
            if oid is None:
                canon_r = _canonicalize_numrange_str(cell)
                if canon_r is not None:
                    out.append((0, canon_r))
                    continue
                elems = _split_multirange_elements(cell)
                if elems is not None:
                    canon_elems = []
                    ok = True
                    for elem in elems:
                        ce = _canonicalize_numrange_str(elem)
                        if ce is None:
                            ok = False
                            break
                        canon_elems.append(ce)
                    if ok:
                        out.append((0, "{" + ",".join(canon_elems) + "}"))
                        continue
            f = _parse_float(cell)
            if f is not None:
                if math.isnan(f):
                    out.append((1, "nan"))
                elif math.isinf(f):
                    out.append((0, "+inf" if f > 0 else "-inf"))
                else:
                    out.append((0, f"{f:+.6e}"))
                continue
        out.append((0, cell))
    return tuple(out)


def _numeric_aware_sort_key(
    row: tuple[Optional[str], ...],
    col_type_oids: tuple[int, ...] = (),
    numeric_mode: str = "strict",
) -> tuple[tuple[tuple[int, int, str], ...], tuple[tuple[int, float], ...]]:
    """Partition exact cells ahead of fuzzy float/bounded-decimal cells so bucket splits never drift across rows."""
    exact_part: list[tuple[int, int, str]] = []
    fuzzy_part: list[tuple[int, float]] = []
    for idx, cell in enumerate(row):
        if cell is None:
            exact_part.append((idx, 3, ""))
            continue
        oid = col_type_oids[idx] if idx < len(col_type_oids) else None
        is_float_col = oid in (FLOAT4OID, FLOAT8OID)
        is_bounded_num_col = (oid == NUMERICOID and numeric_mode == "bounded")
        if is_float_col or is_bounded_num_col or oid is None:
            if is_bounded_num_col or (oid is None and numeric_mode == "bounded"):
                d = _parse_decimal(cell)
                if d is not None:
                    if d.is_nan():
                        exact_part.append((idx, 2, "nan"))
                    elif d.is_infinite():
                        fuzzy_part.append((idx, float("inf") if d > 0 else float("-inf")))
                    else:
                        try:
                            fv = float(d)
                        except OverflowError:
                            fv = float("inf") if d > 0 else float("-inf")
                        fuzzy_part.append((idx, 0.0 if fv == 0.0 else fv))
                    continue
            f = _parse_float(cell)
            if f is not None and (is_float_col or (oid is None and ("." in cell or "e" in cell.lower() or cell.lower() in ("nan", "inf", "infinity", "-inf", "-infinity", "+inf", "+infinity")))):
                if math.isnan(f):
                    exact_part.append((idx, 2, "nan"))
                else:
                    fuzzy_part.append((idx, 0.0 if f == 0.0 else f))
                continue
        if oid == NUMERICOID:
            d_strict = _parse_decimal(cell)
            if d_strict is not None:
                if d_strict.is_nan():
                    exact_part.append((idx, 2, "nan"))
                elif d_strict.is_infinite():
                    exact_part.append((idx, 1, "+inf" if d_strict > 0 else "-inf"))
                else:
                    norm = Decimal(0) if d_strict == 0 else d_strict.normalize()
                    exact_part.append((idx, 0, f"{norm:f}"))
                continue
        exact_part.append((idx, 0, cell))
    return (tuple(exact_part), tuple(fuzzy_part))


def _strip_outer_parens_tokens(toks: Sequence[tuple[str, str]]) -> list[tuple[str, str]]:
    res = list(toks)
    while len(res) >= 2 and res[0] == ("PUNCT", "(") and res[-1] == ("PUNCT", ")"):
        depth = 0
        wraps_all = True
        for idx, t in enumerate(res):
            if t == ("PUNCT", "("):
                depth += 1
            elif t == ("PUNCT", ")"):
                depth -= 1
                if depth == 0 and idx < len(res) - 1:
                    wraps_all = False
                    break
        if wraps_all and depth == 0:
            res = res[1:-1]
        else:
            break
    return res


def _normalize_ident_tok(tok: tuple[str, str]) -> str:
    kind, val = tok
    if kind == "QIDENT" and len(val) >= 2:
        return val[1:-1].replace('""', '"')
    return val.lower()


def _extract_leading_projected_order_cols(sql: str, num_cols: int) -> tuple[list[int], int]:
    """Resolve the longest prefix of top-level ORDER BY keys that map to projected SELECT columns.

    Returns (resolved_leading_col_indices, total_order_by_items).
    """
    if num_cols <= 0:
        return [], 0
    tokens = _tokenize_sql(sql)
    if not tokens:
        return [], 0

    ntok = len(tokens)
    depth = 0
    select_idx = -1
    last_order_by_idx = -1
    i = 0
    while i < ntok:
        tk = tokens[i]
        if tk == ("PUNCT", "("):
            depth += 1
        elif tk == ("PUNCT", ")"):
            depth = max(0, depth - 1)
        elif depth == 0:
            if select_idx == -1 and tk == ("WORD", "select"):
                select_idx = i
            elif tk == ("WORD", "order") and i + 1 < ntok and tokens[i + 1] == ("WORD", "by"):
                last_order_by_idx = i + 2
        i += 1

    if last_order_by_idx == -1:
        return [], 0

    has_top_level_setop = False
    if select_idx != -1 and select_idx < last_order_by_idx:
        d_set = 0
        for pos in range(select_idx, last_order_by_idx):
            tk = tokens[pos]
            if tk == ("PUNCT", "("):
                d_set += 1
            elif tk == ("PUNCT", ")"):
                d_set = max(0, d_set - 1)
            elif d_set == 0 and tk[0] == "WORD" and tk[1] in ("union", "intersect", "except"):
                has_top_level_setop = True
                break

    # Parse target list of the main top-level SELECT (if found)
    target_items: list[tuple[list[tuple[str, str]], str]] = []
    has_star_target = False
    if select_idx != -1 and select_idx < last_order_by_idx:
        p = select_idx + 1
        if p < ntok and tokens[p] == ("WORD", "all"):
            p += 1
        elif p < ntok and tokens[p] == ("WORD", "distinct"):
            p += 1
            if p + 1 < ntok and tokens[p] == ("WORD", "on") and tokens[p + 1] == ("PUNCT", "("):
                d2 = 1
                p += 2
                while p < ntok and d2 > 0:
                    if tokens[p] == ("PUNCT", "("):
                        d2 += 1
                    elif tokens[p] == ("PUNCT", ")"):
                        d2 -= 1
                    p += 1

        stop_words = {
            "from", "where", "group", "having", "window",
            "union", "intersect", "except", "order", "limit", "offset", "fetch", "for",
        }
        cur_item: list[tuple[str, str]] = []
        raw_targets: list[list[tuple[str, str]]] = []
        d2 = 0
        while p < ntok:
            tk = tokens[p]
            if tk == ("PUNCT", "("):
                d2 += 1
                cur_item.append(tk)
            elif tk == ("PUNCT", ")"):
                d2 = max(0, d2 - 1)
                cur_item.append(tk)
            elif d2 == 0 and tk == ("PUNCT", ","):
                raw_targets.append(cur_item)
                cur_item = []
            elif d2 == 0 and (tk == ("PUNCT", ";") or (tk[0] == "WORD" and tk[1] in stop_words)):
                break
            else:
                cur_item.append(tk)
            p += 1
        if cur_item:
            raw_targets.append(cur_item)

        non_alias_prev_words = {
            "and", "or", "not", "is", "in", "like", "ilike", "similar", "collate", "at", "zone", "from", "as",
        }
        for item in raw_targets:
            if not item:
                target_items.append(([], ""))
                continue
            if item == [("OP", "*")] or (len(item) >= 2 and item[-2] == ("OP", ".") and item[-1] == ("OP", "*")):
                has_star_target = True
            expr_toks = item
            alias = ""
            if len(item) >= 3 and item[-2] == ("WORD", "as") and item[-1][0] in ("WORD", "QIDENT"):
                expr_toks = item[:-2]
                alias = _normalize_ident_tok(item[-1])
            elif (
                len(item) >= 2
                and item[-1][0] in ("WORD", "QIDENT")
                and item[-1][1] not in ("null", "true", "false", "end")
                and item[-2][0] != "OP"
                and not (item[-2][0] == "WORD" and item[-2][1] in non_alias_prev_words)
            ):
                expr_toks = item[:-1]
                alias = _normalize_ident_tok(item[-1])
            elif len(item) == 1 and item[0][0] in ("WORD", "QIDENT"):
                alias = _normalize_ident_tok(item[0])
            elif len(item) == 3 and item[1] == ("OP", ".") and item[2][0] in ("WORD", "QIDENT"):
                alias = _normalize_ident_tok(item[2])
            target_items.append((_strip_outer_parens_tokens(expr_toks), alias))

    # Parse top-level ORDER BY items
    order_stop_words = {"limit", "offset", "fetch", "for", "union", "intersect", "except"}
    raw_orders: list[list[tuple[str, str]]] = []
    cur_ord: list[tuple[str, str]] = []
    p = last_order_by_idx
    d2 = 0
    while p < ntok:
        tk = tokens[p]
        if tk == ("PUNCT", "("):
            d2 += 1
            cur_ord.append(tk)
        elif tk == ("PUNCT", ")"):
            d2 = max(0, d2 - 1)
            cur_ord.append(tk)
        elif d2 == 0 and tk == ("PUNCT", ","):
            raw_orders.append(cur_ord)
            cur_ord = []
        elif d2 == 0 and (tk == ("PUNCT", ";") or (tk[0] == "WORD" and tk[1] in order_stop_words)):
            break
        else:
            cur_ord.append(tk)
        p += 1
    if cur_ord:
        raw_orders.append(cur_ord)

    leading_cols: list[int] = []
    has_full_projection = (not has_star_target) and (len(target_items) == num_cols)
    for ord_toks in raw_orders:
        trimmed = list(ord_toks)
        if (
            len(trimmed) >= 3
            and trimmed[-2] == ("WORD", "nulls")
            and trimmed[-1] in (("WORD", "first"), ("WORD", "last"))
        ):
            trimmed = trimmed[:-2]
        if len(trimmed) >= 2 and trimmed[-1] in (("WORD", "asc"), ("WORD", "desc")):
            trimmed = trimmed[:-1]

        # Bail out of prefix matching on custom USING operator or explicit COLLATE
        d3 = 0
        unsupported_mod = False
        for tk in trimmed:
            if tk == ("PUNCT", "("):
                d3 += 1
            elif tk == ("PUNCT", ")"):
                d3 = max(0, d3 - 1)
            elif d3 == 0 and tk in (("WORD", "using"), ("WORD", "collate")):
                unsupported_mod = True
                break
        if unsupported_mod or not trimmed:
            break

        ord_expr = _strip_outer_parens_tokens(trimmed)
        resolved_col: Optional[int] = None
        if len(ord_expr) == 1 and ord_expr[0][0] == "INT":
            ord_num = int(ord_expr[0][1])
            if 1 <= ord_num <= num_cols:
                resolved_col = ord_num - 1
        elif has_full_projection:
            # PostgreSQL SQL92 rule (findTargetlistEntrySQL92): a bare identifier in
            # ORDER BY binds to an output column alias/name FIRST, and only falls back
            # to matching a raw target-list expression on non-set-operation queries.
            if len(ord_expr) == 1 and ord_expr[0][0] in ("WORD", "QIDENT"):
                ident = _normalize_ident_tok(ord_expr[0])
                alias_matches = [idx for idx, (_etoks, al) in enumerate(target_items) if al == ident]
                if len(alias_matches) == 1:
                    resolved_col = alias_matches[0]
                elif len(alias_matches) == 0 and not has_top_level_setop:
                    expr_matches = [idx for idx, (etoks, _al) in enumerate(target_items) if etoks == ord_expr]
                    if len(expr_matches) == 1:
                        resolved_col = expr_matches[0]
            elif not has_top_level_setop:
                expr_matches = [idx for idx, (etoks, _al) in enumerate(target_items) if etoks == ord_expr]
                if len(expr_matches) == 1:
                    resolved_col = expr_matches[0]

        if resolved_col is None:
            break
        leading_cols.append(resolved_col)

    return leading_cols, len(raw_orders)


def _has_nondet_or_custom_collation_hint(sql: str) -> bool:
    low_sql = sql.lower()
    if "collation_nondet" in low_sql or "icu_ci_nondet" in low_sql:
        return True
    toks = _tokenize_sql(sql)
    det_collations = {"c", "posix", "default", "icu_det_und", "ucs_basic"}
    for idx, tk in enumerate(toks):
        if tk == ("WORD", "collate") and idx + 1 < len(toks):
            nxt = toks[idx + 1]
            # Handle optional schema qualification e.g. COLLATE rq.icu_det_und
            if idx + 3 < len(toks) and toks[idx + 2] == ("OP", "."):
                cname = _normalize_ident_tok(toks[idx + 3]).lower()
            else:
                cname = _normalize_ident_tok(nxt).lower()
            if cname not in det_collations:
                return True
    return False


def _verify_order_by_tie_keys(
    sql: str,
    pg_rows: Sequence[tuple[Optional[str], ...]],
    yaap_rows: Sequence[tuple[Optional[str], ...]],
    col_type_oids: tuple[int, ...] = (),
    numeric_mode: str = "strict",
) -> tuple[bool, str]:
    """Verify that resolved leading ORDER BY key columns match row-by-row.

    Any difference in a projected leading ORDER BY key proves the row permutation
    is NOT a tie-break difference, catching inverted/misordered sorts as WRONG_RESULT.
    """
    if not pg_rows or not yaap_rows:
        return True, ""
    num_cols = len(pg_rows[0])
    leading_cols, _total_keys = _extract_leading_projected_order_cols(sql, num_cols)
    if not leading_cols:
        return True, ""

    allow_ci_tie = _has_nondet_or_custom_collation_hint(sql)
    for row_idx, (r1, r2) in enumerate(zip(pg_rows, yaap_rows)):
        for col_idx in leading_cols:
            if col_idx >= len(r1) or col_idx >= len(r2):
                continue
            oid = col_type_oids[col_idx] if col_idx < len(col_type_oids) else None
            c1, c2 = r1[col_idx], r2[col_idx]
            if cell_values_equal(c1, c2, type_oid=oid, numeric_mode=numeric_mode):
                continue
            if allow_ci_tie and c1 is not None and c2 is not None and c1.strip().casefold() == c2.strip().casefold():
                continue
            return (
                False,
                f"ORDER BY sort-key mismatch at row {row_idx}, col {col_idx}: "
                f"pg={c1!r} vs yaap={c2!r} (pg_row={r1}, yaap_row={r2})",
            )
    return True, ""


def compare_sqlsmith_results(
    pg_rows: Sequence[tuple[Optional[str], ...]],
    yaap_rows: Sequence[tuple[Optional[str], ...]],
    col_type_oids: tuple[int, ...] = (),
    ordered: bool = False,
    numeric_mode: str = "strict",
) -> tuple[bool, str]:
    if len(pg_rows) != len(yaap_rows):
        return (
            False,
            f"row count mismatch: pg={len(pg_rows)} vs yaap={len(yaap_rows)}; "
            f"pg_sample={list(pg_rows[:3])} yaap_sample={list(yaap_rows[:3])}",
        )
    if not pg_rows:
        return True, ""

    def rows_equal(r1: tuple[Optional[str], ...], r2: tuple[Optional[str], ...]) -> bool:
        if len(r1) != len(r2):
            return False
        for i, (c1, c2) in enumerate(zip(r1, r2)):
            oid = col_type_oids[i] if i < len(col_type_oids) else None
            if not cell_values_equal(c1, c2, type_oid=oid, numeric_mode=numeric_mode):
                return False
        return True

    if ordered:
        for i, (r1, r2) in enumerate(zip(pg_rows, yaap_rows)):
            if not rows_equal(r1, r2):
                return False, f"ordered mismatch at row {i}: pg={r1} vs yaap={r2}"
        return True, ""

    s1 = sorted(pg_rows, key=lambda r: _canonical_sort_key(r, col_type_oids))
    s2 = sorted(yaap_rows, key=lambda r: _canonical_sort_key(r, col_type_oids))
    first_mismatch: Optional[tuple[int, tuple[Optional[str], ...], tuple[Optional[str], ...]]] = None
    for i, (r1, r2) in enumerate(zip(s1, s2)):
        if not rows_equal(r1, r2):
            first_mismatch = (i, r1, r2)
            break
    if first_mismatch is None:
        return True, ""

    # Fallback: group exact columns first and sort fuzzy float/bounded-decimal columns
    # monotonically within each exact group so bucket boundaries (e.g. 1.00000049 vs
    # 1.00000051 or bounded-mode 9.9999 vs 10.0001) never drift across payload keys.
    n1 = sorted(pg_rows, key=lambda r: _numeric_aware_sort_key(r, col_type_oids, numeric_mode))
    n2 = sorted(yaap_rows, key=lambda r: _numeric_aware_sort_key(r, col_type_oids, numeric_mode))
    used = [False] * len(n2)
    full_scan = len(n2) <= 2048
    window = len(n2) if full_scan else 512
    for i, r1 in enumerate(n1):
        lo = 0 if full_scan else max(0, i - window)
        hi = len(n2) if full_scan else min(len(n2), i + window + 1)
        matched = False
        for j in range(lo, hi):
            if not used[j] and rows_equal(r1, n2[j]):
                used[j] = True
                matched = True
                break
        if not matched:
            mi, mr1, mr2 = first_mismatch
            return False, f"unordered mismatch at sorted row {mi}: pg={mr1} vs yaap={mr2}"
    return True, ""


# ---------------------------------------------------------------------------
# Dual Session Backends (Psycopg2 persistent connection + Psql fallback)
# ---------------------------------------------------------------------------


@dataclass
class SessionResult:
    ok: bool
    rows: list[tuple[Optional[str], ...]] = field(default_factory=list)
    col_type_oids: tuple[int, ...] = ()
    rowcount: int = -1
    command_tag: str = ""
    truncated: bool = False
    sqlstate: str = ""
    error_msg: str = ""
    timed_out: bool = False
    crashed: bool = False
    hard_hung: bool = False
    backtrace: str = ""
    elapsed_ms: float = 0.0


def _is_timeout_error(sqlstate: str, msg: str) -> bool:
    if sqlstate == "57014" and "statement timeout" in msg.lower():
        return True
    return "canceling statement due to statement timeout" in msg.lower()


def _is_valid_eval_order_error_sqlstate(sqlstate: str) -> bool:
    return bool(sqlstate) and (
        sqlstate.startswith(("22", "21")) or sqlstate in {"42601", "42804", "42846"}
    )


def _is_pg_nondet_collation_error(sqlstate: str, error_msg: str) -> bool:
    """Return True for PG runtime operator-level 0A000 errors on nondeterministic
    collations (ILIKE, regular expressions, substring searches).
    """
    if sqlstate != "0A000" or _has_yaap_engine_error_marker(error_msg):
        return False
    return "nondeterministic collations are not supported" in (error_msg or "").lower()


def _is_pg_indeterminate_collation_error(sqlstate: str, error_msg: str) -> bool:
    """Return True for PG 42P22 indeterminate collation comparison/hashing errors."""
    if sqlstate != "42P22" or _has_yaap_engine_error_marker(error_msg):
        return False
    return "could not determine which collation to use" in (error_msg or "").lower()


def _is_valid_eval_order_error(sqlstate: str, error_msg: str) -> bool:
    if _is_valid_eval_order_error_sqlstate(sqlstate):
        return not _has_yaap_engine_error_marker(error_msg)
    if _is_pg_nondet_collation_error(sqlstate, error_msg):
        return True
    if sqlstate == "0A000":
        return _is_known_pg_data_dependent_0a000(error_msg)
    if sqlstate == "42883":
        low = (error_msg or "").lower()
        return (
            not _has_yaap_engine_error_marker(error_msg)
            and "could not identify a comparison function for type" in low
        )
    if sqlstate == "54000":
        return _is_known_pg_data_dependent_54000(error_msg)
    if sqlstate == "XX000":
        return _is_known_pg_data_dependent_xx000(error_msg)
    return False


def _is_valid_unordered_limit_runtime_error(sqlstate: str, error_msg: str) -> bool:
    """Return True if an error can legitimately appear on only one row subset
    or evaluation order (e.g. unordered LIMIT parallel scan vs sequential scan,
    or empty-subquery/unused-window short-circuiting).

    Includes data/cardinality/format errors, row-driven catalog lookup errors
    (3F000 invalid_schema_name / 42P01 undefined_table / 42704 undefined_object),
    row-driven encoding conversion errors (0A000 from to_ascii on non-ASCII rows),
    and 55000 prerequisite-state errors, while NEVER excusing privilege bypasses
    (42501), resource/cancel errors (53*/57*), or YAAP internal errors.
    """
    if _has_yaap_engine_error_marker(error_msg):
        return False
    if _is_valid_eval_order_error(sqlstate, error_msg):
        return True
    if sqlstate == "0A000":
        return "encoding conversion" in error_msg.lower()
    return sqlstate in {"3D000", "3F000", "42602", "42P01", "42704", "55000"}


def _classify_psycopg_error(
    is_interface_error: bool,
    conn_closed: bool,
    sqlstate: str,
    msg: str,
) -> tuple[bool, bool, bool]:
    """Return (crashed, timed_out, admin_terminated) for a psycopg2 error.

    Do not treat psycopg2.OperationalError itself as a crash: standard PG errors
    such as 55000 (recovery/lastval state) and 57014 (statement timeout) also
    inherit from OperationalError.
    """
    timed_out = _is_timeout_error(sqlstate, msg)
    admin_terminated = sqlstate == "57P01" and "administrator command" in msg.lower()
    crashed = (
        (not timed_out)
        and (not admin_terminated)
        and (conn_closed or is_interface_error or _looks_like_crash(msg))
    )
    return crashed, timed_out, admin_terminated


def _capture_live_hang_backtrace(
    cluster: Optional[DisposablePGCluster],
    backend_pid: Optional[int],
    max_pids: int = 4,
) -> str:
    """Capture live gdb backtraces for a hung backend and its parallel workers."""
    pids: list[tuple[int, str]] = []
    seen: set[int] = set()
    if backend_pid and backend_pid > 0:
        pids.append((backend_pid, "backend"))
        seen.add(backend_pid)

    if cluster is not None and getattr(cluster, "data_dir", None):
        pm_pid_file = Path(cluster.data_dir) / "postmaster.pid"
        if pm_pid_file.is_file():
            try:
                pm_pid = int(pm_pid_file.read_text(encoding="utf-8").splitlines()[0].strip())
                pgrep = subprocess.run(
                    ["pgrep", "-P", str(pm_pid)],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                child_pids = [
                    int(tok)
                    for tok in (pgrep.stdout or "").split()
                    if tok.isdigit() and int(tok) not in seen
                ]
                if child_pids:
                    ps_res = subprocess.run(
                        ["ps", "-o", "pid=,args=", "-p", ",".join(str(p) for p in child_pids)],
                        capture_output=True,
                        text=True,
                        timeout=5,
                    )
                    for line in (ps_res.stdout or "").splitlines():
                        parts = line.strip().split(None, 1)
                        if len(parts) < 2 or not parts[0].isdigit():
                            continue
                        cpid = int(parts[0])
                        args = parts[1]
                        if "parallel worker" in args or "yaap" in args.lower():
                            pids.append((cpid, args[:80]))
                            seen.add(cpid)
                            if len(pids) >= max_pids:
                                break
            except Exception:
                pass

    if not pids:
        return ""

    chunks: list[str] = []
    for pid, role in pids[:max_pids]:
        try:
            gdb = subprocess.run(
                [
                    "gdb",
                    "-batch",
                    "-ex",
                    "set pagination off",
                    "-ex",
                    "thread apply all bt 30",
                    "-p",
                    str(pid),
                ],
                capture_output=True,
                text=True,
                timeout=10,
            )
            out = (gdb.stdout or gdb.stderr or "").strip()
            chunks.append(f"=== pid {pid} ({role}) ===\n{out}")
        except Exception as exc:
            chunks.append(f"=== pid {pid} ({role}) ===\n(gdb failed: {exc})")
    return "\n\n".join(chunks)


class PsycopgSession:
    """Persistent psycopg2 session returning raw PostgreSQL text + exact OIDs."""

    def __init__(
        self,
        conninfo: str,
        session_gucs: dict[str, str],
        cluster: Optional[DisposablePGCluster] = None,
        watchdog_cancel_grace_sec: float = 15.0,
        watchdog_kill_grace_sec: float = 30.0,
    ) -> None:
        self.conninfo = conninfo
        self.session_gucs = dict(session_gucs)
        self.cluster = cluster
        self.watchdog_cancel_grace_sec = watchdog_cancel_grace_sec
        self.watchdog_kill_grace_sec = watchdog_kill_grace_sec
        self.conn = None
        self.connect()

    def connect(self) -> None:
        self.close()
        conn = psycopg2.connect(self.conninfo)
        conn.autocommit = False
        # Register raw-text typecaster on THIS connection so PG special values
        # (infinity timestamps, BC dates, >38-digit numerics) never raise Python converter errors.
        raw_oids = tuple(psycopg2.extensions.string_types.keys())
        if raw_oids:
            raw_caster = psycopg2.extensions.new_type(
                raw_oids, "YAAP_RAW_TEXT", lambda value, cur: value
            )
            psycopg2.extensions.register_type(raw_caster, conn)

        with conn.cursor() as cur:
            cur.execute("SET datestyle = 'ISO, MDY'")
            cur.execute("SET intervalstyle = 'postgres'")
            cur.execute("SET TimeZone = 'UTC'")
            cur.execute("SET extra_float_digits = 0")
            for k, v in self.session_gucs.items():
                cur.execute(f"SET {k} = %s", (v,))
        conn.commit()
        self.conn = conn

    def close(self) -> None:
        if self.conn is not None:
            try:
                self.conn.close()
            except Exception:
                pass
            self.conn = None

    def _ensure_connected(self) -> None:
        if self.conn is None or self.conn.closed:
            self.connect()

    def _execute_bytes_fallback(self, stmt: str, timeout_ms: int, t0: float) -> SessionResult:
        with self.conn.cursor() as cur:
            psycopg2.extensions.register_type(psycopg2.extensions.BYTES, cur)
            cur.execute(f"SET LOCAL statement_timeout = {int(timeout_ms)}")
            cur.execute(stmt)
            elapsed = (time.monotonic() - t0) * 1000.0
            if cur.description is not None:
                oids = tuple(int(d.type_code) for d in cur.description)
                fetched = cur.fetchmany(MAX_COMPARE_ROWS + 1)
                truncated = len(fetched) > MAX_COMPARE_ROWS
                rows = [
                    tuple(
                        c.decode("utf-8", errors="backslashreplace")
                        if isinstance(c, (bytes, bytearray, memoryview))
                        else c
                        for c in r
                    )
                    for r in fetched[:MAX_COMPARE_ROWS]
                ]
                res = SessionResult(
                    ok=True,
                    rows=rows,
                    col_type_oids=oids,
                    rowcount=cur.rowcount,
                    command_tag=cur.statusmessage or "",
                    truncated=truncated,
                    elapsed_ms=elapsed,
                )
            else:
                res = SessionResult(
                    ok=True,
                    rows=[],
                    col_type_oids=(),
                    rowcount=cur.rowcount,
                    command_tag=cur.statusmessage or "",
                    truncated=False,
                    elapsed_ms=elapsed,
                )
        self.conn.rollback()
        return res

    def _execute_core(self, stmt: str, timeout_ms: int, t0: float) -> SessionResult:
        try:
            with self.conn.cursor() as cur:
                cur.execute(f"SET LOCAL statement_timeout = {int(timeout_ms)}")
                cur.execute(stmt)
                elapsed = (time.monotonic() - t0) * 1000.0
                if cur.description is not None:
                    oids = tuple(int(d.type_code) for d in cur.description)
                    fetched = cur.fetchmany(MAX_COMPARE_ROWS + 1)
                    truncated = len(fetched) > MAX_COMPARE_ROWS
                    rows = [tuple(r) for r in fetched[:MAX_COMPARE_ROWS]]
                    res = SessionResult(
                        ok=True,
                        rows=rows,
                        col_type_oids=oids,
                        rowcount=cur.rowcount,
                        command_tag=cur.statusmessage or "",
                        truncated=truncated,
                        elapsed_ms=elapsed,
                    )
                else:
                    res = SessionResult(
                        ok=True,
                        rows=[],
                        col_type_oids=(),
                        rowcount=cur.rowcount,
                        command_tag=cur.statusmessage or "",
                        truncated=False,
                        elapsed_ms=elapsed,
                    )
            self.conn.rollback()
            return res
        except UnicodeDecodeError:
            if self.conn is not None and not self.conn.closed:
                self.conn.rollback()
            try:
                return self._execute_bytes_fallback(stmt, timeout_ms, t0)
            except psycopg2.Error as exc2:
                elapsed = (time.monotonic() - t0) * 1000.0
                msg = str(exc2).strip()
                sqlstate = getattr(exc2, "pgcode", None) or _extract_sqlstate(msg)
                conn_closed = (self.conn is None) or bool(self.conn.closed)
                is_interface_error = isinstance(exc2, psycopg2.InterfaceError)
                crashed, timed_out, admin_terminated = _classify_psycopg_error(
                    is_interface_error=is_interface_error,
                    conn_closed=conn_closed,
                    sqlstate=sqlstate,
                    msg=msg,
                )
                if admin_terminated:
                    self.close()
                elif self.conn is not None and not self.conn.closed:
                    try:
                        self.conn.rollback()
                    except Exception:
                        crashed = True
                return SessionResult(
                    ok=False,
                    sqlstate=sqlstate,
                    error_msg=msg,
                    timed_out=timed_out,
                    crashed=crashed,
                    elapsed_ms=elapsed,
                )
        except psycopg2.Error as exc:
            elapsed = (time.monotonic() - t0) * 1000.0
            msg = str(exc).strip()
            sqlstate = getattr(exc, "pgcode", None) or _extract_sqlstate(msg)
            conn_closed = (self.conn is None) or bool(self.conn.closed)
            is_interface_error = isinstance(exc, psycopg2.InterfaceError)
            crashed, timed_out, admin_terminated = _classify_psycopg_error(
                is_interface_error=is_interface_error,
                conn_closed=conn_closed,
                sqlstate=sqlstate,
                msg=msg,
            )
            if admin_terminated:
                self.close()
            elif self.conn is not None and not self.conn.closed:
                try:
                    self.conn.rollback()
                except Exception:
                    crashed = True
            return SessionResult(
                ok=False,
                sqlstate=sqlstate,
                error_msg=msg,
                timed_out=timed_out,
                crashed=crashed,
                elapsed_ms=elapsed,
            )

    def _watchdog_kill_backend(self, backend_pid: Optional[int]) -> str:
        """Capture live backtrace and SIGKILL a hung backend to unblock execute()."""
        bt = _capture_live_hang_backtrace(self.cluster, backend_pid)
        if backend_pid and backend_pid > 0:
            try:
                os.kill(backend_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except Exception:
                pass
        return bt

    def execute(self, sql: str, timeout_ms: int = 5000, explain: bool = False) -> SessionResult:
        self._ensure_connected()
        stmt = f"EXPLAIN (COSTS OFF) {sql}" if explain else sql
        t0 = time.monotonic()

        conn_ref = self.conn
        backend_pid: Optional[int] = None
        if conn_ref is not None and not conn_ref.closed and hasattr(conn_ref, "get_backend_pid"):
            try:
                backend_pid = int(conn_ref.get_backend_pid())
            except Exception:
                backend_pid = None

        cancel_sec = max((timeout_ms / 1000.0) + self.watchdog_cancel_grace_sec, self.watchdog_cancel_grace_sec)
        kill_sec = max((timeout_ms / 1000.0) + self.watchdog_kill_grace_sec, cancel_sec + 0.05)

        wd_lock = threading.Lock()
        kill_done = threading.Event()
        wd_state: dict[str, object] = {"done": False, "hard_hung": False, "backtrace": ""}

        def _on_cancel() -> None:
            with wd_lock:
                if wd_state["done"]:
                    return
            try:
                if conn_ref is not None and not conn_ref.closed:
                    conn_ref.cancel()
            except Exception:
                pass

        def _on_hard_kill() -> None:
            with wd_lock:
                if wd_state["done"]:
                    return
                wd_state["hard_hung"] = True
            try:
                bt = self._watchdog_kill_backend(backend_pid)
                wd_state["backtrace"] = bt
            finally:
                kill_done.set()

        cancel_timer = threading.Timer(cancel_sec, _on_cancel)
        kill_timer = threading.Timer(kill_sec, _on_hard_kill)
        cancel_timer.daemon = True
        kill_timer.daemon = True
        cancel_timer.start()
        kill_timer.start()

        res: Optional[SessionResult] = None
        try:
            res = self._execute_core(stmt, timeout_ms, t0)
        except Exception as exc:
            elapsed = (time.monotonic() - t0) * 1000.0
            with wd_lock:
                was_hard_hung = bool(wd_state["hard_hung"])
            if not was_hard_hung:
                raise
            res = SessionResult(
                ok=False,
                error_msg=str(exc).strip(),
                timed_out=True,
                hard_hung=True,
                elapsed_ms=elapsed,
            )
        finally:
            with wd_lock:
                wd_state["done"] = True
                was_hard_hung = bool(wd_state["hard_hung"])
            cancel_timer.cancel()
            kill_timer.cancel()
            if was_hard_hung:
                kill_done.wait(timeout=15.0)

        if was_hard_hung:
            elapsed = (time.monotonic() - t0) * 1000.0
            self.close()
            return SessionResult(
                ok=False,
                timed_out=True,
                crashed=False,
                hard_hung=True,
                error_msg=(
                    f"client-side hang watchdog killed stuck backend pid={backend_pid} "
                    f"after {elapsed / 1000.0:.1f}s (statement_timeout={timeout_ms}ms ignored)"
                ),
                backtrace=str(wd_state["backtrace"]),
                elapsed_ms=elapsed,
            )
        assert res is not None
        if (
            not explain
            and "advisory" in sql.lower()
            and self.conn is not None
            and not self.conn.closed
        ):
            try:
                with self.conn.cursor() as cur:
                    cur.execute("SELECT pg_catalog.pg_advisory_unlock_all()")
                self.conn.commit()
            except Exception:
                try:
                    self.conn.rollback()
                except Exception:
                    pass
        return res


class PsqlSession:
    """Subprocess psql fallback when psycopg2 is unavailable."""

    def __init__(
        self,
        cluster: DisposablePGCluster,
        session_gucs: dict[str, str],
        user: str = FUZZ_DB_USER,
    ) -> None:
        self.cluster = cluster
        self.session_gucs = dict(session_gucs)
        self.user = user

    def connect(self) -> None:
        pass

    def close(self) -> None:
        pass

    def execute(self, sql: str, timeout_ms: int = 5000, explain: bool = False) -> SessionResult:
        clean = sql.strip().rstrip(";")
        if explain:
            clean = f"EXPLAIN (COSTS OFF) {clean}"
        marker_begin = "__YAAP_SQLSMITH_BEGIN__"
        marker_end = "__YAAP_SQLSMITH_END__"
        lines = [
            "\\set VERBOSITY verbose",
            f"\\pset null '{NULL_SENTINEL}'",
            f"\\pset fieldsep '{FIELD_SEP}'",
            f"\\pset recordsep '{ROW_SEP}'",
            "\\pset tuples_only on",
            "\\pset format unaligned",
            "\\pset footer off",
            "SET datestyle = 'ISO, MDY';",
            "SET intervalstyle = 'postgres';",
            "SET TimeZone = 'UTC';",
            "SET extra_float_digits = 0;",
        ]
        if not self.cluster.shared_preload:
            lines.append(f"LOAD '{self.cluster.yaap_lib}';")
        for k, v in self.session_gucs.items():
            escaped_v = str(v).replace("'", "''")
            lines.append(f"SET {k} = '{escaped_v}';")
        lines.extend(
            [
                "BEGIN;",
                f"SET LOCAL statement_timeout = {int(timeout_ms)};",
                f"\\echo {marker_begin}",
                f"{clean};",
                f"\\echo {marker_end}",
                "ROLLBACK;",
            ]
        )
        script = "\n".join(lines) + "\n"
        cmd = self.cluster.psql_base_cmd(user=self.user) + ["-q"]
        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                cmd,
                input=script.encode("utf-8", errors="surrogateescape"),
                capture_output=True,
                timeout=(timeout_ms / 1000.0) + 10.0,
            )
        except subprocess.TimeoutExpired as exc:
            elapsed = (time.monotonic() - t0) * 1000.0
            err_raw = exc.stderr
            err_txt = (
                err_raw.decode("utf-8", errors="backslashreplace")
                if isinstance(err_raw, (bytes, bytearray))
                else (err_raw or "subprocess timed out")
            )
            return SessionResult(
                ok=False,
                error_msg=err_txt,
                timed_out=True,
                elapsed_ms=elapsed,
            )

        elapsed = (time.monotonic() - t0) * 1000.0
        stderr_txt = proc.stderr.decode("utf-8", errors="backslashreplace")
        stdout_txt = proc.stdout.decode("utf-8", errors="backslashreplace")
        sqlstate = _extract_sqlstate(stderr_txt)
        crashed = _looks_like_crash(stderr_txt)
        timed_out = _is_timeout_error(sqlstate, stderr_txt)
        if proc.returncode != 0:
            return SessionResult(
                ok=False,
                sqlstate=sqlstate,
                error_msg=stderr_txt.strip(),
                timed_out=timed_out,
                crashed=crashed,
                elapsed_ms=elapsed,
            )

        payload = stdout_txt
        b_idx = payload.find(marker_begin + "\n")
        if b_idx != -1:
            payload = payload[b_idx + len(marker_begin) + 1 :]
        e_idx = payload.find("\n" + marker_end)
        if e_idx != -1:
            payload = payload[:e_idx]
        elif payload.endswith(marker_end + "\n"):
            payload = payload[: -(len(marker_end) + 1)]
        if payload.endswith("\n"):
            payload = payload[:-1]

        rows: list[tuple[Optional[str], ...]] = []
        truncated = False
        if payload:
            raw_rows = payload.split(ROW_SEP)
            if raw_rows and raw_rows[-1] == "":
                raw_rows.pop()
            if len(raw_rows) > MAX_COMPARE_ROWS:
                truncated = True
                raw_rows = raw_rows[:MAX_COMPARE_ROWS]
            for rr in raw_rows:
                rows.append(tuple(None if c == NULL_SENTINEL else c for c in rr.split(FIELD_SEP)))

        return SessionResult(
            ok=True,
            rows=rows,
            col_type_oids=(),
            rowcount=len(rows) if rows else -1,
            truncated=truncated,
            elapsed_ms=elapsed,
        )


# ---------------------------------------------------------------------------
# Crash Capture, Fingerprinting & Structural SQL Minimization
# ---------------------------------------------------------------------------


def capture_crash_artifacts(
    core_dir: Optional[Path],
    pg_bin: Path,
    seen_cores: set[Path],
    cluster: DisposablePGCluster,
) -> tuple[str, str]:
    """Extract gdb backtrace from any newly dumped core file and read PG log tail."""
    backtrace = ""
    if core_dir and core_dir.is_dir():
        # Wait up to 3.0s for the kernel to create the core dump, then verify size stability
        new_cores: list[Path] = []
        for _ in range(30):
            candidates = sorted(
                (p for p in core_dir.iterdir() if p.is_file() and p not in seen_cores),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if candidates:
                new_cores = candidates
                break
            time.sleep(0.1)

        postgres_bin = str(pg_bin / "postgres")
        for core_path in new_cores:
            seen_cores.add(core_path)
            if not backtrace:
                prev_size = -1
                for _ in range(30):
                    try:
                        cur_size = core_path.stat().st_size
                    except OSError:
                        break
                    if cur_size > 0 and cur_size == prev_size:
                        break
                    prev_size = cur_size
                    time.sleep(0.15)
                try:
                    gdb = subprocess.run(
                        [
                            "gdb",
                            "-batch",
                            "-ex",
                            "set pagination off",
                            "-ex",
                            "bt 40",
                            "-ex",
                            "thread apply all bt",
                            postgres_bin,
                            str(core_path),
                        ],
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )
                    backtrace = (gdb.stdout or gdb.stderr or "").strip()
                except Exception as exc:
                    backtrace = f"(gdb failed: {exc})"
            # Delete raw core dumps immediately to avoid filling CI runner disk
            core_path.unlink(missing_ok=True)

    pg_log_tail = cluster.read_log_tail(120)
    return backtrace, pg_log_tail


def _extract_explain_skeleton(explain_text: str) -> str:
    ops: list[str] = []
    for line in explain_text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("->"):
            s = s[2:].strip()
        if s.startswith(("Planner:", "Compiled Pipelines", "Execution", "Deform", "JIT")):
            continue
        op_name = s.split("(", 1)[0].strip()
        if op_name and not op_name.startswith(("Filter:", "Output:", "Hash Cond:", "Join Filter:", "Sort Key:", "Group Key:", "Index Cond:", "Recheck Cond:")):
            ops.append(op_name)
    return " -> ".join(ops[:12]) if ops else "unknown_plan"


def _normalize_error_template(err: str) -> str:
    first_line = ""
    for line in err.splitlines():
        s = line.strip()
        if s:
            first_line = s
            break
    first_line = re.sub(r"\"[^\"]+\"", "\"<id>\"", first_line)
    first_line = re.sub(r"'[^']+'", "'<lit>'", first_line)
    first_line = re.sub(r"\b\d+\b", "<n>", first_line)
    return first_line[:160]


def _extract_crash_signature(backtrace: str, pg_log_tail: str) -> str:
    for line in pg_log_tail.splitlines():
        if "TRAP:" in line or "FailedAssertion" in line:
            clean = re.sub(r"^.*?(TRAP:|FailedAssertion)", r"\1", line).strip()
            return clean[:180]

    frames: list[str] = []
    skip_funcs = {
        "__GI_raise",
        "__GI_abort",
        "abort",
        "raise",
        "__pthread_kill_implementation",
        "pthread_kill",
        "ExceptionalCondition",
        "errfinish",
        "__assert_fail",
    }
    for line in backtrace.splitlines():
        m = re.match(r"^#\d+\s+(?:0x[0-9a-fA-F]+\s+in\s+)?([^\s(]+)", line.strip())
        if not m:
            continue
        fn = m.group(1)
        if fn in skip_funcs or fn.startswith(("__libc", "libc.so", "??")):
            continue
        frames.append(fn)
        if len(frames) >= 3:
            break
    if frames:
        return " | ".join(frames)[:180]

    for line in reversed(pg_log_tail.splitlines()):
        if any(k in line for k in ("terminated by signal", "Segmentation fault", "AddressSanitizer", "UndefinedBehaviorSanitizer")):
            return re.sub(r"\bPID \d+\b", "PID <n>", line).strip()[:180]
    return "backend_crash"


def compute_bug_fingerprint(
    status: str,
    actual_path: str,
    pg_sqlstate: str = "",
    yaap_sqlstate: str = "",
    yaap_error: str = "",
    explain_text: str = "",
    backtrace: str = "",
    pg_log_tail: str = "",
) -> tuple[str, str]:
    """Return (12-char sha256 fingerprint, human-readable summary)."""
    if status == BUG_CRASH:
        sig = _extract_crash_signature(backtrace, pg_log_tail)
        key = f"{status}|{actual_path}|{sig}"
        summary = sig
    elif status in (BUG_INTERNAL_ERROR, BUG_ERROR_MISMATCH):
        tmpl = _normalize_error_template(yaap_error)
        key = f"{status}|{actual_path}|{pg_sqlstate}|{yaap_sqlstate}|{tmpl}"
        summary = f"pg={pg_sqlstate or 'OK'} yaap={yaap_sqlstate or 'OK'} {tmpl}"
    elif status == BUG_HANG_TIMEOUT and (not explain_text.strip()) and backtrace:
        sig = _extract_crash_signature(backtrace, pg_log_tail)
        key = f"{status}|{actual_path}|{sig}"
        summary = f"{actual_path}: {sig}"
    else:
        skel = _extract_explain_skeleton(explain_text)
        key = f"{status}|{actual_path}|{skel}"
        summary = f"{actual_path}: {skel}"

    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]
    return digest, summary[:160]


def _find_top_level_keyword(sql: str, keyword_re: str, start: int = 0) -> Optional[re.Match[str]]:
    """Find a regex match at paren depth 0 outside strings and comments."""
    depth = 0
    state = "NORMAL"
    block_depth = 0
    dollar_tag = ""
    i = 0
    n = len(sql)
    top_mask = [False] * n
    while i < n:
        ch = sql[i]
        if state == "NORMAL":
            if ch == "'":
                state = "SINGLE"
                i += 1
            elif ch == '"':
                state = "DOUBLE"
                i += 1
            elif ch == "-" and i + 1 < n and sql[i + 1] == "-":
                nl = sql.find("\n", i)
                i = n if nl == -1 else nl + 1
            elif ch == "/" and i + 1 < n and sql[i + 1] == "*":
                block_depth = 1
                state = "BLOCK"
                i += 2
            elif ch == "$":
                tag = _match_dollar_tag(sql, i)
                if tag:
                    dollar_tag = tag
                    state = "DOLLAR"
                    i += len(tag)
                else:
                    top_mask[i] = (depth == 0)
                    i += 1
            else:
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth = max(0, depth - 1)
                else:
                    top_mask[i] = (depth == 0)
                i += 1
        elif state == "SINGLE":
            if ch == "'":
                if i + 1 < n and sql[i + 1] == "'":
                    i += 2
                    continue
                state = "NORMAL"
            i += 1
        elif state == "DOUBLE":
            if ch == '"':
                if i + 1 < n and sql[i + 1] == '"':
                    i += 2
                    continue
                state = "NORMAL"
            i += 1
        elif state == "BLOCK":
            if sql[i : i + 2] == "/*":
                block_depth += 1
                i += 2
            elif sql[i : i + 2] == "*/":
                block_depth -= 1
                i += 2
                if block_depth <= 0:
                    state = "NORMAL"
            else:
                i += 1
        elif state == "DOLLAR":
            if sql.startswith(dollar_tag, i):
                i += len(dollar_tag)
                dollar_tag = ""
                state = "NORMAL"
            else:
                i += 1

    pat = re.compile(keyword_re, flags=re.IGNORECASE)
    for m in pat.finditer(sql, start):
        if m.start() < n and top_mask[m.start()]:
            return m
    return None


def _split_top_level_and(text: str) -> list[str]:
    """Split a pure top-level WHERE conjunction at top-level AND (ignoring AND
    inside parens, strings, comments, CASE..END, or BETWEEN..AND). Returns []
    if any top-level OR is present, since OR has lower precedence than AND."""
    parts: list[str] = []
    depth = 0
    case_depth = 0
    between_pending = False
    state = "NORMAL"
    block_depth = 0
    dollar_tag = ""
    i = 0
    n = len(text)
    cur_start = 0

    while i < n:
        ch = text[i]
        if state == "NORMAL":
            if ch == "'":
                state = "SINGLE"
                i += 1
                continue
            if ch == '"':
                state = "DOUBLE"
                i += 1
                continue
            if ch == "-" and i + 1 < n and text[i + 1] == "-":
                nl = text.find("\n", i)
                i = n if nl == -1 else nl + 1
                continue
            if ch == "/" and i + 1 < n and text[i + 1] == "*":
                block_depth = 1
                state = "BLOCK"
                i += 2
                continue
            if ch == "$":
                tag = _match_dollar_tag(text, i)
                if tag:
                    dollar_tag = tag
                    state = "DOLLAR"
                    i += len(tag)
                    continue
            if ch == "(":
                depth += 1
                i += 1
                continue
            if ch == ")":
                depth = max(0, depth - 1)
                i += 1
                continue
            if ch.isalpha() or ch == "_":
                wstart = i
                while i < n and (text[i].isalnum() or text[i] in "_$"):
                    i += 1
                word = text[wstart:i].lower()
                if depth == 0:
                    if word == "case":
                        case_depth += 1
                    elif word == "end" and case_depth > 0:
                        case_depth -= 1
                    elif case_depth == 0:
                        if word == "or":
                            return []
                        if word == "between":
                            between_pending = True
                        elif word == "and":
                            if between_pending:
                                between_pending = False
                            else:
                                piece = text[cur_start:wstart].strip()
                                if piece:
                                    parts.append(piece)
                                cur_start = i
                continue
            i += 1
        elif state == "SINGLE":
            if ch == "'":
                if i + 1 < n and text[i + 1] == "'":
                    i += 2
                    continue
                state = "NORMAL"
            i += 1
        elif state == "DOUBLE":
            if ch == '"':
                if i + 1 < n and text[i + 1] == '"':
                    i += 2
                    continue
                state = "NORMAL"
            i += 1
        elif state == "BLOCK":
            if text[i : i + 2] == "/*":
                block_depth += 1
                i += 2
            elif text[i : i + 2] == "*/":
                block_depth -= 1
                i += 2
                if block_depth <= 0:
                    state = "NORMAL"
            else:
                i += 1
        elif state == "DOLLAR":
            if text.startswith(dollar_tag, i):
                i += len(dollar_tag)
                dollar_tag = ""
                state = "NORMAL"
            else:
                i += 1

    tail = text[cur_start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _split_top_level(text: str, sep_pattern: Optional[str] = None, sep_char: Optional[str] = None) -> list[tuple[int, int]]:
    """Return slice spans (start, end) splitting `text` at top-level delimiter."""
    spans: list[tuple[int, int]] = []
    depth = 0
    state = "NORMAL"
    block_depth = 0
    dollar_tag = ""
    i = 0
    n = len(text)
    cur_start = 0
    sep_re = re.compile(sep_pattern, flags=re.IGNORECASE) if sep_pattern else None

    while i < n:
        ch = text[i]
        if state == "NORMAL":
            if ch == "'":
                state = "SINGLE"
                i += 1
                continue
            if ch == '"':
                state = "DOUBLE"
                i += 1
                continue
            if ch == "-" and i + 1 < n and text[i + 1] == "-":
                nl = text.find("\n", i)
                i = n if nl == -1 else nl + 1
                continue
            if ch == "/" and i + 1 < n and text[i + 1] == "*":
                block_depth = 1
                state = "BLOCK"
                i += 2
                continue
            if ch == "$":
                tag = _match_dollar_tag(text, i)
                if tag:
                    dollar_tag = tag
                    state = "DOLLAR"
                    i += len(tag)
                    continue
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth = max(0, depth - 1)
            elif depth == 0:
                if sep_char and ch == sep_char:
                    spans.append((cur_start, i))
                    cur_start = i + 1
                    i += 1
                    continue
                if sep_re:
                    m = sep_re.match(text, i)
                    if m:
                        spans.append((cur_start, m.start()))
                        cur_start = m.end()
                        i = m.end()
                        continue
            i += 1
        elif state == "SINGLE":
            if ch == "'":
                if i + 1 < n and text[i + 1] == "'":
                    i += 2
                    continue
                state = "NORMAL"
            i += 1
        elif state == "DOUBLE":
            if ch == '"':
                if i + 1 < n and text[i + 1] == '"':
                    i += 2
                    continue
                state = "NORMAL"
            i += 1
        elif state == "BLOCK":
            if text[i : i + 2] == "/*":
                block_depth += 1
                i += 2
            elif text[i : i + 2] == "*/":
                block_depth -= 1
                i += 2
                if block_depth <= 0:
                    state = "NORMAL"
            else:
                i += 1
        elif state == "DOLLAR":
            if text.startswith(dollar_tag, i):
                i += len(dollar_tag)
                dollar_tag = ""
                state = "NORMAL"
            else:
                i += 1

    spans.append((cur_start, n))
    return spans


def _sql_reduction_candidates(sql: str) -> list[str]:
    """Generate structurally simpler SQL candidates preserving validity."""
    cands: list[str] = []
    s = sql.strip().rstrip(";")

    # 1. Drop trailing optional top-level clauses
    for kw in (
        r"\bFOR\s+(?:UPDATE|NO\s+KEY\s+UPDATE|SHARE|KEY\s+SHARE)\b",
        r"\bOFFSET\s+",
        r"\bLIMIT\s+",
        r"\bORDER\s+BY\b",
        r"\bHAVING\b",
    ):
        m = _find_top_level_keyword(s, kw)
        if m:
            # Cut up to next major trailing clause or end
            tail_m = _find_top_level_keyword(
                s,
                r"\b(?:ORDER\s+BY|LIMIT|OFFSET|FETCH\s+(?:FIRST|NEXT)|FOR\s+(?:UPDATE|NO\s+KEY\s+UPDATE|SHARE|KEY\s+SHARE))\b",
                start=m.end(),
            )
            cut_end = tail_m.start() if tail_m else len(s)
            cand = (s[: m.start()] + " " + s[cut_end:]).strip()
            if cand and cand != s:
                cands.append(cand)

    # 2. Drop or reduce top-level WHERE clause
    mw = _find_top_level_keyword(s, r"\bWHERE\b")
    if mw:
        after_w = _find_top_level_keyword(
            s,
            r"\b(?:GROUP\s+BY|HAVING|WINDOW|UNION|INTERSECT|EXCEPT|ORDER\s+BY|LIMIT|OFFSET|FETCH|FOR\s+(?:UPDATE|SHARE)|RETURNING)\b",
            start=mw.end(),
        )
        w_end = after_w.start() if after_w else len(s)
        where_body = s[mw.end() : w_end]
        no_where = (s[: mw.start()] + " " + s[w_end:]).strip()
        if no_where:
            cands.append(no_where)
        for sep_re in (r"\s+AND\s+", r"\s+OR\s+"):
            parts_spans = _split_top_level(where_body, sep_pattern=sep_re)
            if len(parts_spans) > 1:
                joiner = " AND " if "AND" in sep_re else " OR "
                parts = [where_body[a:b].strip() for a, b in parts_spans]
                for i in range(len(parts)):
                    reduced = joiner.join(parts[:i] + parts[i + 1 :])
                    cands.append((s[: mw.end()] + " " + reduced + " " + s[w_end:]).strip())

    # 3. Shrink top-level SELECT target list
    ms = _find_top_level_keyword(s, r"\bSELECT\b(?:\s+DISTINCT\b)?")
    mf = _find_top_level_keyword(s, r"\bFROM\b", start=ms.end()) if ms else None
    if ms and mf:
        proj = s[ms.end() : mf.start()]
        col_spans = _split_top_level(proj, sep_char=",")
        if len(col_spans) > 1:
            cols = [proj[a:b].strip() for a, b in col_spans]
            for i in range(len(cols)):
                reduced_proj = ", ".join(cols[:i] + cols[i + 1 :])
                cands.append((s[: ms.end()] + " " + reduced_proj + " " + s[mf.start() :]).strip())

    # 4. Simplify CTEs in WITH clause (drop individual CTEs or unwrap final query)
    mwith = _find_top_level_keyword(s, r"\bWITH\b(?:\s+RECURSIVE\b)?")
    if mwith and mwith.start() == 0:
        mbody = _find_top_level_keyword(s, r"\b(?:SELECT|INSERT|UPDATE|DELETE|MERGE)\b", start=mwith.end())
        if mbody:
            cands.append(s[mbody.start() :].strip())
            cte_block = s[mwith.end() : mbody.start()]
            cte_spans = _split_top_level(cte_block, sep_char=",")
            if len(cte_spans) > 1:
                ctes = [cte_block[a:b].strip() for a, b in cte_spans]
                for i in range(len(ctes)):
                    reduced_ctes = ", ".join(ctes[:i] + ctes[i + 1 :])
                    cands.append(f"WITH {reduced_ctes} {s[mbody.start():]}".strip())

    # 5. Simplify parenthesized subexpressions -> NULL / true / 1
    paren_spans: list[tuple[int, int]] = []
    stack: list[int] = []
    state = "NORMAL"
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if state == "NORMAL":
            if ch == "'":
                state = "SINGLE"
            elif ch == '"':
                state = "DOUBLE"
            elif ch == "(":
                stack.append(i)
            elif ch == ")" and stack:
                start_idx = stack.pop()
                if i - start_idx > 12:
                    paren_spans.append((start_idx, i + 1))
        elif state == "SINGLE" and ch == "'":
            if i + 1 < n and s[i + 1] == "'":
                i += 1
            else:
                state = "NORMAL"
        elif state == "DOUBLE" and ch == '"':
            if i + 1 < n and s[i + 1] == '"':
                i += 1
            else:
                state = "NORMAL"
        i += 1

    # Prioritize medium-to-large parenthesized chunks (up to 6 candidates)
    paren_spans.sort(key=lambda ab: ab[1] - ab[0], reverse=True)
    for a, b in paren_spans[:4]:
        for repl in ("NULL", "true", "1"):
            cand = (s[:a] + repl + s[b:]).strip()
            if len(cand) < len(s):
                cands.append(cand)

    # Deduplicate and normalize whitespace slightly only as last candidate
    compact = " ".join(s.split())
    if len(compact) < len(s):
        cands.append(compact)

    seen: set[str] = set()
    uniq: list[str] = []
    for c in cands:
        if c not in seen and len(c) < len(s):
            seen.add(c)
            uniq.append(c)
    return uniq


class _SqlreduceBudgetExceeded(Exception):
    """Raised internally when AST reduction reaches its probe or time limit."""


def minimize_with_sqlreduce(
    sql: str,
    repro_fn: Callable[[str], bool],
    max_probes: int = 200,
    max_seconds: float = 45.0,
    sqlreduce_mod=None,
    pglast_mod=None,
    raw_stream_cls=None,
) -> Optional[str]:
    """Minimize SQL using credativ/sqlreduce (pglast AST) with differential oracle callback."""
    sr = _sqlreduce_mod if sqlreduce_mod is None else sqlreduce_mod
    pg = pglast if pglast_mod is None else pglast_mod
    rs_cls = RawStream if raw_stream_cls is None else raw_stream_cls
    if sr is None or pg is None or rs_cls is None:
        return None

    try:
        parsetree = pg.parse_sql(sql)
        regenerated = rs_cls()(parsetree)
    except Exception:
        return None

    if not regenerated or not repro_fn(regenerated):
        return None

    state = {
        "called": 0,
        "database": "",
        "debug": False,
        "expected_error": "__YAAP_REPRO__",
        "parsetree": parsetree,
        "regenerated_query": regenerated,
        "seen": {regenerated},
        "terminal": False,
        "timeout": "5000ms",
        "use_sqlstate": False,
        "verbose": False,
    }

    probes = 0
    deadline = time.monotonic() + max_seconds
    orig_run_query = getattr(sr, "run_query", None)

    def _budgeted_run_query(_state, cand_query: str) -> str:
        nonlocal probes
        if probes >= max_probes or time.monotonic() >= deadline:
            raise _SqlreduceBudgetExceeded()
        probes += 1
        return "__YAAP_REPRO__" if repro_fn(cand_query) else "__NO_REPRO__"

    sr.run_query = _budgeted_run_query
    try:
        sr.reduce_loop(state)
    except (_SqlreduceBudgetExceeded, Exception):
        # Preserve the last verified reduced parsetree even on budget stop or AST quirks
        pass
    finally:
        if orig_run_query is not None:
            sr.run_query = orig_run_query

    try:
        reduced = rs_cls()(state["parsetree"]).strip().rstrip(";")
    except Exception:
        return None
    return reduced or None


def minimize_sqlsmith_query(
    sql: str,
    repro_fn: Callable[[str], bool],
    max_probes: int = 35,
    max_seconds: float = 15.0,
) -> str:
    """Iteratively shrink SQL while preserving bug reproduction."""
    best = sql.strip().rstrip(";")
    deadline = time.monotonic() + max_seconds
    probes = 0
    while probes < max_probes and time.monotonic() < deadline:
        improved = False
        for cand in _sql_reduction_candidates(best):
            if probes >= max_probes or time.monotonic() >= deadline:
                break
            probes += 1
            if repro_fn(cand):
                best = cand
                improved = True
                break
        if not improved:
            break
    return best


# ---------------------------------------------------------------------------
# Differential Runner Core
# ---------------------------------------------------------------------------


@dataclass
class BugRecord:
    fingerprint: str
    status: str
    summary: str
    actual_path: str
    stmt_kind: str
    count: int
    shard: str
    seed: int
    query_index: int
    original_sql: str
    minimized_sql: str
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
    minimizer: str = "none"
    culprit_optimizer_pass: str = ""


@dataclass
class EvalOutcome:
    category: str
    bug_status: Optional[str] = None
    actual_path: str = "unknown"
    detail: str = ""
    pg_sqlstate: str = ""
    yaap_sqlstate: str = ""
    pg_error: str = ""
    yaap_error: str = ""
    explain_text: str = ""
    backtrace: str = ""
    pg_log_tail: str = ""
    intermittent: bool = False


class SqlsmithHarness:
    """Coordinates Oracle & YAAP sessions, crash recovery, dedup, and reporting."""

    def __init__(
        self,
        cluster: DisposablePGCluster,
        pg_bin: Path,
        yaap_gucs: dict[str, str],
        numeric_mode: str = "strict",
        timeout_ms: int = 5000,
        core_dir: Optional[Path] = None,
        shard_name: str = "local",
        seed: int = 0,
        out_dir: Optional[Path] = None,
        max_crashes: int = 200,
        fuzz_user: str = FUZZ_DB_USER,
    ) -> None:
        self.cluster = cluster
        self.pg_bin = pg_bin
        self.yaap_gucs = dict(yaap_gucs)
        self.numeric_mode = numeric_mode
        self.timeout_ms = timeout_ms
        self.core_dir = core_dir
        self.shard_name = shard_name
        self.seed = seed
        self.out_dir = out_dir
        self.max_crashes = max_crashes
        self.fuzz_user = fuzz_user
        self.seen_cores: set[Path] = set()
        if core_dir and core_dir.is_dir():
            self.seen_cores = {p for p in core_dir.iterdir() if p.is_file()}

        self.pg_gucs = {"pg_yaap.enabled": "off"}
        self.yaap_session_gucs = {
            "pg_yaap.enabled": "on",
            "pg_yaap.verify_optimizer": "on",
            **self.yaap_gucs,
        }
        self.pg_session = self._make_session(self.pg_gucs)
        self.yaap_session = self._make_session(self.yaap_session_gucs)

        self.stats: Counter[str] = Counter()
        self.stmt_kinds: Counter[str] = Counter()
        self.bugs_by_fp: dict[str, BugRecord] = {}
        self.consecutive_restart_failures = 0

    def _make_session(self, gucs: dict[str, str]):
        if HAS_PSYCOPG2:
            return PsycopgSession(
                self.cluster.pg_conninfo(user=self.fuzz_user),
                gucs,
                cluster=self.cluster,
            )
        return PsqlSession(self.cluster, gucs, user=self.fuzz_user)

    def close(self) -> None:
        self.pg_session.close()
        self.yaap_session.close()

    def _recover_from_crash(self) -> tuple[str, str]:
        backtrace, pg_log_tail = capture_crash_artifacts(
            self.core_dir, self.pg_bin, self.seen_cores, self.cluster
        )
        self.pg_session.close()
        self.yaap_session.close()
        try:
            self.cluster.restart(immediate=True)
            self.pg_session = self._make_session(self.pg_gucs)
            self.yaap_session = self._make_session(self.yaap_session_gucs)
            self.consecutive_restart_failures = 0
        except Exception as exc:
            self.consecutive_restart_failures += 1
            pg_log_tail = f"{pg_log_tail}\n[harness restart error]: {exc}"
        return backtrace, pg_log_tail

    def _recheck_pg_deterministic(self, sql: str, first: SessionResult, ordered: bool) -> bool:
        second = self.pg_session.execute(sql, timeout_ms=self.timeout_ms, explain=False)
        if second.crashed or second.timed_out:
            return False
        if first.ok != second.ok:
            return False
        if not first.ok:
            return first.sqlstate == second.sqlstate
        if first.truncated != second.truncated:
            return False
        if first.truncated and second.truncated:
            return True
        if not first.rows and not second.rows and first.col_type_oids == () and second.col_type_oids == ():
            return first.rowcount == second.rowcount
        eq, _ = compare_sqlsmith_results(
            first.rows,
            second.rows,
            col_type_oids=first.col_type_oids,
            ordered=ordered,
            numeric_mode=self.numeric_mode,
        )
        return eq

    def _probe_pg_empty_base_or_filter(self, sql: str) -> bool:
        """Return True when PG's FROM source or WHERE filter alone produces 0 rows
        without error, proving a PG plan-time eval_const_expressions failure came
        from an unreached expression on an empty input stream."""
        s = sql.strip().rstrip(";")
        ms = _find_top_level_keyword(s, r"\bSELECT\b")
        if not ms or ms.start() != 0:
            return False
        mf = _find_top_level_keyword(s, r"\bFROM\b", start=ms.end())
        if not mf:
            return False
        if _find_top_level_keyword(s, r"\b(?:UNION|INTERSECT|EXCEPT)\b", start=mf.end()):
            return False
        mw = _find_top_level_keyword(s, r"\bWHERE\b", start=mf.end())
        if not mw:
            return False
        mt = _find_top_level_keyword(
            s,
            r"\b(?:GROUP\s+BY|HAVING|WINDOW|ORDER\s+BY|LIMIT|OFFSET|FETCH|FOR)\b",
            start=mw.end(),
        )
        t_ms = min(self.timeout_ms, 5000)
        from_body = s[mf.end() : mw.start()].strip()
        if from_body:
            p_from = self.pg_session.execute(
                f"SELECT 1 FROM {from_body} LIMIT 1", timeout_ms=t_ms, explain=False
            )
            if p_from.ok and len(p_from.rows) == 0:
                return True
        proj = s[ms.end() : mf.start()].strip()
        if proj.lower() not in ("1", "null", "*"):
            end_pos = mt.start() if mt else len(s)
            from_where = s[mf.end() : end_pos].strip()
            if from_where:
                p_fw = self.pg_session.execute(
                    f"SELECT 1 FROM {from_where} LIMIT 1", timeout_ms=t_ms, explain=False
                )
                if p_fw.ok and len(p_fw.rows) == 0:
                    return True
        return False

    def _probe_pg_empty_from_clause(self, sql: str) -> bool:
        """Return True iff the top-level FROM clause alone evaluates to 0 rows
        on PG itself without error, proving a PG One-Time Filter failure came
        from an outer predicate ahead of a runtime-empty FROM subquery."""
        s = sql.strip().rstrip(";")
        ms = _find_top_level_keyword(s, r"\bSELECT\b")
        if not ms:
            return False
        mf = _find_top_level_keyword(s, r"\bFROM\b", start=ms.end())
        if not mf:
            return False
        if _find_top_level_keyword(s, r"\b(?:UNION|INTERSECT|EXCEPT)\b", start=mf.end()):
            return False
        mt = _find_top_level_keyword(
            s,
            r"\b(?:WHERE|GROUP\s+BY|HAVING|WINDOW|ORDER\s+BY|LIMIT|OFFSET|FETCH|FOR)\b",
            start=mf.end(),
        )
        end_pos = mt.start() if mt else len(s)
        from_body = s[mf.end() : end_pos].strip()
        if not from_body:
            return False
        prefix = s[: ms.start()].strip()
        t_ms = min(self.timeout_ms, 5000)
        probe = f"{prefix} SELECT 1 FROM {from_body} LIMIT 1".strip()
        p_from = self.pg_session.execute(probe, timeout_ms=t_ms, explain=False)
        return bool(p_from.ok and len(p_from.rows) == 0)

    def _probe_yaap_reproduces_42p22_with_reversed_where_and(self, sql: str) -> bool:
        """Return True iff reversing top-level WHERE AND conjuncts with
        predicate_ordering disabled reproduces PG 42P22 on YAAP itself, proving
        YAAP's collation check is intact when the SQL already places a NULL/
        filtering conjunct first (e.g. `s_ci IS NULL AND session_user() <= s_ci`)."""
        s = sql.strip().rstrip(";")
        ms = _find_top_level_keyword(s, r"\bSELECT\b")
        if not ms:
            return False
        mf = _find_top_level_keyword(s, r"\bFROM\b", start=ms.end())
        if not mf:
            return False
        if _find_top_level_keyword(s, r"\b(?:UNION|INTERSECT|EXCEPT)\b", start=mf.end()):
            return False
        mw = _find_top_level_keyword(s, r"\bWHERE\b", start=mf.end())
        if not mw:
            return False
        mt = _find_top_level_keyword(
            s,
            r"\b(?:GROUP\s+BY|HAVING|WINDOW|ORDER\s+BY|LIMIT|OFFSET|FETCH|FOR)\b",
            start=mw.end(),
        )
        end_pos = mt.start() if mt else len(s)
        where_body = s[mw.end() : end_pos].strip()
        conjuncts = _split_top_level_and(where_body)
        if len(conjuncts) < 2:
            return False
        from_body = s[mf.end() : mw.start()].strip()
        if not from_body:
            return False
        prefix = s[: ms.start()].strip()
        rev_where = " AND ".join(f"({c})" for c in reversed(conjuncts))
        t_ms = min(self.timeout_ms, 5000)
        probe_sql = (
            "SET LOCAL pg_yaap.disabled_optimizers = 'predicate_ordering';\n"
            + f"{prefix} SELECT 1 FROM {from_body} WHERE {rev_where} LIMIT 1".strip()
        )
        res = self.yaap_session.execute(probe_sql, timeout_ms=t_ms, explain=False)
        if res.crashed or res.hard_hung or res.timed_out:
            return False
        return (not res.ok) and _is_pg_indeterminate_collation_error(
            res.sqlstate, res.error_msg
        )

    def _probe_yaap_reproduces_42p22_without_predicate_ordering(self, sql: str) -> bool:
        """Return True iff disabling YAAP's predicate_ordering pass causes YAAP
        itself to raise PG 42P22, proving YAAP's collation check is intact and
        only undefined AND conjunct reordering prevented the error."""
        clean = sql.strip().rstrip(";")
        if not clean:
            return False
        t_ms = min(self.timeout_ms, 5000)
        probe_sql = f"SET LOCAL pg_yaap.disabled_optimizers = 'predicate_ordering';\n{clean}"
        res = self.yaap_session.execute(probe_sql, timeout_ms=t_ms, explain=False)
        if res.crashed or res.hard_hung or res.timed_out:
            return False
        return (not res.ok) and _is_pg_indeterminate_collation_error(
            res.sqlstate, res.error_msg
        )

    def _probe_yaap_reproduces_error_without_join_runtime_filter(self, sql: str) -> bool:
        """Return True iff disabling YAAP's join_runtime_filter pass causes YAAP
        itself to raise a valid data/collation runtime error, proving that YAAP's
        error checking is intact and only Bloom/MinMax join runtime filter pushdown
        pruned unmatched probe rows ahead of their scan/filter evaluation."""
        clean = sql.strip().rstrip(";")
        if not clean:
            return False
        t_ms = min(self.timeout_ms, 5000)
        cur_disabled = ""
        if hasattr(self, "yaap_gucs") and isinstance(self.yaap_gucs, dict):
            cur_disabled = str(self.yaap_gucs.get("pg_yaap.disabled_optimizers", "")).strip()
        if cur_disabled and cur_disabled.lower() not in ("none", "all"):
            disabled_csv = f"{cur_disabled},join_runtime_filter"
        else:
            disabled_csv = "join_runtime_filter"
        escaped_csv = disabled_csv.replace("'", "''")
        probe_sql = f"SET LOCAL pg_yaap.disabled_optimizers = '{escaped_csv}';\n{clean}"
        res = self.yaap_session.execute(probe_sql, timeout_ms=t_ms, explain=False)
        if res.crashed or res.hard_hung or res.timed_out:
            return False
        return (not res.ok) and (
            _is_valid_unordered_limit_runtime_error(res.sqlstate, res.error_msg)
            or _is_pg_indeterminate_collation_error(res.sqlstate, res.error_msg)
        )

    def _probe_pg_empty_where_and_conjunct(self, sql: str) -> bool:
        """Return True iff an individual top-level WHERE AND conjunct evaluates
        to 0 rows on PG itself without error, proving that evaluating that
        sibling conjunct ahead of a 42P22 conjunct legitimately filters all
        rows before reaching the collation operator."""
        s = sql.strip().rstrip(";")
        ms = _find_top_level_keyword(s, r"\bSELECT\b")
        if not ms:
            return False
        mf = _find_top_level_keyword(s, r"\bFROM\b", start=ms.end())
        if not mf:
            return False
        if _find_top_level_keyword(s, r"\b(?:UNION|INTERSECT|EXCEPT)\b", start=mf.end()):
            return False
        mw = _find_top_level_keyword(s, r"\bWHERE\b", start=mf.end())
        if not mw:
            return False
        mt = _find_top_level_keyword(
            s,
            r"\b(?:GROUP\s+BY|HAVING|WINDOW|ORDER\s+BY|LIMIT|OFFSET|FETCH|FOR)\b",
            start=mw.end(),
        )
        end_pos = mt.start() if mt else len(s)
        where_body = s[mw.end() : end_pos].strip()
        conjuncts = _split_top_level_and(where_body)
        if len(conjuncts) < 2:
            return False
        from_body = s[mf.end() : mw.start()].strip()
        if not from_body:
            return False
        prefix = s[: ms.start()].strip()
        t_ms = min(self.timeout_ms, 5000)
        for conj in conjuncts[:8]:
            probe = f"{prefix} SELECT 1 FROM {from_body} WHERE ({conj}) LIMIT 1".strip()
            p = self.pg_session.execute(probe, timeout_ms=t_ms, explain=False)
            if p.ok and len(p.rows) == 0:
                return True
        return False

    def _probe_pg_where_and_conjunct_raises_42p22(self, sql: str) -> bool:
        """Return True iff top-level WHERE AND has BOTH an individual conjunct
        that raises PG 42P22 on PG itself (proving the collation conflict is
        unguarded outside any dead CASE branch) AND a sibling conjunct that
        filters all rows to 0 on PG itself (explaining why PG returned 0 rows)."""
        s = sql.strip().rstrip(";")
        ms = _find_top_level_keyword(s, r"\bSELECT\b")
        if not ms:
            return False
        mf = _find_top_level_keyword(s, r"\bFROM\b", start=ms.end())
        if not mf:
            return False
        if _find_top_level_keyword(s, r"\b(?:UNION|INTERSECT|EXCEPT)\b", start=mf.end()):
            return False
        mw = _find_top_level_keyword(s, r"\bWHERE\b", start=mf.end())
        if not mw:
            return False
        mt = _find_top_level_keyword(
            s,
            r"\b(?:GROUP\s+BY|HAVING|WINDOW|ORDER\s+BY|LIMIT|OFFSET|FETCH|FOR)\b",
            start=mw.end(),
        )
        end_pos = mt.start() if mt else len(s)
        where_body = s[mw.end() : end_pos].strip()
        conjuncts = _split_top_level_and(where_body)
        if len(conjuncts) < 2:
            return False
        from_body = s[mf.end() : mw.start()].strip()
        if not from_body:
            return False
        prefix = s[: ms.start()].strip()
        t_ms = min(self.timeout_ms, 5000)
        saw_42p22 = False
        saw_empty = False
        for conj in conjuncts[:8]:
            probe = f"{prefix} SELECT 1 FROM {from_body} WHERE ({conj}) LIMIT 1".strip()
            p = self.pg_session.execute(probe, timeout_ms=t_ms, explain=False)
            if p.ok and len(p.rows) == 0:
                saw_empty = True
            elif (not p.ok) and _is_pg_indeterminate_collation_error(p.sqlstate, p.error_msg):
                saw_42p22 = True
            if saw_42p22 and saw_empty:
                return True
        return False

    def evaluate_statement(self, sql: str, props: SqlProperties, recover_on_crash: bool = True) -> EvalOutcome:
        # 0. Skip self-terminating administrative backend calls (e.g. pg_terminate_backend)
        if props.has_self_terminating_fn:
            return EvalOutcome(category=STATUS_SKIP_NON_DETERMINISTIC, actual_path="skip")

        # 1. Observe execution path via EXPLAIN (COSTS OFF) under YAAP
        exp_res = self.yaap_session.execute(sql, timeout_ms=self.timeout_ms, explain=True)
        if exp_res.hard_hung:
            _, log_tail = self._recover_from_crash() if recover_on_crash else ("", self.cluster.read_log_tail(80))
            return EvalOutcome(
                category=BUG_HANG_TIMEOUT,
                bug_status=BUG_HANG_TIMEOUT,
                actual_path="explain",
                detail=exp_res.error_msg[:500] or "PostgreSQL backend hung during EXPLAIN under pg_yaap",
                yaap_sqlstate=exp_res.sqlstate,
                yaap_error=exp_res.error_msg[:500],
                backtrace=exp_res.backtrace,
                pg_log_tail=log_tail,
            )
        if exp_res.crashed or not self.cluster.is_alive():
            bt, log_tail = self._recover_from_crash() if recover_on_crash else ("", self.cluster.read_log_tail(80))
            return EvalOutcome(
                category=BUG_CRASH,
                bug_status=BUG_CRASH,
                actual_path="explain",
                detail="PostgreSQL backend crashed during EXPLAIN under pg_yaap",
                yaap_sqlstate=exp_res.sqlstate,
                yaap_error=exp_res.error_msg[:500],
                backtrace=bt,
                pg_log_tail=log_tail,
            )

        explain_text = "\n".join(str(r[0]) for r in exp_res.rows if r and r[0] is not None) if exp_res.ok else exp_res.error_msg
        used_yaap = exp_res.ok and (
            "Planner: YAAP optimizer" in explain_text or "Compiled Pipelines (" in explain_text
        )
        actual_path = "yaap" if used_yaap else ("pg_fallback" if exp_res.ok else "error")

        # 2. Execute on native PostgreSQL (Oracle)
        pg_res = self.pg_session.execute(sql, timeout_ms=self.timeout_ms, explain=False)
        if pg_res.hard_hung:
            if recover_on_crash:
                self._recover_from_crash()
            return EvalOutcome(category=STATUS_TIMEOUT_ORACLE, actual_path=actual_path)
        if pg_res.crashed or not self.cluster.is_alive():
            bt, log_tail = self._recover_from_crash() if recover_on_crash else ("", self.cluster.read_log_tail(80))
            return EvalOutcome(
                category=BUG_CRASH,
                bug_status=BUG_CRASH,
                actual_path=actual_path,
                detail="PostgreSQL backend crashed during native oracle execution",
                pg_sqlstate=pg_res.sqlstate,
                pg_error=pg_res.error_msg[:500],
                explain_text=explain_text[:2000],
                backtrace=bt,
                pg_log_tail=log_tail,
            )

        # 3. Execute on pg_yaap
        yaap_res = self.yaap_session.execute(sql, timeout_ms=self.timeout_ms, explain=False)
        if yaap_res.hard_hung:
            _, log_tail = self._recover_from_crash() if recover_on_crash else ("", self.cluster.read_log_tail(80))
            return EvalOutcome(
                category=BUG_HANG_TIMEOUT,
                bug_status=BUG_HANG_TIMEOUT,
                actual_path=actual_path,
                detail=yaap_res.error_msg[:500] or "PostgreSQL backend hung during pg_yaap execution",
                pg_sqlstate=pg_res.sqlstate,
                yaap_sqlstate=yaap_res.sqlstate,
                pg_error=pg_res.error_msg[:500],
                yaap_error=yaap_res.error_msg[:500],
                explain_text=explain_text[:2000],
                backtrace=yaap_res.backtrace,
                pg_log_tail=log_tail,
            )
        if yaap_res.crashed or not self.cluster.is_alive():
            bt, log_tail = self._recover_from_crash() if recover_on_crash else ("", self.cluster.read_log_tail(80))
            return EvalOutcome(
                category=BUG_CRASH,
                bug_status=BUG_CRASH,
                actual_path=actual_path,
                detail="PostgreSQL backend crashed during pg_yaap execution",
                pg_sqlstate=pg_res.sqlstate,
                yaap_sqlstate=yaap_res.sqlstate,
                pg_error=pg_res.error_msg[:500],
                yaap_error=yaap_res.error_msg[:500],
                explain_text=explain_text[:2000],
                backtrace=bt,
                pg_log_tail=log_tail,
            )

        # 4. Internal errors (XX000/XX001/XX002) are NEVER ignored on YAAP paths
        if (not yaap_res.ok) and yaap_res.sqlstate.startswith("XX"):
            if pg_res.ok or pg_res.sqlstate != yaap_res.sqlstate:
                has_unordered_limit = props.has_inner_unordered_limit or (
                    (props.top_level_limit is not None or props.has_top_level_limit_expr)
                    and not props.has_top_level_order_by
                )
                # On pg_fallback (vanilla PG plan, YAAP did not execute the query),
                # non-deterministic TABLESAMPLE/volatility/unordered LIMIT can cause
                # PG's own internal functions (e.g. acldefault() -> elog(ERROR) XX000)
                # to run on one execution and not the other.  On native YAAP plans,
                # only explicitly recognized PostgreSQL C built-in user-input elog(ERROR)
                # strings qualify under non-repeatable TABLESAMPLE / volatility; all
                # other XX000 messages on YAAP remain BUG_INTERNAL_ERROR.
                is_pg_fallback_nd_xx000 = (
                    actual_path == "pg_fallback"
                    and not _has_yaap_engine_error_marker(yaap_res.error_msg)
                    and (
                        props.has_non_repeatable_tablesample
                        or props.has_volatile_hint
                        or has_unordered_limit
                    )
                )
                is_yaap_host_pg_builtin_nd_xx000 = (
                    actual_path == "yaap"
                    and (not _has_yaap_engine_error_marker(yaap_res.error_msg))
                    and _is_known_pg_data_dependent_xx000(yaap_res.error_msg)
                    and (
                        props.has_non_repeatable_tablesample
                        or props.has_volatile_hint
                        or has_unordered_limit
                        or (
                            pg_res.ok
                            and len(pg_res.rows) == 0
                            and (props.has_subquery_or_window or props.has_join)
                            and (not props.has_case_or_coalesce)
                        )
                        or (
                            (not pg_res.ok)
                            and _is_valid_eval_order_error(pg_res.sqlstate, pg_res.error_msg)
                        )
                    )
                )
                if is_yaap_host_pg_builtin_nd_xx000 and (not pg_res.ok) and not (
                    props.has_non_repeatable_tablesample or props.has_volatile_hint
                ):
                    return EvalOutcome(category=STATUS_PASS, actual_path=actual_path)
                if is_pg_fallback_nd_xx000 or is_yaap_host_pg_builtin_nd_xx000:
                    return EvalOutcome(
                        category=(
                            STATUS_SKIP_UNORDERED_LIMIT
                            if (
                                has_unordered_limit
                                and not props.has_non_repeatable_tablesample
                                and not props.has_volatile_hint
                            )
                            else STATUS_SKIP_NON_DETERMINISTIC
                        ),
                        actual_path=actual_path,
                    )
                return EvalOutcome(
                    category=BUG_INTERNAL_ERROR,
                    bug_status=BUG_INTERNAL_ERROR,
                    actual_path=actual_path,
                    detail=f"YAAP raised internal error SQLSTATE={yaap_res.sqlstate}",
                    pg_sqlstate=pg_res.sqlstate,
                    yaap_sqlstate=yaap_res.sqlstate,
                    pg_error=pg_res.error_msg[:500],
                    yaap_error=yaap_res.error_msg[:500],
                    explain_text=explain_text[:2000],
                )

        # 5. Timeouts / hangs
        if pg_res.timed_out:
            return EvalOutcome(category=STATUS_TIMEOUT_ORACLE, actual_path=actual_path)

        if yaap_res.timed_out:
            if actual_path == "pg_fallback" and (
                props.has_non_repeatable_tablesample or props.has_volatile_hint
            ):
                return EvalOutcome(category=STATUS_SKIP_NON_DETERMINISTIC, actual_path=actual_path)
            if pg_res.ok and pg_res.elapsed_ms < 1000.0:
                generous_ms = max(self.timeout_ms * 3, 15000)
                yaap_recheck = self.yaap_session.execute(sql, timeout_ms=generous_ms, explain=False)
                if yaap_recheck.hard_hung:
                    _, log_tail = self._recover_from_crash() if recover_on_crash else ("", self.cluster.read_log_tail(80))
                    return EvalOutcome(
                        category=BUG_HANG_TIMEOUT,
                        bug_status=BUG_HANG_TIMEOUT,
                        actual_path=actual_path,
                        detail=yaap_recheck.error_msg[:500] or "Backend hung during timeout re-check",
                        explain_text=explain_text[:2000],
                        backtrace=yaap_recheck.backtrace,
                        pg_log_tail=log_tail,
                    )
                if yaap_recheck.crashed or not self.cluster.is_alive():
                    bt, log_tail = self._recover_from_crash() if recover_on_crash else ("", self.cluster.read_log_tail(80))
                    return EvalOutcome(
                        category=BUG_CRASH,
                        bug_status=BUG_CRASH,
                        actual_path=actual_path,
                        detail="Backend crashed during timeout re-check",
                        explain_text=explain_text[:2000],
                        backtrace=bt,
                        pg_log_tail=log_tail,
                    )
                if yaap_recheck.timed_out:
                    # Non-repeatable TABLESAMPLE executes PG and YAAP on different
                    # random sample cardinalities (which can differ by orders of
                    # magnitude); once we have confirmed the backend obeyed
                    # statement_timeout (not hard_hung / crashed), a timeout
                    # comparison against PG's sample is non-deterministic.
                    if props.has_non_repeatable_tablesample:
                        return EvalOutcome(
                            category=STATUS_SKIP_NON_DETERMINISTIC,
                            actual_path=actual_path,
                        )
                    # A vectorized engine evaluates a full DataChunk (2048 rows) before
                    # an unordered top-level LIMIT can stop execution, whereas PG's
                    # Volcano executor may stop after a few rows (e.g. skipping heavy
                    # scalar functions like factorial(6144)). Probe PG with LIMIT 2048
                    # before flagging a hang so genuine deadlocks remain caught.
                    if (
                        props.stmt_kind == "select"
                        and props.top_level_limit is not None
                        and props.top_level_limit < 2048
                        and not props.has_top_level_order_by
                        and not props.has_volatile_hint
                        and not props.has_non_repeatable_tablesample
                    ):
                        m_lim = re.search(
                            r"\blimit\s+(\d+)(\s*;?\s*)$", sql, flags=re.IGNORECASE
                        )
                        if m_lim and int(m_lim.group(1)) == props.top_level_limit:
                            batch_sql = (
                                sql[: m_lim.start()]
                                + "LIMIT 2048"
                                + m_lim.group(2)
                            )
                            pg_batch = self.pg_session.execute(
                                batch_sql, timeout_ms=self.timeout_ms, explain=False
                            )
                            if pg_batch.timed_out or pg_batch.elapsed_ms >= 1000.0:
                                return EvalOutcome(
                                    category=STATUS_SKIP_UNORDERED_LIMIT,
                                    actual_path=actual_path,
                                )
                    return EvalOutcome(
                        category=BUG_HANG_TIMEOUT,
                        bug_status=BUG_HANG_TIMEOUT,
                        actual_path=actual_path,
                        detail=(
                            f"YAAP timed out after {generous_ms}ms while PG finished in "
                            f"{pg_res.elapsed_ms:.1f}ms"
                        ),
                        explain_text=explain_text[:2000],
                    )
            return EvalOutcome(category=STATUS_TIMEOUT_YAAP_SLOW, actual_path=actual_path)

        # 6. GUC introspection under fallback (pg_yaap.enabled itself differs between runs)
        if props.touches_guc_introspection and actual_path == "pg_fallback":
            return EvalOutcome(category=STATUS_SKIP_ENV_GUC, actual_path=actual_path)

        # 7. Error parity
        if (not pg_res.ok) or (not yaap_res.ok):
            if (not pg_res.ok) and (not yaap_res.ok):
                yaap_has_engine_marker = _has_yaap_engine_error_marker(yaap_res.error_msg)
                same_state = (
                    not yaap_has_engine_marker
                    or _has_yaap_engine_error_marker(pg_res.error_msg)
                ) and (
                    (pg_res.sqlstate == yaap_res.sqlstate)
                    or (
                        len(pg_res.sqlstate) >= 2
                        and len(yaap_res.sqlstate) >= 2
                        and pg_res.sqlstate[:2] == yaap_res.sqlstate[:2]
                    )
                )
                # Both engines rejected the query with non-YAAP-internal data, cardinality,
                # syntax/cast/datatype mismatch, or collation-operator errors; vectorized
                # column/batch evaluation order legitimately surfaces a different first error
                # (e.g. 22008 make_date vs 42601 daterange flags, or 42P22 vs 0A000/22000)
                # on multi-error inputs, while OOM/cancel/privilege/catalog errors MUST still
                # surface as mismatches.
                both_valid_data_errors = (
                    (
                        _is_valid_eval_order_error(pg_res.sqlstate, pg_res.error_msg)
                        or _is_pg_indeterminate_collation_error(pg_res.sqlstate, pg_res.error_msg)
                    )
                    and (
                        _is_valid_eval_order_error(yaap_res.sqlstate, yaap_res.error_msg)
                        or _is_pg_indeterminate_collation_error(yaap_res.sqlstate, yaap_res.error_msg)
                    )
                )
                if same_state or both_valid_data_errors:
                    return EvalOutcome(category=STATUS_PASS, actual_path=actual_path)

            # Non-repeatable TABLESAMPLE or volatile/session-dependent functions
            # (e.g. pg_backend_pid(), random()) can produce different row subsets or
            # values across the two sessions, causing single-sided or divergent runtime
            # errors (22xxx, 23505, 55000, 42501, 42601, 0A000, etc.). CRASH and YAAP
            # XX* errors are already caught above.
            if props.has_non_repeatable_tablesample or props.has_volatile_hint:
                if pg_res.ok != yaap_res.ok:
                    return EvalOutcome(category=STATUS_SKIP_NON_DETERMINISTIC, actual_path=actual_path)
                if (
                    bool(pg_res.sqlstate)
                    and bool(yaap_res.sqlstate)
                    and not _has_yaap_engine_error_marker(yaap_res.error_msg)
                    and not pg_res.sqlstate.startswith(("53", "57", "XX"))
                    and not yaap_res.sqlstate.startswith(("53", "57", "XX"))
                    and (
                        actual_path != "yaap"
                        or (pg_res.sqlstate != "42501" and yaap_res.sqlstate != "42501")
                    )
                ):
                    return EvalOutcome(category=STATUS_SKIP_NON_DETERMINISTIC, actual_path=actual_path)

            if not self._recheck_pg_deterministic(sql, pg_res, ordered=props.has_top_level_order_by):
                return EvalOutcome(category=STATUS_SKIP_NON_DETERMINISTIC, actual_path=actual_path)

            # Stricter ACL enforcement on YAAP: PostgreSQL's planner can skip
            # checking privileges on dead subqueries/functions via version-specific
            # IS_DUMMY_REL / pull_up_subqueries / eval_const_expressions heuristics.
            # YAAP enforces ACLs uniformly across referenced relations/functions
            # (including during EXPLAIN, which surfaces as actual_path == "error"
            # with exp_res.sqlstate == "42501") and never emulates PG dummy-rel
            # ACL skipping. The reverse direction (PG raises 42501 while YAAP
            # succeeds or raises another error) MUST remain a bug.
            if (
                actual_path in ("yaap", "error")
                and (actual_path == "yaap" or exp_res.sqlstate == "42501")
                and (not yaap_res.ok)
                and yaap_res.sqlstate == "42501"
                and not _has_yaap_engine_error_marker(yaap_res.error_msg)
                and (
                    pg_res.ok
                    or (
                        not pg_res.sqlstate.startswith(("53", "57", "XX"))
                        or _is_known_pg_data_dependent_xx000(pg_res.error_msg)
                    )
                )
            ):
                return EvalOutcome(
                    category=STATUS_SKIP_STRICT_ACL,
                    actual_path=actual_path,
                )

            # Data-dependent or row-driven catalog-lookup runtime errors on an
            # unordered LIMIT can legitimately differ depending on which subset
            # of rows parallel vs sequential scans visit first (both single-sided
            # and dual-sided divergent row errors).
            has_unordered_limit = props.has_inner_unordered_limit or (
                (props.top_level_limit is not None or props.has_top_level_limit_expr)
                and not props.has_top_level_order_by
            )
            if has_unordered_limit:
                if pg_res.ok != yaap_res.ok:
                    err_state = pg_res.sqlstate if not pg_res.ok else yaap_res.sqlstate
                    err_msg = pg_res.error_msg if not pg_res.ok else yaap_res.error_msg
                    if _is_valid_unordered_limit_runtime_error(err_state, err_msg):
                        return EvalOutcome(
                            category=STATUS_SKIP_UNORDERED_LIMIT,
                            actual_path=actual_path,
                        )
                elif (
                    _is_valid_unordered_limit_runtime_error(pg_res.sqlstate, pg_res.error_msg)
                    and _is_valid_unordered_limit_runtime_error(yaap_res.sqlstate, yaap_res.error_msg)
                ):
                    return EvalOutcome(
                        category=STATUS_SKIP_UNORDERED_LIMIT,
                        actual_path=actual_path,
                    )

            # Empty-input / unused-window / PG plan-time eval_const_expressions
            # short-circuiting (AGENTS.md Invariant #8):
            # 1) Subquery/CTE/window blocks or statically empty YAAP root plans;
            # 2) Row-driven catalog/name lookup errors on JOINs;
            # 3) PG plan-time eval_const_expressions errors (`not pg_exp.ok`, non-21*)
            #    on 0-row queries where AND/OR/CASE/JOIN short-circuited or the FROM/
            #    WHERE stream itself produces 0 rows (never excusing single-predicate
            #    non-empty `SELECT 1 FROM one_t WHERE 1 / 0 = 1` or PG 42501 ACL errors).
            if (
                actual_path == "yaap"
                and (not pg_res.ok)
                and yaap_res.ok
                and len(yaap_res.rows) == 0
            ):
                if (
                    (
                        props.has_subquery_or_window
                        and _is_valid_unordered_limit_runtime_error(pg_res.sqlstate, pg_res.error_msg)
                    )
                    or (
                        props.has_join
                        and pg_res.sqlstate in {"3D000", "3F000", "42602", "42P01", "42704"}
                        and not _has_yaap_engine_error_marker(pg_res.error_msg)
                    )
                    or (
                        props.stmt_kind in ("select", "with")
                        and (not pg_res.sqlstate.startswith("21"))
                        and _is_valid_unordered_limit_runtime_error(pg_res.sqlstate, pg_res.error_msg)
                        and _yaap_explain_root_is_empty(explain_text)
                    )
                ):
                    return EvalOutcome(
                        category=STATUS_SKIP_EMPTY_SHORT_CIRCUIT,
                        actual_path=actual_path,
                    )
                if (
                    props.stmt_kind in ("select", "with")
                    and (not pg_res.sqlstate.startswith("21"))
                    and _is_valid_unordered_limit_runtime_error(pg_res.sqlstate, pg_res.error_msg)
                ):
                    pg_exp_0 = self.pg_session.execute(
                        sql, timeout_ms=min(self.timeout_ms, 5000), explain=True
                    )
                    if (not pg_exp_0.ok) and (
                        props.has_and
                        or props.has_or
                        or props.has_case_or_coalesce
                        or props.has_join
                        or self._probe_pg_empty_base_or_filter(sql)
                    ):
                        return EvalOutcome(
                            category=STATUS_SKIP_EMPTY_SHORT_CIRCUIT,
                            actual_path=actual_path,
                        )

            # Dead-branch PG plan-time eval_const_expressions errors (CASE/COALESCE/
            # NULLIF/AND/OR) and pruned unreferenced subquery/CTE/window expressions
            # when YAAP returns rows > 0 (AGENTS.md Invariant #8). Never excuses
            # runtime taken-branch errors, 21* cardinality violations, or 42501 ACLs.
            if (
                actual_path == "yaap"
                and (not pg_res.ok)
                and (not pg_res.sqlstate.startswith("21"))
                and (
                    _is_valid_unordered_limit_runtime_error(pg_res.sqlstate, pg_res.error_msg)
                    or _is_pg_indeterminate_collation_error(pg_res.sqlstate, pg_res.error_msg)
                )
                and yaap_res.ok
                and len(yaap_res.rows) > 0
                and props.stmt_kind in ("select", "with")
                and (
                    props.has_case_or_coalesce
                    or props.has_and
                    or props.has_subquery_or_window
                )
            ):
                pg_exp_nb = self.pg_session.execute(
                    sql, timeout_ms=min(self.timeout_ms, 5000), explain=True
                )
                if not pg_exp_nb.ok:
                    return EvalOutcome(
                        category=STATUS_SKIP_EMPTY_SHORT_CIRCUIT,
                        actual_path=actual_path,
                    )
                if props.has_subquery_or_window:
                    pg_exp_txt = "\n".join(
                        str(r[0]) for r in pg_exp_nb.rows if r and r[0] is not None
                    ).lower()
                    if any(
                        marker in pg_exp_txt
                        for marker in ("subquery scan", "cte scan", "windowagg")
                    ):
                        return EvalOutcome(
                            category=STATUS_SKIP_EMPTY_SHORT_CIRCUIT,
                            actual_path=actual_path,
                        )

            # PostgreSQL selectivity estimation (regexicsel/icregexeqsel) eagerly
            # compiles a constant invalid RHS regex (e.g. pg_user.passwd='********')
            # at plan time with 2201B when eval_const_expressions does not fold a
            # provably-NULL NULLIF(x, x) LHS, while YAAP evaluates NULL ~* pattern
            # cleanly to NULL (0 rows). Never excuses non-self NULLIF(a, b) or real
            # runtime regex failures.
            if (
                actual_path == "yaap"
                and (not pg_res.ok)
                and pg_res.sqlstate == "2201B"
                and not _has_yaap_engine_error_marker(pg_res.error_msg)
                and yaap_res.ok
                and len(yaap_res.rows) == 0
                and props.stmt_kind in ("select", "with")
                and props.has_nullif_self_eq
                and props.has_regex_op
            ):
                return EvalOutcome(
                    category=STATUS_SKIP_EMPTY_SHORT_CIRCUIT,
                    actual_path=actual_path,
                )

            # PG 42P22 indeterminate-collation error vs YAAP 0-row empty short-circuit:
            # 1) Join-side evaluation order (`props.has_join`, including LATERAL):
            #    one join side is runtime-empty and YAAP builds it first while PG
            #    probes the throwing side first.
            # 2) YAAP statically proves the root plan itself is empty
            #    (`EMPTY_RESULT` / `[rows=0,` on the root node, never a child node)
            #    and short-circuits before evaluating a One-Time Filter.
            # 3) PG plan-time selectivity estimation (scalarineqsel / eqsel) fails
            #    during EXPLAIN itself with 42P22 on a subquery/join query where
            #    YAAP returns 0 rows, OR on a syntactic AND query where reversing
            #    the top-level WHERE AND conjuncts reproduces 42P22 on YAAP itself
            #    (confirming YAAP's collation check is intact and only a preceding
            #    NULL/filtering conjunct prevented reaching the operator).
            # 4) Proven undefined conjunction evaluation order (`props.has_and` or
            #    cross-WHERE subquery/window pushdown merged into a conjunction):
            #    only skipped when runtime probing PROVES either (a) disabling YAAP's
            #    `predicate_ordering` reproduces 42P22 on YAAP itself (confirming
            #    collation checking is intact), or (b) on 0-row YAAP output with
            #    syntactic AND an individual top-level WHERE AND conjunct produces
            #    0 rows on PG itself.
            # 5) PG lifts an outer uncorrelated-subquery predicate into a top-level
            #    `One-Time Filter:` ahead of a runtime-empty `FROM (...)` subquery
            #    (proven by `SELECT 1 FROM <from_body> LIMIT 1` returning 0 rows on
            #    PG itself) while YAAP lowers the uncorrelated subquery into an
            #    uncorrelated join and short-circuits on the 0-row FROM stream.
            # Standalone, guarded-branch, or real collation-drop bugs (including
            # `WHERE s_c = s_icu AND id > 0`) still fail as BUG_ERROR_MISMATCH.
            if (
                actual_path == "yaap"
                and (not pg_res.ok)
                and _is_pg_indeterminate_collation_error(pg_res.sqlstate, pg_res.error_msg)
                and yaap_res.ok
                and len(yaap_res.rows) == 0
                and props.stmt_kind in ("select", "with")
                and (props.has_subquery_or_window or props.has_join or props.has_and)
            ):
                if props.has_join or _yaap_explain_root_is_empty(explain_text):
                    return EvalOutcome(
                        category=STATUS_SKIP_EMPTY_SHORT_CIRCUIT,
                        actual_path=actual_path,
                    )
                if (
                    (props.has_and or props.has_subquery_or_window)
                    and not _is_case_guarding_indet_collation_err(props, pg_res.error_msg)
                    and (
                        self._probe_yaap_reproduces_42p22_without_predicate_ordering(sql)
                        or (props.has_and and self._probe_pg_empty_where_and_conjunct(sql))
                    )
                ):
                    return EvalOutcome(
                        category=STATUS_SKIP_EMPTY_SHORT_CIRCUIT,
                        actual_path=actual_path,
                    )
                if props.has_subquery_or_window or props.has_join or props.has_and:
                    pg_exp = self.pg_session.execute(
                        sql, timeout_ms=min(self.timeout_ms, 5000), explain=True
                    )
                    if (not pg_exp.ok) and _is_pg_indeterminate_collation_error(
                        pg_exp.sqlstate, pg_exp.error_msg
                    ):
                        if (
                            props.has_subquery_or_window
                            or props.has_join
                            or (
                                props.has_and
                                and not _is_case_guarding_indet_collation_err(
                                    props, pg_res.error_msg
                                )
                                and self._probe_yaap_reproduces_42p22_with_reversed_where_and(
                                    sql
                                )
                            )
                        ):
                            return EvalOutcome(
                                category=STATUS_SKIP_EMPTY_SHORT_CIRCUIT,
                                actual_path=actual_path,
                            )
                    elif (
                        pg_exp.ok
                        and props.has_subquery_or_window
                        and yaap_explain_has_uncorrelated_subquery_join(explain_text)
                    ):
                        pg_exp_txt = "\n".join(
                            str(r[0]) for r in pg_exp.rows if r and r[0] is not None
                        ).lower()
                        if (
                            "one-time filter:" in pg_exp_txt
                            and self._probe_pg_empty_from_clause(sql)
                        ):
                            return EvalOutcome(
                                category=STATUS_SKIP_EMPTY_SHORT_CIRCUIT,
                                actual_path=actual_path,
                            )

            # Join-side / empty-subquery / conjunction evaluation order on empty-result
            # queries without CASE/COALESCE/NULLIF (or uncorrelated subquery lowered into
            # CROSS_PRODUCT / uncorrelated HASH_JOIN, or unrelated CASE/COALESCE not wrapping
            # a nondet 0A000 / indeterminate 42P22 op): PG's Nested Loop / InitPlan / NOT NULL
            # folding may skip evaluating a throwing predicate or uncorrelated subquery on a
            # runtime-empty outer side while YAAP's vectorized join build evaluates it eagerly.
            # Never excuses scalar/correlated CASE/COALESCE short-circuit bugs, plain-JOIN 21*
            # cardinality bugs, ACL bypasses (42501), 53*/57*, XX*, or YAAP engine errors.
            if (
                actual_path == "yaap"
                and pg_res.ok
                and len(pg_res.rows) == 0
                and (not yaap_res.ok)
                and props.stmt_kind in ("select", "with")
                and (not _has_yaap_engine_error_marker(yaap_res.error_msg))
                and (
                    (not yaap_res.sqlstate.startswith("21"))
                    or (props.has_subquery_or_window and (not props.has_case_or_coalesce))
                )
                and (
                    (
                        (props.has_join or props.has_subquery_or_window)
                        and (
                            (not props.has_case_or_coalesce)
                            or (
                                props.has_subquery_or_window
                                and yaap_explain_has_uncorrelated_subquery_join(explain_text)
                                and (
                                    not _is_pg_nondet_collation_error(
                                        yaap_res.sqlstate, yaap_res.error_msg
                                    )
                                    or not props.has_case_guarding_nondet_op
                                )
                            )
                        )
                        and (
                            _is_valid_eval_order_error(yaap_res.sqlstate, yaap_res.error_msg)
                            or yaap_res.sqlstate in {"3D000", "3F000", "42602", "42P01", "42704"}
                        )
                    )
                    or (
                        props.has_join
                        and (not props.has_case_guarding_nondet_op)
                        and _is_pg_nondet_collation_error(yaap_res.sqlstate, yaap_res.error_msg)
                    )
                    or (
                        (props.has_join or props.has_subquery_or_window)
                        and (not _is_case_guarding_indet_collation_err(props, yaap_res.error_msg))
                        and _is_pg_indeterminate_collation_error(yaap_res.sqlstate, yaap_res.error_msg)
                    )
                    or (
                        props.has_and
                        and _is_pg_indeterminate_collation_error(yaap_res.sqlstate, yaap_res.error_msg)
                        and (
                            (not _is_case_guarding_indet_collation_err(props, yaap_res.error_msg))
                            or self._probe_pg_where_and_conjunct_raises_42p22(sql)
                        )
                    )
                )
            ):
                return EvalOutcome(
                    category=STATUS_SKIP_EMPTY_SHORT_CIRCUIT,
                    actual_path=actual_path,
                )

            # Uncorrelated subquery lowered into CROSS_PRODUCT or uncorrelated HASH_JOIN
            # under CASE/COALESCE when PG skips executing its lazy InitPlan and returns
            # rows > 0 (e.g. R10-2B, matching DuckDB relational decorrelation). Correlated
            # subqueries use *_DELIM_HASH_JOIN and scalar CASE expressions have no
            # uncorrelated subquery join, so broken scalar/correlated CASE short-circuiting
            # and 21* violations still fail.
            if (
                actual_path == "yaap"
                and pg_res.ok
                and len(pg_res.rows) > 0
                and (not yaap_res.ok)
                and props.stmt_kind in ("select", "with")
                and props.has_subquery_or_window
                and props.has_case_or_coalesce
                and yaap_explain_has_uncorrelated_subquery_join(explain_text)
                and (not _has_yaap_engine_error_marker(yaap_res.error_msg))
                and (not yaap_res.sqlstate.startswith("21"))
                and (
                    not _is_pg_nondet_collation_error(yaap_res.sqlstate, yaap_res.error_msg)
                    or not props.has_case_guarding_nondet_op
                )
                and (
                    _is_valid_eval_order_error(yaap_res.sqlstate, yaap_res.error_msg)
                    or yaap_res.sqlstate in {"3D000", "3F000", "42602", "42P01", "42704"}
                )
            ):
                return EvalOutcome(
                    category=STATUS_SKIP_EMPTY_SHORT_CIRCUIT,
                    actual_path=actual_path,
                )

            # Undefined AND conjunction evaluation order for PG 42P22 indeterminate
            # collation errors (e.g. `(pg_client_encoding() ~* s_icu) AND FALSE`):
            # PG folds `AND FALSE` to FALSE before evaluating the sibling conjunct,
            # while YAAP evaluates the 42P22 conjunct first. Never excuses CASE
            # THEN/ELSE/later-WHEN dead-branch bugs or standalone queries without AND.
            if (
                actual_path == "yaap"
                and pg_res.ok
                and len(pg_res.rows) > 0
                and (not yaap_res.ok)
                and props.stmt_kind in ("select", "with")
                and props.has_and
                and (not _is_case_guarding_indet_collation_err(props, yaap_res.error_msg))
                and _is_pg_indeterminate_collation_error(yaap_res.sqlstate, yaap_res.error_msg)
            ):
                return EvalOutcome(
                    category=STATUS_SKIP_EMPTY_SHORT_CIRCUIT,
                    actual_path=actual_path,
                )

            # Proven undefined AND conjunction evaluation order for PG 42P22
            # returning rows > 0 (e.g. `CASE WHEN s_icu !~~ s_c AND s_icu IS NULL
            # THEN 1 ELSE 2 END`): ONLY skipped when disabling YAAP's
            # `predicate_ordering` reproduces 42P22 on YAAP itself.
            if (
                actual_path == "yaap"
                and (not pg_res.ok)
                and _is_pg_indeterminate_collation_error(pg_res.sqlstate, pg_res.error_msg)
                and yaap_res.ok
                and len(yaap_res.rows) > 0
                and props.stmt_kind in ("select", "with")
                and props.has_and
                and props.has_case_or_coalesce
                and (not _is_case_guarding_indet_collation_err(props, pg_res.error_msg))
                and self._probe_yaap_reproduces_42p22_without_predicate_ordering(sql)
            ):
                return EvalOutcome(
                    category=STATUS_SKIP_EMPTY_SHORT_CIRCUIT,
                    actual_path=actual_path,
                )

            # Undefined OR evaluation order without CASE/COALESCE/NULLIF:
            # PG's order_qual_clauses may reorder a cheaper TRUE disjunct ahead
            # of a throwing SubPlan/expression disjunct, while YAAP evaluates
            # the disjunction eagerly or in a different order. Never excuses
            # CASE/COALESCE/NULLIF short-circuit bugs, JOIN_SINGLE cardinality
            # violations (21*), ACL bypasses (42501), resource/cancel errors
            # (53*/57*), XX*, or YAAP engine errors.
            if (
                actual_path == "yaap"
                and pg_res.ok
                and len(pg_res.rows) > 0
                and (not yaap_res.ok)
                and props.stmt_kind in ("select", "with")
                and props.has_or
                and (not _has_yaap_engine_error_marker(yaap_res.error_msg))
                and (not yaap_res.sqlstate.startswith("21"))
                and (
                    (
                        (not props.has_case_or_coalesce)
                        and _is_valid_eval_order_error(yaap_res.sqlstate, yaap_res.error_msg)
                    )
                    or (
                        _is_pg_indeterminate_collation_error(yaap_res.sqlstate, yaap_res.error_msg)
                        and (not _is_case_guarding_indet_collation_err(props, yaap_res.error_msg))
                    )
                )
            ):
                return EvalOutcome(
                    category=STATUS_SKIP_EMPTY_SHORT_CIRCUIT,
                    actual_path=actual_path,
                )

            # Undefined OR evaluation order (reverse direction: PG runtime eval-order /
            # nondeterministic-collation 0A000 / indeterminate-collation 42P22 vs YAAP
            # returning rows): YAAP evaluates a TRUE disjunct first and short-circuits
            # OR while PG evaluates the throwing disjunct first. Never excuses JOIN_SINGLE
            # cardinality violations (21*), ACL bypasses (42501), resource/cancel errors
            # (53*/57*), XX*, or standalone queries without OR.
            if (
                actual_path == "yaap"
                and (not pg_res.ok)
                and (not pg_res.sqlstate.startswith("21"))
                and (
                    _is_valid_eval_order_error(pg_res.sqlstate, pg_res.error_msg)
                    or _is_pg_indeterminate_collation_error(pg_res.sqlstate, pg_res.error_msg)
                )
                and yaap_res.ok
                and len(yaap_res.rows) > 0
                and props.stmt_kind in ("select", "with")
                and props.has_or
            ):
                return EvalOutcome(
                    category=STATUS_SKIP_EMPTY_SHORT_CIRCUIT,
                    actual_path=actual_path,
                )

            # Bloom / MinMax join runtime filter pruning of unmatched probe rows
            # (DuckDB != PG, AGENTS.md Invariant #8): when YAAP planned a join
            # runtime filter (`, rf=` in EXPLAIN), only skip if disabling
            # `join_runtime_filter` reproduces a valid runtime error on YAAP
            # itself (covering both 0-row and >0-row matched results while
            # catching any genuine silent error-drop bug on matched rows).
            if (
                actual_path == "yaap"
                and (not pg_res.ok)
                and (not pg_res.sqlstate.startswith("21"))
                and (
                    _is_valid_unordered_limit_runtime_error(pg_res.sqlstate, pg_res.error_msg)
                    or _is_pg_indeterminate_collation_error(pg_res.sqlstate, pg_res.error_msg)
                )
                and yaap_res.ok
                and props.stmt_kind in ("select", "with")
                and props.has_join
                and (", rf=" in explain_text)
                and self._probe_yaap_reproduces_error_without_join_runtime_filter(sql)
            ):
                return EvalOutcome(
                    category=STATUS_SKIP_EMPTY_SHORT_CIRCUIT,
                    actual_path=actual_path,
                )

            return EvalOutcome(
                category=BUG_ERROR_MISMATCH,
                bug_status=BUG_ERROR_MISMATCH,
                actual_path=actual_path,
                detail=(
                    f"Error mismatch: pg_ok={pg_res.ok} ({pg_res.sqlstate}) vs "
                    f"yaap_ok={yaap_res.ok} ({yaap_res.sqlstate})"
                ),
                pg_sqlstate=pg_res.sqlstate,
                yaap_sqlstate=yaap_res.sqlstate,
                pg_error=pg_res.error_msg[:500],
                yaap_error=yaap_res.error_msg[:500],
                explain_text=explain_text[:2000],
            )

        # 8. Truncation check (> MAX_COMPARE_ROWS)
        if pg_res.truncated or yaap_res.truncated:
            if pg_res.truncated and yaap_res.truncated:
                if props.has_non_repeatable_tablesample or props.has_volatile_hint:
                    return EvalOutcome(category=STATUS_SKIP_NON_DETERMINISTIC, actual_path=actual_path)
                if (
                    pg_res.rows
                    and yaap_res.rows
                    and len(pg_res.rows[0]) != len(yaap_res.rows[0])
                ):
                    if not self._recheck_pg_deterministic(sql, pg_res, ordered=props.has_top_level_order_by):
                        return EvalOutcome(category=STATUS_SKIP_NON_DETERMINISTIC, actual_path=actual_path)
                    return EvalOutcome(
                        category=BUG_WRONG_RESULT,
                        bug_status=BUG_WRONG_RESULT,
                        actual_path=actual_path,
                        detail=(
                            f"Truncated column-arity mismatch: pg_cols={len(pg_res.rows[0])} "
                            f"vs yaap_cols={len(yaap_res.rows[0])}"
                        ),
                        explain_text=explain_text[:2000],
                    )

                pg_total: Optional[int] = (
                    pg_res.rowcount if pg_res.rowcount > MAX_COMPARE_ROWS else None
                )
                yaap_total: Optional[int] = (
                    yaap_res.rowcount if yaap_res.rowcount > MAX_COMPARE_ROWS else None
                )
                if (
                    (pg_total is None or yaap_total is None)
                    and props.stmt_kind in ("select", "with")
                    and _find_top_level_keyword(
                        sql, r"\bFOR\s+(?:UPDATE|NO\s+KEY\s+UPDATE|SHARE|KEY\s+SHARE)\b"
                    )
                    is None
                ):
                    cnt_sql = f"SELECT COUNT(*) FROM (\n{sql.strip().rstrip(';')}\n) AS _yaap_trunc_cnt"
                    pg_cnt = self.pg_session.execute(cnt_sql, timeout_ms=self.timeout_ms, explain=False)
                    yaap_cnt = self.yaap_session.execute(cnt_sql, timeout_ms=self.timeout_ms, explain=False)
                    if yaap_cnt.crashed or not self.cluster.is_alive():
                        bt, log_tail = (
                            self._recover_from_crash()
                            if recover_on_crash
                            else ("", self.cluster.read_log_tail(80))
                        )
                        return EvalOutcome(
                            category=BUG_CRASH,
                            bug_status=BUG_CRASH,
                            actual_path=actual_path,
                            detail="PostgreSQL backend crashed during truncated COUNT(*) verification under pg_yaap",
                            yaap_sqlstate=yaap_cnt.sqlstate,
                            yaap_error=yaap_cnt.error_msg[:500],
                            explain_text=explain_text[:2000],
                            backtrace=bt,
                            pg_log_tail=log_tail,
                        )
                    if (
                        not yaap_cnt.ok
                        and yaap_cnt.sqlstate.startswith("XX")
                        and (pg_cnt.ok or pg_cnt.sqlstate != yaap_cnt.sqlstate)
                        and not _is_known_pg_data_dependent_xx000(yaap_cnt.error_msg)
                    ):
                        return EvalOutcome(
                            category=BUG_INTERNAL_ERROR,
                            bug_status=BUG_INTERNAL_ERROR,
                            actual_path=actual_path,
                            detail=f"YAAP raised internal error during truncated COUNT(*): SQLSTATE={yaap_cnt.sqlstate}",
                            pg_sqlstate=pg_cnt.sqlstate,
                            yaap_sqlstate=yaap_cnt.sqlstate,
                            pg_error=pg_cnt.error_msg[:500],
                            yaap_error=yaap_cnt.error_msg[:500],
                            explain_text=explain_text[:2000],
                        )
                    if (
                        pg_cnt.ok != yaap_cnt.ok
                        and not pg_cnt.crashed
                        and pg_cnt.sqlstate != "57014"
                        and yaap_cnt.sqlstate != "57014"
                    ):
                        if (
                            (not yaap_cnt.ok)
                            and yaap_cnt.sqlstate == "42501"
                            and not _has_yaap_engine_error_marker(yaap_cnt.error_msg)
                        ):
                            return EvalOutcome(
                                category=STATUS_SKIP_STRICT_ACL,
                                actual_path=actual_path,
                            )
                        if (
                            (not pg_cnt.ok)
                            and yaap_cnt.ok
                            and (not pg_cnt.sqlstate.startswith("21"))
                            and (
                                _is_valid_unordered_limit_runtime_error(
                                    pg_cnt.sqlstate, pg_cnt.error_msg
                                )
                                or _is_pg_indeterminate_collation_error(
                                    pg_cnt.sqlstate, pg_cnt.error_msg
                                )
                            )
                        ):
                            # Fall through with pg_total/yaap_total unset so the
                            # truncated ORDER BY prefix check below still runs.
                            pass
                        else:
                            return EvalOutcome(
                                category=BUG_ERROR_MISMATCH,
                                bug_status=BUG_ERROR_MISMATCH,
                                actual_path=actual_path,
                                detail=(
                                    f"Truncated COUNT(*) error parity mismatch: "
                                    f"pg_ok={pg_cnt.ok}({pg_cnt.sqlstate}) vs "
                                    f"yaap_ok={yaap_cnt.ok}({yaap_cnt.sqlstate})"
                                ),
                                pg_sqlstate=pg_cnt.sqlstate,
                                yaap_sqlstate=yaap_cnt.sqlstate,
                                pg_error=pg_cnt.error_msg[:500],
                                yaap_error=yaap_cnt.error_msg[:500],
                                explain_text=explain_text[:2000],
                            )
                    if (
                        pg_cnt.ok
                        and yaap_cnt.ok
                        and not pg_cnt.truncated
                        and not yaap_cnt.truncated
                        and len(pg_cnt.rows) == 1
                        and len(yaap_cnt.rows) == 1
                        and len(pg_cnt.rows[0]) == 1
                        and len(yaap_cnt.rows[0]) == 1
                        and pg_cnt.rows[0][0] is not None
                        and yaap_cnt.rows[0][0] is not None
                    ):
                        try:
                            pg_total = int(pg_cnt.rows[0][0])
                            yaap_total = int(yaap_cnt.rows[0][0])
                        except ValueError:
                            pass

                if pg_total is not None and yaap_total is not None and pg_total != yaap_total:
                    if not self._recheck_pg_deterministic(sql, pg_res, ordered=props.has_top_level_order_by):
                        return EvalOutcome(category=STATUS_SKIP_NON_DETERMINISTIC, actual_path=actual_path)
                    return EvalOutcome(
                        category=BUG_WRONG_RESULT,
                        bug_status=BUG_WRONG_RESULT,
                        actual_path=actual_path,
                        detail=f"Truncated total row-count mismatch: pg_total={pg_total} vs yaap_total={yaap_total}",
                        explain_text=explain_text[:2000],
                    )

                if props.has_top_level_order_by:
                    eq_pref, pref_diff = compare_sqlsmith_results(
                        pg_res.rows,
                        yaap_res.rows,
                        col_type_oids=pg_res.col_type_oids,
                        ordered=True,
                        numeric_mode=self.numeric_mode,
                    )
                    if not eq_pref:
                        ties_ok, tie_err = _verify_order_by_tie_keys(
                            sql,
                            pg_res.rows,
                            yaap_res.rows,
                            col_type_oids=pg_res.col_type_oids,
                            numeric_mode=self.numeric_mode,
                        )
                        if not ties_ok:
                            if not self._recheck_pg_deterministic(sql, pg_res, ordered=True):
                                return EvalOutcome(
                                    category=STATUS_SKIP_NON_DETERMINISTIC, actual_path=actual_path
                                )
                            return EvalOutcome(
                                category=BUG_WRONG_RESULT,
                                bug_status=BUG_WRONG_RESULT,
                                actual_path=actual_path,
                                detail=f"Truncated ORDER BY prefix mismatch: {tie_err or pref_diff}",
                                explain_text=explain_text[:2000],
                            )
                elif (
                    pg_total is not None
                    and yaap_total == pg_total
                    and len(pg_res.rows) == len(yaap_res.rows)
                    and len(pg_res.rows) > 0
                    and pg_total < 2 * len(pg_res.rows)
                    and self.numeric_mode == "strict"
                    and FLOAT4OID not in pg_res.col_type_oids
                    and FLOAT8OID not in pg_res.col_type_oids
                ):
                    fetched_n = len(pg_res.rows)
                    min_overlap = 2 * fetched_n - pg_total
                    c_pg = Counter(_canonical_sort_key(r, pg_res.col_type_oids) for r in pg_res.rows)
                    c_yaap = Counter(_canonical_sort_key(r, pg_res.col_type_oids) for r in yaap_res.rows)
                    overlap = sum((c_pg & c_yaap).values())
                    if overlap < min_overlap:
                        if not self._recheck_pg_deterministic(sql, pg_res, ordered=False):
                            return EvalOutcome(
                                category=STATUS_SKIP_NON_DETERMINISTIC, actual_path=actual_path
                            )
                        return EvalOutcome(
                            category=BUG_WRONG_RESULT,
                            bug_status=BUG_WRONG_RESULT,
                            actual_path=actual_path,
                            detail=(
                                f"Truncated multiset pigeonhole overlap violation: "
                                f"overlap={overlap} < required_min={min_overlap} "
                                f"(fetched={fetched_n}, total={pg_total})"
                            ),
                            explain_text=explain_text[:2000],
                        )

                return EvalOutcome(category=STATUS_PASS_LARGE_TRUNCATED, actual_path=actual_path)
            if props.has_non_repeatable_tablesample or props.has_volatile_hint:
                return EvalOutcome(category=STATUS_SKIP_NON_DETERMINISTIC, actual_path=actual_path)
            if not self._recheck_pg_deterministic(sql, pg_res, ordered=props.has_top_level_order_by):
                return EvalOutcome(category=STATUS_SKIP_NON_DETERMINISTIC, actual_path=actual_path)
            return EvalOutcome(
                category=BUG_WRONG_RESULT,
                bug_status=BUG_WRONG_RESULT,
                actual_path=actual_path,
                detail=(
                    f"Truncated row-count mismatch: pg_rows={len(pg_res.rows)} (trunc={pg_res.truncated}) "
                    f"vs yaap_rows={len(yaap_res.rows)} (trunc={yaap_res.truncated})"
                ),
                explain_text=explain_text[:2000],
            )

        # 9. DML without RETURNING -> verify affected rowcount when available
        if (
            props.stmt_kind in ("insert", "update", "delete", "merge")
            and not pg_res.rows
            and not yaap_res.rows
            and pg_res.col_type_oids == ()
            and yaap_res.col_type_oids == ()
        ):
            if pg_res.rowcount == yaap_res.rowcount:
                return EvalOutcome(category=STATUS_PASS, actual_path=actual_path)
            if props.has_non_repeatable_tablesample or props.has_volatile_hint:
                return EvalOutcome(category=STATUS_SKIP_NON_DETERMINISTIC, actual_path=actual_path)
            if not self._recheck_pg_deterministic(sql, pg_res, ordered=False):
                return EvalOutcome(category=STATUS_SKIP_NON_DETERMINISTIC, actual_path=actual_path)
            return EvalOutcome(
                category=BUG_WRONG_RESULT,
                bug_status=BUG_WRONG_RESULT,
                actual_path=actual_path,
                detail=f"DML rowcount mismatch: pg={pg_res.rowcount} vs yaap={yaap_res.rowcount}",
                explain_text=explain_text[:2000],
            )

        # 10. Row comparison
        eq_unordered, diff_unordered = compare_sqlsmith_results(
            pg_res.rows,
            yaap_res.rows,
            col_type_oids=pg_res.col_type_oids,
            ordered=False,
            numeric_mode=self.numeric_mode,
        )
        if props.has_top_level_order_by:
            if not eq_unordered:
                if props.has_unordered_order_sensitive_agg and _rows_match_with_unordered_agg_cells(
                    pg_res.rows,
                    yaap_res.rows,
                    col_type_oids=pg_res.col_type_oids,
                    numeric_mode=self.numeric_mode,
                ):
                    return EvalOutcome(category=STATUS_SKIP_NON_DETERMINISTIC, actual_path=actual_path)
                if props.has_non_repeatable_tablesample or props.has_volatile_hint:
                    return EvalOutcome(category=STATUS_SKIP_NON_DETERMINISTIC, actual_path=actual_path)
                if not self._recheck_pg_deterministic(sql, pg_res, ordered=False):
                    return EvalOutcome(category=STATUS_SKIP_NON_DETERMINISTIC, actual_path=actual_path)
                return EvalOutcome(
                    category=BUG_WRONG_RESULT,
                    bug_status=BUG_WRONG_RESULT,
                    actual_path=actual_path,
                    detail=diff_unordered,
                    explain_text=explain_text[:2000],
                )
            eq_ordered, diff_ordered = compare_sqlsmith_results(
                pg_res.rows,
                yaap_res.rows,
                col_type_oids=pg_res.col_type_oids,
                ordered=True,
                numeric_mode=self.numeric_mode,
            )
            if eq_ordered:
                return EvalOutcome(category=STATUS_PASS, actual_path=actual_path)
            if props.has_non_repeatable_tablesample or props.has_volatile_hint:
                return EvalOutcome(category=STATUS_SKIP_NON_DETERMINISTIC, actual_path=actual_path)
            if not self._recheck_pg_deterministic(sql, pg_res, ordered=True):
                return EvalOutcome(category=STATUS_SKIP_NON_DETERMINISTIC, actual_path=actual_path)
            ties_ok, tie_err = _verify_order_by_tie_keys(
                sql,
                pg_res.rows,
                yaap_res.rows,
                col_type_oids=pg_res.col_type_oids,
                numeric_mode=self.numeric_mode,
            )
            if not ties_ok:
                return EvalOutcome(
                    category=BUG_WRONG_RESULT,
                    bug_status=BUG_WRONG_RESULT,
                    actual_path=actual_path,
                    detail=tie_err or diff_ordered,
                    explain_text=explain_text[:2000],
                )
            return EvalOutcome(category=STATUS_SKIP_ORDER_TIE, actual_path=actual_path)

        if eq_unordered:
            return EvalOutcome(category=STATUS_PASS, actual_path=actual_path)

        # Unordered mismatch -> skip non-repeatable sampling, session-volatile funcs,
        # unordered aggregate element permutations (when exact multiset matches),
        # or unordered LIMIT subset differences before running deterministic check.
        if props.has_unordered_order_sensitive_agg and _rows_match_with_unordered_agg_cells(
            pg_res.rows,
            yaap_res.rows,
            col_type_oids=pg_res.col_type_oids,
            numeric_mode=self.numeric_mode,
        ):
            return EvalOutcome(category=STATUS_SKIP_NON_DETERMINISTIC, actual_path=actual_path)
        if props.has_non_repeatable_tablesample or props.has_volatile_hint:
            return EvalOutcome(category=STATUS_SKIP_NON_DETERMINISTIC, actual_path=actual_path)
        if props.has_inner_unordered_limit or props.has_top_level_limit_expr:
            return EvalOutcome(category=STATUS_SKIP_UNORDERED_LIMIT, actual_path=actual_path)
        if props.top_level_limit is not None:
            if len(pg_res.rows) == len(yaap_res.rows) == props.top_level_limit:
                return EvalOutcome(category=STATUS_SKIP_UNORDERED_LIMIT, actual_path=actual_path)

        # Self-consistency re-check on PG to suppress TABLESAMPLE / random() / volatile fns
        if not self._recheck_pg_deterministic(sql, pg_res, ordered=False):
            return EvalOutcome(category=STATUS_SKIP_NON_DETERMINISTIC, actual_path=actual_path)

        yaap_recheck = self.yaap_session.execute(sql, timeout_ms=self.timeout_ms, explain=False)
        intermittent = False
        if yaap_recheck.ok:
            eq_yaap, _ = compare_sqlsmith_results(
                pg_res.rows,
                yaap_recheck.rows,
                col_type_oids=pg_res.col_type_oids,
                ordered=False,
                numeric_mode=self.numeric_mode,
            )
            intermittent = eq_yaap  # differed once, matched on second run -> race/non-deterministic bug

        return EvalOutcome(
            category=BUG_WRONG_RESULT,
            bug_status=BUG_WRONG_RESULT,
            actual_path=actual_path,
            detail=diff_unordered,
            explain_text=explain_text[:2000],
            intermittent=intermittent,
        )

    def _write_in_flight_journal(self, sql: str, query_index: int) -> None:
        if not self.out_dir:
            return
        self.out_dir.mkdir(parents=True, exist_ok=True)
        journal = self.out_dir / "in_flight.sql"
        tmp_journal = self.out_dir / ".in_flight.sql.tmp"
        guc_lines = "\n".join(
            f"SET {k} = '{str(v).replace(chr(39), chr(39) * 2)}';"
            for k, v in sorted(self.yaap_session_gucs.items())
        )
        payload = (
            f"-- IN-FLIGHT SQLSMITH STATEMENT (shard={self.shard_name} seed={self.seed} query_index={query_index})\n"
            f"{guc_lines}\n"
            f"BEGIN;\n"
            f"{sql.rstrip(';')};\n"
            f"ROLLBACK;\n"
        )
        with tmp_journal.open("w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        tmp_journal.replace(journal)

    def _clear_in_flight_journal(self) -> None:
        if not self.out_dir:
            return
        journal = self.out_dir / "in_flight.sql"
        journal.unlink(missing_ok=True)

    def process_query(self, sql: str, query_index: int) -> bool:
        """Process one SQL statement; returns False if crash cap exceeded."""
        props = analyze_sql_determinism(sql)
        self.stats["total_queries"] += 1
        self.stmt_kinds[props.stmt_kind] += 1

        self._write_in_flight_journal(sql, query_index)
        outcome = self.evaluate_statement(sql, props, recover_on_crash=True)
        self.stats[f"cat:{outcome.category}"] += 1
        if outcome.actual_path == "yaap":
            self.stats["yaap_claimed"] += 1
        elif outcome.actual_path == "pg_fallback":
            self.stats["pg_fallback"] += 1
        elif outcome.actual_path == "error":
            self.stats["explain_error"] += 1

        if outcome.bug_status:
            self.stats["bugs_total"] += 1
            if outcome.bug_status == BUG_CRASH:
                self.stats["crashes"] += 1

            fp, summary = compute_bug_fingerprint(
                status=outcome.bug_status,
                actual_path=outcome.actual_path,
                pg_sqlstate=outcome.pg_sqlstate,
                yaap_sqlstate=outcome.yaap_sqlstate,
                yaap_error=outcome.yaap_error,
                explain_text=outcome.explain_text,
                backtrace=outcome.backtrace,
                pg_log_tail=outcome.pg_log_tail,
            )
            existing = self.bugs_by_fp.get(fp)
            should_persist = False
            if existing is None:
                self.bugs_by_fp[fp] = BugRecord(
                    fingerprint=fp,
                    status=outcome.bug_status,
                    summary=summary,
                    actual_path=outcome.actual_path,
                    stmt_kind=props.stmt_kind,
                    count=1,
                    shard=self.shard_name,
                    seed=self.seed,
                    query_index=query_index,
                    original_sql=sql,
                    minimized_sql=sql,
                    pg_sqlstate=outcome.pg_sqlstate,
                    yaap_sqlstate=outcome.yaap_sqlstate,
                    pg_error=outcome.pg_error,
                    yaap_error=outcome.yaap_error,
                    detail=outcome.detail,
                    explain_text=outcome.explain_text,
                    backtrace=outcome.backtrace,
                    pg_log_tail=outcome.pg_log_tail,
                    gucs=dict(self.yaap_gucs),
                    intermittent=outcome.intermittent,
                )
                should_persist = True
            else:
                existing.count += 1
                if len(sql) < len(existing.original_sql):
                    existing.original_sql = sql
                    existing.minimized_sql = sql
                    existing.query_index = query_index
                    should_persist = True

            if should_persist and self.out_dir:
                persist_single_bug_artifact(self.out_dir, self.bugs_by_fp[fp])

            if self.stats["crashes"] >= self.max_crashes or self.consecutive_restart_failures >= 5:
                self._clear_in_flight_journal()
                return False
        self._clear_in_flight_journal()
        return True

    def minimize_bugs(self, top_k: int = 10) -> None:
        """Minimize non-intermittent unique bugs before persisting artifacts."""
        if top_k <= 0 or not self.cluster.is_alive():
            return
        # Prioritize non-crash bugs first (fast, no restarts), then crash bugs
        ordered_bugs = sorted(
            self.bugs_by_fp.values(),
            key=lambda b: (1 if b.status == BUG_CRASH else 0, -b.count, len(b.original_sql)),
        )
        minimized = 0
        for bug in ordered_bugs:
            if minimized >= top_k:
                break
            if bug.intermittent or bug.status == BUG_HANG_TIMEOUT or not self.cluster.is_alive():
                continue

            def _repro(cand_sql: str) -> bool:
                c_props = analyze_sql_determinism(cand_sql)
                res = self.evaluate_statement(cand_sql, c_props, recover_on_crash=True)
                if res.bug_status != bug.status:
                    return False
                if bug.status == BUG_CRASH:
                    fp2, _ = compute_bug_fingerprint(
                        status=res.bug_status,
                        actual_path=res.actual_path,
                        pg_sqlstate=res.pg_sqlstate,
                        yaap_sqlstate=res.yaap_sqlstate,
                        yaap_error=res.yaap_error,
                        explain_text=res.explain_text,
                        backtrace=res.backtrace,
                        pg_log_tail=res.pg_log_tail,
                    )
                    return fp2 == bug.fingerprint
                return True

            sr_probes = 30 if bug.status == BUG_CRASH else 200
            reduced = minimize_with_sqlreduce(
                bug.original_sql,
                _repro,
                max_probes=sr_probes,
                max_seconds=45.0,
            )
            if reduced:
                bug.minimized_sql = reduced
                bug.minimizer = "sqlreduce"
            else:
                bi_probes = 12 if bug.status == BUG_CRASH else 35
                bug.minimized_sql = minimize_sqlsmith_query(
                    bug.original_sql, _repro, max_probes=bi_probes, max_seconds=15.0
                )
                bug.minimizer = "builtin"
            if bug.status != BUG_CRASH and bug.actual_path in ("yaap", "error") and self.cluster.is_alive():
                culprit = self._bisect_culprit_optimizer_pass(bug.minimized_sql, bug)
                if culprit:
                    bug.culprit_optimizer_pass = culprit
            minimized += 1

    def _bisect_culprit_optimizer_pass(self, sql: str, bug: BugRecord) -> str:
        """Bisect pg_yaap.disabled_optimizers to isolate the offending optimizer pass."""
        props = analyze_sql_determinism(sql)

        def _still_fails(disabled_csv: str) -> bool:
            if not self.cluster.is_alive():
                return False
            probe_gucs = {
                **self.yaap_session_gucs,
                "pg_yaap.disabled_optimizers": disabled_csv,
            }
            saved_session = self.yaap_session
            probe_session = self._make_session(probe_gucs)
            try:
                self.yaap_session = probe_session
                res = self.evaluate_statement(sql, props, recover_on_crash=False)
                return res.bug_status == bug.status
            finally:
                self.yaap_session = saved_session
                probe_session.close()

        if _still_fails("all"):
            return ""
        candidates = list(ALL_OPTIMIZER_PASSES)
        while len(candidates) > 1:
            mid = len(candidates) // 2
            left = candidates[:mid]
            if not _still_fails(",".join(left)):
                candidates = left
            else:
                candidates = candidates[mid:]
        if candidates and not _still_fails(candidates[0]):
            return candidates[0]
        for p in ALL_OPTIMIZER_PASSES:
            if not _still_fails(p):
                return p
        return "multiple"


def persist_single_bug_artifact(out_dir: Path, bug: BugRecord) -> Path:
    """Persist one discovered bug directory immediately so runner aborts never lose repros."""
    bdir = out_dir / "bugs" / bug.fingerprint
    bdir.mkdir(parents=True, exist_ok=True)
    write_json_report(bdir / "bug.json", asdict(bug))
    guc_lines = "\n".join(
        f"SET {k} = '{str(v).replace(chr(39), chr(39) * 2)}';"
        for k, v in bug.gucs.items()
        if k not in ("pg_yaap.enabled", "pg_yaap.verify_optimizer")
    )
    culprit_comment = (
        f"-- Culprit optimizer pass: {bug.culprit_optimizer_pass}\n"
        if bug.culprit_optimizer_pass
        else ""
    )
    (bdir / "repro.sql").write_text(
        f"-- SQLsmith fingerprint: {bug.fingerprint}\n"
        f"-- Status: {bug.status} ({bug.actual_path})\n"
        f"-- Summary: {bug.summary}\n"
        f"{culprit_comment}"
        f"-- Shard: {bug.shard} | Seed: {bug.seed} | QueryIndex: {bug.query_index} | Count: {bug.count}\n\n"
        f"SET pg_yaap.enabled = on;\n"
        f"SET pg_yaap.verify_optimizer = on;\n"
        f"{guc_lines}\n"
        f"BEGIN;\n"
        f"{bug.minimized_sql.rstrip(';')};\n"
        f"ROLLBACK;\n"
    )
    (bdir / "original.sql").write_text(bug.original_sql.rstrip(";") + ";\n")
    if bug.explain_text:
        (bdir / "explain.txt").write_text(bug.explain_text + "\n")
    if bug.backtrace:
        (bdir / "backtrace.txt").write_text(bug.backtrace + "\n")
    if bug.pg_log_tail:
        (bdir / "postgres_log_tail.txt").write_text(bug.pg_log_tail + "\n")
    return bdir


def write_sqlsmith_artifacts(
    out_dir: Path,
    harness: SqlsmithHarness,
    meta: dict,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    bugs_list = [asdict(b) for b in harness.bugs_by_fp.values()]
    summary_payload = {
        "meta": meta,
        "stats": dict(harness.stats),
        "stmt_kinds": dict(harness.stmt_kinds),
        "unique_bugs": len(bugs_list),
        "bugs": bugs_list,
    }
    write_json_report(out_dir / "summary.json", summary_payload)

    for bug in harness.bugs_by_fp.values():
        persist_single_bug_artifact(out_dir, bug)

    lines = [
        f"# SQLsmith Differential Fuzz Report (`{harness.shard_name}`)",
        "",
        f"- **Commit**: `{meta['git_commit']}`",
        f"- **PostgreSQL**: `{meta['pg_version']}`",
        f"- **Backend Driver**: `{'psycopg2' if HAS_PSYCOPG2 else 'psql'}`",
        f"- **Minimizer**: `{'sqlreduce' if meta.get('sqlreduce_available') else 'builtin'}`",
        f"- **Duration**: `{meta['elapsed_seconds']:.1f}s`",
        f"- **Total Queries**: `{harness.stats['total_queries']}`",
        f"- **YAAP Claimed**: `{harness.stats['yaap_claimed']}` | **PG Fallback**: `{harness.stats['pg_fallback']}` | **Explain Error**: `{harness.stats['explain_error']}`",
        f"- **Unique Bugs**: `{len(bugs_list)}` (`{harness.stats['bugs_total']}` total hits, `{harness.stats['crashes']}` crashes)",
        "",
        "## Category Breakdown",
        "",
        "| Category | Count |",
        "| --- | ---: |",
    ]
    for k, v in sorted(harness.stats.items()):
        if k.startswith("cat:"):
            lines.append(f"| `{k[4:]}` | {v} |")

    lines += ["", "## Statement Kinds", "", "| Kind | Count |", "| --- | ---: |"]
    for k, v in sorted(harness.stmt_kinds.items()):
        lines.append(f"| `{k}` | {v} |")

    if bugs_list:
        lines += ["", "## Unique Bugs", ""]
        for b in harness.bugs_by_fp.values():
            lines += [
                f"### `{b.fingerprint}` `{b.status}` (`{b.actual_path}`, hits={b.count})",
                f"- **Summary**: {b.summary}",
                f"- **Detail**: {b.detail}",
                "```sql",
                b.minimized_sql.strip(),
                "```",
                "",
            ]

    report_path = out_dir / "REPORT.md"
    report_path.write_text("\n".join(lines) + "\n")
    return report_path


def _run_sqlsmith_stream(
    cluster: DisposablePGCluster,
    harness: SqlsmithHarness,
    sqlsmith_bin: Path,
    base_seed: int,
    exclude_catalog: bool,
    duration_seconds: int,
    max_queries: int,
) -> None:
    deadline = time.monotonic() + duration_seconds if duration_seconds > 0 else float("inf")
    restart_idx = 0
    empty_runs = 0
    q_idx = 0
    conninfo = cluster.pg_conninfo(user=FUZZ_DB_USER)

    while time.monotonic() < deadline and (max_queries <= 0 or q_idx < max_queries):
        cur_seed = base_seed + restart_idx
        cmd = [
            str(sqlsmith_bin),
            "--dry-run",
            f"--target={conninfo}",
            f"--seed={cur_seed}",
        ]
        if exclude_catalog:
            cmd.append("--exclude-catalog")

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        produced_this_run = 0
        stop_requested = False

        try:
            for stmt in iter_sql_statements(proc.stdout, yield_trailing=False):
                if time.monotonic() >= deadline or (max_queries > 0 and q_idx >= max_queries):
                    stop_requested = True
                    break
                produced_this_run += 1
                q_idx += 1
                keep_going = harness.process_query(stmt, query_index=q_idx)
                if not keep_going:
                    stop_requested = True
                    break
        finally:
            if stop_requested:
                if proc.poll() is None:
                    proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
            else:
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    proc.wait(timeout=5)
            if proc.stdout:
                proc.stdout.close()
            stderr_tail = proc.stderr.read() if proc.stderr else ""
            if proc.stderr:
                proc.stderr.close()

        if stop_requested:
            break

        if produced_this_run == 0:
            if proc.returncode not in (0, None):
                raise RuntimeError(
                    f"sqlsmith failed before producing any queries (rc={proc.returncode}): {stderr_tail.strip()}"
                )
            empty_runs += 1
            if empty_runs >= 3:
                raise RuntimeError(f"sqlsmith produced 0 queries across {empty_runs} runs: {stderr_tail.strip()}")
        else:
            empty_runs = 0
        restart_idx += 1
        harness.stats["sqlsmith_restarts"] += 1


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="pg_yaap Vanilla SQLsmith Mixed-Workload Differential Fuzzer")
    parser.add_argument("--pg-bin", default="", help="Path to PostgreSQL bin directory")
    parser.add_argument("--yaap-lib", default="", help="Path to pg_yaap shared library")
    parser.add_argument("--sqlsmith-bin", default="sqlsmith", help="Path to sqlsmith binary")
    parser.add_argument("--sql-file", default="", help="Optional replay/smoke SQL file instead of spawning sqlsmith")
    parser.add_argument("--shard", default="local", help="Shard identifier")
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--duration-seconds", type=int, default=300, help="Time budget in seconds (0 = unlimited when --max-queries/--sql-file)")
    parser.add_argument("--max-queries", type=int, default=0, help="Max statements to evaluate (0 = unlimited)")
    parser.add_argument("--statement-timeout-ms", type=int, default=5000)
    parser.add_argument("--exclude-catalog", action="store_true", help="Pass --exclude-catalog to sqlsmith")
    parser.add_argument("--routing-mode", choices=["auto", "force"], default="force")
    parser.add_argument("--numeric-mode", choices=["strict", "bounded"], default="strict")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--jit", choices=["auto", "off", "required"], default="auto")
    parser.add_argument("--memory-limit", type=int, default=256)
    parser.add_argument("--core-dir", default="", help="Directory where kernel.core_pattern writes core files")
    parser.add_argument("--minimize-top-k", type=int, default=10)
    parser.add_argument("--max-crashes", type=int, default=200)
    parser.add_argument("--output-dir", default="build/sqlsmith_diff")
    parser.add_argument("--fail-on-bugs", action="store_true")
    parser.add_argument(
        "--min-yaap-claim-pct",
        type=float,
        default=0.0,
        help="Fail non-zero if yaap_claimed / total_queries percentage falls below threshold",
    )
    args = parser.parse_args(argv)

    repo_root = default_repo_root()
    pg_bin = discover_pg_bin(args.pg_bin or None)
    yaap_lib = discover_yaap_lib(args.yaap_lib or None, repo_root=repo_root)
    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = repo_root / out_dir
    core_dir = Path(args.core_dir) if args.core_dir else None

    yaap_gucs = {
        "pg_yaap.routing_mode": args.routing_mode,
        "pg_yaap.numeric_mode": args.numeric_mode,
        "pg_yaap.parallel_max_workers": str(args.workers),
        "pg_yaap.jit": args.jit,
        "pg_yaap.memory_limit": str(args.memory_limit),
    }

    pg_ver = subprocess.check_output([str(pg_bin / "postgres"), "--version"], text=True).strip()
    t_start = time.monotonic()

    print(
        f"[sqlsmith-diff] shard={args.shard} seed={args.seed} duration={args.duration_seconds}s "
        f"driver={'psycopg2' if HAS_PSYCOPG2 else 'psql'} "
        f"minimizer={'sqlreduce' if HAS_SQLREDUCE else 'builtin'} gucs={yaap_gucs}"
    )

    with DisposablePGCluster(
        pg_bin=pg_bin,
        yaap_lib=yaap_lib,
        shared_preload=True,
        extra_pg_opts=["-c max_locks_per_transaction=256", "-c lc_messages='C'"],
        prefix=f"pg_yaap_smith_{args.shard}_",
    ) as cluster:
        init_res = cluster.exec_sql(CORPUS_SCHEMA_SQL + "\n" + SQLSMITH_EXTRA_SCHEMA_SQL, timeout=60.0)
        if not init_res.ok:
            raise RuntimeError(f"Failed to initialize sqlsmith schema:\n{init_res.stderr}")

        harness = SqlsmithHarness(
            cluster=cluster,
            pg_bin=pg_bin,
            yaap_gucs=yaap_gucs,
            numeric_mode=args.numeric_mode,
            timeout_ms=args.statement_timeout_ms,
            core_dir=core_dir,
            shard_name=args.shard,
            seed=args.seed,
            out_dir=out_dir,
            max_crashes=args.max_crashes,
        )
        try:
            if args.sql_file:
                with open(args.sql_file, "r", encoding="utf-8", errors="replace") as fh:
                    for idx, stmt in enumerate(iter_sql_statements(fh, yield_trailing=True), 1):
                        if args.max_queries > 0 and idx > args.max_queries:
                            break
                        if args.duration_seconds > 0 and (time.monotonic() - t_start) >= args.duration_seconds:
                            break
                        if not harness.process_query(stmt, query_index=idx):
                            break
            else:
                _run_sqlsmith_stream(
                    cluster=cluster,
                    harness=harness,
                    sqlsmith_bin=Path(args.sqlsmith_bin),
                    base_seed=args.seed,
                    exclude_catalog=args.exclude_catalog,
                    duration_seconds=args.duration_seconds,
                    max_queries=args.max_queries,
                )

            if harness.bugs_by_fp and args.minimize_top_k > 0:
                print(f"[sqlsmith-diff] Minimizing up to {args.minimize_top_k} unique bug(s)...")
                harness.minimize_bugs(top_k=args.minimize_top_k)
        finally:
            harness.close()
            elapsed_s = time.monotonic() - t_start
            total_q = int(harness.stats["total_queries"])
            claimed_q = int(harness.stats["yaap_claimed"])
            claim_pct = (100.0 * claimed_q / total_q) if total_q > 0 else 0.0
            claim_gate_failed = bool(
                args.min_yaap_claim_pct > 0.0
                and (total_q == 0 or claim_pct < args.min_yaap_claim_pct)
            )
            meta = {
                "shard": args.shard,
                "seed": args.seed,
                "git_commit": git_commit_sha(repo_root),
                "pg_version": pg_ver,
                "yaap_lib": str(yaap_lib),
                "driver": "psycopg2" if HAS_PSYCOPG2 else "psql",
                "sqlreduce_available": HAS_SQLREDUCE,
                "routing_mode": args.routing_mode,
                "exclude_catalog": args.exclude_catalog,
                "duration_budget_seconds": args.duration_seconds,
                "elapsed_seconds": round(elapsed_s, 2),
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "yaap_claim_pct": round(claim_pct, 4),
                "min_yaap_claim_pct": args.min_yaap_claim_pct,
                "claim_rate_gate_failed": claim_gate_failed,
                "gucs": yaap_gucs,
            }
            report_path = write_sqlsmith_artifacts(out_dir, harness, meta)

    print(
        f"[sqlsmith-diff] Done shard={args.shard}: total={harness.stats['total_queries']} "
        f"yaap={harness.stats['yaap_claimed']} ({claim_pct:.2f}%) fallback={harness.stats['pg_fallback']} "
        f"unique_bugs={len(harness.bugs_by_fp)} report={report_path}"
    )
    if claim_gate_failed:
        print(
            f"[sqlsmith-diff] ERROR: YAAP claim rate {claim_pct:.2f}% ({claimed_q}/{total_q}) "
            f"is below --min-yaap-claim-pct {args.min_yaap_claim_pct:.2f}%",
            file=sys.stderr,
        )
        return 2
    if args.fail_on_bugs and harness.bugs_by_fp:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
