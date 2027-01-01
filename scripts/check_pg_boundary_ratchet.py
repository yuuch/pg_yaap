#!/usr/bin/env python3
"""Anti-PG-drift boundary ratchet, symbol audit, and PR guardrail checker.

Kept compatible with Python 3.6+ so `meson test` succeeds inside both modern CI
runners and `manylinux_2_28` (AlmaLinux 8) release containers.

Enforces four physical / structural defenses that complement
`scripts/check_layer_deps.sh`:
  1. Frozen Host-Bridge Signature Ratchet (`scripts/pg_boundary_ratchet.json`):
     locks member declarations on `HostRuntimeBridge`, `HostScalarFunction`,
     `ChunkAllocatorOps`, `StatsProvider`, `AccessPathProvider`,
     `PartitionPruner`, `HostIndexKeyBindingInfo`, `ExecHostTypeOps`,
     `ExecHostRuntimeOps`, and `EdgeOperatorFactoryOps`.
  2. Opaque `void*` Handle Ratchet: locks every `void*` / `shared_ptr<const void>`
     occurrence across standalone engine headers (`src/core/expression/`,
     `src/optimizer/`, `src/executor/{buffer_manager,row_store,compiler,runtime}/`,
     and non-leaf `src/executor/operators/`).
  3. Anti-Smuggling & Read-Only PG AST Invariants: forbids `extern "C"` forward
     declarations in standalone tiers and forbids PG AST mutators / `makeNode` /
     unguarded `copyObject` / PG-node `const_cast` in `src/postgres/binding/`.
  4. Static Archive Undefined-Symbol Audit (`--build-dir`): inspects `nm -u` on
     `libyaap_core.a`, `libyaap_optimizer.a`, `libyaap_executor_compiler.a`,
     `libyaap_executor_storage*.a`, `libyaap_executor_operators*.a`,
     `libyaap_executor_runtime.a`, and `libyaap_llvmjit.a` to block C or C++
     references to PostgreSQL / host symbols.
  5. Monotonic PR Diff Ratchet (`--diff-base <git-ref>`): blocks PRs that silently
     raise line budgets, add allowlist exemptions in `check_layer_deps.sh`, expand
     `pg_boundary_ratchet.json`, add new files under `src/postgres/binding/`, or
     grow `src/postgres/binding/` by more than +80 net lines unless explicitly
     unlocked (`--allow-expansion`, wired to the `allow-boundary-expansion` PR label).
"""

import argparse
import collections
import json
import os
import re
import shutil
import subprocess
import sys


DEFAULT_MANIFEST_REL = "scripts/pg_boundary_ratchet.json"
MAX_NET_BINDING_ADDED_LINES = 80

LOCKED_HOST_TYPES = [
    ("HostRuntimeBridge", "src/core/functions/host_runtime_bridge.hpp"),
    ("HostScalarFunction", "src/core/functions/scalar_function.hpp"),
    ("ChunkAllocatorOps", "src/core/vector/allocator.hpp"),
    ("StatsProvider", "src/optimizer/stats_provider.hpp"),
    ("AccessPathProvider", "src/optimizer/access_path_provider.hpp"),
    ("PartitionPruner", "src/optimizer/partition_pruner.hpp"),
    ("HostIndexKeyBindingInfo", "src/executor/common/exec_host_ops.hpp"),
    ("ExecHostTypeOps", "src/executor/common/exec_host_ops.hpp"),
    ("ExecHostRuntimeOps", "src/executor/common/exec_host_runtime.hpp"),
    ("EdgeOperatorFactoryOps", "src/executor/runtime/operator_factory.hpp"),
]

OPAQUE_VOID_SCAN_DIRS = [
    "src/core/expression",
    "src/optimizer",
    "src/executor/buffer_manager",
    "src/executor/row_store",
    "src/executor/compiler",
    "src/executor/operators/source",
    "src/executor/operators/filter_proj",
    "src/executor/operators/join",
    "src/executor/operators/aggregate",
    "src/executor/operators/sort_window",
    "src/executor/runtime",
]

STANDALONE_NO_EXTERN_C_DIRS = [
    "src/core",
    "src/optimizer",
    "src/executor/common",
    "src/executor/buffer_manager",
    "src/executor/row_store",
    "src/executor/compiler",
    "src/executor/operators/source",
    "src/executor/operators/filter_proj",
    "src/executor/operators/join",
    "src/executor/operators/aggregate",
    "src/executor/operators/sort_window",
    "src/executor/runtime",
]

GUARDRAIL_WATCH_FILES = {
    "AGENTS.md",
    "scripts/check_layer_deps.sh",
    "scripts/check_pg_boundary_ratchet.py",
    "scripts/pg_boundary_ratchet.json",
    "src/core/functions/host_runtime_bridge.hpp",
    "src/core/functions/scalar_function.hpp",
    "src/core/vector/allocator.hpp",
    "src/optimizer/stats_provider.hpp",
    "src/optimizer/access_path_provider.hpp",
    "src/optimizer/partition_pruner.hpp",
    "src/executor/common/exec_host_ops.hpp",
    "src/executor/common/exec_host_runtime.hpp",
    "src/executor/runtime/operator_factory.hpp",
}

BINDING_COPY_OBJECT_ALLOWLIST = {
    "src/postgres/binding/pg_query_readonly.cpp",
    "src/postgres/binding/query_binder_expr_call.cpp",
}

BINDING_PG_NODE_CONST_CAST_ALLOWLIST = {
    "src/postgres/binding/pg_query_readonly.cpp",
    "src/postgres/binding/plan_time_validator.cpp",
}

TOKEN_RE = re.compile(
    r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'',
    re.S,
)

VOID_PTR_RE = re.compile(r"\b(?:const\s+)?void\s*\*|<\s*(?:const\s+)?void\s*>")
EXTERN_C_RE = re.compile(r'\bextern\s+"C"(?:\s|\{|$)')

BINDING_FORBIDDEN_AST_MUTATION_RE = re.compile(
    r"\b("
    r"makeNode|newNode|query_tree_mutator|expression_tree_mutator|"
    r"raw_expression_tree_walker|lappend|lappend_int|lappend_oid|"
    r"lcons|lcons_int|lcons_oid|list_make[1-5](?:_int|_oid)?|"
    r"list_delete(?:_ptr|_int|_oid|_first|_last|_nth_cell)?|"
    r"list_concat|list_truncate"
    r")\s*\("
)

BINDING_COPY_OBJECT_RE = re.compile(r"\bcopyObject(?:Impl)?\s*\(")

BINDING_PG_NODE_CONST_CAST_RE = re.compile(
    r"\bconst_cast\s*<\s*(?:const\s+)?(?:::)?("
    r"Query|Node|Expr|Var|Const|Param|FuncExpr|OpExpr|BoolExpr|SubLink|"
    r"TargetEntry|RangeTblEntry|RangeTblRef|FromExpr|JoinExpr|List|ListCell|"
    r"SortGroupClause|WindowClause|GroupingSet|CommonTableExpr"
    r")\s*[*&]"
)

FORBIDDEN_C_PG_SYMBOL_RE = re.compile(
    r"^("
    r"palloc\w*|pfree|repalloc\w*|MemoryContext\w*|AllocSetContext\w*|"
    r"CurrentMemoryContext|TopMemoryContext|ErrorContext|"
    r"errstart\w*|errfinish|errmsg\w*|errcode\w*|errdetail\w*|errhint\w*|"
    r"elog\w*|ReThrowError|FlushErrorState|CopyErrorData|FreeErrorData|"
    r"PG_exception_stack|InterruptPending|QueryCancelPending|ProcDiePending|"
    r"ProcessInterrupts|check_stack_depth|"
    r"SearchSysCache\w*|ReleaseSysCache|SysCacheGetAttr\w*|"
    r"DirectFunctionCall\w*|OidFunctionCall\w*|FunctionCall\d*Coll|FunctionCallInvoke|"
    r"fmgr_info\w*|SPI_\w+|dsa_\w+|dsm_\w+|shm_toc_\w*|"
    r"LWLock\w*|SpinLock\w*|InitLatch|SetLatch|ResetLatch|WaitLatch\w*|BackendPidGetProc|"
    r"BufFile\w*|File(?:Close|Read|Write|Prefetch|Set\w*)|OpenTransientFile\w*|CloseTransientFile|"
    r"relation_open\w*|relation_close|table_open\w*|table_close|"
    r"index_open\w*|index_close|heap_\w+|index_getnext\w*|"
    r"exprType|exprTypmod|exprCollation|get_typlenbyval\w*|"
    r"eval_const_expressions|copyObject\w*|pg_\w+|Pg[A-Z]\w*"
    r")$"
)

FORBIDDEN_MANGLED_CPP_SUBSTRINGS = (
    "N4yaap8postgres",
    "11PgEdgeCodec",
    "16PgScalarFunction",
    "15PgStatsProvider",
    "20PgAccessPathProvider",
    "17PgPartitionPruner",
    "11QueryBinder",
)


def strip_comments_and_literals(src, keep_literals=False):
    def repl(match):
        tok = match.group(0)
        if keep_literals and (tok.startswith('"') or tok.startswith("'")):
            return tok
        return re.sub(r"[^\n]", " ", tok)

    return TOKEN_RE.sub(repl, src)


def normalize_ws(text):
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s*([,;()])\s*", r"\1 ", text)
    text = re.sub(r"\(\s+", "(", text)
    text = re.sub(r"\s+\)", ")", text)
    text = re.sub(r"\s+([,;])", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def extract_type_members(header_text, type_name):
    cleaned = strip_comments_and_literals(header_text, keep_literals=True)
    pat = re.compile(r"\b(?:class|struct)\s+" + re.escape(type_name) + r"\b[^{;]*\{")
    m = pat.search(cleaned)
    if not m:
        raise RuntimeError("Could not find class/struct {} definition".format(type_name))

    brace_open = m.end() - 1
    depth = 0
    pos = brace_open
    n = len(cleaned)
    while pos < n:
        ch = cleaned[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        pos += 1
    if depth != 0:
        raise RuntimeError("Unbalanced braces in class/struct {}".format(type_name))

    body = cleaned[brace_open + 1 : pos]
    members = []
    cur = []
    sub_brace = 0
    paren_depth = 0
    saw_close_paren_at_top = False

    i = 0
    while i < len(body):
        ch = body[i]
        if sub_brace == 0:
            if ch == "(":
                paren_depth += 1
                cur.append(ch)
            elif ch == ")":
                paren_depth = max(0, paren_depth - 1)
                if paren_depth == 0:
                    saw_close_paren_at_top = True
                cur.append(ch)
            elif ch == "{":
                if saw_close_paren_at_top and paren_depth == 0:
                    # Inline method body `{ ... }` -> collapse to `{}` and flush member
                    sub_brace = 1
                    i += 1
                    while i < len(body) and sub_brace > 0:
                        if body[i] == "{":
                            sub_brace += 1
                        elif body[i] == "}":
                            sub_brace -= 1
                        i += 1
                    stmt = normalize_ws("".join(cur) + " {}")
                    stmt = re.sub(r"^(?:public|protected|private)\s*:\s*", "", stmt)
                    if stmt:
                        members.append(stmt)
                    cur = []
                    saw_close_paren_at_top = False
                    continue
                else:
                    # Brace initializer e.g. `FunctionProperties props{};`
                    sub_brace = 1
                    cur.append(ch)
            elif ch == ";":
                stmt = normalize_ws("".join(cur))
                stmt = re.sub(r"^(?:public|protected|private)\s*:\s*", "", stmt)
                if stmt:
                    members.append(stmt)
                cur = []
                saw_close_paren_at_top = False
            else:
                cur.append(ch)
        else:
            cur.append(ch)
            if ch == "{":
                sub_brace += 1
            elif ch == "}":
                sub_brace -= 1
        i += 1

    return members


def collect_void_handle_entries(root_dir):
    entries = []
    for rel_dir in OPAQUE_VOID_SCAN_DIRS:
        abs_dir = os.path.join(root_dir, rel_dir)
        if not os.path.exists(abs_dir):
            continue
        for dp, dirnames, filenames in os.walk(abs_dir):
            dirnames.sort()
            for fn in sorted(filenames):
                if not fn.endswith((".h", ".hpp")):
                    continue
                abs_path = os.path.join(dp, fn)
                rel_path = os.path.relpath(abs_path, root_dir).replace(os.sep, "/")
                with open(abs_path, "r", encoding="utf-8", errors="replace") as fh:
                    raw = fh.read()
                cleaned = strip_comments_and_literals(raw)
                raw_lines = raw.splitlines()
                for idx, line in enumerate(cleaned.splitlines(), 1):
                    if VOID_PTR_RE.search(line):
                        entries.append(
                            "{}::{}".format(rel_path, normalize_ws(raw_lines[idx - 1]))
                        )
    return sorted(entries)


def build_current_snapshot(root_dir):
    host_interfaces = collections.OrderedDict()
    for type_name, rel_file in LOCKED_HOST_TYPES:
        abs_file = os.path.join(root_dir, rel_file)
        with open(abs_file, "r", encoding="utf-8", errors="replace") as fh:
            text = fh.read()
        host_interfaces[type_name] = collections.OrderedDict(
            [
                ("file", rel_file),
                ("members", extract_type_members(text, type_name)),
            ]
        )
    return collections.OrderedDict(
        [
            ("schema_version", 1),
            ("host_interfaces", host_interfaces),
            ("opaque_void_header_allowlist", collect_void_handle_entries(root_dir)),
        ]
    )


def check_manifest_ratchet(root_dir, manifest_path):
    errors = []
    if not os.path.isfile(manifest_path):
        return [
            "Missing boundary ratchet manifest: {}".format(manifest_path)
        ]

    try:
        with open(manifest_path, "r", encoding="utf-8") as fh:
            baseline = json.load(fh)
    except (OSError, ValueError) as exc:
        return [
            "Failed to load boundary ratchet manifest {}: {}".format(
                manifest_path, exc
            )
        ]
    if not isinstance(baseline, dict):
        return [
            "Invalid boundary ratchet manifest {}: expected a JSON object".format(
                manifest_path
            )
        ]

    base_ifaces = baseline.get("host_interfaces", {})
    if not isinstance(base_ifaces, dict):
        errors.append(
            "Invalid boundary ratchet manifest {}: 'host_interfaces' must be a JSON object".format(
                manifest_path
            )
        )
        base_ifaces = {}

    for type_name, rel_file in LOCKED_HOST_TYPES:
        abs_file = os.path.join(root_dir, rel_file)
        try:
            with open(abs_file, "r", encoding="utf-8", errors="replace") as fh:
                text = fh.read()
            cur_members = extract_type_members(text, type_name)
        except (OSError, RuntimeError) as exc:
            errors.append(
                "Failed to inspect locked host interface '{}' ({}): {}".format(
                    type_name, rel_file, exc
                )
            )
            continue

        if type_name not in base_ifaces:
            errors.append(
                "Host interface '{}' ({}) is not recorded in {}".format(
                    type_name, rel_file, DEFAULT_MANIFEST_REL
                )
            )
            continue
        base_entry = base_ifaces[type_name]
        if not isinstance(base_entry, dict) or not isinstance(
            base_entry.get("members", []), list
        ):
            errors.append(
                "Invalid manifest entry for host interface '{}' in {}".format(
                    type_name, DEFAULT_MANIFEST_REL
                )
            )
            continue
        base_members = base_entry.get("members", [])
        if base_members != cur_members:
            added = [m for m in cur_members if m not in base_members]
            removed = [m for m in base_members if m not in cur_members]
            msg_lines = [
                "Host-bridge signature drift in {} ({}):".format(
                    type_name, rel_file
                )
            ]
            for m in added:
                msg_lines.append("  + ADDED:   {}".format(m))
            for m in removed:
                msg_lines.append("  - REMOVED: {}".format(m))
            msg_lines.append(
                "  Do NOT add ad-hoc PG workarounds to host bridge interfaces."
            )
            errors.append("\n".join(msg_lines))

    base_void_list = baseline.get("opaque_void_header_allowlist", [])
    if not isinstance(base_void_list, list):
        errors.append(
            "Invalid boundary ratchet manifest {}: 'opaque_void_header_allowlist' must be a JSON array".format(
                manifest_path
            )
        )
        base_void_list = []
    base_voids = collections.Counter(base_void_list)
    try:
        cur_voids = collections.Counter(collect_void_handle_entries(root_dir))
    except OSError as exc:
        errors.append("Failed to scan standalone headers for opaque void* handles: {}".format(exc))
        return errors

    added_voids = []
    for item, count in sorted(cur_voids.items()):
        extra = count - base_voids.get(item, 0)
        for _ in range(max(0, extra)):
            added_voids.append(item)
    if added_voids:
        lines = [
            "Unauthorized opaque void* / void handle(s) added in standalone headers:"
        ]
        for item in added_voids:
            lines.append("  + {}".format(item))
        lines.append(
            "  Do NOT smuggle PostgreSQL AST/catalog/state pointers via void* into Core/Optimizer/Compiler headers."
        )
        errors.append("\n".join(lines))

    return errors


def check_source_invariants(root_dir):
    errors = []

    # 1. Zero `extern "C"` in standalone engine directories.
    extern_c_hits = []
    for rel_dir in STANDALONE_NO_EXTERN_C_DIRS:
        abs_dir = os.path.join(root_dir, rel_dir)
        if not os.path.exists(abs_dir):
            continue
        for dp, dirnames, filenames in os.walk(abs_dir):
            dirnames.sort()
            for fn in sorted(filenames):
                if not fn.endswith((".h", ".hpp", ".c", ".cpp")):
                    continue
                abs_path = os.path.join(dp, fn)
                rel_path = os.path.relpath(abs_path, root_dir).replace(os.sep, "/")
                with open(abs_path, "r", encoding="utf-8", errors="replace") as fh:
                    raw = fh.read()
                cleaned = strip_comments_and_literals(raw, keep_literals=True)
                raw_lines = raw.splitlines()
                for idx, line in enumerate(cleaned.splitlines(), 1):
                    if EXTERN_C_RE.search(line):
                        extern_c_hits.append(
                            "{}:{}: {}".format(rel_path, idx, raw_lines[idx - 1].strip())
                        )
    if extern_c_hits:
        errors.append(
            'extern "C" declarations are forbidden in standalone engine modules '
            "(src/core, src/optimizer, src/executor/{common,buffer_manager,row_store,compiler,runtime}, non-leaf operators):\n  "
            + "\n  ".join(extern_c_hits)
        )

    # 2. Read-only PG AST invariants in `src/postgres/binding/`.
    binding_dir = os.path.join(root_dir, "src/postgres/binding")
    if os.path.isdir(binding_dir):
        ast_mut_hits = []
        copy_obj_hits = []
        const_cast_hits = []
        for dp, dirnames, filenames in os.walk(binding_dir):
            dirnames.sort()
            for fn in sorted(filenames):
                if not fn.endswith((".h", ".hpp", ".c", ".cpp")):
                    continue
                abs_path = os.path.join(dp, fn)
                rel_path = os.path.relpath(abs_path, root_dir).replace(os.sep, "/")
                with open(abs_path, "r", encoding="utf-8", errors="replace") as fh:
                    raw = fh.read()
                cleaned = strip_comments_and_literals(raw)
                raw_lines = raw.splitlines()
                for idx, line in enumerate(cleaned.splitlines(), 1):
                    if BINDING_FORBIDDEN_AST_MUTATION_RE.search(line):
                        ast_mut_hits.append(
                            "{}:{}: {}".format(rel_path, idx, raw_lines[idx - 1].strip())
                        )
                    if (
                        rel_path not in BINDING_COPY_OBJECT_ALLOWLIST
                        and BINDING_COPY_OBJECT_RE.search(line)
                    ):
                        copy_obj_hits.append(
                            "{}:{}: {}".format(rel_path, idx, raw_lines[idx - 1].strip())
                        )
                    if (
                        rel_path not in BINDING_PG_NODE_CONST_CAST_ALLOWLIST
                        and BINDING_PG_NODE_CONST_CAST_RE.search(line)
                    ):
                        const_cast_hits.append(
                            "{}:{}: {}".format(rel_path, idx, raw_lines[idx - 1].strip())
                        )

        if ast_mut_hits:
            errors.append(
                "PostgreSQL AST construction/mutation calls are forbidden in src/postgres/binding/ "
                "(QueryBinder must remain a read-only PG AST -> Logical IR translator; "
                "implement rewrites in src/optimizer/):\n  " + "\n  ".join(ast_mut_hits)
            )
        if copy_obj_hits:
            errors.append(
                "copyObject/copyObjectImpl in src/postgres/binding/ is restricted to read-only "
                "isolation helpers (pg_query_readonly.cpp, query_binder_expr_call.cpp):\n  "
                + "\n  ".join(copy_obj_hits)
            )
        if const_cast_hits:
            errors.append(
                "const_cast on PostgreSQL AST nodes in src/postgres/binding/ is restricted to "
                "read-only walker adapters (pg_query_readonly.cpp, plan_time_validator.cpp):\n  "
                + "\n  ".join(const_cast_hits)
            )

    return errors


def resolve_nm_binary():
    for cand in ("nm", "llvm-nm"):
        found = shutil.which(cand)
        if found:
            return found
    return None


STANDALONE_ARCHIVE_SPECS = [
    ("libyaap_core.a", "src/core/libyaap_core.a", True),
    ("libyaap_optimizer.a", "src/optimizer/libyaap_optimizer.a", True),
    ("libyaap_executor_compiler.a", "libyaap_executor_compiler.a", True),
    ("libyaap_executor_storage.a", "libyaap_executor_storage.a", True),
    ("libyaap_executor_storage_hot.a", "libyaap_executor_storage_hot.a", True),
    ("libyaap_executor_operators.a", "libyaap_executor_operators.a", True),
    ("libyaap_executor_operators_hot.a", "libyaap_executor_operators_hot.a", True),
    ("libyaap_executor_runtime.a", "libyaap_executor_runtime.a", True),
    ("libyaap_llvmjit.a", "libyaap_llvmjit.a", False),
]


def check_archive_symbols(build_dir):
    errors = []
    nm_bin = resolve_nm_binary()
    if not nm_bin:
        return ["Could not locate `nm` or `llvm-nm` in PATH for archive symbol audit"]

    archives = [
        (label, os.path.join(build_dir, rel_path), required)
        for label, rel_path, required in STANDALONE_ARCHIVE_SPECS
    ]

    for label, archive_path, required in archives:
        if not os.path.isfile(archive_path):
            if required:
                errors.append("Expected static archive not found: {}".format(archive_path))
            continue

        proc = subprocess.Popen(
            [nm_bin, "-u", archive_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
        )
        out, err = proc.communicate()
        if proc.returncode != 0:
            errors.append(
                "nm -u failed on {} (rc={}): {}".format(
                    archive_path, proc.returncode, err.strip()
                )
            )
            continue

        bad_symbols = set()
        for raw_line in out.splitlines():
            line = raw_line.strip()
            if not line or line.endswith(":"):
                continue
            # Handle both BSD `nm -u` (`_sym`) and GNU `nm -u` (`U sym`) formats.
            parts = line.split()
            sym = parts[-1]
            # Strip ELF symbol version (`foo@GLIBC_2.2.5`)
            if "@" in sym:
                sym = sym.split("@", 1)[0]

            # Normalize leading Mach-O underscore:
            # On macOS, C symbol `palloc` is `_palloc` and C++ mangled `_ZN...` is `__ZN...`.
            if sym.startswith("__Z"):
                mangled = sym[1:]
            elif sym.startswith("_Z"):
                mangled = sym
            else:
                mangled = None

            if mangled is not None:
                for forbidden_sub in FORBIDDEN_MANGLED_CPP_SUBSTRINGS:
                    if forbidden_sub in mangled:
                        bad_symbols.add(sym)
                continue

            c_sym = sym[1:] if (sys.platform == "darwin" and sym.startswith("_")) else sym
            if FORBIDDEN_C_PG_SYMBOL_RE.match(c_sym):
                bad_symbols.add(c_sym)

        if bad_symbols:
            errors.append(
                "Forbidden PostgreSQL / host undefined symbol(s) found in {}:\n  {}".format(
                    label, ", ".join(sorted(bad_symbols))
                )
            )

    return errors


def run_git(root_dir, args):
    proc = subprocess.Popen(
        ["git"] + args,
        cwd=root_dir,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
    )
    out, err = proc.communicate()
    return proc.returncode, out, err


def parse_layer_deps_ratchet_state(script_text):
    budgets = {}
    for m in re.finditer(
        r'check_module_line_budget\s+"([^"]+)"\s+(\d+)', script_text
    ):
        budgets[m.group(1)] = int(m.group(2))

    # Capture inline `max_lines=220` / `max_combined_lines=1100` inside functions.
    for fn_name in (
        "check_filter_pushdown_single_responsibility",
        "check_plan_time_validator_budget",
    ):
        m_fn = re.search(
            re.escape(fn_name) + r"\s*\(\)\s*\{(.*?)\n\}", script_text, re.S
        )
        if m_fn:
            m_max = re.search(r"max_(?:combined_)?lines=(\d+)", m_fn.group(1))
            if m_max:
                budgets["fn:" + fn_name] = int(m_max.group(1))

    glob_exclusions = set(
        re.findall(r"--glob\s+['\"]!([^'\"]+)['\"]", script_text)
    )

    header_sets = {}
    for m_set in re.finditer(
        r"([A-Z0-9_]*ALLOWED_PG_HEADERS)\s*=\s*\{([^}]*)\}", script_text, re.S
    ):
        set_name = m_set.group(1)
        items = set(re.findall(r'"([^"]+)"', m_set.group(2)))
        header_sets[set_name] = items

    return budgets, glob_exclusions, header_sets


def check_pr_diff_ratchet(root_dir, diff_base):
    expansions = []
    notices = []

    rc, merge_base_out, err = run_git(root_dir, ["merge-base", diff_base, "HEAD"])
    base_rev = merge_base_out.strip() if rc == 0 and merge_base_out.strip() else diff_base

    rc, changed_out, err = run_git(
        root_dir, ["diff", "--name-only", "{}...HEAD".format(base_rev)]
    )
    if rc != 0:
        rc, changed_out, err = run_git(root_dir, ["diff", "--name-only", base_rev])
        if rc != 0:
            return ["git diff against '{}' failed: {}".format(diff_base, err.strip())], []

    changed_files = [f.strip() for f in changed_out.splitlines() if f.strip()]
    touched_guardrails = sorted(
        f for f in changed_files if f in GUARDRAIL_WATCH_FILES
    )
    if touched_guardrails:
        notices.append(
            "Guardrail / host-boundary files modified in PR: {}".format(
                ", ".join(touched_guardrails)
            )
        )

    # 1. Check monotonic ratchet on `scripts/check_layer_deps.sh`.
    if "scripts/check_layer_deps.sh" in changed_files:
        rc_base, base_layer_sh, _ = run_git(
            root_dir, ["show", "{}:scripts/check_layer_deps.sh".format(base_rev)]
        )
        cur_layer_path = os.path.join(root_dir, "scripts/check_layer_deps.sh")
        if rc_base == 0 and os.path.isfile(cur_layer_path):
            with open(cur_layer_path, "r", encoding="utf-8", errors="replace") as fh:
                cur_layer_sh = fh.read()
            base_budgets, base_excl, base_hdrs = parse_layer_deps_ratchet_state(
                base_layer_sh
            )
            cur_budgets, cur_excl, cur_hdrs = parse_layer_deps_ratchet_state(
                cur_layer_sh
            )

            for key, old_max in sorted(base_budgets.items()):
                if key not in cur_budgets:
                    if key.startswith("fn:") or os.path.exists(
                        os.path.join(root_dir, key)
                    ):
                        expansions.append(
                            "scripts/check_layer_deps.sh removed line budget for '{}' (was <= {})".format(
                                key, old_max
                            )
                        )
                elif cur_budgets[key] > old_max:
                    expansions.append(
                        "scripts/check_layer_deps.sh raised line budget for '{}': {} -> {}".format(
                            key, old_max, cur_budgets[key]
                        )
                    )

            added_excl = sorted(cur_excl - base_excl)
            for excl in added_excl:
                expansions.append(
                    "scripts/check_layer_deps.sh added new `!{}` glob exemption".format(
                        excl
                    )
                )

            for set_name, cur_items in sorted(cur_hdrs.items()):
                old_items = base_hdrs.get(set_name, set())
                for hdr in sorted(cur_items - old_items):
                    expansions.append(
                        "scripts/check_layer_deps.sh added PG header '{}' to {}".format(
                            hdr, set_name
                        )
                    )

    # 2. Check monotonic ratchet on `scripts/pg_boundary_ratchet.json`.
    if DEFAULT_MANIFEST_REL in changed_files:
        rc_base, base_manifest_raw, _ = run_git(
            root_dir, ["show", "{}:{}".format(base_rev, DEFAULT_MANIFEST_REL)]
        )
        cur_manifest_path = os.path.join(root_dir, DEFAULT_MANIFEST_REL)
        if rc_base == 0 and os.path.isfile(cur_manifest_path):
            try:
                base_manifest = json.loads(base_manifest_raw)
                with open(cur_manifest_path, "r", encoding="utf-8") as fh:
                    cur_manifest = json.load(fh)
            except (OSError, ValueError) as exc:
                expansions.append(
                    "Failed to parse {} while auditing PR diff ratchet: {}".format(
                        DEFAULT_MANIFEST_REL, exc
                    )
                )
                base_manifest = None
                cur_manifest = None

            if isinstance(base_manifest, dict) and isinstance(cur_manifest, dict):
                base_ifaces = base_manifest.get("host_interfaces", {})
                cur_ifaces = cur_manifest.get("host_interfaces", {})
                for type_name, cur_entry in sorted(cur_ifaces.items()):
                    old_members = set(
                        base_ifaces.get(type_name, {}).get("members", [])
                    )
                    for member in cur_entry.get("members", []):
                        if member not in old_members:
                            expansions.append(
                                "{} expanded host interface {}: + {}".format(
                                    DEFAULT_MANIFEST_REL, type_name, member
                                )
                            )

                old_voids = collections.Counter(
                    base_manifest.get("opaque_void_header_allowlist", [])
                )
                cur_voids = collections.Counter(
                    cur_manifest.get("opaque_void_header_allowlist", [])
                )
                for item, count in sorted(cur_voids.items()):
                    extra = count - old_voids.get(item, 0)
                    for _ in range(max(0, extra)):
                        expansions.append(
                            "{} expanded opaque void* allowlist: + {}".format(
                                DEFAULT_MANIFEST_REL, item
                            )
                        )

    # 3. Check `src/postgres/binding/` new files and net line growth.
    rc_added, added_files_out, _ = run_git(
        root_dir,
        [
            "diff",
            "--name-only",
            "--diff-filter=A",
            base_rev,
            "--",
            "src/postgres/binding/",
        ],
    )
    if rc_added == 0:
        for new_file in [f.strip() for f in added_files_out.splitlines() if f.strip()]:
            expansions.append(
                "New file added under thin read-only binder directory: {}".format(
                    new_file
                )
            )

    rc_num, numstat_out, _ = run_git(
        root_dir, ["diff", "--numstat", base_rev, "--", "src/postgres/binding/"]
    )
    if rc_num == 0 and numstat_out.strip():
        added_lines = 0
        deleted_lines = 0
        for line in numstat_out.splitlines():
            parts = line.split("\t")
            if len(parts) >= 3 and parts[0].isdigit() and parts[1].isdigit():
                added_lines += int(parts[0])
                deleted_lines += int(parts[1])
        net_delta = added_lines - deleted_lines
        notices.append(
            "src/postgres/binding/ diff vs base: +{} / -{} (net {:+d} lines, threshold <= +{})".format(
                added_lines, deleted_lines, net_delta, MAX_NET_BINDING_ADDED_LINES
            )
        )
        if net_delta > MAX_NET_BINDING_ADDED_LINES:
            expansions.append(
                "src/postgres/binding/ grew by {:+d} net lines (+{} / -{}), exceeding "
                "the +{} net-line anti-bloat cap (implement query rewrites/lowering in "
                "src/optimizer/, not QueryBinder)".format(
                    net_delta,
                    added_lines,
                    deleted_lines,
                    MAX_NET_BINDING_ADDED_LINES,
                )
            )

    return expansions, notices


def write_github_summary(hard_errors, expansions, notices, allow_expansion):
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    in_gha = os.environ.get("GITHUB_ACTIONS") == "true"

    if in_gha:
        for note in notices:
            print("::notice::{}".format(note))
        for err in hard_errors:
            first_line = err.splitlines()[0]
            print("::error::{}".format(first_line))
        for exp in expansions:
            level = "warning" if allow_expansion else "error"
            print("::{}::Boundary ratchet expansion: {}".format(level, exp))

    if not summary_path:
        return

    lines = ["### Anti-PG-Drift Boundary & Guardrail Audit", ""]
    if not hard_errors and not expansions:
        lines.append("- Status: **PASS** (zero host-boundary drift or ratchet regressions)")
    elif not hard_errors and allow_expansion:
        lines.append(
            "- Status: **PASS WITH EXPLICIT OVERRIDE** (`allow-boundary-expansion`)"
        )
    else:
        lines.append("- Status: **FAIL**")

    for note in notices:
        lines.append("- Info: {}".format(note))
    if expansions:
        lines.append("")
        lines.append("#### Boundary Ratchet Expansions Detected")
        for exp in expansions:
            lines.append("- `{}`".format(exp))
    if hard_errors:
        lines.append("")
        lines.append("#### Hard Boundary Violations")
        for err in hard_errors:
            lines.append("```text\n{}\n```".format(err))
    lines.append("")

    with open(summary_path, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Verify pg_yaap host-boundary ratchets, standalone archive symbols, and PR guardrail diffs."
    )
    parser.add_argument(
        "--root-dir",
        default=os.path.abspath(os.path.join(os.path.dirname(__file__), "..")),
        help="Repository root directory.",
    )
    parser.add_argument(
        "--manifest",
        default=None,
        help="Path to pg_boundary_ratchet.json (defaults to <root>/scripts/pg_boundary_ratchet.json).",
    )
    parser.add_argument(
        "--write-baseline",
        action="store_true",
        help="Regenerate scripts/pg_boundary_ratchet.json from current source headers.",
    )
    parser.add_argument(
        "--build-dir",
        default=None,
        help="Optional Meson build directory to audit static archives via `nm -u`.",
    )
    parser.add_argument(
        "--diff-base",
        default=None,
        help="Optional Git base ref (e.g. origin/main) for monotonic PR ratchet auditing.",
    )
    parser.add_argument(
        "--allow-expansion",
        action="store_true",
        help="Permit monotonic ratchet expansions in --diff-base mode (for human-approved PRs).",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    root_dir = os.path.abspath(args.root_dir)
    manifest_path = (
        os.path.abspath(args.manifest)
        if args.manifest
        else os.path.join(root_dir, DEFAULT_MANIFEST_REL)
    )

    if args.write_baseline:
        try:
            snapshot = build_current_snapshot(root_dir)
            with open(manifest_path, "w", encoding="utf-8") as fh:
                json.dump(snapshot, fh, indent=2)
                fh.write("\n")
        except (OSError, RuntimeError, ValueError) as exc:
            sys.stderr.write("FAIL: Failed to write boundary ratchet baseline: {}\n".format(exc))
            return 1
        print("Wrote boundary ratchet baseline to {}".format(manifest_path))
        return 0

    hard_errors = []
    expansions = []
    notices = []
    try:
        hard_errors.extend(check_manifest_ratchet(root_dir, manifest_path))
        hard_errors.extend(check_source_invariants(root_dir))

        if args.build_dir:
            hard_errors.extend(check_archive_symbols(os.path.abspath(args.build_dir)))

        if args.diff_base:
            expansions, notices = check_pr_diff_ratchet(root_dir, args.diff_base)
    except (OSError, RuntimeError, ValueError) as exc:
        hard_errors.append("Boundary ratchet check failed: {}".format(exc))

    write_github_summary(hard_errors, expansions, notices, args.allow_expansion)

    for note in notices:
        print("INFO: {}".format(note))

    if hard_errors:
        for err in hard_errors:
            sys.stderr.write("FAIL: {}\n".format(err))
        return 1

    if expansions and not args.allow_expansion:
        sys.stderr.write(
            "FAIL: Monotonic PG-boundary ratchet expansion detected vs {}:\n".format(
                args.diff_base
            )
        )
        for exp in expansions:
            sys.stderr.write("  - {}\n".format(exp))
        sys.stderr.write(
            "Do NOT silently relax guardrails, add host-bridge hooks, or bloat QueryBinder.\n"
            "If an intentional architectural boundary expansion was requested by the maintainer, "
            "apply the `allow-boundary-expansion` PR label.\n"
        )
        return 1

    print(
        "OK: Host-bridge signature ratchets, opaque-handle allowlist, AST read-only invariants"
        + (", archive symbols" if args.build_dir else "")
        + (", and PR diff ratchets" if args.diff_base else "")
        + " are clean."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
