#!/usr/bin/env bash
set -euo pipefail

RG_BIN="${RG_BIN:-}"
if [[ -z "${RG_BIN}" ]]; then
  if command -v rg >/dev/null 2>&1; then
    RG_BIN="$(command -v rg)"
  elif [[ -x /opt/homebrew/bin/rg ]]; then
    RG_BIN="/opt/homebrew/bin/rg"
  else
    RG_BIN="none"
  fi
fi

if [[ "${RG_BIN}" == "none" ]] && ! command -v python3 >/dev/null 2>&1; then
  echo "check_layer_deps: neither ripgrep (rg) nor python3 found in PATH" >&2
  exit 1
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

run_python_fallback() {
  local pattern="$1"
  shift
  python3 - "$pattern" "$@" <<'PY'
import fnmatch
import os
import re
import sys

pattern = re.compile(sys.argv[1])
args = sys.argv[2:]

include_globs = []
exclude_globs = []
roots = []

i = 0
while i < len(args):
    if args[i] == "--glob" and i + 1 < len(args):
        g = args[i + 1]
        i += 2
        # Expand simple brace globs like *.{h,hpp,c,cpp}
        if "{" in g and "}" in g:
            prefix, rest = g.split("{", 1)
            body, suffix = rest.split("}", 1)
            expanded = [f"{prefix}{part}{suffix}" for part in body.split(",")]
        else:
            expanded = [g]
        for item in expanded:
            if item.startswith("!"):
                exclude_globs.append(item[1:])
            else:
                include_globs.append(item)
    else:
        roots.append(args[i])
        i += 1

def matches_glob(rel_path: str, glob_pat: str) -> bool:
    if glob_pat.endswith("/**"):
        prefix = glob_pat[:-3].rstrip("/") + "/"
        return rel_path.startswith(prefix)
    if "/" not in glob_pat:
        return fnmatch.fnmatch(os.path.basename(rel_path), glob_pat)
    return fnmatch.fnmatch(rel_path, glob_pat)

found = False
for root in roots:
    if not os.path.exists(root):
        continue
    if os.path.isfile(root):
        candidates = [root]
    else:
        candidates = []
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames.sort()
            for fn in sorted(filenames):
                candidates.append(os.path.join(dirpath, fn))
    for path in candidates:
        rel = os.path.normpath(path).replace(os.sep, "/")
        if include_globs and not any(matches_glob(rel, g) for g in include_globs):
            continue
        if any(matches_glob(rel, g) for g in exclude_globs):
            continue
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for lineno, line in enumerate(fh, 1):
                if pattern.search(line):
                    sys.stdout.write(f"{rel}:{lineno}:{line}")
                    found = True

sys.exit(0 if found else 1)
PY
}

check_zero_matches() {
  local desc="$1"
  local pattern="$2"
  shift 2

  local output=""
  local rc=0
  if [[ "${RG_BIN}" != "none" ]]; then
    output="$("${RG_BIN}" -n -e "${pattern}" "$@" 2>&1)" || rc=$?
  else
    output="$(run_python_fallback "${pattern}" "$@" 2>&1)" || rc=$?
  fi

  if [[ "${rc}" -eq 0 ]]; then
    echo "FAIL: ${desc}" >&2
    echo "${output}" >&2
    return 1
  elif [[ "${rc}" -ne 1 ]]; then
    echo "ERROR running layer check for ${desc} (exit ${rc}): ${output}" >&2
    return 1
  fi
  return 0
}

check_zero_matches \
  "src/core/ and src/optimizer/ must not reference PostgreSQL headers, OIDs, Datum, FuncExpr, OpExpr, PG_VERSION_NUM, or PG prosupport flags" \
  "(postgres\.h|pg_yaap_postgres\.h|catalog/pg_|fmgroids\.h|PG_VERSION_NUM|\bOid\b|\bDatum\b|\bFuncExpr\b|\bOpExpr\b|\bprosupport\b|\bhas_support_fn\b)" \
  --glob '*.{h,hpp,c,cpp}' src/core/ src/optimizer/

check_zero_matches \
  "src/core/ must not depend on src/optimizer/" \
  '(optimizer/|logical_operator\.hpp|stats_provider\.hpp)' \
  --glob '*.{h,hpp,c,cpp}' src/core/

check_zero_matches \
  "src/core/ lower sublayers (util, types, vector, eval, functions) must not depend on expression/ or plan/" \
  '#\s*include\s+[<"](\.\./)*(core/)?(expression|plan)/' \
  --glob '*.{h,hpp,c,cpp}' \
  src/core/util/ src/core/types/ src/core/vector/ src/core/eval/ src/core/functions/

check_zero_matches \
  "src/core/ lower sublayers (util, types, vector, eval) must not depend on functions/" \
  '#\s*include\s+[<"](\.\./)*(core/)?functions/' \
  --glob '*.{h,hpp,c,cpp}' \
  src/core/util/ src/core/types/ src/core/vector/ src/core/eval/

check_zero_matches \
  "src/core/ base sublayers (util, types) must not depend on vector/ or eval/" \
  '#\s*include\s+[<"](\.\./)*(core/)?(vector|eval)/' \
  --glob '*.{h,hpp,c,cpp}' \
  src/core/util/ src/core/types/

check_zero_matches \
  "src/core/util/ must not depend on src/core/types/" \
  '#\s*include\s+[<"](\.\./)*(core/)?types/' \
  --glob '*.{h,hpp,c,cpp}' \
  src/core/util/

check_zero_matches \
  "src/core/vector/ must not depend on src/core/eval/" \
  '#\s*include\s+[<"](\.\./)*(core/)?eval/' \
  --glob '*.{h,hpp,c,cpp}' \
  src/core/vector/

check_zero_matches \
  "src/core/expression/ must not depend on plan/" \
  '#\s*include\s+[<"](\.\./)*(core/)?plan/' \
  --glob '*.{h,hpp,c,cpp}' \
  src/core/expression/

check_zero_matches \
  "Legacy \"param\$\" pseudo-constant string workarounds are forbidden across src/ and tests/" \
  '"param\$' \
  --glob '*.{h,hpp,c,cpp}' \
  src/ tests/

check_zero_matches \
  "PG_VERSION_NUM is restricted strictly to src/postgres/compat/" \
  "PG_VERSION_NUM" \
  --glob '*.{h,hpp,c,cpp}' \
  --glob '!src/postgres/compat/**' src/

# Core Invariant #8 (No PG Planner Emulation): never call or reimplement the
# PostgreSQL planner internals it names (IS_DUMMY_REL, pull_up_subqueries,
# restriction_is_always_false, make_one_rel, set_subquery_pathlist) nor the
# banned provenance/pull-up heuristics (ConstProvenance, IsSubtreePullUpEmpty,
# SubtreeBlocksSubqueryPullup). Host-layer parity work must delegate to PG's own
# functions (UnsupportedQueryException -> PostgreSQL) or use catalog data.
check_zero_matches \
  "PG planner internals named by Invariant #8 must never be referenced in pg_yaap source" \
  "(IS_DUMMY_REL|pull_up_subqueries\(|restriction_is_always_false|make_one_rel\(|set_subquery_pathlist|ConstProvenance|IsSubtreePullUpEmpty|SubtreeBlocksSubqueryPullup)" \
  --glob '*.{h,hpp,c,cpp}' \
  src/

check_zero_matches \
  "fmgroids.h is restricted to lower src/postgres/ (excluding extension/)" \
  "fmgroids\.h" \
  --glob '*.{h,hpp,c,cpp}' \
  --glob '!src/postgres/**' src/

check_zero_matches \
  "fmgroids.h is not allowed in src/postgres/extension/" \
  "fmgroids\.h" \
  --glob '*.{h,hpp,c,cpp}' \
  src/postgres/extension/

check_zero_matches \
  "PG internal heapam/htup/tupmacs/llvmjit/numeric headers must stay within approved allowlist (no new executor sprawl)" \
  "(access/heapam\.h|access/htup_details\.h|access/tupmacs\.h|jit/llvmjit|utils/numeric\.h)" \
  --glob '*.{h,hpp,c,cpp}' \
  --glob '!src/postgres/**' \
  --glob '!src/executor/vector/deform_jit_host.cpp' \
  --glob '!src/executor/vector/data_chunk_deform.cpp' \
  --glob '!src/executor/operators/sink/output_sink.cpp' \
  --glob '!src/executor/operators/scan/exec_seq_scan.cpp' \
  --glob '!src/executor/operators/scan/exec_seq_scan.hpp' \
  --glob '!src/executor/operators/scan/exec_seq_scan_read_stream.hpp' \
  --glob '!src/executor/operators/scan/scan_runtime_filter.cpp' \
  --glob '!src/executor/operators/scan/scan_topn_filter.cpp' \
  --glob '!src/executor/operators/scan/exec_bitmap_heap_scan.cpp' \
  --glob '!src/executor/operators/scan/exec_index_scan.cpp' \
  --glob '!src/executor/operators/scan/exec_index_scan_common.hpp' \
  --glob '!src/executor/operators/scan/exec_heap_fetch.cpp' \
  src/

check_zero_matches \
  "PG internal heapam/htup/tupmacs/llvmjit/numeric headers are not allowed in src/postgres/extension/" \
  "(access/heapam\.h|access/htup_details\.h|access/tupmacs\.h|jit/llvmjit|utils/numeric\.h)" \
  --glob '*.{h,hpp,c,cpp}' \
  src/postgres/extension/

check_zero_matches \
  "HeapScanDesc internal rs_* fields are restricted to physical heap scan operators (exec_seq_scan* / exec_bitmap_heap_scan.cpp / pg_scan_compat.h)" \
  "\brs_(cbuf|vistuples|read_stream)\b" \
  --glob '*.{h,hpp,c,cpp}' \
  --glob '!src/executor/operators/scan/exec_seq_scan*' \
  --glob '!src/executor/operators/scan/exec_bitmap_heap_scan.cpp' \
  --glob '!src/postgres/compat/pg_scan_compat.h' \
  src/

check_zero_matches \
  "PostgreSQL *OID constants are not allowed in src/executor/" \
  "\b[A-Z][A-Z0-9_]*OID\b" \
  --glob '*.{h,hpp,c,cpp}' \
  src/executor/

check_zero_matches \
  "src/core/ and src/optimizer/ must not depend on src/executor/, codec_spec.hpp, or src/postgres/" \
  '#\s*include\s+[<"](\.\./)*(executor/|postgres/|buffer_manager/|row_store/|runtime/|compiler/|operators/|types/codec_spec\.hpp|vector/(chunk_pool|data_chunk_deform|deform_jit_host|pipeline_chunk)|common/(codec_spec|exec_host_ops|exec_runtime_config|memory|pipeline_types|query_state))' \
  --glob '*.{h,hpp,c,cpp}' \
  src/core/ src/optimizer/

check_zero_matches \
  "src/executor/ runtime & kernel modules (excluding compiler/) must not depend on compiler/ or optimizer/" \
  '#\s*include\s+[<"](\.\./)*(executor/)?(compiler|optimizer)/' \
  --glob '*.{h,hpp,c,cpp}' \
  --glob '!src/executor/compiler/**' \
  src/executor/

check_zero_matches \
  "src/executor/runtime/ (excluding operator_factory.cpp) must not depend on operators/" \
  '#\s*include\s+[<"](\.\./)*(executor/)?operators/' \
  --glob '*.{h,hpp,c,cpp}' \
  --glob '!src/executor/runtime/operator_factory.cpp' \
  src/executor/runtime/

check_zero_matches \
  "src/executor/compiler/ must not depend on operators/" \
  '#\s*include\s+[<"](\.\./)*(executor/)?operators/' \
  --glob '*.{h,hpp,c,cpp}' \
  src/executor/compiler/

check_zero_matches \
  "src/executor/ lower modules (common, vector, buffer_manager, row_store) must not depend on operators/, runtime/, or compiler/" \
  '#\s*include\s+[<"](\.\./)*(executor/)?(operators|runtime|compiler)/' \
  --glob '*.{h,hpp,c,cpp}' \
  src/executor/common/ src/executor/vector/ src/executor/buffer_manager/ src/executor/row_store/

check_zero_matches \
  "src/executor/common/ must not depend on vector/, buffer_manager/, row_store/, runtime/, operators/, or compiler/" \
  '#\s*include\s+[<"](\.\./)*(executor/)?(vector|buffer_manager|row_store|runtime|operators|compiler)/' \
  --glob '*.{h,hpp,c,cpp}' \
  src/executor/common/

check_zero_matches \
  "src/executor/vector/ must not depend on buffer_manager/, row_store/, runtime/, operators/, or compiler/" \
  '#\s*include\s+[<"](\.\./)*(executor/)?(buffer_manager|row_store|runtime|operators|compiler)/' \
  --glob '*.{h,hpp,c,cpp}' \
  src/executor/vector/

check_zero_matches \
  "src/executor/buffer_manager/ must not depend on row_store/, vector/, runtime/, operators/, or compiler/" \
  '#\s*include\s+[<"](\.\./)*(executor/)?(row_store|vector|runtime|operators|compiler)/' \
  --glob '*.{h,hpp,c,cpp}' \
  src/executor/buffer_manager/

check_zero_matches \
  "src/executor/ must not depend on postgres/{binding,catalog,functions,routing,extension}/ or type_binder.hpp" \
  '#\s*include\s+[<"](\.\./)*(postgres/(binding|catalog|functions|routing|extension)/|postgres/types/type_binder\.hpp)' \
  --glob '*.{h,hpp,c,cpp}' \
  src/executor/

check_zero_matches \
  "Lower src/postgres/ modules (except pg_codec_spec.hpp bridging common/codec_spec.hpp) must not depend on src/executor/" \
  '#\s*include\s+[<"](\.\./)*(executor|common|vector|buffer_manager|row_store|runtime|compiler|operators)/' \
  --glob '*.{h,hpp,c,cpp}' \
  --glob '!src/postgres/extension/**' \
  --glob '!src/postgres/types/pg_codec_spec.hpp' \
  src/postgres/

check_zero_matches \
  "src/postgres/types/pg_codec_spec.hpp must only bridge common/codec_spec.hpp (no other executor or postgres headers)" \
  '#\s*include\s+[<"](\.\./)*(executor/|vector/|buffer_manager/|row_store/|runtime/|compiler/|operators/|common/[^c]|postgres/)' \
  src/postgres/types/pg_codec_spec.hpp

check_zero_matches \
  "src/core/, src/executor/, and lower src/postgres/ must not depend on src/postgres/extension/" \
  '(postgres/extension/|#\s*include\s+[<"](\.\./)*(optimizer_registry\.hpp|optimizer_registry\.h|custom_scan\.h|host_adapter_init\.h|plan_invalidation_deps\.hpp|plan_partition_locks\.hpp|runtime_param_publisher\.hpp|recursive_plan_driver\.hpp|execute\.h|state\.h)")' \
  --glob '*.{h,hpp,c,cpp}' \
  --glob '!src/postgres/extension/**' \
  src/

check_zero_matches \
  "src/postgres/compat/ and src/postgres/types/ must not depend on higher postgres sublayers or YAAP optimizer" \
  '#\s*include\s+[<"](\.\./)*(postgres/(functions|catalog|binding|routing|extension)/|optimizer/.*\.hpp)' \
  --glob '*.{h,hpp,c,cpp}' \
  src/postgres/compat/ src/postgres/types/

check_zero_matches \
  "src/postgres/compat/ must not depend on src/postgres/types/" \
  '#\s*include\s+[<"](\.\./)*postgres/types/' \
  --glob '*.{h,hpp,c,cpp}' \
  src/postgres/compat/

check_zero_matches \
  "src/postgres/functions/ must not depend on catalog/, binding/, routing/, extension/, or YAAP optimizer" \
  '#\s*include\s+[<"](\.\./)*(postgres/(catalog|binding|routing|extension)/|optimizer/)' \
  --glob '*.{h,hpp,c,cpp}' \
  src/postgres/functions/

check_zero_matches \
  "src/postgres/catalog/ must not depend on binding/, routing/, or extension/" \
  '#\s*include\s+[<"](\.\./)*postgres/(binding|routing|extension)/' \
  --glob '*.{h,hpp,c,cpp}' \
  src/postgres/catalog/

check_zero_matches \
  "src/postgres/binding/ must not depend on routing/, extension/, or direct heap/buffer/prosupport internals" \
  '(#\s*include\s+[<"](\.\./)*postgres/(routing|extension)/|access/heapam\.h|access/tableam\.h|storage/bufmgr\.h|nodes/supportnodes\.h)' \
  --glob '*.{h,hpp,c,cpp}' \
  src/postgres/binding/

check_zero_matches \
  "src/postgres/routing/ must remain an isolated outer query-routing layer (only compat/ and PG parse/planner headers, no storage/bufmgr.h)" \
  '(#\s*include\s+[<"](\.\./)*(postgres/(types|functions|catalog|binding|extension)/|optimizer/.*\.hpp)|storage/bufmgr\.h)' \
  --glob '*.{h,hpp,c,cpp}' \
  src/postgres/routing/

check_zero_matches \
  "src/postgres/routing/query_router.cpp must stay a pure QueryTree AST profiler without relcache, index, or lsyscache headers" \
  '#\s*include\s+[<"](access/relation\.h|access/table\.h|catalog/pg_index\.h|utils/rel\.h|utils/syscache\.h|utils/lsyscache\.h)[>"]' \
  src/postgres/routing/query_router.cpp

check_zero_matches \
  "src/postgres/extension/pg_yaap.c must stay a thin hook dispatcher without catalog, clause-walker, or tuplestore internals" \
  '#\s*include\s+[<"](\.\./)*(access/table\.h|access/relation\.h|catalog/pg_index\.h|optimizer/clauses\.h|utils/syscache\.h|utils/lsyscache\.h|utils/tuplestore\.h)[>"]' \
  src/postgres/extension/pg_yaap.c

check_zero_matches \
  "Removed src/optimizer/logical/ directory must not be included anywhere" \
  '#\s*include\s+[<"](\.\./)*(optimizer/)?logical/' \
  --glob '*.{h,hpp,c,cpp}' \
  src/ tests/

check_zero_matches \
  "Root src/optimizer/ base headers must not depend on internal optimizer sublayers" \
  '#\s*include\s+[<"](\.\./)*(optimizer/)?(analysis|rewrite|statistics|rules|planner|physical)/' \
  --glob '*.{h,hpp,c,cpp}' \
  --glob '!src/optimizer/analysis/**' \
  --glob '!src/optimizer/rewrite/**' \
  --glob '!src/optimizer/statistics/**' \
  --glob '!src/optimizer/rules/**' \
  --glob '!src/optimizer/planner/**' \
  --glob '!src/optimizer/physical/**' \
  src/optimizer/

check_zero_matches \
  "src/optimizer/analysis/ (Layer 1, read-only) must not depend on rewrite/, statistics/, rules/, planner/, or physical/" \
  '#\s*include\s+[<"](\.\./)*(optimizer/)?(rewrite|statistics|rules|planner|physical)/' \
  --glob '*.{h,hpp,c,cpp}' \
  src/optimizer/analysis/

check_zero_matches \
  "src/optimizer/rewrite/ (Layer 2a, shared IR rewriters) must not depend on statistics/, rules/, planner/, or physical/" \
  '#\s*include\s+[<"](\.\./)*(optimizer/)?(statistics|rules|planner|physical)/' \
  --glob '*.{h,hpp,c,cpp}' \
  src/optimizer/rewrite/

check_zero_matches \
  "src/optimizer/statistics/ (Layer 2b) must not depend on rewrite/, rules/, planner/, or physical/" \
  '#\s*include\s+[<"](\.\./)*(optimizer/)?(rewrite|rules|planner|physical)/' \
  --glob '*.{h,hpp,c,cpp}' \
  src/optimizer/statistics/

check_zero_matches \
  "src/optimizer/rules/ (Layer 3a) must not depend on planner/ or physical/" \
  '#\s*include\s+[<"](\.\./)*(optimizer/)?(planner|physical)/' \
  --glob '*.{h,hpp,c,cpp}' \
  src/optimizer/rules/

check_zero_matches \
  "src/optimizer/planner/ (Layer 3b) must not depend on rules/ or physical/" \
  '#\s*include\s+[<"](\.\./)*(optimizer/)?(rules|physical)/' \
  --glob '*.{h,hpp,c,cpp}' \
  src/optimizer/planner/

check_zero_matches \
  "src/optimizer/physical/ (Layer 4) must only depend on root optimizer interfaces and analysis/ (not rewrite/, statistics/, rules/, or planner/)" \
  '#\s*include\s+[<"](\.\./)*(optimizer/)?(rewrite|statistics|rules|planner)/' \
  --glob '*.{h,hpp,c,cpp}' \
  src/optimizer/physical/

check_zero_matches \
  "src/optimizer/ must remain strictly host-neutral (no pg_*, PG_*, or Pg* identifiers)" \
  '\b(pg_[A-Za-z0-9_]*|PG_[A-Za-z0-9_]*|Pg[A-Z][A-Za-z0-9_]*)' \
  --glob '*.{h,hpp,c,cpp}' \
  src/optimizer/

check_zero_matches \
  "src/core/ must remain host-neutral (no Pg*/PG_* identifiers or pg_*_ snake_case identifiers; pg_yaap product name and single-word pg_ locals are exempt)" \
  '\b(pg_[a-z0-9]+_|Pg[A-Z][A-Za-z0-9_]*|PG_[A-Z][A-Za-z0-9_]*)' \
  --glob '*.{h,hpp,c,cpp}' \
  src/core/

check_zero_matches \
  "src/postgres/ must not include internal optimizer/statistics/ headers (use Layer-0 optimizer/stats_provider.hpp DTOs)" \
  '#\s*include\s+[<"](\.\./)*optimizer/statistics/' \
  --glob '*.{h,hpp,c,cpp}' \
  src/postgres/

check_zero_matches \
  "optimizer_rule.hpp and subtree_rewrite.hpp belong strictly to src/optimizer/rules/" \
  '#\s*include\s+[<"](\.\./)*(optimizer/)?(rules/)?(optimizer_rule|subtree_rewrite)\.hpp' \
  --glob '*.{h,hpp,c,cpp}' \
  --glob '!src/optimizer/rules/**' \
  src/

check_peer_rule_isolation() {
  python3 - <<'PYEOF'
import os, re, sys

rule_cls_pat = re.compile(r':\s*public\s+OptimizerRule\b')
inc_pat = re.compile(r'^\s*#\s*include\s+"([^"]+)"')

rule_headers = {"optimizer/rules/logical_optimizer.hpp"}
dir_rule_counts = {}

for dp, dirnames, fns in os.walk("src/optimizer/rules"):
    dirnames.sort()
    rel_dir = os.path.normpath(dp).replace(os.sep, "/")
    key_dir = rel_dir[len("src/"):]
    for fn in sorted(fns):
        if not fn.endswith(".hpp"):
            continue
        full = os.path.join(dp, fn)
        rel = os.path.normpath(full).replace(os.sep, "/")[len("src/"):]
        text = open(full, "r", encoding="utf-8", errors="replace").read()
        if rule_cls_pat.search(text):
            rule_headers.add(rel)
            dir_rule_counts[key_dir] = dir_rule_counts.get(key_dir, 0) + 1

single_rule_dirs = {d for d, c in dir_rule_counts.items() if c == 1}
violations = []

for dp, dirnames, fns in os.walk("src/optimizer/rules"):
    dirnames.sort()
    for fn in sorted(fns):
        if not fn.endswith((".hpp", ".cpp")):
            continue
        full = os.path.normpath(os.path.join(dp, fn)).replace(os.sep, "/")
        if full in ("src/optimizer/rules/logical_optimizer.hpp",
                    "src/optimizer/rules/logical_optimizer.cpp"):
            continue
        own_rel = full[len("src/"):]
        own_hdr = (own_rel[:-4] + ".hpp") if own_rel.endswith(".cpp") else own_rel
        own_dir = os.path.dirname(own_hdr).replace(os.sep, "/")
        lines = open(full, "r", encoding="utf-8", errors="replace").read().splitlines()
        for lineno, line in enumerate(lines, 1):
            m = inc_pat.match(line)
            if not m:
                continue
            raw_inc = m.group(1)
            if raw_inc.startswith("optimizer/"):
                resolved = os.path.normpath(raw_inc).replace(os.sep, "/")
            else:
                cand = os.path.normpath(os.path.join(own_dir, raw_inc)).replace(os.sep, "/")
                if os.path.exists(os.path.join("src", cand)):
                    resolved = cand
                else:
                    continue
            if not resolved.startswith("optimizer/rules/"):
                continue
            if resolved in ("optimizer/rules/optimizer_rule.hpp",
                            "optimizer/rules/subtree_rewrite.hpp",
                            own_hdr):
                continue
            inc_dir = os.path.dirname(resolved).replace(os.sep, "/")
            if inc_dir != own_dir:
                violations.append(f"{full}:{lineno}:{line}")
            elif resolved in rule_headers and own_dir not in single_rule_dirs:
                violations.append(f"{full}:{lineno}:{line}")

if violations:
    sys.stderr.write("FAIL: Individual rules in src/optimizer/rules/ must not include peer rule headers or cross rule subdirectories\n")
    for v in violations:
        sys.stderr.write(v + "\n")
    sys.exit(1)
PYEOF
}

check_peer_rule_isolation

check_zero_matches \
  "Removed optimizer compatibility forwarding headers, physical workarounds, and rules/expression/ paths must not be included anywhere" \
  '#\s*include\s+[<"](\.\./)*(optimizer/)?(planner/planner_normalizer\.hpp|planner/decorrelate_dependent_join\.hpp|planner/lowering/mark_join_cleanup\.hpp|physical/aggregate_canonicalizer\.hpp|rules/optimizer_stats\.hpp|rules/optimizer_core\.hpp|rules/expression/|rules/predicate/empty_result_propagation\.hpp)' \
  --glob '*.{h,hpp,c,cpp}' \
  src/ tests/

check_zero_matches \
  "LogicalOptimizer driver must schedule only explicit OptimizerRule passes (no direct optimizer/rewrite/ includes)" \
  '#\s*include\s+[<"](\.\./)*(optimizer/)?rewrite/' \
  src/optimizer/rules/logical_optimizer.hpp src/optimizer/rules/logical_optimizer.cpp

check_zero_matches \
  "src/executor/compiler/ must not synthesize new Bound*Expression AST nodes (perform bound AST lowering in PhysicalPlanNormalizer)" \
  '(make_unique<\s*(yaap::)?(core::)?Bound[A-Za-z0-9_]*Expression|MakeBoundComparison)' \
  --glob '*.{h,hpp,cpp}' \
  src/executor/compiler/

check_zero_matches \
  "Dynamic runtime filter and TopN filter lowering in src/executor/compiler/ must wire PhysicalPlan specs 1:1 without walking PhysicalOperator trees" \
  '(->children\b|\.children\b|\bTraceColumnRefToTableScan\b)' \
  src/executor/compiler/compile_join_runtime_filter.cpp \
  src/executor/compiler/topn_pipeline_opt.cpp

check_filter_pushdown_single_responsibility() {
  local fp_cpp="src/optimizer/rules/predicate/filter_pushdown.cpp"
  local fpj_cpp="src/optimizer/rules/predicate/filter_pushdown_join.cpp"
  local max_combined_lines=1100
  local fp_lines fpj_lines total_lines
  fp_lines="$(wc -l < "${fp_cpp}" | tr -d ' ')"
  fpj_lines="$(wc -l < "${fpj_cpp}" | tr -d ' ')"
  total_lines=$((fp_lines + fpj_lines))
  if [[ "${total_lines}" -gt "${max_combined_lines}" ]]; then
    echo "FAIL: ${fp_cpp} (${fp_lines}) + ${fpj_cpp} (${fpj_cpp} lines = ${fpj_lines}) = ${total_lines} lines (budget <= ${max_combined_lines}); keep non-pushdown rewrites in dedicated OptimizerRule passes" >&2
    return 1
  fi
  return 0
}

check_filter_pushdown_single_responsibility
check_zero_matches \
  "FilterPushdown must stay a pure predicate-routing pass (no TableIndex allocation, empty-result subtree rewriting, or mark-join normalization)" \
  '(\bnext_table_index\b|empty_result_rewriter\.hpp|mark_join_normalization\.hpp)' \
  src/optimizer/rules/predicate/filter_pushdown.hpp \
  src/optimizer/rules/predicate/filter_pushdown.cpp \
  src/optimizer/rules/predicate/filter_pushdown_join.hpp \
  src/optimizer/rules/predicate/filter_pushdown_join.cpp

check_no_raw_executor_ereport() {
  python3 - <<'PYEOF'
import os, re, sys

pat = re.compile(r'\b(ereport|elog)\s*\(\s*ERROR\b')
violations = []
for dp, dirnames, fns in os.walk("src/executor"):
    dirnames.sort()
    for fn in sorted(fns):
        if not fn.endswith((".h", ".hpp", ".cpp")):
            continue
        rel = os.path.normpath(os.path.join(dp, fn)).replace(os.sep, "/")
        if rel == "src/executor/runtime/pipeline_worker_main.cpp":
            continue
        src = open(rel, "r", encoding="utf-8", errors="replace").read()
        def blank_comment(m):
            return re.sub(r'[^\n]', ' ', m.group(0))
        cleaned = re.sub(r'//[^\n]*|/\*.*?\*/', blank_comment, src, flags=re.S)
        for lineno, line in enumerate(cleaned.splitlines(), 1):
            if pat.search(line):
                violations.append(f"{rel}:{lineno}:{src.splitlines()[lineno - 1]}")

if violations:
    sys.stderr.write("FAIL: Raw ereport(ERROR)/elog(ERROR) across C++ frames is forbidden in src/executor/ (use YAAP_ERROR / YAAP_ERROR_CODE; only C-entry checks in pipeline_worker_main.cpp are exempt)\n")
    for v in violations:
        sys.stderr.write(v + "\n")
    sys.exit(1)
PYEOF
}

check_no_raw_executor_ereport

check_zero_matches \
  "PG_RE_THROW() in src/executor/ is restricted to top-level runtime boundaries (use InvokePgTryWithCleanup / InvokePgKernelCall in operators and lower modules)" \
  '\bPG_RE_THROW\s*\(' \
  --glob '*.{h,hpp,cpp}' \
  --glob '!src/executor/runtime/epoch_task_loop.hpp' \
  --glob '!src/executor/runtime/pipeline_worker_main.cpp' \
  --glob '!src/executor/runtime/runtime_dsm.cpp' \
  --glob '!src/executor/runtime/task_scheduler.cpp' \
  src/executor/

check_zero_matches \
  "PG_ENSURE_ERROR_CLEANUP is forbidden in src/executor/ (use C++ RAII scope guards + InvokePgKernelCall so errors unwind cleanly through C++ destructors)" \
  '\bPG_(END_)?ENSURE_ERROR_CLEANUP\b' \
  --glob '*.{h,hpp,cpp}' \
  src/executor/

check_zero_matches \
  "Retired PG-18 planner-emulation / eval-order / ACL-in-optimizer hacks must not be reintroduced in src/ (see AGENTS.md Invariant #8)" \
  '\b(ConstProvenance|IsSubtreePullUpEmpty|SubtreeBlocksSubqueryPullup|ShouldHoldRuntimeFoldedThrowingFilter|DummyGateChannels|WireInnerToOuterGateDependencies|PhysicalSubtreeHasPullupBarrier|IsPhysicalPlanTimePullUpEmpty|kExprSlice[A-Za-z0-9_]*|ComputeRangeSliceFlags|run_sliced_per_row|kPipelineFlagUnorderedLimit|StreamingSubtreeUnderUnorderedLimitMayThrow|ExprMayFoldToConstFalse|ChildNeedsWindowPullupBarrier|SubtreeHasBaseRelationForDummyPullup|skip_acl_checks|kFuncEnvDepNoExecAcl|ExprContainsNoExecAcl|ExprListHasNoExecAcl|SubtreeContainsNoExecAcl|HavingClauseBlocksWhereTransfer|SubtreeContainsVarsAboveLevel|FlattenPgAndConjuncts|pg_yaap_verify_plan_time_const_eval|VerifyImmutableConstExprNode|EnsurePgOuterConstEvalValid|VerifyPgOuterConstEvalAtBind|ProjectionGuardSpec|preserve_throwing_expressions|pinned_expression_indices|is_onetime_gate|preserve_targetlist_throwing_exprs_|ProjectionExprRefsThrowingWindow|IsOnetimeGateOperator|IsPhysicalExplicitOnetimeGate|IsOnetimeGateCrossProduct|PhysicalSubtreeMayThrow|need_outer_empty_gate_spool|IsPhysicalSubtreeNonThrowing|SubtreeUsesHostAdapterFunction|ExprUsesHostAdapterFunction|pg_yaap_compat_fold_notnull_nulltests|pg_yaap_compat_eval_const_folds_notnull_nulltest)\b' \
  --glob '*.{h,hpp,c,cpp}' \
  src/

check_zero_matches \
  "src/core/, src/optimizer/, and src/executor/ must not reference PG planner-emulation concepts (IS_DUMMY_REL, pull_up_subqueries, restriction_is_always_false, eval_const_expressions, make_one_rel, set_subquery_pathlist)" \
  '\b(IS_DUMMY_REL|pull_up_subqueries|restriction_is_always_false|eval_const_expressions|make_one_rel|set_subquery_pathlist)\b' \
  --glob '*.{h,hpp,c,cpp}' \
  src/core/ src/optimizer/ src/executor/

check_zero_matches \
  "Never mutate incoming Query/Expr parse trees in-place via set_opfuncid/set_sa_opfuncid/fix_opfuncids (use read-only LookupOpFuncIdReadOnly/LookupSaopFuncIdReadOnly/get_opcode)" \
  '\b(set_opfuncid|set_sa_opfuncid|fix_opfuncids)\s*\(' \
  --glob '*.{h,hpp,c,cpp}' \
  src/

check_zero_matches \
  "Never call contain_volatile_functions/contain_mutable_functions on live parse trees (they call set_opfuncid/set_sa_opfuncid in-place; use PgExprContainsVolatileReadOnly/PgExprContainsMutableReadOnly)" \
  '\bcontain_(volatile|mutable)_functions\s*\(' \
  --glob '*.{h,hpp,c,cpp}' \
  src/

check_zero_matches \
  "Direct extract_query_dependencies() calls are restricted to PgExtractQueryDependenciesReadOnly (pg_query_readonly.cpp)" \
  '\bextract_query_dependencies\s*\(' \
  --glob '*.{h,hpp,c,cpp}' \
  --glob '!src/postgres/binding/pg_query_readonly.cpp' \
  src/

check_zero_matches \
  "eval_const_expressions() is completely forbidden across src/ (fold constants via YAAP expression binding / LogicalOptimizer)" \
  '\b(eval_const_expressions|PgEvalConstExprReadOnly)\b' \
  --glob '*.{h,hpp,c,cpp}' \
  src/

check_zero_matches \
  "QueryBinder must never clone and rewrite PostgreSQL Query structs (convert read-only Query* directly to LogicalOperator)" \
  'static_cast<\s*(::)?Query\s*\*>\s*\(\s*copyObject|\(\s*Query\s*\*\)\s*copyObject' \
  src/postgres/binding/query_binder*.cpp

check_zero_matches \
  "Retired bind-time pulled-up subquery constant substitution (mini pull_up_subqueries on PG AST) must not be reintroduced (propagate constants in LogicalOptimizer)" \
  '\b(CollectPulledUpSubqueryConsts|SubstitutePulledUpConsts|PruneNullablePulledUpConsts|pg_pullup_const_subst)\b' \
  --glob '*.{h,hpp,c,cpp}' \
  src/

check_zero_matches \
  "PG prosupport plan-time emulation, planner sandboxes, and pg_statistic type-mutation snooping are forbidden across src/ (AGENTS.md Invariant #8)" \
  '(prosupport_validator|pg_planner_sandbox|\bprosupport\b|\bVerifyBoundFuncProsupportSimplify\b|\bTrySimplifyOrVerifyPgProsupportAtBind\b|\bRunPgProsupportInSandbox\b|\bRunPgProsupportVerifyInSandbox\b|\bRunInPgPlannerSandbox\b|\bValidateExprPgProsupport\b|\bHostFuncValidatesConstArgsOnNull\b|\bBoundFuncValidatesConstArgsOnNull\b|\bMayValidateConstArgOnNull\b|\bhas_pg_prosupport\b|\bInspectBareNumericAttrStats\b)' \
  --glob '*.{h,hpp,c,cpp}' \
  src/

check_zero_matches \
  "Retired bind-time PG const-folding probe (pg_const_fold_probe) must not be reintroduced (fold constants in LogicalOptimizer)" \
  '\b(pg_const_fold_probe|FoldAndCopyConstNodeInPgTry|TryEvalStaticPgBool|TryEvalStaticPgNonNullConst|TryFoldImmutableHostConstToExpr|VerifyImmutableConstNumericFits128Bit|VerifyImmutableConstExprNode|EnsurePgOuterConstEvalValid|WalkPgLiveExprChildren)\b' \
  --glob '*.{h,hpp,c,cpp}' \
  src/

check_zero_matches \
  "Retired post-bind full-Query eval_const_expressions replay (pg_yaap_verify_plan_time_const_eval) must not be reintroduced" \
  '\b(pg_yaap_verify_plan_time_const_eval|pg_yaap_eval_const_jointree_quals|pg_yaap_verify_const_eval_walker)\b' \
  --glob '*.{h,hpp,c,cpp}' \
  src/

check_plan_time_validator_budget() {
  local target="src/postgres/binding/plan_time_validator.cpp"
  local max_lines=220
  local line_count
  line_count="$(wc -l < "${target}" | tr -d ' ')"
  if [[ "${line_count}" -gt "${max_lines}" ]]; then
    echo "FAIL: ${target} has ${line_count} lines (budget <= ${max_lines}); do not turn plan_time_validator.cpp back into a PG planner emulator (see AGENTS.md Invariant #8)" >&2
    return 1
  fi
  return 0
}

check_plan_time_validator_budget

check_c_header_extern_c_guards() {
  python3 - <<'PYEOF'
import os, re, sys

pg_inc = re.compile(r'^\s*#\s*include\s+"postgres\.h"')
extern_c = re.compile(r'extern\s+"C"\s*\{')
violations = []

for dp, dirnames, fns in os.walk("src"):
    dirnames.sort()
    for fn in sorted(fns):
        if not fn.endswith(".h"):
            continue
        full = os.path.normpath(os.path.join(dp, fn)).replace(os.sep, "/")
        lines = open(full, "r", encoding="utf-8", errors="replace").read().splitlines()
        saw_extern_c = False
        for lineno, line in enumerate(lines, 1):
            if extern_c.search(line):
                saw_extern_c = True
            if pg_inc.match(line) and not saw_extern_c:
                violations.append(f"{full}:{lineno}:{line}")
                break

if violations:
    sys.stderr.write('FAIL: Every .h header in src/ that includes "postgres.h" must wrap PostgreSQL headers inside extern "C" so C++ TUs never emit C++-mangled PG symbol references\n')
    for v in violations:
        sys.stderr.write(v + "\n")
    sys.exit(1)
PYEOF
}

check_c_header_extern_c_guards

check_zero_matches \
  "src/core/, src/optimizer/, and src/executor/ must stay free of PostgreSQL pg_proc/pg_operator string literals and dead BOUND_COMPARISON (normalize at src/postgres/ boundary)" \
  '("~~"|"!~~"|"~~\\*"|"!~~\\*"|"float8um"|"numeric_uminus"|"int2"|"int4"|"int8"|"float4"|"float8"|"bpchar"|\bBOUND_COMPARISON\b|ExpressionType::OPAQUE)' \
  --glob '*.{h,hpp,c,cpp}' \
  src/core/ src/optimizer/ src/executor/

check_zero_matches \
  "SingleJoinPlacement must remain a pure relational-algebra placement rule (no LogicalDummyScan gate synthesis or TableIndex allocation)" \
  '(\bLogicalDummyScan\b|\bnext_table_index\b|\bAllocTableIndex\b)' \
  src/optimizer/rules/subquery/single_join_placement.hpp \
  src/optimizer/rules/subquery/single_join_placement.cpp

check_zero_matches \
  "Retired OnetimeGateExtraction and LogicalDummyScan gate special-casing must not be reintroduced" \
  '\b(OnetimeGateExtraction|IsDummyRootedGateSubtree|IsPhysicalDummyGateSubtree)\b' \
  --glob '*.{h,hpp,c,cpp}' \
  src/

check_zero_matches \
  "optimizer_registry.h C ABI must use typed uint64 plan_id handles instead of raw void* OptimizerPlanBundle pointers" \
  '\bvoid\s*\*' \
  src/postgres/extension/optimizer_registry.h

check_module_line_budget() {
  local target="$1"
  local max_lines="$2"
  local line_count
  line_count="$(wc -l < "${target}" | tr -d ' ')"
  if [[ "${line_count}" -gt "${max_lines}" ]]; then
    echo "FAIL: ${target} has ${line_count} lines (budget <= ${max_lines})" >&2
    return 1
  fi
  return 0
}

check_module_line_budget "src/optimizer/planner/decorrelation/decorrelate_flatten_delim.cpp" 1300
check_module_line_budget "src/optimizer/planner/lowering/subquery_plan_lowering.cpp" 1850
check_module_line_budget "src/optimizer/planner/lowering/grouping_sets_lowering.cpp" 900
check_module_line_budget "src/optimizer/planner/lowering/algebraic_plan_lowering.cpp" 500
check_module_line_budget "src/optimizer/physical/physical_capability_validator.cpp" 1300
check_module_line_budget "src/postgres/binding/plan_capability_validator.cpp" 400
check_module_line_budget "src/postgres/binding/query_binder.cpp" 900
check_module_line_budget "src/postgres/binding/query_binder_from.cpp" 1300
check_module_line_budget "src/postgres/binding/query_binder_output_rewrite.cpp" 1550
check_module_line_budget "src/postgres/binding/query_binder_expr.cpp" 1600
check_module_line_budget "src/postgres/binding/query_binder_expr_call.cpp" 400
check_module_line_budget "src/postgres/binding/query_binder_array_row.cpp" 780
check_module_line_budget "src/postgres/binding/query_binder_agg_window.cpp" 1000
check_module_line_budget "src/postgres/binding/query_binder_grouping_sets.cpp" 400
check_module_line_budget "src/postgres/catalog/pg_access_path.cpp" 750
check_module_line_budget "src/postgres/routing/query_router.cpp" 750
check_module_line_budget "src/postgres/routing/query_router_oltp_index.cpp" 600

check_zero_matches \
  "Retired BOUND_BINDER_DEFERRED and ParamKind::SUBLINK host-leaky IR nodes must not reappear in src/" \
  '\b(BOUND_BINDER_DEFERRED|ParamKind|MakeSublink|IsSublink)\b' \
  --glob '*.{h,hpp,c,cpp}' \
  src/

check_zero_matches \
  "src/optimizer/access_path.hpp must use opaque host_key_binding instead of mirroring PostgreSQL ScanKeyData fields" \
  '\b(strategy_num|subtype_tag|op_func_id|rhs_typlen|rhs_typbyval|rhs_typalign|array_type_tag)\b' \
  src/optimizer/access_path.hpp

check_zero_matches \
  "pg_yaap.numeric_mode must remain sealed at src/postgres/ bind/plan entry" \
  '(pg_yaap_numeric_mode|YAAP_NUMERIC_(STRICT|BOUNDED))' \
  --glob '*.{h,hpp,c,cpp}' \
  --glob '!src/postgres/compat/pg_yaap_guc.h' \
  --glob '!src/postgres/extension/guc.c' \
  --glob '!src/postgres/extension/optimizer_registry.cpp' \
  --glob '!src/postgres/types/type_binder.cpp' \
  --glob '!src/postgres/functions/function_binder.cpp' \
  --glob '!src/postgres/binding/query_binder_expr.cpp' \
  --glob '!src/postgres/binding/query_binder_array_row.cpp' \
  src/

check_zero_matches \
  "Removed pg_const_eval_sandbox must not be referenced in src/" \
  'pg_const_eval_sandbox' \
  --glob '*.{h,hpp,c,cpp}' \
  src/

check_zero_matches \
  "src/executor/compiler/ and exec_index_scan_common.hpp must not perform PG catalog lookups (use bound/plan metadata)" \
  '(utils/lsyscache\.h|utils/syscache\.h|\bScopedRelation\b|\bget_typlenbyval|\bget_attname\b|\bpg_yaap_compat_collation_is_c\b)' \
  --glob '*.{h,hpp,c,cpp}' \
  src/executor/compiler/ src/executor/operators/scan/exec_index_scan_common.hpp

check_zero_matches \
  "src/executor/ must not include postgres/compat/pg_yaap_guc.h (read immutable ExecRuntimeConfig snapshot instead)" \
  'postgres/compat/pg_yaap_guc\.h' \
  --glob '*.{h,hpp,c,cpp}' \
  src/executor/

check_zero_matches \
  "src/executor/ must not include postgres/compat/pg_catalog_raii.hpp or use catalog RAII wrappers (ScopedRelation, ScopedSysCacheTuple, ScopedPgList)" \
  '(postgres/compat/pg_catalog_raii\.hpp|\b(ScopedRelation|ScopedSysCacheTuple|ScopedPgList)\b)' \
  --glob '*.{h,hpp,c,cpp}' \
  src/executor/

check_zero_matches \
  "Edge deform/codec headers (vector/pg_data_chunk.hpp, vector/data_chunk_deform.hpp) are restricted to executor/vector/ and executor/operators/{scan,sink}/" \
  '#\s*include\s+[<"](\.\./)*(executor/)?vector/(pg_data_chunk|data_chunk_deform)\.hpp[>"]' \
  --glob '*.{h,hpp,c,cpp}' \
  --glob '!src/executor/vector/**' \
  --glob '!src/executor/operators/scan/**' \
  --glob '!src/executor/operators/sink/**' \
  src/

check_zero_matches \
  "postgres/types/pg_codec_spec.hpp is restricted to src/postgres/ (use common/codec_spec.hpp in executor/)" \
  'postgres/types/pg_codec_spec\.hpp' \
  --glob '*.{h,hpp,c,cpp}' \
  --glob '!src/postgres/**' \
  src/

check_zero_matches \
  "Camouflaged PostgreSQL typmod bit-packing and tuple-deform decode types must not exist outside src/postgres/types/pg_codec_spec.hpp" \
  '\b(kPackedTypmodHeaderBias|kCompactNumericDecDigits|kCompactNumericNBase|GetNumericScaleFromPackedTypmod|GetNumericPrecisionFromPackedTypmod|DecodePackedNumericTypmod|MakePackedNumericTypmod|DeformDecodeKind|DeformDecodeSpec)\b' \
  --glob '*.{h,hpp,c,cpp}' \
  src/

check_zero_matches \
  "Non-edge executor modules and compiler/ must not include postgres/types/* (use common/codec_spec.hpp or common/exec_host_ops.hpp)" \
  '#\s*include\s+[<"](\.\./)*postgres/types/' \
  --glob '*.{h,hpp,c,cpp}' \
  src/executor/common/ \
  src/executor/buffer_manager/ \
  src/executor/row_store/ \
  src/executor/runtime/ \
  src/executor/compiler/ \
  src/executor/operators/source/ \
  src/executor/operators/filter_proj/ \
  src/executor/operators/join/ \
  src/executor/operators/aggregate/ \
  src/executor/operators/sort_window/

check_zero_matches \
  "src/executor/compiler/ must remain a pure PhysicalOperator -> FrozenCompiledPlan lowering pass (no PG execution state, Datum, PgEdgeCodec, yaap::postgres, pg_cpp_guard, elog/ereport, runtime fixpoint drivers, host partition-prune callbacks, or mutable runtime/row_store/buffer_manager headers)" \
  '(\bQueryDesc\b|\bEState\b|\bParamListInfo\b|\bDatum\b|yaap::postgres|\bPgEdgeCodec\b|\bDriveRecursiveOptimizerPlan\b|\bRecursivePlanExecutionHost\b|\bRuntimePartitionPruneFn\b|\bruntime_partition_prune_fn\b|postgres/compat/pg_cpp_guard\.hpp|\b(elog|ereport)\s*\(|#\s*include\s+[<"](\.\./)*(executor/)?(runtime/(pipeline_descriptor|operator_factory|plan_publication|dsm_control|pipeline_leader|pipeline_expr_eval|shared_channel_state|runtime_filter_state)\.hpp|runtime/recursive/|row_store/(tuple_data_collection|tuple_data_ops|yaap_segmented_tdc)\.hpp|buffer_manager/))' \
  --glob '*.{h,hpp,c,cpp}' \
  src/executor/compiler/

check_zero_matches \
  "src/executor/compiler/, src/executor/runtime/plan/, tuple_data_layout.{hpp,cpp}, and common/{codec_spec,exec_host_ops,exec_runtime_config}.hpp must have ZERO PostgreSQL headers, typedefs, or macros" \
  '(postgres\.h|pg_yaap_postgres\.h|utils/dsa\.h|utils/errcodes\.h|PG_VERSION_NUM|\bOid\b|\bInvalidOid\b|\bOidIsValid\b|\bRegProcedure\b|\bdsa_pointer\b|\bInvalidDsaPointer\b|\bDsaPointerIsValid\b|\bDatum\b|\bBlockNumber\b|\bOffsetNumber\b|\bFLEXIBLE_ARRAY_MEMBER\b|\bAssert\b|ERRCODE_|\bYAAP_ERROR\b|\bYAAP_ERROR_CODE\b|\bInvokePgKernelCall\b)' \
  --glob '*.{h,hpp,c,cpp}' \
  src/executor/compiler/ \
  src/executor/runtime/plan/ \
  src/executor/row_store/tuple_data_layout.hpp \
  src/executor/row_store/tuple_data_layout.cpp \
  src/executor/common/codec_spec.hpp \
  src/executor/common/exec_host_ops.hpp \
  src/executor/common/exec_runtime_config.hpp

check_zero_matches \
  "Host-neutral contract headers (common/codec_spec.hpp, pg_codec_spec.hpp, exec_runtime_config.hpp, exec_host_ops.hpp, pipeline_chunk.hpp) must not include PostgreSQL backend headers" \
  '#\s*include\s+[<"](postgres\.h|postgres/compat/pg_yaap_postgres\.h|varatt\.h|utils/|catalog/|access/|storage/|nodes/)' \
  src/executor/common/codec_spec.hpp \
  src/postgres/types/pg_codec_spec.hpp \
  src/executor/common/exec_runtime_config.hpp \
  src/executor/common/exec_host_ops.hpp \
  src/executor/vector/pipeline_chunk.hpp

check_non_edge_executor_pg_headers() {
  python3 - <<'PYEOF'
import os, re, sys

inc_pat = re.compile(r'^\s*#\s*include\s+[<"]([^>"]+)[>"]')

STD_SYSTEM_HEADERS = {
    "algorithm", "arm_neon.h", "array", "atomic", "bit", "cassert", "cctype",
    "cerrno", "cfenv", "cfloat", "charconv", "chrono", "cinttypes",
    "climits", "cmath", "concepts", "cstdarg", "cstddef", "cstdint", "cstdio",
    "cstdlib", "cstring", "ctime", "deque", "emmintrin.h", "errno.h",
    "exception", "fcntl.h", "functional", "immintrin.h", "initializer_list",
    "iterator", "limits", "list", "map", "memory", "mutex", "new",
    "numeric", "optional", "pthread.h", "queue", "set",
    "span", "sstream", "stddef.h", "stdexcept", "stdint.h", "stdio.h", "stdlib.h",
    "string", "string.h", "string_view", "sys/mman.h", "sys/resource.h",
    "sys/stat.h", "sys/time.h", "sys/types.h", "time.h", "tuple",
    "type_traits", "unistd.h", "unordered_map", "unordered_set", "utility",
    "variant", "vector",
}

PROJECT_INCLUDE_ROOTS = ("src", "src/executor", "src/optimizer", "src/core")

ZERO_PG_ALLOWED_HEADERS = set()

NON_EDGE_EXEC_ALLOWED_PG_HEADERS = {
    "postgres.h",
    "postgres/compat/pg_yaap_postgres.h",
    "postgres/compat/pg_cpp_guard.hpp",
    "postgres/compat/pg_dsm_compat.h",
    "miscadmin.h",
    "port/atomics.h",
    "utils/dsa.h",
    "utils/elog.h",
    "utils/errcodes.h",
    "utils/memutils.h",
    "utils/palloc.h",
    "utils/resowner.h",
    "utils/wait_event.h",
    "storage/buffile.h",
    "storage/fd.h",
    "storage/fileset.h",
    "storage/ipc.h",
    "storage/lwlock.h",
    "storage/sharedfileset.h",
    "storage/spin.h",
}

RUNTIME_ALLOWED_PG_HEADERS = {
    "access/parallel.h",
    "access/xact.h",
    "catalog/namespace.h",
    "executor/execdesc.h",
    "executor/instrument.h",
    "libpq/pqsignal.h",
    "miscadmin.h",
    "pgstat.h",
    "port/atomics.h",
    "portability/instr_time.h",
    "postgres.h",
    "postgres/compat/pg_chunk_allocator.hpp",
    "postgres/compat/pg_cpp_guard.hpp",
    "postgres/compat/pg_dsm_compat.h",
    "postgres/compat/pg_yaap_postgres.h",
    "postmaster/bgworker.h",
    "storage/dsm.h",
    "storage/fd.h",
    "storage/ipc.h",
    "storage/latch.h",
    "storage/lwlock.h",
    "storage/proc.h",
    "storage/procarray.h",
    "storage/s_lock.h",
    "storage/sharedfileset.h",
    "storage/shm_toc.h",
    "storage/spin.h",
    "tcop/dest.h",
    "tcop/tcopprot.h",
    "utils/dsa.h",
    "utils/elog.h",
    "utils/errcodes.h",
    "utils/guc.h",
    "utils/inval.h",
    "utils/memutils.h",
    "utils/snapmgr.h",
    "utils/timestamp.h",
    "utils/wait_event.h",
}

RUNTIME_RECURSIVE_ALLOWED_PG_HEADERS = {
    "executor/executor.h",
    "miscadmin.h",
    "postgres.h",
    "postgres/compat/pg_cpp_guard.hpp",
    "utils/dsa.h",
    "utils/memutils.h",
}

EDGE_EXEC_ALLOWED_PG_HEADERS = {
    "access/amapi.h",
    "access/genam.h",
    "access/heapam.h",
    "access/htup.h",
    "access/htup_details.h",
    "access/itup.h",
    "access/relscan.h",
    "access/sdir.h",
    "access/skey.h",
    "access/tableam.h",
    "access/tupdesc.h",
    "access/tupdesc_details.h",
    "access/tupmacs.h",
    "access/visibilitymap.h",
    "common/hashfn.h",
    "common/pg_prng.h",
    "datatype/timestamp.h",
    "dlfcn.h",
    "executor/execdesc.h",
    "executor/executor.h",
    "executor/tstoreReceiver.h",
    "executor/tuptable.h",
    "fmgr.h",
    "miscadmin.h",
    "nodes/tidbitmap.h",
    "port/atomics.h",
    "port/pg_bitutils.h",
    "postgres.h",
    "postgres/compat/pg_chunk_allocator.hpp",
    "postgres/compat/pg_compat.h",
    "postgres/compat/pg_cpp_guard.hpp",
    "postgres/compat/pg_scan_compat.h",
    "postgres/compat/pg_tupdesc_compat.h",
    "postgres/types/pg_edge_codec.hpp",
    "postgres/types/pg_numeric_layout.h",
    "stdbool.h",
    "storage/block.h",
    "storage/buf.h",
    "storage/bufmgr.h",
    "storage/bufpage.h",
    "storage/fd.h",
    "storage/io_worker.h",
    "storage/ipc.h",
    "storage/latch.h",
    "storage/lwlock.h",
    "storage/off.h",
    "storage/predicate.h",
    "storage/proc.h",
    "storage/procarray.h",
    "storage/read_stream.h",
    "tcop/dest.h",
    "utils/array.h",
    "utils/builtins.h",
    "utils/dsa.h",
    "utils/elog.h",
    "utils/fmgrprotos.h",
    "utils/memutils.h",
    "utils/numeric.h",
    "utils/rel.h",
    "utils/resowner.h",
    "utils/snapmgr.h",
    "utils/snapshot.h",
    "utils/wait_event.h",
    "varatt.h",
}

def is_non_postgres_project_header(inc: str, file_dir: str) -> bool:
    if inc.startswith("postgres/") or inc == "postgres.h":
        return False
    rel_cand = os.path.normpath(os.path.join(file_dir, inc)).replace(os.sep, "/")
    if rel_cand.startswith("src/") and not rel_cand.startswith("src/postgres/") and os.path.isfile(rel_cand):
        return True
    for root in PROJECT_INCLUDE_ROOTS:
        cand = os.path.normpath(os.path.join(root, inc)).replace(os.sep, "/")
        if not cand.startswith("src/postgres/") and os.path.isfile(cand):
            return True
    return False

TIERS = [
    (
        "pure-C++ plan/compiler/contract modules (compiler, runtime/plan, tuple_data_layout, common/{codec_spec,exec_host_ops,exec_runtime_config}.hpp, pg_codec_spec.hpp)",
        ZERO_PG_ALLOWED_HEADERS,
        [
            "src/executor/compiler",
            "src/executor/runtime/plan",
            "src/executor/row_store/tuple_data_layout.hpp",
            "src/executor/row_store/tuple_data_layout.cpp",
            "src/executor/common/codec_spec.hpp",
            "src/executor/common/exec_host_ops.hpp",
            "src/executor/common/exec_runtime_config.hpp",
            "src/postgres/types/pg_codec_spec.hpp",
        ],
    ),
    (
        "executor runtime orchestrator (src/executor/runtime excluding plan/ and recursive/)",
        RUNTIME_ALLOWED_PG_HEADERS,
        ["src/executor/runtime"],
    ),
    (
        "executor recursive runtime (src/executor/runtime/recursive)",
        RUNTIME_RECURSIVE_ALLOWED_PG_HEADERS,
        ["src/executor/runtime/recursive"],
    ),
    (
        "non-edge executor modules (common, buffer_manager, row_store, operators/{source,filter_proj,join,aggregate,sort_window})",
        NON_EDGE_EXEC_ALLOWED_PG_HEADERS,
        [
            "src/executor/common",
            "src/executor/buffer_manager",
            "src/executor/row_store",
            "src/executor/operators/source",
            "src/executor/operators/filter_proj",
            "src/executor/operators/join",
            "src/executor/operators/aggregate",
            "src/executor/operators/sort_window",
        ],
    ),
    (
        "edge executor modules (vector excluding yaap_llvmjit.cpp, operators/scan, operators/sink)",
        EDGE_EXEC_ALLOWED_PG_HEADERS,
        [
            "src/executor/vector",
            "src/executor/operators/scan",
            "src/executor/operators/sink",
        ],
    ),
]

violations = []
for tier_name, allowed_pg, targets in TIERS:
    for target in targets:
        if os.path.isfile(target):
            candidate_files = [os.path.normpath(target).replace(os.sep, "/")]
        else:
            candidate_files = []
            for dp, dirnames, fns in os.walk(target):
                norm_dp = os.path.normpath(dp).replace(os.sep, "/")
                if target == "src/executor/runtime" and norm_dp == "src/executor/runtime":
                    for skip_sub in ("plan", "recursive"):
                        if skip_sub in dirnames:
                            dirnames.remove(skip_sub)
                dirnames.sort()
                for fn in sorted(fns):
                    if fn.endswith((".h", ".hpp", ".c", ".cpp")):
                        full_path = os.path.normpath(os.path.join(dp, fn)).replace(os.sep, "/")
                        if full_path == "src/executor/vector/yaap_llvmjit.cpp":
                            continue
                        candidate_files.append(full_path)
        for full in candidate_files:
            file_dir = os.path.dirname(full)
            lines = open(full, "r", encoding="utf-8", errors="replace").read().splitlines()
            for lineno, line in enumerate(lines, 1):
                m = inc_pat.match(line)
                if not m:
                    continue
                inc = m.group(1)
                if inc in STD_SYSTEM_HEADERS:
                    continue
                if is_non_postgres_project_header(inc, file_dir):
                    continue
                if inc not in allowed_pg:
                    violations.append(f"[{tier_name}] {full}:{lineno}: {line.strip()} (disallowed PG/external header '{inc}')")

if violations:
    sys.stderr.write("FAIL: Positive PostgreSQL header allowlist violated in executor / runtime / compiler modules\n")
    for v in violations:
        sys.stderr.write(v + "\n")
    sys.exit(1)
PYEOF
}

check_non_edge_executor_pg_headers

check_no_throwing_pg_calls_in_destructors() {
  python3 - <<'PYEOF'
import os, re, sys

dtor_sig_pat = re.compile(r'~\s*[A-Za-z_][A-Za-z0-9_]*\s*\(\s*(?:void)?\s*\)\s*(?:noexcept(?:\s*\([^)]*\))?)?\s*(?:override\s*)?\{')
forbidden_pat = re.compile(r'\b(InvokePgKernelCall|YAAP_ERROR|YAAP_ERROR_CODE|ereport\s*\(\s*ERROR|elog\s*\(\s*ERROR)\b')

def strip_comments_and_strings(src: str) -> str:
    def repl(m):
        return re.sub(r'[^\n]', ' ', m.group(0))
    return re.sub(
        r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'',
        repl,
        src,
        flags=re.S,
    )

violations = []
for root in ("src/executor", "src/postgres"):
    for dp, dirnames, fns in os.walk(root):
        dirnames.sort()
        for fn in sorted(fns):
            if not fn.endswith((".hpp", ".cpp")):
                continue
            rel = os.path.normpath(os.path.join(dp, fn)).replace(os.sep, "/")
            raw = open(rel, "r", encoding="utf-8", errors="replace").read()
            cleaned = strip_comments_and_strings(raw)
            raw_lines = raw.splitlines()
            for m in dtor_sig_pat.finditer(cleaned):
                brace_start = m.end() - 1
                depth = 0
                pos = brace_start
                n = len(cleaned)
                while pos < n:
                    ch = cleaned[pos]
                    if ch == '{':
                        depth += 1
                    elif ch == '}':
                        depth -= 1
                        if depth == 0:
                            break
                    pos += 1
                body = cleaned[brace_start:pos + 1]
                start_line = cleaned.count('\n', 0, brace_start) + 1
                for fm in forbidden_pat.finditer(body):
                    lineno = start_line + body.count('\n', 0, fm.start())
                    violations.append(f"{rel}:{lineno}:{raw_lines[lineno - 1]}")

if violations:
    sys.stderr.write("FAIL: Throwing PG calls / YAAP_ERROR are forbidden inside C++17 noexcept destructors (use InvokePgCleanupNoThrow instead)\n")
    for v in violations:
        sys.stderr.write(v + "\n")
    sys.exit(1)
PYEOF
}

check_no_throwing_pg_calls_in_destructors

check_zero_matches \
  "Non-edge executor modules must not reference PostgreSQL Oid / InvalidOid / OidIsValid / RegProcedure typedefs or macros" \
  '\b(Oid|InvalidOid|OidIsValid|RegProcedure)\b' \
  --glob '*.{h,hpp,c,cpp}' \
  src/executor/common/ \
  src/executor/buffer_manager/ \
  src/executor/row_store/ \
  src/executor/runtime/ \
  src/executor/compiler/ \
  src/executor/operators/source/ \
  src/executor/operators/filter_proj/ \
  src/executor/operators/join/ \
  src/executor/operators/aggregate/ \
  src/executor/operators/sort_window/

check_zero_matches \
  "Standalone LLVM JIT provider (src/executor/vector/yaap_llvmjit.cpp) must have ZERO PostgreSQL headers, typedefs, or backend macros" \
  '(postgres\.h|pg_yaap_postgres\.h|\bOid\b|\bInvalidOid\b|\bDatum\b|\bMemoryContext\b|\bpalloc\b|\bpfree\b|\bereport\b|\belog\b|\bPG_TRY\b|\bPG_CATCH\b)' \
  src/executor/vector/yaap_llvmjit.cpp

check_no_bare_stl_in_executor() {
  python3 - <<'PYEOF'
import os, re, sys

EXEMPT_FILES = {
    "src/executor/common/memory.hpp",
    "src/executor/row_store/tuple_data_layout.hpp",
    "src/executor/runtime/pipeline_dsm_lookup.hpp",
    "src/executor/vector/yaap_llvmjit.cpp",
}

bare_stl_pat = re.compile(r'\bstd::(vector|unordered_map|unordered_set|map|set|list|deque)\s*<')

def strip_comments(src: str) -> str:
    def repl(m):
        return re.sub(r'[^\n]', ' ', m.group(0))
    return re.sub(r'//[^\n]*|/\*.*?\*/', repl, src, flags=re.S)

violations = []
for dp, dirnames, fns in os.walk("src/executor"):
    norm_dp = os.path.normpath(dp).replace(os.sep, "/")
    if norm_dp == "src/executor" and "compiler" in dirnames:
        dirnames.remove("compiler")
    if norm_dp == "src/executor/runtime" and "plan" in dirnames:
        dirnames.remove("plan")
    dirnames.sort()
    for fn in sorted(fns):
        if not fn.endswith((".h", ".hpp", ".cpp")):
            continue
        rel = os.path.normpath(os.path.join(dp, fn)).replace(os.sep, "/")
        if rel in EXEMPT_FILES:
            continue
        raw = open(rel, "r", encoding="utf-8", errors="replace").read()
        cleaned = strip_comments(raw)
        raw_lines = raw.splitlines()
        for lineno, line in enumerate(cleaned.splitlines(), 1):
            if bare_stl_pat.search(line):
                violations.append(f"{rel}:{lineno}:{raw_lines[lineno - 1]}")

if violations:
    sys.stderr.write("FAIL: Bare heap-allocated std::{vector,unordered_map,unordered_set,map,set,list,deque} is forbidden in runtime/operator executor code (use PgVector / PgUnorderedMap / PgUnorderedSet)\n")
    for v in violations:
        sys.stderr.write(v + "\n")
    sys.exit(1)
PYEOF
}

check_no_bare_stl_in_executor

check_no_bare_check_for_interrupts_in_executor() {
  python3 - <<'PYEOF'
import os, re, sys

def strip_comments(src: str) -> str:
    def repl(m):
        return re.sub(r'[^\n]', ' ', m.group(0))
    return re.sub(r'//[^\n]*|/\*.*?\*/', repl, src, flags=re.S)

violations = []
for dp, dirnames, fns in os.walk("src/executor"):
    dirnames.sort()
    for fn in sorted(fns):
        if not fn.endswith((".h", ".hpp", ".cpp")):
            continue
        rel = os.path.normpath(os.path.join(dp, fn)).replace(os.sep, "/")
        raw = open(rel, "r", encoding="utf-8", errors="replace").read()
        cleaned = strip_comments(raw)
        raw_lines = raw.splitlines()
        for lineno, line in enumerate(cleaned.splitlines(), 1):
            if "CHECK_FOR_INTERRUPTS()" in line and "InvokePgKernelCall" not in line:
                violations.append(f"{rel}:{lineno}:{raw_lines[lineno - 1]}")

if violations:
    sys.stderr.write("FAIL: Bare CHECK_FOR_INTERRUPTS() is forbidden in src/executor/ (wrap inside yaap::postgres::InvokePgKernelCall)\n")
    for v in violations:
        sys.stderr.write(v + "\n")
    sys.exit(1)
PYEOF
}

check_no_bare_check_for_interrupts_in_executor

check_no_unguarded_pg_api_in_executor() {
  python3 - <<'PYEOF'
import os, re, sys

def strip_comments_and_literals(src: str) -> str:
    def repl(m):
        return re.sub(r'[^\n]', ' ', m.group(0))
    return re.sub(
        r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'',
        repl, src, flags=re.S)

rel_pat = re.compile(r'\b(relation_open|index_open|table_open)\s*\(')
mcxt_pat = re.compile(r'\b(AllocSetContextCreate)\s*\(')
guard_open = re.compile(r'\b(InvokePgKernelCall|InvokePgTryWithCleanup|InvokePgCleanupNoThrow|InvokeWithCppToPgBridge)\s*\(')

violations = []
for dp, dirnames, fns in os.walk("src/executor"):
    dirnames.sort()
    for fn in sorted(fns):
        if not fn.endswith((".h", ".hpp", ".cpp")):
            continue
        rel = os.path.normpath(os.path.join(dp, fn)).replace(os.sep, "/")
        check_mcxt = rel.startswith("src/executor/operators/")
        raw = open(rel, "r", encoding="utf-8", errors="replace").read()
        cleaned = strip_comments_and_literals(raw)
        raw_lines = raw.splitlines()
        paren_depth = 0
        brace_depth = 0
        guard_depths = []
        pg_try_depths = []
        for lineno, line in enumerate(cleaned.splitlines(), 1):
            in_guard = bool(guard_depths or pg_try_depths or guard_open.search(line))
            if not in_guard:
                m = rel_pat.search(line)
                if m is None and check_mcxt:
                    m = mcxt_pat.search(line)
                if m is not None:
                    violations.append(f"{rel}:{lineno}: [{m.group(1)}] {raw_lines[lineno - 1]}")
            i = 0
            n = len(line)
            while i < n:
                ch = line[i]
                if ch == '(':
                    paren_depth += 1
                elif ch == ')':
                    paren_depth -= 1
                    while guard_depths and paren_depth < guard_depths[-1]:
                        guard_depths.pop()
                elif ch == '{':
                    brace_depth += 1
                elif ch == '}':
                    brace_depth -= 1
                elif ch.isalpha() or ch == '_':
                    j = i
                    while j < n and (line[j].isalnum() or line[j] == '_'):
                        j += 1
                    tok = line[i:j]
                    if tok in ("InvokePgKernelCall", "InvokePgTryWithCleanup",
                               "InvokePgCleanupNoThrow", "InvokeWithCppToPgBridge"):
                        k = j
                        while k < n and line[k].isspace():
                            k += 1
                        if k < n and line[k] == '(':
                            guard_depths.append(paren_depth + 1)
                    elif tok == "PG_TRY":
                        pg_try_depths.append(brace_depth)
                    elif tok == "PG_END_TRY" and pg_try_depths:
                        pg_try_depths.pop()
                    i = j
                    continue
                i += 1

if violations:
    sys.stderr.write(
        "FAIL: Unguarded ereport-capable PG API call in src/executor/ "
        "(wrap relation_open/index_open/table_open and operator AllocSetContextCreate "
        "in InvokePgKernelCall / InvokePgTryWithCleanup)\n"
    )
    for v in violations:
        sys.stderr.write(v + "\n")
    sys.exit(1)
PYEOF
}

check_no_unguarded_pg_api_in_executor

check_no_unguarded_pg_api_in_binding() {
  python3 - <<'PYEOF'
import os, re, sys

def strip_comments_and_literals(src: str) -> str:
    def repl(m):
        return re.sub(r'[^\n]', ' ', m.group(0))
    return re.sub(
        r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'',
        repl, src, flags=re.S)

api_pat = re.compile(
    r'\b(exprType|exprTypmod|exprCollation|relation_open|index_open|table_open|SearchSysCache\d*)\s*\('
)
guard_names = (
    "InvokePgKernelCall",
    "InvokePgTryWithCleanup",
    "InvokePgCleanupNoThrow",
    "InvokeWithCppToPgBridge",
)
guard_open = re.compile(r'\b(' + '|'.join(guard_names) + r')\s*\(')

# Static helpers that execute exclusively inside an active PG_TRY() /
# InvokePgKernelCall frame (must never nest InvokePgKernelCall inside PG_TRY()).
sandbox_only_helpers = {
    ("src/postgres/binding/pg_query_readonly.cpp", "CheckFunctionsInNodeReadOnly"),
}

violations = []
for dp, dirnames, fns in os.walk("src/postgres/binding"):
    dirnames.sort()
    for fn in sorted(fns):
        if not fn.endswith((".h", ".hpp", ".cpp")):
            continue
        rel = os.path.normpath(os.path.join(dp, fn)).replace(os.sep, "/")
        raw = open(rel, "r", encoding="utf-8", errors="replace").read()
        cleaned = strip_comments_and_literals(raw)
        raw_lines = raw.splitlines()
        paren_depth = 0
        brace_depth = 0
        guard_depths = []
        pg_try_depths = []
        current_fn = ""
        current_fn_brace_depth = -1
        pending_fn = ""
        for lineno, line in enumerate(cleaned.splitlines(), 1):
            m_fn = re.match(r'^(?:static\s+)?([A-Za-z_]\w*)\s*\(', line)
            if m_fn and m_fn.group(1) not in ("if", "for", "while", "switch", "namespace"):
                pending_fn = m_fn.group(1)
            in_guard = bool(guard_depths or pg_try_depths or guard_open.search(line))
            in_sandbox_helper = (rel, current_fn) in sandbox_only_helpers
            if not in_guard and not in_sandbox_helper:
                m = api_pat.search(line)
                if m is not None:
                    violations.append(f"{rel}:{lineno}: [{m.group(1)}] {raw_lines[lineno - 1]}")
            i = 0
            n = len(line)
            while i < n:
                ch = line[i]
                if ch == '(':
                    paren_depth += 1
                elif ch == ')':
                    paren_depth -= 1
                    while guard_depths and paren_depth < guard_depths[-1]:
                        guard_depths.pop()
                elif ch == '{':
                    if current_fn == "" and pending_fn and paren_depth == 0:
                        current_fn = pending_fn
                        current_fn_brace_depth = brace_depth
                        pending_fn = ""
                    brace_depth += 1
                elif ch == '}':
                    brace_depth -= 1
                    if current_fn and brace_depth == current_fn_brace_depth:
                        current_fn = ""
                        current_fn_brace_depth = -1
                elif ch.isalpha() or ch == '_':
                    j = i
                    while j < n and (line[j].isalnum() or line[j] == '_'):
                        j += 1
                    tok = line[i:j]
                    if tok in guard_names:
                        k = j
                        while k < n and line[k].isspace():
                            k += 1
                        if k < n and line[k] == '(':
                            guard_depths.append(paren_depth + 1)
                    elif tok == "PG_TRY":
                        pg_try_depths.append(brace_depth)
                    elif tok == "PG_END_TRY" and pg_try_depths:
                        pg_try_depths.pop()
                    i = j
                    continue
                i += 1

if violations:
    sys.stderr.write(
        "FAIL: Unguarded ereport-capable PG API call in src/postgres/binding/ "
        "(wrap exprType/exprTypmod/exprCollation/relation_open/index_open/table_open/SearchSysCache* "
        "in InvokePgKernelCall, SafeExpr*, or a planner/prosupport sandbox)\n"
    )
    for v in violations:
        sys.stderr.write(v + "\n")
    sys.exit(1)
PYEOF
}

check_no_unguarded_pg_api_in_binding

check_no_default_pg_container_swap() {
  python3 - <<'PYEOF'
import os, re, sys

def strip_comments(src: str) -> str:
    def repl(m):
        return re.sub(r'[^\n]', ' ', m.group(0))
    return re.sub(r'//[^\n]*|/\*.*?\*/', repl, src, flags=re.S)

pat = re.compile(r'\b(?:PgVector|PgString|PgUnorderedMap|PgUnorderedSet)\s*(?:<[^;]*>)?\s*\(\s*\)\s*\.swap\s*\(')

violations = []
for dp, dirnames, fns in os.walk("src"):
    dirnames.sort()
    for fn in sorted(fns):
        if not fn.endswith((".h", ".hpp", ".cpp")):
            continue
        rel = os.path.normpath(os.path.join(dp, fn)).replace(os.sep, "/")
        raw = open(rel, "r", encoding="utf-8", errors="replace").read()
        cleaned = strip_comments(raw)
        raw_lines = raw.splitlines()
        for lineno, line in enumerate(cleaned.splitlines(), 1):
            if pat.search(line):
                violations.append(f"{rel}:{lineno}:{raw_lines[lineno - 1]}")

if violations:
    sys.stderr.write(
        "FAIL: Default-constructed Pg* container swap overwrites the allocator context via POCS "
        "(pass target.get_allocator() to the temporary container instead)\n"
    )
    for v in violations:
        sys.stderr.write(v + "\n")
    sys.exit(1)
PYEOF
}

check_no_default_pg_container_swap

check_no_bare_mcxt_delete_or_switch_in_operators() {
  python3 - <<'PYEOF'
import os, re, sys

def strip_comments_and_literals(src: str) -> str:
    def repl(m):
        return re.sub(r'[^\n]', ' ', m.group(0))
    return re.sub(
        r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'',
        repl, src, flags=re.S)

delete_pat = re.compile(r'\bMemoryContextDelete\s*\(')
switch_pat = re.compile(r'\bMemoryContextSwitchTo\s*\(')
# EmitChunkDirectInternal and DrainOneSlot execute inside InvokePgKernelCall (PG_TRY),
# where non-trivial C++ RAII locals are forbidden (AGENTS.md §7(a)).
output_sink_allowed_funcs = ("EmitChunkDirectInternal", "DrainOneSlot")

delete_violations = []
switch_violations = []

for root in ("src/executor/operators", "src/executor/row_store"):
    for dp, dirnames, fns in os.walk(root):
        dirnames.sort()
        for fn in sorted(fns):
            if not fn.endswith((".h", ".hpp", ".cpp")):
                continue
            rel = os.path.normpath(os.path.join(dp, fn)).replace(os.sep, "/")
            raw = open(rel, "r", encoding="utf-8", errors="replace").read()
            cleaned = strip_comments_and_literals(raw)
            raw_lines = raw.splitlines()
            current_fn = ""
            for lineno, line in enumerate(cleaned.splitlines(), 1):
                if rel == "src/executor/operators/sink/output_sink.cpp":
                    m_fn = re.match(r'^LeaderOutputSession::(\w+)\s*\(', line)
                    if m_fn:
                        current_fn = m_fn.group(1)
                    elif line.startswith("}"):
                        current_fn = ""
                if root == "src/executor/operators" and delete_pat.search(line):
                    delete_violations.append(f"{rel}:{lineno}:{raw_lines[lineno - 1]}")
                if switch_pat.search(line):
                    if (rel == "src/executor/operators/sink/output_sink.cpp" and
                        current_fn in output_sink_allowed_funcs):
                        continue
                    switch_violations.append(f"{rel}:{lineno}:{raw_lines[lineno - 1]}")

if delete_violations:
    sys.stderr.write(
        "FAIL: Bare MemoryContextDelete() is forbidden in src/executor/operators/ "
        "(own child contexts with yaap::postgres::ScopedMemoryContext declared before child containers)\n"
    )
    for v in delete_violations:
        sys.stderr.write(v + "\n")
    sys.exit(1)

if switch_violations:
    sys.stderr.write(
        "FAIL: Bare MemoryContextSwitchTo() is forbidden in src/executor/{operators,row_store}/ "
        "(use yaap::postgres::ScopedMemoryContextSwitch so CurrentMemoryContext cannot drift on exceptions)\n"
    )
    for v in switch_violations:
        sys.stderr.write(v + "\n")
    sys.exit(1)
PYEOF
}

check_no_bare_mcxt_delete_or_switch_in_operators

echo "OK: Core, Optimizer internal unidirectional DAG, Executor, and Postgres host layer boundaries are clean."
