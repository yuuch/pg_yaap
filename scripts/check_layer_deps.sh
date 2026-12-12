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
  "src/core/ and src/optimizer/ must not reference PostgreSQL headers, OIDs, Datum, FuncExpr, OpExpr, or PG_VERSION_NUM" \
  "(postgres\.h|pg_yaap_postgres\.h|catalog/pg_|fmgroids\.h|PG_VERSION_NUM|\bOid\b|\bDatum\b|\bFuncExpr\b|\bOpExpr\b)" \
  --glob '*.{h,hpp,c,cpp}' src/core/ src/optimizer/

check_zero_matches \
  "src/core/ must not depend on src/optimizer/" \
  '(optimizer/|logical_operator\.hpp|stats_provider\.hpp)' \
  --glob '*.{h,hpp,c,cpp}' src/core/

check_zero_matches \
  "PG_VERSION_NUM and fmgroids.h are restricted to lower src/postgres/ (excluding extension/)" \
  "(PG_VERSION_NUM|fmgroids\.h)" \
  --glob '*.{h,hpp,c,cpp}' \
  --glob '!src/postgres/**' src/

check_zero_matches \
  "PG_VERSION_NUM and fmgroids.h are not allowed in src/postgres/extension/" \
  "(PG_VERSION_NUM|fmgroids\.h)" \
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
  --glob '!src/executor/operators/scan/exec_bitmap_heap_scan.cpp' \
  --glob '!src/executor/operators/scan/exec_index_scan.cpp' \
  --glob '!src/executor/operators/scan/exec_index_scan_common.hpp' \
  src/

check_zero_matches \
  "PG internal heapam/htup/tupmacs/llvmjit/numeric headers are not allowed in src/postgres/extension/" \
  "(access/heapam\.h|access/htup_details\.h|access/tupmacs\.h|jit/llvmjit|utils/numeric\.h)" \
  --glob '*.{h,hpp,c,cpp}' \
  src/postgres/extension/

check_zero_matches \
  "HeapScanDesc internal rs_* fields are restricted to physical heap scan operators (exec_seq_scan* / exec_bitmap_heap_scan.cpp)" \
  "\brs_(cbuf|vistuples|read_stream)\b" \
  --glob '*.{h,hpp,c,cpp}' \
  --glob '!src/executor/operators/scan/exec_seq_scan*' \
  --glob '!src/executor/operators/scan/exec_bitmap_heap_scan.cpp' \
  src/

check_zero_matches \
  "PostgreSQL *OID constants are not allowed in src/executor/" \
  "\b[A-Z][A-Z0-9_]*OID\b" \
  --glob '*.{h,hpp,c,cpp}' \
  src/executor/

check_zero_matches \
  "src/core/ and src/optimizer/ must not depend on src/executor/ or src/postgres/" \
  '#include\s+"(executor/|postgres/|buffer_manager/|row_store/|runtime/|compiler/|operators/|vector/(chunk_pool|data_chunk_deform|deform_jit_host|pipeline_chunk)|common/(memory|pipeline_types|query_state))' \
  --glob '*.{h,hpp,c,cpp}' \
  src/core/ src/optimizer/

check_zero_matches \
  "src/executor/ runtime & kernel modules (excluding compiler/) must not depend on compiler/ or optimizer/" \
  '#include\s+"(compiler|optimizer)/' \
  --glob '*.{h,hpp,c,cpp}' \
  --glob '!src/executor/compiler/**' \
  src/executor/

check_zero_matches \
  "src/executor/ lower modules (common, vector, buffer_manager, row_store) must not depend on operators/, runtime/, or compiler/" \
  '#include\s+"(operators|runtime|compiler)/' \
  --glob '*.{h,hpp,c,cpp}' \
  src/executor/common/ src/executor/vector/ src/executor/buffer_manager/ src/executor/row_store/

check_zero_matches \
  "Lower src/postgres/ modules must not depend on src/executor/" \
  '#include\s+"(executor|common|vector|buffer_manager|row_store|runtime|compiler|operators)/' \
  --glob '*.{h,hpp,c,cpp}' \
  --glob '!src/postgres/extension/**' \
  src/postgres/

check_zero_matches \
  "src/core/, src/executor/, and lower src/postgres/ must not depend on src/postgres/extension/" \
  '(postgres/extension/|#include\s+"(optimizer_registry\.hpp|optimizer_registry\.h|execute\.h|state\.h)")' \
  --glob '*.{h,hpp,c,cpp}' \
  --glob '!src/postgres/extension/**' \
  src/

echo "OK: Core, Executor, and Postgres host layer boundaries are clean."
