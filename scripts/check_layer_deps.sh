#!/usr/bin/env bash
set -euo pipefail

RG_BIN="${RG_BIN:-}"
if [[ -z "${RG_BIN}" ]]; then
  if command -v rg >/dev/null 2>&1; then
    RG_BIN="$(command -v rg)"
  elif [[ -x /opt/homebrew/bin/rg ]]; then
    RG_BIN="/opt/homebrew/bin/rg"
  else
    echo "check_layer_deps: ripgrep (rg) not found in PATH or /opt/homebrew/bin/rg" >&2
    exit 1
  fi
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

check_zero_matches() {
  local desc="$1"
  local pattern="$2"
  shift 2

  local output=""
  local rc=0
  output="$("${RG_BIN}" -n -e "${pattern}" "$@" 2>&1)" || rc=$?

  if [[ "${rc}" -eq 0 ]]; then
    echo "FAIL: ${desc}" >&2
    echo "${output}" >&2
    return 1
  elif [[ "${rc}" -ne 1 ]]; then
    echo "ERROR running rg for ${desc} (exit ${rc}): ${output}" >&2
    return 1
  fi
  return 0
}

check_zero_matches \
  "src/core/ must not reference PostgreSQL headers, OIDs, Datum, FuncExpr, OpExpr, or PG_VERSION_NUM" \
  "(postgres\.h|pg_yaap_postgres\.h|catalog/pg_|fmgroids\.h|PG_VERSION_NUM|\bOid\b|\bDatum\b|\bFuncExpr\b|\bOpExpr\b)" \
  --glob '*.{h,hpp,c,cpp}' src/core/

check_zero_matches \
  "PG_VERSION_NUM and fmgroids.h are restricted to src/adapter/postgres/" \
  "(PG_VERSION_NUM|fmgroids\.h)" \
  --glob '*.{h,hpp,c,cpp}' \
  --glob '!src/adapter/postgres/**' src/

check_zero_matches \
  "PG internal heapam/htup/tupmacs/llvmjit/numeric headers must stay within approved allowlist (no new executor sprawl)" \
  "(access/heapam\.h|access/htup_details\.h|access/tupmacs\.h|jit/llvmjit|utils/numeric\.h)" \
  --glob '*.{h,hpp,c,cpp}' \
  --glob '!src/adapter/postgres/**' \
  --glob '!src/executor/engine/llvmjit_deform_datachunk.cpp' \
  --glob '!src/executor/engine/core/types.hpp' \
  --glob '!src/executor/engine/core/data_chunk_deform.cpp' \
  --glob '!src/executor/engine/parallel/pipeline/output_sink.cpp' \
  --glob '!src/executor/engine/parallel/pipeline/translator_layout.cpp' \
  --glob '!src/executor/engine/parallel/pipeline/physical_seq_scan.cpp' \
  --glob '!src/executor/engine/parallel/pipeline/physical_seq_scan.hpp' \
  --glob '!src/executor/engine/parallel/pipeline/physical_seq_scan_read_stream.hpp' \
  src/

check_zero_matches \
  "HeapScanDesc internal rs_* fields are restricted to physical_seq_scan*" \
  "\brs_(cbuf|vistuples|read_stream)\b" \
  --glob '*.{h,hpp,c,cpp}' \
  --glob '!src/executor/engine/parallel/pipeline/physical_seq_scan*' \
  src/

check_zero_matches \
  "PostgreSQL *OID constants in src/executor/ must not spread beyond legacy files" \
  "\b[A-Z][A-Z0-9_]*OID\b" \
  --glob '*.{h,hpp,c,cpp}' \
  --glob '!src/executor/engine/parallel/pipeline/yaap_opt_translator_nodes_scan_agg.cpp' \
  --glob '!src/executor/engine/parallel/pipeline/yaap_opt_translator_nodes_join.cpp' \
  --glob '!src/executor/engine/parallel/pipeline/yaap_opt_translator_exprs.cpp' \
  --glob '!src/executor/engine/parallel/pipeline/yaap_opt_translator_filters.cpp' \
  --glob '!src/executor/engine/parallel/pipeline/yaap_opt_translator_common.cpp' \
  --glob '!src/executor/engine/parallel/pipeline/translator_layout.cpp' \
  --glob '!src/executor/engine/parallel/pipeline/physical_seq_scan.cpp' \
  --glob '!src/executor/engine/parallel/pipeline/physical_window.cpp' \
  --glob '!src/executor/engine/parallel/pipeline/physical_order.cpp' \
  --glob '!src/executor/engine/parallel/pipeline/physical_top_n.cpp' \
  --glob '!src/executor/engine/parallel/pipeline/physical_hash_aggregate.cpp' \
  --glob '!src/executor/engine/parallel/pipeline/tuple_data_ops.cpp' \
  src/executor/

echo "OK: Engine Core and PostgreSQL Adapter layer boundaries are clean."
