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
  --glob '!src/adapter/postgres/**' --glob '*.{h,hpp,c,cpp}' src/

echo "OK: Engine Core and PostgreSQL Adapter layer boundaries are clean."
