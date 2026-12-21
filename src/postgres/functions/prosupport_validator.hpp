#pragma once

#include "expression/expression.hpp"

#include <cstdint>
#include <functional>

extern "C" {
struct ErrorData;
struct FuncExpr;
struct Node;
}

namespace yaap::postgres {

/*
 * Runs PostgreSQL's SupportRequestSimplify callback for `func_oid` (if one is
 * registered in pg_proc.prosupport) once inside a short-lived scratch
 * MemoryContext and ResourceOwner guarded by PG_TRY().
 *
 * When `out_simplified` is non-null and the support hook returns a simplified
 * AST node distinct from `fcall`, it is deep-copied into the caller's
 * MemoryContext via `*out_simplified`.
 *
 * Returns true if no prosupport exists or if prosupport completes without
 * error; returns false on ordinary domain/simplification errors (after
 * flushing PG error state). Fatal cancel/shutdown/OOM errors are copied into
 * TopMemoryContext and returned via `out_rethrow_edata` (or thrown as
 * PgKernelErrorException when `out_rethrow_edata == nullptr`).
 */
bool RunPgProsupportInSandbox(
	uint32_t func_oid,
	const std::function<::FuncExpr *()> &build_fcall,
	::Node **out_simplified = nullptr,
	::ErrorData **out_rethrow_edata = nullptr);

inline bool
RunPgProsupportSimplifyInSandbox(
	uint32_t func_oid,
	const std::function<::FuncExpr *()> &build_fcall,
	::ErrorData **out_rethrow_edata = nullptr)
{
	return RunPgProsupportInSandbox(func_oid, build_fcall, nullptr, out_rethrow_edata);
}

bool VerifyBoundFuncProsupportSimplify(const yaap::BoundFunctionExpression &fn);

}  // namespace yaap::postgres
