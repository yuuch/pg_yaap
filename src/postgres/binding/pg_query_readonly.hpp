#pragma once

extern "C" {
#include "postgres.h"
#include "nodes/nodes.h"
#include "nodes/parsenodes.h"
#include "nodes/pg_list.h"
#include "nodes/primnodes.h"
#include "optimizer/optimizer.h"
#include "utils/lsyscache.h"
#include "utils/memutils.h"
}

#include "postgres/compat/pg_cpp_guard.hpp"

namespace yaap::postgres::binder_detail {

/*
 * Strictly read-only helpers for inspecting PostgreSQL parse/expression trees
 * without mutating the incoming Query* (never invoking PG helpers that scribble
 * opfuncid in-place on live parse nodes).
 */

inline Oid
LookupOpFuncIdReadOnly(const ::OpExpr *op)
{
	if (op == nullptr)
		return InvalidOid;
	if (OidIsValid(op->opfuncid))
		return op->opfuncid;
	return OidIsValid(op->opno) ? get_opcode(op->opno) : InvalidOid;
}

inline Oid
LookupSaopFuncIdReadOnly(const ::ScalarArrayOpExpr *saop)
{
	if (saop == nullptr)
		return InvalidOid;
	if (OidIsValid(saop->opfuncid))
		return saop->opfuncid;
	return OidIsValid(saop->opno) ? get_opcode(saop->opno) : InvalidOid;
}

inline ::Node *
PgEvalConstExprReadOnly(const ::Node *expr)
{
	if (expr == nullptr)
		return nullptr;
	/* PG's eval_const_expressions scribbles opfuncid in-place; always copy first. */
	return eval_const_expressions(nullptr, static_cast<::Node *>(copyObjectImpl(expr)));
}

/*
 * Pure PG-frame read-only volatility/mutability walkers that never scribble
 * opfuncid onto live parse nodes. Safe inside InvokePgKernelCall() / PG_TRY().
 */
bool PgExprContainsVolatileReadOnly(const ::Node *node);
bool PgExprContainsMutableReadOnly(const ::Node *node);

/*
 * Short-lived child MemoryContext for temporary copied PG AST evaluations
 * (e.g. TABLESAMPLE args, window frame offsets, dependency extraction).
 */
class ScopedScratchPgMemoryContext {
public:
	explicit ScopedScratchPgMemoryContext(const char *name)
		: old_mcxt_(CurrentMemoryContext)
	{
		scratch_mcxt_ = InvokePgKernelCall([&]() {
			MemoryContext ctx = AllocSetContextCreateInternal(
				old_mcxt_, name, ALLOCSET_SMALL_SIZES);
			MemoryContextSwitchTo(ctx);
			return ctx;
		});
	}

	~ScopedScratchPgMemoryContext() noexcept
	{
		if (scratch_mcxt_ != nullptr)
		{
			MemoryContext old_ctx = old_mcxt_;
			MemoryContext scratch = scratch_mcxt_;
			InvokePgCleanupNoThrow([old_ctx, scratch]() {
				MemoryContextSwitchTo(old_ctx);
				MemoryContextDelete(scratch);
			});
		}
	}

	ScopedScratchPgMemoryContext(const ScopedScratchPgMemoryContext &) = delete;
	ScopedScratchPgMemoryContext &operator=(const ScopedScratchPgMemoryContext &) = delete;

	MemoryContext parent() const noexcept { return old_mcxt_; }
	MemoryContext scratch() const noexcept { return scratch_mcxt_; }

private:
	MemoryContext old_mcxt_ = nullptr;
	MemoryContext scratch_mcxt_ = nullptr;
};

/*
 * Read-only query dependency extractor: deep-copies `parse` into a scratch
 * MemoryContext before calling PG's fix_expr_common so live `parse` opfuncid
 * fields are never mutated, while allocating output lists in the caller's
 * CurrentMemoryContext.
 */
void PgExtractQueryDependenciesReadOnly(
	const ::Query *parse,
	::List **dep_rels,
	::List **dep_invals,
	bool *depends_on_role);

}  // namespace yaap::postgres::binder_detail
