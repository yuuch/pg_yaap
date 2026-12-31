#pragma once

#include "optimizer/analysis/expression_properties.hpp"
#include "postgres/binding/query_binder_internal.hpp"

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace yaap::postgres::binder_detail {

inline Oid
SafeExprType(const ::Node *expr)
{
	return InvokePgKernelCall([expr]() { return exprType(expr); });
}

inline int32
SafeExprTypmod(const ::Node *expr)
{
	return InvokePgKernelCall([expr]() { return exprTypmod(expr); });
}

inline Oid
SafeExprCollation(const ::Node *expr)
{
	return InvokePgKernelCall([expr]() { return exprCollation(expr); });
}

inline Oid
LookupOpFuncIdReadOnly(const ::OpExpr *op)
{
	if (op == nullptr)
		return InvalidOid;
	if (OidIsValid(op->opfuncid))
		return op->opfuncid;
	return OidIsValid(op->opno) ? get_opcode(op->opno) : InvalidOid;
}

inline ::Node *
PgEvalConstExprReadOnly(const ::Node *expr)
{
	if (expr == nullptr)
		return nullptr;
	/* PG's eval_const_expressions scribbles opfuncid in-place; always copy first. */
	return eval_const_expressions(nullptr, static_cast<::Node *>(copyObjectImpl(expr)));
}

inline std::string
LookupOpNameStr(Oid opno)
{
	ScopedPallocPtr<char> nm(InvokePgKernelCall([&]() { return get_opname(opno); }));
	if (!nm)
		return "";
	return std::string(nm.get());
}

inline bool
IsPlanTimeNullBoundExpr(const yaap::Expression *e) noexcept
{
	while (e != nullptr && e->type == yaap::ExpressionType::BOUND_CAST)
	{
		const auto *cast = static_cast<const yaap::BoundCastExpression *>(e);
		if (cast->try_cast)
			return false;
		e = cast->child.get();
	}
	if (e == nullptr || e->type != yaap::ExpressionType::BOUND_CONSTANT)
		return false;
	const auto *c = static_cast<const yaap::BoundConstantExpression *>(e);
	return c->IsNull();
}

struct ScopedCopiedDatum {
	Datum d = static_cast<Datum>(0);
	bool need_free = false;
	~ScopedCopiedDatum() noexcept
	{
		if (need_free && DatumGetPointer(d) != nullptr)
			InvokePgCleanupNoThrow([ptr = DatumGetPointer(d)]() { pfree(ptr); });
	}
};

struct FoldedPgConstCopy {
	bool eval_ok = false;
	bool fits_128 = true;
	bool got_const = false;
	Oid type = InvalidOid;
	int32 typmod = -1;
	Oid coll = InvalidOid;
	Datum datum = static_cast<Datum>(0);
	bool isnull = false;
	bool byval = true;
};

bool PgNumericDatumFits128Bit(Datum raw_datum, bool allow_bounded_scale_round = false);

bool PgNodeIsImmutableConstTree(
	const ::Node *n,
	bool allow_builtin_stable = true,
	int depth = 0,
	int *node_budget = nullptr);

bool PgArgListIsAllConsts(
	const ::List *args,
	bool allow_builtin_stable = true,
	int max_nodes = std::numeric_limits<int>::max());

void CollectImmutableConstTreeExprNodes(
	const ::Node *n,
	std::vector<const ::Node *> &out,
	int depth = 0);

bool ContainsPgSubLinkOnlyWalker(::Node *node, void *context);

FoldedPgConstCopy FoldAndCopyConstNodeInPgTry(
	::Node *pg_expr,
	bool allow_scale_round,
	bool allow_builtin_stable,
	bool check_numeric_128 = true);

bool IsPgNodeGuaranteedPlanTimeNullRaw(const ::Node *n, int depth = 0);

bool PgArgListHasVolatile(const ::List *args);

bool TryEvalStaticPgBool3Val(
	const ::Node *n,
	bool &out_isnull,
	bool &out_truth,
	const ::Node *case_arg = nullptr);

bool TryEvalStaticPgBoolWhen(
	const ::Node *n,
	bool &out_truth,
	const ::Node *case_arg = nullptr);

bool TryEvalStaticPgNonNullConst(const ::Node *n);

bool WalkPgLiveExprChildren(
	::Node *node,
	bool (*walker)(::Node *, void *),
	void *context,
	std::exception_ptr &cpp_exc);

using yaap::TryEvalStaticBool3Val;
using yaap::TryEvalStaticBoolWhen;

}  // namespace yaap::postgres::binder_detail
