#pragma once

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
	~ScopedCopiedDatum()
	{
		if (need_free && DatumGetPointer(d) != nullptr)
			InvokePgKernelCall([ptr = DatumGetPointer(d)]() { pfree(ptr); });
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

::Node *FoldAndVerifyConstNodeBottomUp(
	const ::Node *n,
	bool allow_scale_round,
	bool allow_builtin_stable,
	bool &fits_128);

bool ContainsPgSubLinkOnlyWalker(::Node *node, void *context);

FoldedPgConstCopy FoldAndCopyConstNodeInPgTry(
	::Node *pg_expr,
	bool allow_scale_round,
	bool allow_builtin_stable);

bool IsPgNodeGuaranteedPlanTimeNullRaw(const ::Node *n, int depth = 0);

bool PgArgListHasVolatile(const ::List *args);

bool TryEvalStaticPgBoolWhen(const ::Node *n, bool &out_truth);

bool TryEvalStaticBool3Val(
	const yaap::Expression *cond,
	bool &out_is_null,
	bool &out_val) noexcept;

bool TryEvalStaticBoolWhen(const yaap::Expression *cond, bool &out_truth) noexcept;

bool TryFoldDateIntervalConst(
	const char *date_str,
	const char *interval_str,
	bool is_add,
	Oid &out_type_oid,
	Datum &out_datum);

bool TryFoldDateIntConst(
	const char *date_str,
	int64_t days_in,
	bool is_add,
	Datum &out_datum);

}  // namespace yaap::postgres::binder_detail
