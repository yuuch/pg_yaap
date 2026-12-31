#include "postgres/binding/pg_query_readonly.hpp"

extern "C" {
#include "catalog/pg_proc.h"
#include "nodes/nodeFuncs.h"
}

#include "postgres/compat/pg_compat.h"

namespace yaap::postgres::binder_detail {

namespace {

using FuncCheckFn = bool (*)(Oid func_oid);

bool
IsVolatileFuncOid(Oid func_oid)
{
	return OidIsValid(func_oid) && func_volatile(func_oid) == PROVOLATILE_VOLATILE;
}

bool
IsMutableFuncOid(Oid func_oid)
{
	return OidIsValid(func_oid) && func_volatile(func_oid) != PROVOLATILE_IMMUTABLE;
}

bool
CheckFunctionsInNodeReadOnly(const ::Node *node, FuncCheckFn checker)
{
	switch (nodeTag(node))
	{
		case T_Aggref:
			return checker(reinterpret_cast<const ::Aggref *>(node)->aggfnoid);
		case T_WindowFunc:
			return checker(reinterpret_cast<const ::WindowFunc *>(node)->winfnoid);
		case T_FuncExpr:
			return checker(reinterpret_cast<const ::FuncExpr *>(node)->funcid);
		case T_OpExpr:
		case T_DistinctExpr:
		case T_NullIfExpr:
			return checker(LookupOpFuncIdReadOnly(reinterpret_cast<const ::OpExpr *>(node)));
		case T_ScalarArrayOpExpr:
			return checker(LookupSaopFuncIdReadOnly(
				reinterpret_cast<const ::ScalarArrayOpExpr *>(node)));
		case T_CoerceViaIO:
		{
			const auto *expr = reinterpret_cast<const ::CoerceViaIO *>(node);
			Oid iofunc = InvalidOid;
			Oid typioparam = InvalidOid;
			bool typisvarlena = false;

			getTypeInputInfo(expr->resulttype, &iofunc, &typioparam);
			if (checker(iofunc))
				return true;
			getTypeOutputInfo(exprType(reinterpret_cast<const ::Node *>(expr->arg)),
							  &iofunc,
							  &typisvarlena);
			return checker(iofunc);
		}
		case T_RowCompareExpr:
		{
			const auto *rc = reinterpret_cast<const ::RowCompareExpr *>(node);
			const ListCell *lc = nullptr;
			foreach(lc, rc->opnos)
			{
				if (checker(get_opcode(lfirst_oid(lc))))
					return true;
			}
			return false;
		}
		default:
			return false;
	}
}

bool
XmlExprIsImmutableReadOnly(const ::XmlExpr *xexpr)
{
	switch (xexpr->op)
	{
		case IS_XMLCONCAT:
		case IS_XMLPARSE:
		case IS_XMLPI:
		case IS_XMLROOT:
		case IS_XMLSERIALIZE:
		case IS_DOCUMENT:
			return true;
		case IS_XMLELEMENT:
		case IS_XMLFOREST:
			return false;
	}
	return false;
}

bool
ExprContainsVolatileWalker(::Node *node, void *context)
{
	if (node == nullptr)
		return false;
	if (CheckFunctionsInNodeReadOnly(node, IsVolatileFuncOid))
		return true;
	if (IsA(node, NextValueExpr))
		return true;
	if (IsA(node, Query))
	{
		return PG_YAAP_QUERY_TREE_WALKER(
			reinterpret_cast<::Query *>(node), ExprContainsVolatileWalker, context, 0);
	}
	return PG_YAAP_EXPR_TREE_WALKER(node, ExprContainsVolatileWalker, context);
}

bool
ExprContainsMutableWalker(::Node *node, void *context)
{
	if (node == nullptr)
		return false;
	if (CheckFunctionsInNodeReadOnly(node, IsMutableFuncOid))
		return true;
	if (pg_yaap_compat_node_is_mutable_json(node))
		return true;
	if (IsA(node, SQLValueFunction) || IsA(node, NextValueExpr))
		return true;
	if (IsA(node, XmlExpr) && !XmlExprIsImmutableReadOnly(reinterpret_cast<const ::XmlExpr *>(node)))
		return true;
	if (IsA(node, Query))
	{
		return PG_YAAP_QUERY_TREE_WALKER(
			reinterpret_cast<::Query *>(node), ExprContainsMutableWalker, context, 0);
	}
	return PG_YAAP_EXPR_TREE_WALKER(node, ExprContainsMutableWalker, context);
}

}  // namespace

bool
PgExprContainsVolatileReadOnly(const ::Node *node)
{
	if (node == nullptr)
		return false;
	return ExprContainsVolatileWalker(const_cast<::Node *>(node), nullptr);
}

bool
PgExprContainsMutableReadOnly(const ::Node *node)
{
	if (node == nullptr)
		return false;
	return ExprContainsMutableWalker(const_cast<::Node *>(node), nullptr);
}

void
PgExtractQueryDependenciesReadOnly(const ::Query *parse,
								   ::List **dep_rels,
								   ::List **dep_invals,
								   bool *depends_on_role)
{
	if (dep_rels != nullptr)
		*dep_rels = NIL;
	if (dep_invals != nullptr)
		*dep_invals = NIL;
	if (depends_on_role != nullptr)
		*depends_on_role = false;
	if (parse == nullptr)
		return;

	ScopedScratchPgMemoryContext scratch("yaap_dep_extract");
	::Query *parse_copy = InvokePgKernelCall([parse]() {
		return static_cast<::Query *>(copyObjectImpl(parse));
	});
	InvokePgKernelCall([&]() {
		MemoryContextSwitchTo(scratch.parent());
		extract_query_dependencies(
			reinterpret_cast<::Node *>(parse_copy),
			dep_rels,
			dep_invals,
			depends_on_role);
	});
}

}  // namespace yaap::postgres::binder_detail
