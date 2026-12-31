extern "C" {
#include "postgres.h"
#include "nodes/nodeFuncs.h"
#include "nodes/parsenodes.h"
#include "nodes/plannodes.h"
#include "nodes/primnodes.h"
#include "utils/lsyscache.h"
}

#include <unordered_set>

#include "postgres/compat/pg_compat.h"
#include "postgres/compat/pg_cpp_guard.hpp"
#include "postgres/binding/plan_time_validator.h"

/*
 * Flatten nested rangetable entries and RTEPermissionInfos uniformly across
 * derived tables, CTEs, set-operation arms, views, and SubLinks so
 * ExecCheckPermissions enforces table ACLs without PG planner pull-up skips.
 */
typedef struct YaapPermissionFlattenContext
{
	List	  **rtable;
	List	  **permInfos;
	List	   *current_rteperminfos;
	int			query_level;
} YaapPermissionFlattenContext;

static bool
pg_yaap_flatten_permissions_walker(Node *node, void *context)
{
	YaapPermissionFlattenContext *ctx = (YaapPermissionFlattenContext *) context;

	if (node == NULL)
		return false;
	if (IsA(node, Query))
	{
		Query	   *query = (Query *) node;
		List	   *saved_rteperminfos = ctx->current_rteperminfos;
		int			saved_level = ctx->query_level;
		bool		stop = false;

		ctx->current_rteperminfos = pg_yaap_compat_query_rteperminfos(query);
		ctx->query_level++;
		stop = PG_YAAP_QUERY_TREE_WALKER(query, pg_yaap_flatten_permissions_walker,
										 context, QTW_EXAMINE_RTES_BEFORE);
		ctx->current_rteperminfos = saved_rteperminfos;
		ctx->query_level = saved_level;
		return stop;
	}
	if (IsA(node, RangeTblEntry))
	{
		RangeTblEntry *rte = (RangeTblEntry *) node;

		if (ctx->query_level > 1)
			pg_yaap_compat_append_flat_rte_perm(ctx->rtable,
												ctx->permInfos,
												ctx->current_rteperminfos,
												rte);
		return false;
	}
	return PG_YAAP_EXPR_TREE_WALKER(node, pg_yaap_flatten_permissions_walker, context);
}

extern "C" void
pg_yaap_flatten_subquery_permissions(const Query *parse, PlannedStmt *result)
{
	YaapPermissionFlattenContext ctx{};
	ctx.rtable = &result->rtable;
	ctx.permInfos = pg_yaap_compat_plannedstmt_perminfos_ptr(result);
	ctx.current_rteperminfos = NIL;
	pg_yaap_flatten_permissions_walker(const_cast<Node *>(reinterpret_cast<const Node *>(parse)), &ctx);
}

namespace yaap::postgres {

namespace {

struct ParseFuncAclCollectContext {
	std::vector<uint32_t> *out_oids = nullptr;
	std::unordered_set<uint32_t> *seen = nullptr;
	std::exception_ptr cpp_exc;
};

inline bool
RecordParseFuncOid(ParseFuncAclCollectContext *ctx, Oid oid) noexcept
{
	if (!OidIsValid(oid))
		return false;
	try
	{
		const uint32_t u = static_cast<uint32_t>(oid);
		if (ctx->seen->insert(u).second)
			ctx->out_oids->push_back(u);
		return false;
	}
	catch (...)
	{
		ctx->cpp_exc = std::current_exception();
		return true;
	}
}

inline Oid
ResolveOpFuncOidReadOnly(Oid opno, Oid opfuncid)
{
	return OidIsValid(opfuncid) ? opfuncid : (OidIsValid(opno) ? get_opcode(opno) : InvalidOid);
}

bool
CollectParseFuncAclsWalker(Node *node, void *context)
{
	if (node == nullptr)
		return false;
	auto *ctx = static_cast<ParseFuncAclCollectContext *>(context);
	switch (nodeTag(node))
	{
		case T_Query:
			return PG_YAAP_QUERY_TREE_WALKER(reinterpret_cast<Query *>(node), CollectParseFuncAclsWalker, context, 0);
		case T_FuncExpr:
			if (RecordParseFuncOid(ctx, reinterpret_cast<const FuncExpr *>(node)->funcid)) return true;
			break;
		case T_OpExpr:
			if (RecordParseFuncOid(ctx, ResolveOpFuncOidReadOnly(reinterpret_cast<const OpExpr *>(node)->opno, reinterpret_cast<const OpExpr *>(node)->opfuncid))) return true;
			break;
		case T_DistinctExpr:
			if (RecordParseFuncOid(ctx, ResolveOpFuncOidReadOnly(reinterpret_cast<const DistinctExpr *>(node)->opno, reinterpret_cast<const DistinctExpr *>(node)->opfuncid))) return true;
			break;
		case T_NullIfExpr:
			if (RecordParseFuncOid(ctx, ResolveOpFuncOidReadOnly(reinterpret_cast<const NullIfExpr *>(node)->opno, reinterpret_cast<const NullIfExpr *>(node)->opfuncid))) return true;
			break;
		case T_ScalarArrayOpExpr:
			if (RecordParseFuncOid(ctx, ResolveOpFuncOidReadOnly(reinterpret_cast<const ScalarArrayOpExpr *>(node)->opno, reinterpret_cast<const ScalarArrayOpExpr *>(node)->opfuncid))) return true;
			break;
		case T_Aggref:
			if (RecordParseFuncOid(ctx, reinterpret_cast<const Aggref *>(node)->aggfnoid)) return true;
			break;
		case T_WindowFunc:
			if (RecordParseFuncOid(ctx, reinterpret_cast<const WindowFunc *>(node)->winfnoid)) return true;
			break;
		case T_RowCompareExpr: {
			ListCell *lc = nullptr;
			foreach(lc, reinterpret_cast<const RowCompareExpr *>(node)->opnos)
				if (RecordParseFuncOid(ctx, get_opcode(lfirst_oid(lc)))) return true;
			break;
		}
		default:
			break;
	}
	return PG_YAAP_EXPR_TREE_WALKER(node, CollectParseFuncAclsWalker, context);
}

}  // namespace

void
CollectNodeFuncAcls(const Node *node, std::vector<uint32_t> &out_func_oids)
{
	if (node == nullptr)
		return;
	std::unordered_set<uint32_t> seen(out_func_oids.begin(), out_func_oids.end());
	ParseFuncAclCollectContext ctx{&out_func_oids, &seen, nullptr};
	InvokePgKernelCall([node, &ctx]() { (void) CollectParseFuncAclsWalker(const_cast<Node *>(node), &ctx); });
	if (ctx.cpp_exc)
		std::rethrow_exception(ctx.cpp_exc);
}

void
CollectParseFuncAcls(const Query *parse, std::vector<uint32_t> &out_func_oids)
{
	CollectNodeFuncAcls(reinterpret_cast<const Node *>(parse), out_func_oids);
}

}  // namespace yaap::postgres
