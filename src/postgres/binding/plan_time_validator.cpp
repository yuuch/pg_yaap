extern "C" {
#include "postgres.h"
#include "nodes/nodeFuncs.h"
#include "nodes/parsenodes.h"
#include "nodes/plannodes.h"
#include "nodes/primnodes.h"
#include "optimizer/optimizer.h"
#include "utils/elog.h"
#include "utils/lsyscache.h"
#include "utils/memutils.h"
}

#include <cstring>
#include <unordered_set>

#include "postgres/compat/pg_cpp_guard.hpp"
#include "postgres/compat/pg_planner_sandbox.hpp"
#include "postgres/binding/plan_time_validator.h"

/*
 * pg_yaap_flatten_subquery_permissions
 *
 * PostgreSQL's planner copies the rangetable entries and RTEPermissionInfos of
 * every query level (derived tables, CTE bodies, set-operation arms, expanded
 * views, SubLink subqueries) into PlannedStmt->rtable / ->permInfos, and the
 * executor checks that flat list once in ExecutorStart.
 *
 * YAAP flattens all nested rangetable entries and permission infos uniformly
 * without emulating PostgreSQL version-specific IS_DUMMY_REL / subquery pull-up
 * heuristics that might skip checking privileges on syntactically referenced
 * relations. Top-level RTE indexes are preserved intact so every top-level
 * varno remains valid.
 */
typedef struct YaapPermissionFlattenContext
{
	List	  **rtable;				/* PlannedStmt->rtable being extended */
	List	  **permInfos;			/* PlannedStmt->permInfos being extended */
	List	   *current_rteperminfos;	/* rteperminfos of the active Query level */
	int			query_level;		/* 1 = top-level query */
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

		ctx->current_rteperminfos = query->rteperminfos;
		ctx->query_level++;
		stop = query_tree_walker(query,
								 pg_yaap_flatten_permissions_walker,
								 context,
								 QTW_EXAMINE_RTES_BEFORE);
		ctx->current_rteperminfos = saved_rteperminfos;
		ctx->query_level = saved_level;
		return stop;
	}
	if (IsA(node, RangeTblEntry))
	{
		RangeTblEntry *rte = (RangeTblEntry *) node;

		if (ctx->rtable != NULL &&
			ctx->permInfos != NULL &&
			ctx->query_level > 1 &&
			rte->perminfoindex > 0 &&
			rte->perminfoindex <= (Index) list_length(ctx->current_rteperminfos))
		{
			RTEPermissionInfo *perminfo = list_nth_node(RTEPermissionInfo,
														ctx->current_rteperminfos,
														rte->perminfoindex - 1);
			RangeTblEntry  *flat_rte = static_cast<RangeTblEntry *>(copyObjectImpl(rte));
			RTEPermissionInfo *flat_perminfo =
				static_cast<RTEPermissionInfo *>(copyObjectImpl(perminfo));

			/* Only ExecCheckPermissions reads these appended entries: strip
			 * heavy sub-structures just like PostgreSQL's flat rangetable. */
			flat_rte->subquery = NULL;
			flat_rte->joinaliasvars = NIL;
			flat_rte->joinleftcols = NIL;
			flat_rte->joinrightcols = NIL;
			flat_rte->join_using_alias = NULL;
			flat_rte->functions = NIL;
			flat_rte->tablefunc = NULL;
			flat_rte->values_lists = NIL;
			flat_rte->coltypes = NIL;
			flat_rte->coltypmods = NIL;
			flat_rte->colcollations = NIL;
			flat_rte->securityQuals = NIL;
			*ctx->rtable = lappend(*ctx->rtable, flat_rte);
			flat_rte->perminfoindex = list_length(*ctx->permInfos) + 1;
			*ctx->permInfos = lappend(*ctx->permInfos, flat_perminfo);
		}
		return false;
	}
	return expression_tree_walker(node, pg_yaap_flatten_permissions_walker, context);
}

/*
 * pg_yaap_verify_plan_time_const_eval
 *
 * When a query binds PostgreSQL HOST_ADAPTER functions, validate immutable
 * constant subexpressions via PostgreSQL's eval_const_expressions inside a
 * short-lived sandbox so plan-time constant evaluation errors (e.g. invalid
 * range bounds or type casts) delegate cleanly to PostgreSQL.
 */
typedef struct YaapConstEvalVerifyContext
{
	bool		eval_const_error;
	bool		capture_rethrow;
	ErrorData  *rethrow_edata;
} YaapConstEvalVerifyContext;

static void
pg_yaap_eval_const_jointree_quals(Node *jtnode)
{
	if (jtnode == NULL)
		return;
	if (IsA(jtnode, FromExpr))
	{
		FromExpr   *fe = (FromExpr *) jtnode;
		ListCell   *lc;

		if (fe->quals != NULL)
			fe->quals = eval_const_expressions(NULL, fe->quals);
		foreach(lc, fe->fromlist)
			pg_yaap_eval_const_jointree_quals((Node *) lfirst(lc));
	}
	else if (IsA(jtnode, JoinExpr))
	{
		JoinExpr   *je = (JoinExpr *) jtnode;

		if (je->quals != NULL)
			je->quals = eval_const_expressions(NULL, je->quals);
		pg_yaap_eval_const_jointree_quals(je->larg);
		pg_yaap_eval_const_jointree_quals(je->rarg);
	}
}

static bool
pg_yaap_verify_const_eval_walker(Node *node, void *context)
{
	YaapConstEvalVerifyContext *ctx = (YaapConstEvalVerifyContext *) context;

	if (node == NULL)
		return false;
	if (IsA(node, Query))
	{
		Query	   *query = (Query *) node;
		Query	   *qcopy = NULL;
		ErrorData  *rethrow_edata = NULL;
		MemoryContext volatile tmp_cxt = NULL;
		volatile bool stop = false;

		const bool ok = yaap::postgres::RunInPgPlannerSandbox(
			"yaap_plan_const_eval",
			[query, &qcopy](MemoryContext /*saved_mcxt*/) {
				qcopy = static_cast<Query *>(copyObjectImpl(query));
				qcopy->targetList = (List *) eval_const_expressions(NULL, (Node *) qcopy->targetList);
				if (qcopy->jointree != NULL)
					pg_yaap_eval_const_jointree_quals((Node *) qcopy->jointree);
				if (qcopy->havingQual != NULL)
					qcopy->havingQual = eval_const_expressions(NULL, qcopy->havingQual);
				if (qcopy->limitOffset != NULL)
					qcopy->limitOffset = eval_const_expressions(NULL, qcopy->limitOffset);
				if (qcopy->limitCount != NULL)
					qcopy->limitCount = eval_const_expressions(NULL, qcopy->limitCount);
			},
			&rethrow_edata,
			const_cast<MemoryContext *>(&tmp_cxt));

		if (!ok)
		{
			if (rethrow_edata != NULL)
			{
				if (!ctx->capture_rethrow)
					yaap::postgres::ReThrowTopMemoryErrorData(rethrow_edata);
				ctx->rethrow_edata = rethrow_edata;
			}
			ctx->eval_const_error = true;
			return true;
		}

		PG_TRY();
		{
			stop = query_tree_walker(qcopy, pg_yaap_verify_const_eval_walker, context, 0);
		}
		PG_CATCH();
		{
			if (tmp_cxt != NULL)
				MemoryContextDelete(tmp_cxt);
			PG_RE_THROW();
		}
		PG_END_TRY();
		if (tmp_cxt != NULL)
			MemoryContextDelete(tmp_cxt);
		return stop;
	}
	return expression_tree_walker(node, pg_yaap_verify_const_eval_walker, context);
}

extern "C" void
pg_yaap_flatten_subquery_permissions(Query *parse, PlannedStmt *result)
{
	YaapPermissionFlattenContext ctx;

	memset(&ctx, 0, sizeof(ctx));
	ctx.rtable = &result->rtable;
	ctx.permInfos = &result->permInfos;
	ctx.current_rteperminfos = NIL;
	pg_yaap_flatten_permissions_walker((Node *) parse, &ctx);
}

extern "C" bool
pg_yaap_verify_plan_time_const_eval(Query *parse, ErrorData **out_rethrow_edata)
{
	YaapConstEvalVerifyContext ctx;

	if (out_rethrow_edata != NULL)
		*out_rethrow_edata = NULL;
	if (parse == NULL)
		return true;
	memset(&ctx, 0, sizeof(ctx));
	ctx.capture_rethrow = (out_rethrow_edata != NULL);
	(void) pg_yaap_verify_const_eval_walker((Node *) parse, &ctx);
	if (ctx.rethrow_edata != NULL && out_rethrow_edata != NULL)
		*out_rethrow_edata = ctx.rethrow_edata;
	return !ctx.eval_const_error;
}

namespace yaap::postgres {

namespace {

struct ParseFuncAclCollectContext {
	std::vector<uint32_t> *out_oids = nullptr;
	std::unordered_set<uint32_t> *seen = nullptr;
};

inline void
RecordParseFuncOid(ParseFuncAclCollectContext *ctx, Oid oid)
{
	if (!OidIsValid(oid))
		return;
	const uint32_t u = static_cast<uint32_t>(oid);
	if (ctx->seen->insert(u).second)
		ctx->out_oids->push_back(u);
}

inline Oid
ResolveOpFuncOidReadOnly(Oid opno, Oid opfuncid)
{
	if (OidIsValid(opfuncid))
		return opfuncid;
	return OidIsValid(opno) ? get_opcode(opno) : InvalidOid;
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
			return query_tree_walker(reinterpret_cast<Query *>(node),
									 CollectParseFuncAclsWalker,
									 context,
									 0);
		case T_FuncExpr:
			RecordParseFuncOid(ctx, reinterpret_cast<const FuncExpr *>(node)->funcid);
			break;
		case T_OpExpr: {
			const auto *oe = reinterpret_cast<const OpExpr *>(node);
			RecordParseFuncOid(ctx, ResolveOpFuncOidReadOnly(oe->opno, oe->opfuncid));
			break;
		}
		case T_DistinctExpr: {
			const auto *de = reinterpret_cast<const DistinctExpr *>(node);
			RecordParseFuncOid(ctx, ResolveOpFuncOidReadOnly(de->opno, de->opfuncid));
			break;
		}
		case T_NullIfExpr: {
			const auto *ne = reinterpret_cast<const NullIfExpr *>(node);
			RecordParseFuncOid(ctx, ResolveOpFuncOidReadOnly(ne->opno, ne->opfuncid));
			break;
		}
		case T_ScalarArrayOpExpr: {
			const auto *sa = reinterpret_cast<const ScalarArrayOpExpr *>(node);
			RecordParseFuncOid(ctx, ResolveOpFuncOidReadOnly(sa->opno, sa->opfuncid));
			break;
		}
		case T_Aggref:
			RecordParseFuncOid(ctx, reinterpret_cast<const Aggref *>(node)->aggfnoid);
			break;
		case T_WindowFunc:
			RecordParseFuncOid(ctx, reinterpret_cast<const WindowFunc *>(node)->winfnoid);
			break;
		case T_RowCompareExpr: {
			const auto *rc = reinterpret_cast<const RowCompareExpr *>(node);
			ListCell *lc = nullptr;
			foreach(lc, rc->opnos)
				RecordParseFuncOid(ctx, get_opcode(lfirst_oid(lc)));
			break;
		}
		default:
			break;
	}
	return expression_tree_walker(node, CollectParseFuncAclsWalker, context);
}

}  // namespace

void
CollectParseFuncAcls(const Query *parse, std::vector<uint32_t> &out_func_oids)
{
	if (parse == nullptr)
		return;
	std::unordered_set<uint32_t> seen(out_func_oids.begin(), out_func_oids.end());
	ParseFuncAclCollectContext ctx{&out_func_oids, &seen};
	InvokePgKernelCall([parse, &ctx]() {
		(void) CollectParseFuncAclsWalker(
			reinterpret_cast<Node *>(const_cast<Query *>(parse)), &ctx);
	});
}

}  // namespace yaap::postgres
