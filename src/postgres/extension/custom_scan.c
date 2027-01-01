#include "postgres.h"

#include "commands/explain.h"
#include "postgres/compat/pg_explain_compat.h"
#include "executor/executor.h"
#include "executor/instrument.h"
#include "executor/tstoreReceiver.h"
#include "jit/jit.h"
#include "lib/stringinfo.h"
#include "miscadmin.h"
#include "nodes/extensible.h"
#include "nodes/makefuncs.h"
#include "nodes/nodeFuncs.h"
#include "nodes/primnodes.h"
#include "nodes/readfuncs.h"
#include "utils/memutils.h"
#include "utils/tuplestore.h"

#include <stdlib.h>
#include <string.h>

#include "postgres/binding/plan_time_validator.h"
#include "postgres/compat/pg_compat.h"
#include "postgres/compat/pg_yaap_guc.h"
#include "custom_scan.h"
#include "execute.h"
#include "optimizer_registry.h"

typedef struct YaapPlanTagNode
{
	ExtensibleNode	ext;
	uint64			plan_id;
} YaapPlanTagNode;

static void
yaap_plan_tag_copy(ExtensibleNode *newnode, const ExtensibleNode *oldnode)
{
	YaapPlanTagNode *dst = (YaapPlanTagNode *) newnode;
	const YaapPlanTagNode *src = (const YaapPlanTagNode *) oldnode;

	dst->plan_id = src->plan_id;
	pg_yaap_retain_optimizer_plan_id(dst->plan_id, CurrentMemoryContext);
}

static bool
yaap_plan_tag_equal(const ExtensibleNode *a, const ExtensibleNode *b)
{
	const YaapPlanTagNode *na = (const YaapPlanTagNode *) a;
	const YaapPlanTagNode *nb = (const YaapPlanTagNode *) b;

	return na->plan_id == nb->plan_id;
}

static void
yaap_plan_tag_out(StringInfo str, const ExtensibleNode *node)
{
	const YaapPlanTagNode *n = (const YaapPlanTagNode *) node;

	appendStringInfo(str, " :plan_id " UINT64_FORMAT, n->plan_id);
}

static void
yaap_plan_tag_read(ExtensibleNode *node)
{
	YaapPlanTagNode *n = (YaapPlanTagNode *) node;
	const char *token;
	int			length;

	token = pg_strtok(&length);
	if (token != NULL && length == 8 && strncmp(token, ":plan_id", 8) == 0)
	{
		token = pg_strtok(&length);
		if (token != NULL && length > 0)
		{
			char	buf[32];
			int		copy_len = length < (int) sizeof(buf) - 1 ? length : (int) sizeof(buf) - 1;

			memcpy(buf, token, copy_len);
			buf[copy_len] = '\0';
			n->plan_id = (uint64) strtoull(buf, NULL, 10);
			if (pg_yaap_has_optimizer_plan_id(n->plan_id))
				pg_yaap_retain_optimizer_plan_id(n->plan_id, CurrentMemoryContext);
			return;
		}
	}
	n->plan_id = 0;
}

static const ExtensibleNodeMethods yaap_plan_tag_methods = {
	.extnodename = "YaapPlanTag",
	.node_size = sizeof(YaapPlanTagNode),
	.nodeCopy = yaap_plan_tag_copy,
	.nodeEqual = yaap_plan_tag_equal,
	.nodeOut = yaap_plan_tag_out,
	.nodeRead = yaap_plan_tag_read,
};

typedef struct YaapScanState
{
	CustomScanState css;
	Tuplestorestate *store;
	TupleTableSlot *slot;
	char *explain_analyze_stats;
	QueryDesc *active_query_desc;
	PgYaapQueryState *active_yaap_state;
	bool allow_standard_exec;
	bool stream_direct;
	bool store_materialized;
} YaapScanState;

typedef struct YaapCountingReceiver
{
	DestReceiver receiver;
	DestReceiver *target;
	uint64 rows;
} YaapCountingReceiver;

static bool
yaap_receive_slot(TupleTableSlot *slot, DestReceiver *dest)
{
	YaapCountingReceiver *receiver = (YaapCountingReceiver *) dest;
	bool accepted = receiver->target->receiveSlot(slot, receiver->target);
	if (accepted)
		receiver->rows++;
	return accepted;
}

static void
yaap_receiver_start(DestReceiver *dest, int operation, TupleDesc tupdesc)
{
	YaapCountingReceiver *receiver = (YaapCountingReceiver *) dest;
	receiver->target->rStartup(receiver->target, operation, tupdesc);
}

static void
yaap_receiver_shutdown(DestReceiver *dest)
{
	YaapCountingReceiver *receiver = (YaapCountingReceiver *) dest;
	receiver->target->rShutdown(receiver->target);
}

static void
yaap_noop_receiver_start(DestReceiver *dest, int operation, TupleDesc tupdesc)
{
	(void) dest;
	(void) operation;
	(void) tupdesc;
}

static void
yaap_noop_receiver_shutdown(DestReceiver *dest)
{
	(void) dest;
}

static const CustomExecMethods yaap_plan_exec_methods;

static Node *
yaap_create_custom_scan_state(CustomScan *cscan)
{
	YaapScanState *state = (YaapScanState *) newNode(sizeof(YaapScanState), T_CustomScanState);

	(void) cscan;
	state->css.methods = &yaap_plan_exec_methods;
	return (Node *) state;
}

static const CustomScanMethods yaap_plan_scan_methods = {
	.CustomName = "YaapPlan",
	.CreateCustomScanState = yaap_create_custom_scan_state,
};

static void
yaap_materialize_query_to_tuplestore(YaapScanState *scan,
									 QueryDesc *queryDesc,
									 PgYaapQueryState *state,
									 ScanDirection direction)
{
	MemoryContext oldcontext = MemoryContextSwitchTo(queryDesc->estate->es_query_cxt);
	DestReceiver *saved_dest = queryDesc->dest;
	DestReceiver *store_receiver;

	if (scan->store == NULL)
		scan->store = tuplestore_begin_heap(false, false, work_mem);
	store_receiver = CreateTuplestoreDestReceiver();
	SetTuplestoreDestReceiverParams(store_receiver,
									scan->store,
									queryDesc->estate->es_query_cxt,
									false,
									NULL,
									NULL);
	queryDesc->dest = store_receiver;
	PG_TRY();
	{
		const char *stats;

		if (!pg_yaap_execute_query(queryDesc, state, direction, 0))
			ereport(ERROR, (errmsg("pg_yaap: pipeline execution failed")));
		stats = pg_yaap_get_explain_stats(state);
		if (stats != NULL && scan->explain_analyze_stats == NULL)
			scan->explain_analyze_stats =
				MemoryContextStrdup(queryDesc->estate->es_query_cxt, stats);
		scan->store_materialized = true;
		/* Release DSM/DSA shared memory immediately once tuples are buffered
		 * in scan->store so incremental portals do not pin DSM across fetches. */
		pg_yaap_delete_plan(state);
		CHECK_FOR_INTERRUPTS();
	}
	PG_CATCH();
	{
		queryDesc->dest = saved_dest;
		store_receiver->rDestroy(store_receiver);
		MemoryContextSwitchTo(oldcontext);
		PG_RE_THROW();
	}
	PG_END_TRY();
	queryDesc->dest = saved_dest;
	store_receiver->rDestroy(store_receiver);
	MemoryContextSwitchTo(oldcontext);
}

static void
yaap_plan_begin_custom_scan(CustomScanState *node, EState *estate, int eflags)
{
	(void) node;
	(void) estate;
	(void) eflags;
}

static TupleTableSlot *
yaap_plan_exec_custom_scan(CustomScanState *node)
{
	YaapScanState *scan = (YaapScanState *) node;
	QueryDesc  *queryDesc;
	PgYaapQueryState *state;

	if (scan == NULL || !scan->allow_standard_exec ||
		scan->active_query_desc == NULL || scan->active_yaap_state == NULL)
	{
		ereport(ERROR, (errmsg("pg_yaap: optimizer plan reached standard executor without YAAP hook")));
		return NULL;
	}

	queryDesc = scan->active_query_desc;
	state = scan->active_yaap_state;

	if (scan->stream_direct && scan->store == NULL)
	{
		DestReceiver *saved_dest = queryDesc->dest;
		YaapCountingReceiver receiver = {{0}, saved_dest, 0};

		if (scan->store_materialized)
			return NULL;
		/* standard_ExecutorRun already called saved_dest->rStartup and will
		 * call saved_dest->rShutdown after ExecutePlan returns; suppress
		 * duplicate startup/shutdown inside YAAP's OutputSink while streaming
		 * directly without buffering the entire result in a tuplestore. */
		receiver.receiver.receiveSlot = yaap_receive_slot;
		receiver.receiver.rStartup = yaap_noop_receiver_start;
		receiver.receiver.rShutdown = yaap_noop_receiver_shutdown;
		receiver.receiver.mydest = saved_dest->mydest;
		queryDesc->dest = &receiver.receiver;
		PG_TRY();
		{
			const char *stats;

			if (!pg_yaap_execute_query(queryDesc, state, ForwardScanDirection, 0))
				ereport(ERROR, (errmsg("pg_yaap: pipeline execution failed")));
			stats = pg_yaap_get_explain_stats(state);
			if (stats != NULL && scan->explain_analyze_stats == NULL)
				scan->explain_analyze_stats =
					MemoryContextStrdup(queryDesc->estate->es_query_cxt, stats);
			scan->store_materialized = true;
			/* Release DSM/DSA shared memory immediately once streaming completes
			 * so open cursors do not pin DSM across subsequent fetches. */
			pg_yaap_delete_plan(state);
			CHECK_FOR_INTERRUPTS();
		}
		PG_CATCH();
		{
			queryDesc->dest = saved_dest;
			PG_RE_THROW();
		}
		PG_END_TRY();
		queryDesc->dest = saved_dest;
		queryDesc->estate->es_processed += receiver.rows;
		if (node->ss.ps.instrument != NULL)
			node->ss.ps.instrument->tuplecount += (double) receiver.rows;
		return NULL;
	}

	if (!scan->store_materialized)
		yaap_materialize_query_to_tuplestore(scan, queryDesc, state, ForwardScanDirection);

	if (scan->slot == NULL)
	{
		MemoryContext oldcontext = MemoryContextSwitchTo(queryDesc->estate->es_query_cxt);

		scan->slot = MakeSingleTupleTableSlot(queryDesc->tupDesc, &TTSOpsMinimalTuple);
		MemoryContextSwitchTo(oldcontext);
	}

	CHECK_FOR_INTERRUPTS();
	ExecClearTuple(scan->slot);
	if (scan->store != NULL &&
		tuplestore_gettupleslot(scan->store, true, false, scan->slot))
		return scan->slot;

	return NULL;
}

static void
yaap_plan_end_custom_scan(CustomScanState *node)
{
	YaapScanState *scan = (YaapScanState *) node;

	if (scan->slot != NULL)
		ExecDropSingleTupleTableSlot(scan->slot);
	if (scan->store != NULL)
		tuplestore_end(scan->store);
	if (scan->explain_analyze_stats != NULL)
	{
		pfree(scan->explain_analyze_stats);
		scan->explain_analyze_stats = NULL;
	}
}

static void
yaap_plan_rescan_custom_scan(CustomScanState *node)
{
	(void) node;
	ereport(ERROR,
			(errmsg("pg_yaap: optimizer plan reached standard executor without YAAP hook")));
}

void
pg_yaap_explain_optimizer_properties(uint64 plan_id, ExplainState *es)
{
	ExplainPropertyText("Planner", "YAAP optimizer", es);
	pg_yaap_explain_jit_properties(es);
	if (plan_id != 0)
	{
		char *plan_text = pg_yaap_describe_optimizer_plan(plan_id);

		ExplainPropertyText("YAAP Physical Plan",
							plan_text != NULL ? plan_text : "<null>",
							es);
		if (plan_text != NULL)
			pfree(plan_text);
	}
}

static void
yaap_plan_explain_custom_scan(CustomScanState *node, List *ancestors, ExplainState *es)
{
	CustomScan *cscan;
	ExtensibleNode *ext;
	uint64		plan_id = 0;

	(void) ancestors;
	if (node == NULL || es == NULL || node->ss.ps.plan == NULL ||
		!IsA(node->ss.ps.plan, CustomScan))
		return;

	cscan = (CustomScan *) node->ss.ps.plan;
	if (list_length(cscan->custom_private) == 1)
	{
		ext = (ExtensibleNode *) linitial(cscan->custom_private);
		if (ext != NULL && IsA(ext, ExtensibleNode) &&
			ext->extnodename != NULL &&
			strcmp(ext->extnodename, "YaapPlanTag") == 0)
		{
			plan_id = ((const YaapPlanTagNode *) ext)->plan_id;
		}
	}

	pg_yaap_explain_optimizer_properties(plan_id, es);
	if (es->analyze && ((YaapScanState *) node)->explain_analyze_stats != NULL)
		ExplainPropertyText("YAAP Execution Stats",
							((YaapScanState *) node)->explain_analyze_stats,
							es);
}

static const CustomExecMethods yaap_plan_exec_methods = {
	.CustomName = "YaapPlan",
	.BeginCustomScan = yaap_plan_begin_custom_scan,
	.ExecCustomScan = yaap_plan_exec_custom_scan,
	.EndCustomScan = yaap_plan_end_custom_scan,
	.ReScanCustomScan = yaap_plan_rescan_custom_scan,
	.ExplainCustomScan = yaap_plan_explain_custom_scan,
};

void
pg_yaap_register_custom_scan_nodes(void)
{
	if (GetExtensibleNodeMethods("YaapPlanTag", true) == NULL)
		RegisterExtensibleNodeMethods(&yaap_plan_tag_methods);
	if (GetCustomScanMethods("YaapPlan", true) == NULL)
		RegisterCustomScanMethods(&yaap_plan_scan_methods);
}

uint64
pg_yaap_extract_plan_id(const PlannedStmt *stmt)
{
	CustomScan *cscan;
	ExtensibleNode *ext;

	if (stmt == NULL || stmt->planTree == NULL || !IsA(stmt->planTree, CustomScan))
		return 0;
	cscan = (CustomScan *) stmt->planTree;
	if (cscan->methods != &yaap_plan_scan_methods ||
		list_length(cscan->custom_private) != 1)
		return 0;
	ext = (ExtensibleNode *) linitial(cscan->custom_private);
	if (ext == NULL || !IsA(ext, ExtensibleNode) ||
		ext->extnodename == NULL ||
		strcmp(ext->extnodename, "YaapPlanTag") != 0)
		return 0;
	return ((const YaapPlanTagNode *) ext)->plan_id;
}

const char *
pg_yaap_plan_node_name(Plan *plan)
{
	if (plan == NULL)
		return "NULL";
	if (IsA(plan, Gather))
		return "Gather";
	if (IsA(plan, GatherMerge))
		return "GatherMerge";
	if (IsA(plan, Agg))
		return "Agg";
	if (IsA(plan, Sort))
		return "Sort";
	if (IsA(plan, Limit))
		return "Limit";
	if (IsA(plan, SeqScan))
		return "SeqScan";
	if (IsA(plan, HashJoin))
		return "HashJoin";
	if (IsA(plan, MergeJoin))
		return "MergeJoin";
	if (IsA(plan, NestLoop))
		return "NestLoop";
	if (IsA(plan, SubqueryScan))
		return "SubqueryScan";
	if (IsA(plan, Material))
		return "Material";
	if (IsA(plan, Hash))
		return "Hash";
	if (IsA(plan, CustomScan))
		return "CustomScan";
	return "Other";
}

PlannedStmt *
pg_yaap_build_plannedstmt(const Query *parse, uint64 plan_id)
{
	PlannedStmt *result = makeNode(PlannedStmt);
	CustomScan *plan = makeNode(CustomScan);
	YaapPlanTagNode *tag = (YaapPlanTagNode *) newNode(sizeof(YaapPlanTagNode), T_ExtensibleNode);

	tag->ext.extnodename = "YaapPlanTag";
	tag->plan_id = plan_id;

	result->commandType = parse->commandType;
	result->queryId = parse->queryId;
	pg_yaap_compat_init_plannedstmt_fields(result);
	result->hasReturning = (parse->returningList != NIL);
	result->hasModifyingCTE = parse->hasModifyingCTE;
	result->canSetTag = parse->canSetTag;
	result->transientPlan = false;
	result->dependsOnRole = false;
	result->parallelModeNeeded = false;
	result->jitFlags = PGJIT_NONE;
	plan->scan.scanrelid = 0;
	plan->custom_scan_tlist = NIL;
	{
		ListCell *lc;
		int attno = 0;

		foreach(lc, parse->targetList)
		{
			TargetEntry *source = (TargetEntry *) lfirst(lc);
			TargetEntry *scan_tle;
			TargetEntry *target;
			Expr *expr = source->expr;

			if (source->resjunk)
				continue;
			attno++;
			scan_tle = copyObject(source);
			scan_tle->resno = (AttrNumber) attno;
			plan->custom_scan_tlist = lappend(plan->custom_scan_tlist, scan_tle);

			target = copyObject(source);
			target->resno = (AttrNumber) attno;
			target->expr = (Expr *) makeVar(INDEX_VAR, attno,
				exprType((Node *) expr), exprTypmod((Node *) expr),
				exprCollation((Node *) expr), 0);
			plan->scan.plan.targetlist = lappend(plan->scan.plan.targetlist, target);
		}
	}
	plan->scan.plan.qual = NIL;
	plan->scan.plan.lefttree = NULL;
	plan->scan.plan.righttree = NULL;
	plan->scan.plan.initPlan = NIL;
	plan->scan.plan.extParam = NULL;
	plan->scan.plan.allParam = NULL;
	plan->scan.plan.parallel_aware = false;
	plan->scan.plan.parallel_safe = false;
	plan->scan.plan.async_capable = false;
	/*
	 * Expose PhysicalPlan's estimated startup/total cost, row cardinality, and
	 * output width on the CustomScan node so EXPLAIN and plancache.c's
	 * choose_custom_plan operate on real plan estimates rather than a synthetic
	 * constant.
	 */
	{
		double est_startup = 0.0;
		double est_total = 0.01;

		pg_yaap_optimizer_plan_estimated_cost(plan_id, &est_startup, &est_total);
		plan->scan.plan.startup_cost = est_startup;
		plan->scan.plan.total_cost = est_total;
	}
	plan->scan.plan.plan_rows = pg_yaap_optimizer_plan_estimated_rows(plan_id);
	{
		const int est_width = pg_yaap_optimizer_plan_estimated_width(plan_id);

		plan->scan.plan.plan_width = est_width > 0
			? est_width
			: list_length(plan->scan.plan.targetlist);
	}
	plan->flags = 0;
	plan->custom_plans = NIL;
	plan->custom_exprs = NIL;
	plan->custom_private = list_make1(tag);
	plan->custom_relids = NULL;
	plan->methods = &yaap_plan_scan_methods;
	result->planTree = &plan->scan.plan;
	result->rtable = copyObject(parse->rtable);
	pg_yaap_compat_copy_query_perminfos(result, parse);
	pg_yaap_flatten_subquery_permissions(parse, result);
	result->appendRelations = NIL;
	result->subplans = NIL;
	result->rewindPlanIDs = NULL;
	result->rowMarks = copyObject(parse->rowMarks);
	result->relationOids = NIL;
	result->invalItems = NIL;
	result->paramExecTypes = NIL;
	result->utilityStmt = NULL;
	result->stmt_location = parse->stmt_location;
	result->stmt_len = parse->stmt_len;

	return result;
}

void
pg_yaap_exec_custom_scan_run(QueryDesc *queryDesc,
							 PgYaapQueryState *state,
							 ScanDirection direction,
							 uint64 count,
							 bool execute_once,
							 ExecutorRun_hook_type prev_exec_run)
{
	DestReceiver *original = queryDesc->dest;
	PG_YAAP_NODE_INSTRUMENTATION *instrument = queryDesc->planstate->instrument;
	YaapScanState *scan;
	YaapCountingReceiver receiver = {{0}, original, 0};
	MemoryContext oldcontext;

	Assert(IsA(queryDesc->planstate, CustomScanState) &&
		   ((CustomScanState *) queryDesc->planstate)->methods == &yaap_plan_exec_methods);
	scan = (YaapScanState *) queryDesc->planstate;

	if (prev_exec_run != NULL)
	{
		scan->active_query_desc = queryDesc;
		scan->active_yaap_state = state;
		scan->allow_standard_exec = true;
		scan->stream_direct = (count == 0 && direction == ForwardScanDirection);
		PG_TRY();
		{
			PG_YAAP_CALL_EXECUTOR_RUN(prev_exec_run, queryDesc, direction, count, execute_once);
		}
		PG_CATCH();
		{
			scan->allow_standard_exec = false;
			scan->stream_direct = false;
			scan->active_query_desc = NULL;
			scan->active_yaap_state = NULL;
			PG_RE_THROW();
		}
		PG_END_TRY();
		scan->allow_standard_exec = false;
		scan->stream_direct = false;
		scan->active_query_desc = NULL;
		scan->active_yaap_state = NULL;
		return;
	}

	oldcontext = MemoryContextSwitchTo(queryDesc->estate->es_query_cxt);
	receiver.receiver.receiveSlot = yaap_receive_slot;
	receiver.receiver.rStartup = yaap_receiver_start;
	receiver.receiver.rShutdown = yaap_receiver_shutdown;
	receiver.receiver.mydest = original->mydest;
	queryDesc->estate->es_processed = 0;
	PG_TRY();
	{
		PG_YAAP_QUERY_INSTR_START(queryDesc);
		if (instrument != NULL && direction != NoMovementScanDirection)
			InstrStartNode(instrument);

		if (direction != NoMovementScanDirection && count > 0 && scan->store == NULL)
			yaap_materialize_query_to_tuplestore(scan, queryDesc, state, direction);

		if (scan->store != NULL)
		{
			original->rStartup(original, queryDesc->operation, queryDesc->tupDesc);
			if (direction != NoMovementScanDirection)
			{
				if (scan->slot == NULL)
					scan->slot = MakeSingleTupleTableSlot(queryDesc->tupDesc, &TTSOpsMinimalTuple);
				while ((count == 0 || receiver.rows < count) &&
					   tuplestore_gettupleslot(scan->store, true, false, scan->slot))
				{
					CHECK_FOR_INTERRUPTS();
					if (!yaap_receive_slot(scan->slot, &receiver.receiver))
						break;
					ExecClearTuple(scan->slot);
				}
				ExecClearTuple(scan->slot);
			}
			original->rShutdown(original);
		}
		else if (direction == NoMovementScanDirection)
		{
			original->rStartup(original, queryDesc->operation, queryDesc->tupDesc);
			original->rShutdown(original);
		}
		else
		{
			const char *stats;

			queryDesc->dest = &receiver.receiver;
			if (!pg_yaap_execute_query(queryDesc, state, direction, count))
				ereport(ERROR, (errmsg("pg_yaap: pipeline execution failed")));
			stats = pg_yaap_get_explain_stats(state);
			if (stats != NULL)
				scan->explain_analyze_stats =
					MemoryContextStrdup(queryDesc->estate->es_query_cxt, stats);
		}
		if (instrument != NULL && direction != NoMovementScanDirection)
			InstrStopNode(instrument, (double) receiver.rows);
		queryDesc->estate->es_processed = receiver.rows;
		PG_YAAP_ESTATE_ADD_TOTAL_PROCESSED(queryDesc->estate, receiver.rows);
		PG_YAAP_QUERY_INSTR_STOP(queryDesc, (double) receiver.rows);
	}
	PG_CATCH();
	{
		queryDesc->dest = original;
		MemoryContextSwitchTo(oldcontext);
		PG_RE_THROW();
	}
	PG_END_TRY();
	queryDesc->dest = original;
	MemoryContextSwitchTo(oldcontext);
}
