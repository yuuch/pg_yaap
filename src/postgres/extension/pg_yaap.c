#include "postgres.h"

#include "access/parallel.h"
#include "commands/explain.h"
#include "commands/explain_format.h"
#include "commands/explain_state.h"
#include "executor/executor.h"
#include "executor/instrument.h"
#include "executor/tstoreReceiver.h"
#include "utils/tuplestore.h"
#include "jit/jit.h"
#include "lib/stringinfo.h"
#include "miscadmin.h"
#include "nodes/extensible.h"
#include "nodes/makefuncs.h"
#include "nodes/nodeFuncs.h"
#include "nodes/readfuncs.h"
#include "optimizer/planner.h"
#include "parser/scansup.h"
#include "storage/dsm_registry.h"
#include "storage/ipc.h"
#include "storage/lwlock.h"
#include "tcop/utility.h"
#include "utils/builtins.h"
#include "utils/guc.h"
#include "utils/snapmgr.h"

#include <stdlib.h>
#include <string.h>

#include "postgres/compat/pg_compat.h"
#include "postgres/host_adapter_init.h"
#include "executor/vector/yaap_jit_provider.h"
#include "execute.h"
#include "optimizer_registry.h"
#include "state.h"

#if defined(__APPLE__) || defined(__linux__) || defined(HAVE_DLOPEN)
#include <dlfcn.h>
#endif

PG_MODULE_MAGIC;

static planner_hook_type prev_planner_hook = NULL;
static ProcessUtility_hook_type prev_ProcessUtility = NULL;
static ExplainOneQuery_hook_type prev_ExplainOneQuery = NULL;
static ExecutorStart_hook_type prev_ExecutorStart = NULL;
static ExecutorRun_hook_type prev_ExecutorRun = NULL;
static ExecutorFinish_hook_type prev_ExecutorFinish = NULL;
static ExecutorEnd_hook_type prev_ExecutorEnd = NULL;

static int
pg_yaap_forced_jit_flags(void)
{
	return PGJIT_PERFORM | PGJIT_EXPR | PGJIT_DEFORM | PGJIT_OPT3 | PGJIT_INLINE;
}

static bool pg_yaap_enabled = true;
bool pg_yaap_trace_hooks = false;
bool pg_yaap_trace_execution_path = false;
extern bool pg_yaap_jit_deform;
extern int pg_yaap_jit_mode;
extern char *pg_yaap_jit_provider;
int pg_yaap_jit_mode = YAAP_JIT_AUTO;
static int yaap_jit_alias_mode = YAAP_JIT_AUTO;
bool pg_yaap_jit_deform = true;
char *pg_yaap_jit_provider = NULL;
static bool pg_yaap_jit_gucs_initialized = false;
static bool pg_yaap_jit_init_source_non_default = false;
int pg_yaap_parallel_max_workers = 4;
extern bool pg_yaap_trace_enabled;
extern int pg_yaap_trace_buffer_mb;
extern char *pg_yaap_trace_output_dir;
bool pg_yaap_trace_enabled = false;
int pg_yaap_trace_buffer_mb = 1;
char *pg_yaap_trace_output_dir = NULL;
extern bool pg_yaap_hash_join_partition_probe;
bool pg_yaap_hash_join_partition_probe = true;
extern bool pg_yaap_leader_participation;
bool pg_yaap_leader_participation = false;
/* GUC storage is in MB so an int-valued PostgreSQL GUC can express query
 * budgets above 2GB; runtime_dsm converts these to 64-bit byte counts. */
int pg_yaap_memory_limit_mb = 256;
int pg_yaap_memory_soft_limit_mb = -1;
extern int pg_yaap_dsa_memory_limit_mb;
int pg_yaap_dsa_memory_limit_mb = -1;
char pg_yaap_bgworker_library_path[MAXPGPATH] = "pg_yaap";
static int pg_yaap_utility_nesting = 0;
static int pg_yaap_explain_nesting = -1;

static bool
pg_yaap_check_trace_output_dir(char **newval, void **extra, GucSource source)
{
	(void) extra;
	(void) source;
	if (**newval == '\0')
		return true;
	if (!is_absolute_path(*newval))
	{
		GUC_check_errdetail("Trace output directory must be an absolute path or empty.");
		return false;
	}
	if (strstr(*newval, "..") != NULL)
	{
		GUC_check_errdetail("Trace output directory must not contain '..' path segments.");
		return false;
	}
	if (strlen(*newval) + 96 >= MAXPGPATH)
	{
		GUC_check_errdetail("Trace output directory path is too long.");
		return false;
	}
	return true;
}

static PlannedStmt *pg_yaap_planner_hook(PG_YAAP_PLANNER_HOOK_PARAMS);
static void pg_yaap_ExplainOneQuery(Query *query,
									int cursorOptions,
									IntoClause *into,
									ExplainState *es,
									const char *queryString,
									ParamListInfo params,
									QueryEnvironment *queryEnv);
static void pg_yaap_ExecutorStart(QueryDesc *queryDesc, int eflags);
static void pg_yaap_ExecutorRun(QueryDesc *queryDesc, ScanDirection direction, uint64 count);
static void pg_yaap_ExecutorFinish(QueryDesc *queryDesc);
static void pg_yaap_ExecutorEnd(QueryDesc *queryDesc);
static PlannedStmt *pg_yaap_build_plannedstmt(Query *parse, uint64 plan_id);
static void pg_yaap_ProcessUtility(PlannedStmt *pstmt,
									  const char *queryString,
									  bool readOnlyTree,
									  ProcessUtilityContext context,
									  ParamListInfo params,
									  QueryEnvironment *queryEnv,
									  DestReceiver *dest,
									  QueryCompletion *qc);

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
			if (pg_yaap_lookup_optimizer_plan_by_id(n->plan_id) != NULL)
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
} YaapScanState;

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
yaap_plan_begin_custom_scan(CustomScanState *node, EState *estate, int eflags)
{
	(void) node;
	(void) estate;
	(void) eflags;
}

static TupleTableSlot *
yaap_plan_exec_custom_scan(CustomScanState *node)
{
	(void) node;
	ereport(ERROR, (errmsg("pg_yaap: optimizer plan reached standard executor without YAAP hook")));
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

static void pg_yaap_explain_jit_properties(ExplainState *es);

static void
yaap_plan_explain_custom_scan(CustomScanState *node, List *ancestors, ExplainState *es)
{
	CustomScan *cscan;
	ExtensibleNode *ext;
	void	   *optimizer_bundle = NULL;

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
			optimizer_bundle = pg_yaap_lookup_optimizer_plan_by_id(
				((const YaapPlanTagNode *) ext)->plan_id);
		}
	}

	ExplainPropertyText("Planner", "YAAP optimizer", es);
	pg_yaap_explain_jit_properties(es);
	if (optimizer_bundle != NULL)
	{
		char *plan_text = pg_yaap_describe_optimizer_plan(optimizer_bundle);

		ExplainPropertyText("YAAP Physical Plan",
							plan_text != NULL ? plan_text : "<null>",
							es);
		if (plan_text != NULL)
			pfree(plan_text);
	}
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

static bool
pg_yaap_optimizer_bundle_has_tupdesc(PlannedStmt *plannedstmt)
{
	TupleDesc	tupdesc;

	if (plannedstmt == NULL)
		return false;
	tupdesc = pg_yaap_build_optimizer_tupdesc(plannedstmt);
	if (tupdesc == NULL)
		return false;
	FreeTupleDesc(tupdesc);
	return true;
}

extern int pg_yaap_runtime_dsa_tranche_id(void);
extern void pg_yaap_proc_exit_release_jit_contexts(int code, Datum arg);
extern bool pg_yaap_jit_deform_is_available(const char **failure_reason,
											const char **backend_name);
extern void pg_yaap_jit_invalidate_cache(void);

static const struct config_enum_entry yaap_jit_mode_options[] = {
	{"auto", YAAP_JIT_AUTO, false},
	{"on", YAAP_JIT_AUTO, true},
	{"off", YAAP_JIT_OFF, false},
	{"required", YAAP_JIT_REQUIRED, false},
	{NULL, 0, false}
};

static const char *
yaap_jit_mode_name(int mode)
{
	switch (mode)
	{
		case YAAP_JIT_OFF:
			return "off";
		case YAAP_JIT_REQUIRED:
			return "required";
		case YAAP_JIT_AUTO:
		default:
			return "auto";
	}
}

static void
pg_yaap_warn_if_jit_deform_unavailable(const char *guc_name, const char *when_label)
{
	const char *reason = NULL;

	if (pg_yaap_jit_mode == YAAP_JIT_OFF)
		return;
	if (pg_yaap_jit_deform_is_available(&reason, NULL))
		return;
	ereport(WARNING,
			(errmsg("%s is %s, but LLVM deform JIT is unavailable (%s); %s",
					guc_name,
					when_label,
					(reason != NULL && reason[0] != '\0') ? reason : "unknown reason",
					pg_yaap_jit_mode == YAAP_JIT_REQUIRED
						? "queries will fail with an error while yaap.jit = 'required'"
						: "falling back to Generic deformer")));
}

static bool
pg_yaap_check_jit_mode_common(int *newval, GucSource source, const char *guc_name)
{
	if (!pg_yaap_jit_gucs_initialized)
		pg_yaap_jit_init_source_non_default = (source != PGC_S_DEFAULT);
	if (newval != NULL && *newval != YAAP_JIT_OFF && source >= PGC_S_CLIENT)
	{
		const char *reason = NULL;

		if (!pg_yaap_jit_deform_is_available(&reason, NULL))
			ereport(WARNING,
					(errmsg("%s set to '%s', but LLVM deform JIT is unavailable (%s); %s",
							guc_name,
							yaap_jit_mode_name(*newval),
							(reason != NULL && reason[0] != '\0') ? reason : "unknown reason",
							*newval == YAAP_JIT_REQUIRED
								? "queries will fail with an error until changed"
								: "falling back to Generic deformer")));
	}
	return true;
}

static bool
pg_yaap_check_jit_mode(int *newval, void **extra, GucSource source)
{
	(void) extra;
	return pg_yaap_check_jit_mode_common(newval, source, "pg_yaap.jit");
}

static void
pg_yaap_assign_jit_mode(int newval, void *extra)
{
	(void) extra;
	if (!pg_yaap_jit_gucs_initialized && !pg_yaap_jit_init_source_non_default)
		return;
	pg_yaap_jit_mode = newval;
	yaap_jit_alias_mode = newval;
	pg_yaap_jit_deform = (newval != YAAP_JIT_OFF);
}

static const char *
pg_yaap_show_jit_mode(void)
{
	pg_yaap_warn_if_jit_deform_unavailable("pg_yaap.jit", yaap_jit_mode_name(pg_yaap_jit_mode));
	return yaap_jit_mode_name(pg_yaap_jit_mode);
}

static bool
yaap_check_jit_alias(int *newval, void **extra, GucSource source)
{
	(void) extra;
	return pg_yaap_check_jit_mode_common(newval, source, "yaap.jit");
}

static void
yaap_assign_jit_alias(int newval, void *extra)
{
	(void) extra;
	if (!pg_yaap_jit_gucs_initialized && !pg_yaap_jit_init_source_non_default)
		return;
	pg_yaap_jit_mode = newval;
	yaap_jit_alias_mode = newval;
	pg_yaap_jit_deform = (newval != YAAP_JIT_OFF);
}

static const char *
yaap_show_jit_alias(void)
{
	pg_yaap_warn_if_jit_deform_unavailable("yaap.jit", yaap_jit_mode_name(pg_yaap_jit_mode));
	return yaap_jit_mode_name(pg_yaap_jit_mode);
}

static bool
pg_yaap_check_jit_deform(bool *newval, void **extra, GucSource source)
{
	(void) extra;
	if (!pg_yaap_jit_gucs_initialized)
		pg_yaap_jit_init_source_non_default = (source != PGC_S_DEFAULT);
	if (newval != NULL && *newval && source >= PGC_S_CLIENT)
	{
		const char *reason = NULL;

		if (!pg_yaap_jit_deform_is_available(&reason, NULL))
			ereport(WARNING,
					(errmsg("pg_yaap.jit_deform set to on, but LLVM deform JIT is unavailable (%s); falling back to Generic deformer",
							(reason != NULL && reason[0] != '\0') ? reason : "unknown reason")));
	}
	return true;
}

static void
pg_yaap_assign_jit_deform(bool newval, void *extra)
{
	(void) extra;
	if (!pg_yaap_jit_gucs_initialized && !pg_yaap_jit_init_source_non_default)
		return;
	pg_yaap_jit_mode = newval ? YAAP_JIT_AUTO : YAAP_JIT_OFF;
	yaap_jit_alias_mode = pg_yaap_jit_mode;
	pg_yaap_jit_deform = newval;
}

static const char *
pg_yaap_show_jit_deform(void)
{
	pg_yaap_warn_if_jit_deform_unavailable("pg_yaap.jit_deform", "on");
	return (pg_yaap_jit_mode != YAAP_JIT_OFF) ? "on" : "off";
}

static void
pg_yaap_assign_jit_provider(const char *newval, void *extra)
{
	(void) newval;
	(void) extra;
	if (pg_yaap_jit_gucs_initialized)
		pg_yaap_jit_invalidate_cache();
}

static void
pg_yaap_explain_jit_properties(ExplainState *es)
{
	const char *reason = NULL;
	const char *backend = NULL;

	if (pg_yaap_jit_mode == YAAP_JIT_OFF)
	{
		ExplainPropertyText("Deform Method", "Generic", es);
		ExplainPropertyText("JIT Status", "disabled (yaap.jit = 'off')", es);
		return;
	}

	if (pg_yaap_jit_deform_is_available(&reason, &backend))
	{
		ExplainPropertyText("Deform Method", "LLVM JIT", es);
		ExplainPropertyText("JIT Provider",
							(backend != NULL && backend[0] != '\0') ? backend : "yaap_llvmjit",
							es);
	}
	else
	{
		ExplainPropertyText("Deform Method", "Generic", es);
		ExplainPropertyText("JIT Unavailable Reason",
							(reason != NULL && reason[0] != '\0') ? reason : "unknown reason",
							es);
	}
}

PG_FUNCTION_INFO_V1(pg_yaap_jit_available);

Datum
pg_yaap_jit_available(PG_FUNCTION_ARGS)
{
	const char *reason = NULL;
	const char *backend = NULL;

	PG_RETURN_BOOL(pg_yaap_jit_deform_is_available(&reason, &backend));
}

void _PG_init(void);
void _PG_fini(void);

static const char *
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

static bool
pg_yaap_has_unsupported_cursor_options(int cursorOptions)
{
	return (cursorOptions & (CURSOR_OPT_SCROLL | CURSOR_OPT_NO_SCROLL |
							  CURSOR_OPT_INSENSITIVE | CURSOR_OPT_ASENSITIVE |
							  CURSOR_OPT_HOLD | CURSOR_OPT_BINARY |
							  CURSOR_OPT_FAST_PLAN)) != 0;
}

static bool
pg_yaap_is_simple_table_free_query(const Query *parse)
{
	if (parse == NULL || parse->commandType != CMD_SELECT)
		return false;
	if (parse->rtable != NIL)
		return false;
	if (parse->hasAggs ||
		parse->hasWindowFuncs ||
		parse->hasTargetSRFs ||
		parse->hasSubLinks ||
		parse->cteList != NIL ||
		(parse->jointree != NULL &&
		 (parse->jointree->fromlist != NIL || parse->jointree->quals != NULL)) ||
		parse->groupClause != NIL ||
		parse->groupingSets != NIL ||
		parse->havingQual != NULL ||
		parse->windowClause != NIL ||
		parse->distinctClause != NIL ||
		parse->sortClause != NIL ||
		parse->limitOffset != NULL ||
		parse->limitCount != NULL ||
		parse->setOperations != NULL)
		return false;
	return list_length(parse->targetList) == 1;
}

int
pg_yaap_runtime_dsa_tranche_id(void)
{
	return pg_yaap_compat_runtime_dsa_tranche_id();
}

static void
pg_yaap_capture_bgworker_library_path(void)
{
#if defined(__APPLE__) || defined(__linux__) || defined(HAVE_DLOPEN)
	Dl_info info;

	if (dladdr((void *) _PG_init, &info) != 0 &&
		info.dli_fname != NULL &&
		info.dli_fname[0] != '\0')
	{
		strlcpy(pg_yaap_bgworker_library_path, info.dli_fname, MAXPGPATH);
		return;
	}
#endif

	strlcpy(pg_yaap_bgworker_library_path, "pg_yaap", MAXPGPATH);
}

void
_PG_init(void)
{
	pg_yaap_init_host_adapter();
	pg_yaap_capture_bgworker_library_path();
	if (GetExtensibleNodeMethods("YaapPlanTag", true) == NULL)
		RegisterExtensibleNodeMethods(&yaap_plan_tag_methods);
	if (GetCustomScanMethods("YaapPlan", true) == NULL)
		RegisterCustomScanMethods(&yaap_plan_scan_methods);

	DefineCustomBoolVariable("pg_yaap.enabled",
							 "Enable the pg_yaap planner/executor hooks.",
							 NULL,
							 &pg_yaap_enabled,
							 true,
							 PGC_USERSET,
							 0,
							 NULL,
							 NULL,
							 NULL);

	DefineCustomBoolVariable("pg_yaap.trace_hooks",
							 "Emit log messages when pg_yaap planner/executor hooks run.",
							 NULL,
							 &pg_yaap_trace_hooks,
							 false,
							 PGC_USERSET,
							 0,
							 NULL,
							 NULL,
							 NULL);

	DefineCustomBoolVariable("pg_yaap.trace_execution_path",
							 "Emit one low-noise execution path log line per query.",
							 NULL,
							 &pg_yaap_trace_execution_path,
							 false,
							 PGC_USERSET,
							 0,
							 NULL,
							 NULL,
							 NULL);

	DefineCustomEnumVariable("pg_yaap.jit",
							 "LLVM deform JIT policy ('auto', 'off', 'required').",
							 NULL,
							 &pg_yaap_jit_mode,
							 YAAP_JIT_AUTO,
							 yaap_jit_mode_options,
							 PGC_USERSET,
							 0,
							 pg_yaap_check_jit_mode,
							 pg_yaap_assign_jit_mode,
							 pg_yaap_show_jit_mode);

	DefineCustomEnumVariable("yaap.jit",
							 "LLVM deform JIT policy ('auto', 'off', 'required').",
							 NULL,
							 &yaap_jit_alias_mode,
							 YAAP_JIT_AUTO,
							 yaap_jit_mode_options,
							 PGC_USERSET,
							 0,
							 yaap_check_jit_alias,
							 yaap_assign_jit_alias,
							 yaap_show_jit_alias);

	DefineCustomBoolVariable("pg_yaap.jit_deform",
							 "Enable LLVM JIT deform in the YAAP executor path.",
							 NULL,
							 &pg_yaap_jit_deform,
							 true,
							 PGC_USERSET,
							 0,
							 pg_yaap_check_jit_deform,
							 pg_yaap_assign_jit_deform,
							 pg_yaap_show_jit_deform);

	DefineCustomStringVariable("pg_yaap.jit_provider",
							   "Shared library name or path for YAAP optional LLVM JIT provider.",
							   NULL,
							   &pg_yaap_jit_provider,
							   YAAP_JIT_DEFAULT_PROVIDER,
							   PGC_SUSET,
							   0,
							   NULL,
							   pg_yaap_assign_jit_provider,
							   NULL);

	pg_yaap_jit_gucs_initialized = true;

	DefineCustomIntVariable("pg_yaap.parallel_max_workers",
							"Maximum number of experimental YAAP parallel workers.",
							NULL,
							&pg_yaap_parallel_max_workers,
							4,
							0,
							1024,
							PGC_USERSET,
							0,
							NULL,
							NULL,
							NULL);

	DefineCustomBoolVariable("pg_yaap.trace_enabled",
							 "Enable lightweight per-process Execution Trace recording.",
							 NULL,
							 &pg_yaap_trace_enabled,
							 false,
							 PGC_USERSET,
							 0,
							 NULL,
							 NULL,
							 NULL);

	DefineCustomIntVariable("pg_yaap.trace_buffer_mb",
							"Per-process Execution Trace buffer size in MB (leader and each worker).",
							NULL,
							&pg_yaap_trace_buffer_mb,
							1,
							1,
							16,
							PGC_USERSET,
							GUC_UNIT_MB,
							NULL,
							NULL,
							NULL);

	DefineCustomStringVariable("pg_yaap.trace_output_dir",
							   "Absolute server directory for exported Chrome Trace JSON files.",
							   NULL,
							   &pg_yaap_trace_output_dir,
							   "",
							   PGC_SUSET,
							   0,
							   pg_yaap_check_trace_output_dir,
							   NULL,
							   NULL);
	DefineCustomBoolVariable("pg_yaap.hash_join_partition_probe",
							 "Stream probe rows against budgeted resident hash partitions and defer the remainder.",
							 NULL, &pg_yaap_hash_join_partition_probe, true,
							 PGC_USERSET, 0, NULL, NULL, NULL);
	DefineCustomBoolVariable("pg_yaap.leader_participation",
							 "Allow the leader backend to execute pipeline tasks alongside (or instead of) bgworkers.",
							 NULL, &pg_yaap_leader_participation, false,
							 PGC_USERSET, 0, NULL, NULL, NULL);
	DefineCustomIntVariable("pg_yaap.memory_limit",
										 "Maximum shared memory reserved by a YAAP query.",
										 NULL,
									 &pg_yaap_memory_limit_mb,
									 256,
									 64,
											 INT_MAX / 1024,
									 PGC_USERSET,
									 GUC_UNIT_MB,
										 NULL,
							NULL,
							NULL);
	DefineCustomIntVariable("pg_yaap.memory_soft_limit",
						 "Soft shared-memory threshold that triggers operator-aware spill (-1 uses 75%% of memory_limit).",
						 NULL,
								&pg_yaap_memory_soft_limit_mb,
								-1,
								-1,
								INT_MAX / 1024,
								PGC_USERSET,
								GUC_UNIT_MB,
						 NULL,
						 NULL,
						 NULL);

	DefineCustomIntVariable("pg_yaap.dsa_memory_limit",
						 "Maximum total YAAP DSA segment capacity (-1 uses the automatic payload plus metadata limit).",
						 NULL, &pg_yaap_dsa_memory_limit_mb, -1, -1, INT_MAX / 1024,
						 PGC_USERSET, GUC_UNIT_MB, NULL, NULL, NULL);

	pg_yaap_init_state_table();
	before_shmem_exit(pg_yaap_proc_exit_release_jit_contexts, (Datum) 0);

	prev_planner_hook = planner_hook;
	planner_hook = pg_yaap_planner_hook;

	prev_ProcessUtility = ProcessUtility_hook;
	ProcessUtility_hook = pg_yaap_ProcessUtility;

	prev_ExplainOneQuery = ExplainOneQuery_hook;
	ExplainOneQuery_hook = pg_yaap_ExplainOneQuery;

	prev_ExecutorStart = ExecutorStart_hook;
	ExecutorStart_hook = pg_yaap_ExecutorStart;

	prev_ExecutorRun = ExecutorRun_hook;
	ExecutorRun_hook = pg_yaap_ExecutorRun;

	prev_ExecutorFinish = ExecutorFinish_hook;
	ExecutorFinish_hook = pg_yaap_ExecutorFinish;

	prev_ExecutorEnd = ExecutorEnd_hook;
	ExecutorEnd_hook = pg_yaap_ExecutorEnd;
}

void
_PG_fini(void)
{
	planner_hook = prev_planner_hook;
	ProcessUtility_hook = prev_ProcessUtility;
	ExplainOneQuery_hook = prev_ExplainOneQuery;
	ExecutorStart_hook = prev_ExecutorStart;
	ExecutorRun_hook = prev_ExecutorRun;
	ExecutorFinish_hook = prev_ExecutorFinish;
	ExecutorEnd_hook = prev_ExecutorEnd;
}

static PlannedStmt *
pg_yaap_planner_hook(PG_YAAP_PLANNER_HOOK_PARAMS)
{
	PlannedStmt *result = NULL;
	void *optimizer_bundle = NULL;
	PG_YAAP_PLANNER_HOOK_UNUSED();

	if (IsParallelWorker())
	{
		if (prev_planner_hook)
			return PG_YAAP_CALL_PLANNER(prev_planner_hook, parse, query_string, cursorOptions, boundParams);
		return PG_YAAP_CALL_PLANNER(standard_planner, parse, query_string, cursorOptions, boundParams);
	}

	if (pg_yaap_utility_nesting > 0 &&
		pg_yaap_utility_nesting != pg_yaap_explain_nesting)
	{
		if (prev_planner_hook)
			return PG_YAAP_CALL_PLANNER(prev_planner_hook, parse, query_string, cursorOptions, boundParams);
		return PG_YAAP_CALL_PLANNER(standard_planner, parse, query_string, cursorOptions, boundParams);
	}

	if (parse == NULL || parse->commandType != CMD_SELECT ||
		parse->utilityStmt != NULL ||
		pg_yaap_has_unsupported_cursor_options(cursorOptions))
	{
		if (prev_planner_hook)
			return PG_YAAP_CALL_PLANNER(prev_planner_hook, parse, query_string, cursorOptions, boundParams);
		return PG_YAAP_CALL_PLANNER(standard_planner, parse, query_string, cursorOptions, boundParams);
	}

	/*
	 * PL/pgSQL's exec_save_simple_expr() (called via SPI_plan_get_cached_plan
	 * with an active error_context_stack) requires a Result plan node for any
	 * single-expression table-free query matching exec_is_simple_query().
	 * Returning a CustomScan raises "unexpected plan node type: 355".
	 */
	if (error_context_stack != NULL && pg_yaap_is_simple_table_free_query(parse))
	{
		if (prev_planner_hook)
			return PG_YAAP_CALL_PLANNER(prev_planner_hook, parse, query_string, cursorOptions, boundParams);
		return PG_YAAP_CALL_PLANNER(standard_planner, parse, query_string, cursorOptions, boundParams);
	}

	if (pg_yaap_enabled)
		(void) pg_yaap_try_build_optimizer_plan(parse, boundParams, &optimizer_bundle);

	if (pg_yaap_enabled && optimizer_bundle != NULL)
	{
		uint64 plan_id = pg_yaap_register_optimizer_plan_id(
			optimizer_bundle, CurrentMemoryContext);
		result = pg_yaap_build_plannedstmt(parse, plan_id);
		pg_yaap_populate_plannedstmt_deps(result, parse, optimizer_bundle);
		return result;
	}

	if (prev_planner_hook)
		return PG_YAAP_CALL_PLANNER(prev_planner_hook, parse, query_string, cursorOptions, boundParams);
	result = PG_YAAP_CALL_PLANNER(standard_planner, parse, query_string, cursorOptions, boundParams);
	return result;
}

static void
pg_yaap_ProcessUtility(PlannedStmt *pstmt,
						 const char *queryString,
						 bool readOnlyTree,
						 ProcessUtilityContext context,
						 ParamListInfo params,
						 QueryEnvironment *queryEnv,
						 DestReceiver *dest,
						 QueryCompletion *qc)
{
	Node *utility_stmt = pstmt != NULL ? pstmt->utilityStmt : NULL;
	bool is_explain_execute = false;
	bool skip_nesting;

	if (utility_stmt != NULL && IsA(utility_stmt, ExplainStmt))
	{
		Node *equery = ((ExplainStmt *) utility_stmt)->query;

		if (equery != NULL && IsA(equery, ExecuteStmt))
			is_explain_execute = true;
		else if (equery != NULL && IsA(equery, Query) &&
				 ((Query *) equery)->commandType == CMD_UTILITY &&
				 ((Query *) equery)->utilityStmt != NULL &&
				 IsA(((Query *) equery)->utilityStmt, ExecuteStmt))
			is_explain_execute = true;
	}

	skip_nesting = utility_stmt != NULL &&
		(IsA(utility_stmt, ExecuteStmt) || is_explain_execute);

	if (!skip_nesting)
		pg_yaap_utility_nesting++;
	PG_TRY();
	{
		if (prev_ProcessUtility)
			prev_ProcessUtility(pstmt, queryString, readOnlyTree, context, params, queryEnv, dest, qc);
		else
			standard_ProcessUtility(pstmt, queryString, readOnlyTree, context, params, queryEnv, dest, qc);
		if (!skip_nesting)
			pg_yaap_utility_nesting--;
	}
	PG_CATCH();
	{
		if (!skip_nesting)
			pg_yaap_utility_nesting--;
		PG_RE_THROW();
	}
	PG_END_TRY();
}

static void
pg_yaap_ExplainOneQuery(Query *query,
						  int cursorOptions,
						  IntoClause *into,
						  ExplainState *es,
						  const char *queryString,
						  ParamListInfo params,
						  QueryEnvironment *queryEnv)
{
	void *optimizer_bundle = NULL;

	if (IsParallelWorker())
	{
		if (prev_ExplainOneQuery)
			prev_ExplainOneQuery(query, cursorOptions, into, es, queryString, params, queryEnv);
		else
			standard_ExplainOneQuery(query, cursorOptions, into, es, queryString, params, queryEnv);
		return;
	}

	if (pg_yaap_enabled && query != NULL && query->commandType == CMD_SELECT &&
		into == NULL && !pg_yaap_has_unsupported_cursor_options(cursorOptions) &&
		!(es != NULL && es->analyze))
		(void) pg_yaap_try_build_optimizer_plan(query, params, &optimizer_bundle);

	if (pg_yaap_enabled && optimizer_bundle != NULL)
	{
		char *plan_text;

		plan_text = pg_yaap_describe_optimizer_plan(optimizer_bundle);
		ExplainOpenGroup("Query", NULL, true, es);
		ExplainPropertyText("Planner", "YAAP optimizer", es);
		pg_yaap_explain_jit_properties(es);
		ExplainPropertyText("YAAP Physical Plan",
							plan_text != NULL ? plan_text : "<null>",
							es);
		ExplainCloseGroup("Query", NULL, true, es);
		if (plan_text != NULL)
			pfree(plan_text);
		pg_yaap_discard_optimizer_plan(optimizer_bundle);
		return;
	}

	if (es != NULL && es->analyze && into == NULL &&
		!pg_yaap_has_unsupported_cursor_options(cursorOptions))
	{
		int saved_nesting = pg_yaap_explain_nesting;
		pg_yaap_explain_nesting = pg_yaap_utility_nesting;
		PG_TRY();
		{
			if (prev_ExplainOneQuery)
				prev_ExplainOneQuery(query, cursorOptions, into, es, queryString, params, queryEnv);
			else
				standard_ExplainOneQuery(query, cursorOptions, into, es, queryString, params, queryEnv);
		}
		PG_FINALLY();
		{
			pg_yaap_explain_nesting = saved_nesting;
		}
		PG_END_TRY();
		return;
	}
	if (prev_ExplainOneQuery)
		prev_ExplainOneQuery(query, cursorOptions, into, es, queryString, params, queryEnv);
	else
		standard_ExplainOneQuery(query, cursorOptions, into, es, queryString, params, queryEnv);
}

/*
 * pg_yaap_flatten_subquery_permissions
 *
 * PostgreSQL's planner copies the rangetable entries and RTEPermissionInfos of
 * every query level (derived tables, CTE bodies, set-operation arms, expanded
 * views, SubLink subqueries) into PlannedStmt->rtable / ->permInfos, and the
 * executor checks that flat list once (setrefs.c, add_rte_to_flat_rtable).
 * The optimizer-only PlannedStmt built here only carried the top-level query's
 * entries, so relations referenced from a lower query level were executed
 * without any privilege check: `SELECT * FROM (SELECT * FROM t) s`, a CTE, a
 * UNION arm or a security_invoker view let a user read tables it holds no
 * SELECT privilege on.
 *
 * Append copies of the lower-level entries.  Top-level RTE indexes are kept, so
 * every varno that references the top-level rtable stays valid.
 */
typedef struct YaapPermissionFlattenContext
{
	List	  **rtable;			/* PlannedStmt->rtable being extended */
	List	  **permInfos;		/* PlannedStmt->permInfos being extended */
	List	   *current_rteperminfos;	/* rteperminfos of the query level being walked */
	int			query_level;	/* 1 = top-level query */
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
		bool		stop;

		ctx->current_rteperminfos = query->rteperminfos;
		ctx->query_level++;
		stop = query_tree_walker(query, pg_yaap_flatten_permissions_walker, context,
								 QTW_EXAMINE_RTES_BEFORE);
		ctx->current_rteperminfos = saved_rteperminfos;
		ctx->query_level = saved_level;
		return stop;
	}
	if (IsA(node, RangeTblEntry))
	{
		RangeTblEntry *rte = (RangeTblEntry *) node;

		if (ctx->query_level > 1 &&
			rte->perminfoindex > 0 &&
			rte->perminfoindex <= list_length(ctx->current_rteperminfos))
		{
			RTEPermissionInfo *perminfo = list_nth_node(RTEPermissionInfo,
														ctx->current_rteperminfos,
														rte->perminfoindex - 1);
			RangeTblEntry  *flat_rte = copyObject(rte);
			RTEPermissionInfo *flat_perminfo = copyObject(perminfo);

			/* Only the permission check reads the appended entries: drop the
			 * sub-structure so the plan does not carry a second copy of every
			 * subquery (same as PostgreSQL's flat rangetable). */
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

static void
pg_yaap_flatten_subquery_permissions(Query *parse, PlannedStmt *result)
{
	YaapPermissionFlattenContext ctx;

	ctx.rtable = &result->rtable;
	ctx.permInfos = &result->permInfos;
	ctx.current_rteperminfos = NIL;
	ctx.query_level = 0;
	pg_yaap_flatten_permissions_walker((Node *) parse, &ctx);
}

static PlannedStmt *
pg_yaap_build_plannedstmt(Query *parse, uint64 plan_id)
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
	result->jitFlags = pg_yaap_forced_jit_flags();
	plan->scan.scanrelid = 0;
	/* The standard CustomScan initializer expects INDEX_VAR references into
	 * custom_scan_tlist, even though YAAP materializes rows via its pipeline. */
	plan->custom_scan_tlist = copyObject(parse->targetList);
	{
		ListCell *lc;
		int attno = 0;

		foreach(lc, parse->targetList)
		{
			TargetEntry *source = (TargetEntry *) lfirst(lc);
			TargetEntry *target = copyObject(source);
			Expr *expr = source->expr;

			attno++;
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
	plan->scan.plan.total_cost = 1.0;
	plan->scan.plan.plan_rows = 1.0;
	plan->scan.plan.plan_width = list_length(parse->targetList);
	plan->flags = 0;
	plan->custom_plans = NIL;
	plan->custom_exprs = NIL;
	plan->custom_private = list_make1(tag);
	plan->custom_relids = NULL;
	plan->methods = &yaap_plan_scan_methods;
	result->planTree = &plan->scan.plan;
	result->partPruneInfos = NIL;
	result->rtable = copyObject(parse->rtable);
	result->unprunableRelids = NULL;
	result->permInfos = copyObject(parse->rteperminfos);
	pg_yaap_flatten_subquery_permissions(parse, result);
	result->resultRelations = NIL;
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

static void
pg_yaap_ExecutorStart(QueryDesc *queryDesc, int eflags)
{
	PgYaapQueryState *state;
	void *optimizer_bundle = queryDesc != NULL && queryDesc->plannedstmt != NULL ?
		pg_yaap_lookup_optimizer_plan(queryDesc->plannedstmt) : NULL;
	bool optimizer_only = queryDesc != NULL &&
		queryDesc->plannedstmt != NULL &&
		optimizer_bundle != NULL &&
		pg_yaap_optimizer_bundle_has_tupdesc(queryDesc->plannedstmt);
	Plan *plan = queryDesc != NULL && queryDesc->plannedstmt != NULL ?
		queryDesc->plannedstmt->planTree : NULL;

	if (prev_ExecutorStart)
		prev_ExecutorStart(queryDesc, eflags);
	else
		standard_ExecutorStart(queryDesc, eflags);


	if (!pg_yaap_enabled && !optimizer_only)
		return;

	if (pg_yaap_trace_hooks)
		elog(LOG,
			 "pg_yaap: ExecutorStart pid=%d parallel_worker=%s root=%s nodeTag=%d",
			 MyProcPid,
			 IsParallelWorker() ? "on" : "off",
			 pg_yaap_plan_node_name(plan),
			 plan != NULL ? (int) nodeTag(plan) : -1);

	if (IsParallelWorker())
		return;

	if (optimizer_only &&
		(eflags & (EXEC_FLAG_BACKWARD | EXEC_FLAG_REWIND | EXEC_FLAG_MARK)) != 0)
		ereport(ERROR,
				(errcode(ERRCODE_FEATURE_NOT_SUPPORTED),
				 errmsg("pg_yaap: backward scan, rewind, and mark/restore are not supported")));

	if (optimizer_only && (eflags & EXEC_FLAG_EXPLAIN_ONLY) != 0)
		return;

	state = pg_yaap_try_build_query_state(queryDesc, eflags);
	if (state == NULL)
	{
		if (!optimizer_only)
			return;
		ereport(ERROR, (errmsg("pg_yaap: optimizer-only query state admission failed")));
	}
	if (pg_yaap_jit_mode == YAAP_JIT_REQUIRED)
	{
		const char *reason = NULL;

		if (!pg_yaap_jit_deform_is_available(&reason, NULL))
		{
			pg_yaap_close_query_state(state);
			ereport(ERROR,
					(errmsg("yaap.jit = 'required', but LLVM deform JIT is unavailable (%s)",
							(reason != NULL && reason[0] != '\0') ? reason : "unknown reason")));
		}
	}
	if (pg_yaap_initialize_plan(queryDesc, state))
	{
		static bool session_warned_jit_unavailable = false;

		if (!session_warned_jit_unavailable && pg_yaap_jit_mode != YAAP_JIT_OFF)
		{
			const char *reason = NULL;

			if (!pg_yaap_jit_deform_is_available(&reason, NULL))
			{
				session_warned_jit_unavailable = true;
				ereport(WARNING,
						(errmsg("yaap.jit is '%s', but LLVM deform JIT is unavailable (%s); falling back to Generic deformer",
								yaap_jit_mode_name(pg_yaap_jit_mode),
								(reason != NULL && reason[0] != '\0') ? reason : "unknown reason")));
			}
		}
		pg_yaap_register_state(queryDesc, state);
	}
	else
	{
		pg_yaap_close_query_state(state);
		if (!optimizer_only)
			return;
		ereport(ERROR, (errmsg("pg_yaap: optimizer-only plan initialization returned false")));
	}
}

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
pg_yaap_ExecutorRun(QueryDesc *queryDesc, ScanDirection direction, uint64 count)
{
	PgYaapQueryState *state = pg_yaap_lookup_state(queryDesc);

	if (IsParallelWorker())
	{
		if (prev_ExecutorRun)
			prev_ExecutorRun(queryDesc, direction, count);
		else
			standard_ExecutorRun(queryDesc, direction, count);
		return;
	}

	if (state != NULL && direction != ForwardScanDirection && direction != NoMovementScanDirection)
		ereport(ERROR, (errcode(ERRCODE_FEATURE_NOT_SUPPORTED), errmsg("pg_yaap: only forward scan direction is supported")));

	if (state != NULL)
	{
		DestReceiver *original = queryDesc->dest;
		Instrumentation *instrument = queryDesc->planstate->instrument;
		YaapScanState *scan;
		YaapCountingReceiver receiver = {{0}, original, 0};
		MemoryContext oldcontext = MemoryContextSwitchTo(queryDesc->estate->es_query_cxt);

		Assert(IsA(queryDesc->planstate, CustomScanState) &&
			   ((CustomScanState *) queryDesc->planstate)->methods == &yaap_plan_exec_methods);
		scan = (YaapScanState *) queryDesc->planstate;
		receiver.receiver.receiveSlot = yaap_receive_slot;
		receiver.receiver.rStartup = yaap_receiver_start;
		receiver.receiver.rShutdown = yaap_receiver_shutdown;
		receiver.receiver.mydest = original->mydest;
		queryDesc->estate->es_processed = 0;
		PG_TRY();
		{
			if (queryDesc->totaltime != NULL)
				InstrStartNode(queryDesc->totaltime);
			if (instrument != NULL && direction != NoMovementScanDirection)
				InstrStartNode(instrument);

			/* A bounded portal materializes the entire result on its first call,
			 * spilling to disk beyond work_mem, to preserve its position across calls.
			 * An unbounded first call keeps the direct, no-extra-copy path. */
			if (direction != NoMovementScanDirection && count > 0 && scan->store == NULL)
			{
				DestReceiver *store_receiver;
				scan->store = tuplestore_begin_heap(false, false, work_mem);
				store_receiver = CreateTuplestoreDestReceiver();
				SetTuplestoreDestReceiverParams(store_receiver, scan->store,
					queryDesc->estate->es_query_cxt, false, NULL, NULL);
				queryDesc->dest = store_receiver;
				PG_TRY();
				{
					const char *stats;

					if (!pg_yaap_execute_query(queryDesc, state, direction, 0))
						ereport(ERROR, (errmsg("pg_yaap: pipeline execution failed")));
					stats = pg_yaap_get_explain_stats(state);
					if (stats != NULL)
						scan->explain_analyze_stats =
							MemoryContextStrdup(queryDesc->estate->es_query_cxt, stats);
				}
				PG_FINALLY();
				{
					queryDesc->dest = original;
					store_receiver->rDestroy(store_receiver);
				}
				PG_END_TRY();
			}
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
			queryDesc->estate->es_total_processed += receiver.rows;
			if (queryDesc->totaltime != NULL)
				InstrStopNode(queryDesc->totaltime, (double) receiver.rows);
		}
		PG_FINALLY();
		{
			queryDesc->dest = original;
			MemoryContextSwitchTo(oldcontext);
		}
		PG_END_TRY();
		return;
	}

	if (prev_ExecutorRun)
		prev_ExecutorRun(queryDesc, direction, count);
	else
		standard_ExecutorRun(queryDesc, direction, count);
}

static void
pg_yaap_ExecutorFinish(QueryDesc *queryDesc)
{
	if (IsParallelWorker())
	{
		if (prev_ExecutorFinish)
			prev_ExecutorFinish(queryDesc);
		else
			standard_ExecutorFinish(queryDesc);
		return;
	}

	if (prev_ExecutorFinish)
		prev_ExecutorFinish(queryDesc);
	else
		standard_ExecutorFinish(queryDesc);
}

static void
pg_yaap_ExecutorEnd(QueryDesc *queryDesc)
{
	PgYaapQueryState *state = pg_yaap_lookup_state(queryDesc);
	if (IsParallelWorker())
	{
		if (prev_ExecutorEnd)
			prev_ExecutorEnd(queryDesc);
		else
			standard_ExecutorEnd(queryDesc);
		return;
	}

	pg_yaap_unregister_state(queryDesc);
	if (state != NULL)
		pg_yaap_close_query_state(state);

	if (prev_ExecutorEnd)
		prev_ExecutorEnd(queryDesc);
	else
		standard_ExecutorEnd(queryDesc);
}
