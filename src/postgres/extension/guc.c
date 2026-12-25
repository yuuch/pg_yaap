#include "postgres.h"

#include "access/xact.h"
#include "commands/explain.h"
#include "commands/explain_format.h"
#include "commands/explain_state.h"
#include "fmgr.h"
#include "miscadmin.h"
#include "utils/guc.h"
#include "utils/plancache.h"

#include <limits.h>
#include <string.h>

#include "postgres/compat/pg_compat.h"
#include "postgres/compat/pg_yaap_guc.h"

#if defined(__APPLE__) || defined(__linux__) || defined(HAVE_DLOPEN)
#include <dlfcn.h>
#endif

bool pg_yaap_enabled = true;
int pg_yaap_routing_mode = YAAP_ROUTING_AUTO;
int pg_yaap_auto_routing_min_pages = 0;
int pg_yaap_numeric_mode = YAAP_NUMERIC_STRICT;
bool pg_yaap_trace_hooks = false;
bool pg_yaap_trace_execution_path = false;
int pg_yaap_jit_mode = YAAP_JIT_AUTO;
char *pg_yaap_jit_provider = NULL;
static bool pg_yaap_jit_gucs_initialized = false;
static bool pg_yaap_gucs_registered = false;
int pg_yaap_parallel_max_workers = 4;
int pg_yaap_trace_mode = YAAP_TRACE_OFF;
int pg_yaap_trace_buffer_mb = 1;
char *pg_yaap_trace_output_dir = NULL;
bool pg_yaap_hash_join_partition_probe = true;
bool pg_yaap_leader_participation = false;
/* GUC storage is in MB so an int-valued PostgreSQL GUC can express query
 * budgets above 2GB; runtime_dsm converts these to 64-bit byte counts. */
int pg_yaap_memory_limit_mb = 256;
int pg_yaap_memory_soft_limit_mb = -1;
int pg_yaap_dsa_memory_limit_mb = -1;
int pg_yaap_global_memory_limit_mb = 0;
char pg_yaap_bgworker_library_path[MAXPGPATH] = "pg_yaap";

static const struct config_enum_entry yaap_routing_mode_options[] = {
	{"auto", YAAP_ROUTING_AUTO, false},
	{"force", YAAP_ROUTING_FORCE, false},
	{"all", YAAP_ROUTING_FORCE, true},
	{NULL, 0, false}
};

static const struct config_enum_entry yaap_numeric_mode_options[] = {
	{"strict", YAAP_NUMERIC_STRICT, false},
	{"bounded", YAAP_NUMERIC_BOUNDED, false},
	{NULL, 0, false}
};

static bool
pg_yaap_check_global_memory_limit(int *newval, void **extra, GucSource source)
{
	(void) extra;
	(void) source;
	if (newval != NULL && *newval != 0 && *newval < 64)
	{
		GUC_check_errdetail("pg_yaap.global_memory_limit must be 0 (disabled) or at least 64MB.");
		return false;
	}
	return true;
}

static void
pg_yaap_assign_enabled(bool newval, void *extra)
{
	(void) extra;
	if (pg_yaap_gucs_registered && newval != pg_yaap_enabled)
		ResetPlanCache();
}

static void
pg_yaap_assign_routing_mode(int newval, void *extra)
{
	(void) extra;
	if (pg_yaap_gucs_registered && newval != pg_yaap_routing_mode)
		ResetPlanCache();
}

static void
pg_yaap_assign_numeric_mode(int newval, void *extra)
{
	(void) extra;
	if (pg_yaap_gucs_registered && newval != pg_yaap_numeric_mode)
		ResetPlanCache();
}

static void
pg_yaap_assign_auto_routing_min_pages(int newval, void *extra)
{
	(void) extra;
	if (pg_yaap_gucs_registered && newval != pg_yaap_auto_routing_min_pages)
		ResetPlanCache();
}

static const struct config_enum_entry yaap_jit_mode_options[] = {
	{"auto", YAAP_JIT_AUTO, false},
	{"on", YAAP_JIT_AUTO, true},
	{"off", YAAP_JIT_OFF, false},
	{"required", YAAP_JIT_REQUIRED, false},
	{NULL, 0, false}
};

static const struct config_enum_entry yaap_trace_mode_options[] = {
	{"off", YAAP_TRACE_OFF, false},
	{"basic", YAAP_TRACE_BASIC, false},
	{"detail", YAAP_TRACE_DETAIL, false},
	{NULL, 0, false}
};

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
pg_yaap_warn_if_jit_deform_unavailable(const char *when_label)
{
	const char *reason = NULL;

	if (pg_yaap_jit_mode == YAAP_JIT_OFF)
		return;
	pg_yaap_sync_exec_runtime_config();
	if (pg_yaap_jit_deform_is_available(&reason, NULL))
		return;
	ereport(WARNING,
			(errmsg("pg_yaap.jit is %s, but LLVM deform JIT is unavailable (%s); %s",
					when_label,
					(reason != NULL && reason[0] != '\0') ? reason : "unknown reason",
					pg_yaap_jit_mode == YAAP_JIT_REQUIRED
						? "queries will fail with an error while pg_yaap.jit = 'required'"
						: "falling back to Generic deformer")));
}

static bool
pg_yaap_check_jit_mode(int *newval, void **extra, GucSource source)
{
	(void) extra;
	if (newval != NULL && *newval != YAAP_JIT_OFF && source >= PGC_S_CLIENT)
	{
		const char *reason = NULL;

		pg_yaap_sync_exec_runtime_config();
		if (!pg_yaap_jit_deform_is_available(&reason, NULL))
			ereport(WARNING,
					(errmsg("pg_yaap.jit set to '%s', but LLVM deform JIT is unavailable (%s); %s",
							yaap_jit_mode_name(*newval),
							(reason != NULL && reason[0] != '\0') ? reason : "unknown reason",
							*newval == YAAP_JIT_REQUIRED
								? "queries will fail with an error until changed"
								: "falling back to Generic deformer")));
	}
	return true;
}

static const char *
pg_yaap_show_jit_mode(void)
{
	pg_yaap_warn_if_jit_deform_unavailable(yaap_jit_mode_name(pg_yaap_jit_mode));
	return yaap_jit_mode_name(pg_yaap_jit_mode);
}

static void
pg_yaap_assign_jit_provider(const char *newval, void *extra)
{
	(void) newval;
	(void) extra;
	if (pg_yaap_jit_gucs_initialized)
	{
		pg_yaap_sync_exec_runtime_config();
		pg_yaap_jit_invalidate_cache();
	}
}

void
pg_yaap_explain_jit_properties(ExplainState *es)
{
	const char *reason = NULL;
	const char *backend = NULL;

	if (pg_yaap_jit_mode == YAAP_JIT_OFF)
	{
		ExplainPropertyText("Deform Method", "Generic", es);
		ExplainPropertyText("JIT Status", "disabled (pg_yaap.jit = 'off')", es);
		return;
	}

	pg_yaap_sync_exec_runtime_config();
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

void
pg_yaap_jit_check_required_or_error(void)
{
	if (pg_yaap_jit_mode == YAAP_JIT_REQUIRED)
	{
		const char *reason = NULL;

		pg_yaap_sync_exec_runtime_config();
		if (!pg_yaap_jit_deform_is_available(&reason, NULL))
			ereport(ERROR,
					(errmsg("pg_yaap.jit = 'required', but LLVM deform JIT is unavailable (%s)",
							(reason != NULL && reason[0] != '\0') ? reason : "unknown reason")));
	}
}

void
pg_yaap_jit_warn_once_if_unavailable(void)
{
	static bool session_warned_jit_unavailable = false;

	if (!session_warned_jit_unavailable && pg_yaap_jit_mode != YAAP_JIT_OFF)
	{
		const char *reason = NULL;

		pg_yaap_sync_exec_runtime_config();
		if (!pg_yaap_jit_deform_is_available(&reason, NULL))
		{
			session_warned_jit_unavailable = true;
			ereport(WARNING,
					(errmsg("pg_yaap.jit is '%s', but LLVM deform JIT is unavailable (%s); falling back to Generic deformer",
							yaap_jit_mode_name(pg_yaap_jit_mode),
							(reason != NULL && reason[0] != '\0') ? reason : "unknown reason")));
		}
	}
}

PG_FUNCTION_INFO_V1(pg_yaap_jit_available);

Datum
pg_yaap_jit_available(PG_FUNCTION_ARGS)
{
	const char *reason = NULL;
	const char *backend = NULL;

	(void) fcinfo;
	pg_yaap_sync_exec_runtime_config();
	PG_RETURN_BOOL(pg_yaap_jit_deform_is_available(&reason, &backend));
}

int
pg_yaap_runtime_dsa_tranche_id(void)
{
	return pg_yaap_compat_runtime_dsa_tranche_id();
}

void
pg_yaap_resolve_bgworker_library_path(void)
{
#if defined(__APPLE__) || defined(__linux__) || defined(HAVE_DLOPEN)
	Dl_info info;

	if (dladdr((void *) pg_yaap_resolve_bgworker_library_path, &info) != 0 &&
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
pg_yaap_register_gucs(void)
{
	DefineCustomBoolVariable("pg_yaap.enabled",
							 "Enable pg_yaap planning, EXPLAIN, and cached-plan admission for new query executions (already-open cursor portals keep their bound plan).",
							 NULL,
							 &pg_yaap_enabled,
							 true,
							 PGC_USERSET,
							 0,
							 NULL,
							 pg_yaap_assign_enabled,
							 NULL);

	DefineCustomEnumVariable("pg_yaap.routing_mode",
							 "Query routing policy ('auto' bypasses non-OLAP and catalog/table-free queries; 'force' routes all supported SELECT queries to pg_yaap).",
							 NULL,
							 &pg_yaap_routing_mode,
							 YAAP_ROUTING_AUTO,
							 yaap_routing_mode_options,
							 PGC_USERSET,
							 0,
							 NULL,
							 pg_yaap_assign_routing_mode,
							 NULL);

	DefineCustomIntVariable("pg_yaap.auto_routing_min_pages",
							"Minimum total user-relation heap pages required before routing_mode='auto' admits an analytical query (0 disables size gating).",
							NULL,
							&pg_yaap_auto_routing_min_pages,
							0,
							0,
							INT_MAX,
							PGC_USERSET,
							0,
							NULL,
							pg_yaap_assign_auto_routing_min_pages,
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
							 NULL,
							 pg_yaap_show_jit_mode);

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

	DefineCustomEnumVariable("pg_yaap.trace_mode",
							 "Execution Trace and Profiling mode ('off', 'basic', 'detail').",
							 NULL,
							 &pg_yaap_trace_mode,
							 YAAP_TRACE_OFF,
							 yaap_trace_mode_options,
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

	DefineCustomIntVariable("pg_yaap.global_memory_limit",
							"Instance-wide shared breaker memory ceiling across all concurrent YAAP queries (0 disables).",
							NULL,
							&pg_yaap_global_memory_limit_mb,
							0,
							0,
							INT_MAX / 1024,
							PGC_SUSET,
							GUC_UNIT_MB,
							pg_yaap_check_global_memory_limit,
							NULL,
							NULL);

	DefineCustomEnumVariable("pg_yaap.numeric_mode",
							 "NUMERIC precision compatibility policy ('strict' falls back to PostgreSQL when exact arbitrary-precision semantics cannot be proven; 'bounded' enables fixed-point DECIMAL acceleration on unconstrained NUMERIC).",
							 NULL,
							 &pg_yaap_numeric_mode,
							 YAAP_NUMERIC_STRICT,
							 yaap_numeric_mode_options,
							 PGC_USERSET,
							 0,
							 NULL,
							 pg_yaap_assign_numeric_mode,
							 NULL);

	pg_yaap_gucs_registered = true;
}
