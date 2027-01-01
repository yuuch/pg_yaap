#include "postgres.h"

#include "access/xact.h"
#include "commands/explain.h"
#include "postgres/compat/pg_explain_compat.h"
#include "fmgr.h"
#include "miscadmin.h"
#include "utils/builtins.h"
#include "utils/guc.h"
#include "utils/plancache.h"

#include <limits.h>
#include <string.h>

#include "pg_yaap_version.h"
#include "postgres/compat/pg_compat.h"
#include "postgres/compat/pg_yaap_guc.h"

#if defined(__APPLE__) || defined(__linux__) || defined(HAVE_DLOPEN)
#include <dlfcn.h>
#endif

bool pg_yaap_enabled = true;
int pg_yaap_routing_mode = YAAP_ROUTING_AUTO;
int pg_yaap_numeric_mode = YAAP_NUMERIC_STRICT;
int pg_yaap_jit_mode = YAAP_JIT_AUTO;
static bool pg_yaap_gucs_registered = false;
int pg_yaap_parallel_max_workers = 4;
int pg_yaap_trace_mode = YAAP_TRACE_OFF;
char *pg_yaap_trace_output_dir = NULL;
/* GUC storage is in MB so an int-valued PostgreSQL GUC can express query
 * budgets above 2GB; runtime_dsm converts these to 64-bit byte counts. */
int pg_yaap_memory_limit_mb = 256;
int pg_yaap_global_memory_limit_mb = 0;
bool pg_yaap_verify_optimizer = false;
char *pg_yaap_disabled_optimizers = NULL;
char pg_yaap_bgworker_library_path[MAXPGPATH] = "pg_yaap";

bool
pg_yaap_debug_hooks_enabled(void)
{
	return message_level_is_interesting(DEBUG2);
}

bool
pg_yaap_debug_path_enabled(void)
{
	return message_level_is_interesting(DEBUG1);
}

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
pg_yaap_assign_verify_optimizer(bool newval, void *extra)
{
	(void) extra;
	if (pg_yaap_gucs_registered && newval != pg_yaap_verify_optimizer)
		ResetPlanCache();
}

static bool
pg_yaap_check_disabled_optimizers(char **newval, void **extra, GucSource source)
{
	char bad_token[128];

	(void) extra;
	(void) source;
	if (newval == NULL || *newval == NULL || **newval == '\0')
		return true;
	bad_token[0] = '\0';
	if (!pg_yaap_validate_disabled_optimizers_csv(*newval, bad_token, sizeof(bad_token)))
	{
		GUC_check_errdetail("Unrecognized optimizer pass name \"%s\" in pg_yaap.disabled_optimizers.",
							bad_token[0] != '\0' ? bad_token : *newval);
		return false;
	}
	return true;
}

static void
pg_yaap_assign_disabled_optimizers(const char *newval, void *extra)
{
	const char *cur;
	const char *nxt;

	(void) extra;
	if (!pg_yaap_gucs_registered)
		return;
	cur = pg_yaap_disabled_optimizers != NULL ? pg_yaap_disabled_optimizers : "";
	nxt = newval != NULL ? newval : "";
	if (strcmp(cur, nxt) != 0)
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

PGDLLEXPORT Datum
pg_yaap_jit_available(PG_FUNCTION_ARGS)
{
	const char *reason = NULL;
	const char *backend = NULL;

	(void) fcinfo;
	pg_yaap_sync_exec_runtime_config();
	PG_RETURN_BOOL(pg_yaap_jit_deform_is_available(&reason, &backend));
}

PG_FUNCTION_INFO_V1(pg_yaap_version);

PGDLLEXPORT Datum
pg_yaap_version(PG_FUNCTION_ARGS)
{
	(void) fcinfo;
	ereport(NOTICE,
			(errmsg("Enjoying YAAP? A ⭐ never hurts. https://github.com/yuuch/pg_yaap")));
	PG_RETURN_TEXT_P(cstring_to_text(PG_YAAP_VERSION));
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

	DefineCustomIntVariable("pg_yaap.parallel_max_workers",
							"Maximum number of YAAP parallel workers.",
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

	DefineCustomIntVariable("pg_yaap.memory_limit",
							"Maximum shared memory reserved by a YAAP query.",
							NULL,
							&pg_yaap_memory_limit_mb,
							256,
							16,
							INT_MAX / 1024,
							PGC_USERSET,
							GUC_UNIT_MB,
							NULL,
							NULL,
							NULL);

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
							 "NUMERIC precision compatibility policy ('strict' preserves exact arbitrary-precision semantics via VARNUMERIC when fixed-point DECIMAL cannot prove exactness; 'bounded' maps unconstrained NUMERIC to fixed-point DECIMAL(18, 3)).",
							 NULL,
							 &pg_yaap_numeric_mode,
							 YAAP_NUMERIC_STRICT,
							 yaap_numeric_mode_options,
							 PGC_USERSET,
							 0,
							 NULL,
							 pg_yaap_assign_numeric_mode,
							 NULL);

	DefineCustomBoolVariable("pg_yaap.verify_optimizer",
							 "Enable per-pass logical plan invariant verification and normalization convergence assertions.",
							 NULL,
							 &pg_yaap_verify_optimizer,
							 false,
							 PGC_USERSET,
							 0,
							 NULL,
							 pg_yaap_assign_verify_optimizer,
							 NULL);

	DefineCustomStringVariable("pg_yaap.disabled_optimizers",
							   "Comma-separated list of YAAP optimizer pass names to skip ('all' disables all optimization passes).",
							   NULL,
							   &pg_yaap_disabled_optimizers,
							   "",
							   PGC_USERSET,
							   0,
							   pg_yaap_check_disabled_optimizers,
							   pg_yaap_assign_disabled_optimizers,
							   NULL);

	pg_yaap_gucs_registered = true;
}
