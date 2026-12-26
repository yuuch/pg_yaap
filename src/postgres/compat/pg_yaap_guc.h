#ifndef PG_YAAP_GUC_H
#define PG_YAAP_GUC_H

#ifndef __cplusplus
#include <stdbool.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

#ifndef YAAP_JIT_DEFAULT_PROVIDER
#define YAAP_JIT_DEFAULT_PROVIDER "yaap_llvmjit"
#endif

#ifndef YAAP_JIT_MODE_DEFINED
#define YAAP_JIT_MODE_DEFINED
typedef enum YaapJitMode {
	YAAP_JIT_OFF = 0,
	YAAP_JIT_AUTO = 1,
	YAAP_JIT_REQUIRED = 2
} YaapJitMode;
#endif

#ifndef YAAP_TRACE_MODE_DEFINED
#define YAAP_TRACE_MODE_DEFINED
typedef enum YaapTraceMode {
	YAAP_TRACE_OFF = 0,
	YAAP_TRACE_BASIC = 1,
	YAAP_TRACE_DETAIL = 2
} YaapTraceMode;
#endif

#ifndef YAAP_ROUTING_MODE_DEFINED
#define YAAP_ROUTING_MODE_DEFINED
typedef enum YaapRoutingMode {
	YAAP_ROUTING_AUTO = 0,
	YAAP_ROUTING_FORCE = 1
} YaapRoutingMode;
#endif

#ifndef YAAP_NUMERIC_MODE_DEFINED
#define YAAP_NUMERIC_MODE_DEFINED
typedef enum YaapNumericMode {
	YAAP_NUMERIC_STRICT = 0,
	YAAP_NUMERIC_BOUNDED = 1
} YaapNumericMode;
#endif

struct ExplainState;

extern bool pg_yaap_enabled;
extern int pg_yaap_routing_mode;
extern int pg_yaap_auto_routing_min_pages;
extern int pg_yaap_numeric_mode;
extern bool pg_yaap_trace_hooks;
extern bool pg_yaap_trace_execution_path;
extern int pg_yaap_jit_mode;
extern char *pg_yaap_jit_provider;
extern int pg_yaap_parallel_max_workers;
extern int pg_yaap_trace_mode;
extern int pg_yaap_trace_buffer_mb;
extern char *pg_yaap_trace_output_dir;
extern bool pg_yaap_hash_join_partition_probe;
extern bool pg_yaap_leader_participation;
extern int pg_yaap_memory_limit_mb;
extern int pg_yaap_memory_soft_limit_mb;
extern int pg_yaap_dsa_memory_limit_mb;
extern int pg_yaap_global_memory_limit_mb;
extern char pg_yaap_bgworker_library_path[];

int pg_yaap_runtime_dsa_tranche_id(void);
void pg_yaap_register_gucs(void);
void pg_yaap_resolve_bgworker_library_path(void);
void pg_yaap_sync_exec_runtime_config(void);

bool pg_yaap_jit_deform_is_available(const char **failure_reason,
									 const char **backend_name);
void pg_yaap_jit_enter_execution(void);
void pg_yaap_jit_leave_execution(void);
void pg_yaap_jit_invalidate_cache(void);
void pg_yaap_proc_exit_release_jit_contexts(int code, Datum arg);
void pg_yaap_explain_jit_properties(struct ExplainState *es);
void pg_yaap_jit_check_required_or_error(void);
void pg_yaap_jit_warn_once_if_unavailable(void);

#ifdef __cplusplus
}
#endif

#endif  /* PG_YAAP_GUC_H */
