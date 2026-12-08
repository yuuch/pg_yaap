#ifndef PG_YAAP_GUC_H
#define PG_YAAP_GUC_H

#ifndef __cplusplus
#include <stdbool.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

extern bool pg_yaap_enabled;
extern bool pg_yaap_trace_hooks;
extern bool pg_yaap_trace_execution_path;
extern int pg_yaap_jit_mode;
extern char *pg_yaap_jit_provider;
extern int pg_yaap_parallel_max_workers;
extern bool pg_yaap_trace_enabled;
extern int pg_yaap_trace_buffer_mb;
extern char *pg_yaap_trace_output_dir;
extern bool pg_yaap_hash_join_partition_probe;
extern bool pg_yaap_leader_participation;
extern int pg_yaap_memory_limit_mb;
extern int pg_yaap_memory_soft_limit_mb;
extern int pg_yaap_dsa_memory_limit_mb;
extern char pg_yaap_bgworker_library_path[];

extern int pg_yaap_runtime_dsa_tranche_id(void);
extern void pg_yaap_register_gucs(void);
extern void pg_yaap_resolve_bgworker_library_path(void);

#ifdef __cplusplus
}
#endif

#endif  /* PG_YAAP_GUC_H */
