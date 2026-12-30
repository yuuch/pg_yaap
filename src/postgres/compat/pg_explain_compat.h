#ifndef PG_YAAP_ADAPTER_POSTGRES_EXPLAIN_COMPAT_H
#define PG_YAAP_ADAPTER_POSTGRES_EXPLAIN_COMPAT_H

#ifdef __cplusplus
extern "C" {
#endif

#include "postgres.h"
#if PG_VERSION_NUM >= 180000
#include "commands/explain_format.h"
#include "commands/explain_state.h"
#else
#include "commands/explain.h"
#endif

#ifdef __cplusplus
}
#endif

#endif /* PG_YAAP_ADAPTER_POSTGRES_EXPLAIN_COMPAT_H */
