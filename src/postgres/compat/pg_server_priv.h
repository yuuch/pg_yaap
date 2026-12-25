#ifndef PG_YAAP_ADAPTER_POSTGRES_SERVER_PRIV_H
#define PG_YAAP_ADAPTER_POSTGRES_SERVER_PRIV_H

#ifdef __cplusplus
extern "C" {
#endif

#include "postgres.h"
#include "catalog/pg_authid_d.h"
#include "miscadmin.h"
#include "utils/acl.h"

static inline bool
pg_yaap_compat_can_write_server_files(void)
{
	return superuser() || has_privs_of_role(GetUserId(), ROLE_PG_WRITE_SERVER_FILES);
}

#ifdef __cplusplus
}
#endif

#endif /* PG_YAAP_ADAPTER_POSTGRES_SERVER_PRIV_H */
