#ifndef PG_YAAP_ADAPTER_POSTGRES_TUPDESC_COMPAT_H
#define PG_YAAP_ADAPTER_POSTGRES_TUPDESC_COMPAT_H

#ifdef __cplusplus
extern "C" {
#endif

#include "postgres.h"
#include "access/tupdesc.h"
#include "access/tupmacs.h"

#if PG_VERSION_NUM >= 180000

typedef CompactAttribute PgYaapTupleAttr;

static inline PgYaapTupleAttr *
pg_yaap_tupdesc_attr(TupleDesc desc, int attnum)
{
	return TupleDescCompactAttr(desc, attnum);
}

static inline uint8
pg_yaap_attr_alignby(const PgYaapTupleAttr *att)
{
	return att->attalignby;
}

static inline bool
pg_yaap_attr_is_notnull(const PgYaapTupleAttr *att)
{
	return att->attnullability == ATTNULLABLE_VALID;
}

static inline uint32
pg_yaap_att_align_nominal(uint32 off, const PgYaapTupleAttr *att)
{
	return (uint32) att_nominal_alignby(off, att->attalignby);
}

static inline uint32
pg_yaap_att_align_pointer(uint32 off, const PgYaapTupleAttr *att,
						  int attlen, const char *ptr)
{
	return (uint32) att_pointer_alignby(off, att->attalignby, attlen, ptr);
}

#else /* PG_VERSION_NUM < 180000 */

typedef FormData_pg_attribute PgYaapTupleAttr;

static inline PgYaapTupleAttr *
pg_yaap_tupdesc_attr(TupleDesc desc, int attnum)
{
	return TupleDescAttr(desc, attnum);
}

static inline uint8
pg_yaap_attr_alignby(const PgYaapTupleAttr *att)
{
	switch (att->attalign)
	{
		case TYPALIGN_CHAR:
			return 1;
		case TYPALIGN_SHORT:
			return ALIGNOF_SHORT;
		case TYPALIGN_INT:
			return ALIGNOF_INT;
		case TYPALIGN_DOUBLE:
			return ALIGNOF_DOUBLE;
		default:
			return 1;
	}
}

static inline bool
pg_yaap_attr_is_notnull(const PgYaapTupleAttr *att)
{
	return att->attnotnull;
}

static inline uint32
pg_yaap_att_align_nominal(uint32 off, const PgYaapTupleAttr *att)
{
	return (uint32) att_align_nominal(off, att->attalign);
}

static inline uint32
pg_yaap_att_align_pointer(uint32 off, const PgYaapTupleAttr *att,
						  int attlen, const char *ptr)
{
	return (uint32) att_align_pointer(off, att->attalign, attlen, ptr);
}

#endif /* PG_VERSION_NUM >= 180000 */

#ifdef __cplusplus
}
#endif

#endif /* PG_YAAP_ADAPTER_POSTGRES_TUPDESC_COMPAT_H */
