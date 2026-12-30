#ifndef PG_YAAP_ADAPTER_POSTGRES_SCAN_COMPAT_H
#define PG_YAAP_ADAPTER_POSTGRES_SCAN_COMPAT_H

#ifdef __cplusplus
extern "C" {
#endif

#include "postgres.h"
#include "access/genam.h"
#include "access/tableam.h"
#if PG_VERSION_NUM >= 180000
#include "storage/io_worker.h"
#endif

static inline TableScanDesc
pg_yaap_compat_table_beginscan(Relation rel, Snapshot snapshot,
							   int nkeys, ScanKeyData *key)
{
#if PG_VERSION_NUM >= 190000
	return table_beginscan(rel, snapshot, nkeys, key, 0);
#else
	return table_beginscan(rel, snapshot, nkeys, key);
#endif
}

static inline TableScanDesc
pg_yaap_compat_table_beginscan_bm(Relation rel, Snapshot snapshot,
								  int nkeys, ScanKeyData *key)
{
#if PG_VERSION_NUM >= 190000
	return table_beginscan_bm(rel, snapshot, nkeys, key, 0);
#else
	return table_beginscan_bm(rel, snapshot, nkeys, key);
#endif
}

static inline void
pg_yaap_compat_parallelscan_startblock_init(Relation rel,
											ParallelBlockTableScanWorker pbscanwork,
											ParallelBlockTableScanDesc pbscan,
											BlockNumber startblock,
											BlockNumber numblocks)
{
#if PG_VERSION_NUM >= 190000
	table_block_parallelscan_startblock_init(rel, pbscanwork, pbscan,
											 startblock, numblocks);
#else
	(void) startblock;
	(void) numblocks;
	table_block_parallelscan_startblock_init(rel, pbscanwork, pbscan);
#endif
}

static inline int
pg_yaap_compat_io_workers(void)
{
#if PG_VERSION_NUM >= 190000
	return io_max_workers;
#elif PG_VERSION_NUM >= 180000
	return io_workers;
#else
	return 0;
#endif
}

static inline Size
pg_yaap_compat_index_parallelscan_estimate(Relation indexRelation,
										   int nkeys,
										   int norderbys,
										   Snapshot snapshot,
										   int max_workers)
{
#if PG_VERSION_NUM >= 190000
	(void) max_workers;
	return index_parallelscan_estimate(indexRelation, nkeys, norderbys, snapshot);
#else
	return index_parallelscan_estimate(indexRelation, nkeys, norderbys, snapshot,
									   false, true, max_workers);
#endif
}

static inline void
pg_yaap_compat_index_parallelscan_initialize(Relation heapRelation,
											 Relation indexRelation,
											 Snapshot snapshot,
											 int max_workers,
											 ParallelIndexScanDesc target)
{
#if PG_VERSION_NUM >= 190000
	(void) max_workers;
	index_parallelscan_initialize(heapRelation, indexRelation, snapshot, target);
#else
	index_parallelscan_initialize(heapRelation, indexRelation, snapshot,
								  false, true, max_workers, NULL, target);
#endif
}

static inline IndexScanDesc
pg_yaap_compat_index_beginscan_parallel(Relation heaprel,
										Relation indexrel,
										int nkeys,
										int norderbys,
										ParallelIndexScanDesc pscan)
{
#if PG_VERSION_NUM >= 190000
	return index_beginscan_parallel(heaprel, indexrel, NULL,
									nkeys, norderbys, pscan, 0);
#else
	return index_beginscan_parallel(heaprel, indexrel, NULL,
									nkeys, norderbys, pscan);
#endif
}

static inline IndexScanDesc
pg_yaap_compat_index_beginscan(Relation heaprel,
							   Relation indexrel,
							   Snapshot snapshot,
							   int nkeys,
							   int norderbys)
{
#if PG_VERSION_NUM >= 190000
	return index_beginscan(heaprel, indexrel, snapshot, NULL,
						   nkeys, norderbys, 0);
#else
	return index_beginscan(heaprel, indexrel, snapshot, NULL,
						   nkeys, norderbys);
#endif
}

#ifdef __cplusplus
}
#endif

#endif /* PG_YAAP_ADAPTER_POSTGRES_SCAN_COMPAT_H */
