#ifndef PG_YAAP_ADAPTER_POSTGRES_SCAN_COMPAT_H
#define PG_YAAP_ADAPTER_POSTGRES_SCAN_COMPAT_H

#ifdef __cplusplus
extern "C" {
#endif

#include "postgres.h"
#include "access/genam.h"
#include "access/heapam.h"
#include "access/tableam.h"
#include "nodes/tidbitmap.h"
#include "storage/bufmgr.h"
#if PG_VERSION_NUM >= 180000
#include "storage/io_worker.h"
#endif
#if PG_VERSION_NUM >= 170000
#include "storage/read_stream.h"
#endif

#if PG_VERSION_NUM >= 180000
#define PG_YAAP_READ_STREAM_SEQ_FLAGS (READ_STREAM_SEQUENTIAL | READ_STREAM_USE_BATCHING)
#define PG_YAAP_TBM_MAX_TUPLES_PER_PAGE TBM_MAX_TUPLES_PER_PAGE
#elif PG_VERSION_NUM >= 170000
#define PG_YAAP_READ_STREAM_SEQ_FLAGS READ_STREAM_SEQUENTIAL
#define PG_YAAP_TBM_MAX_TUPLES_PER_PAGE MaxHeapTuplesPerPage
#else
#define PG_YAAP_TBM_MAX_TUPLES_PER_PAGE MaxHeapTuplesPerPage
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
#elif PG_VERSION_NUM >= 180000
	return table_beginscan_bm(rel, snapshot, nkeys, key);
#else
	return table_beginscan_bm(rel, snapshot, nkeys, key, true);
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
#if PG_VERSION_NUM >= 180000 && PG_VERSION_NUM < 190000
	return index_parallelscan_estimate(indexRelation, nkeys, norderbys, snapshot,
									   false, true, max_workers);
#else
	(void) max_workers;
	return index_parallelscan_estimate(indexRelation, nkeys, norderbys, snapshot);
#endif
}

static inline void
pg_yaap_compat_index_parallelscan_initialize(Relation heapRelation,
											 Relation indexRelation,
											 Snapshot snapshot,
											 int max_workers,
											 ParallelIndexScanDesc target)
{
#if PG_VERSION_NUM >= 180000 && PG_VERSION_NUM < 190000
	index_parallelscan_initialize(heapRelation, indexRelation, snapshot,
								  false, true, max_workers, NULL, target);
#else
	(void) max_workers;
	index_parallelscan_initialize(heapRelation, indexRelation, snapshot, target);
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
#elif PG_VERSION_NUM >= 180000
	return index_beginscan_parallel(heaprel, indexrel, NULL,
									nkeys, norderbys, pscan);
#else
	return index_beginscan_parallel(heaprel, indexrel,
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
#elif PG_VERSION_NUM >= 180000
	return index_beginscan(heaprel, indexrel, snapshot, NULL,
						   nkeys, norderbys);
#else
	return index_beginscan(heaprel, indexrel, snapshot,
						   nkeys, norderbys);
#endif
}

static inline IndexScanDesc
pg_yaap_compat_index_beginscan_bitmap(Relation indexrel,
									  Snapshot snapshot,
									  int nkeys)
{
#if PG_VERSION_NUM >= 180000
	return index_beginscan_bitmap(indexrel, snapshot, NULL, nkeys);
#else
	return index_beginscan_bitmap(indexrel, snapshot, nkeys);
#endif
}

typedef struct PgYaapBitmapIter
{
#if PG_VERSION_NUM >= 180000
	bool active;
#else
	TBMSharedIterator *shared_iter;
#endif
} PgYaapBitmapIter;

static inline void
pg_yaap_compat_bitmap_iter_init(PgYaapBitmapIter *iter)
{
#if PG_VERSION_NUM >= 180000
	iter->active = false;
#else
	iter->shared_iter = NULL;
#endif
}

static inline void
pg_yaap_compat_bitmap_iter_begin(HeapScanDesc scan,
								 PgYaapBitmapIter *iter,
								 dsa_area *dsa,
								 dsa_pointer shared_tbm_dp)
{
#if PG_VERSION_NUM >= 180000
	scan->rs_base.st.rs_tbmiterator = tbm_begin_iterate(NULL, dsa, shared_tbm_dp);
	iter->active = true;
#else
	(void) scan;
	iter->shared_iter = tbm_attach_shared_iterate(dsa, shared_tbm_dp);
#endif
}

static inline void
pg_yaap_compat_bitmap_iter_end(HeapScanDesc scan, PgYaapBitmapIter *iter)
{
#if PG_VERSION_NUM >= 180000
	if (iter->active && scan != NULL && !tbm_exhausted(&scan->rs_base.st.rs_tbmiterator))
		tbm_end_iterate(&scan->rs_base.st.rs_tbmiterator);
	iter->active = false;
#else
	(void) scan;
	if (iter->shared_iter != NULL)
	{
		tbm_end_shared_iterate(iter->shared_iter);
		iter->shared_iter = NULL;
	}
#endif
}

/*
 * Fetch and pin the next heap page from the shared bitmap iterator into
 * scan->rs_cbuf.  Must be invoked inside a PG_TRY / InvokePgKernelCall guard.
 */
static inline bool
pg_yaap_compat_bitmap_next_page(HeapScanDesc scan,
								PgYaapBitmapIter *iter,
								Relation rel,
								BlockNumber *out_blockno,
								bool *out_lossy,
								bool *out_recheck,
								OffsetNumber *offsets_buf,
								int max_offsets,
								int *out_noffsets)
{
#if PG_VERSION_NUM >= 180000
	void *per_buffer_data = NULL;
	TBMIterateResult *tbmres;

	(void) iter;
	(void) rel;
	scan->rs_cbuf = read_stream_next_buffer(scan->rs_read_stream, &per_buffer_data);
	if (!BufferIsValid(scan->rs_cbuf))
		return false;

	tbmres = (TBMIterateResult *) per_buffer_data;
	*out_blockno = tbmres->blockno;
	*out_lossy = tbmres->lossy;
	*out_recheck = tbmres->recheck;
	if (!tbmres->lossy)
		*out_noffsets = tbm_extract_page_tuple(tbmres, offsets_buf, max_offsets);
	else
		*out_noffsets = 0;
	return true;
#else
	if (iter->shared_iter == NULL)
		return false;

	for (;;)
	{
		TBMIterateResult *tbmres = tbm_shared_iterate(iter->shared_iter);

		if (tbmres == NULL)
			return false;
		if (tbmres->blockno >= scan->rs_nblocks)
			continue;

		scan->rs_cbuf = ReadBufferExtended(rel, MAIN_FORKNUM, tbmres->blockno,
										   RBM_NORMAL, scan->rs_strategy);
		*out_blockno = tbmres->blockno;
		*out_lossy = (tbmres->ntuples < 0);
		*out_recheck = tbmres->recheck;
		if (tbmres->ntuples >= 0)
		{
			int n = tbmres->ntuples < max_offsets ? tbmres->ntuples : max_offsets;
			int i;

			for (i = 0; i < n; i++)
				offsets_buf[i] = tbmres->offsets[i];
			*out_noffsets = n;
		}
		else
		{
			*out_noffsets = 0;
		}
		return true;
	}
#endif
}

#ifdef __cplusplus
}
#endif

#endif /* PG_YAAP_ADAPTER_POSTGRES_SCAN_COMPAT_H */
