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

static inline void
pg_yaap_compat_heapscan_set_forward(HeapScanDesc scan)
{
#if PG_VERSION_NUM >= 170000
	scan->rs_dir = ForwardScanDirection;
#else
	(void) scan;
#endif
}

static inline bool
pg_yaap_compat_heapscan_is_forward(const HeapScanDesc scan)
{
#if PG_VERSION_NUM >= 170000
	return ScanDirectionIsForward(scan->rs_dir);
#else
	(void) scan;
	return true;
#endif
}

static inline int
pg_yaap_compat_io_combine_limit(void)
{
#if PG_VERSION_NUM >= 170000
	return io_combine_limit;
#else
	return 16;
#endif
}

static inline int
pg_yaap_compat_access_strategy_buffer_count(BufferAccessStrategy strategy)
{
#if PG_VERSION_NUM >= 160000
	return GetAccessStrategyBufferCount(strategy);
#else
	(void) strategy;
	return 0;
#endif
}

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
#elif PG_VERSION_NUM >= 170000
	return table_beginscan_bm(rel, snapshot, nkeys, key, true);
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
#elif PG_VERSION_NUM >= 180000
	return index_parallelscan_estimate(indexRelation, nkeys, norderbys, snapshot,
									   false, true, max_workers);
#elif PG_VERSION_NUM >= 170000
	(void) max_workers;
	return index_parallelscan_estimate(indexRelation, nkeys, norderbys, snapshot);
#else
	(void) nkeys;
	(void) norderbys;
	(void) max_workers;
	return index_parallelscan_estimate(indexRelation, snapshot);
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

typedef BlockNumber (*PgYaapSeqNextBlockFn)(void *private_data);

typedef struct PgYaapSeqReader
{
	HeapScanDesc scan;
	Relation	rel;
	PgYaapSeqNextBlockFn next_block_fn;
	void	   *private_data;
#if PG_VERSION_NUM >= 170000
	ReadStream *stream;
#else
	bool		active;
	BlockNumber serial_next_block;
	BlockNumber serial_remaining;
#endif
} PgYaapSeqReader;

#if PG_VERSION_NUM >= 170000
static inline BlockNumber
pg_yaap_compat_seq_read_stream_cb(ReadStream *stream,
								  void *callback_private_data,
								  void *per_buffer_data)
{
	PgYaapSeqReader *reader = (PgYaapSeqReader *) callback_private_data;
	BlockNumber nextblk;

	(void) stream;
	(void) per_buffer_data;
	nextblk = reader->next_block_fn(reader->private_data);
	if (reader->scan != NULL)
		reader->scan->rs_prefetch_block = nextblk;
	return nextblk;
}
#endif

static inline void
pg_yaap_compat_seq_reader_attach_default(PgYaapSeqReader *reader,
										 HeapScanDesc scan,
										 Relation rel)
{
	reader->scan = scan;
	reader->rel = rel;
	reader->next_block_fn = NULL;
	reader->private_data = NULL;
#if PG_VERSION_NUM >= 170000
	reader->stream = (scan != NULL) ? scan->rs_read_stream : NULL;
#else
	reader->active = (scan != NULL);
	reader->serial_next_block = (scan != NULL) ? scan->rs_startblock : 0;
	if (scan != NULL)
	{
		BlockNumber remaining = scan->rs_nblocks;
		if (scan->rs_numblocks != InvalidBlockNumber && scan->rs_numblocks < remaining)
			remaining = scan->rs_numblocks;
		reader->serial_remaining = remaining;
	}
	else
	{
		reader->serial_remaining = 0;
	}
#endif
}

static inline void
pg_yaap_compat_seq_reader_begin_parallel(PgYaapSeqReader *reader,
										 HeapScanDesc scan,
										 Relation rel,
										 PgYaapSeqNextBlockFn next_block_fn,
										 void *private_data)
{
#if PG_VERSION_NUM >= 170000
	if (scan->rs_read_stream != NULL)
	{
		read_stream_end(scan->rs_read_stream);
		scan->rs_read_stream = NULL;
	}
	scan->rs_inited = false;
	scan->rs_prefetch_block = InvalidBlockNumber;

	reader->scan = scan;
	reader->rel = rel;
	reader->next_block_fn = next_block_fn;
	reader->private_data = private_data;
	scan->rs_read_stream = read_stream_begin_relation(
		PG_YAAP_READ_STREAM_SEQ_FLAGS,
		scan->rs_strategy,
		rel,
		MAIN_FORKNUM,
		pg_yaap_compat_seq_read_stream_cb,
		reader,
		0);
	reader->stream = scan->rs_read_stream;
#else
	scan->rs_inited = false;
	reader->scan = scan;
	reader->rel = rel;
	reader->next_block_fn = next_block_fn;
	reader->private_data = private_data;
	reader->active = true;
	reader->serial_next_block = 0;
	reader->serial_remaining = 0;
#endif
}

static inline bool
pg_yaap_compat_seq_reader_is_active(const PgYaapSeqReader *reader)
{
#if PG_VERSION_NUM >= 170000
	return reader != NULL && reader->stream != NULL;
#else
	return reader != NULL && reader->active;
#endif
}

static inline Buffer
pg_yaap_compat_seq_reader_next_buffer(PgYaapSeqReader *reader)
{
#if PG_VERSION_NUM >= 170000
	return read_stream_next_buffer(reader->stream, NULL);
#else
	BlockNumber blkno;

	if (!reader->active || reader->scan == NULL || reader->rel == NULL)
		return InvalidBuffer;

	if (reader->next_block_fn != NULL)
	{
		blkno = reader->next_block_fn(reader->private_data);
	}
	else
	{
		if (reader->serial_remaining == 0 || reader->scan->rs_nblocks == 0)
			return InvalidBuffer;
		blkno = reader->serial_next_block;
		reader->serial_next_block++;
		if (reader->serial_next_block >= reader->scan->rs_nblocks)
			reader->serial_next_block = 0;
		reader->serial_remaining--;
	}

	if (blkno == InvalidBlockNumber)
		return InvalidBuffer;

	return ReadBufferExtended(reader->rel, MAIN_FORKNUM, blkno,
							  RBM_NORMAL, reader->scan->rs_strategy);
#endif
}

static inline void
pg_yaap_compat_seq_reader_end(PgYaapSeqReader *reader)
{
	if (reader == NULL)
		return;
#if PG_VERSION_NUM >= 170000
	if (reader->stream != NULL)
	{
		read_stream_end(reader->stream);
		if (reader->scan != NULL)
			reader->scan->rs_read_stream = NULL;
		reader->stream = NULL;
	}
#else
	reader->active = false;
#endif
	reader->scan = NULL;
	reader->rel = NULL;
	reader->next_block_fn = NULL;
	reader->private_data = NULL;
}

#if PG_VERSION_NUM < 180000
#define PG_YAAP_BITMAP_PREFETCH_MAX 32

typedef struct PgYaapBitmapPrefetchEntry
{
	BlockNumber		blockno;
	bool			lossy;
	bool			recheck;
	int				noffsets;
	OffsetNumber	offsets[PG_YAAP_TBM_MAX_TUPLES_PER_PAGE];
} PgYaapBitmapPrefetchEntry;
#endif

typedef struct PgYaapBitmapIter
{
#if PG_VERSION_NUM >= 180000
	bool active;
#else
	TBMSharedIterator		   *shared_iter;
	PgYaapBitmapPrefetchEntry  *prefetch_ring;
	int							ring_cap;
	int							ring_head;
	int							ring_count;
	int							prefetch_target;
	int							prefetch_max;
	bool						iter_exhausted;
#endif
} PgYaapBitmapIter;

static inline void
pg_yaap_compat_bitmap_iter_init(PgYaapBitmapIter *iter)
{
#if PG_VERSION_NUM >= 180000
	iter->active = false;
#else
	iter->shared_iter = NULL;
	iter->prefetch_ring = NULL;
	iter->ring_cap = 0;
	iter->ring_head = 0;
	iter->ring_count = 0;
	iter->prefetch_target = 0;
	iter->prefetch_max = 0;
	iter->iter_exhausted = false;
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
	int max_prefetch = effective_io_concurrency;

	(void) scan;
	iter->shared_iter = tbm_attach_shared_iterate(dsa, shared_tbm_dp);
	iter->prefetch_ring = NULL;
	iter->ring_cap = 0;
	iter->ring_head = 0;
	iter->ring_count = 0;
	iter->prefetch_target = 0;
	iter->iter_exhausted = false;
	if (max_prefetch > PG_YAAP_BITMAP_PREFETCH_MAX)
		max_prefetch = PG_YAAP_BITMAP_PREFETCH_MAX;
	iter->prefetch_max = (max_prefetch > 0) ? max_prefetch : 0;
	if (iter->prefetch_max > 0)
	{
		/* Ring holds the current head page plus up to prefetch_max lookahead pages. */
		iter->ring_cap = iter->prefetch_max + 1;
		iter->prefetch_ring = (PgYaapBitmapPrefetchEntry *)
			palloc(sizeof(PgYaapBitmapPrefetchEntry) * (size_t) iter->ring_cap);
		iter->prefetch_target = 1;
	}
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
	if (iter->prefetch_ring != NULL)
	{
		pfree(iter->prefetch_ring);
		iter->prefetch_ring = NULL;
	}
	iter->ring_cap = 0;
	iter->ring_head = 0;
	iter->ring_count = 0;
	iter->prefetch_target = 0;
	iter->prefetch_max = 0;
	iter->iter_exhausted = false;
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

	if (iter->prefetch_ring == NULL || iter->ring_cap <= 0)
	{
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
	}

	/*
	 * Fill the worker-local prefetch ring up to (1 + prefetch_target) pages
	 * and issue PrefetchBuffer() for lookahead pages, ramping prefetch_target
	 * exponentially (1 -> 2 -> 4 -> ... -> prefetch_max) so LIMIT / small
	 * scans do not over-claim pages from sibling parallel workers.
	 */
	{
		int desired = 1 + iter->prefetch_target;
		PgYaapBitmapPrefetchEntry *entry;
		BlockNumber blockno;
		bool is_lossy;
		bool needs_recheck;
		int n;
		int i;

		if (desired > iter->ring_cap)
			desired = iter->ring_cap;

		while (!iter->iter_exhausted && iter->ring_count < desired)
		{
			TBMIterateResult *tbmres = tbm_shared_iterate(iter->shared_iter);
			int tail;
			PgYaapBitmapPrefetchEntry *slot;

			if (tbmres == NULL)
			{
				iter->iter_exhausted = true;
				break;
			}
			if (tbmres->blockno >= scan->rs_nblocks)
				continue;

			tail = (iter->ring_head + iter->ring_count) % iter->ring_cap;
			slot = &iter->prefetch_ring[tail];
			slot->blockno = tbmres->blockno;
			slot->lossy = (tbmres->ntuples < 0);
			slot->recheck = tbmres->recheck;
			if (tbmres->ntuples >= 0)
			{
				int cnt = tbmres->ntuples < PG_YAAP_TBM_MAX_TUPLES_PER_PAGE
					? tbmres->ntuples : PG_YAAP_TBM_MAX_TUPLES_PER_PAGE;

				for (i = 0; i < cnt; i++)
					slot->offsets[i] = tbmres->offsets[i];
				slot->noffsets = cnt;
			}
			else
			{
				slot->noffsets = 0;
			}
			iter->ring_count++;

			if (iter->ring_count > 1)
				(void) PrefetchBuffer(rel, MAIN_FORKNUM, slot->blockno);
		}

		if (iter->ring_count == 0)
			return false;

		if (iter->prefetch_target < iter->prefetch_max)
		{
			int next_target = iter->prefetch_target * 2;
			if (next_target > iter->prefetch_max)
				next_target = iter->prefetch_max;
			iter->prefetch_target = next_target;
		}

		entry = &iter->prefetch_ring[iter->ring_head];
		blockno = entry->blockno;
		is_lossy = entry->lossy;
		needs_recheck = entry->recheck;
		n = entry->noffsets < max_offsets ? entry->noffsets : max_offsets;
		for (i = 0; i < n; i++)
			offsets_buf[i] = entry->offsets[i];
		iter->ring_head = (iter->ring_head + 1) % iter->ring_cap;
		iter->ring_count--;

		scan->rs_cbuf = ReadBufferExtended(rel, MAIN_FORKNUM, blockno,
										   RBM_NORMAL, scan->rs_strategy);
		*out_blockno = blockno;
		*out_lossy = is_lossy;
		*out_recheck = needs_recheck;
		*out_noffsets = n;
		return true;
	}
#endif
}

#ifdef __cplusplus
}
#endif

#endif /* PG_YAAP_ADAPTER_POSTGRES_SCAN_COMPAT_H */
