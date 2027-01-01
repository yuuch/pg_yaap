#include "runtime/recursive/recursive_seen_set.hpp"

#include <stdexcept>

#include "common/exec_error.hpp"
#include "row_store/tuple_data_ops.hpp"
#include "runtime/runtime_memory_budget.hpp"

namespace pg_yaap::pipeline::recursive {

RecursiveSeenSet::RecursiveSeenSet(YaapMemoryContext mcxt,
                                   const TupleDataLayout *layout,
                                   YaapShmemPtr layout_dp,
                                   ExecCtx *budget_ctx)
	: mcxt_(mcxt),
	  layout_(layout),
	  layout_dp_(layout_dp),
	  budget_ctx_(budget_ctx),
	  blocks_(PgMemoryContextAllocator<TupleDataCollection *>(mcxt)),
	  table_(PgMemoryContextAllocator<Entry>(mcxt))
{
	try
	{
		ResizeTable(1024);
	}
	catch (...)
	{
		if (budget_ctx_ != nullptr && charged_bytes_ > 0)
		{
			const uint64_t bytes = charged_bytes_;
			charged_bytes_ = 0;
			table_charged_bytes_ = 0;
			RunCleanupNoThrow([this, bytes]() {
				RuntimeReleaseExternalBytes(*budget_ctx_, bytes);
			});
		}
		throw;
	}
}

RecursiveSeenSet::~RecursiveSeenSet()
{
	if (budget_ctx_ != nullptr && charged_bytes_ > 0)
	{
		const uint64_t bytes = charged_bytes_;
		charged_bytes_ = 0;
		table_charged_bytes_ = 0;
		RunCleanupNoThrow([this, bytes]() {
			RuntimeReleaseExternalBytes(*budget_ctx_, bytes);
		});
	}
}

void
RecursiveSeenSet::ChargeBytes(uint64_t bytes, const char *what)
{
	if (budget_ctx_ == nullptr || bytes == 0)
		return;
	RuntimeAcquireExternalBytes(*budget_ctx_, bytes, what);
	charged_bytes_ += bytes;
}

bool
RecursiveSeenSet::InsertIfNovel(const PipelineChunk &chunk,
                                uint16_t chunk_row_idx,
                                TupleDataCollection **out_blk,
                                const uint8_t **out_row_ptr)
{
	const uint64_t h = HashGroup(layout_, chunk, chunk_row_idx);
	const size_t mask = table_.size() - 1u;
	size_t pos = static_cast<size_t>(h) & mask;

	for (;;)
	{
		const Entry &e = table_[pos];
		if (e.row_idx == UINT32_MAX)
			break;
		if (e.hash == h)
		{
			const auto *blk = blocks_[e.block_idx];
			const uint8_t *rp = TupleDataCollectionGetRowConst(blk, e.row_idx);
			if (MatchGroup(layout_, blk, rp, chunk, chunk_row_idx))
				return false;
		}
		pos = (pos + 1u) & mask;
	}

	const uint32_t req_heap =
		TupleDataCollectionRequiredHeapBytesForChunkRow(layout_, chunk, chunk_row_idx);
	EnsureBlockCapacity(req_heap);

	const uint32_t blk_idx = static_cast<uint32_t>(blocks_.size() - 1u);
	TupleDataCollection *blk = blocks_[blk_idx];
	uint8_t *dst_ptr = nullptr;
	const uint32_t row_idx = TupleDataCollectionAppendRow(blk, &dst_ptr);
	if (row_idx == TDC_INVALID_ROW_INDEX || dst_ptr == nullptr)
		throw std::runtime_error("pg_yaap: recursive UNION dedup block full unexpectedly");

	Scatter(layout_, blk, dst_ptr, chunk, chunk_row_idx);

	table_[pos] = Entry{h, blk_idx, row_idx};
	++size_;
	if (size_ * 10u >= table_.size() * 7u)
		ResizeTable(table_.size() * 2u);

	if (out_blk != nullptr)
		*out_blk = blk;
	if (out_row_ptr != nullptr)
		*out_row_ptr = dst_ptr;
	return true;
}

void
RecursiveSeenSet::EnsureBlockCapacity(uint32_t req_heap)
{
	if (!blocks_.empty() &&
	    TupleDataCollectionHasSpaceForAppend(blocks_.back(), req_heap))
		return;

	constexpr uint32_t kDefaultBlockRows = 4096u;
	uint32_t row_cap = kDefaultBlockRows;
	uint32_t heap_cap = TupleDataCollectionDefaultHeapCapacity(layout_, row_cap);
	if (req_heap > heap_cap / 2u)
	{
		const uint64_t wanted = static_cast<uint64_t>(req_heap) * 2u + 4096u;
		heap_cap = wanted > UINT32_MAX ? UINT32_MAX : static_cast<uint32_t>(wanted);
	}
	row_cap = TupleDataCollectionClampRowCapacity(
		row_cap, layout_->row_width, heap_cap, 1u);
	const size_t alloc_bytes = TupleDataCollectionCheckedAllocSize(
		row_cap, layout_->row_width, heap_cap);

	ChargeBytes(alloc_bytes, "recursive UNION dedup block");
	auto *blk = static_cast<TupleDataCollection *>(
		YaapMcxtAllocZero(mcxt_, alloc_bytes));
	if (blk == nullptr)
		YaapThrowError(YaapSqlState::kOutOfMemory,
		               "pg_yaap: out of memory allocating recursive UNION dedup block");
	TupleDataCollectionInit(
		blk, row_cap, layout_->row_width, layout_dp_, heap_cap);
	blocks_.push_back(blk);
}

void
RecursiveSeenSet::ResizeTable(size_t new_cap)
{
	const uint64_t new_table_bytes = static_cast<uint64_t>(new_cap) * sizeof(Entry);
	if (new_table_bytes > table_charged_bytes_)
	{
		const uint64_t delta = new_table_bytes - table_charged_bytes_;
		ChargeBytes(delta, "recursive UNION dedup hash table");
		table_charged_bytes_ = new_table_bytes;
	}
	PgVector<Entry> next{PgMemoryContextAllocator<Entry>(mcxt_)};
	next.assign(new_cap, Entry{0, 0, UINT32_MAX});
	const size_t mask = new_cap - 1u;
	for (const Entry &e : table_)
	{
		if (e.row_idx == UINT32_MAX)
			continue;
		size_t pos = static_cast<size_t>(e.hash) & mask;
		while (next[pos].row_idx != UINT32_MAX)
			pos = (pos + 1u) & mask;
		next[pos] = e;
	}
	table_.swap(next);
}

}  // namespace pg_yaap::pipeline::recursive
