#pragma once

/*
 * row_store/tuple_data_ops.hpp
 *
 * Stateless row<->chunk codec + hash/match/agg-update primitives over
 * TupleDataLayout-described row buffers (fixed-width columns, INT128,
 * STRING_REF arenas, validity bitmaps, and aggregate states).
 *
 * Input chunk convention for HashAggregate sink:
 *   - layout->columns[i] sources from chunk slot `columns[i].src_col_idx`.
 *   - layout->aggregates[j] sources from chunk slot `aggregates[j].src_col_idx`.
 */

#include "row_store/tuple_data_layout.hpp"
#include "row_store/tuple_data_collection.hpp"
#include "common/pipeline_types.hpp"

#include <cstdint>

namespace yaap {
namespace core {
struct RuntimeParamTableView;
}
}

namespace pg_yaap {
namespace buffer {
struct YaapBufferSharedState;
}
namespace pipeline {

/*
 * Scatter:
 *   Write row[row_idx] of `chunk` into the row buffer at `row_ptr`, using
 *   `layout->columns` AND `layout->aggregates`. Group cols copy from
 *   `chunk.{int32,int64,double}_columns[i]`; aggregate state copies from
 *   `chunk.int64_columns[layout->column_count + a]` (matching Gather's
 *   output convention). For AVG_NUMERIC, the count tail at offset+8 is
 *   stamped to 1 so chained Gather→Scatter→Gather over Order/Output TDCs
 *   stays idempotent (count=1 means downstream Gather's sum/count divide
 *   is a no-op on an already-finalized scaled value).
 *
 * USE FOR: Order.SinkChunk, OutputSink staging — chunks produced by an
 *          upstream Gather that carry both group cols AND agg state.
 *
 * DO NOT USE FOR: HashAgg.SinkChunk — the input chunk carries only source
 *          columns (no agg slots); the upstream chunk's int64 slots in the
 *          aggregate-state index range hold src column data and would
 *          corrupt the freshly-zeroed agg state. Use ScatterGroupOnly.
 *
 * Preconditions:
 *   - row_ptr points to layout->row_width zero-filled bytes.
 *   - chunk.count > row_idx.
 *   - For each col i in 0..layout->column_count-1: columns[i].src_col_idx
 *     in chunk is < 16 (DataChunk fixed cap).
 *   - column_count + aggregate_count <= 16.
 */
void Scatter(const TupleDataLayout *layout,
             TupleDataCollection *tdc,
             uint8_t *row_ptr,
             const PipelineChunk &chunk,
             uint16_t row_idx);

/*
 * ScatterGroupOnly:
 *   Same as Scatter but writes ONLY group columns; aggregate state slots
 *   are left at their dsa_allocate0 zero values for UpdateAggregates to
 *   accumulate into. Used by HashAgg.SinkChunk where the input chunk is
 *   raw source data (qty/extprice/discount/...) and the chunk's int64
 *   slots in the [column_count, column_count + aggregate_count) range
 *   hold src column values, NOT agg state — copying them would seed the
 *   aggregate accumulator with unrelated row data.
 */
void ScatterGroupOnly(const TupleDataLayout *layout,
                      TupleDataCollection *tdc,
                      uint8_t *row_ptr,
                      const PipelineChunk &chunk,
                      uint16_t row_idx);

/*
 * Gather:
 *   Read row at `row_ptr` and write into `chunk` slot `row_idx`. Writes
 *   ALL group columns + ALL aggregate state columns into the chunk in
 *   order: chunk col `c` (c = 0..N-1) gets columns[c]; chunk col `N+a`
 *   (a = 0..M-1) gets aggregates[a].
 *
 * Preconditions:
 *   - chunk has capacity for row_idx.
 *   - layout->column_count + layout->aggregate_count <= 16.
 *   - Caller bumps chunk.count itself (Gather does NOT touch count).
 */
void Gather(const TupleDataLayout *layout,
            const TupleDataCollection *tdc,
            const uint8_t *row_ptr,
            PipelineChunk &chunk,
            uint16_t row_idx,
            dsa_area *dsa = nullptr,
            const yaap::core::RuntimeParamTableView *runtime_params = nullptr);

/*
 * GatherDense:
 *   Variant of Gather used when output chunks pack group columns contiguously
 *   at chunk slots 0..layout->column_count-1 regardless of input src_col_idx,
 *   followed by aggregates at column_count..column_count+aggregate_count-1.
 */
void GatherDense(const TupleDataLayout *layout,
                 const TupleDataCollection *tdc,
                 const uint8_t *row_ptr,
                 PipelineChunk &chunk,
                 uint16_t row_idx,
                 dsa_area *dsa = nullptr,
                 const yaap::core::RuntimeParamTableView *runtime_params = nullptr);

/*
 * HashGroup:
 *   Typed 64-bit hash over group columns (layout->columns[0..column_count-1])
 *   of chunk[row_idx]. Aggregate state columns are NOT hashed. INT32/INT64
 *   avoid byte-at-a-time hashing; DOUBLE hashes its bit representation.
 */
uint64_t HashGroup(const TupleDataLayout *layout,
                   const PipelineChunk &chunk,
                   uint16_t row_idx);

/* Column-at-a-time vectorized hashing:
 *  - HashGroupBatchLogical writes `out_hashes[0 .. chunk.logical_count() - 1]`.
 *  - HashGroupBatchPhysical writes `out_hashes[chunk.physical_row(s)]` for each
 *    active logical row `s` (matching callers that index by physical row_idx). */
void HashGroupBatchLogical(const TupleDataLayout *layout,
                           const PipelineChunk &chunk,
                           uint64_t *out_hashes);
void HashGroupBatchPhysical(const TupleDataLayout *layout,
                            const PipelineChunk &chunk,
                            uint64_t *out_hashes);
void HashGroupAndPartitionBatchPhysical(const TupleDataLayout *layout,
                                        const PipelineChunk &chunk,
                                        uint64_t *out_hashes,
                                        uint32_t *out_partitions,
                                        uint16_t *io_part_counts,
                                        uint8_t partition_shift,
                                        uint32_t partition_mask);

uint64_t HashSingleGroupInt32Value(int32_t value);
uint64_t HashSingleGroupInt64Value(int64_t value);
uint64_t HashPairGroupInt32Values(int32_t v0, int32_t v1);

/* Row-buffer variant used by HashAgg combine and AHT rehash. Must stay
 * bit-identical to HashGroup for rows produced by ScatterGroupOnly. */
uint64_t HashGroupRow(const TupleDataLayout *layout,
                      const TupleDataCollection *tdc,
                      const uint8_t *row_ptr);

/*
 * MatchGroup:
 *   Returns true iff the group columns of chunk[row_idx] equal the
 *   group columns at row_ptr. Aggregate state columns are NOT compared.
 *   Uses memcmp on the column byte ranges — equivalent to per-kind
 *   compare since v1 layouts are fixed-width and host endianness
 *   matches on Scatter.
 */
bool MatchGroup(const TupleDataLayout *layout,
                const TupleDataCollection *tdc,
                const uint8_t *row_ptr,
                const PipelineChunk &chunk,
                uint16_t row_idx);

/*
 * MatchGroupLayouts:
 *   Row-vs-chunk variant for operators whose build/probe sides may store the
 *   same logical key in different chunk slots. row_layout describes row_ptr;
 *   chunk_layout describes chunk[row_idx]. Column positions are paired by
 *   ordinal, but each side uses its own src_col_idx/offset.
 */
bool MatchGroupLayouts(const TupleDataLayout *row_layout,
                       const TupleDataCollection *tdc,
                       const uint8_t *row_ptr,
                       const TupleDataLayout *chunk_layout,
                       const PipelineChunk &chunk,
                       uint16_t row_idx);

void MatchGroupBatch(const TupleDataLayout *layout,
                     const TupleDataCollection *tdc,
                     const uint8_t *const *row_ptrs,
                     const PipelineChunk &chunk,
                     const uint16_t *row_indices,
                     uint16_t count,
                     bool *matches);

/*
 * MatchGroupRow:
 *   Row-vs-row variant of MatchGroup. Returns true iff the group columns
 *   in row_a equal the group columns in row_b. Aggregate state columns
 *   are NOT compared. Per-column typed compare on col.width bytes (same
 *   semantics as MatchGroup, just both sides are row buffers). Used by
 *   AggregateHashTable probe to compare a candidate just-Scattered row
 *   against an existing canonical row.
 */
bool MatchGroupRow(const TupleDataLayout *layout,
                   const TupleDataCollection *tdc_a,
                   const uint8_t *row_a,
                   const TupleDataCollection *tdc_b,
                   const uint8_t *row_b);

/*
 * UpdateAggregates:
 *   For each aggregate a in layout->aggregates[0..aggregate_count-1]:
 *     - SUM_INT64    : *(int64*)&row[a.offset] += chunk[a.src_col_idx][row_idx]
 *                      (input read as int64; NUMERIC carried as scaled int64
 *                      with caller-managed scale).
 *     - COUNT_STAR   : *(int64*)&row[a.offset] += 1.
 *     - COUNT_NONNULL / COUNT_DISTINCT_NONNULL:
 *                      *(int64*)&row[a.offset] += 1 for non-null input rows.
 *
 * Aggregate state is plain int64 in v1 (no Wide128 in DSA — out of scope
	 * per design §3.1). Overflow is undefined for v1; supported queries are
	 * expected to fit int64 accumulators until Wide128 widening lands at Q3+.
 *
 * Preconditions: chunk.count > row_idx; src_col_idx < 16.
 */
void UpdateAggregates(const TupleDataLayout *layout,
                      uint8_t *row_ptr,
                      const PipelineChunk &chunk,
                      uint16_t row_idx,
                      TupleDataCollection *tdc = nullptr,
                      dsa_area *dsa = nullptr,
                      buffer::YaapBufferSharedState *buffer_state = nullptr);

void UpdateAggregatesBatch(const TupleDataLayout *layout,
                           uint8_t **row_ptrs,
                           const PipelineChunk &chunk,
                           const uint16_t *row_indices,
                           uint16_t count,
                           TupleDataCollection *tdc = nullptr,
                           dsa_area *dsa = nullptr,
                           buffer::YaapBufferSharedState *buffer_state = nullptr);

void UpdateAggregatesGather(const TupleDataLayout *layout,
                            uint8_t *tdc_base,
                            uint32_t row_width,
                            const uint32_t *canonical_row_indices,
                            const PipelineChunk &chunk,
                            const uint16_t *row_indices,
                            uint16_t count,
                            TupleDataCollection *tdc = nullptr,
                            dsa_area *dsa = nullptr,
                            buffer::YaapBufferSharedState *buffer_state = nullptr);

/**
 * Column-major small-group fast path when all canonical row indices lie in
 * [0, distinct_count) with distinct_count <= 64 and chunk has no dictionaries.
 * When row_indices is nullptr, input rows are contiguous 0..count-1.
 */
void UpdateAggregatesGatherDenseSmall(const TupleDataLayout *layout,
                                      uint8_t *tdc_base,
                                      uint32_t row_width,
                                      const uint32_t *canonical_row_indices,
                                      const PipelineChunk &chunk,
                                      const uint16_t *row_indices,
                                      uint16_t count,
                                      uint32_t distinct_count,
                                      TupleDataCollection *tdc = nullptr,
                                      dsa_area *dsa = nullptr,
                                      buffer::YaapBufferSharedState *buffer_state = nullptr);

/*
 * CombineAggregates:
 *   For each aggregate a:
 *     - SUM_INT64 / COUNT_STAR / COUNT_NONNULL / COUNT_DISTINCT_NONNULL:
 *                                *(int64*)&dst_row[a.offset] +=
 *                                *(int64*)&src_row[a.offset].
 *
 * Used by HashAgg.Combine when merging per-thread local AHTs into the
 * global AHT. v1 single-mutex AHT means SinkChunk merges directly and
 * Combine is a no-op at the operator level — but this primitive lives
 * here for Q3+ when per-thread local AHTs land.
 *
 * Group columns at dst_row are assumed already equal to src_row (caller
 * verified via MatchGroup against src's group payload).
 */
void InitAggregateRowStates(const TupleDataLayout *layout, uint8_t *row_ptr);

/*
 * True when a SUM / AVG / STDDEV input of `chunk` may hold a special NUMERIC
 * value: only once the query has produced one, and only for a vector whose
 * producer has not promised the contrary.  The aggregate update entry points
 * test it once per chunk and switch from their tight loops to
 * UpdateAggregatesSpecial, a row at a time.
 */
bool DecimalAggInputMayHaveSpecial(const TupleDataLayout *layout,
                                   const PipelineChunk &chunk) noexcept;

/*
 * The aggregates of one input row for a chunk with a special SUM / AVG / STDDEV
 * input: -Infinity / Infinity / NaN go to the flags of the SUM / AVG state
 * (see kDecSumFlagNaN) and make STDDEV NaN; every other aggregate is updated as
 * UpdateAggregates does it.
 */
void UpdateAggregatesSpecial(const TupleDataLayout *layout,
                             uint8_t *row_ptr,
                             const PipelineChunk &chunk,
                             uint16_t row_idx,
                             TupleDataCollection *tdc = nullptr,
                             dsa_area *dsa = nullptr,
                             buffer::YaapBufferSharedState *buffer_state = nullptr);

/* UpdateAggregatesSpecial for one aggregate. */
void UpdateAggregateSpecial(const TupleDataLayout *layout,
                            const TdcAggregateDesc &agg,
                            uint8_t *row_ptr,
                            const PipelineChunk &chunk,
                            uint16_t row_idx,
                            TupleDataCollection *tdc,
                            dsa_area *dsa = nullptr,
                            buffer::YaapBufferSharedState *buffer_state = nullptr);

void UpdateSingleAggregateRow(const TupleDataLayout *layout,
                              const TdcAggregateDesc &agg,
                              uint8_t *row_ptr,
                              const PipelineChunk &chunk,
                              uint16_t row_idx,
                              TupleDataCollection *tdc,
                              dsa_area *dsa,
                              bool decimal_special_input,
                              buffer::YaapBufferSharedState *buffer_state = nullptr);

void InitAggListState(uint8_t *state);
void UpdateAggListState(const TupleDataLayout *layout,
                        const TdcAggregateDesc &agg,
                        uint8_t *row_ptr,
                        const PipelineChunk &chunk,
                        uint16_t row_idx,
                        dsa_area *dsa,
                        buffer::YaapBufferSharedState *buffer_state = nullptr);
void CombineAggListState(uint8_t *dst_state, uint8_t *src_state, dsa_area *dsa);
void GatherAggListState(const TupleDataLayout *layout,
                        const TdcAggregateDesc &agg,
                        const uint8_t *row_ptr,
                        PipelineChunk &chunk,
                        uint16_t out_col,
                        uint16_t row_idx,
                        dsa_area *dsa,
                        const yaap::core::RuntimeParamTableView *runtime_params = nullptr);
void FreeAggListBlocksForTdc(dsa_area *dsa,
                             const TupleDataLayout *layout,
                             TupleDataCollection *tdc,
                             buffer::YaapBufferSharedState *buffer_state = nullptr);

/*
 * An aggregate source starting a new output chunk: its DECIMAL result vectors
 * hold no special NUMERIC value unless the gather of a row writes one.
 */
void ResetAggregateOutputDecimalSpecial(const TupleDataLayout *layout,
                                        PipelineChunk &chunk) noexcept;

void UpdateGenericCallbackAgg(const TdcAggregateDesc &agg,
                              uint8_t *row_ptr,
                              const PipelineChunk &chunk,
                              uint16_t row_idx);

void GatherGenericCallbackAgg(const TdcAggregateDesc &agg,
                              const uint8_t *row_ptr,
                              PipelineChunk &chunk,
                              uint16_t out_col,
                              uint16_t row_idx);

void CombineAggregates(const TupleDataLayout *layout,
                       uint8_t *dst_row,
                       const uint8_t *src_row,
                       TupleDataCollection *dst_tdc = nullptr,
                       const TupleDataCollection *src_tdc = nullptr,
                       dsa_area *dsa = nullptr);

}  /* namespace pipeline */
}  /* namespace pg_yaap */
