#include "functions/kernels/agg_state_kernels.hpp"
#include "operators/aggregate/exec_hash_aggregate_internal.hpp"
#include "operators/aggregate/fused_preagg_jit.hpp"
#include "common/trace_probe.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"
#include "types/temporal_compare.hpp"

namespace pg_yaap {
namespace pipeline {

using namespace hash_agg_detail;

namespace {

static inline void
HashAggWriteSignedToBank(PipelineChunk &out,
                         uint16_t slot,
                         uint16_t row,
                         yaap::core::PhysicalType phys,
                         int64_t val)
{
	using yaap::core::PhysicalType;
	switch (yaap::core::CanonicalBankType(phys))
	{
		case PhysicalType::INT8:   out.uint8_col(slot)[row] = static_cast<uint8_t>(val); break;
		case PhysicalType::INT16:  out.int16_col(slot)[row] = static_cast<int16_t>(val); break;
		case PhysicalType::INT32:  out.int32_col(slot)[row] = static_cast<int32_t>(val); break;
		case PhysicalType::UINT32: out.uint32_col(slot)[row] = static_cast<uint32_t>(val); break;
		case PhysicalType::INT64:  out.int64_col(slot)[row] = val; break;
		default:
			elog(ERROR, "pg_yaap: unsupported output_phys=%u for integer min/max gather",
			     static_cast<unsigned>(phys));
	}
}

static bool
IsSingleStateAggregate(const TupleDataLayout *layout)
{
	return layout != nullptr &&
		layout->column_count == 0 &&
		layout->aggregate_count > 0 &&
		!HasAnyDistinctAgg(layout);
}

static dsa_pointer
BuildDistinctLayout(dsa_area *dsa, const TupleDataLayout *layout,
	uint16_t distinct_agg_idx)
{
	const TdcAggregateDesc &distinct_agg = layout->aggregates()[distinct_agg_idx];
	/* Distinct-key deduplication layout holds all GROUP BY columns followed by
	 * this aggregate's distinct key column(s). */
	TupleDataLayoutSpec distinct_layout{};
	TupleDataLayoutInit(&distinct_layout);
	for (uint16_t col_idx = 0; col_idx < layout->column_count; ++col_idx)
	{
		const TdcColumnDesc &col = layout->columns[col_idx];
		(void) TupleDataLayoutAppendColumn(&distinct_layout, col.kind, col.src_col_idx,
			col.pg_type_oid, col.numeric_scale, col.flags);
	}
	if (distinct_agg.distinct_col_count > 0)
	{
		const TdcAggDistinctColDesc *distinct_cols = layout->agg_distinct_cols();
		for (uint16_t k = 0; k < distinct_agg.distinct_col_count; ++k)
		{
			const TdcAggDistinctColDesc &dc =
				distinct_cols[distinct_agg.distinct_col_offset + k];
			(void) TupleDataLayoutAppendColumn(&distinct_layout, dc.col_kind,
				dc.src_col_idx, dc.pg_type_oid, dc.numeric_scale, dc.flags);
		}
	}
	else
	{
		const TdcColumnKind col_kind = PhysicalTypeToTdcKind(distinct_agg.input_phys);
		if (col_kind == TdcColumnKind::STRING_REF)
		{
			(void) TupleDataLayoutAppendColumn(&distinct_layout, TdcColumnKind::STRING_REF,
				distinct_agg.src_col_idx,
				yaap::postgres::PgEdgeCodec::PgTypeOidForLogicalType(yaap::core::LogicalType::Varchar()),
				0,
				distinct_agg.input_flags);
		}
		else
		{
			Oid oid = InvalidOid;
			if (distinct_agg.numeric_scale != 0 || col_kind == TdcColumnKind::INT128)
				oid = yaap::postgres::PgEdgeCodec::PgTypeOidForLogicalType(yaap::core::LogicalType::Decimal());
			else
			{
				using yaap::postgres::PgEdgeCodec;
				using yaap::core::LogicalType;
				switch (col_kind)
				{
					case TdcColumnKind::UINT8:   oid = PgEdgeCodec::PgTypeOidForLogicalType(LogicalType::Boolean()); break;
					case TdcColumnKind::INT16:   oid = PgEdgeCodec::PgTypeOidForLogicalType(LogicalType::Smallint()); break;
					case TdcColumnKind::INT32:   oid = PgEdgeCodec::PgTypeOidForLogicalType(LogicalType::Integer()); break;
					case TdcColumnKind::UINT32:  oid = PgEdgeCodec::PgTypeOidForLogicalType(LogicalType::UInteger()); break;
					case TdcColumnKind::FLOAT32: oid = PgEdgeCodec::PgTypeOidForLogicalType(LogicalType::Real()); break;
					case TdcColumnKind::FLOAT64: oid = PgEdgeCodec::PgTypeOidForLogicalType(LogicalType::Double()); break;
					default:                     oid = PgEdgeCodec::PgTypeOidForLogicalType(LogicalType::Bigint()); break;
				}
			}
			(void) TupleDataLayoutAppendColumn(&distinct_layout, col_kind,
				distinct_agg.src_col_idx,
				oid,
				distinct_agg.numeric_scale,
				distinct_agg.numeric_scale != 0 ? kTdcColFlagIsDecimal : 0);
		}
	}
	TupleDataLayoutSeal(&distinct_layout);
	if (layout->validity_width > 0 ||
		(distinct_agg.agg_flags & kTdcAggFlagDistinctKeepNulls) != 0 ||
		distinct_agg.distinct_col_count > 1)
		TupleDataLayoutEnableValidity(&distinct_layout);
	return SerializeTupleDataLayout(distinct_layout, dsa);
}

static void
InitDistinctGlobalPartitions(ExecCtx &ctx, HashAggSharedPayload *payload,
	const TupleDataLayout *layout)
{
	PgVector<uint16_t> distinct_indices;
	if (!CollectDistinctAggs(layout, distinct_indices))
		return;
	const uint16_t distinct_count = static_cast<uint16_t>(distinct_indices.size());
	payload->distinct_agg_count = distinct_count;
	payload->distinct_agg_indices_dp = dsa_allocate0(ctx.dsa,
		static_cast<size_t>(distinct_count) * sizeof(uint16_t));
	payload->distinct_layout_dps_dp = dsa_allocate0(ctx.dsa,
		static_cast<size_t>(distinct_count) * sizeof(dsa_pointer));
	payload->distinct_partitions_dps_dp = dsa_allocate0(ctx.dsa,
		static_cast<size_t>(distinct_count) * sizeof(dsa_pointer));
	auto *agg_indices = static_cast<uint16_t *>(
		dsa_get_address(ctx.dsa, payload->distinct_agg_indices_dp));
	auto *layout_dps = static_cast<dsa_pointer *>(
		dsa_get_address(ctx.dsa, payload->distinct_layout_dps_dp));
	auto *parts_dps = static_cast<dsa_pointer *>(
		dsa_get_address(ctx.dsa, payload->distinct_partitions_dps_dp));

	const uint32_t per_partition_groups = PartitionRowCapacity(payload->max_groups,
		payload->partition_count);
	const uint32_t workers = EffectiveWorkerCount(ctx);
	const uint32_t target_groups = (layout->column_count == 0)
		? std::max<uint32_t>(payload->max_groups, 1u << 20)
		: std::max<uint32_t>(per_partition_groups, 256u) * payload->partition_count;

	for (uint16_t d = 0; d < distinct_count; ++d)
	{
		const uint16_t distinct_agg_idx = distinct_indices[d];
		agg_indices[d] = distinct_agg_idx;
		const dsa_pointer dlayout_dp = BuildDistinctLayout(ctx.dsa, layout, distinct_agg_idx);
		const TupleDataLayout *distinct_layout = ResolveLayout(ctx.dsa, dlayout_dp);
		if (distinct_layout == nullptr)
			elog(ERROR, "pg_yaap: failed to publish global distinct aggregate layout");
		const dsa_pointer dparts_dp = dsa_allocate0(ctx.dsa,
			static_cast<size_t>(payload->partition_count) * sizeof(HashAggPartition));
		auto *parts = static_cast<HashAggPartition *>(dsa_get_address(ctx.dsa, dparts_dp));
		const uint32_t initial_rows = (layout->column_count == 0)
			? InitialPartitionRows(ctx, distinct_layout, target_groups,
				payload->partition_count, workers)
			: std::max<uint32_t>(1u, std::min(per_partition_groups, kInitialGlobalPartitionRows));
		for (uint32_t part_idx = 0; part_idx < payload->partition_count; ++part_idx)
		{
			HashAggPartition &part = parts[part_idx];
			LWLockInitialize(&part.mutex, LWTRANCHE_PARALLEL_QUERY_DSA);
			const uint32_t heap_capacity = TupleDataCollectionDefaultHeapCapacity(distinct_layout,
				initial_rows);
			part.tdc_dp = TupleDataCollectionAllocate(ctx.dsa, initial_rows,
				distinct_layout->row_width, heap_capacity);
			auto *tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
			TupleDataCollectionInit(tdc, initial_rows, distinct_layout->row_width,
				dlayout_dp, heap_capacity);
			AggregateHashTable *aht = nullptr;
			AllocAhtForTdc(ctx, part.tdc_dp, initial_rows, &part.aht_dp, &aht);
		}
		layout_dps[d] = dlayout_dp;
		parts_dps[d] = dparts_dp;
	}
	payload->distinct_layout_dp = layout_dps[0];
	payload->distinct_partitions_dp = parts_dps[0];
}

static inline void
MaterializeAggregateInputsIfEncoded(const TupleDataLayout *layout, PipelineChunk &in)
{
	if (!in.has_any_dictionary() && !in.has_any_constant())
		return;
	auto materialize_slot = [&](uint16_t slot) {
		if (slot >= kDataChunkMaxSlots)
			return;
		const uint16_t s = slot;
		if (in.has_any_dictionary_on_slot(s))
			in.materialize_dictionary_slot(s, in.count);
		if (in.is_constant(s))
			in.materialize_constant_slot(s, in.count);
	};
	const TdcAggregateDesc *aggs = layout->aggregates();
	const TdcAggOrderKeyDesc *order_keys = layout->agg_order_keys();
	const TdcAggDistinctColDesc *distinct_cols = layout->agg_distinct_cols();
	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
	{
		const TdcAggregateDesc &agg = aggs[a];
		if (agg.kind != TdcAggKind::COUNT_STAR)
			materialize_slot(agg.src_col_idx);
		materialize_slot(agg.src_col2_idx);
		materialize_slot(agg.filter_col_idx);
		materialize_slot(agg.direct_col_idx);
		for (uint16_t k = 0; k < agg.order_key_count; ++k)
			materialize_slot(order_keys[agg.order_key_offset + k].src_col_idx);
		for (uint16_t k = 0; k < agg.distinct_col_count; ++k)
			materialize_slot(distinct_cols[agg.distinct_col_offset + k].src_col_idx);
	}
}

static uint32_t
RequiredHeapBytesForChunkRows(const TupleDataLayout *layout,
							  const PipelineChunk &chunk,
							  const uint16_t *row_indices,
							  uint16_t count);

static bool
PartitionNeedsGrowForChunkBatch(const TupleDataLayout *layout,
								const TupleDataCollection *tdc,
								const PipelineChunk &chunk,
								const uint16_t *row_indices,
								uint16_t count);


static void
SinkChunkSingleState(ExecCtx &ctx,
                     HashAggLocalSinkState &local,
                     PipelineChunk &in)
{
	Assert(IsSingleStateAggregate(local.layout));

	const uint16_t logical_n = in.logical_count();
	if (logical_n == 0)
		return;

	HashAggPartition &part = local.local_partitions[0];
	TupleDataCollection *tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
	if (tdc == nullptr)
		elog(ERROR, "pg_yaap: single-state hash aggregate TDC missing");

	const uint32_t row_count = pg_atomic_read_u32(&tdc->row_count);
	if (row_count > 1)
		elog(ERROR,
			 "pg_yaap: single-state hash aggregate produced %u rows",
			 row_count);

	if (row_count == 0)
	{
		uint8_t *row_ptr = nullptr;
		const uint32_t row_idx = TupleDataCollectionAppendRow(tdc, &row_ptr);
		if (row_idx == TDC_INVALID_ROW_INDEX || row_ptr == nullptr)
			elog(ERROR, "pg_yaap: single-state hash aggregate row allocation failed");
		ScatterGroupOnly(local.layout, tdc, row_ptr, in, 0);
	}

	bool all_count_star = local.layout->aggregate_count > 0;
	const TdcAggregateDesc *aggs = local.layout->aggregates();
	for (uint16_t a = 0; a < local.layout->aggregate_count; ++a)
	{
		if (aggs[a].kind != TdcAggKind::COUNT_STAR ||
			aggs[a].filter_col_idx != UINT16_MAX)
		{
			all_count_star = false;
			break;
		}
	}
	if (all_count_star)
	{
		uint8_t *row_ptr = TupleDataCollectionGetRow(tdc, 0);
		for (uint16_t a = 0; a < local.layout->aggregate_count; ++a)
		{
			int64_t v = 0;
			const uint32_t off = aggs[a].offset;
			std::memcpy(&v, row_ptr + off, sizeof(v));
			v += static_cast<int64_t>(logical_n);
			std::memcpy(row_ptr + off, &v, sizeof(v));
		}
		SyncSegmentUsed(ctx, part, tdc);
		return;
	}

	std::array<uint32_t, PIPELINE_DEFAULT_CHUNK_SIZE> canonical_rows{};
	std::array<uint16_t, PIPELINE_DEFAULT_CHUNK_SIZE> row_indices;
	for (uint16_t s = 0; s < logical_n; ++s)
	{
		const uint16_t row_idx = in.physical_row(s);
		if (PipelineCancelRequestedEvery(ctx, s))
			return;
		row_indices[s] = row_idx;
	}

	tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
	if (tdc == nullptr)
		elog(ERROR, "pg_yaap: single-state hash aggregate TDC missing");
	if (TdcLayoutHasAnyString(local.layout))
	{
		const uint32_t req_heap = RequiredHeapBytesForChunkRows(local.layout, in,
			row_indices.data(), logical_n);
		while (!TupleDataCollectionHasSpaceForAppend(tdc, req_heap))
		{
			GrowLocalTdc(ctx, local.layout, local.layout_dp, part, req_heap);
			tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
			if (tdc == nullptr)
				elog(ERROR, "pg_yaap: single-state hash aggregate TDC missing after grow");
		}
	}
	UpdateAggregatesGather(local.layout,
		tdc->rows,
		tdc->row_width,
		canonical_rows.data(),
		in,
		row_indices.data(),
		logical_n,
		tdc,
		ctx.dsa,
		ResolveBufferState(ctx));
	SyncSegmentUsed(ctx, part, tdc);
}

static SinkResultType
SinkChunkDistinctCountShared(ExecCtx &ctx, HashAggLocalSinkState &local,
	HashAggGlobalSinkState &global, PipelineChunk &in)
{
	if (global.distinct_agg_count == 0 ||
		global.distinct_partitions_list.size() < global.distinct_agg_count ||
		global.distinct_layouts.size() < global.distinct_agg_count)
		elog(ERROR, "pg_yaap: shared DISTINCT aggregate state is not initialized");
	std::array<uint64_t, PIPELINE_DEFAULT_CHUNK_SIZE> hashes;
	std::array<uint32_t, PIPELINE_DEFAULT_CHUNK_SIZE> partitions;
	std::array<uint16_t, PIPELINE_DEFAULT_CHUNK_SIZE> rows;
	std::array<AggregateHashTableBatchProbeInput, PIPELINE_DEFAULT_CHUNK_SIZE> inputs;
	std::array<AggregateHashTableBatchProbeResult, PIPELINE_DEFAULT_CHUNK_SIZE> results;
	std::array<uint16_t, PIPELINE_DEFAULT_CHUNK_SIZE> distinct_rows;
	std::array<uint32_t, PIPELINE_DEFAULT_CHUNK_SIZE> group_rows;
	std::array<AggregateHashTableBatchProbeInput, PIPELINE_DEFAULT_CHUNK_SIZE> distinct_inputs;
	std::array<AggregateHashTableBatchProbeResult, PIPELINE_DEFAULT_CHUNK_SIZE> distinct_results;

	const uint16_t logical_n = in.logical_count();
	if (PipelineCancelRequested(ctx))
		return SinkResultType::FINISHED;
	HashGroupAndPartitionBatchPhysical(local.layout, in, hashes.data(),
		partitions.data(), nullptr,
		static_cast<uint8_t>(local.partition_shift), local.partition_mask);

	for (uint32_t part_idx = 0; part_idx < local.partition_count; ++part_idx)
	{
		uint16_t count = 0;
		for (uint16_t s = 0; s < logical_n; ++s)
		{
			const uint16_t row_idx = in.physical_row(s);
			if (partitions[row_idx] == part_idx)
				rows[count++] = row_idx;
		}
		if (count == 0)
			continue;

		HashAggPartition &group_part = global.partitions[part_idx];
		::pg_yaap::pipeline::YaapLWLockAcquireTraced(&group_part.mutex, LW_EXCLUSIVE, ::pg_yaap::pipeline::YaapTraceLockSite::HASH_AGGREGATE);
		PG_TRY();
		{
			yaap::postgres::InvokeWithCppToPgBridge([&]() {
			TupleDataCollection *group_tdc = ResolveTdc(ctx.dsa, group_part.tdc_dp);
			if (group_tdc == nullptr)
				elog(ERROR, "pg_yaap: shared distinct group TDC is missing");
			while (PartitionNeedsGrowForChunkBatch(local.layout, group_tdc,
				in, rows.data(), count))
			{
				GrowTdcForPartition(ctx, global.layout_dp, local.layout, group_part,
					RequiredHeapBytesForChunkRows(local.layout, in, rows.data(), count),
					count);
				group_tdc = ResolveTdc(ctx.dsa, group_part.tdc_dp);
			}
			for (uint16_t i = 0; i < count; ++i)
			{
				inputs[i].row_idx = rows[i];
				inputs[i].hash = hashes[rows[i]];
			}
			AggregateHashTableFindOrInsertBatch(ResolveAht(ctx.dsa, group_part.aht_dp),
				group_tdc, local.layout, in, inputs.data(), count, results.data());
			if (AggregateHashTableShouldResize(ResolveAht(ctx.dsa, group_part.aht_dp), group_tdc))
				ResizeAhtForTdc(ctx, group_part.tdc_dp, group_tdc, local.layout, &group_part.aht_dp);

			const bool decimal_special_input = DecimalAggInputMayHaveSpecial(local.layout, in);
			/* Update all non-distinct aggregates on the canonical group rows. */
			if (local.layout->aggregate_count > global.distinct_agg_count)
			{
				group_tdc = ResolveTdc(ctx.dsa, group_part.tdc_dp);
				for (uint16_t i = 0; i < count; ++i)
				{
					uint8_t *row_ptr = group_tdc->rows +
						static_cast<size_t>(results[i].canonical_row_idx) * group_tdc->row_width;
					const uint16_t r = results[i].row_idx;
					const TdcAggregateDesc *aggs = local.layout->aggregates();
					for (uint16_t a = 0; a < local.layout->aggregate_count; ++a)
					{
						const TdcAggregateDesc &agg = aggs[a];
						if (IsDistinctAggregate(agg))
							continue;
						UpdateSingleAggregateRow(local.layout, agg, row_ptr, in, r,
							group_tdc, ctx.dsa, decimal_special_input,
							ResolveBufferState(ctx));
					}
				}
			}

			const TdcAggregateDesc *local_aggs = local.layout->aggregates();
			const TdcAggDistinctColDesc *local_distinct_cols = local.layout->agg_distinct_cols();
			for (uint16_t d = 0; d < global.distinct_agg_count; ++d)
			{
				const TdcAggregateDesc &distinct_agg = local_aggs[global.distinct_agg_indices[d]];
				const TupleDataLayout *d_layout = global.distinct_layouts[d];
				const dsa_pointer d_layout_dp = global.distinct_layout_dps[d];
				HashAggPartition &distinct_part = global.distinct_partitions_list[d][part_idx];
				const bool keep_nulls = (distinct_agg.agg_flags & kTdcAggFlagDistinctKeepNulls) != 0;
				const bool is_string_agg = (distinct_agg.kind == TdcAggKind::LIST_AGG &&
											distinct_agg.list_subkind == TdcListAggSubkind::STRING_AGG);
				uint16_t distinct_count = 0;
				for (uint16_t i = 0; i < count; ++i)
				{
					const uint16_t row_idx = results[i].row_idx;
					if (distinct_agg.filter_col_idx != UINT16_MAX)
					{
						const uint16_t fs = distinct_agg.filter_col_idx;
						if (in.is_null(fs, row_idx))
							continue;
						const uint8_t fv = in.get_uint8(fs, row_idx);
						if (fv == 0)
							continue;
					}
					if (!keep_nulls)
					{
						if (is_string_agg)
						{
							if (in.is_null(distinct_agg.src_col_idx, row_idx))
								continue;
						}
						else if (distinct_agg.distinct_col_count > 0)
						{
							bool any_null = false;
							for (uint16_t k = 0; k < distinct_agg.distinct_col_count; ++k)
							{
								const uint16_t slot =
									local_distinct_cols[distinct_agg.distinct_col_offset + k].src_col_idx;
								if (in.is_null(slot, row_idx))
								{
									any_null = true;
									break;
								}
							}
							if (any_null)
								continue;
						}
						else if (in.is_null(distinct_agg.src_col_idx, row_idx))
						{
							continue;
						}
					}
					distinct_rows[distinct_count] = row_idx;
					group_rows[distinct_count] = results[i].canonical_row_idx;
					distinct_inputs[distinct_count].row_idx = row_idx;
					distinct_inputs[distinct_count].hash = HashGroup(d_layout, in, row_idx);
					++distinct_count;
				}
				if (distinct_count > 0)
				{
					TupleDataCollection *distinct_tdc = ResolveTdc(ctx.dsa, distinct_part.tdc_dp);
					if (distinct_tdc == nullptr)
						elog(ERROR, "pg_yaap: shared distinct-key TDC is missing");
					while (PartitionNeedsGrowForChunkBatch(d_layout, distinct_tdc,
						in, distinct_rows.data(), distinct_count))
					{
						GrowTdcForPartition(ctx, d_layout_dp, d_layout,
							distinct_part,
							RequiredHeapBytesForChunkRows(d_layout, in,
								distinct_rows.data(), distinct_count),
							distinct_count);
						distinct_tdc = ResolveTdc(ctx.dsa, distinct_part.tdc_dp);
					}
					ResizeAhtForTdc(ctx, distinct_part.tdc_dp, distinct_tdc,
						d_layout, &distinct_part.aht_dp, distinct_count);
					AggregateHashTableFindOrInsertBatch(ResolveAht(ctx.dsa, distinct_part.aht_dp),
						distinct_tdc, d_layout, in, distinct_inputs.data(),
						distinct_count, distinct_results.data());
					if (AggregateHashTableShouldResize(ResolveAht(ctx.dsa, distinct_part.aht_dp), distinct_tdc))
						ResizeAhtForTdc(ctx, distinct_part.tdc_dp, distinct_tdc,
							d_layout, &distinct_part.aht_dp);

					group_tdc = ResolveTdc(ctx.dsa, group_part.tdc_dp);
					for (uint16_t i = 0; i < distinct_count; ++i)
					{
						if (!distinct_results[i].inserted)
							continue;
						uint8_t *row_ptr = group_tdc->rows +
							static_cast<size_t>(group_rows[i]) * group_tdc->row_width;
						if (distinct_agg.kind == TdcAggKind::COUNT_DISTINCT_NONNULL)
						{
							int64_t cur = 0;
							std::memcpy(&cur, row_ptr + distinct_agg.offset, sizeof(int64_t));
							cur += 1;
							std::memcpy(row_ptr + distinct_agg.offset, &cur, sizeof(int64_t));
						}
						else
						{
							UpdateSingleAggregateRow(local.layout, distinct_agg, row_ptr, in,
								distinct_rows[i], group_tdc, ctx.dsa, decimal_special_input,
								ResolveBufferState(ctx));
						}
					}
				}
			}
			});
		}
		PG_CATCH();
		{
			LWLockRelease(&group_part.mutex);
			PG_RE_THROW();
		}
		PG_END_TRY();
		LWLockRelease(&group_part.mutex);
	}
	return SinkResultType::NEED_MORE_INPUT;
}

static uint32_t
RequiredHeapBytesForChunkRows(const TupleDataLayout *layout,
                              const PipelineChunk &chunk,
                              const uint16_t *row_indices,
                              uint16_t count)
{
	uint64_t required = 0;
	for (uint16_t i = 0; i < count; ++i)
		required += TupleDataCollectionRequiredHeapBytesForChunkRow(layout, chunk, row_indices[i]);
	return required > UINT32_MAX ? UINT32_MAX : static_cast<uint32_t>(required);
}

static bool
PartitionNeedsGrowForChunkBatch(const TupleDataLayout *layout,
                                const TupleDataCollection *tdc,
                                const PipelineChunk &chunk,
                                const uint16_t *row_indices,
                                uint16_t count)
{
	if (tdc == nullptr)
		return true;
	const uint32_t row_count = pg_atomic_read_u32(
		const_cast<pg_atomic_uint32 *>(&tdc->row_count));
	if (static_cast<uint64_t>(row_count) + count > tdc->row_capacity)
		return true;
	if (!TdcLayoutHasAnyString(layout))
		return false;
	return !TupleDataCollectionHasSpaceForAppend(tdc,
		RequiredHeapBytesForChunkRows(layout, chunk, row_indices, count));
}

static bool
CanBatchGatherDenseOutput(const TupleDataLayout *layout)
{
	if (layout == nullptr || layout->validity_width != 0)
		return false;
	for (uint16_t i = 0; i < layout->column_count; ++i)
	{
		if (layout->columns[i].kind == TdcColumnKind::STRING_REF)
			return false;
	}
	const TdcAggregateDesc *aggs = layout->aggregates();
	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
	{
		const TdcAggKind kind = aggs[a].kind;
		if (kind == TdcAggKind::AVG_NUMERIC ||
			kind == TdcAggKind::STDDEV_SAMP ||
			kind == TdcAggKind::STDDEV_POP ||
			kind == TdcAggKind::VAR_SAMP ||
			kind == TdcAggKind::VAR_POP ||
			kind == TdcAggKind::MIN_INT128 ||
			kind == TdcAggKind::MAX_INT128 ||
			kind == TdcAggKind::MIN_STRING ||
			kind == TdcAggKind::MAX_STRING ||
			kind == TdcAggKind::COUNT_DISTINCT_NONNULL ||
			kind == TdcAggKind::GENERIC_CALLBACK ||
			kind == TdcAggKind::LIST_AGG)
			return false;
	}
	return true;
}

static void
GatherDenseAggregateOutputBatch(const TupleDataLayout *layout,
								const TupleDataCollection *tdc,
								uint32_t start_row,
								uint16_t batch_count,
								PipelineChunk &chunk,
								uint16_t out_row_base)
{
	if (batch_count == 0)
		return;
	const uint32_t row_width = tdc->row_width;
	const uint8_t *const base = TupleDataCollectionGetRowConst(tdc, start_row);

	for (uint16_t c = 0; c < layout->column_count; ++c)
	{
		if (auto *vm = chunk.try_validity(c))
			vm->set_range_valid(out_row_base, batch_count);
		const TdcColumnDesc &col = layout->columns[c];
		const uint8_t *p = base + col.offset;
		switch (col.kind)
		{
			case TdcColumnKind::UINT8:
			{
				uint8_t *const dst = &chunk.uint8_col(c)[out_row_base];
				for (uint16_t r = 0; r < batch_count; ++r, p += row_width)
					dst[r] = *p;
				break;
			}
			case TdcColumnKind::INT16:
			{
				int16_t *const dst = &chunk.int16_col(c)[out_row_base];
				for (uint16_t r = 0; r < batch_count; ++r, p += row_width)
					std::memcpy(&dst[r], p, sizeof(int16_t));
				break;
			}
			case TdcColumnKind::INT32:
			{
				int32_t *const dst = &chunk.int32_col(c)[out_row_base];
				for (uint16_t r = 0; r < batch_count; ++r, p += row_width)
					std::memcpy(&dst[r], p, sizeof(int32_t));
				break;
			}
			case TdcColumnKind::UINT32:
			{
				uint32_t *const dst = &chunk.uint32_col(c)[out_row_base];
				for (uint16_t r = 0; r < batch_count; ++r, p += row_width)
					std::memcpy(&dst[r], p, sizeof(uint32_t));
				break;
			}
			case TdcColumnKind::INT64:
			{
				int64_t *const dst = &chunk.int64_col(c)[out_row_base];
				for (uint16_t r = 0; r < batch_count; ++r, p += row_width)
					std::memcpy(&dst[r], p, sizeof(int64_t));
				break;
			}
			case TdcColumnKind::INT128:
			{
				NumericWideInt *const dst = &chunk.int128_col(c)[out_row_base];
				for (uint16_t r = 0; r < batch_count; ++r, p += row_width)
					std::memcpy(&dst[r], p, sizeof(NumericWideInt));
				break;
			}
			case TdcColumnKind::FLOAT32:
			{
				float *const dst = &chunk.float32_col(c)[out_row_base];
				for (uint16_t r = 0; r < batch_count; ++r, p += row_width)
					std::memcpy(&dst[r], p, sizeof(float));
				break;
			}
			case TdcColumnKind::FLOAT64:
			{
				double *const dst = &chunk.double_col(c)[out_row_base];
				for (uint16_t r = 0; r < batch_count; ++r, p += row_width)
					std::memcpy(&dst[r], p, sizeof(double));
				break;
			}
			case TdcColumnKind::STRING_REF:
				break;
		}
	}

	const TdcAggregateDesc *aggs = layout->aggregates();
	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
	{
		const TdcAggregateDesc &agg = aggs[a];
		const uint16_t out_col = static_cast<uint16_t>(layout->column_count + a);
		const uint8_t *p = base + agg.offset;
		switch (agg.kind)
		{
			case TdcAggKind::SUM_INT64:
			{
				int64_t *const dst = &chunk.int64_col(out_col)[out_row_base];
				for (uint16_t r = 0; r < batch_count; ++r, p += row_width)
				{
					int64_t sum = 0;
					int64_t cnt = 0;
					std::memcpy(&sum, p, sizeof(sum));
					std::memcpy(&cnt, p + 8, sizeof(cnt));
					const uint16_t out_row = static_cast<uint16_t>(out_row_base + r);
					if (cnt != 0)
					{
						dst[r] = sum;
						chunk.set_valid(out_col, out_row);
					}
					else
					{
						dst[r] = 0;
						chunk.set_null(out_col, out_row);
					}
				}
				break;
			}
			case TdcAggKind::SUM_NUMERIC:
			{
				NumericWideInt *const dst = &chunk.int128_col(out_col)[out_row_base];
				for (uint16_t r = 0; r < batch_count; ++r, p += row_width)
				{
					bool has_val = false;
					bool is_special = false;
					NumericWideInt sum = WideIntFromInt64(0);
					if (!yaap::core::agg_kernels::DecimalSumStateOps::TryFinalizeSum(
							p, has_val, is_special, sum))
						ereport(ERROR,
								(errcode(ERRCODE_NUMERIC_VALUE_OUT_OF_RANGE),
								 errmsg("numeric value out of range for 128-bit decimal")));
					const uint16_t out_row = static_cast<uint16_t>(out_row_base + r);
					if (has_val)
					{
						if (is_special)
							chunk.set_dec_may_have_special(out_col);
						dst[r] = sum;
						chunk.set_valid(out_col, out_row);
					}
					else
					{
						dst[r] = WideIntFromInt64(0);
						chunk.set_null(out_col, out_row);
					}
				}
				break;
			}
			case TdcAggKind::MIN_INT64:
			case TdcAggKind::MAX_INT64:
			{
				for (uint16_t r = 0; r < batch_count; ++r, p += row_width)
				{
					int64_t v = 0;
					const uint16_t out_row = static_cast<uint16_t>(out_row_base + r);
					if (!yaap::core::agg_kernels::Int64MinMaxOps::FinalizeWithFlag(p, v))
					{
						HashAggWriteSignedToBank(chunk, out_col, out_row, agg.output_phys, 0);
						chunk.set_null(out_col, out_row);
					}
					else
					{
						HashAggWriteSignedToBank(chunk, out_col, out_row, agg.output_phys, v);
						chunk.set_valid(out_col, out_row);
					}
				}
				break;
			}
			case TdcAggKind::MIN_NUMERIC:
			case TdcAggKind::MAX_NUMERIC:
			{
				const bool is_max = (agg.kind == TdcAggKind::MAX_NUMERIC);
				for (uint16_t r = 0; r < batch_count; ++r, p += row_width)
				{
					int64_t v = 0;
					const uint16_t out_row = static_cast<uint16_t>(out_row_base + r);
					if (!yaap::core::agg_kernels::Int64MinMaxOps::FinalizeSentinel(p, is_max, v))
					{
						HashAggWriteSignedToBank(chunk, out_col, out_row, agg.output_phys, 0);
						chunk.set_null(out_col, out_row);
					}
					else
					{
						HashAggWriteSignedToBank(chunk, out_col, out_row, agg.output_phys, v);
						if (yaap::core::IsDecimalSpecial(v))
							chunk.set_dec_may_have_special(out_col);
						chunk.set_valid(out_col, out_row);
					}
				}
				break;
			}
			default:
			{
				int64_t *const dst = &chunk.int64_col(out_col)[out_row_base];
				if (auto *vm = chunk.try_validity(out_col))
					vm->set_range_valid(out_row_base, batch_count);
				for (uint16_t r = 0; r < batch_count; ++r, p += row_width)
				{
					int64_t v = 0;
					std::memcpy(&v, p, sizeof(v));
					dst[r] = v;
				}
				break;
			}
		}
	}
}

}  /* namespace */

SinkTaskPlan
ExecHashAggregate::GetCombineTaskPlan(ExecCtx &ctx, uint32_t run_tasks) const
{
	dsa_pointer payload_dp = LoadSharedPayloadFromDescriptor(this);
	if (!DsaPointerIsValid(payload_dp))
		elog(ERROR, "pg_yaap: hash aggregate payload missing during COMBINE scheduling");
	auto *payload = static_cast<HashAggSharedPayload *>(dsa_get_address(ctx.dsa, payload_dp));
	return {payload->partition_count, run_tasks, true};
}

int
ExecHashAggregate::MaxThreads(ExecCtx &ctx) const
{
	const uint32_t workers = EffectiveWorkerCount(ctx);
	/* When acting as a finalized source, cap task fan-out to partition_count
	 * so single-partition (e.g. scalar/perfect-hash) sources don't wake idle
	 * workers. Sink fan-out always honors EffectiveWorkerCount(ctx). */
	if (type() == ExecOperatorType::HASH_AGGREGATE)
	{
		const dsa_pointer payload_dp = DsaPointerIsValid(shared_payload_dp_)
			? shared_payload_dp_
			: LoadSharedPayloadFromDescriptor(this);
		const HashAggSharedPayload *payload = ResolvePayload(ctx.dsa, payload_dp);
		if (payload != nullptr && payload->finalized && payload->partition_count > 0)
			return static_cast<int>(std::max(1u, std::min(workers, payload->partition_count)));
	}
	return static_cast<int>(workers);
}

dsa_pointer
ExecHashAggregate::ResolveSharedPayloadDp() const
{
	return DsaPointerIsValid(shared_payload_dp_)
		? shared_payload_dp_
		: LoadSharedPayloadFromDescriptor(this);
}

void
ExecHashAggregate::InitializeSharedSinkState(ExecCtx &ctx)
{
	const dsa_pointer layout_dp = layout_dp_;
	const TupleDataLayout *layout = layout_;
	if (layout == nullptr || !DsaPointerIsValid(layout_dp))
		elog(ERROR, "pg_yaap: hash aggregate missing TupleDataLayout");

	dsa_pointer shared_payload_dp = ResolveSharedPayloadDp();
	HashAggSharedPayload *payload = ResolvePayload(ctx.dsa, shared_payload_dp);
	const bool needs_init =
		payload == nullptr ||
		!DsaPointerIsValid(payload->partitions_dp) ||
		payload->partition_count == 0;
	if (!needs_init)
		return;

	uint32_t max_groups = max_groups_ > 0 ? max_groups_ : 256;
	const bool use_single_state = IsSingleStateAggregate(layout);
	const uint32_t workers = EffectiveWorkerCount(ctx);
	if (use_single_state)
		max_groups = 1;
	const bool has_any_distinct = HasAnyDistinctAgg(layout);
	const bool single_count_distinct_fast = IsSingleCountDistinctFastPath(layout);
	const bool high_card_fixed = (!has_any_distinct &&
		max_groups >= 350000u &&
		!TdcLayoutHasAnyString(layout) &&
		!TdcLayoutHasListAgg(layout) &&
		workers >= 4u);
	const uint32_t max_parts = high_card_fixed ? 128u :
		((max_groups >= 200000u || has_any_distinct ||
		  (max_groups >= 32768u && TdcLayoutHasAnyString(layout))) ? 64u : 32u);
	const uint32_t min_parts = high_card_fixed ? 128u :
		((!has_any_distinct &&
		  (max_groups >= 200000u ||
		   (max_groups >= 32768u && TdcLayoutHasAnyString(layout)))) ? 64u : 1u);
	const bool ungrouped_shared_distinct =
		(layout->column_count == 0 && has_any_distinct && !single_count_distinct_fast);
	const uint32_t partition_count =
		(use_single_state || ungrouped_shared_distinct) ? 1u :
		std::max(min_parts, std::min(max_parts,
			HashAggChoosePartitionCount(workers, layout->row_width)));
	const uint32_t per_partition_groups = PartitionRowCapacity(max_groups, partition_count);
	const uint32_t initial_global_partition_rows = InitialPartitionRows(ctx, layout,
		max_groups, partition_count, workers);

	if (!DsaPointerIsValid(shared_payload_dp))
		shared_payload_dp = dsa_allocate0(ctx.dsa, sizeof(HashAggSharedPayload));
	payload = ResolvePayload(ctx.dsa, shared_payload_dp);
	payload->layout_dp = layout_dp;
	payload->partition_count = partition_count;
	payload->partition_mask = partition_count - 1u;
	payload->max_groups = max_groups;
	payload->local_state_slot_count = workers;
	payload->finalized = false;
	pg_atomic_init_u32(&payload->source_partition_next, 0);
	payload->partitions_dp = dsa_allocate0(ctx.dsa,
		static_cast<size_t>(partition_count) * sizeof(HashAggPartition));
	payload->local_partitions_registry_dp = dsa_allocate0(ctx.dsa,
		static_cast<size_t>(payload->local_state_slot_count) * sizeof(dsa_pointer));
	payload->local_bypass_slabs_dp = dsa_allocate0(ctx.dsa,
		static_cast<size_t>(payload->local_state_slot_count) * sizeof(dsa_pointer));
	payload->publication_dp = InvalidDsaPointer;
	pg_atomic_init_u32(&payload->combine_partitions_done, 0);
	pg_atomic_init_u32(&payload->distinct_saw_input, 0);
	HashAggPartition *partitions = ResolvePartitions(ctx.dsa, payload);
	auto *registry = ResolveLocalRegistry(ctx.dsa, payload);
	auto *bypass_slabs = ResolveLocalBypassSlabs(ctx.dsa, payload);
	for (uint32_t slot = 0; slot < payload->local_state_slot_count; ++slot)
	{
		registry[slot] = InvalidDsaPointer;
		if (bypass_slabs != nullptr)
			bypass_slabs[slot] = InvalidDsaPointer;
	}

	uint32_t global_aht_init_rows = initial_global_partition_rows;
	if (auto *budget = ResolveBufferState(ctx);
		budget != nullptr && budget->hard_limit > 0 && partition_count > 0)
	{
		const uint64_t aht_budget_divisor = max_groups >= 10000000u ? 8u : 32u;
		const uint32_t aht_cap_rows = max_groups >= 10000000u ? 524288u : 131072u;
		const uint64_t per_part_aht_budget =
			std::max<uint64_t>(AggregateHashTableAllocSize(32u),
				(budget->hard_limit / aht_budget_divisor) / partition_count);
		uint32_t capped = std::min<uint32_t>(per_partition_groups, aht_cap_rows);
		while (capped > initial_global_partition_rows &&
			   AggregateHashTableAllocSize(AggregateHashTableChooseCapacity(capped)) > per_part_aht_budget)
			capped >>= 1;
		if (capped > global_aht_init_rows)
			global_aht_init_rows = capped;
	}
	const bool prefer_large_arena = (max_groups >= 200000u && partition_count <= 64u);

	for (uint32_t part_idx = 0; part_idx < partition_count; ++part_idx)
	{
		HashAggPartition &part = partitions[part_idx];
		LWLockInitialize(&part.mutex, LWTRANCHE_PARALLEL_QUERY_DSA);
		if (!has_any_distinct && TryInitSegmentBackedTdc(ctx, part, layout_dp, layout,
							partition_count, initial_global_partition_rows, true, prefer_large_arena))
		{
			AggregateHashTable *aht = nullptr;
			AllocAhtForTdc(ctx, part.tdc_dp, global_aht_init_rows,
					   &part.aht_dp, &aht);
			if (TdcLayoutHasAnyString(layout) || TdcLayoutHasListAgg(layout))
				AggregateHashTableEnableSegmentRefs(ctx.dsa, aht, initial_global_partition_rows);
			continue;
		}
		const uint32_t heap_capacity = TupleDataCollectionDefaultHeapCapacity(layout,
			initial_global_partition_rows);
		part.tdc_dp = TupleDataCollectionAllocate(ctx.dsa,
			initial_global_partition_rows,
			layout->row_width,
			heap_capacity);
		auto *tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
		TupleDataCollectionInit(tdc,
			initial_global_partition_rows,
			layout->row_width,
			layout_dp,
			heap_capacity);
		AggregateHashTable *aht = nullptr;
		AllocAhtForTdc(ctx, part.tdc_dp, initial_global_partition_rows, &part.aht_dp, &aht);
	}
	InitDistinctGlobalPartitions(ctx, payload, layout);
	if (!has_any_distinct && CanUseSegmentBackedLocalTdc(layout, partition_count) &&
		SegmentBackingFits(ctx, layout, per_partition_groups))
	{
		auto *buffer_state = ResolveBufferState(ctx);
		if (buffer_state != nullptr && DsaPointerIsValid(ctx.control->shared_segment_arena_root))
			payload->publication_dp = buffer::YaapSegmentPublicationDirectoryCreate(
				ctx.dsa, buffer_state, 1, partition_count, workers);
	}
	StoreSharedPayloadOnDescriptor(this, shared_payload_dp);
}

std::unique_ptr<GlobalSinkState>
ExecHashAggregate::GetGlobalSinkState(ExecCtx &ctx)
{
	auto state = std::make_unique<HashAggGlobalSinkState>();
	state->dsa = ctx.dsa;
	state->layout_dp = layout_dp_;
	state->layout = layout_;
	state->shared_payload_dp = ResolveSharedPayloadDp();
	state->max_groups = max_groups_ > 0 ? max_groups_ : 256;
	state->payload = ResolvePayload(ctx.dsa, state->shared_payload_dp);
	state->partitions = ResolvePartitions(ctx.dsa, state->payload);
	state->partition_count = state->payload != nullptr ? state->payload->partition_count : 0;

	if (state->layout == nullptr)
		elog(ERROR, "pg_yaap: hash aggregate missing TupleDataLayout");
	if (state->payload != nullptr && state->payload->distinct_agg_count > 0)
	{
		const uint16_t dc = state->payload->distinct_agg_count;
		state->distinct_agg_count = dc;
		state->distinct_agg_indices.resize(dc);
		state->distinct_layout_dps.resize(dc, InvalidDsaPointer);
		state->distinct_layouts.resize(dc, nullptr);
		state->distinct_partitions_list.resize(dc, nullptr);
		const auto *d_indices = DsaPointerIsValid(state->payload->distinct_agg_indices_dp)
			? static_cast<const uint16_t *>(dsa_get_address(ctx.dsa, state->payload->distinct_agg_indices_dp))
			: nullptr;
		const auto *d_layout_dps = DsaPointerIsValid(state->payload->distinct_layout_dps_dp)
			? static_cast<const dsa_pointer *>(dsa_get_address(ctx.dsa, state->payload->distinct_layout_dps_dp))
			: nullptr;
		const auto *d_part_dps = DsaPointerIsValid(state->payload->distinct_partitions_dps_dp)
			? static_cast<const dsa_pointer *>(dsa_get_address(ctx.dsa, state->payload->distinct_partitions_dps_dp))
			: nullptr;
		for (uint16_t d = 0; d < dc; ++d)
		{
			state->distinct_agg_indices[d] = d_indices != nullptr ? d_indices[d] : UINT16_MAX;
			state->distinct_layout_dps[d] = d_layout_dps != nullptr ? d_layout_dps[d] : InvalidDsaPointer;
			if (DsaPointerIsValid(state->distinct_layout_dps[d]))
				state->distinct_layouts[d] = ResolveLayout(ctx.dsa, state->distinct_layout_dps[d]);
			if (d_part_dps != nullptr && DsaPointerIsValid(d_part_dps[d]))
			{
				state->distinct_partitions_list[d] = static_cast<HashAggPartition *>(
					dsa_get_address(ctx.dsa, d_part_dps[d]));
			}
		}
		state->distinct_partitions = state->distinct_partitions_list[0];
		state->distinct_layout_dp = state->distinct_layout_dps[0];
		state->distinct_layout = state->distinct_layouts[0];
	}

	if (state->payload == nullptr || state->partitions == nullptr || state->partition_count == 0)
		elog(ERROR, "pg_yaap: hash aggregate global payload not initialized");

	return state;
}

std::unique_ptr<LocalSinkState>
ExecHashAggregate::GetLocalSinkState(ExecCtx &ctx, GlobalSinkState &gstate)
{
	auto &global = static_cast<HashAggGlobalSinkState &>(gstate);
	auto state = std::make_unique<HashAggLocalSinkState>();
	state->layout = global.layout;
	state->layout_dp = global.layout_dp;
	state->max_groups = global.max_groups;
	state->partition_count = global.partition_count;
	state->partition_mask = global.payload->partition_mask;
	state->partition_shift = HashAggPartitionShift(state->partition_mask);
	state->has_distinct_count = CollectDistinctAggs(state->layout, state->distinct_agg_indices);
	state->distinct_agg_count = static_cast<uint16_t>(state->distinct_agg_indices.size());
	state->distinct_agg_idx = state->has_distinct_count ? state->distinct_agg_indices[0] : UINT16_MAX;
	const bool local_distinct_mode = IsSingleCountDistinctFastPath(state->layout);
	if (state->has_distinct_count && !local_distinct_mode)
	{
		state->partition_count = global.partition_count;
		state->partition_mask = global.payload->partition_mask;
		state->partition_shift = HashAggPartitionShift(state->partition_mask);
		state->distinct_layout = global.distinct_layout;
		state->distinct_layout_dp = global.distinct_layout_dp;
		/* Multi-aggregate COUNT(DISTINCT) shares group state directly on
		 * global partitions; skip duplicate local AHT allocations here. */
		return state;
	}
	if (local_distinct_mode)
	{
		state->distinct_layout = global.distinct_layout;
		state->distinct_layout_dp = global.distinct_layout_dp;
	}
	const TupleDataLayout *local_layout = local_distinct_mode ? state->distinct_layout : state->layout;
	const dsa_pointer local_layout_dp = local_distinct_mode ? state->distinct_layout_dp : global.layout_dp;
	const uint32_t per_partition_groups = PartitionRowCapacity(state->max_groups, state->partition_count);
	/* Cardinality estimates are global upper bounds.  Reserving that capacity
	 * in every worker/partition multiplies a sparse aggregation (Q1 has four
	 * groups) by workers × partitions.  Start bounded and grow on demand. */
	const uint32_t workers = EffectiveWorkerCount(ctx);
	uint32_t local_groups = static_cast<uint32_t>(
		(static_cast<uint64_t>(state->max_groups) + workers - 1u) / workers);
	if (local_distinct_mode && state->layout->column_count == 0)
		local_groups = std::max<uint32_t>(local_groups, 524288u);
	uint32_t initial_local_partition_rows = InitialPartitionRows(ctx, local_layout,
		local_groups, state->partition_count, workers);
	if (state->partition_count > 1u &&
		initial_local_partition_rows < kMinLocalSegmentBackedRows &&
		!(local_distinct_mode && state->layout->column_count == 0))
	{
		initial_local_partition_rows = std::min<uint32_t>(initial_local_partition_rows, 256u);
	}
	state->initial_partition_rows = initial_local_partition_rows;

	auto *registry = ResolveLocalRegistry(ctx.dsa, global.payload);
	const uint32_t slot = ExecutionTaskSlot(ctx);
	if (registry == nullptr || slot >= global.payload->local_state_slot_count)
		elog(ERROR, "pg_yaap: hash aggregate local registry missing");

	if (DsaPointerIsValid(registry[slot]))
	{
		state->local_partitions_dp = registry[slot];
		state->local_partitions = static_cast<HashAggPartition *>(
			dsa_get_address(ctx.dsa, state->local_partitions_dp));
		state->segmented_writers.resize(state->partition_count);
		if (state->partition_count > 0 && state->local_partitions[0].bypass_local_aht)
		{
			state->local_aht_bypassed = true;
			state->local_aht_checked = true;
			state->l1_preagg_bypassed = true;
			uint64_t existing_bytes = 0;
			for (uint32_t p = 0; p < state->partition_count; ++p)
			{
				for (dsa_pointer bdp = state->local_partitions[p].bypass_head_dp;
					 DsaPointerIsValid(bdp);)
				{
					existing_bytes += kHashAggBypassBlockBytes;
					auto *blk = static_cast<const HashAggBypassBlock *>(
						dsa_get_address(ctx.dsa, bdp));
					bdp = blk != nullptr ? blk->next_dp : InvalidDsaPointer;
				}
			}
			state->bypass_slab_bytes = existing_bytes;
		}
		for (uint32_t part_idx = 0; part_idx < state->partition_count; ++part_idx)
		{
			HashAggPartition &part = state->local_partitions[part_idx];
			if (!part.segment_backed)
				continue;
			auto *tail_seg = static_cast<buffer::YaapSharedSegmentDesc *>(
				dsa_get_address(ctx.dsa, part.segment_desc_dp));
			auto *first_seg = DsaPointerIsValid(part.segment_first_desc_dp)
				? static_cast<buffer::YaapSharedSegmentDesc *>(
					dsa_get_address(ctx.dsa, part.segment_first_desc_dp))
				: tail_seg;
			auto *writer_tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
			if (tail_seg == nullptr || first_seg == nullptr || writer_tdc == nullptr)
				elog(ERROR, "pg_yaap: hash aggregate local segmented partition missing on reattach");
			buffer::YaapSegmentedTdcInit(&state->segmented_writers[part_idx],
				part.segment_arena_dp, global.layout_dp, slot,
				writer_tdc->row_width, writer_tdc->row_capacity, writer_tdc->heap_capacity,
				0, "hash aggregate local writer");
			state->segmented_writers[part_idx].first =
				{first_seg->arena_id, first_seg->segment_id, first_seg->generation};
			state->segmented_writers[part_idx].active =
				{tail_seg->arena_id, tail_seg->segment_id, tail_seg->generation};
			state->segmented_writers[part_idx].segment_count = 1;
			state->segmented_writers[part_idx].row_count = part.segment_row_count;
		}
		return state;
	}

	state->local_partitions_dp = dsa_allocate0(ctx.dsa,
		static_cast<size_t>(state->partition_count) * sizeof(HashAggPartition));
	state->local_partitions = static_cast<HashAggPartition *>(
		dsa_get_address(ctx.dsa, state->local_partitions_dp));
	state->segmented_writers.resize(state->partition_count);

	for (uint32_t part_idx = 0; part_idx < state->partition_count; ++part_idx)
	{
		HashAggPartition &part = state->local_partitions[part_idx];
		LWLockInitialize(&part.mutex, LWTRANCHE_PARALLEL_QUERY_DSA);
		if (!state->has_distinct_count &&
			!IsSingleStateAggregate(state->layout) &&
			global.partitions != nullptr && global.partitions[part_idx].segment_backed &&
			initial_local_partition_rows >= kMinLocalSegmentBackedRows &&
			TryInitSegmentBackedTdc(ctx, part, global.layout_dp, state->layout,
									 state->partition_count, initial_local_partition_rows))
		{
			AggregateHashTable *aht = nullptr;
			AllocAhtForTdc(ctx, part.tdc_dp, initial_local_partition_rows,
						   &part.aht_dp, &aht);
			AggregateHashTableEnableSegmentRefs(ctx.dsa, aht, per_partition_groups);
			auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(
				dsa_get_address(ctx.dsa, part.segment_desc_dp));
			auto *writer_tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
			buffer::YaapSegmentedTdcInit(&state->segmented_writers[part_idx],
				part.segment_arena_dp, global.layout_dp,
				slot,
					writer_tdc->row_width, writer_tdc->row_capacity, writer_tdc->heap_capacity,
					0, "hash aggregate local writer");
			state->segmented_writers[part_idx].first =
				{segment->arena_id, segment->segment_id, segment->generation};
			state->segmented_writers[part_idx].active =
				{segment->arena_id, segment->segment_id, segment->generation};
			state->segmented_writers[part_idx].segment_count = 1;
			continue;
		}
		const uint32_t heap_capacity = TupleDataCollectionDefaultHeapCapacity(local_layout,
			initial_local_partition_rows);
		part.tdc_dp = TupleDataCollectionAllocate(ctx.dsa,
			initial_local_partition_rows,
			local_layout->row_width,
			heap_capacity);
		auto *tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
		TupleDataCollectionInit(tdc,
			initial_local_partition_rows,
			local_layout->row_width,
			local_layout_dp,
			heap_capacity);
		AggregateHashTable *aht = nullptr;
		AllocAhtForTdc(ctx, part.tdc_dp, initial_local_partition_rows, &part.aht_dp, &aht);
	}
	registry[slot] = state->local_partitions_dp;

	return state;
}

static void
InsertNullDistinctGroupRows(ExecCtx &ctx,
                            HashAggGlobalSinkState &global,
                            HashAggLocalSinkState &local,
                            PipelineChunk &in,
                            const uint16_t *null_rows,
                            uint16_t null_count)
{
	if (null_count == 0 || local.layout->column_count == 0)
		return;
	std::array<uint64_t, PIPELINE_DEFAULT_CHUNK_SIZE> hashes;
	std::array<uint32_t, PIPELINE_DEFAULT_CHUNK_SIZE> partitions;
	std::array<AggregateHashTableBatchProbeInput, PIPELINE_DEFAULT_CHUNK_SIZE> inputs;
	std::array<AggregateHashTableBatchProbeResult, PIPELINE_DEFAULT_CHUNK_SIZE> results;
	std::array<uint16_t, PIPELINE_DEFAULT_CHUNK_SIZE> part_rows;
	for (uint16_t i = 0; i < null_count; ++i)
	{
		const uint16_t row_idx = null_rows[i];
		hashes[row_idx] = HashGroup(local.layout, in, row_idx);
		partitions[row_idx] = static_cast<uint32_t>(hashes[row_idx] >> local.partition_shift) &
			local.partition_mask;
	}
	for (uint32_t part_idx = 0; part_idx < local.partition_count; ++part_idx)
	{
		uint16_t cnt = 0;
		for (uint16_t i = 0; i < null_count; ++i)
		{
			const uint16_t row_idx = null_rows[i];
			if (partitions[row_idx] == part_idx)
				part_rows[cnt++] = row_idx;
		}
		if (cnt == 0)
			continue;
		HashAggPartition &group_part = global.partitions[part_idx];
		::pg_yaap::pipeline::YaapLWLockAcquireTraced(&group_part.mutex, LW_EXCLUSIVE, ::pg_yaap::pipeline::YaapTraceLockSite::HASH_AGGREGATE);
		PG_TRY();
		{
			yaap::postgres::InvokeWithCppToPgBridge([&]() {
				TupleDataCollection *group_tdc = ResolveTdc(ctx.dsa, group_part.tdc_dp);
				while (PartitionNeedsGrowForChunkBatch(local.layout, group_tdc,
					in, part_rows.data(), cnt))
				{
					GrowTdcForPartition(ctx, global.layout_dp, local.layout, group_part,
						RequiredHeapBytesForChunkRows(local.layout, in, part_rows.data(), cnt),
						cnt);
					group_tdc = ResolveTdc(ctx.dsa, group_part.tdc_dp);
				}
				for (uint16_t i = 0; i < cnt; ++i)
				{
					inputs[i].row_idx = part_rows[i];
					inputs[i].hash = hashes[part_rows[i]];
				}
				AggregateHashTableFindOrInsertBatch(ResolveAht(ctx.dsa, group_part.aht_dp),
					group_tdc, local.layout, in, inputs.data(), cnt, results.data());
				if (AggregateHashTableShouldResize(ResolveAht(ctx.dsa, group_part.aht_dp), group_tdc))
					ResizeAhtForTdc(ctx, group_part.tdc_dp, group_tdc, local.layout, &group_part.aht_dp);
			});
		}
		PG_CATCH();
		{
			LWLockRelease(&group_part.mutex);
			PG_RE_THROW();
		}
		PG_END_TRY();
		LWLockRelease(&group_part.mutex);
	}
}

static SinkResultType
SinkChunkDistinctLocal(ExecCtx &ctx, HashAggLocalSinkState &local,
                       HashAggGlobalSinkState &global, PipelineChunk &in)
{
	const uint16_t logical_n = in.logical_count();
	if (logical_n == 0)
		return SinkResultType::NEED_MORE_INPUT;
	if (!local.saw_distinct_input && global.payload != nullptr)
	{
		pg_atomic_write_u32(&global.payload->distinct_saw_input, 1);
		local.saw_distinct_input = true;
	}
	const TdcAggregateDesc &distinct_agg = local.layout->aggregates()[local.distinct_agg_idx];
	const bool unkeyed = (local.layout->column_count == 0);
	const bool dedup_unkeyed_empty_str = unkeyed && distinct_agg.input_is_string != 0;
	const VecStringRef *const distinct_strs = dedup_unkeyed_empty_str
		? in.try_string_col(distinct_agg.src_col_idx) : nullptr;

	std::array<uint64_t, PIPELINE_DEFAULT_CHUNK_SIZE> distinct_hashes;
	std::array<uint64_t, PIPELINE_DEFAULT_CHUNK_SIZE> group_hashes;
	std::array<uint32_t, PIPELINE_DEFAULT_CHUNK_SIZE> partitions;
	std::array<uint16_t, PIPELINE_DEFAULT_CHUNK_SIZE> probe_rows;
	std::array<uint16_t, PIPELINE_DEFAULT_CHUNK_SIZE> null_rows;
	std::array<AggregateHashTableBatchProbeInput, PIPELINE_DEFAULT_CHUNK_SIZE> probe_inputs;
	std::array<AggregateHashTableBatchProbeResult, PIPELINE_DEFAULT_CHUNK_SIZE> probe_results;

	constexpr uint32_t kInlinePartitionCap = 128;
	std::array<uint16_t, kInlinePartitionCap> part_counts{};
	std::array<uint16_t, kInlinePartitionCap> part_offsets{};
	std::array<uint16_t, kInlinePartitionCap> part_write{};
	const bool use_radix_scatter = local.partition_count <= kInlinePartitionCap;
	uint16_t null_count = 0;

	const auto *distinct_vm = in.try_validity(distinct_agg.src_col_idx);
	const bool has_distinct_nulls =
		(distinct_vm != nullptr && distinct_vm->has_any_null(in.count)) ||
		in.has_any_dictionary_on_slot(distinct_agg.src_col_idx) ||
		in.is_constant(distinct_agg.src_col_idx);
	const bool batch_hash_distinct = !has_distinct_nulls ||
		local.distinct_layout->validity_width > 0 ||
		distinct_agg.input_is_string == 0;
	if (batch_hash_distinct)
		HashGroupBatchPhysical(local.distinct_layout, in, distinct_hashes.data());
	if (!unkeyed)
		HashGroupBatchPhysical(local.layout, in, group_hashes.data());

	for (uint16_t s = 0; s < logical_n; ++s)
	{
		const uint16_t row_idx = in.physical_row(s);
		if (PipelineCancelRequestedEvery(ctx, s))
			return SinkResultType::FINISHED;
		if (has_distinct_nulls && in.is_null(distinct_agg.src_col_idx, row_idx))
		{
			if (!unkeyed)
				null_rows[null_count++] = row_idx;
			partitions[row_idx] = UINT32_MAX;
			continue;
		}
		if (dedup_unkeyed_empty_str && distinct_strs[row_idx].len == 0)
		{
			if (local.seen_empty_distinct_str)
			{
				partitions[row_idx] = UINT32_MAX;
				continue;
			}
			local.seen_empty_distinct_str = true;
		}
		const uint64_t dh = batch_hash_distinct
			? distinct_hashes[row_idx]
			: (distinct_hashes[row_idx] = HashGroup(local.distinct_layout, in, row_idx));
		const uint64_t ph = unkeyed ? dh : group_hashes[row_idx];
		const uint32_t p = static_cast<uint32_t>(ph >> local.partition_shift) &
			local.partition_mask;
		partitions[row_idx] = p;
		if (use_radix_scatter)
			++part_counts[p];
	}

	if (null_count > 0)
		InsertNullDistinctGroupRows(ctx, global, local, in, null_rows.data(), null_count);

	if (use_radix_scatter)
	{
		uint16_t offset = 0;
		for (uint32_t p = 0; p < local.partition_count; ++p)
		{
			part_offsets[p] = offset;
			part_write[p] = offset;
			offset += part_counts[p];
		}
		for (uint16_t s = 0; s < logical_n; ++s)
		{
			const uint16_t row_idx = in.physical_row(s);
			const uint32_t p = partitions[row_idx];
			if (p != UINT32_MAX)
				probe_rows[part_write[p]++] = row_idx;
		}
	}

	const uint64_t local_flush_budget = LocalPartitionFlushBudgetBytes(ctx, local.partition_count);
	for (uint32_t part_idx = 0; part_idx < local.partition_count; ++part_idx)
	{
		if (PipelineCancelRequestedEvery(ctx, part_idx))
			return SinkResultType::FINISHED;
		uint16_t probe_count = 0;
		uint16_t *part_rows = probe_rows.data();
		if (use_radix_scatter)
		{
			probe_count = part_counts[part_idx];
			part_rows = probe_rows.data() + part_offsets[part_idx];
		}
		else
		{
			for (uint16_t s = 0; s < logical_n; ++s)
			{
				const uint16_t row_idx = in.physical_row(s);
				if (partitions[row_idx] == part_idx)
					probe_rows[probe_count++] = row_idx;
			}
		}
		if (probe_count == 0)
			continue;

		HashAggPartition &part = local.local_partitions[part_idx];
		TupleDataCollection *tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
		if (tdc == nullptr)
			elog(ERROR, "pg_yaap: local distinct hash aggregate TDC missing");
		if (PartitionNeedsGrowForChunkBatch(local.distinct_layout, tdc, in, part_rows, probe_count))
		{
			const uint32_t req_heap = RequiredHeapBytesForChunkRows(local.distinct_layout,
				in, part_rows, probe_count);
			if (pg_atomic_read_u32(&tdc->row_count) > 0 &&
				ProjectedLocalGrowBytes(local.distinct_layout, tdc, req_heap, probe_count) > local_flush_budget)
			{
				FlushLocalPartitionToGlobal(ctx, global, local, part_idx, local_flush_budget);
				tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
				if (tdc == nullptr)
					elog(ERROR, "pg_yaap: local distinct hash aggregate TDC missing after flush");
			}
		}
		while (PartitionNeedsGrowForChunkBatch(local.distinct_layout, tdc, in, part_rows, probe_count))
		{
			GrowLocalTdc(ctx,
				local.distinct_layout,
				local.distinct_layout_dp,
				part,
				RequiredHeapBytesForChunkRows(local.distinct_layout, in, part_rows, probe_count),
				probe_count);
			tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
			if (tdc == nullptr)
				elog(ERROR, "pg_yaap: local distinct hash aggregate TDC missing after grow");
		}
		AggregateHashTable *aht = ResolveAht(ctx.dsa, part.aht_dp);
		for (uint16_t i = 0; i < probe_count; ++i)
		{
			const uint16_t row_idx = part_rows[i];
			probe_inputs[i].row_idx = row_idx;
			probe_inputs[i].hash = distinct_hashes[row_idx];
		}
		AggregateHashTableFindOrInsertBatch(aht,
			tdc,
			local.distinct_layout,
			in,
			probe_inputs.data(),
			probe_count,
			probe_results.data());
		if (AggregateHashTableShouldResize(aht, tdc))
		{
			ResizeAhtForTdc(ctx,
				part.tdc_dp,
				tdc,
				local.distinct_layout,
				&part.aht_dp);
		}
	}
	return SinkResultType::NEED_MORE_INPUT;
}

static inline void
ApplyPreAggDelta(const TdcAggregateDesc &agg,
                 uint8_t *row_ptr,
                 NumericWideInt sum128,
                 int64_t sum64,
                 int64_t cnt)
{
	if (cnt == 0)
		return;
	switch (agg.kind)
	{
		case TdcAggKind::SUM_NUMERIC:
		case TdcAggKind::AVG_NUMERIC:
			yaap::core::agg_kernels::DecimalSumStateOps::AddFinite(row_ptr + agg.offset, sum128, cnt);
			break;
		case TdcAggKind::SUM_INT64:
		{
			int64_t s;
			std::memcpy(&s, row_ptr + agg.offset, sizeof(s));
			s += sum64;
			std::memcpy(row_ptr + agg.offset, &s, sizeof(s));
			int64_t c;
			std::memcpy(&c, row_ptr + agg.offset + 8, sizeof(c));
			c += cnt;
			std::memcpy(row_ptr + agg.offset + 8, &c, sizeof(c));
			break;
		}
		case TdcAggKind::COUNT_STAR:
		case TdcAggKind::COUNT_NONNULL:
		{
			int64_t c;
			std::memcpy(&c, row_ptr + agg.offset, sizeof(c));
			c += cnt;
			std::memcpy(row_ptr + agg.offset, &c, sizeof(c));
			break;
		}
		default:
			Assert(false);
			break;
	}
}

template <typename KeyT>
static inline void
WritePreAggBypassRow(const TupleDataLayout *layout,
                     const TdcColumnDesc &col0,
                     const TdcAggregateDesc &agg,
                     uint32_t val_off,
                     bool is_null_key,
                     KeyT key,
                     NumericWideInt sum128,
                     int64_t sum64,
                     int64_t cnt,
                     uint8_t *row_ptr) noexcept
{
	/* Write all 8-byte aligned slots once without a pre-pass memset or RMW read. */
	uint64_t key_word = 0;
	if (!is_null_key)
		std::memcpy(&key_word, &key, sizeof(KeyT));
	std::memcpy(row_ptr + col0.offset, &key_word, sizeof(uint64_t));
	if (layout->validity_width > 0)
	{
		const uint64_t val_word = is_null_key ? UINT64_C(1) : UINT64_C(0);
		std::memcpy(row_ptr + val_off, &val_word, sizeof(uint64_t));
	}
	switch (agg.kind)
	{
		case TdcAggKind::SUM_NUMERIC:
		case TdcAggKind::AVG_NUMERIC:
			yaap::core::agg_kernels::DecimalSumStateOps::WriteFinite(
				row_ptr + agg.offset, sum128, cnt);
			break;
		case TdcAggKind::SUM_INT64:
			std::memcpy(row_ptr + agg.offset, &sum64, sizeof(int64_t));
			std::memcpy(row_ptr + agg.offset + 8, &cnt, sizeof(int64_t));
			break;
		case TdcAggKind::COUNT_STAR:
		case TdcAggKind::COUNT_NONNULL:
			std::memcpy(row_ptr + agg.offset, &cnt, sizeof(int64_t));
			break;
		default:
			std::memset(row_ptr, 0, layout->row_width);
			if (is_null_key)
				row_ptr[val_off] |= 1u;
			else
				std::memcpy(row_ptr + col0.offset, &key, sizeof(KeyT));
			ApplyPreAggDelta(agg, row_ptr, sum128, sum64, cnt);
			break;
	}
}

template <typename KeyT, typename InitFn, typename AccumFn, typename StoreFn>
static uint16_t
CollapseConsecutiveIntRuns(uint16_t n,
                           const KeyT *__restrict keys,
                           const ValidityMask<PIPELINE_DEFAULT_CHUNK_SIZE> *key_vm,
                           KeyT *__restrict run_keys,
                           uint8_t *__restrict run_key_nulls,
                           InitFn &&init_acc,
                           AccumFn &&accum_row,
                           StoreFn &&store_run)
{
	uint16_t run_n = 0;
	if (key_vm == nullptr)
	{
		for (uint16_t i = 0; i < n; )
		{
			const KeyT k = keys[i];
			init_acc();
			do
			{
				accum_row(i);
				++i;
			} while (i < n && keys[i] == k);
			run_keys[run_n] = k;
			run_key_nulls[run_n] = 0;
			store_run(run_n);
			++run_n;
		}
		return run_n;
	}
	for (uint16_t i = 0; i < n; )
	{
		const KeyT k = keys[i];
		const uint8_t kn = key_vm->row_is_null(i) ? 1u : 0u;
		init_acc();
		do
		{
			accum_row(i);
			++i;
			if (i >= n)
				break;
			const uint8_t kn_i = key_vm->row_is_null(i) ? 1u : 0u;
			if (kn_i != kn || (kn == 0 && keys[i] != k))
				break;
		} while (true);
		run_keys[run_n] = k;
		run_key_nulls[run_n] = kn;
		store_run(run_n);
		++run_n;
	}
	return run_n;
}

static void
MaybeEnableLocalAhtBypass(ExecCtx &ctx, HashAggLocalSinkState &local, uint64_t min_probes)
{
	if (local.local_aht_checked || local.local_aht_bypassed ||
		local.local_probe_count < min_probes)
		return;
	local.local_aht_checked = true;
	if (local.has_distinct_count ||
		local.partition_count == 0 || local.local_partitions == nullptr ||
		local.layout == nullptr || local.layout->row_width == 0 ||
		local.layout->row_width > 512u ||
		TdcLayoutHasAnyString(local.layout) ||
		TdcLayoutHasStringAgg(local.layout) ||
		TdcLayoutHasListAgg(local.layout))
		return;
	if (auto *budget = ResolveBufferState(ctx);
		budget != nullptr && budget->hard_limit > 0 &&
		budget->hard_limit < (256ULL * 1024ULL * 1024ULL))
		return;
	if (local.local_insert_count * 10u < local.local_probe_count * 9u)
		return;
	local.local_aht_bypassed = true;
	local.l1_preagg_bypassed = true;
	local.InvalidateL1PreAggTable();
	for (uint32_t p = 0; p < local.partition_count; ++p)
	{
		HashAggPartition &part = local.local_partitions[p];
		part.bypass_local_aht = true;
		if (DsaPointerIsValid(part.aht_dp))
		{
			DestroyAht(ctx, part.aht_dp);
			part.aht_dp = InvalidDsaPointer;
		}
	}
}

static HashAggBypassBlock *
AcquireBypassBlockForAppend(ExecCtx &ctx,
                            HashAggGlobalSinkState &global,
                            HashAggLocalSinkState &local,
                            uint32_t part_idx)
{
	HashAggPartition &part = local.local_partitions[part_idx];
	if (DsaPointerIsValid(part.bypass_tail_dp))
	{
		auto *tail = static_cast<HashAggBypassBlock *>(
			dsa_get_address(ctx.dsa, part.bypass_tail_dp));
		if (tail != nullptr &&
			pg_atomic_read_u32(&tail->tdc.row_count) < tail->tdc.row_capacity)
			return tail;
	}

	auto *budget = ResolveBufferState(ctx);
	auto flush_worker_bypass_blocks = [&]() {
		for (uint32_t p = 0; p < local.partition_count; ++p)
			FlushBypassPartitionToSpill(ctx, global, local, p);
		local.bypass_slab_bytes = 0;
	};
	if (budget != nullptr && budget->hard_limit > 0)
	{
		const uint32_t workers = std::max<uint32_t>(1u, global.payload->local_state_slot_count);
		const uint64_t worker_budget = std::max<uint64_t>(
			static_cast<uint64_t>(kHashAggBypassSlabBytes) * 2u,
			(budget->hard_limit / 2u) / workers);
		if (local.bypass_slab_bytes + kHashAggBypassBlockBytes > worker_budget)
			flush_worker_bypass_blocks();
	}
	if (budget != nullptr)
	{
		if (!buffer::YaapBufferTryChargeExternalBytes(budget, kHashAggBypassBlockBytes))
		{
			if (local.bypass_slab_bytes > 0)
				flush_worker_bypass_blocks();
			buffer::YaapBufferChargeExternalBytes(budget, kHashAggBypassBlockBytes,
				"hash aggregate bypass block");
		}
	}

	volatile dsa_pointer block_dp = InvalidDsaPointer;
	PG_TRY();
	{
		block_dp = YaapDsaAllocate(ctx.dsa, kHashAggBypassBlockBytes, 0);
	}
	PG_CATCH();
	{
		if (budget != nullptr)
			buffer::YaapBufferReleaseExternalBytes(budget, kHashAggBypassBlockBytes);
		PG_RE_THROW();
	}
	PG_END_TRY();
	local.bypass_slab_bytes += kHashAggBypassBlockBytes;

	auto *block = static_cast<HashAggBypassBlock *>(dsa_get_address(ctx.dsa, block_dp));
	block->next_dp = InvalidDsaPointer;
	block->_pad = 0;
	const uint32_t header_bytes =
		static_cast<uint32_t>(offsetof(HashAggBypassBlock, tdc)) +
		static_cast<uint32_t>(offsetof(TupleDataCollection, rows));
	const uint32_t row_cap = (kHashAggBypassBlockBytes - header_bytes) / local.layout->row_width;
	TupleDataCollectionInit(&block->tdc, row_cap, local.layout->row_width, local.layout_dp, 0);

	if (DsaPointerIsValid(part.bypass_tail_dp))
	{
		auto *prev_tail = static_cast<HashAggBypassBlock *>(
			dsa_get_address(ctx.dsa, part.bypass_tail_dp));
		if (prev_tail != nullptr)
			prev_tail->next_dp = block_dp;
	}
	else
	{
		part.bypass_head_dp = block_dp;
	}
	part.bypass_tail_dp = block_dp;
	return block;
}

template <typename KeyT>
static SinkResultType
SinkChunkPreAggInt(ExecCtx &ctx,
                   HashAggLocalSinkState &local,
                   HashAggGlobalSinkState &global,
                   PipelineChunk &in)
{
	const TdcColumnDesc &col0 = local.layout->columns[0];
	const TdcAggregateDesc &agg = local.layout->aggregates()[0];
	const uint16_t key_slot = col0.src_col_idx;
	const uint16_t agg_slot = agg.src_col_idx;
	const uint16_t logical_n = in.count;
	const KeyT *__restrict keys = [&]() -> const KeyT * {
		if constexpr (std::is_same_v<KeyT, int32_t>)
			return in.try_int32_col(key_slot);
		else
			return in.try_int64_col(key_slot);
	}();
	const auto *key_vm = local.layout->validity_width > 0
		? in.try_validity(key_slot)
		: nullptr;
	const bool key_has_nulls = (key_vm != nullptr && key_vm->has_any_null(logical_n));
	const auto *eff_key_vm = key_has_nulls ? key_vm : nullptr;

	std::array<KeyT, PIPELINE_DEFAULT_CHUNK_SIZE> run_keys;
	std::array<uint8_t, PIPELINE_DEFAULT_CHUNK_SIZE> run_key_nulls;
	std::array<NumericWideInt, PIPELINE_DEFAULT_CHUNK_SIZE> run_sum128;
	std::array<int64_t, PIPELINE_DEFAULT_CHUNK_SIZE> run_sum64;
	std::array<int64_t, PIPELINE_DEFAULT_CHUNK_SIZE> run_cnt;

	uint16_t run_n = 0;
	if (agg.kind == TdcAggKind::SUM_NUMERIC || agg.kind == TdcAggKind::AVG_NUMERIC)
	{
		Assert(agg_slot < kDataChunkMaxSlots);
		const auto *agg_vm = in.try_validity(agg_slot);
		const bool agg_has_nulls = (agg_vm != nullptr && agg_vm->has_any_null(logical_n));
		const int64_t *__restrict agg_vals = in.try_int64_col(agg_slot);
		NumericWideInt cur_sum = 0;
		int64_t cur_cnt = 0;
		run_n = CollapseConsecutiveIntRuns<KeyT>(
			logical_n, keys, eff_key_vm, run_keys.data(), run_key_nulls.data(),
			[&]() { cur_sum = 0; cur_cnt = 0; },
			[&](uint16_t i) {
				if (!agg_has_nulls || !agg_vm->row_is_null(i))
				{
					cur_sum += static_cast<NumericWideInt>(agg_vals[i]);
					++cur_cnt;
				}
			},
			[&](uint16_t r) {
				run_sum128[r] = cur_sum;
				run_cnt[r] = cur_cnt;
			});
	}
	else if (agg.kind == TdcAggKind::SUM_INT64)
	{
		Assert(agg_slot < kDataChunkMaxSlots);
		const auto *agg_vm = in.try_validity(agg_slot);
		const bool agg_has_nulls = (agg_vm != nullptr && agg_vm->has_any_null(logical_n));
		const int64_t *__restrict agg_vals = in.try_int64_col(agg_slot);
		int64_t cur_sum = 0;
		int64_t cur_cnt = 0;
		run_n = CollapseConsecutiveIntRuns<KeyT>(
			logical_n, keys, eff_key_vm, run_keys.data(), run_key_nulls.data(),
			[&]() { cur_sum = 0; cur_cnt = 0; },
			[&](uint16_t i) {
				if (!agg_has_nulls || !agg_vm->row_is_null(i))
				{
					cur_sum += agg_vals[i];
					++cur_cnt;
				}
			},
			[&](uint16_t r) {
				run_sum64[r] = cur_sum;
				run_cnt[r] = cur_cnt;
			});
	}
	else if (agg.kind == TdcAggKind::COUNT_STAR)
	{
		int64_t cur_cnt = 0;
		run_n = CollapseConsecutiveIntRuns<KeyT>(
			logical_n, keys, eff_key_vm, run_keys.data(), run_key_nulls.data(),
			[&]() { cur_cnt = 0; },
			[&](uint16_t) { ++cur_cnt; },
			[&](uint16_t r) { run_cnt[r] = cur_cnt; });
	}
	else
	{
		Assert(agg_slot < kDataChunkMaxSlots);
		const auto *agg_vm = in.try_validity(agg_slot);
		const bool agg_has_nulls = (agg_vm != nullptr && agg_vm->has_any_null(logical_n));
		int64_t cur_cnt = 0;
		run_n = CollapseConsecutiveIntRuns<KeyT>(
			logical_n, keys, eff_key_vm, run_keys.data(), run_key_nulls.data(),
			[&]() { cur_cnt = 0; },
			[&](uint16_t i) {
				if (!agg_has_nulls || !agg_vm->row_is_null(i))
					++cur_cnt;
			},
			[&](uint16_t r) { run_cnt[r] = cur_cnt; });
	}


	if (!local.local_aht_bypassed)
	{
		if constexpr (std::is_same_v<KeyT, int32_t>)
			std::memcpy(in.int32_col(key_slot), run_keys.data(), sizeof(int32_t) * run_n);
		else
			std::memcpy(in.int64_col(key_slot), run_keys.data(), sizeof(int64_t) * run_n);
		if (key_has_nulls)
			in.validity(key_slot).from_null_bytes(run_key_nulls.data(), run_n);
		else
			in.col(key_slot).ResetValidityAllValid();
		in.count = run_n;
		in.has_selection = false;
	}

	if (PipelineCancelRequested(ctx))
		return SinkResultType::FINISHED;

	std::array<uint64_t, PIPELINE_DEFAULT_CHUNK_SIZE> hashes;
	std::array<uint32_t, PIPELINE_DEFAULT_CHUNK_SIZE> partitions;
	std::array<uint16_t, PIPELINE_DEFAULT_CHUNK_SIZE> probe_rows;
	std::array<AggregateHashTableBatchProbeInput, PIPELINE_DEFAULT_CHUNK_SIZE> probe_inputs;
	std::array<AggregateHashTableBatchProbeResult, PIPELINE_DEFAULT_CHUNK_SIZE> probe_results;

	constexpr uint32_t kInlinePartitionCap = 128;
	std::array<uint16_t, kInlinePartitionCap> part_counts{};
	std::array<uint16_t, kInlinePartitionCap> part_offsets{};
	std::array<uint16_t, kInlinePartitionCap> part_write{};
	const bool use_radix_scatter = local.partition_count <= kInlinePartitionCap;
	const uint32_t shift = local.partition_shift;
	const uint32_t mask = local.partition_mask;

	auto hash_key = [](KeyT v) noexcept -> uint64_t {
		if constexpr (std::is_same_v<KeyT, int32_t>)
			return HashSingleGroupInt32Value(v);
		else
			return HashSingleGroupInt64Value(v);
	};

	const uint64_t preagg_null_hash = key_has_nulls
		? HashSingleGroupInt64Value(static_cast<int64_t>(UINT64CONST(0x9e3779b97f4a7c15)))
		: 0;
	if (!key_has_nulls)
	{
		for (uint16_t r = 0; r < run_n; ++r)
		{
			const uint64_t h = hash_key(run_keys[r]);
			hashes[r] = h;
			const uint32_t p = static_cast<uint32_t>(h >> shift) & mask;
			partitions[r] = p;
			if (use_radix_scatter)
				++part_counts[p];
		}
	}
	else
	{
		for (uint16_t r = 0; r < run_n; ++r)
		{
			const uint64_t h = (run_key_nulls[r] == 0)
				? hash_key(run_keys[r])
				: (local.local_aht_bypassed ? preagg_null_hash : HashGroup(local.layout, in, r));
			hashes[r] = h;
			const uint32_t p = static_cast<uint32_t>(h >> shift) & mask;
			partitions[r] = p;
			if (use_radix_scatter)
				++part_counts[p];
		}
	}

	if (use_radix_scatter)
	{
		uint16_t offset = 0;
		for (uint32_t p = 0; p < local.partition_count; ++p)
		{
			part_offsets[p] = offset;
			part_write[p] = offset;
			offset += part_counts[p];
		}
		for (uint16_t r = 0; r < run_n; ++r)
			probe_rows[part_write[partitions[r]]++] = r;
	}

	const uint64_t local_flush_budget = LocalPartitionFlushBudgetBytes(ctx, local.partition_count);
	for (uint32_t part_idx = 0; part_idx < local.partition_count; ++part_idx)
	{
		if (PipelineCancelRequestedEvery(ctx, part_idx))
			return SinkResultType::FINISHED;
		uint16_t probe_count = 0;
		uint16_t *part_rows = probe_rows.data();
		if (use_radix_scatter)
		{
			probe_count = part_counts[part_idx];
			part_rows = probe_rows.data() + part_offsets[part_idx];
		}
		else
		{
			for (uint16_t r = 0; r < run_n; ++r)
			{
				if (partitions[r] == part_idx)
					probe_rows[probe_count++] = r;
			}
		}
		if (probe_count == 0)
			continue;

		HashAggPartition &part = local.local_partitions[part_idx];
		if (part.segment_backed)
		{
			auto *state = ResolveBufferState(ctx);
			if (state == nullptr)
				elog(ERROR, "pg_yaap: local segmented hash aggregate buffer state missing");
			buffer::YaapSegmentedTdc &writer = local.segmented_writers[part_idx];
			if (part.bypass_local_aht)
			{
				const uint32_t val_off = (local.layout->validity_width > 0)
					? TupleDataLayoutValidityOffset(local.layout)
					: 0u;
				const uint32_t row_width = local.layout->row_width;
				uint16_t done = 0;
				while (done < probe_count)
				{
					buffer::YaapSegmentedRowHandle first_handle{};
					TupleDataCollection *row_store = nullptr;
					uint8_t *dst_base = nullptr;
					const uint32_t take32 = buffer::YaapSegmentedTdcReserveZeroHeapBatch(
						ctx.dsa, state, &writer,
						static_cast<uint32_t>(probe_count - done),
						&first_handle, &row_store, &dst_base);
					if (take32 == 0 || row_store == nullptr || dst_base == nullptr)
						ereport(ERROR, (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
									 errmsg("pg_yaap: segmented local bypass aggregate row reserve failed")));
					const uint16_t take = static_cast<uint16_t>(take32);
					for (uint16_t i = 0; i < take; ++i)
					{
						const uint16_t r = part_rows[done + i];
						uint8_t *row_ptr = dst_base + static_cast<size_t>(i) * row_width;
						WritePreAggBypassRow<KeyT>(
							local.layout, col0, agg, val_off,
							key_has_nulls && run_key_nulls[r] != 0,
							run_keys[r], run_sum128[r], run_sum64[r], run_cnt[r], row_ptr);
					}
					part.segment_row_count += take;
					done = static_cast<uint16_t>(done + take);
				}
			}
			else
			{
				for (uint16_t i = 0; i < probe_count; ++i)
				{
					const uint16_t r = part_rows[i];
					TupleDataCollection *row_store = nullptr;
					uint8_t *row = nullptr;
					auto *aht = ResolveAht(ctx.dsa, part.aht_dp);
					if (aht == nullptr)
						elog(ERROR, "pg_yaap: segmented local aggregate AHT missing");
					if (AggregateHashTableNeedsResizeForCount(
						aht->capacity, static_cast<uint64_t>(part.segment_row_count) + 1u))
					{
						GrowSegmentedLocalAht(ctx, part, part.segment_row_count, local.layout);
						aht = ResolveAht(ctx.dsa, part.aht_dp);
					}
					const bool inserted = AggregateHashTableFindOrInsertSegmented(
						aht, ctx.dsa, part.segment_arena_dp,
						state, &writer, &part.segment_row_count, local.layout, in, r,
						hashes[r], &row_store, &row);
					if (!local.local_aht_checked)
					{
						++local.local_probe_count;
						if (inserted)
							++local.local_insert_count;
					}
					ApplyPreAggDelta(agg, row, run_sum128[r], run_sum64[r], run_cnt[r]);
				}
			}
			auto *tail = buffer::YaapSharedSegmentResolve(ctx.dsa,
				part.segment_arena_dp, writer.active);
			if (tail == nullptr)
				elog(ERROR, "pg_yaap: local segmented hash aggregate tail missing");
			part.segment_desc_dp = tail->self_dp;
			part.segment_id = tail->segment_id;
			part.segment_generation = tail->generation;
			part.tdc_dp = tail->payload_dp;
			if (const uint64_t sink_target = state->soft_limit / 2u;
				buffer::YaapBufferResidentBytes(state) > sink_target)
			{
				for (uint32_t sp = 0; sp < local.partition_count; ++sp)
				{
					if (buffer::YaapBufferResidentBytes(state) <= sink_target)
						break;
					if (local.local_partitions[sp].segment_backed)
						SpillLocalPartitionPublishedChain(ctx, local.local_partitions[sp], sp,
							false, sink_target);
				}
			}
			continue;
		}

		if (part.bypass_local_aht)
		{
			const uint32_t val_off = (local.layout->validity_width > 0)
				? TupleDataLayoutValidityOffset(local.layout)
				: 0u;
			uint16_t done = 0;
			while (done < probe_count)
			{
				HashAggBypassBlock *block = AcquireBypassBlockForAppend(ctx, global, local, part_idx);
				TupleDataCollection *btdc = &block->tdc;
				const uint32_t row_count = pg_atomic_read_u32(&btdc->row_count);
				const uint32_t avail = btdc->row_capacity - row_count;
				const uint16_t take = static_cast<uint16_t>(
					std::min<uint32_t>(avail, probe_count - done));
				const uint32_t row_width = btdc->row_width;
				uint8_t *dst_base = btdc->rows + static_cast<size_t>(row_count) * row_width;
				for (uint16_t i = 0; i < take; ++i)
				{
					const uint16_t r = part_rows[done + i];
					uint8_t *row_ptr = dst_base + static_cast<size_t>(i) * row_width;
					WritePreAggBypassRow<KeyT>(
						local.layout, col0, agg, val_off,
						key_has_nulls && run_key_nulls[r] != 0,
						run_keys[r], run_sum128[r], run_sum64[r], run_cnt[r], row_ptr);
				}
				pg_atomic_write_u32(&btdc->row_count, row_count + take);
				done += take;
			}
			part.bypass_row_count += probe_count;
			continue;
		}
		TupleDataCollection *tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
		if (tdc == nullptr)
			elog(ERROR, "pg_yaap: local hash aggregate partition TDC missing");
		if (PartitionNeedsGrowForChunkBatch(local.layout, tdc, in, part_rows, probe_count))
		{
			const uint32_t req_heap = RequiredHeapBytesForChunkRows(local.layout,
				in, part_rows, probe_count);
			if (pg_atomic_read_u32(&tdc->row_count) > 0 &&
				ProjectedLocalGrowBytes(local.layout, tdc, req_heap, probe_count,
					!part.bypass_local_aht) > local_flush_budget)
			{
				FlushLocalPartitionToGlobal(ctx, global, local, part_idx, local_flush_budget);
				tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
				if (tdc == nullptr)
					elog(ERROR, "pg_yaap: local hash aggregate partition TDC missing after flush");
			}
		}
		while (PartitionNeedsGrowForChunkBatch(local.layout, tdc, in, part_rows, probe_count))
		{
			GrowLocalTdc(ctx,
				local.layout,
				local.layout_dp,
				part,
				RequiredHeapBytesForChunkRows(local.layout, in, part_rows, probe_count),
				probe_count);
			tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
			if (tdc == nullptr)
				elog(ERROR, "pg_yaap: local hash aggregate partition TDC missing after grow");
		}
		AggregateHashTable *aht = ResolveAht(ctx.dsa, part.aht_dp);
		for (uint16_t i = 0; i < probe_count; ++i)
		{
			const uint16_t r = part_rows[i];
			probe_inputs[i].row_idx = r;
			probe_inputs[i].hash = hashes[r];
		}

		AggregateHashTableFindOrInsertBatch(aht,
			tdc,
			local.layout,
			in,
			probe_inputs.data(),
			probe_count,
			probe_results.data());
		if (!local.local_aht_checked)
		{
			local.local_probe_count += probe_count;
			for (uint16_t i = 0; i < probe_count; ++i)
				local.local_insert_count += probe_results[i].inserted ? 1u : 0u;
		}
		if (AggregateHashTableShouldResize(aht, tdc))
		{
			ResizeAhtForTdc(ctx,
				part.tdc_dp,
				tdc,
				local.layout,
				&part.aht_dp);
			tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
			if (tdc == nullptr)
				elog(ERROR, "pg_yaap: local hash aggregate partition TDC missing");
		}

		uint8_t *const rows_base = tdc->rows;
		const uint32_t row_width = tdc->row_width;
		for (uint16_t i = 0; i < probe_count; ++i)
		{
			const uint16_t r = probe_results[i].row_idx;
			uint8_t *row_ptr = rows_base +
				static_cast<size_t>(probe_results[i].canonical_row_idx) * row_width;
			ApplyPreAggDelta(agg, row_ptr, run_sum128[r], run_sum64[r], run_cnt[r]);
		}
	}

	if (local.partition_count > 0 && !local.local_partitions[0].segment_backed)
		MaybeEnableLocalAhtBypass(ctx, local, 4096u);

	for (uint32_t part_idx = 0; part_idx < local.partition_count; ++part_idx)
		if (local.local_partitions[part_idx].segment_backed)
			SyncSegmentUsed(ctx, local.local_partitions[part_idx],
				ResolveTdc(ctx.dsa, local.local_partitions[part_idx].tdc_dp));

	return SinkResultType::NEED_MORE_INPUT;
}

SinkResultType
ExecHashAggregate::SinkChunk(ExecCtx &ctx, PipelineChunk &in, OperatorSinkInput &input)
{
	auto &global = static_cast<HashAggGlobalSinkState &>(input.global_state);
	auto &local = static_cast<HashAggLocalSinkState &>(input.local_state);
	const uint16_t logical_n = in.logical_count();
	if (logical_n == 0)
		return SinkResultType::NEED_MORE_INPUT;
	if (local.has_distinct_count)
	{
		if (IsSingleCountDistinctFastPath(local.layout))
		{
			MaterializeAggregateInputsIfEncoded(local.layout, in);
			return SinkChunkDistinctLocal(ctx, local, global, in);
		}
		if (in.has_any_dictionary())
			in.materialize_dictionaries();
		if (in.has_any_constant())
			in.materialize_constants();
		return SinkChunkDistinctCountShared(ctx, local, global, in);
	}
	MaterializeAggregateInputsIfEncoded(local.layout, in);
	if (pg_yaap_trace_hooks && local.layout->column_count == 0 && local.layout->aggregate_count > 0)
		elog(LOG,
		     "pg_yaap: HashAgg.SinkChunk in_count=%u partitions=%u",
		     in.count,
		     local.partition_count);
	if (IsSingleStateAggregate(local.layout))
	{
		SinkChunkSingleState(ctx, local, in);
		return SinkResultType::NEED_MORE_INPUT;
	}

	if (!in.has_selection &&
		logical_n >= 32 &&
		local.layout->column_count == 1 &&
		(local.layout->columns[0].kind == TdcColumnKind::INT32 ||
		 local.layout->columns[0].kind == TdcColumnKind::INT64) &&
		local.layout->aggregate_count == 1 &&
		!in.has_any_dictionary_on_slot(local.layout->columns[0].src_col_idx) &&
		!in.is_constant(local.layout->columns[0].src_col_idx))
	{
		const TdcAggregateDesc &agg0 = local.layout->aggregates()[0];
		const bool supported_agg =
			agg0.filter_col_idx == UINT16_MAX &&
			!IsDistinctAggregate(agg0) &&
			(agg0.kind == TdcAggKind::SUM_NUMERIC ||
			 agg0.kind == TdcAggKind::AVG_NUMERIC ||
			 agg0.kind == TdcAggKind::SUM_INT64 ||
			 agg0.kind == TdcAggKind::COUNT_STAR ||
			 agg0.kind == TdcAggKind::COUNT_NONNULL);
		const bool input_bank_ok =
			(agg0.kind == TdcAggKind::COUNT_STAR || agg0.kind == TdcAggKind::COUNT_NONNULL) ||
			yaap::core::CanonicalBankType(agg0.input_phys) == yaap::core::PhysicalType::INT64;
		if (supported_agg && input_bank_ok && !DecimalAggInputMayHaveSpecial(local.layout, in))
		{
			const uint16_t key_slot = local.layout->columns[0].src_col_idx;
			const auto *key_vm = local.layout->validity_width > 0
				? in.try_validity(key_slot)
				: nullptr;
			const bool key_has_nulls = (key_vm != nullptr && key_vm->has_any_null(logical_n));
			auto count_adj_matches = [&](const auto *__restrict keys) -> uint32_t {
				uint32_t adj_matches = 0;
				if (!key_has_nulls)
				{
					for (uint16_t i = 1; i < 32; ++i)
						adj_matches += static_cast<uint32_t>(keys[i] == keys[i - 1]);
				}
				else
				{
					for (uint16_t i = 1; i < 32; ++i)
					{
						const bool prev_null = key_vm->row_is_null(i - 1);
						const bool cur_null = key_vm->row_is_null(i);
						if (prev_null == cur_null && (cur_null || keys[i] == keys[i - 1]))
							++adj_matches;
					}
				}
				return adj_matches;
			};
			if (local.layout->columns[0].kind == TdcColumnKind::INT32)
			{
				if (count_adj_matches(in.try_int32_col(key_slot)) >= 4)
					return SinkChunkPreAggInt<int32_t>(ctx, local, global, in);
			}
			else
			{
				if (count_adj_matches(in.try_int64_col(key_slot)) >= 4)
					return SinkChunkPreAggInt<int64_t>(ctx, local, global, in);
			}
		}
	}


	std::array<uint64_t, PIPELINE_DEFAULT_CHUNK_SIZE> hashes;
	std::array<uint32_t, PIPELINE_DEFAULT_CHUNK_SIZE> partitions;
	std::array<uint16_t, PIPELINE_DEFAULT_CHUNK_SIZE> probe_rows;
	std::array<AggregateHashTableBatchProbeInput, PIPELINE_DEFAULT_CHUNK_SIZE> probe_inputs;
	std::array<AggregateHashTableBatchProbeResult, PIPELINE_DEFAULT_CHUNK_SIZE> probe_results;
	std::array<uint32_t, PIPELINE_DEFAULT_CHUNK_SIZE> update_canonical_rows;
	std::array<uint16_t, PIPELINE_DEFAULT_CHUNK_SIZE> update_row_indices;

	constexpr uint32_t kInlinePartitionCap = 128;
	std::array<uint16_t, kInlinePartitionCap> part_counts{};
	std::array<uint16_t, kInlinePartitionCap> part_offsets{};
	std::array<uint16_t, kInlinePartitionCap> part_write{};
	const bool use_radix_scatter = local.partition_count <= kInlinePartitionCap;
	const bool fast_single_key_hash = !in.has_selection &&
		local.layout->column_count == 1 &&
		(local.layout->columns[0].kind == TdcColumnKind::INT32 ||
		 local.layout->columns[0].kind == TdcColumnKind::INT64) &&
		!in.has_any_dictionary_on_slot(local.layout->columns[0].src_col_idx) &&
		!in.is_constant(local.layout->columns[0].src_col_idx);
	if (fast_single_key_hash)
	{
		if (PipelineCancelRequested(ctx))
			return SinkResultType::FINISHED;
		const TdcColumnDesc &col0 = local.layout->columns[0];
		const auto *vm = in.try_validity(col0.src_col_idx);
		const bool has_nulls = (local.layout->validity_width > 0) &&
			(vm != nullptr && vm->has_any_null(logical_n));
		const uint64_t null_hash = has_nulls
			? HashSingleGroupInt64Value(static_cast<int64_t>(UINT64CONST(0x9e3779b97f4a7c15)))
			: 0;
		const uint32_t shift = local.partition_shift;
		const uint32_t mask = local.partition_mask;
		if (col0.kind == TdcColumnKind::INT64)
		{
			const int64_t *__restrict vals = in.try_int64_col(col0.src_col_idx);
			if (!has_nulls)
			{
				for (uint16_t row_idx = 0; row_idx < logical_n; ++row_idx)
				{
					const uint64_t h = HashSingleGroupInt64Value(vals[row_idx]);
					hashes[row_idx] = h;
					const uint32_t p = static_cast<uint32_t>(h >> shift) & mask;
					partitions[row_idx] = p;
					if (use_radix_scatter)
						++part_counts[p];
				}
			}
			else
			{
				for (uint16_t row_idx = 0; row_idx < logical_n; ++row_idx)
				{
					const uint64_t h = vm->row_is_null(row_idx)
						? null_hash
						: HashSingleGroupInt64Value(vals[row_idx]);
					hashes[row_idx] = h;
					const uint32_t p = static_cast<uint32_t>(h >> shift) & mask;
					partitions[row_idx] = p;
					if (use_radix_scatter)
						++part_counts[p];
				}
			}
		}
		else
		{
			const int32_t *__restrict vals = in.try_int32_col(col0.src_col_idx);
			if (!has_nulls)
			{
				for (uint16_t row_idx = 0; row_idx < logical_n; ++row_idx)
				{
					const uint64_t h = HashSingleGroupInt32Value(vals[row_idx]);
					hashes[row_idx] = h;
					const uint32_t p = static_cast<uint32_t>(h >> shift) & mask;
					partitions[row_idx] = p;
					if (use_radix_scatter)
						++part_counts[p];
				}
			}
			else
			{
				for (uint16_t row_idx = 0; row_idx < logical_n; ++row_idx)
				{
					const uint64_t h = vm->row_is_null(row_idx)
						? null_hash
						: HashSingleGroupInt32Value(vals[row_idx]);
					hashes[row_idx] = h;
					const uint32_t p = static_cast<uint32_t>(h >> shift) & mask;
					partitions[row_idx] = p;
					if (use_radix_scatter)
						++part_counts[p];
				}
			}
		}
	}
	else
	{
		if (PipelineCancelRequested(ctx))
			return SinkResultType::FINISHED;
		HashGroupAndPartitionBatchPhysical(
			local.layout, in, hashes.data(),
			partitions.data(),
			use_radix_scatter ? part_counts.data() : nullptr,
			static_cast<uint8_t>(local.partition_shift),
			local.partition_mask);
		if (!use_radix_scatter)
		{
			/* partitions[row_idx] was populated only when io_part_counts != nullptr in JIT,
			 * so ensure non-radix (>64 partitions) path always fills partitions[]. */
			for (uint16_t s = 0; s < logical_n; ++s)
			{
				const uint16_t row_idx = in.physical_row(s);
				partitions[row_idx] = static_cast<uint32_t>(hashes[row_idx] >> local.partition_shift) &
					local.partition_mask;
			}
		}
	}

	if (use_radix_scatter)
	{
		uint16_t offset = 0;
		for (uint32_t p = 0; p < local.partition_count; ++p)
		{
			part_offsets[p] = offset;
			part_write[p] = offset;
			offset += part_counts[p];
		}
		for (uint16_t s = 0; s < logical_n; ++s)
		{
			const uint16_t row_idx = in.physical_row(s);
			probe_rows[part_write[partitions[row_idx]]++] = row_idx;
		}
	}

	const uint64_t local_flush_budget = LocalPartitionFlushBudgetBytes(ctx, local.partition_count);
	for (uint32_t part_idx = 0; part_idx < local.partition_count; ++part_idx)
	{
		if (PipelineCancelRequestedEvery(ctx, part_idx))
			return SinkResultType::FINISHED;
		uint16_t probe_count = 0;
		uint16_t *part_rows = probe_rows.data();
		if (use_radix_scatter)
		{
			probe_count = part_counts[part_idx];
			part_rows = probe_rows.data() + part_offsets[part_idx];
		}
		else
		{
			for (uint16_t s = 0; s < logical_n; ++s)
			{
				const uint16_t row_idx = in.physical_row(s);
				if (partitions[row_idx] != part_idx)
					continue;
				probe_rows[probe_count++] = row_idx;
			}
		}
		if (probe_count == 0)
			continue;

		HashAggPartition &part = local.local_partitions[part_idx];
		if (part.segment_backed)
		{
			auto *state = ResolveBufferState(ctx);
			if (state == nullptr)
				elog(ERROR, "pg_yaap: local segmented hash aggregate buffer state missing");
			buffer::YaapSegmentedTdc &writer = local.segmented_writers[part_idx];
			const bool has_aggs = local.layout->aggregate_count > 0;
			const bool decimal_special_input = has_aggs && DecimalAggInputMayHaveSpecial(local.layout, in);
			if (part.bypass_local_aht)
			{
				const uint32_t row_width = local.layout->row_width;
				uint16_t done = 0;
				while (done < probe_count)
				{
					buffer::YaapSegmentedRowHandle first_handle{};
					TupleDataCollection *row_store = nullptr;
					uint8_t *dst_base = nullptr;
					const uint32_t take32 = buffer::YaapSegmentedTdcReserveZeroHeapBatch(
						ctx.dsa, state, &writer,
						static_cast<uint32_t>(probe_count - done),
						&first_handle, &row_store, &dst_base);
					if (take32 == 0 || row_store == nullptr || dst_base == nullptr)
						ereport(ERROR, (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
									 errmsg("pg_yaap: segmented local bypass aggregate row reserve failed")));
					const uint16_t take = static_cast<uint16_t>(take32);
					std::memset(dst_base, 0, static_cast<size_t>(take) * row_width);
					for (uint16_t i = 0; i < take; ++i)
					{
						const uint16_t row_idx = part_rows[done + i];
						uint8_t *cand_row = dst_base + static_cast<size_t>(i) * row_width;
						ScatterGroupOnly(local.layout, row_store, cand_row, in, row_idx);
						if (has_aggs)
						{
							if (decimal_special_input)
								UpdateAggregatesSpecial(local.layout, cand_row, in, row_idx,
									row_store, ctx.dsa, state);
							else
								UpdateAggregates(local.layout, cand_row, in, row_idx,
									row_store, ctx.dsa, state);
						}
					}
					part.segment_row_count += take;
					done = static_cast<uint16_t>(done + take);
				}
			}
			else
			{
				for (uint16_t i = 0; i < probe_count; ++i)
				{
					const uint16_t row_idx = part_rows[i];
					TupleDataCollection *row_store = nullptr;
					uint8_t *row = nullptr;
					auto *aht = ResolveAht(ctx.dsa, part.aht_dp);
					if (aht == nullptr)
						elog(ERROR, "pg_yaap: segmented local aggregate AHT missing");
					if (AggregateHashTableNeedsResizeForCount(
						aht->capacity, static_cast<uint64_t>(part.segment_row_count) + 1u))
					{
						GrowSegmentedLocalAht(ctx, part, part.segment_row_count, local.layout);
						aht = ResolveAht(ctx.dsa, part.aht_dp);
					}
					const bool inserted = AggregateHashTableFindOrInsertSegmented(
						aht, ctx.dsa, part.segment_arena_dp,
						state, &writer, &part.segment_row_count, local.layout, in, row_idx,
						hashes[row_idx], &row_store, &row);
					if (!local.local_aht_checked)
					{
						++local.local_probe_count;
						if (inserted)
							++local.local_insert_count;
					}
					if (local.active_miss_tag_hashes != nullptr && !local.l1_preagg_table.empty())
					{
						const uint64_t th = local.active_miss_tag_hashes[row_idx];
						if (th != 0)
							local.l1_preagg_table[th & HashAggLocalSinkState::kL1PreAggMask] = {th, row};
					}
					if (has_aggs)
					{
						if (decimal_special_input)
							UpdateAggregatesSpecial(local.layout, row, in, row_idx, row_store, ctx.dsa,
								state);
						else
							UpdateAggregates(local.layout, row, in, row_idx, row_store, ctx.dsa,
								state);
					}
				}
			}
			auto *tail = buffer::YaapSharedSegmentResolve(ctx.dsa,
				part.segment_arena_dp, writer.active);
			if (tail == nullptr)
				elog(ERROR, "pg_yaap: local segmented hash aggregate tail missing");
			part.segment_desc_dp = tail->self_dp;
			part.segment_id = tail->segment_id;
			part.segment_generation = tail->generation;
			part.tdc_dp = tail->payload_dp;
			if (const uint64_t sink_target = state->soft_limit / 2u;
				buffer::YaapBufferResidentBytes(state) > sink_target)
			{
				local.InvalidateL1PreAggTable();
				for (uint32_t sp = 0; sp < local.partition_count; ++sp)
				{
					if (buffer::YaapBufferResidentBytes(state) <= sink_target)
						break;
					if (local.local_partitions[sp].segment_backed)
						SpillLocalPartitionPublishedChain(ctx, local.local_partitions[sp], sp,
							false, sink_target);
				}
			}
			continue;
		}
		if (part.bypass_local_aht)
		{
			const bool has_aggs = local.layout->aggregate_count > 0;
			const bool decimal_special_input = has_aggs && DecimalAggInputMayHaveSpecial(local.layout, in);
			auto *buf_state = ResolveBufferState(ctx);
			uint16_t done = 0;
			while (done < probe_count)
			{
				HashAggBypassBlock *block = AcquireBypassBlockForAppend(ctx, global, local, part_idx);
				TupleDataCollection *btdc = &block->tdc;
				const uint32_t row_count = pg_atomic_read_u32(&btdc->row_count);
				const uint32_t avail = btdc->row_capacity - row_count;
				const uint16_t take = static_cast<uint16_t>(
					std::min<uint32_t>(avail, probe_count - done));
				const uint32_t row_width = btdc->row_width;
				uint8_t *dst_base = btdc->rows + static_cast<size_t>(row_count) * row_width;
				std::memset(dst_base, 0, static_cast<size_t>(take) * row_width);
				for (uint16_t i = 0; i < take; ++i)
				{
					const uint16_t row_idx = part_rows[done + i];
					uint8_t *cand_row = dst_base + static_cast<size_t>(i) * row_width;
					ScatterGroupOnly(local.layout, btdc, cand_row, in, row_idx);
					if (has_aggs)
					{
						if (decimal_special_input)
							UpdateAggregatesSpecial(local.layout, cand_row, in, row_idx,
								btdc, ctx.dsa, buf_state);
						else
							UpdateAggregates(local.layout, cand_row, in, row_idx,
								btdc, ctx.dsa, buf_state);
					}
				}
				pg_atomic_write_u32(&btdc->row_count, row_count + take);
				done += take;
			}
			part.bypass_row_count += probe_count;
			continue;
		}
		TupleDataCollection *tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
		if (tdc == nullptr)
			elog(ERROR, "pg_yaap: local hash aggregate partition TDC missing");
		if (PartitionNeedsGrowForChunkBatch(local.layout, tdc, in, part_rows, probe_count))
		{
			const uint32_t req_heap = RequiredHeapBytesForChunkRows(local.layout,
				in, part_rows, probe_count);
			if (pg_atomic_read_u32(&tdc->row_count) > 0 &&
				ProjectedLocalGrowBytes(local.layout, tdc, req_heap, probe_count,
					!part.bypass_local_aht) > local_flush_budget)
			{
				FlushLocalPartitionToGlobal(ctx, global, local, part_idx, local_flush_budget);
				local.InvalidateL1PreAggTable();
				tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
				if (tdc == nullptr)
					elog(ERROR, "pg_yaap: local hash aggregate partition TDC missing after flush");
			}
		}
		while (PartitionNeedsGrowForChunkBatch(local.layout, tdc, in, part_rows, probe_count))
		{
			GrowLocalTdc(ctx,
				local.layout,
				local.layout_dp,
				part,
				RequiredHeapBytesForChunkRows(local.layout, in, part_rows, probe_count),
				probe_count);
			local.InvalidateL1PreAggTable();
			tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
			if (tdc == nullptr)
				elog(ERROR, "pg_yaap: local hash aggregate partition TDC missing after grow");
		}
		AggregateHashTable *aht = ResolveAht(ctx.dsa, part.aht_dp);
		for (uint16_t i = 0; i < probe_count; ++i)
		{
			const uint16_t row_idx = part_rows[i];
			probe_inputs[i].row_idx = row_idx;
			probe_inputs[i].hash = hashes[row_idx];
		}

		AggregateHashTableFindOrInsertBatch(aht,
			tdc,
			local.layout,
			in,
			probe_inputs.data(),
			probe_count,
			probe_results.data());
		if (!local.local_aht_checked)
		{
			local.local_probe_count += probe_count;
			for (uint16_t i = 0; i < probe_count; ++i)
				local.local_insert_count += probe_results[i].inserted ? 1u : 0u;
		}
		if (AggregateHashTableShouldResize(aht, tdc))
		{
			ResizeAhtForTdc(ctx,
				part.tdc_dp,
				tdc,
				local.layout,
				&part.aht_dp);
			tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
			if (tdc == nullptr)
				elog(ERROR, "pg_yaap: local hash aggregate partition TDC missing");
		}
		if (local.active_miss_tag_hashes != nullptr && !local.l1_preagg_table.empty())
		{
			uint8_t *const rows_base = tdc->rows;
			const uint32_t rw = tdc->row_width;
			for (uint16_t i = 0; i < probe_count; ++i)
			{
				const uint16_t r = probe_results[i].row_idx;
				const uint64_t th = local.active_miss_tag_hashes[r];
				if (th != 0)
				{
					local.l1_preagg_table[th & HashAggLocalSinkState::kL1PreAggMask] = {
						th,
						rows_base + static_cast<size_t>(probe_results[i].canonical_row_idx) * rw
					};
				}
			}
		}

		if (local.layout->aggregate_count > 0)
		{
			for (uint16_t i = 0; i < probe_count; ++i)
			{
				update_row_indices[i] = probe_results[i].row_idx;
				update_canonical_rows[i] = probe_results[i].canonical_row_idx;
			}
			const uint32_t distinct = pg_atomic_read_u32(&tdc->row_count);
			if (probe_count > 128 && distinct <= 64u)
			{
				UpdateAggregatesGatherDenseSmall(local.layout,
					tdc->rows,
					tdc->row_width,
					update_canonical_rows.data(),
					in,
					update_row_indices.data(),
					probe_count,
					distinct,
					tdc,
					ctx.dsa,
					ResolveBufferState(ctx));
			}
			else
			{
				UpdateAggregatesGather(local.layout,
					tdc->rows,
					tdc->row_width,
					update_canonical_rows.data(),
					in,
					update_row_indices.data(),
					probe_count,
					tdc,
					ctx.dsa,
					ResolveBufferState(ctx));
			}
		}
	}

	MaybeEnableLocalAhtBypass(ctx, local, 4096u);

	for (uint32_t part_idx = 0; part_idx < local.partition_count; ++part_idx)
		if (local.local_partitions[part_idx].segment_backed)
			SyncSegmentUsed(ctx, local.local_partitions[part_idx],
				ResolveTdc(ctx.dsa, local.local_partitions[part_idx].tdc_dp));
	return SinkResultType::NEED_MORE_INPUT;
}

HashAggLocalSinkState::~HashAggLocalSinkState() = default;

bool
ExecHashAggregate::TrySinkFusedFilterProjection(ExecCtx &ctx,
												PipelineChunk &in,
												OperatorSinkInput &input,
												ExprEvalScratchState *filter_scratch,
												ExprEvalScratchState *proj_scratch,
												uint64_t *out_matched_rows)
{
	auto &local = static_cast<HashAggLocalSinkState &>(input.local_state);
	if (local.has_distinct_count || local.layout == nullptr ||
		local.local_partitions == nullptr || in.logical_count() == 0)
		return false;

	const bool single_state = IsSingleStateAggregate(local.layout);
	/* Allow up to 131,072 planner-estimated groups so multi-join low-cardinality
	 * aggregations whose group count is overestimated by the planner (e.g. Q09
	 * 175 groups, Q07 4 groups) still fuse [Filter?] -> [Projection] -> L1 Pre-Agg,
	 * while gating out true medium/high-cardinality streams as soon as warmup
	 * probes observe >50% new group insertions. */
	if (!single_state)
	{
		if (local.local_probe_count >= 2048u &&
			local.local_insert_count * 2u > local.local_probe_count)
		{
			local.l1_preagg_bypassed = true;
		}
		if (local.local_aht_bypassed || local.l1_preagg_bypassed || local.max_groups > 131072u)
			return false;
	}

	if (!local.fused_preagg_cache)
		local.fused_preagg_cache = std::make_unique<FusedPreAggPlanCache>();
	auto &st = *local.fused_preagg_cache;

	const YaapFusedPreAggMode mode =
		single_state ? YAAP_PREAGG_SINGLE_STATE : YAAP_PREAGG_L1_HASH_TABLE;
	if (!fused_preagg_detail::EnsureFusedPreAggCompiled(
			local.layout, mode, 0, filter_scratch, proj_scratch, st))
		return false;

	const uint16_t n_in = static_cast<uint16_t>(st.prefix_plan.in_chunk_slots.size());
	const uint16_t n_out = static_cast<uint16_t>(st.prefix_plan.out_slots.size());
	YaapColumnSliceABI in_stack[32];
	std::vector<YaapColumnSliceABI> in_heap;
	YaapColumnSliceABI *in_slices = in_stack;
	if (n_in > 32) { in_heap.resize(n_in); in_slices = in_heap.data(); }

	YaapColumnSliceABI out_stack[32];
	std::vector<YaapColumnSliceABI> out_heap;
	YaapColumnSliceABI *out_slices = (n_out > 0) ? out_stack : nullptr;
	if (n_out > 32) { out_heap.resize(n_out); out_slices = out_heap.data(); }

	bool all_dense_nonnull = false;
	if (!fused_preagg_detail::BindFusedPreAggSlices(
			ctx, in, st, in_slices, out_slices, all_dense_nonnull))
		return false;

	yaap::core::EvalCtx eval_ctx{};
	eval_ctx.host_exec_state = ctx.control;
	eval_ctx.partial_selection = in.has_selection;
	eval_ctx.runtime_params = ctx.runtime_params;

	YaapJitErrorSlotABI err_slot{};
	YaapJitRuntimeContext jctx =
		yaap::core::jit::MakeJitRuntimeContext(eval_ctx, &in, &err_slot);
	const uint16_t active_count = in.logical_count();
	const uint16_t *sel_in = in.has_selection ? in.sel_rows() : nullptr;
	YaapCompiledFusedPreAggFn fn = all_dense_nonnull ? st.dense_fn : st.general_fn;

	if (single_state)
	{
		HashAggPartition &part = local.local_partitions[0];
		TupleDataCollection *tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
		if (tdc == nullptr)
			elog(ERROR, "pg_yaap: single-state hash aggregate TDC missing");
		const uint32_t row_count = pg_atomic_read_u32(&tdc->row_count);
		if (row_count == 0)
		{
			uint8_t *row_ptr = nullptr;
			const uint32_t row_idx = TupleDataCollectionAppendRow(tdc, &row_ptr);
			if (row_idx == TDC_INVALID_ROW_INDEX || row_ptr == nullptr)
				elog(ERROR, "pg_yaap: single-state hash aggregate row allocation failed");
			ScatterGroupOnly(local.layout, tdc, row_ptr, in, 0);
			SyncSegmentUsed(ctx, part, tdc);
		}

		YaapFusedPreAggRuntimeArgsABI agg_args{};
		agg_args.tdc_rows_base = TupleDataCollectionGetRow(tdc, 0);
		const int32_t status = fn(&jctx, in_slices, nullptr, sel_in, active_count, &agg_args);
		if (status == YAAP_JIT_STATUS_DECIMAL_SPECIAL_FALLBACK ||
			status == YAAP_JIT_STATUS_ENCODED_VECTOR_FALLBACK)
			return false;
		if (status != YAAP_JIT_STATUS_OK)
			fused_preagg_detail::ReportFusedPreAggKernelError(status, err_slot);
		if (out_matched_rows != nullptr)
			*out_matched_rows = agg_args.out_matched_rows;
		return true;
	}

	/* Mode B: Worker-local L1 Direct-Mapped Open-Addressing Pre-Agg Cache */
	if (local.l1_preagg_table.empty())
		local.l1_preagg_table.resize(HashAggLocalSinkState::kL1PreAggCapacity, YaapPreAggL1SlotABI{0, nullptr});

	uint16_t miss_sel[PIPELINE_DEFAULT_CHUNK_SIZE];
	uint64_t miss_tag_hashes[PIPELINE_DEFAULT_CHUNK_SIZE];
	YaapFusedPreAggRuntimeArgsABI agg_args{};
	agg_args.l1_table = local.l1_preagg_table.data();
	agg_args.l1_mask = HashAggLocalSinkState::kL1PreAggMask;
	agg_args.miss_sel_out = miss_sel;
	agg_args.miss_tag_hashes_out = miss_tag_hashes;

	const int32_t status = fn(&jctx, in_slices, out_slices, sel_in, active_count, &agg_args);
	if (status == YAAP_JIT_STATUS_DECIMAL_SPECIAL_FALLBACK ||
		status == YAAP_JIT_STATUS_ENCODED_VECTOR_FALLBACK)
		return false;
	if (status != YAAP_JIT_STATUS_OK)
		fused_preagg_detail::ReportFusedPreAggKernelError(status, err_slot);

	const uint32_t matched = agg_args.out_matched_rows;
	const uint16_t miss_cnt = agg_args.out_resume_or_misses;
	local.l1_preagg_observed_rows += matched;
	if (matched >= miss_cnt)
		local.l1_preagg_hit_rows += (matched - miss_cnt);

	/* Adaptive high-cardinality bypass: once at least 2 chunks (>= 2,048 rows)
	 * have been observed (so chunk #1 has seeded L1), bypass immediately if
	 * cumulative hit rate is below 50%. */
	if (st.observed_chunks >= 2u &&
		local.l1_preagg_observed_rows >= 2048u &&
		local.l1_preagg_hit_rows * 2u < local.l1_preagg_observed_rows)
	{
		local.l1_preagg_bypassed = true;
		local.InvalidateL1PreAggTable();
	}

	if (miss_cnt > 0)
	{
		if (!all_dense_nonnull && n_out > 0)
		{
			for (uint16_t i = 0; i < n_out; ++i)
			{
				ColumnVector *col = in.try_col(st.prefix_plan.out_slots[i].chunk_slot);
				if (col != nullptr && col->try_validity() != nullptr)
					const_cast<yaap::core::EvalValidityMask *>(col->try_validity())->recompute_all_valid(in.count);
			}
		}
		if (in.has_selection || miss_cnt < in.count)
			in.set_selection(miss_sel, miss_cnt);

		struct ActiveTagGuard {
			HashAggLocalSinkState &s;
			~ActiveTagGuard() noexcept { s.active_miss_tag_hashes = nullptr; }
		} guard{local};
		if (!local.l1_preagg_bypassed)
			local.active_miss_tag_hashes = miss_tag_hashes;

		(void) SinkChunk(ctx, in, input);
	}

	if (out_matched_rows != nullptr)
		*out_matched_rows = matched;
	return true;
}




std::unique_ptr<GlobalSourceState>
ExecHashAggregate::GetGlobalSourceState(ExecCtx &ctx)
{
	auto state = std::make_unique<HashAggGlobalSourceState>();
	dsa_pointer payload_dp = ResolveSharedPayloadDp();
	state->payload = ResolvePayload(ctx.dsa, payload_dp);
	state->partitions = ResolvePartitions(ctx.dsa, state->payload);
	state->partition_count = state->payload != nullptr ? state->payload->partition_count : 0;
	if (state->payload == nullptr || state->partitions == nullptr || state->partition_count == 0)
		elog(ERROR, "pg_yaap: hash aggregate source payload not initialized");
	state->layout = layout_;
	if (state->layout == nullptr)
		elog(ERROR, "pg_yaap: hash aggregate source layout missing");
	state->finalized = state->payload->finalized;
	return state;
}

std::unique_ptr<LocalSourceState>
ExecHashAggregate::GetLocalSourceState(ExecCtx &ctx, GlobalSourceState &gstate)
{
	(void) ctx;
	(void) gstate;
	return std::make_unique<HashAggLocalSourceState>();
}

SourceResultType
ExecHashAggregate::GetData(ExecCtx &ctx, PipelineChunk &out, OperatorSourceInput &input)
{
	auto &global = static_cast<HashAggGlobalSourceState &>(input.global_state);
	auto &local = static_cast<HashAggLocalSourceState &>(input.local_state);
	out.reset();
	ResetAggregateOutputDecimalSpecial(global.layout, out);

	/* global.finalized is a stale snapshot from GetGlobalSourceState() time;
	 * only the DSA-resident wrapper flag is authoritative across runtimes. */
	if (!global.payload->finalized)
		return SourceResultType::FINISHED;

	while (out.count < PIPELINE_DEFAULT_CHUNK_SIZE)
	{
		if (PipelineCancelRequestedEvery(ctx, local.source_cursor))
			break;
		if (local.source_partition == UINT32_MAX)
		{
			const uint32_t claimed = pg_atomic_fetch_add_u32(
				&global.payload->source_partition_next, 1);
			if (claimed >= global.partition_count)
				break;
			local.source_partition = claimed;
			local.source_cursor = 0;
			local.source_segment_desc_dp = InvalidDsaPointer;
		}
		HashAggPartition &part = global.partitions[local.source_partition];
		if (part.segment_backed)
		{
			if (!DsaPointerIsValid(local.source_segment_desc_dp))
				local.source_segment_desc_dp = part.segment_first_desc_dp;
			while (DsaPointerIsValid(local.source_segment_desc_dp))
			{
				auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(
					dsa_get_address(ctx.dsa, local.source_segment_desc_dp));
				if (segment == nullptr)
					elog(ERROR, "pg_yaap: hash aggregate source segment missing");
				EnsureHashAggGlobalSegmentResident(ctx, part.segment_arena_dp, segment,
					global.partitions, global.partition_count, local.source_partition, nullptr);
				auto *segment_tdc = static_cast<TupleDataCollection *>(
					dsa_get_address(ctx.dsa, segment->payload_dp));
				const uint32_t segment_rows = pg_atomic_read_u32(&segment_tdc->row_count);
				buffer::YaapSharedSegmentReadLease lease;
				const buffer::YaapSegmentHandle handle{segment->arena_id,
					segment->segment_id, segment->generation};
				if (!buffer::YaapSharedSegmentAcquireRead(ctx.dsa, part.segment_arena_dp,
					handle, &lease))
					ereport(ERROR, (errmsg("pg_yaap: hash aggregate source segment read lease failed")));
				/* A single lease covers the output window.  Gather copies string
				 * bytes into the output chunk, so the consumed page can retire. */
				PG_TRY();
				{
					yaap::postgres::InvokeWithCppToPgBridge([&]() {
						if (CanBatchGatherDenseOutput(global.layout))
						{
							const uint32_t avail = segment_rows - local.source_cursor;
							const uint16_t space = static_cast<uint16_t>(PIPELINE_DEFAULT_CHUNK_SIZE - out.count);
							const uint16_t take = static_cast<uint16_t>(std::min<uint32_t>(avail, space));
							GatherDenseAggregateOutputBatch(global.layout, segment_tdc,
								local.source_cursor, take, out, out.count);
							local.source_cursor += take;
							out.count = static_cast<uint16_t>(out.count + take);
						}
						else
						{
							while (local.source_cursor < segment_rows && out.count < PIPELINE_DEFAULT_CHUNK_SIZE)
							{
								const uint8_t *row = TupleDataCollectionGetRowConst(segment_tdc,
									local.source_cursor++);
								GatherDense(global.layout, segment_tdc, row, out, out.count++, ctx.dsa, &ctx.runtime_params);
							}
						}
						if (local.source_cursor >= segment_rows)
							FreeAggListBlocksForTdc(ctx.dsa, global.layout, segment_tdc,
								ResolveBufferState(ctx));
					});
				}
				PG_CATCH();
				{
					buffer::YaapSharedSegmentReleaseRead(ctx.dsa, part.segment_arena_dp, &lease);
					PG_RE_THROW();
				}
				PG_END_TRY();
				buffer::YaapSharedSegmentReleaseRead(ctx.dsa, part.segment_arena_dp, &lease);
				if (local.source_cursor >= segment_rows)
				{
					const dsa_pointer next = segment->chain_next_dp;
					auto *buffer_state = ResolveBufferState(ctx);
					const bool discard_resident = (buffer_state == nullptr ||
						buffer::YaapBufferOverSoftLimit(buffer_state));
					if (!buffer::YaapSharedSegmentRetire(ctx.dsa, buffer_state,
						part.segment_arena_dp, handle, discard_resident))
						ereport(ERROR, (errmsg("pg_yaap: hash aggregate source consumed segment retire failed")));
					part.segment_first_desc_dp = next;
					local.source_segment_desc_dp = next;
					local.source_cursor = 0;
				}
				if (out.count == PIPELINE_DEFAULT_CHUNK_SIZE)
					break;
			}

			if (!DsaPointerIsValid(local.source_segment_desc_dp))
			{
				RetireHashAggGlobalPartition(ctx, part);
				local.source_partition = UINT32_MAX;
				local.source_cursor = 0;
				continue;
			}
			continue;
		}
		TupleDataCollection *tdc = local.reloaded_tdc != nullptr
			? local.reloaded_tdc : ResolveTdc(ctx.dsa, part.tdc_dp);
		if (tdc == nullptr && DsaPointerIsValid(part.flat_spill_extent_dp) && ctx.control != nullptr)
		{
			auto *extent = static_cast<buffer::YaapSpillExtent *>(
				dsa_get_address(ctx.dsa, part.flat_spill_extent_dp));
			if (extent != nullptr)
			{
				if (local.reload_mcxt != nullptr)
				{
					MemoryContextDelete(local.reload_mcxt);
					local.reload_mcxt = nullptr;
					local.reloaded_tdc = nullptr;
				}
				local.reload_mcxt = AllocSetContextCreate(ctx.mcxt,
					"HashAggFlatSourceReload", ALLOCSET_DEFAULT_SIZES);
				buffer::YaapSpillStore spill(local.reload_mcxt);
				spill.AttachSharedFileSet(&ctx.control->spill_fileset, "pg_yaap_flatagg_read");
				local.reloaded_tdc = buffer::YaapSegmentedTdcReload(
					*extent, &spill, local.reload_mcxt, layout_dp_);
				spill.DeleteSharedFile(extent->file_name);
				if (local.reloaded_tdc != nullptr)
					local.reloaded_tdc->finalized = true;
				tdc = local.reloaded_tdc;
			}
			dsa_free(ctx.dsa, part.flat_spill_extent_dp);
			part.flat_spill_extent_dp = InvalidDsaPointer;
		}
		if (tdc == nullptr || !tdc->finalized)
			return SourceResultType::FINISHED;

		const uint32_t row_count = pg_atomic_read_u32(&tdc->row_count);
		if (local.source_cursor < row_count && CanBatchGatherDenseOutput(global.layout))
		{
			const uint32_t avail = row_count - local.source_cursor;
			const uint16_t space = static_cast<uint16_t>(PIPELINE_DEFAULT_CHUNK_SIZE - out.count);
			const uint16_t take = static_cast<uint16_t>(std::min<uint32_t>(avail, space));
			GatherDenseAggregateOutputBatch(global.layout, tdc,
				local.source_cursor, take, out, out.count);
			local.source_cursor += take;
			out.count = static_cast<uint16_t>(out.count + take);
		}
		else
		{
			while (local.source_cursor < row_count && out.count < PIPELINE_DEFAULT_CHUNK_SIZE)
			{
				const uint8_t *row = TupleDataCollectionGetRowConst(tdc, local.source_cursor++);
				GatherDense(global.layout, tdc, row, out, out.count++, ctx.dsa, &ctx.runtime_params);
			}
		}
		if (local.source_cursor >= row_count)
		{
			FreeAggListBlocksForTdc(ctx.dsa, global.layout, tdc, ResolveBufferState(ctx));
			if (local.reload_mcxt != nullptr)
			{
				MemoryContextDelete(local.reload_mcxt);
				local.reload_mcxt = nullptr;
				local.reloaded_tdc = nullptr;
			}
			CleanupPartitionSpillState(ctx, part);
			if (DsaPointerIsValid(part.aht_dp))
			{
				DestroyAht(ctx, part.aht_dp);
				part.aht_dp = InvalidDsaPointer;
			}
			if (DsaPointerIsValid(part.tdc_dp))
			{
				dsa_free(ctx.dsa, part.tdc_dp);
				part.tdc_dp = InvalidDsaPointer;
			}
			local.source_partition = UINT32_MAX;
			local.source_cursor = 0;
			local.source_segment_desc_dp = InvalidDsaPointer;
		}
	}

	return out.count > 0 ? SourceResultType::HAVE_MORE_OUTPUT : SourceResultType::FINISHED;
}

std::unique_ptr<OperatorState>
ExecHashAggregate::GetOperatorState(ExecCtx &ctx)
{
	(void) ctx;
	return std::make_unique<HashAggOperatorState>();
}

OperatorResultType
ExecHashAggregate::Execute(ExecCtx &ctx, PipelineChunk &in, PipelineChunk &out, OperatorState &state)
{
	(void) ctx;
	auto &op_state = static_cast<HashAggOperatorState &>(state);
	if (op_state.current_input_drained)
	{
		op_state.current_input_drained = false;
		out.reset();
		return OperatorResultType::NEED_MORE_INPUT;
	}
	if (in.is_encoded())
		in.flatten();
	out.Reference(in);
	op_state.current_input_drained = out.count > 0;
	return out.count > 0 ? OperatorResultType::HAVE_MORE_OUTPUT
	                      : OperatorResultType::NEED_MORE_INPUT;
}

void
ExecHashAggregate::ReleaseHashAggSharedResources(ExecCtx &ctx)
{
	if (type() != ExecOperatorType::HASH_AGGREGATE || ctx.dsa == nullptr)
		return;
	dsa_pointer payload_dp = LoadSharedPayloadFromDescriptor(this);
	if (!DsaPointerIsValid(payload_dp))
		payload_dp = shared_payload_dp_;
	HashAggSharedPayload *payload = ResolvePayload(ctx.dsa, payload_dp);
	if (payload == nullptr)
		return;

	if (HashAggPartition *parts = ResolvePartitions(ctx.dsa, payload))
	{
		for (uint32_t p = 0; p < payload->partition_count; ++p)
			ReleasePartitionBacking(ctx, parts[p]);
		dsa_free(ctx.dsa, payload->partitions_dp);
		payload->partitions_dp = InvalidDsaPointer;
	}

	if (DsaPointerIsValid(payload->distinct_partitions_dps_dp) &&
		payload->distinct_agg_count > 0)
	{
		auto *parts_dps = static_cast<dsa_pointer *>(
			dsa_get_address(ctx.dsa, payload->distinct_partitions_dps_dp));
		if (parts_dps != nullptr)
		{
			for (uint16_t d = 0; d < payload->distinct_agg_count; ++d)
			{
				if (!DsaPointerIsValid(parts_dps[d]))
					continue;
				auto *dparts = static_cast<HashAggPartition *>(
					dsa_get_address(ctx.dsa, parts_dps[d]));
				if (dparts != nullptr)
				{
					for (uint32_t p = 0; p < payload->partition_count; ++p)
						ReleasePartitionBacking(ctx, dparts[p]);
				}
				if (parts_dps[d] == payload->distinct_partitions_dp)
					payload->distinct_partitions_dp = InvalidDsaPointer;
				dsa_free(ctx.dsa, parts_dps[d]);
				parts_dps[d] = InvalidDsaPointer;
			}
		}
		dsa_free(ctx.dsa, payload->distinct_partitions_dps_dp);
		payload->distinct_partitions_dps_dp = InvalidDsaPointer;
	}
	if (DsaPointerIsValid(payload->distinct_partitions_dp))
	{
		auto *dparts = static_cast<HashAggPartition *>(
			dsa_get_address(ctx.dsa, payload->distinct_partitions_dp));
		if (dparts != nullptr)
		{
			for (uint32_t p = 0; p < payload->partition_count; ++p)
				ReleasePartitionBacking(ctx, dparts[p]);
		}
		dsa_free(ctx.dsa, payload->distinct_partitions_dp);
		payload->distinct_partitions_dp = InvalidDsaPointer;
	}

	if (DsaPointerIsValid(payload->local_partitions_registry_dp))
	{
		auto *registry = ResolveLocalRegistry(ctx.dsa, payload);
		if (registry != nullptr)
		{
			for (uint32_t slot = 0; slot < payload->local_state_slot_count; ++slot)
			{
				if (!DsaPointerIsValid(registry[slot]))
					continue;
				auto *lparts = static_cast<HashAggPartition *>(
					dsa_get_address(ctx.dsa, registry[slot]));
				if (lparts != nullptr)
				{
					for (uint32_t p = 0; p < payload->partition_count; ++p)
						ReleasePartitionBacking(ctx, lparts[p]);
				}
				dsa_free(ctx.dsa, registry[slot]);
				registry[slot] = InvalidDsaPointer;
			}
		}
		dsa_free(ctx.dsa, payload->local_partitions_registry_dp);
		payload->local_partitions_registry_dp = InvalidDsaPointer;
	}

	ReleaseLocalBypassSlabs(ctx, payload);
	if (DsaPointerIsValid(payload->local_bypass_slabs_dp))
	{
		dsa_free(ctx.dsa, payload->local_bypass_slabs_dp);
		payload->local_bypass_slabs_dp = InvalidDsaPointer;
	}

	if (DsaPointerIsValid(payload->publication_dp))
	{
		if (auto *buffer_state = ResolveBufferState(ctx); buffer_state != nullptr)
			buffer::YaapSegmentPublicationDirectoryDestroy(ctx.dsa, buffer_state,
				payload->publication_dp);
		payload->publication_dp = InvalidDsaPointer;
	}
}

void
ExecHashAggregate::ReleaseAfterConsumerRun(ExecCtx &ctx)
{
	ReleaseHashAggSharedResources(ctx);
}

void
ExecHashAggregate::ReleaseAtQueryEnd(ExecCtx &ctx)
{
	ReleaseHashAggSharedResources(ctx);
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
