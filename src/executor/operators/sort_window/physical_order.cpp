#include "operators/sort_window/physical_order.hpp"

extern "C" {
#include "postgres.h"
#include "miscadmin.h"
#include "utils/elog.h"
#include "utils/tuplesort.h"
#include "parser/parse_oper.h"
#include "utils/lsyscache.h"
#include "utils/builtins.h"
#include "utils/memutils.h"
#include "utils/varlena.h"
#include "executor/tuptable.h"
}

#include <algorithm>
#include <cstring>
#include <vector>

#include "functions/kernels/kernel_common.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"
#include "postgres/types/pg_edge_codec.hpp"
#include "types/temporal_compare.hpp"
#include "vector/pg_data_chunk.hpp"
#include "common/cancel.hpp"
#include "runtime/execution_slots.hpp"
#include "runtime/pipeline_descriptor.hpp"
#include "row_store/tuple_data_ops.hpp"
#include "common/pipeline_types.hpp"
#include "buffer_manager/yaap_shared_segment_arena.hpp"

namespace pg_yaap {
namespace pipeline {

namespace {

static constexpr bool kEnableOrderSegmentBacking = true;

static TupleDataCollection *
ResolveTdc(dsa_area *dsa, dsa_pointer tdc_dp)
{
	if (!DsaPointerIsValid(tdc_dp))
		return nullptr;
	return static_cast<TupleDataCollection *>(dsa_get_address(dsa, tdc_dp));
}

static buffer::YaapBufferSharedState *
ResolveBufferState(const ExecCtx &ctx)
{
	if (ctx.control == nullptr || !DsaPointerIsValid(ctx.control->buffer_state_root))
		return nullptr;
	return static_cast<buffer::YaapBufferSharedState *>(
		dsa_get_address(ctx.dsa, ctx.control->buffer_state_root));
}

static uint32_t
ResolveOrderArenaId(const ExecCtx &ctx, dsa_pointer arena_dp)
{
	if (ctx.dsa != nullptr && DsaPointerIsValid(arena_dp))
	{
		if (const auto *arena = buffer::YaapSharedSegmentArenaResolve(ctx.dsa, arena_dp))
			return arena->arena_id;
	}
	if (ctx.control != nullptr && arena_dp == ctx.control->shared_segment_arena_root)
		return 1u;
	return 0u;
}

static void
SyncOrderGlobalStateFromPayload(ExecCtx &ctx, OrderGlobalState &global)
{
	if (global.shared_payload == nullptr)
		return;
	auto *payload = global.shared_payload;
	global.payload = ResolveTdc(ctx.dsa, payload->tdc_dp);
	if (payload->segment_backed && global.segmented_writer_initialized &&
		DsaPointerIsValid(payload->segment_arena_dp))
	{
		const uint32_t arena_id = ResolveOrderArenaId(ctx, payload->segment_arena_dp);
		if (payload->segment_id != UINT32_MAX)
			global.segmented_writer.active = {
				arena_id, payload->segment_id, payload->segment_generation};
		if (DsaPointerIsValid(payload->segment_first_desc_dp))
		{
			const auto *first_seg = static_cast<const buffer::YaapSharedSegmentDesc *>(
				dsa_get_address(ctx.dsa, payload->segment_first_desc_dp));
			if (first_seg != nullptr)
				global.segmented_writer.first = {
					first_seg->arena_id, first_seg->segment_id, first_seg->generation};
		}
		global.segmented_writer.row_count = payload->segment_row_count;
		if (global.payload != nullptr)
		{
			global.segmented_writer.row_width = global.payload->row_width;
			global.segmented_writer.row_capacity = global.payload->row_capacity;
			global.segmented_writer.heap_capacity = global.payload->heap_capacity;
		}
	}
}

static inline int
CompareOrderSortStrings(const char *lhs_ptr,
						uint32_t lhs_len,
						const char *rhs_ptr,
						uint32_t rhs_len,
						uint8_t col_flags,
						Oid collation_oid)
{
	if ((col_flags & kTdcColFlagIsInterval) != 0)
		return yaap::core::CompareIntervalBytes(lhs_ptr, lhs_len, rhs_ptr, rhs_len);
	if ((col_flags & kTdcColFlagIsTimetz) != 0)
		return yaap::core::CompareTimetzBytes(lhs_ptr, lhs_len, rhs_ptr, rhs_len);
	const char *lptr = lhs_ptr != nullptr ? lhs_ptr : "";
	const char *rptr = rhs_ptr != nullptr ? rhs_ptr : "";
	if ((col_flags & kTdcColFlagTrimsTrailingSpaces) != 0)
	{
		while (lhs_len > 0 && lptr[lhs_len - 1] == ' ')
			--lhs_len;
		while (rhs_len > 0 && rptr[rhs_len - 1] == ' ')
			--rhs_len;
	}
	if (OidIsValid(collation_oid))
	{
		const int c = varstr_cmp(lptr, static_cast<int>(lhs_len),
								 rptr, static_cast<int>(rhs_len),
								 collation_oid);
		return (c < 0) ? -1 : (c > 0 ? 1 : 0);
	}
	const uint32_t cmp_len = lhs_len < rhs_len ? lhs_len : rhs_len;
	const int cmp = cmp_len > 0 ? std::memcmp(lptr, rptr, cmp_len) : 0;
	if (cmp != 0)
		return cmp < 0 ? -1 : 1;
	return (lhs_len < rhs_len) ? -1 : (lhs_len > rhs_len ? 1 : 0);
}

static bool
StoredOrderRowsArePeers(const TupleDataLayout *layout,
						const SortKeyDesc *sort_keys,
						uint16_t n_sort_keys,
						const TupleDataCollection *tdc_a,
						const uint8_t *row_a,
						const TupleDataCollection *tdc_b,
						const uint8_t *row_b)
{
	for (uint16_t key_idx = 0; key_idx < n_sort_keys; ++key_idx)
	{
		const SortKeyDesc &key = sort_keys[key_idx];
		if (key.col_idx >= layout->column_count)
			continue;
		const bool null_a = TupleDataLayoutColumnIsNull(layout, row_a, key.col_idx);
		const bool null_b = TupleDataLayoutColumnIsNull(layout, row_b, key.col_idx);
		if (null_a != null_b)
			return false;
		if (null_a)
			continue;
		const TdcColumnDesc &col = layout->columns[key.col_idx];
		int cmp = 0;
		switch (col.kind)
		{
			case TdcColumnKind::UINT8:
			{
				uint8_t va = 0, vb = 0;
				std::memcpy(&va, row_a + col.offset, sizeof(va));
				std::memcpy(&vb, row_b + col.offset, sizeof(vb));
				cmp = (va < vb) ? -1 : (va > vb) ? 1 : 0;
				break;
			}
			case TdcColumnKind::INT16:
			{
				int16_t va = 0, vb = 0;
				std::memcpy(&va, row_a + col.offset, sizeof(va));
				std::memcpy(&vb, row_b + col.offset, sizeof(vb));
				cmp = (va < vb) ? -1 : (va > vb) ? 1 : 0;
				break;
			}
			case TdcColumnKind::INT32:
			{
				int32_t va = 0, vb = 0;
				std::memcpy(&va, row_a + col.offset, sizeof(va));
				std::memcpy(&vb, row_b + col.offset, sizeof(vb));
				cmp = (va < vb) ? -1 : (va > vb) ? 1 : 0;
				break;
			}
			case TdcColumnKind::UINT32:
			{
				uint32_t va = 0, vb = 0;
				std::memcpy(&va, row_a + col.offset, sizeof(va));
				std::memcpy(&vb, row_b + col.offset, sizeof(vb));
				cmp = (va < vb) ? -1 : (va > vb) ? 1 : 0;
				break;
			}
			case TdcColumnKind::INT64:
			{
				int64_t va = 0, vb = 0;
				std::memcpy(&va, row_a + col.offset, sizeof(va));
				std::memcpy(&vb, row_b + col.offset, sizeof(vb));
				cmp = (va < vb) ? -1 : (va > vb) ? 1 : 0;
				break;
			}
			case TdcColumnKind::INT128:
			{
				NumericWideInt va = 0, vb = 0;
				std::memcpy(&va, row_a + col.offset, sizeof(va));
				std::memcpy(&vb, row_b + col.offset, sizeof(vb));
				cmp = (va < vb) ? -1 : (va > vb) ? 1 : 0;
				break;
			}
			case TdcColumnKind::FLOAT32:
			{
				float va = 0, vb = 0;
				std::memcpy(&va, row_a + col.offset, sizeof(va));
				std::memcpy(&vb, row_b + col.offset, sizeof(vb));
				cmp = ::yaap::core::kernels::CompareFloatPg(va, vb);
				break;
			}
			case TdcColumnKind::FLOAT64:
			{
				double va = 0, vb = 0;
				std::memcpy(&va, row_a + col.offset, sizeof(va));
				std::memcpy(&vb, row_b + col.offset, sizeof(vb));
				cmp = ::yaap::core::kernels::CompareDoublePg(va, vb);
				break;
			}
			case TdcColumnKind::STRING_REF:
			{
				VecStringRef ref_a{};
				VecStringRef ref_b{};
				std::memcpy(&ref_a, row_a + col.offset, sizeof(ref_a));
				std::memcpy(&ref_b, row_b + col.offset, sizeof(ref_b));
				const char *ptr_a = VecStringRefDataPtr(ref_a,
					tdc_a != nullptr ? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(tdc_a)) : nullptr);
				const char *ptr_b = VecStringRefDataPtr(ref_b,
					tdc_b != nullptr ? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(tdc_b)) : nullptr);
				cmp = CompareOrderSortStrings(ptr_a, ref_a.len, ptr_b, ref_b.len,
											  col.flags, key.collation_oid);
				break;
			}
		}
		if (cmp != 0)
			return false;
	}
	return true;
}

static void
RetireOrderSegmentsIfNeeded(ExecCtx &ctx, OrderSharedPayload *shared)
{
	if (shared == nullptr || !shared->segment_backed || shared->segments_retired)
		return;
	auto *budget = ResolveBufferState(ctx);
	for (dsa_pointer dp = shared->segment_first_desc_dp; DsaPointerIsValid(dp);)
	{
		auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(dsa_get_address(ctx.dsa, dp));
		dp = segment->chain_next_dp;
		if (pg_atomic_read_u32(&segment->state) ==
			static_cast<uint32_t>(buffer::YaapSharedSegmentState::WRITABLE_LOCAL))
		{
			buffer::YaapSharedSegmentSeal(segment);
			buffer::YaapSharedSegmentPublish(segment);
		}
		const buffer::YaapSegmentHandle handle{
			segment->arena_id, segment->segment_id, segment->generation};
		(void) buffer::YaapSharedSegmentRetire(ctx.dsa, budget, shared->segment_arena_dp, handle);
	}
	shared->segments_retired = true;
	shared->tdc_dp = InvalidDsaPointer;
}

static void
EnsureOrderSegmentResident(ExecCtx &ctx, dsa_pointer arena_dp,
							   buffer::YaapSharedSegmentDesc *segment)
{
	if (segment == nullptr)
		ereport(ERROR, (errmsg("pg_yaap: order segment descriptor missing")));
	if (pg_atomic_read_u32(&segment->state) ==
		static_cast<uint32_t>(buffer::YaapSharedSegmentState::SPILLED))
	{
		if (ctx.control == nullptr)
			ereport(ERROR, (errmsg("pg_yaap: order spill control missing")));
		const buffer::YaapSegmentHandle handle{segment->arena_id, segment->segment_id,
			segment->generation};
		buffer::YaapSpillStore spill(ctx.mcxt);
		spill.AttachSharedFileSet(&ctx.control->spill_fileset,
			segment->spill_extent.file_name);
		if (!buffer::YaapSharedSegmentReload(ctx.dsa, ResolveBufferState(ctx), handle,
			arena_dp, &spill, segment->spill_extent))
		{
			for (uint32_t retry = 0; retry < 1000; ++retry)
			{
				const uint32_t state = pg_atomic_read_u32(&segment->state);
				if (state == static_cast<uint32_t>(buffer::YaapSharedSegmentState::PUBLISHED))
					break;
				if (state != static_cast<uint32_t>(buffer::YaapSharedSegmentState::RELOADING) &&
					state != static_cast<uint32_t>(buffer::YaapSharedSegmentState::WRITABLE_LOCAL))
					ereport(ERROR, (errmsg("pg_yaap: order segment reload entered invalid state")));
				pg_usleep(100L);
			}
		}
		if (pg_atomic_read_u32(&segment->state) ==
			static_cast<uint32_t>(buffer::YaapSharedSegmentState::WRITABLE_LOCAL))
		{
			buffer::YaapSharedSegmentSeal(segment);
			buffer::YaapSharedSegmentPublish(segment);
		}
	}
	if (pg_atomic_read_u32(&segment->state) !=
		static_cast<uint32_t>(buffer::YaapSharedSegmentState::PUBLISHED) ||
		!DsaPointerIsValid(segment->payload_dp))
		ereport(ERROR, (errmsg("pg_yaap: order segment is not readable")));
}

static void
CopyTdcRow(const TupleDataLayout *layout,
	       const TupleDataCollection *src_tdc,
	       const uint8_t *src_row,
	       TupleDataCollection *dst_tdc,
	       uint8_t *dst_row)
{
	for (uint16_t col_idx = 0; col_idx < layout->column_count; ++col_idx)
	{
		const TdcColumnDesc &col = layout->columns[col_idx];
		if (col.kind != TdcColumnKind::STRING_REF)
		{
			std::memcpy(dst_row + col.offset, src_row + col.offset, col.width);
			continue;
		}

		VecStringRef src_ref;
		std::memcpy(&src_ref, src_row + col.offset, sizeof(src_ref));
		const char *src_ptr = VecStringRefDataPtr(src_ref,
			src_tdc != nullptr ? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(src_tdc)) : nullptr);
		VecStringRef dst_ref;
		if (!TupleDataCollectionStoreStringBytes(dst_tdc, src_ptr, src_ref.len, &dst_ref))
			elog(ERROR, "pg_yaap: order TDC grow ran out of heap");
		std::memcpy(dst_row + col.offset, &dst_ref, sizeof(dst_ref));
	}

	for (uint16_t agg_idx = 0; agg_idx < layout->aggregate_count; ++agg_idx)
	{
		const TdcAggregateDesc &agg = layout->aggregates[agg_idx];
		const uint16_t width = TupleDataLayoutAggregateWidth(agg.kind);
		std::memcpy(dst_row + agg.offset, src_row + agg.offset, width);
	}
	if (layout->validity_width > 0)
		std::memcpy(dst_row + TupleDataLayoutValidityOffset(layout),
			src_row + TupleDataLayoutValidityOffset(layout), layout->validity_width);
}

static dsa_pointer
GrowOrderTdc(ExecCtx &ctx, OrderGlobalState &global, uint32_t required_heap_bytes)
{
	if (global.shared_payload == nullptr)
		elog(ERROR, "pg_yaap: order shared payload wrapper missing during grow");
	dsa_pointer old_tdc_dp = global.shared_payload->tdc_dp;
	const bool old_segment_backed = global.shared_payload->segment_backed;
	TupleDataCollection *old_tdc = global.payload;
	if (old_tdc == nullptr || global.payload_layout == nullptr)
		elog(ERROR, "pg_yaap: order TDC missing during grow");
	const uint32_t old_count = pg_atomic_read_u32(&old_tdc->row_count);
	uint32_t new_capacity = std::max(old_tdc->row_capacity * 2u, old_count + 1u);
	new_capacity = TupleDataCollectionClampRowCapacity(new_capacity,
		old_tdc->row_width,
		required_heap_bytes,
		old_count + 1u);
	const uint32_t heap_capacity = TupleDataCollectionGrowHeapCapacity(global.payload_layout,
		old_tdc,
		new_capacity,
		required_heap_bytes);
	dsa_pointer new_tdc_dp = TupleDataCollectionAllocate(ctx.dsa,
		new_capacity,
		old_tdc->row_width,
		heap_capacity);
	TupleDataCollection *new_tdc = ResolveTdc(ctx.dsa, new_tdc_dp);
	TupleDataCollectionInit(new_tdc,
		new_capacity,
		old_tdc->row_width,
		global.payload_layout_dp,
		heap_capacity);
	for (uint32_t row_idx = 0; row_idx < old_count; ++row_idx)
	{
		uint8_t *dst = nullptr;
		const uint32_t copied_idx = TupleDataCollectionAppendRow(new_tdc, &dst);
		if (copied_idx == TDC_INVALID_ROW_INDEX)
			elog(ERROR, "pg_yaap: order TDC grow copy overflow");
		CopyTdcRow(global.payload_layout,
			old_tdc,
			TupleDataCollectionGetRowConst(old_tdc, row_idx),
			new_tdc,
			dst);
	}
	global.shared_payload->tdc_dp = new_tdc_dp;
	if (old_segment_backed)
	{
		auto *state = ResolveBufferState(ctx);
		buffer::YaapSegmentHandle handle{
			ResolveOrderArenaId(ctx, global.shared_payload->segment_arena_dp),
			global.shared_payload->segment_id,
			global.shared_payload->segment_generation};
		auto *segment = buffer::YaapSharedSegmentResolve(ctx.dsa,
			global.shared_payload->segment_arena_dp, handle);
		if (segment != nullptr && pg_atomic_read_u32(&segment->state) ==
			static_cast<uint32_t>(buffer::YaapSharedSegmentState::WRITABLE_LOCAL))
		{
			buffer::YaapSharedSegmentSeal(segment);
			buffer::YaapSharedSegmentPublish(segment);
		}
		if (state == nullptr || !buffer::YaapSharedSegmentRetire(ctx.dsa, state,
				global.shared_payload->segment_arena_dp, handle))
			ereport(ERROR, (errmsg("pg_yaap: order segment retire during grow failed")));
		global.shared_payload->segment_backed = false;
	}
	global.payload = new_tdc;
	global.max_rows = new_capacity;
	if (DsaPointerIsValid(old_tdc_dp) && !old_segment_backed)
		dsa_free(ctx.dsa, old_tdc_dp);
	return global.shared_payload_dp;
}

}  /* namespace */

struct TdcExternalSorter::State {
 ExecCtx *ctx;
 const TupleDataLayout *layout;
 const TupleDataLayout *key_layout;
 const SortKeyDesc *keys;
 uint16_t nkeys;
 bool sequential;
 Tuplesortstate *sort;
 TupleDesc desc;
 TupleTableSlot *slot;
 MemoryContext row_context;
 buffer::YaapBufferSharedState *budget;
 uint64_t reservation;
};

TdcExternalSorter::TdcExternalSorter(ExecCtx &ctx, const TupleDataLayout *payload_layout,
 const TupleDataLayout *key_layout, const SortKeyDesc *keys, uint16_t nkeys,
 bool sequential_keys)
{
 state_ = static_cast<State *>(MemoryContextAllocZero(ctx.mcxt, sizeof(State)));
 State &s = *state_;
 s.ctx = &ctx; s.layout = payload_layout; s.key_layout = key_layout;
 s.keys = keys; s.nkeys = nkeys; s.sequential = sequential_keys;
 s.budget = ResolveBufferState(ctx);
 /* Reserve a bounded share, independent of the configured maximum. PG's
  * tuplesort owns run generation and bounded-fan-in merging. */
 s.reservation = s.budget != nullptr
   ? std::min<uint64_t>(16u * 1024u * 1024u, std::max<uint64_t>(64u * 1024u, s.budget->soft_limit / 8u))
   : 4u * 1024u * 1024u;
 if (s.budget != nullptr)
  buffer::YaapBufferChargeExternalBytes(s.budget, s.reservation, "external sort workspace");
 s.desc = CreateTemplateTupleDesc(nkeys + 1);
 AttrNumber attrs[TUPLE_DATA_MAX_COLUMNS];
 Oid operators[TUPLE_DATA_MAX_COLUMNS], collations[TUPLE_DATA_MAX_COLUMNS];
 bool nulls_first[TUPLE_DATA_MAX_COLUMNS];
 for (uint16_t k = 0; k < nkeys; ++k) {
  using yaap::postgres::PgEdgeCodec;
  using yaap::core::LogicalType;
  const auto &col = key_layout->columns[sequential_keys ? k : keys[k].col_idx];
  Oid type = InvalidOid;
  switch (col.kind)
  {
   case TdcColumnKind::UINT8:      type = PgEdgeCodec::PgTypeOidForLogicalType(LogicalType::Integer()); break;
   case TdcColumnKind::INT16:      type = PgEdgeCodec::PgTypeOidForLogicalType(LogicalType::Smallint()); break;
   case TdcColumnKind::INT32:      type = PgEdgeCodec::PgTypeOidForLogicalType(LogicalType::Integer()); break;
   case TdcColumnKind::UINT32:     type = PgEdgeCodec::PgTypeOidForLogicalType(LogicalType::UInteger()); break;
   case TdcColumnKind::INT64:      type = PgEdgeCodec::PgTypeOidForLogicalType(LogicalType::Bigint()); break;
   case TdcColumnKind::INT128:     type = PgEdgeCodec::PgTypeOidForLogicalType(LogicalType::Decimal()); break;
   case TdcColumnKind::FLOAT32:    type = PgEdgeCodec::PgTypeOidForLogicalType(LogicalType::Real()); break;
   case TdcColumnKind::FLOAT64:    type = PgEdgeCodec::PgTypeOidForLogicalType(LogicalType::Double()); break;
   case TdcColumnKind::STRING_REF:
    if ((col.flags & kTdcColFlagIsInterval) != 0)
     type = PgEdgeCodec::PgTypeOidForLogicalType(LogicalType::Interval());
    else if ((col.flags & kTdcColFlagIsTimetz) != 0)
     type = PgEdgeCodec::PgTypeOidForLogicalType(LogicalType::Timetz());
    else
     type = PgEdgeCodec::PgTypeOidForLogicalType(LogicalType::Varchar());
    break;
  }
  TupleDescInitEntry(s.desc, k + 1, nullptr, type, -1, 0);
  attrs[k] = k + 1;
  Oid lt, gt;
  get_sort_group_operators(type, true, false, true, &lt, nullptr, &gt, nullptr);
  operators[k] = keys == nullptr || keys[k].asc ? lt : gt;
  collations[k] = (col.kind == TdcColumnKind::STRING_REF &&
                   (col.flags & (kTdcColFlagIsInterval | kTdcColFlagIsTimetz)) == 0)
   ? ((keys != nullptr && OidIsValid(keys[k].collation_oid))
       ? keys[k].collation_oid
       : PgEdgeCodec::PgCCollationOid())
   : InvalidOid;
  nulls_first[k] = keys != nullptr && keys[k].nulls_first;
 }
 TupleDescInitEntry(s.desc, nkeys + 1, nullptr,
                    yaap::postgres::PgEdgeCodec::PgByteaTypeOid(), -1, 0);
 s.slot = MakeSingleTupleTableSlot(s.desc, &TTSOpsMinimalTuple);
 s.sort = tuplesort_begin_heap(s.desc, nkeys, attrs, operators, collations,
  nulls_first, static_cast<int>(s.reservation / 1024u), nullptr, TUPLESORT_NONE);
 s.row_context = AllocSetContextCreate(ctx.mcxt, "YAAP sort row", ALLOCSET_SMALL_SIZES);
}

TdcExternalSorter::~TdcExternalSorter()
{
 State &s = *state_;
 tuplesort_end(s.sort);
 ExecDropSingleTupleTableSlot(s.slot);
 FreeTupleDesc(s.desc);
 MemoryContextDelete(s.row_context);
 if (s.budget != nullptr)
  buffer::YaapBufferReleaseExternalBytes(s.budget, s.reservation);
 pfree(state_);
}

void TdcExternalSorter::Put(const TupleDataCollection *tdc, const uint8_t *row)
{
 State &s = *state_;
 MemoryContextReset(s.row_context);
 MemoryContext old = MemoryContextSwitchTo(s.row_context);
 ExecClearTuple(s.slot);
 for (uint16_t k = 0; k < s.nkeys; ++k) {
  const uint16_t key_col = s.sequential ? k : s.keys[k].col_idx;
  const auto &col = s.key_layout->columns[key_col];
  s.slot->tts_isnull[k] = TupleDataLayoutColumnIsNull(s.key_layout, row, key_col);
  if (s.slot->tts_isnull[k]) {
   s.slot->tts_values[k] = (Datum) 0;
   continue;
  }
  const uint8_t *value = row + col.offset;
  switch (col.kind) {
   case TdcColumnKind::UINT8:   { uint8_t v; memcpy(&v, value, sizeof(v)); s.slot->tts_values[k] = Int32GetDatum(static_cast<int32_t>(v)); break; }
   case TdcColumnKind::INT16:   { int16_t v; memcpy(&v, value, sizeof(v)); s.slot->tts_values[k] = Int16GetDatum(v); break; }
   case TdcColumnKind::INT32:   { int32_t v; memcpy(&v, value, sizeof(v)); s.slot->tts_values[k] = Int32GetDatum(v); break; }
   case TdcColumnKind::UINT32:  { uint32_t v; memcpy(&v, value, sizeof(v)); s.slot->tts_values[k] = ObjectIdGetDatum(static_cast<Oid>(v)); break; }
   case TdcColumnKind::INT64:   { int64_t v; memcpy(&v, value, sizeof(v)); s.slot->tts_values[k] = Int64GetDatum(v); break; }
   case TdcColumnKind::INT128:  { NumericWideInt v; memcpy(&v, value, sizeof(v)); s.slot->tts_values[k] = yaap::postgres::PgEdgeCodec::EncodeWideDecimalDatum(v, col.numeric_scale); break; }
   case TdcColumnKind::FLOAT32: { float v; memcpy(&v, value, sizeof(v)); s.slot->tts_values[k] = Float4GetDatum(v); break; }
   case TdcColumnKind::FLOAT64: { double v; memcpy(&v, value, sizeof(v)); s.slot->tts_values[k] = Float8GetDatum(v); break; }
   case TdcColumnKind::STRING_REF: {
    VecStringRef ref; memcpy(&ref, value, sizeof(ref));
    const char *ptr = VecStringRefDataPtr(ref, reinterpret_cast<const char *>(TupleDataCollectionHeapConst(tdc)));
    if ((col.flags & (kTdcColFlagIsInterval | kTdcColFlagIsTimetz)) != 0)
    {
     s.slot->tts_values[k] = yaap::postgres::PgEdgeCodec::EncodeTemporalDatum(
      ptr, ref.len, (col.flags & kTdcColFlagIsInterval) != 0);
     break;
    }
    uint32_t out_len = ref.len;
    if ((col.flags & kTdcColFlagTrimsTrailingSpaces) != 0 && ptr != nullptr)
    {
     while (out_len > 0 && ptr[out_len - 1] == ' ')
      --out_len;
    }
    s.slot->tts_values[k] = PointerGetDatum(cstring_to_text_with_len(ptr != nullptr ? ptr : "", out_len)); break;
   }
  }
 }
 const uint32_t heap = TupleDataCollectionRequiredHeapBytesForRow(s.layout, tdc, row);
 const size_t bytes = TupleDataCollectionAllocSize(1, s.layout->row_width, heap);
 auto *image = static_cast<bytea *>(palloc0(VARHDRSZ + bytes));
 SET_VARSIZE(image, VARHDRSZ + bytes);
 auto *packed = static_cast<TupleDataCollection *>(palloc0(bytes));
 TupleDataCollectionInit(packed, 1, s.layout->row_width, InvalidDsaPointer, heap);
 uint8_t *dst;
 TupleDataCollectionAppendRow(packed, &dst);
 CopyTdcRow(s.layout, tdc, row, packed, dst);
 memcpy(VARDATA(image), packed, bytes);
 s.slot->tts_values[s.nkeys] = PointerGetDatum(image);
 s.slot->tts_isnull[s.nkeys] = false;
 ExecStoreVirtualTuple(s.slot);
 tuplesort_puttupleslot(s.sort, s.slot);
 ExecClearTuple(s.slot);
 MemoryContextSwitchTo(old);
 MemoryContextReset(s.row_context);
}

void TdcExternalSorter::Perform() { tuplesort_performsort(state_->sort); }

const TupleDataCollection *TdcExternalSorter::Next()
{
 State &s = *state_;
 if (!tuplesort_gettupleslot(s.sort, true, false, s.slot, nullptr)) return nullptr;
 bool isnull;
 Datum value = slot_getattr(s.slot, s.nkeys + 1, &isnull);
 auto *image = DatumGetByteaPP(value);
 MemoryContextReset(s.row_context);
 auto *packed = static_cast<TupleDataCollection *>(MemoryContextAlloc(s.row_context, VARSIZE_ANY_EXHDR(image)));
 memcpy(packed, VARDATA_ANY(image), VARSIZE_ANY_EXHDR(image));
 return packed;
}

void SpillCompletedTdcSegments(ExecCtx &ctx, dsa_pointer arena_dp,
 dsa_pointer first_dp, const char *prefix)
{
 auto *budget = ResolveBufferState(ctx);
 auto *arena = buffer::YaapSharedSegmentArenaResolve(ctx.dsa, arena_dp);
 if (budget == nullptr || arena == nullptr || ctx.control == nullptr) return;
 const uint64_t target = budget->soft_limit > arena->segment_size
   ? budget->soft_limit - arena->segment_size : 0;
 if (buffer::YaapBufferResidentBytes(budget) <= target) return;
 buffer::YaapSpillStore spill(ctx.mcxt);
 static uint64_t spill_sequence = 0;
 char file_name[64];
 snprintf(file_name, sizeof(file_name), "%.24s_%d_%llu", prefix, MyProcPid,
   static_cast<unsigned long long>(spill_sequence++));
 spill.AttachSharedFileSet(&ctx.control->spill_fileset, file_name);
 for (dsa_pointer dp = first_dp; DsaPointerIsValid(dp);) {
  auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(dsa_get_address(ctx.dsa, dp));
  dp = segment->chain_next_dp;
  if (pg_atomic_read_u32(&segment->state) != static_cast<uint32_t>(buffer::YaapSharedSegmentState::PUBLISHED)) continue;
  buffer::YaapSpillExtent extent{};
  if (!buffer::YaapSharedSegmentSpill(ctx.dsa, budget,
    {segment->arena_id, segment->segment_id, segment->generation}, arena_dp, &spill, &extent))
   ereport(ERROR, (errmsg("pg_yaap: completed sort/output segment spill failed")));
  if (buffer::YaapBufferResidentBytes(budget) <= target) break;
 }
}

int
PhysicalOrder::MaxThreads(ExecCtx &ctx) const
{
	return static_cast<int>(ExecutionWorkerCount(ctx));
}

void
PhysicalOrder::InitializeSharedSinkState(ExecCtx &ctx)
{
	dsa_pointer payload_layout_dp = payload_layout_dp_;
	if (!DsaPointerIsValid(payload_layout_dp) && desc_ != nullptr)
		payload_layout_dp = desc_->body.order.payload_layout;
	const TupleDataLayout *payload_layout = DsaPointerIsValid(payload_layout_dp)
		? static_cast<const TupleDataLayout *>(dsa_get_address(ctx.dsa, payload_layout_dp))
		: nullptr;

	dsa_pointer shared_payload_dp = LoadSharedPayloadFromDescriptor(this);
	if (!DsaPointerIsValid(shared_payload_dp))
		shared_payload_dp = shared_payload_dp_;
	if (DsaPointerIsValid(shared_payload_dp))
		return;

	const uint32_t max_rows = desc_ != nullptr ? desc_->body.order.max_rows : max_rows_;
	shared_payload_dp = dsa_allocate0(ctx.dsa, sizeof(OrderSharedPayload));
	auto *shared_payload = static_cast<OrderSharedPayload *>(
		dsa_get_address(ctx.dsa, shared_payload_dp));
	LWLockInitialize(&shared_payload->mutex, LWTRANCHE_PARALLEL_QUERY_DSA);
	const uint32_t row_width = payload_layout != nullptr ? payload_layout->row_width : 8;
	uint32_t initial_rows = std::max<uint32_t>(1, std::min<uint32_t>(max_rows, 16384u));
	uint32_t heap_capacity = TupleDataCollectionDefaultHeapCapacity(payload_layout,
		initial_rows);
	uint64_t required = offsetof(TupleDataCollection, rows) +
		static_cast<uint64_t>(initial_rows) * row_width + heap_capacity;
	auto *buffer_state = ResolveBufferState(ctx);
	auto *arena = ctx.control != nullptr ? buffer::YaapSharedSegmentArenaResolve(
		ctx.dsa, ctx.control->shared_segment_arena_root) : nullptr;
	while (arena != nullptr && required > arena->segment_size && initial_rows > 1) {
		initial_rows = std::max<uint32_t>(1, initial_rows / 2);
		heap_capacity = TupleDataCollectionDefaultHeapCapacity(payload_layout, initial_rows);
		required = offsetof(TupleDataCollection, rows) +
			static_cast<uint64_t>(initial_rows) * row_width + heap_capacity;
	}
	if (kEnableOrderSegmentBacking && buffer_state != nullptr && arena != nullptr && required <= arena->segment_size)
	{
		const auto handle = buffer::YaapSharedSegmentArenaAllocate(ctx.dsa, buffer_state,
			ctx.control->shared_segment_arena_root, static_cast<uint32_t>(std::max(ctx.worker_index, 0)));
		auto *segment = buffer::YaapSharedSegmentResolve(ctx.dsa,
			ctx.control->shared_segment_arena_root, handle);
		shared_payload->tdc_dp = segment->payload_dp;
		shared_payload->segment_arena_dp = ctx.control->shared_segment_arena_root;
		shared_payload->segment_first_desc_dp = segment->self_dp;
		shared_payload->segment_id = handle.segment_id;
		shared_payload->segment_generation = handle.generation;
		shared_payload->segment_row_count = 0;
		shared_payload->segment_backed = true;
	}
	else
	{
		const uint32_t flat_heap_capacity = TupleDataCollectionDefaultHeapCapacity(
			payload_layout, max_rows);
		shared_payload->tdc_dp = TupleDataCollectionAllocate(ctx.dsa,
			max_rows, row_width, flat_heap_capacity);
		heap_capacity = flat_heap_capacity;
	}
	TupleDataCollection *payload = ResolveTdc(ctx.dsa, shared_payload->tdc_dp);
	TupleDataCollectionInit(payload,
		shared_payload->segment_backed ? initial_rows : max_rows,
		row_width,
		payload_layout_dp,
		heap_capacity);
	StoreSharedPayloadOnDescriptor(this, shared_payload_dp);
}

std::unique_ptr<GlobalSinkState>
PhysicalOrder::GetGlobalSinkState(ExecCtx &ctx)
{
	auto state = std::make_unique<OrderGlobalState>();
	state->dsa = ctx.dsa;
	state->desc = desc_;
	state->sort_keys_dp = sort_keys_dp_;
	state->n_sort_keys = n_sort_keys_;
	state->key_layout_dp = key_layout_dp_;
	state->payload_layout_dp = payload_layout_dp_;
	state->shared_payload_dp = LoadSharedPayloadFromDescriptor(this);
	if (!DsaPointerIsValid(state->shared_payload_dp))
		state->shared_payload_dp = shared_payload_dp_;
	state->max_rows = desc_ != nullptr ? desc_->body.order.max_rows : max_rows_;

	if (!DsaPointerIsValid(state->sort_keys_dp) && desc_ != nullptr)
	{
		state->sort_keys_dp = desc_->body.order.sort_keys;
		state->n_sort_keys = desc_->body.order.n_sort_keys;
	}
	if (!DsaPointerIsValid(state->key_layout_dp) && desc_ != nullptr)
		state->key_layout_dp = desc_->body.order.key_layout;
	if (!DsaPointerIsValid(state->payload_layout_dp) && desc_ != nullptr)
		state->payload_layout_dp = desc_->body.order.payload_layout;
	if (DsaPointerIsValid(state->sort_keys_dp))
		state->sort_keys = static_cast<const SortKeyDesc *>(dsa_get_address(ctx.dsa, state->sort_keys_dp));
	if (DsaPointerIsValid(state->key_layout_dp))
		state->key_layout = static_cast<const TupleDataLayout *>(dsa_get_address(ctx.dsa, state->key_layout_dp));
	if (DsaPointerIsValid(state->payload_layout_dp))
		state->payload_layout = static_cast<const TupleDataLayout *>(dsa_get_address(ctx.dsa, state->payload_layout_dp));

	if (DsaPointerIsValid(state->shared_payload_dp) ||
		(state->shared_payload_dp = LoadSharedPayloadFromDescriptor(this), DsaPointerIsValid(state->shared_payload_dp)))
	{
		state->shared_payload = static_cast<OrderSharedPayload *>(
			dsa_get_address(ctx.dsa, state->shared_payload_dp));
		state->payload = ResolveTdc(ctx.dsa, state->shared_payload->tdc_dp);
	}

	return state;
}

std::unique_ptr<LocalSinkState>
PhysicalOrder::GetLocalSinkState(ExecCtx &ctx, GlobalSinkState &gstate)
{
	auto &global = static_cast<OrderGlobalState &>(gstate);
	if (global.shared_payload == nullptr)
		elog(ERROR, "pg_yaap: order sink payload not initialized");
	LWLockAcquire(&global.shared_payload->mutex, LW_SHARED);
	PG_TRY();
	{
		yaap::postgres::InvokeWithCppToPgBridge([&]() {
			global.payload = ResolveTdc(ctx.dsa, global.shared_payload->tdc_dp);
			if (global.payload == nullptr)
				elog(ERROR, "pg_yaap: order sink payload TDC not initialized");
			if (global.shared_payload->segment_backed && !global.segmented_writer_initialized)
			{
				/* The RUN task can start in a different backend from activation. */
				const auto &payload = *global.shared_payload;
				const uint32_t arena_id = ResolveOrderArenaId(ctx, payload.segment_arena_dp);
				const buffer::YaapSegmentHandle tail{arena_id, payload.segment_id, payload.segment_generation};
				if (buffer::YaapSharedSegmentResolve(ctx.dsa, payload.segment_arena_dp, tail) == nullptr)
					elog(ERROR, "pg_yaap: order sink segment not initialized");
				buffer::YaapSegmentHandle first_handle = tail;
				if (DsaPointerIsValid(payload.segment_first_desc_dp))
				{
					const auto *first_seg = static_cast<const buffer::YaapSharedSegmentDesc *>(
						dsa_get_address(ctx.dsa, payload.segment_first_desc_dp));
					if (first_seg != nullptr)
						first_handle = buffer::YaapSegmentHandle{first_seg->arena_id, first_seg->segment_id, first_seg->generation};
				}
				auto &writer = global.segmented_writer;
				buffer::YaapSegmentedTdcInit(&writer, payload.segment_arena_dp, global.payload_layout_dp,
					static_cast<uint32_t>(std::max(ctx.worker_index, 0)), global.payload->row_width,
					global.payload->row_capacity, global.payload->heap_capacity, 0, "order writer");
				writer.first = first_handle;
				writer.active = tail;
				writer.segment_count = 1;
				writer.row_count = payload.segment_row_count;
				global.segmented_writer_initialized = true;
			}
		});
	}
	PG_CATCH();
	{
		LWLockRelease(&global.shared_payload->mutex);
		PG_RE_THROW();
	}
	PG_END_TRY();
	LWLockRelease(&global.shared_payload->mutex);
	return std::make_unique<OrderLocalState>();
}

SinkResultType
PhysicalOrder::SinkChunk(ExecCtx &ctx, PipelineChunk &in, OperatorSinkInput &input)
{
	auto &global = static_cast<OrderGlobalState &>(input.global_state);
	(void) input.local_state;

	if (global.shared_payload == nullptr || global.payload_layout == nullptr)
		elog(ERROR, "pg_yaap: order sink payload not initialized");
	if (in.count == 0)
		return SinkResultType::NEED_MORE_INPUT;
	if (PipelineCancelRequested(ctx))
		return SinkResultType::FINISHED;

	SinkResultType result = SinkResultType::NEED_MORE_INPUT;
	LWLockAcquire(&global.shared_payload->mutex, LW_EXCLUSIVE);
	PG_TRY();
	{
		yaap::postgres::InvokeWithCppToPgBridge([&]() {
		SyncOrderGlobalStateFromPayload(ctx, global);
		if (global.payload == nullptr)
			elog(ERROR, "pg_yaap: order sink payload TDC missing");
		if (global.shared_payload->segment_backed)
		{
			if (!global.segmented_writer_initialized)
				elog(ERROR, "pg_yaap: order segmented writer not initialized");
			auto *buffer_state = ResolveBufferState(ctx);
			for (uint16_t row_idx = 0; row_idx < in.count; ++row_idx)
			{
				if (PipelineCancelRequestedEvery(ctx, row_idx))
				{
					result = SinkResultType::FINISHED;
					break;
				}
				const uint32_t req_heap = TupleDataCollectionRequiredHeapBytesForChunkRow(
					global.payload_layout, in, row_idx);
				if (!TupleDataCollectionHasSpaceForAppend(global.payload, req_heap))
				{
					buffer::YaapSegmentedTdcSealPublish(ctx.dsa, &global.segmented_writer);
					SpillCompletedTdcSegments(ctx, global.shared_payload->segment_arena_dp,
						global.shared_payload->segment_first_desc_dp, "pg_yaap_order");
				}
				buffer::YaapSegmentedRowHandle handle;
				TupleDataCollection *store = nullptr;
				uint8_t *row = nullptr;
				if (!buffer::YaapSegmentedTdcAppendWithHeap(ctx.dsa, buffer_state,
					&global.segmented_writer, req_heap, &handle, &store, &row))
					ereport(ERROR, (errmsg("pg_yaap: order segmented row append failed")));
				Scatter(global.payload_layout, store, row, in, row_idx);
				global.payload = store;
				++global.shared_payload->segment_row_count;
			}
			auto *tail = buffer::YaapSharedSegmentResolve(ctx.dsa,
				global.shared_payload->segment_arena_dp, global.segmented_writer.active);
			if (tail == nullptr)
				ereport(ERROR, (errmsg("pg_yaap: order segmented tail missing")));
			global.shared_payload->segment_id = tail->segment_id;
			global.shared_payload->segment_generation = tail->generation;
			global.shared_payload->tdc_dp = tail->payload_dp;
			global.payload = ResolveTdc(ctx.dsa, global.shared_payload->tdc_dp);
		}
		else
		{
			for (uint16_t row_idx = 0; row_idx < in.count; ++row_idx)
			{
				if (PipelineCancelRequestedEvery(ctx, row_idx))
				{
					result = SinkResultType::FINISHED;
					break;
				}
				const uint32_t req_heap = TupleDataCollectionRequiredHeapBytesForChunkRow(
					global.payload_layout, in, row_idx);
				while (!TupleDataCollectionHasSpaceForAppend(global.payload, req_heap))
				{
					GrowOrderTdc(ctx, global, req_heap);
					StoreSharedPayloadOnDescriptor(this, global.shared_payload_dp);
				}
				uint8_t *row_ptr = nullptr;
				const uint32_t appended = TupleDataCollectionAppendRow(global.payload, &row_ptr);
				if (appended == TDC_INVALID_ROW_INDEX)
					elog(ERROR, "pg_yaap: order sink row capacity exceeded");
				Scatter(global.payload_layout, global.payload, row_ptr, in, row_idx);
			}
		}
		});
	}
	PG_CATCH();
	{
		LWLockRelease(&global.shared_payload->mutex);
		PG_RE_THROW();
	}
	PG_END_TRY();
	LWLockRelease(&global.shared_payload->mutex);

	return result;
}

SinkCombineResultType
PhysicalOrder::Combine(ExecCtx &ctx, OperatorSinkCombineInput &input)
{
	(void) ctx;
	(void) input;
	return SinkCombineResultType::FINISHED;
}

SinkFinalizeType
PhysicalOrder::Finalize(ExecCtx &ctx, GlobalSinkState &gstate)
{
	auto &global = static_cast<OrderGlobalState &>(gstate);
	if (global.shared_payload == nullptr)
		return SinkFinalizeType::READY;
	LWLockAcquire(&global.shared_payload->mutex, LW_EXCLUSIVE);
	PG_TRY();
	{
		yaap::postgres::InvokeWithCppToPgBridge([&]() {
			SyncOrderGlobalStateFromPayload(ctx, global);
			if (global.shared_payload->segment_backed)
			{
				/* FINALIZE may run in a backend that did not execute RUN; sync a
				 * writer view to the shared tail before sealing & publishing. */
				auto &payload = *global.shared_payload;
				buffer::YaapSegmentedTdc tail_writer{};
				const uint32_t arena_id = ResolveOrderArenaId(ctx, payload.segment_arena_dp);
				tail_writer.arena_dp = payload.segment_arena_dp;
				tail_writer.layout_dp = global.payload_layout_dp;
				tail_writer.active = {arena_id, payload.segment_id, payload.segment_generation};
				buffer::YaapSegmentedTdcSealPublish(ctx.dsa, &tail_writer);
				SpillCompletedTdcSegments(ctx, payload.segment_arena_dp,
					payload.segment_first_desc_dp, "pg_yaap_order");
				payload.tdc_dp = InvalidDsaPointer;
			}
			else if (global.payload != nullptr)
			{
				global.payload->finalized = true;
			}
			global.shared_payload->finalized = true;
		});
	}
	PG_CATCH();
	{
		LWLockRelease(&global.shared_payload->mutex);
		PG_RE_THROW();
	}
	PG_END_TRY();
	LWLockRelease(&global.shared_payload->mutex);
	return SinkFinalizeType::READY;
}

std::unique_ptr<GlobalSourceState>
PhysicalOrder::GetGlobalSourceState(ExecCtx &ctx)
{
	auto state = std::make_unique<OrderGlobalState>();
	state->dsa = ctx.dsa;
	state->desc = desc_;
	state->sort_keys_dp = sort_keys_dp_;
	state->n_sort_keys = n_sort_keys_;
	state->key_layout_dp = key_layout_dp_;
	state->payload_layout_dp = payload_layout_dp_;
	state->shared_payload_dp = LoadSharedPayloadFromDescriptor(this);
	if (!DsaPointerIsValid(state->shared_payload_dp))
		state->shared_payload_dp = shared_payload_dp_;

	if (!DsaPointerIsValid(state->sort_keys_dp) && desc_ != nullptr)
	{
		state->sort_keys_dp = desc_->body.order.sort_keys;
		state->n_sort_keys = desc_->body.order.n_sort_keys;
	}
	if (!DsaPointerIsValid(state->key_layout_dp) && desc_ != nullptr)
		state->key_layout_dp = desc_->body.order.key_layout;
	if (!DsaPointerIsValid(state->payload_layout_dp) && desc_ != nullptr)
		state->payload_layout_dp = desc_->body.order.payload_layout;
	state->has_limit = has_limit_ || (desc_ != nullptr && desc_->body.order.has_limit);
	state->limit_count = state->has_limit
		? (has_limit_ ? limit_count_ : (desc_ != nullptr ? desc_->body.order.limit_count : 0))
		: 0;
	state->limit_offset = limit_offset_ > 0 ? limit_offset_ : (desc_ != nullptr ? desc_->body.order.limit_offset : 0);
	state->limit_with_ties = limit_with_ties_ || (desc_ != nullptr && desc_->body.order.limit_with_ties);
	if (DsaPointerIsValid(state->sort_keys_dp))
		state->sort_keys = static_cast<const SortKeyDesc *>(dsa_get_address(ctx.dsa, state->sort_keys_dp));
	if (DsaPointerIsValid(state->key_layout_dp))
		state->key_layout = static_cast<const TupleDataLayout *>(dsa_get_address(ctx.dsa, state->key_layout_dp));
	if (DsaPointerIsValid(state->payload_layout_dp))
		state->payload_layout = static_cast<const TupleDataLayout *>(dsa_get_address(ctx.dsa, state->payload_layout_dp));
	if (DsaPointerIsValid(state->shared_payload_dp))
	{
		state->shared_payload = static_cast<OrderSharedPayload *>(
			dsa_get_address(ctx.dsa, state->shared_payload_dp));
		state->payload = !state->shared_payload->segment_backed
			? ResolveTdc(ctx.dsa, state->shared_payload->tdc_dp)
			: nullptr;
	}
	return state;
}

std::unique_ptr<LocalSourceState>
PhysicalOrder::GetLocalSourceState(ExecCtx &ctx, GlobalSourceState &gstate)
{
	(void) ctx;
	(void) gstate;
	return std::make_unique<OrderLocalState>();
}

SourceResultType
PhysicalOrder::GetData(ExecCtx &ctx, PipelineChunk &out, OperatorSourceInput &input)
{
	auto &global = static_cast<OrderGlobalState &>(input.global_state);
	auto &local = static_cast<OrderLocalState &>(input.local_state);
	out.reset();
	if (local.done || global.shared_payload == nullptr || !global.shared_payload->finalized)
		return SourceResultType::FINISHED;
	if (!local.sorter)
	{
		const bool empty_input = global.shared_payload->segment_backed
			? (global.shared_payload->segment_row_count == 0)
			: (global.payload == nullptr || pg_atomic_read_u32(&global.payload->row_count) == 0);
		if (empty_input || (global.has_limit && global.limit_count == 0))
		{
			if (global.shared_payload->segment_backed)
			{
				RetireOrderSegmentsIfNeeded(ctx, global.shared_payload);
				global.segment_retired = true;
			}
			else if (DsaPointerIsValid(global.shared_payload->tdc_dp))
			{
				dsa_free(ctx.dsa, global.shared_payload->tdc_dp);
				global.shared_payload->tdc_dp = InvalidDsaPointer;
				global.payload = nullptr;
			}
			local.done = true;
			return SourceResultType::FINISHED;
		}
		const bool use_seq_keys = (global.n_sort_keys == 0);
		const TupleDataLayout *sort_key_layout = use_seq_keys ? global.key_layout : global.payload_layout;
		const uint16_t sort_key_count = use_seq_keys ? global.key_layout->column_count : global.n_sort_keys;
		local.sorter = std::make_unique<TdcExternalSorter>(ctx,
			global.payload_layout, sort_key_layout, global.sort_keys, sort_key_count, use_seq_keys);
		if (global.shared_payload->segment_backed)
		{
			auto *budget = ResolveBufferState(ctx);
			for (dsa_pointer dp = global.shared_payload->segment_first_desc_dp; DsaPointerIsValid(dp);)
			{
				auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(dsa_get_address(ctx.dsa, dp));
				dp = segment->chain_next_dp;
				EnsureOrderSegmentResident(ctx, global.shared_payload->segment_arena_dp, segment);
				buffer::YaapSharedSegmentReadLease lease;
				const buffer::YaapSegmentHandle handle{segment->arena_id, segment->segment_id, segment->generation};
				if (!buffer::YaapSharedSegmentAcquireRead(ctx.dsa, global.shared_payload->segment_arena_dp, handle, &lease))
					ereport(ERROR, (errmsg("pg_yaap: order sort segment lease failed")));
				auto *tdc = const_cast<TupleDataCollection *>(static_cast<const TupleDataCollection *>(lease.data));
				for (uint32_t r = 0; r < pg_atomic_read_u32(&tdc->row_count); ++r)
				{
					CHECK_FOR_INTERRUPTS();
					local.sorter->Put(tdc, TupleDataCollectionGetRowConst(tdc, r));
				}
				buffer::YaapSharedSegmentReleaseRead(ctx.dsa, global.shared_payload->segment_arena_dp, &lease);
				if (!buffer::YaapSharedSegmentRetire(ctx.dsa, budget, global.shared_payload->segment_arena_dp, handle))
					ereport(ERROR, (errmsg("pg_yaap: order consumed segment retire failed")));
			}
			global.segment_retired = true;
			global.shared_payload->segments_retired = true;
			global.shared_payload->tdc_dp = InvalidDsaPointer;
		}
		else
		{
			if (global.payload == nullptr)
				ereport(ERROR, (errmsg("pg_yaap: order payload missing")));
			for (uint32_t r = 0; r < pg_atomic_read_u32(&global.payload->row_count); ++r)
			{
				CHECK_FOR_INTERRUPTS();
				local.sorter->Put(global.payload, TupleDataCollectionGetRowConst(global.payload, r));
			}
			dsa_free(ctx.dsa, global.shared_payload->tdc_dp);
			global.shared_payload->tdc_dp = InvalidDsaPointer;
			global.payload = nullptr;
		}
		local.sorter->Perform();
	}

	while (local.seen_rows < global.limit_offset)
	{
		CHECK_FOR_INTERRUPTS();
		const auto *row = local.sorter->Next();
		if (row == nullptr)
		{
			local.done = true;
			local.sorter.reset();
			return SourceResultType::FINISHED;
		}
		++local.seen_rows;
	}

	while (out.count < PIPELINE_DEFAULT_CHUNK_SIZE && !out.string_budget_reached())
	{
		CHECK_FOR_INTERRUPTS();
		if (!global.limit_with_ties && global.has_limit &&
			local.emitted_rows >= global.limit_count)
		{
			local.done = true;
			local.sorter.reset();
			break;
		}
		const auto *row = local.sorter->Next();
		if (row == nullptr)
		{
			local.done = true;
			local.sorter.reset();
			if (local.tie_anchor != nullptr)
			{
				pfree(local.tie_anchor);
				local.tie_anchor = nullptr;
			}
			break;
		}
		const uint8_t *row_ptr = TupleDataCollectionGetRowConst(row, 0);
		if (local.tie_anchor != nullptr)
		{
			if (!StoredOrderRowsArePeers(global.payload_layout,
										 global.sort_keys,
										 global.n_sort_keys,
										 local.tie_anchor,
										 TupleDataCollectionGetRowConst(local.tie_anchor, 0),
										 row,
										 row_ptr))
			{
				local.done = true;
				local.sorter.reset();
				pfree(local.tie_anchor);
				local.tie_anchor = nullptr;
				break;
			}
		}
		Gather(global.payload_layout, row, row_ptr, out, out.count++);
		++local.emitted_rows;
		if (global.limit_with_ties && global.has_limit &&
			local.emitted_rows == global.limit_count && local.tie_anchor == nullptr)
		{
			const uint32_t heap_bytes = TupleDataCollectionRequiredHeapBytesForRow(
				global.payload_layout, row, row_ptr);
			const size_t alloc_bytes = TupleDataCollectionCheckedAllocSize(
				1, global.payload_layout->row_width, heap_bytes);
			local.tie_anchor = static_cast<TupleDataCollection *>(
				MemoryContextAllocZero(ctx.mcxt, alloc_bytes));
			TupleDataCollectionInit(local.tie_anchor, 1, global.payload_layout->row_width,
				global.payload_layout_dp, heap_bytes);
			uint8_t *anchor_dst = nullptr;
			if (TupleDataCollectionAppendRow(local.tie_anchor, &anchor_dst) == TDC_INVALID_ROW_INDEX)
				elog(ERROR, "pg_yaap: order WITH TIES anchor append failed");
			CopyTdcRow(global.payload_layout, row, row_ptr, local.tie_anchor, anchor_dst);
		}
	}
	return out.count > 0 ? SourceResultType::HAVE_MORE_OUTPUT : SourceResultType::FINISHED;
}

void
PhysicalOrder::ReleaseAfterConsumerRun(ExecCtx &ctx)
{
	if (ctx.dsa == nullptr)
		return;
	dsa_pointer sp_dp = LoadSharedPayloadFromDescriptor(this);
	if (!DsaPointerIsValid(sp_dp))
		sp_dp = shared_payload_dp_;
	if (!DsaPointerIsValid(sp_dp))
		return;
	auto *shared = static_cast<OrderSharedPayload *>(dsa_get_address(ctx.dsa, sp_dp));
	if (shared == nullptr)
		return;
	if (shared->segment_backed)
		RetireOrderSegmentsIfNeeded(ctx, shared);
	else if (DsaPointerIsValid(shared->tdc_dp))
	{
		dsa_free(ctx.dsa, shared->tdc_dp);
		shared->tdc_dp = InvalidDsaPointer;
	}
}

void
PhysicalOrder::ReleaseAtQueryEnd(ExecCtx &ctx)
{
	if (ctx.dsa == nullptr)
		return;
	dsa_pointer sp_dp = LoadSharedPayloadFromDescriptor(this);
	if (!DsaPointerIsValid(sp_dp))
		sp_dp = shared_payload_dp_;
	if (!DsaPointerIsValid(sp_dp))
		return;
	auto *shared = static_cast<OrderSharedPayload *>(dsa_get_address(ctx.dsa, sp_dp));
	if (shared != nullptr)
	{
		if (shared->segment_backed)
			RetireOrderSegmentsIfNeeded(ctx, shared);
		else if (DsaPointerIsValid(shared->tdc_dp))
		{
			dsa_free(ctx.dsa, shared->tdc_dp);
			shared->tdc_dp = InvalidDsaPointer;
		}
	}
	dsa_free(ctx.dsa, sp_dp);
	ClearSharedPayloadOnDescriptor(this);
	shared_payload_dp_ = InvalidDsaPointer;
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
