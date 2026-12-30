#include "operators/scan/scan_topn_filter.hpp"

#include <cstring>

extern "C" {
#include "access/htup_details.h"
#include "postgres/compat/pg_tupdesc_compat.h"
}

#include "operators/aggregate/hash_aggregate_shared_state.hpp"
#include "operators/scan/scan_deform_planner.hpp"
#include "operators/sort_window/topn_shared_state.hpp"
#include "row_store/prefix_sort.hpp"

namespace pg_yaap::pipeline::seq_scan_detail {

void
InitSeqScanActiveTopNFilter(SeqScanLocalState &local,
                            const ExecSeqScan::TopNFilterBinding &topn_filter)
{
	local.active_topn_filter = SeqScanLocalState::ActiveTopNFilter{};
	if (local.runtime_filter_empty_shortcircuit || !topn_filter.enabled)
		return;
	const int16_t leaf_attno = ResolveLeafAttno(
		static_cast<int16_t>(topn_filter.attno), local.attno_map, local.attno_map_len);
	if (leaf_attno < 1 || leaf_attno > local.scan_tupdesc->natts)
		return;
	Form_pg_attribute attr = TupleDescAttr(local.scan_tupdesc, leaf_attno - 1);
	const auto tf_bank = yaap::core::CanonicalBankType(topn_filter.storage_phys);
	int16 expected_len = 0;
	switch (tf_bank)
	{
		case yaap::core::PhysicalType::INT64:
		case yaap::core::PhysicalType::FLOAT64: expected_len = 8; break;
		case yaap::core::PhysicalType::INT32:
		case yaap::core::PhysicalType::UINT32:
		case yaap::core::PhysicalType::FLOAT32: expected_len = 4; break;
		case yaap::core::PhysicalType::INT16:   expected_len = 2; break;
		case yaap::core::PhysicalType::INT8:    expected_len = 1; break;
		default: expected_len = 0; break;
	}
	PgYaapTupleAttr *cattr = pg_yaap_tupdesc_attr(local.scan_tupdesc, leaf_attno - 1);
	if (!attr->attisdropped && expected_len > 0 && cattr->attbyval && cattr->attlen == expected_len)
	{
		int32_t computed_off = -1;
		if (cattr->attcacheoff >= 0)
		{
			computed_off = cattr->attcacheoff;
		}
		else
		{
			int32_t off = 0;
			bool ok = true;
			for (int a = 0; a < leaf_attno - 1; ++a)
			{
				PgYaapTupleAttr *prev = pg_yaap_tupdesc_attr(local.scan_tupdesc, a);
				if (prev->attlen <= 0)
				{
					ok = false;
					break;
				}
				off = pg_yaap_att_align_nominal(off, prev) + prev->attlen;
			}
			if (ok)
				computed_off = static_cast<int32_t>(pg_yaap_att_align_nominal(off, cattr));
		}
		auto &atf = local.active_topn_filter;
		atf.attno = static_cast<uint16_t>(leaf_attno);
		atf.attcacheoff = computed_off;
		atf.storage_phys = tf_bank;
		atf.asc = topn_filter.asc;
		atf.nulls_first = topn_filter.nulls_first;
		atf.has_null = topn_filter.has_null;
		atf.state = SeqScanLocalState::TopNFilterState::ACTIVE;
	}
}

static inline uint64_t
EncodeTopNPrefixRaw(const SeqScanLocalState::ActiveTopNFilter &tf,
                    bool is_null,
                    uint64_t raw_bits) noexcept
{
	return PrefixSortPlan::EncodeSingleScalarPrefix8(
		tf.storage_phys, tf.asc, tf.nulls_first, tf.has_null, is_null, raw_bits);
}

__attribute__((noinline)) static uint64_t
ExtractTopNPrefixSlow(HeapTupleHeader hdr,
                      OffsetNumber offnum,
                      Page page,
                      BlockNumber blkno,
                      Oid table_oid,
                      TupleDesc scan_tupdesc,
                      const SeqScanLocalState::ActiveTopNFilter &tf)
{
	ItemId lpp = PageGetItemId(page, offnum);
	HeapTupleData tuple;
	tuple.t_data = hdr;
	tuple.t_len = ItemIdGetLength(lpp);
	tuple.t_tableOid = table_oid;
	ItemPointerSet(&(tuple.t_self), blkno, offnum);
	bool isnull = false;
	Datum d = heap_getattr(&tuple, tf.attno, scan_tupdesc, &isnull);
	if (isnull)
		return EncodeTopNPrefixRaw(tf, true, 0);

	uint64_t raw = 0;
	using yaap::core::PhysicalType;
	switch (tf.storage_phys)
	{
		case PhysicalType::INT8:    raw = static_cast<uint64_t>(DatumGetUInt8(d)); break;
		case PhysicalType::INT16:   raw = static_cast<uint64_t>(static_cast<uint16_t>(DatumGetInt16(d))); break;
		case PhysicalType::INT32:   raw = static_cast<uint64_t>(static_cast<uint32_t>(DatumGetInt32(d))); break;
		case PhysicalType::UINT32:  raw = static_cast<uint64_t>(static_cast<uint32_t>(DatumGetObjectId(d))); break;
		case PhysicalType::INT64:   raw = static_cast<uint64_t>(DatumGetInt64(d)); break;
		case PhysicalType::FLOAT32:
		{
			float fv = DatumGetFloat4(d);
			uint32_t u32 = 0;
			std::memcpy(&u32, &fv, sizeof(u32));
			raw = static_cast<uint64_t>(u32);
			break;
		}
		case PhysicalType::FLOAT64:
		{
			double dv = DatumGetFloat8(d);
			std::memcpy(&raw, &dv, sizeof(raw));
			break;
		}
		default:
			return 0;
	}
	return EncodeTopNPrefixRaw(tf, false, raw);
}

template <typename RawT>
__attribute__((always_inline)) static inline uint64_t
ExtractTopNPrefixFast(HeapTupleHeader hdr,
                      OffsetNumber offnum,
                      Page page,
                      BlockNumber blkno,
                      Oid table_oid,
                      TupleDesc scan_tupdesc,
                      const SeqScanLocalState::ActiveTopNFilter &tf)
{
	const bool has_nulls = (hdr->t_infomask & HEAP_HASNULL) != 0;
	const uint32_t tup_natts = HeapTupleHeaderGetNatts(hdr);
	if (likely(!has_nulls && tf.attcacheoff >= 0 && tf.attno <= tup_natts))
	{
		const char *tup_base = reinterpret_cast<const char *>(hdr) + hdr->t_hoff;
		RawT v{};
		std::memcpy(&v, tup_base + tf.attcacheoff, sizeof(RawT));
		uint64_t raw = 0;
		if constexpr (sizeof(RawT) == 1)
			raw = static_cast<uint64_t>(static_cast<uint8_t>(v));
		else if constexpr (sizeof(RawT) == 2)
			raw = static_cast<uint64_t>(static_cast<uint16_t>(v));
		else if constexpr (sizeof(RawT) == 4)
		{
			uint32_t u32 = 0;
			std::memcpy(&u32, &v, sizeof(u32));
			raw = static_cast<uint64_t>(u32);
		}
		else
		{
			std::memcpy(&raw, &v, sizeof(raw));
		}
		return EncodeTopNPrefixRaw(tf, false, raw);
	}
	return ExtractTopNPrefixSlow(hdr, offnum, page, blkno, table_oid, scan_tupdesc, tf);
}

uint16_t
FilterPageHeadersByTopNFilter(HeapTupleHeader *hdrs,
                              uint16_t n,
                              Page page,
                              OffsetNumber *offnums,
                              BlockNumber blkno,
                              Oid table_oid,
                              SeqScanLocalState &local,
                              const ExecSeqScan::TopNFilterBinding &binding,
                              dsa_area *dsa)
{
	auto &tf = local.active_topn_filter;
	if (n == 0 || tf.state == SeqScanLocalState::TopNFilterState::OFF)
		return n;

	if (unlikely(tf.global_worst_w0 == nullptr))
	{
		if (binding.channel == nullptr || dsa == nullptr)
			return n;
		const dsa_pointer dp = static_cast<dsa_pointer>(
			pg_atomic_read_membarrier_u64(
				const_cast<pg_atomic_uint64 *>(&binding.channel->payload_dp)));
		if (!DsaPointerIsValid(dp))
			return n;
		if (binding.is_hash_agg_channel)
		{
			const auto *sp = static_cast<const HashAggSharedPayload *>(dsa_get_address(dsa, dp));
			if (sp == nullptr)
				return n;
			tf.global_worst_w0 = &sp->topn_bound_w0;
		}
		else
		{
			const auto *sp = static_cast<const TopNSharedPayload *>(dsa_get_address(dsa, dp));
			if (sp == nullptr)
				return n;
			tf.global_worst_w0 = &sp->global_worst_w0;
		}
	}

	constexpr uint32_t kTopNFilterSampleWindow = 4096u;
	constexpr uint32_t kTopNFilterSleepRows    = 65536u;
	if (tf.state == SeqScanLocalState::TopNFilterState::SLEEPING)
	{
		tf.skip_rows += n;
		if (tf.skip_rows < kTopNFilterSleepRows)
			return n;
		tf.state = SeqScanLocalState::TopNFilterState::ACTIVE;
		tf.skip_rows = 0;
		tf.eval_rows = 0;
		tf.pass_rows = 0;
	}

	const uint64_t bound_w0 = pg_atomic_read_u64(
		const_cast<pg_atomic_uint64 *>(tf.global_worst_w0));
	if (bound_w0 == UINT64_MAX)
		return n;

	auto run_typed = [&](auto tag) -> uint16_t {
		using RawT = decltype(tag);
		uint16_t out = 0;
		for (uint16_t i = 0; i < n; ++i)
		{
			const uint64_t w0 = ExtractTopNPrefixFast<RawT>(
				hdrs[i], offnums[i], page, blkno, table_oid, local.scan_tupdesc, tf);
			if (w0 <= bound_w0)
			{
				hdrs[out] = hdrs[i];
				offnums[out] = offnums[i];
				++out;
			}
		}
		return out;
	};

	uint16_t kept = n;
	using yaap::core::PhysicalType;
	switch (tf.storage_phys)
	{
		case PhysicalType::INT8:    kept = run_typed(uint8_t{});  break;
		case PhysicalType::INT16:   kept = run_typed(uint16_t{}); break;
		case PhysicalType::INT32:   kept = run_typed(uint32_t{}); break;
		case PhysicalType::UINT32:  kept = run_typed(uint32_t{}); break;
		case PhysicalType::INT64:   kept = run_typed(uint64_t{}); break;
		case PhysicalType::FLOAT32: kept = run_typed(float{});    break;
		case PhysicalType::FLOAT64: kept = run_typed(double{});   break;
		default: return n;
	}

	tf.eval_rows += n;
	tf.pass_rows += kept;
	if (tf.eval_rows >= kTopNFilterSampleWindow)
	{
		if (static_cast<uint64_t>(tf.pass_rows) * 100ull >
		    static_cast<uint64_t>(tf.eval_rows) * 90ull)
		{
			tf.state = SeqScanLocalState::TopNFilterState::SLEEPING;
			tf.skip_rows = 0;
		}
		tf.eval_rows = 0;
		tf.pass_rows = 0;
	}
	return kept;
}

}  // namespace pg_yaap::pipeline::seq_scan_detail
