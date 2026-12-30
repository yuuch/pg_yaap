#include "operators/scan/scan_runtime_filter.hpp"

#include <algorithm>
#include <cstring>

extern "C" {
#include "access/htup_details.h"
#include "postgres/compat/pg_tupdesc_compat.h"
}

#include "operators/scan/scan_deform_planner.hpp"
#include "runtime/runtime_filter_state.hpp"

namespace pg_yaap::pipeline::seq_scan_detail {

void
InitSeqScanActiveRuntimeFilters(SeqScanLocalState &local,
                                dsa_area *dsa,
                                const SeqScanRuntimeFilterDesc *runtime_filters,
                                uint8_t n_runtime_filters)
{
	local.n_active_runtime_filters = 0;
	local.all_runtime_filters_disabled = false;
	local.runtime_filter_empty_shortcircuit = false;
	local.runtime_filter_reprobe_rows = 0;
	for (uint8_t rfi = 0; rfi < n_runtime_filters && rfi < MAX_SEQ_SCAN_RUNTIME_FILTERS; ++rfi)
	{
		const auto &rf_desc = runtime_filters[rfi];
		if (!DsaPointerIsValid(rf_desc.filter_dp))
			continue;
		const auto *rf = static_cast<const HashJoinRuntimeFilter *>(
			dsa_get_address(dsa, rf_desc.filter_dp));
		if (rf == nullptr || pg_atomic_read_u32(const_cast<pg_atomic_uint32 *>(&rf->ready)) == 0)
			continue;
		pg_read_barrier();
		if (rf->empty_build != 0)
		{
			local.runtime_filter_empty_shortcircuit = true;
			local.exhausted = true;
			break;
		}
		if (rf->bloom_usable == 0 && rf->has_minmax == 0)
			continue;
		const int16_t leaf_attno = ResolveLeafAttno(
			static_cast<int16_t>(rf_desc.attno), local.attno_map, local.attno_map_len);
		if (leaf_attno < 1 || leaf_attno > local.scan_tupdesc->natts)
			continue;
		Form_pg_attribute attr = TupleDescAttr(local.scan_tupdesc, leaf_attno - 1);
		if (attr->attisdropped)
			continue;
		const auto rf_bank = yaap::core::CanonicalBankType(rf_desc.storage_phys);
		int16 expected_len = 0;
		switch (rf_bank)
		{
			case yaap::core::PhysicalType::INT64:  expected_len = 8; break;
			case yaap::core::PhysicalType::INT32:
			case yaap::core::PhysicalType::UINT32: expected_len = 4; break;
			case yaap::core::PhysicalType::INT16:  expected_len = 2; break;
			case yaap::core::PhysicalType::INT8:   expected_len = 1; break;
			default: continue;
		}
		PgYaapTupleAttr *cattr = pg_yaap_tupdesc_attr(local.scan_tupdesc, leaf_attno - 1);
		auto &af = local.active_runtime_filters[local.n_active_runtime_filters++];
		af = SeqScanLocalState::ActiveRuntimeFilter{};
		af.attno = static_cast<uint16_t>(leaf_attno);
		af.storage_phys = rf_bank;
		int32_t computed_off = -1;
		if (cattr->attbyval && cattr->attlen == expected_len)
		{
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
		}
		af.attcacheoff = computed_off;
		af.min_val = rf->min_val;
		af.max_val = rf->max_val;
		af.has_minmax = (rf->has_minmax != 0);
		af.bloom_usable = (rf->bloom_usable != 0 && DsaPointerIsValid(rf->words_dp));
		af.words = af.bloom_usable
			? static_cast<const pg_atomic_uint64 *>(dsa_get_address(dsa, rf->words_dp))
			: nullptr;
		af.word_mask = rf->word_mask;
	}
}

__attribute__((noinline)) static bool
ExtractRuntimeFilterKeySlow(HeapTupleHeader hdr,
                            OffsetNumber offnum,
                            Page page,
                            BlockNumber blkno,
                            Oid table_oid,
                            TupleDesc scan_tupdesc,
                            uint16_t attno,
                            yaap::core::PhysicalType storage_phys,
                            int64_t &key_val)
{
	using yaap::core::PhysicalType;
	ItemId lpp = PageGetItemId(page, offnum);
	HeapTupleData tuple;
	tuple.t_data = hdr;
	tuple.t_len = ItemIdGetLength(lpp);
	tuple.t_tableOid = table_oid;
	ItemPointerSet(&(tuple.t_self), blkno, offnum);
	bool isnull = false;
	Datum d = heap_getattr(&tuple, attno, scan_tupdesc, &isnull);
	if (isnull)
		return false;
	switch (storage_phys)
	{
		case PhysicalType::INT64:  key_val = DatumGetInt64(d); return true;
		case PhysicalType::INT32:  key_val = static_cast<int64_t>(DatumGetInt32(d)); return true;
		case PhysicalType::UINT32: key_val = static_cast<int64_t>(static_cast<uint32_t>(DatumGetObjectId(d))); return true;
		case PhysicalType::INT16:  key_val = static_cast<int64_t>(DatumGetInt16(d)); return true;
		case PhysicalType::INT8:   key_val = static_cast<int64_t>(DatumGetUInt8(d)); return true;
		default: return false;
	}
}

template <typename KeyT>
__attribute__((always_inline)) static inline bool
ExtractRuntimeFilterKeyTyped(HeapTupleHeader hdr,
                             OffsetNumber offnum,
                             Page page,
                             BlockNumber blkno,
                             Oid table_oid,
                             TupleDesc scan_tupdesc,
                             uint16_t attno,
                             int32_t attcacheoff,
                             yaap::core::PhysicalType storage_phys,
                             int64_t &key_val)
{
	const bool has_nulls = (hdr->t_infomask & HEAP_HASNULL) != 0;
	const uint32_t tup_natts = HeapTupleHeaderGetNatts(hdr);
	if (likely(!has_nulls && attcacheoff >= 0 && attno <= tup_natts))
	{
		const char *tup_base = reinterpret_cast<const char *>(hdr) + hdr->t_hoff;
		KeyT v;
		std::memcpy(&v, tup_base + attcacheoff, sizeof(KeyT));
		key_val = static_cast<int64_t>(v);
		return true;
	}
	return ExtractRuntimeFilterKeySlow(
		hdr, offnum, page, blkno, table_oid, scan_tupdesc, attno, storage_phys, key_val);
}

static inline bool
ExtractRuntimeFilterKey(HeapTupleHeader hdr,
                        OffsetNumber offnum,
                        Page page,
                        BlockNumber blkno,
                        Oid table_oid,
                        TupleDesc scan_tupdesc,
                        uint16_t attno,
                        int32_t attcacheoff,
                        yaap::core::PhysicalType storage_phys,
                        int64_t &key_val)
{
	using yaap::core::PhysicalType;
	switch (storage_phys)
	{
		case PhysicalType::INT64:
			return ExtractRuntimeFilterKeyTyped<int64_t>(
				hdr, offnum, page, blkno, table_oid, scan_tupdesc, attno, attcacheoff, storage_phys, key_val);
		case PhysicalType::INT32:
			return ExtractRuntimeFilterKeyTyped<int32_t>(
				hdr, offnum, page, blkno, table_oid, scan_tupdesc, attno, attcacheoff, storage_phys, key_val);
		case PhysicalType::UINT32:
			return ExtractRuntimeFilterKeyTyped<uint32_t>(
				hdr, offnum, page, blkno, table_oid, scan_tupdesc, attno, attcacheoff, storage_phys, key_val);
		case PhysicalType::INT16:
			return ExtractRuntimeFilterKeyTyped<int16_t>(
				hdr, offnum, page, blkno, table_oid, scan_tupdesc, attno, attcacheoff, storage_phys, key_val);
		case PhysicalType::INT8:
			return ExtractRuntimeFilterKeyTyped<uint8_t>(
				hdr, offnum, page, blkno, table_oid, scan_tupdesc, attno, attcacheoff, storage_phys, key_val);
		default:
			return false;
	}
}

uint16_t
FilterPageHeadersByRuntimeFilters(HeapTupleHeader *hdrs,
                                  uint16_t n,
                                  Page page,
                                  OffsetNumber *offnums,
                                  BlockNumber blkno,
                                  Oid table_oid,
                                  SeqScanLocalState &local)
{
	if (n == 0 || local.n_active_runtime_filters == 0)
		return n;

	constexpr uint32_t kRuntimeFilterReprobeRows = 524288u;
	if (local.all_runtime_filters_disabled)
	{
		local.runtime_filter_reprobe_rows += n;
		if (local.runtime_filter_reprobe_rows < kRuntimeFilterReprobeRows)
			return n;
		local.runtime_filter_reprobe_rows = 0;
		local.all_runtime_filters_disabled = false;
		for (uint8_t rfi = 0; rfi < local.n_active_runtime_filters; ++rfi)
		{
			auto &af = local.active_runtime_filters[rfi];
			if (af.state == SeqScanLocalState::RuntimeFilterState::DISABLED)
			{
				af.state = SeqScanLocalState::RuntimeFilterState::UNDECIDED;
				af.eval_rows = 0;
				af.pass_rows = 0;
				af.skip_rows = 0;
			}
		}
	}

	for (uint8_t rfi = 0; rfi < local.n_active_runtime_filters && n > 0; ++rfi)
	{
		auto &af = local.active_runtime_filters[rfi];
		if (af.state == SeqScanLocalState::RuntimeFilterState::DISABLED)
		{
			af.skip_rows += n;
			if (af.skip_rows < kRuntimeFilterReprobeRows)
				continue;
			af.state = SeqScanLocalState::RuntimeFilterState::UNDECIDED;
			af.eval_rows = 0;
			af.pass_rows = 0;
			af.skip_rows = 0;
		}

		if (af.state == SeqScanLocalState::RuntimeFilterState::ACTIVE && af.attcacheoff >= 0)
		{
			auto filter_decided = [&](auto key_tag) {
				using KeyT = decltype(key_tag);
				uint16_t out = 0;
				if (!af.bloom_usable)
				{
					for (uint16_t i = 0; i < n; ++i)
					{
						HeapTupleHeader hdr = hdrs[i];
						const OffsetNumber offnum = offnums[i];
						int64_t key_val = 0;
						if (!ExtractRuntimeFilterKeyTyped<KeyT>(hdr, offnum, page, blkno, table_oid,
								local.scan_tupdesc, af.attno, af.attcacheoff, af.storage_phys, key_val))
							continue;
						if (!af.has_minmax || (key_val >= af.min_val && key_val <= af.max_val))
						{
							hdrs[out] = hdr;
							offnums[out] = offnum;
							++out;
						}
					}
					n = out;
					return;
				}

				uint16_t m = 0;
				uint32_t *__restrict w_idxs = local.rf_word_idxs;
				uint64_t *__restrict w_masks = local.rf_word_masks;
				uint16_t *__restrict c_pos = local.rf_cand_pos;
				for (uint16_t i = 0; i < n; ++i)
				{
					int64_t key_val = 0;
					if (!ExtractRuntimeFilterKeyTyped<KeyT>(hdrs[i], offnums[i], page, blkno, table_oid,
							local.scan_tupdesc, af.attno, af.attcacheoff, af.storage_phys, key_val))
						continue;
					if (af.has_minmax && (key_val < af.min_val || key_val > af.max_val))
						continue;
					const uint64_t h = RuntimeFilterHashKey(key_val);
					w_idxs[m] = static_cast<uint32_t>(h >> 32) & af.word_mask;
					w_masks[m] = RuntimeFilterWordMask(h);
					c_pos[m] = i;
					++m;
				}

				constexpr uint16_t kPrefetchDist = 8;
				const uint16_t pre = std::min(kPrefetchDist, m);
				for (uint16_t p = 0; p < pre; ++p)
					__builtin_prefetch(&af.words[w_idxs[p]], 0, 0);
				for (uint16_t k = 0; k < m; ++k)
				{
					if (k + kPrefetchDist < m)
						__builtin_prefetch(&af.words[w_idxs[k + kPrefetchDist]], 0, 0);
					const uint64_t word = *reinterpret_cast<const uint64_t *>(&af.words[w_idxs[k]]);
					if ((word & w_masks[k]) == w_masks[k])
					{
						const uint16_t pos = c_pos[k];
						hdrs[out] = hdrs[pos];
						offnums[out] = offnums[pos];
						++out;
					}
				}
				n = out;
			};

			using yaap::core::PhysicalType;
			switch (af.storage_phys)
			{
				case PhysicalType::INT64:  filter_decided(int64_t{});  break;
				case PhysicalType::INT32:  filter_decided(int32_t{});  break;
				case PhysicalType::UINT32: filter_decided(uint32_t{}); break;
				case PhysicalType::INT16:  filter_decided(int16_t{});  break;
				case PhysicalType::INT8:   filter_decided(uint8_t{});  break;
				default: n = 0; break;
			}
			continue;
		}

		uint16_t out = 0;
		for (uint16_t i = 0; i < n; ++i)
		{
			HeapTupleHeader hdr = hdrs[i];
			const OffsetNumber offnum = offnums[i];
			int64_t key_val = 0;
			bool passed = ExtractRuntimeFilterKey(hdr, offnum, page, blkno, table_oid,
				local.scan_tupdesc, af.attno, af.attcacheoff, af.storage_phys, key_val);
			if (passed && af.has_minmax && (key_val < af.min_val || key_val > af.max_val))
				passed = false;
			if (passed && af.bloom_usable)
			{
				const uint64_t h = RuntimeFilterHashKey(key_val);
				const uint32_t idx = static_cast<uint32_t>(h >> 32) & af.word_mask;
				const uint64_t mask = RuntimeFilterWordMask(h);
				const uint64_t word = *reinterpret_cast<const uint64_t *>(&af.words[idx]);
				if ((word & mask) != mask)
					passed = false;
			}
			if (af.state == SeqScanLocalState::RuntimeFilterState::UNDECIDED)
			{
				++af.eval_rows;
				if (passed)
					++af.pass_rows;
				if (af.eval_rows == 4096u)
				{
					if (static_cast<uint64_t>(af.pass_rows) * 100ull >
					    static_cast<uint64_t>(af.eval_rows) * 85ull)
						af.state = SeqScanLocalState::RuntimeFilterState::DISABLED;
					else
						af.state = SeqScanLocalState::RuntimeFilterState::ACTIVE;
				}
			}
			if (passed)
			{
				hdrs[out] = hdr;
				offnums[out] = offnum;
				++out;
			}
			if (af.state == SeqScanLocalState::RuntimeFilterState::DISABLED)
			{
				const uint16_t rem = static_cast<uint16_t>(n - 1u - i);
				if (rem > 0)
				{
					if (out != i + 1u)
					{
						std::memmove(&hdrs[out], &hdrs[i + 1u], rem * sizeof(HeapTupleHeader));
						std::memmove(&offnums[out], &offnums[i + 1u], rem * sizeof(OffsetNumber));
					}
					out = static_cast<uint16_t>(out + rem);
				}
				break;
			}
		}
		n = out;
	}

	bool all_disabled = true;
	for (uint8_t rfi = 0; rfi < local.n_active_runtime_filters; ++rfi)
	{
		if (local.active_runtime_filters[rfi].state != SeqScanLocalState::RuntimeFilterState::DISABLED)
		{
			all_disabled = false;
			break;
		}
	}
	if (all_disabled)
		local.all_runtime_filters_disabled = true;
	return n;
}

}  // namespace pg_yaap::pipeline::seq_scan_detail
