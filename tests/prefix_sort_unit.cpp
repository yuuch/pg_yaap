/*
 * tests/prefix_sort_unit.cpp
 *
 * Standalone unit & fuzz tests for row_store/prefix_sort.hpp:
 * - Order-preserving encodings for all TdcColumnKind types (including
 *   FLOAT32/FLOAT64 -0.0/±Inf/NaN, DECIMAL 64/128 specials, Interval,
 *   Timetz, BPCHAR trailing spaces, BYTEA embedded NULs).
 * - Runtime-adaptive PrefixSortPlan (1/2/3 words, null/non-null, tiebreak).
 * - PrefixSortKernel::Sort (presorted, reverse-sorted, heavy duplicates,
 *   MsdRadixSort64 with constant high bytes, 3-way introsort with tiebreak).
 */

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "functions/kernels/kernel_common.hpp"
#include "row_store/prefix_sort.hpp"
#include "types/decimal.hpp"
#include "types/temporal_compare.hpp"

using namespace pg_yaap::pipeline;
using yaap::core::NumericWideInt;
using yaap::core::TdcStringRef;
using yaap::core::WideIntFromInt64;

namespace {

static int
CompareCString(const char *a, uint32_t alen, const char *b, uint32_t blen, uint8_t flags)
{
	if ((flags & kTdcColFlagIsInterval) != 0)
		return yaap::core::CompareIntervalBytes(a, alen, b, blen);
	if ((flags & kTdcColFlagIsTimetz) != 0)
		return yaap::core::CompareTimetzBytes(a, alen, b, blen);
	const char *pa = a ? a : "";
	const char *pb = b ? b : "";
	if ((flags & kTdcColFlagTrimsTrailingSpaces) != 0)
	{
		while (alen > 0 && pa[alen - 1] == ' ')
			--alen;
		while (blen > 0 && pb[blen - 1] == ' ')
			--blen;
	}
	const uint32_t m = std::min(alen, blen);
	const int c = m > 0 ? std::memcmp(pa, pb, m) : 0;
	if (c != 0)
		return c < 0 ? -1 : 1;
	return (alen < blen) ? -1 : (alen > blen ? 1 : 0);
}

static int
RefCompareRow(const TupleDataLayout *layout,
              const SortKeyDesc *keys,
              uint16_t n_keys,
              const uint8_t *ra,
              const char *ha,
              const uint8_t *rb,
              const char *hb)
{
	for (uint16_t k = 0; k < n_keys; ++k)
	{
		const SortKeyDesc &sk = keys[k];
		const bool na = TupleDataLayoutColumnIsNull(layout, ra, sk.col_idx);
		const bool nb = TupleDataLayoutColumnIsNull(layout, rb, sk.col_idx);
		if (na != nb)
			return (na == sk.nulls_first) ? -1 : 1;
		if (na)
			continue;
		const TdcColumnDesc &col = layout->columns[sk.col_idx];
		int c = 0;
		switch (col.kind)
		{
			case TdcColumnKind::UINT8:
			{
				uint8_t a = 0, b = 0;
				std::memcpy(&a, ra + col.offset, 1);
				std::memcpy(&b, rb + col.offset, 1);
				c = (a > b) - (a < b);
				break;
			}
			case TdcColumnKind::INT16:
			{
				int16_t a = 0, b = 0;
				std::memcpy(&a, ra + col.offset, 2);
				std::memcpy(&b, rb + col.offset, 2);
				c = (a > b) - (a < b);
				break;
			}
			case TdcColumnKind::INT32:
			{
				int32_t a = 0, b = 0;
				std::memcpy(&a, ra + col.offset, 4);
				std::memcpy(&b, rb + col.offset, 4);
				c = (a > b) - (a < b);
				break;
			}
			case TdcColumnKind::UINT32:
			{
				uint32_t a = 0, b = 0;
				std::memcpy(&a, ra + col.offset, 4);
				std::memcpy(&b, rb + col.offset, 4);
				c = (a > b) - (a < b);
				break;
			}
			case TdcColumnKind::INT64:
			{
				int64_t a = 0, b = 0;
				std::memcpy(&a, ra + col.offset, 8);
				std::memcpy(&b, rb + col.offset, 8);
				c = (a > b) - (a < b);
				break;
			}
			case TdcColumnKind::INT128:
			{
				NumericWideInt a = WideIntFromInt64(0), b = WideIntFromInt64(0);
				std::memcpy(&a, ra + col.offset, sizeof(a));
				std::memcpy(&b, rb + col.offset, sizeof(b));
				c = (a > b) - (a < b);
				break;
			}
			case TdcColumnKind::FLOAT32:
			{
				float a = 0, b = 0;
				std::memcpy(&a, ra + col.offset, 4);
				std::memcpy(&b, rb + col.offset, 4);
				c = ::yaap::core::kernels::CompareFloatPg(a, b);
				break;
			}
			case TdcColumnKind::FLOAT64:
			{
				double a = 0, b = 0;
				std::memcpy(&a, ra + col.offset, 8);
				std::memcpy(&b, rb + col.offset, 8);
				c = ::yaap::core::kernels::CompareDoublePg(a, b);
				break;
			}
			case TdcColumnKind::STRING_REF:
			{
				TdcStringRef sa{}, sb{};
				std::memcpy(&sa, ra + col.offset, sizeof(sa));
				std::memcpy(&sb, rb + col.offset, sizeof(sb));
				c = CompareCString(TdcStringRefDataPtr(sa, ha), sa.len,
				                   TdcStringRefDataPtr(sb, hb), sb.len,
				                   col.flags);
				break;
			}
		}
		if (c != 0)
			return sk.asc ? c : -c;
	}
	return 0;
}

struct TestRowStore {
	std::vector<uint8_t> layout_buf;
	const TupleDataLayout *layout = nullptr;
	std::vector<uint8_t> rows;
	std::vector<char> heap;
	uint32_t row_count = 0;

	void Init(const std::vector<TdcColumnDesc> &cols)
	{
		TupleDataLayoutSpec spec{};
		TupleDataLayoutInit(&spec);
		for (uint16_t i = 0; i < static_cast<uint16_t>(cols.size()); ++i)
			TupleDataLayoutAppendColumn(&spec, cols[i].kind, i, InvalidOid, 0, cols[i].flags);
		TupleDataLayoutEnableValidity(&spec);
		TupleDataLayoutSeal(&spec);
		const uint32_t lbytes = TupleDataLayoutSerializedBytes(spec);
		layout_buf.assign(lbytes, 0);
		TupleDataLayoutSerializeTo(spec, layout_buf.data(), lbytes);
		layout = reinterpret_cast<const TupleDataLayout *>(layout_buf.data());
		rows.clear();
		heap.clear();
		row_count = 0;
	}

	uint8_t *AddRow()
	{
		const size_t off = rows.size();
		rows.resize(off + layout->row_width, 0);
		++row_count;
		return rows.data() + off;
	}

	const uint8_t *GetRow(uint32_t idx) const
	{
		return rows.data() + static_cast<size_t>(idx) * layout->row_width;
	}

	void SetNull(uint8_t *row, uint16_t col_idx)
	{
		uint8_t *bm = row + TupleDataLayoutValidityOffset(layout);
		bm[col_idx >> 3] |= static_cast<uint8_t>(1u << (col_idx & 7u));
	}

	void SetString(uint8_t *row, uint16_t col_idx, const char *data, uint32_t len)
	{
		TdcStringRef ref{};
		if (len == 0)
		{
			ref = TdcStringRef::MakeEmpty();
		}
		else if (len <= TdcStringRef::kInlineLength)
		{
			ref = TdcStringRef::MakeInline(data, len);
		}
		else
		{
			const uint32_t off = static_cast<uint32_t>(heap.size());
			heap.insert(heap.end(), data, data + len);
			ref = TdcStringRef::MakeHeap(data, len, off);
		}
		std::memcpy(row + layout->columns[col_idx].offset, &ref, sizeof(ref));
	}
};

template <size_t NWords>
static void
VerifySortWithPlan(const TestRowStore &store,
                   const SortKeyDesc *keys,
                   uint16_t n_keys,
                   const PrefixSortPlan &plan)
{
	std::vector<PrefixSortEntry<NWords>> entries(store.row_count);
	for (uint32_t i = 0; i < store.row_count; ++i)
	{
		plan.EncodeTdcRow<NWords>(store.layout, store.heap.data(), store.GetRow(i), entries[i].words);
		entries[i].ref = SortRowRef{0u, i};
	}

	auto tiebreak = [&](const SortRowRef &a, const SortRowRef &b) {
		return RefCompareRow(store.layout, keys, n_keys,
		                     store.GetRow(a.row_in_seg), store.heap.data(),
		                     store.GetRow(b.row_in_seg), store.heap.data()) < 0;
	};

	PrefixSortKernel::Sort<NWords>(entries.data(), entries.size(), plan.is_fully_normalized, tiebreak);

	/* Verify permutation integrity & monotonic non-decreasing order. */
	std::vector<uint8_t> seen(store.row_count, 0);
	for (size_t i = 0; i < entries.size(); ++i)
	{
		const uint32_t idx = entries[i].ref.row_in_seg;
		assert(idx < store.row_count);
		assert(seen[idx] == 0);
		seen[idx] = 1;
		if (i > 0)
		{
			const int cmp = RefCompareRow(store.layout, keys, n_keys,
			                              store.GetRow(entries[i - 1].ref.row_in_seg), store.heap.data(),
			                              store.GetRow(idx), store.heap.data());
			assert(cmp <= 0);
		}
	}
}

static void
RunAndVerifyAdaptive(const TestRowStore &store, const std::vector<SortKeyDesc> &keys)
{
	const uint16_t n_keys = static_cast<uint16_t>(keys.size());
	assert(n_keys <= 64);
	bool has_null[64]{};
	uint32_t max_len[64]{};
	bool has_nul[64]{};

	for (uint32_t r = 0; r < store.row_count; ++r)
	{
		const uint8_t *row = store.GetRow(r);
		for (uint16_t k = 0; k < n_keys; ++k)
		{
			const uint16_t cidx = keys[k].col_idx;
			if (TupleDataLayoutColumnIsNull(store.layout, row, cidx))
			{
				has_null[k] = true;
				continue;
			}
			const TdcColumnDesc &col = store.layout->columns[cidx];
			if (col.kind == TdcColumnKind::STRING_REF &&
			    (col.flags & (kTdcColFlagIsInterval | kTdcColFlagIsTimetz)) == 0)
			{
				TdcStringRef ref{};
				std::memcpy(&ref, row + col.offset, sizeof(ref));
				const char *p = TdcStringRefDataPtr(ref, store.heap.data());
				uint32_t len = ref.len;
				if ((col.flags & kTdcColFlagTrimsTrailingSpaces) != 0 && p != nullptr)
				{
					while (len > 0 && p[len - 1] == ' ')
						--len;
				}
				if (len > max_len[k])
					max_len[k] = len;
				if (!has_nul[k] && len > 0 && p != nullptr && std::memchr(p, '\0', len) != nullptr)
					has_nul[k] = true;
			}
		}
	}

	const PrefixSortPlan plan = PrefixSortPlan::Build(
		store.layout, keys.data(), n_keys,
		has_null, max_len, has_nul, 3);

	if (plan.n_words == 1)
		VerifySortWithPlan<1>(store, keys.data(), n_keys, plan);
	else if (plan.n_words == 2)
		VerifySortWithPlan<2>(store, keys.data(), n_keys, plan);
	else
		VerifySortWithPlan<3>(store, keys.data(), n_keys, plan);
}

static void
TestFloatAndDecimalSpecials()
{
	/* Float64 specials: -Inf, -1.5, -0.0, +0.0, 1.5, +Inf, NaN, NULL */
	TestRowStore s;
	TdcColumnDesc c{};
	c.kind = TdcColumnKind::FLOAT64;
	c.width = 8;
	s.Init({c});

	const double vals[] = {
		std::numeric_limits<double>::quiet_NaN(),
		std::numeric_limits<double>::infinity(),
		-std::numeric_limits<double>::infinity(),
		-0.0, 0.0, -42.5, 42.5, 1e-300, -1e-300, 1e300, -1e300
	};
	for (int rep = 0; rep < 30; ++rep)
	{
		for (double v : vals)
		{
			uint8_t *r = s.AddRow();
			std::memcpy(r + s.layout->columns[0].offset, &v, sizeof(v));
		}
		uint8_t *nr = s.AddRow();
		s.SetNull(nr, 0);
	}

	for (bool asc : {true, false})
		for (bool nf : {true, false})
			RunAndVerifyAdaptive(s, {SortKeyDesc{InvalidOid, 0, asc, nf, 0}});

	/* Decimal 128 specials: -Inf, MIN_FINITE, 0, MAX_FINITE, +Inf, NaN */
	TestRowStore sd;
	TdcColumnDesc dc{};
	dc.kind = TdcColumnKind::INT128;
	dc.width = sizeof(NumericWideInt);
	dc.flags = kTdcColFlagIsDecimal;
	sd.Init({dc});

	const NumericWideInt dvals[] = {
		yaap::core::kDecimalNaN,
		yaap::core::kDecimalInfinity,
		yaap::core::kDecimalNegInfinity,
		WideIntFromInt64(-100000),
		WideIntFromInt64(0),
		WideIntFromInt64(100000),
	};
	for (int rep = 0; rep < 20; ++rep)
	{
		for (NumericWideInt v : dvals)
		{
			uint8_t *r = sd.AddRow();
			std::memcpy(r + sd.layout->columns[0].offset, &v, sizeof(v));
		}
		uint8_t *nr = sd.AddRow();
		sd.SetNull(nr, 0);
	}
	for (bool asc : {true, false})
		for (bool nf : {true, false})
			RunAndVerifyAdaptive(sd, {SortKeyDesc{InvalidOid, 0, asc, nf, 0}});
}

static void
TestIntervalAndTimetz()
{
	/* Interval 16B */
	TestRowStore si;
	TdcColumnDesc ic{};
	ic.kind = TdcColumnKind::STRING_REF;
	ic.width = sizeof(TdcStringRef);
	ic.flags = kTdcColFlagIsInterval;
	si.Init({ic});

	std::mt19937_64 rng(12345);
	for (int i = 0; i < 400; ++i)
	{
		uint8_t *r = si.AddRow();
		if (i % 17 == 0)
		{
			si.SetNull(r, 0);
			continue;
		}
		char buf[16];
		int64_t t = static_cast<int64_t>(rng() % 2000000000ULL) - 1000000000LL;
		int32_t d = static_cast<int32_t>(rng() % 60) - 30;
		int32_t m = static_cast<int32_t>(rng() % 24) - 12;
		std::memcpy(buf, &t, 8);
		std::memcpy(buf + 8, &d, 4);
		std::memcpy(buf + 12, &m, 4);
		si.SetString(r, 0, buf, 16);
	}
	for (bool asc : {true, false})
		for (bool nf : {true, false})
			RunAndVerifyAdaptive(si, {SortKeyDesc{InvalidOid, 0, asc, nf, 0}});

	/* Timetz 12B */
	TestRowStore st;
	TdcColumnDesc tc{};
	tc.kind = TdcColumnKind::STRING_REF;
	tc.width = sizeof(TdcStringRef);
	tc.flags = kTdcColFlagIsTimetz;
	st.Init({tc});

	for (int i = 0; i < 400; ++i)
	{
		uint8_t *r = st.AddRow();
		if (i % 19 == 0)
		{
			st.SetNull(r, 0);
			continue;
		}
		char buf[12];
		int64_t t = static_cast<int64_t>(rng() % 86400000000ULL);
		int32_t z = static_cast<int32_t>((rng() % 25) * 3600) - 43200;
		std::memcpy(buf, &t, 8);
		std::memcpy(buf + 8, &z, 4);
		st.SetString(r, 0, buf, 12);
	}
	for (bool asc : {true, false})
		for (bool nf : {true, false})
			RunAndVerifyAdaptive(st, {SortKeyDesc{InvalidOid, 0, asc, nf, 0}});
}

static void
TestStringsBpcharAndByteaNul()
{
	/* BPCHAR trailing spaces */
	TestRowStore sb;
	TdcColumnDesc bc{};
	bc.kind = TdcColumnKind::STRING_REF;
	bc.width = sizeof(TdcStringRef);
	bc.flags = kTdcColFlagTrimsTrailingSpaces;
	sb.Init({bc});

	const std::vector<std::string> bpvals = {
		"", "   ", "a", "a   ", "a ", "ab", "ab  ", "abcde1234567890   ", "abcde1234567890", "b"
	};
	for (int rep = 0; rep < 30; ++rep)
	{
		for (const auto &v : bpvals)
		{
			uint8_t *r = sb.AddRow();
			sb.SetString(r, 0, v.data(), static_cast<uint32_t>(v.size()));
		}
	}
	for (bool asc : {true, false})
		RunAndVerifyAdaptive(sb, {SortKeyDesc{InvalidOid, 0, asc, false, 0}});

	/* BYTEA with embedded NUL bytes */
	TestRowStore sby;
	TdcColumnDesc byc{};
	byc.kind = TdcColumnKind::STRING_REF;
	byc.width = sizeof(TdcStringRef);
	sby.Init({byc});

	const std::vector<std::string> bytea_vals = {
		std::string("", 0),
		std::string("\0", 1),
		std::string("\0\0", 2),
		std::string("a", 1),
		std::string("a\0", 2),
		std::string("a\0\0", 3),
		std::string("a\0b", 3),
		std::string("aa", 2),
		std::string("longprefix1234567890123456\0a", 28),
		std::string("longprefix1234567890123456\0b", 28),
		std::string("longprefix1234567890123456", 26),
	};
	for (int rep = 0; rep < 25; ++rep)
	{
		for (const auto &v : bytea_vals)
		{
			uint8_t *r = sby.AddRow();
			sby.SetString(r, 0, v.data(), static_cast<uint32_t>(v.size()));
		}
		uint8_t *nr = sby.AddRow();
		sby.SetNull(nr, 0);
	}
	for (bool asc : {true, false})
		for (bool nf : {true, false})
			RunAndVerifyAdaptive(sby, {SortKeyDesc{InvalidOid, 0, asc, nf, 0}});
}

static void
TestRadixPresortedReverseAndDuplicates()
{
	/* Large N = 10000 INT64 with constant high 4 bytes -> triggers MsdRadixSort64 skipping 4 bytes */
	TestRowStore s;
	TdcColumnDesc c{};
	c.kind = TdcColumnKind::INT64;
	c.width = 8;
	s.Init({c});

	std::mt19937_64 rng(999);
	for (int i = 0; i < 10000; ++i)
	{
		int64_t v = 1000000000LL + static_cast<int64_t>(rng() % 500000);
		uint8_t *r = s.AddRow();
		std::memcpy(r + s.layout->columns[0].offset, &v, 8);
	}
	RunAndVerifyAdaptive(s, {SortKeyDesc{InvalidOid, 0, true, false, 0}});
	RunAndVerifyAdaptive(s, {SortKeyDesc{InvalidOid, 0, false, false, 0}});

	/* Already sorted & reverse sorted */
	TestRowStore s2;
	s2.Init({c});
	for (int i = 0; i < 1000; ++i)
	{
		int64_t v = i * 3;
		uint8_t *r = s2.AddRow();
		std::memcpy(r + s2.layout->columns[0].offset, &v, 8);
	}
	RunAndVerifyAdaptive(s2, {SortKeyDesc{InvalidOid, 0, true, false, 0}});
	RunAndVerifyAdaptive(s2, {SortKeyDesc{InvalidOid, 0, false, false, 0}});

	/* Heavy duplicates (3-way fat partition) */
	TestRowStore s3;
	TdcColumnDesc c2{};
	c2.kind = TdcColumnKind::INT32;
	c2.width = 4;
	s3.Init({c, c2});
	for (int i = 0; i < 4000; ++i)
	{
		int64_t v1 = static_cast<int64_t>(rng() % 4);
		int32_t v2 = static_cast<int32_t>(rng() % 7) - 3;
		uint8_t *r = s3.AddRow();
		std::memcpy(r + s3.layout->columns[0].offset, &v1, 8);
		std::memcpy(r + s3.layout->columns[1].offset, &v2, 4);
	}
	RunAndVerifyAdaptive(s3, {
		SortKeyDesc{InvalidOid, 0, true, false, 0},
		SortKeyDesc{InvalidOid, 1, false, true, 0}
	});
}

static void
TestFuzzMultiColumn()
{
	std::mt19937_64 rng(20261211);
	for (int trial = 0; trial < 40; ++trial)
	{
		const uint16_t n_cols = static_cast<uint16_t>(1 + (rng() % 5));
		std::vector<TdcColumnDesc> cols(n_cols);
		std::vector<SortKeyDesc> keys(n_cols);

		for (uint16_t k = 0; k < n_cols; ++k)
		{
			const int pick = static_cast<int>(rng() % 8);
			TdcColumnDesc d{};
			switch (pick)
			{
				case 0: d.kind = TdcColumnKind::UINT8; d.width = 1; break;
				case 1: d.kind = TdcColumnKind::INT16; d.width = 2; break;
				case 2: d.kind = TdcColumnKind::INT32; d.width = 4; break;
				case 3: d.kind = TdcColumnKind::UINT32; d.width = 4; break;
				case 4: d.kind = TdcColumnKind::INT64; d.width = 8; break;
				case 5: d.kind = TdcColumnKind::FLOAT32; d.width = 4; break;
				case 6: d.kind = TdcColumnKind::FLOAT64; d.width = 8; break;
				default: d.kind = TdcColumnKind::STRING_REF; d.width = sizeof(TdcStringRef); break;
			}
			cols[k] = d;
			keys[k] = SortKeyDesc{InvalidOid, k, (rng() & 1) != 0, (rng() & 1) != 0, 0};
		}

		TestRowStore s;
		s.Init(cols);
		const uint32_t nrows = 350;
		for (uint32_t r = 0; r < nrows; ++r)
		{
			uint8_t *row = s.AddRow();
			for (uint16_t k = 0; k < n_cols; ++k)
			{
				if ((rng() % 11) == 0)
				{
					s.SetNull(row, k);
					continue;
				}
				const TdcColumnDesc &col = s.layout->columns[k];
				switch (col.kind)
				{
					case TdcColumnKind::UINT8:
					{
						uint8_t v = static_cast<uint8_t>(rng() % 8);
						std::memcpy(row + col.offset, &v, 1);
						break;
					}
					case TdcColumnKind::INT16:
					{
						int16_t v = static_cast<int16_t>(rng() % 20) - 10;
						std::memcpy(row + col.offset, &v, 2);
						break;
					}
					case TdcColumnKind::INT32:
					{
						int32_t v = static_cast<int32_t>(rng() % 30) - 15;
						std::memcpy(row + col.offset, &v, 4);
						break;
					}
					case TdcColumnKind::UINT32:
					{
						uint32_t v = static_cast<uint32_t>(rng() % 30);
						std::memcpy(row + col.offset, &v, 4);
						break;
					}
					case TdcColumnKind::INT64:
					{
						int64_t v = static_cast<int64_t>(rng() % 40) - 20;
						std::memcpy(row + col.offset, &v, 8);
						break;
					}
					case TdcColumnKind::FLOAT32:
					{
						float v = static_cast<float>(static_cast<int>(rng() % 20) - 10) * 0.5f;
						if ((rng() % 25) == 0) v = std::numeric_limits<float>::quiet_NaN();
						std::memcpy(row + col.offset, &v, 4);
						break;
					}
					case TdcColumnKind::FLOAT64:
					{
						double v = static_cast<double>(static_cast<int>(rng() % 20) - 10) * 0.25;
						if ((rng() % 25) == 0) v = std::numeric_limits<double>::quiet_NaN();
						std::memcpy(row + col.offset, &v, 8);
						break;
					}
					case TdcColumnKind::STRING_REF:
					{
						const uint32_t len = static_cast<uint32_t>(rng() % 30);
						std::string str(len, 'a');
						for (uint32_t j = 0; j < len; ++j)
							str[j] = static_cast<char>('a' + (rng() % 4));
						s.SetString(row, k, str.data(), len);
						break;
					}
					default:
						break;
				}
			}
		}

		RunAndVerifyAdaptive(s, keys);
	}
}

static void
TestPrefixLoserTreeAndRankSplit()
{
	std::mt19937_64 rng(20261212);

	const uint32_t ks[] = {1, 2, 3, 7, 16, 32};
	for (uint32_t k : ks)
	{
		for (int mode = 0; mode < 2; ++mode)
		{
			const bool norm8 = (mode == 0);
			std::vector<std::vector<std::pair<int64_t, int32_t>>> runs(k);
			uint64_t lengths[32]{};
			std::vector<std::pair<int64_t, int32_t>> expected;
			for (uint32_t r = 0; r < k; ++r)
			{
				const size_t len = (r % 5 == 0 && k > 2) ? 0 : static_cast<size_t>(1 + (rng() % 80));
				runs[r].resize(len);
				for (size_t i = 0; i < len; ++i)
				{
					int64_t k1 = static_cast<int64_t>(rng() % 12) - 6;
					int32_t k2 = norm8 ? 0 : static_cast<int32_t>(rng() % 10) - 5;
					runs[r][i] = {k1, k2};
				}
				std::sort(runs[r].begin(), runs[r].end());
				lengths[r] = len;
				expected.insert(expected.end(), runs[r].begin(), runs[r].end());
			}
			std::sort(expected.begin(), expected.end());

			/* 1. Verify PrefixLoserTree K-way merge */
			PrefixLoserTree<32> tree;
			tree.Init(k, norm8);
			std::vector<size_t> pos(k, 0);
			auto encode_w0 = [](int64_t v) -> uint64_t {
				return static_cast<uint64_t>(v) ^ (UINT64_C(1) << 63);
			};
			for (uint32_t r = 0; r < k; ++r)
			{
				if (runs[r].empty())
					tree.SetLeaf(r, 0, true);
				else
					tree.SetLeaf(r, encode_w0(runs[r][0].first), false);
			}
			auto exact_cmp = [&](uint32_t a, uint32_t b) -> int {
				const auto &va = runs[a][pos[a]];
				const auto &vb = runs[b][pos[b]];
				if (va.first != vb.first)
					return va.first < vb.first ? -1 : 1;
				if (va.second != vb.second)
					return va.second < vb.second ? -1 : 1;
				return 0;
			};
			tree.Build(exact_cmp);

			std::vector<std::pair<int64_t, int32_t>> merged;
			merged.reserve(expected.size());
			while (!tree.IsExhausted())
			{
				const uint32_t w = tree.Winner();
				merged.push_back(runs[w][pos[w]]);
				++pos[w];
				if (pos[w] < runs[w].size())
					tree.SetLeaf(w, encode_w0(runs[w][pos[w]].first), false);
				else
					tree.SetLeaf(w, 0, true);
				tree.Replay(w, exact_cmp);
			}
			assert(merged == expected);

			/* 2. Verify ComputeKWayRankSplit across P = 4 parallel partitions */
			const uint64_t total = expected.size();
			const uint32_t parts = 4;
			uint64_t prev_cuts[32]{};
			std::vector<std::pair<int64_t, int32_t>> parallel_merged;
			parallel_merged.reserve(total);

			auto row_cmp = [&](uint32_t ra, uint64_t ia, uint32_t rb, uint64_t ib) -> int {
				const auto &va = runs[ra][ia];
				const auto &vb = runs[rb][ib];
				if (va.first != vb.first)
					return va.first < vb.first ? -1 : 1;
				if (va.second != vb.second)
					return va.second < vb.second ? -1 : 1;
				return 0;
			};

			for (uint32_t p = 1; p <= parts; ++p)
			{
				const uint64_t target = (total * p) / parts;
				uint64_t cuts[32]{};
				ComputeKWayRankSplit<32>(k, lengths, target, cuts, row_cmp);

				uint64_t sum = 0;
				for (uint32_t r = 0; r < k; ++r)
				{
					assert(cuts[r] >= prev_cuts[r]);
					assert(cuts[r] <= lengths[r]);
					sum += cuts[r];
				}
				assert(sum == target);

				std::vector<size_t> sp(k);
				PrefixLoserTree<32> ptree;
				ptree.Init(k, norm8);
				for (uint32_t r = 0; r < k; ++r)
				{
					sp[r] = prev_cuts[r];
					if (sp[r] < cuts[r])
						ptree.SetLeaf(r, encode_w0(runs[r][sp[r]].first), false);
					else
						ptree.SetLeaf(r, 0, true);
				}
				auto slice_cmp = [&](uint32_t a, uint32_t b) -> int {
					return row_cmp(a, sp[a], b, sp[b]);
				};
				ptree.Build(slice_cmp);
				while (!ptree.IsExhausted())
				{
					const uint32_t w = ptree.Winner();
					parallel_merged.push_back(runs[w][sp[w]]);
					++sp[w];
					if (sp[w] < cuts[w])
						ptree.SetLeaf(w, encode_w0(runs[w][sp[w]].first), false);
					else
						ptree.SetLeaf(w, 0, true);
					ptree.Replay(w, slice_cmp);
				}
				std::memcpy(prev_cuts, cuts, sizeof(prev_cuts));
			}
			assert(parallel_merged == expected);
		}
	}
}

}  // namespace

extern "C" {
bool errstart_cold(int elevel, const char *domain)
{
	(void) elevel;
	(void) domain;
	return false;
}
int errmsg_internal(const char *fmt, ...)
{
	(void) fmt;
	return 0;
}
void errfinish(const char *filename, int lineno, const char *funcname)
{
	(void) filename;
	(void) lineno;
	(void) funcname;
	std::abort();
}
}

static void
TestMultiWordRadixAndPdqSort()
{
	/* 2-word (INT64, INT64) and 3-word (INT64, INT64, INT64):
	 * random, near-sorted (1% swaps -> PDQSort), reverse, 16-runs,
	 * low-cardinality k1, and 4-column tiebreak (3 prefix words + 4th col tiebreak). */
	std::mt19937_64 rng(20261213);
	TdcColumnDesc c64{};
	c64.kind = TdcColumnKind::INT64;
	c64.width = 8;

	/* 2-word tests (N = 10000) */
	{
		const uint32_t N = 10000;
		for (int dist = 0; dist < 5; ++dist)
		{
			TestRowStore s;
			s.Init({c64, c64});
			std::vector<std::pair<int64_t, int64_t>> vals(N);
			for (uint32_t i = 0; i < N; ++i)
			{
				if (dist == 0)
					vals[i] = {static_cast<int64_t>(rng()), static_cast<int64_t>(rng())};
				else if (dist == 1)
					vals[i] = {static_cast<int64_t>(i / 4), static_cast<int64_t>(i)};
				else if (dist == 2)
					vals[i] = {static_cast<int64_t>((N - i) / 4), static_cast<int64_t>(N - i)};
				else if (dist == 3)
					vals[i] = {static_cast<int64_t>(rng() % 32), static_cast<int64_t>(rng() % 50000)};
				else
					vals[i] = {static_cast<int64_t>(i % (N / 16)), static_cast<int64_t>(i)};
			}
			if (dist == 1)
			{
				for (uint32_t k = 0; k < N / 100; ++k)
					std::swap(vals[rng() % N], vals[rng() % N]);
			}
			for (uint32_t i = 0; i < N; ++i)
			{
				uint8_t *r = s.AddRow();
				std::memcpy(r + s.layout->columns[0].offset, &vals[i].first, 8);
				std::memcpy(r + s.layout->columns[1].offset, &vals[i].second, 8);
			}
			RunAndVerifyAdaptive(s, {
				SortKeyDesc{InvalidOid, 0, true, false, 0},
				SortKeyDesc{InvalidOid, 1, false, false, 0}
			});
		}
	}

	/* 3-word + 4th-column tiebreak test (N = 8000) */
	{
		const uint32_t N = 8000;
		for (int dist = 0; dist < 3; ++dist)
		{
			TestRowStore s;
			s.Init({c64, c64, c64, c64});
			for (uint32_t i = 0; i < N; ++i)
			{
				int64_t v0, v1, v2, v3;
				if (dist == 0)
				{
					v0 = static_cast<int64_t>(rng() % 1000);
					v1 = static_cast<int64_t>(rng() % 1000);
					v2 = static_cast<int64_t>(rng() % 1000);
					v3 = static_cast<int64_t>(rng());
				}
				else if (dist == 1)
				{
					v0 = static_cast<int64_t>(rng() % 3);
					v1 = static_cast<int64_t>(rng() % 3);
					v2 = static_cast<int64_t>(rng() % 3);
					v3 = static_cast<int64_t>(rng() % 500) - 250;
				}
				else
				{
					v0 = static_cast<int64_t>(i / 100);
					v1 = static_cast<int64_t>((i / 10) % 10);
					v2 = static_cast<int64_t>(i % 10);
					v3 = static_cast<int64_t>(i);
					if ((rng() % 100) == 0)
						v0 = static_cast<int64_t>(rng() % 80);
				}
				uint8_t *r = s.AddRow();
				std::memcpy(r + s.layout->columns[0].offset, &v0, 8);
				std::memcpy(r + s.layout->columns[1].offset, &v1, 8);
				std::memcpy(r + s.layout->columns[2].offset, &v2, 8);
				std::memcpy(r + s.layout->columns[3].offset, &v3, 8);
			}
			RunAndVerifyAdaptive(s, {
				SortKeyDesc{InvalidOid, 0, true, false, 0},
				SortKeyDesc{InvalidOid, 1, true, false, 0},
				SortKeyDesc{InvalidOid, 2, false, false, 0}
			});
			RunAndVerifyAdaptive(s, {
				SortKeyDesc{InvalidOid, 0, true, false, 0},
				SortKeyDesc{InvalidOid, 1, false, false, 0},
				SortKeyDesc{InvalidOid, 2, true, false, 0},
				SortKeyDesc{InvalidOid, 3, false, false, 0}
			});
		}
	}

	/* Long-prefix string tiebreak: strictly reverse, common 32B prefix + suffix,
	 * and low-cardinality first key with constant middle bytes (singleton-bucket skip). */
	{
		TdcColumnDesc cs{};
		cs.kind = TdcColumnKind::STRING_REF;
		cs.width = sizeof(TdcStringRef);
		const uint32_t N = 2000;
		for (int mode = 0; mode < 3; ++mode)
		{
			TestRowStore s;
			s.Init({cs});
			for (uint32_t i = 0; i < N; ++i)
			{
				const uint32_t idx = (mode == 0) ? (N - 1 - i) : static_cast<uint32_t>(rng() % N);
				auto fmt_u32 = [](uint32_t v, int width) {
					std::string out(static_cast<size_t>(width), '0');
					for (int p = width - 1; p >= 0; --p)
					{
						out[static_cast<size_t>(p)] = static_cast<char>('0' + (v % 10u));
						v /= 10u;
					}
					return out;
				};
				std::string str;
				if (mode == 0)
					str = "common_prefix_24_bytes__" + fmt_u32(idx, 8);
				else if (mode == 1)
					str = "shared_long_url_header_0000_" + fmt_u32(idx % 500u, 6);
				else
					str = "g" + fmt_u32(idx % 4u, 1) + "_const_middle_segment_" + fmt_u32(idx, 8);
				uint8_t *r = s.AddRow();
				s.SetString(r, 0, str.data(), static_cast<uint32_t>(str.size()));
			}
			RunAndVerifyAdaptive(s, {SortKeyDesc{InvalidOid, 0, true, false, 0}});
		}
	}
}

static void
TestEncodeSingleScalarPrefix8Parity()
{
	using yaap::core::PhysicalType;

	struct CaseSpec {
		PhysicalType  phys;
		TdcColumnKind kind;
		uint16_t      width;
	};
	const CaseSpec specs[] = {
		{PhysicalType::INT8,    TdcColumnKind::UINT8,   1},
		{PhysicalType::INT16,   TdcColumnKind::INT16,   2},
		{PhysicalType::INT32,   TdcColumnKind::INT32,   4},
		{PhysicalType::UINT32,  TdcColumnKind::UINT32,  4},
		{PhysicalType::INT64,   TdcColumnKind::INT64,   8},
		{PhysicalType::FLOAT32, TdcColumnKind::FLOAT32, 4},
		{PhysicalType::FLOAT64, TdcColumnKind::FLOAT64, 8},
	};

	std::mt19937_64 rng(20261214);
	for (const auto &sp : specs)
	{
		TestRowStore s;
		TdcColumnDesc col{};
		col.kind = sp.kind;
		col.width = sp.width;
		s.Init({col});

		std::vector<uint64_t> raw_samples;
		std::vector<bool> null_samples;

		if (sp.phys == PhysicalType::FLOAT32)
		{
			const float fvals[] = {
				-std::numeric_limits<float>::infinity(),
				-1e20f, -1.5f, -0.0f, 0.0f, 1.5f, 1e20f,
				std::numeric_limits<float>::infinity(),
				std::numeric_limits<float>::quiet_NaN()
			};
			for (float fv : fvals)
			{
				uint32_t u32 = 0;
				std::memcpy(&u32, &fv, sizeof(u32));
				uint8_t *r = s.AddRow();
				std::memcpy(r + s.layout->columns[0].offset, &fv, sizeof(fv));
				raw_samples.push_back(static_cast<uint64_t>(u32));
				null_samples.push_back(false);
			}
		}
		else if (sp.phys == PhysicalType::FLOAT64)
		{
			const double dvals[] = {
				-std::numeric_limits<double>::infinity(),
				-1e200, -42.25, -0.0, 0.0, 42.25, 1e200,
				std::numeric_limits<double>::infinity(),
				std::numeric_limits<double>::quiet_NaN()
			};
			for (double dv : dvals)
			{
				uint64_t u64 = 0;
				std::memcpy(&u64, &dv, sizeof(u64));
				uint8_t *r = s.AddRow();
				std::memcpy(r + s.layout->columns[0].offset, &dv, sizeof(dv));
				raw_samples.push_back(u64);
				null_samples.push_back(false);
			}
		}
		else
		{
			const uint64_t edge_vals[] = {
				0ULL, 1ULL, 0x7FULL, 0x80ULL, 0xFFULL,
				0x7FFFULL, 0x8000ULL, 0xFFFFULL,
				0x7FFFFFFFULL, 0x80000000ULL, 0xFFFFFFFFULL,
				0x7FFFFFFFFFFFFFFFULL, 0x8000000000000000ULL, 0xFFFFFFFFFFFFFFFFULL
			};
			for (uint64_t ev : edge_vals)
			{
				uint8_t *r = s.AddRow();
				uint64_t masked = ev;
				if (sp.width == 1) masked &= 0xFFULL;
				else if (sp.width == 2) masked &= 0xFFFFULL;
				else if (sp.width == 4) masked &= 0xFFFFFFFFULL;
				std::memcpy(r + s.layout->columns[0].offset, &masked, sp.width);
				raw_samples.push_back(masked);
				null_samples.push_back(false);
			}
			for (int i = 0; i < 32; ++i)
			{
				uint64_t rv = rng();
				if (sp.width == 1) rv &= 0xFFULL;
				else if (sp.width == 2) rv &= 0xFFFFULL;
				else if (sp.width == 4) rv &= 0xFFFFFFFFULL;
				uint8_t *r = s.AddRow();
				std::memcpy(r + s.layout->columns[0].offset, &rv, sp.width);
				raw_samples.push_back(rv);
				null_samples.push_back(false);
			}
		}

		/* Add a NULL row too */
		uint8_t *nr = s.AddRow();
		s.SetNull(nr, 0);
		raw_samples.push_back(0ULL);
		null_samples.push_back(true);

		for (bool asc : {true, false})
		{
			for (bool nf : {true, false})
			{
				for (bool hn : {true, false})
				{
					const SortKeyDesc sk{InvalidOid, 0, asc, nf, 0};
					const PrefixSortPlan plan = PrefixSortPlan::Build(
						s.layout, &sk, 1, &hn, nullptr, nullptr, 1);
					for (uint32_t i = 0; i < s.row_count; ++i)
					{
						if (!hn && null_samples[i])
							continue;
						uint64_t expected_w0 = 0;
						plan.EncodeTdcRow<1>(s.layout, s.heap.data(), s.GetRow(i), &expected_w0);
						const uint64_t actual_w0 = PrefixSortPlan::EncodeSingleScalarPrefix8(
							sp.phys, asc, nf, hn, null_samples[i], raw_samples[i]);
						assert(actual_w0 == expected_w0);
					}
				}
			}
		}
	}
}

static void
TestTupleDataKeyLayoutIsPrefixOfPayload()
{
	/* Build a 4-column join build payload layout:
	 *   col 0: INT32 (key 0)
	 *   col 1: INT64 (key 1)
	 *   col 2: STRING_REF (non-key payload)
	 *   col 3: FLOAT64 (non-key payload)
	 */
	TupleDataLayoutSpec pay_spec{};
	TupleDataLayoutInit(&pay_spec);
	TupleDataLayoutAppendColumn(&pay_spec, TdcColumnKind::INT32, 0, InvalidOid, 0);
	TupleDataLayoutAppendColumn(&pay_spec, TdcColumnKind::INT64, 1, InvalidOid, 0);
	TupleDataLayoutAppendColumn(&pay_spec, TdcColumnKind::STRING_REF, 2, InvalidOid, 0, kTdcColFlagTrimsTrailingSpaces);
	TupleDataLayoutAppendColumn(&pay_spec, TdcColumnKind::FLOAT64, 3, InvalidOid, 0);
	TupleDataLayoutEnableValidity(&pay_spec);
	TupleDataLayoutSeal(&pay_spec);

	TupleDataLayoutSpec key_spec{};
	TupleDataLayoutInit(&key_spec);
	TupleDataLayoutAppendColumn(&key_spec, TdcColumnKind::INT32, 0, InvalidOid, 0);
	TupleDataLayoutAppendColumn(&key_spec, TdcColumnKind::INT64, 1, InvalidOid, 0);
	TupleDataLayoutEnableValidity(&key_spec);
	TupleDataLayoutSeal(&key_spec);

	/* Before unifying row_width/validity_width, key_spec has narrower row_width -> false */
	std::vector<uint8_t> pay_buf(TupleDataLayoutSerializedBytes(pay_spec), 0);
	TupleDataLayoutSerializeTo(pay_spec, pay_buf.data(), static_cast<uint32_t>(pay_buf.size()));
	const auto *pay_layout = reinterpret_cast<const TupleDataLayout *>(pay_buf.data());

	std::vector<uint8_t> key_narrow_buf(TupleDataLayoutSerializedBytes(key_spec), 0);
	TupleDataLayoutSerializeTo(key_spec, key_narrow_buf.data(), static_cast<uint32_t>(key_narrow_buf.size()));
	const auto *key_narrow = reinterpret_cast<const TupleDataLayout *>(key_narrow_buf.data());
	assert(!TupleDataKeyLayoutIsPrefixOfPayload(key_narrow, pay_layout));

	/* Unify row_width and validity_width as compile_join.cpp does */
	key_spec.row_width = pay_spec.row_width;
	key_spec.validity_width = pay_spec.validity_width;
	std::vector<uint8_t> key_uni_buf(TupleDataLayoutSerializedBytes(key_spec), 0);
	TupleDataLayoutSerializeTo(key_spec, key_uni_buf.data(), static_cast<uint32_t>(key_uni_buf.size()));
	const auto *key_uni = reinterpret_cast<const TupleDataLayout *>(key_uni_buf.data());

	assert(TupleDataKeyLayoutIsPrefixOfPayload(key_uni, pay_layout));
	assert(TupleDataLayoutValidityOffset(key_uni) == TupleDataLayoutValidityOffset(pay_layout));

	/* Mismatched column flags or kind in prefix must be rejected */
	TupleDataLayoutSpec bad_spec = key_spec;
	bad_spec.columns[0].flags = kTdcColFlagTrimsTrailingSpaces;
	std::vector<uint8_t> bad_buf(TupleDataLayoutSerializedBytes(bad_spec), 0);
	TupleDataLayoutSerializeTo(bad_spec, bad_buf.data(), static_cast<uint32_t>(bad_buf.size()));
	const auto *bad_layout = reinterpret_cast<const TupleDataLayout *>(bad_buf.data());
	assert(!TupleDataKeyLayoutIsPrefixOfPayload(bad_layout, pay_layout));
}

int
main()
{
	TestFloatAndDecimalSpecials();
	TestIntervalAndTimetz();
	TestStringsBpcharAndByteaNul();
	TestRadixPresortedReverseAndDuplicates();
	TestMultiWordRadixAndPdqSort();
	TestFuzzMultiColumn();
	TestPrefixLoserTreeAndRankSplit();
	TestEncodeSingleScalarPrefix8Parity();
	TestTupleDataKeyLayoutIsPrefixOfPayload();
	std::puts("prefix_sort_unit: ALL PASSED");
	return 0;
}
