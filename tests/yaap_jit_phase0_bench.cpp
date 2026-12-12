/*
 * Phase 0 Unit Test & Head-to-Head Compilation / Execution Benchmark:
 *   1. Verifies YaapJitRuntimeContext / YaapColumnSliceABI standard-layout ABI.
 *   2. Verifies Singleton LLJIT initialization count (== 1) and ORC
 *      ResourceTracker module eviction / memory reclamation.
 *   3. Verifies bit-for-bit HeapTuple deform parity across all optimization tiers.
 *   4. Verifies 100% Position-Independent (PIC) YaapJitRuntimeContext batch
 *      micro-kernel execution (dense_nonnull, general with NULLs/SelectionVector/
 *      Constant/Dictionary slices, RuntimeParam switching without recompilation,
 *      and non-throwing overflow / division-by-zero error firewall).
 *   5. Benchmarks compile latency (p50 / mean / p95 + IR/Opt/CodeGen breakdown)
 *      and generated code runtime throughput (ns/row) against the unmodified
 *      bc4fe53 v1 baseline provider.
 */

#include "jit/yaap_jit_abi_bridge.hpp"
#include "vector/yaap_jit_provider.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <numeric>
#include <string>
#include <vector>

using namespace yaap::core;
using namespace yaap::core::jit;

namespace {

/* Mirror of v1 ABI structs so --bench can dlopen unmodified bc4fe53 baseline */
struct LegacyV1CompileRequest {
	uint32_t abi_version;
	const YaapJitLayoutInfo *layout;
	const YaapJitRuntimeHelpers *helpers;
	const YaapJitAttMeta *atts;
	int32_t natts;
	const YaapJitTargetMeta *targets;
	int32_t ntargets;
	int32_t last_att_index;
	bool want_batch;
};

struct LegacyV1CompileResult {
	void *context;
	void *scalar_fn;
	void *batch_fn;
	uint64_t compile_ns;
};

struct LegacyV1ProviderVTable {
	uint32_t abi_version;
	const char *backend_name;
	bool (*probe_available)(char *err_buf, size_t err_buf_len);
	bool (*compile_deform)(const LegacyV1CompileRequest *req,
						   LegacyV1CompileResult *out,
						   char *err_buf,
						   size_t err_buf_len);
	void (*release_context)(void *context);
	void (*shutdown)(void);
};

using LegacyV1InitFn = bool (*)(LegacyV1ProviderVTable *out_vtable,
								char *err_buf,
								size_t err_buf_len);

using DeformScalarFn = void (*)(const void *tuphdr,
								uint8_t **col_data,
								uint8_t **col_validity,
								int32_t row_idx,
								void *owner_chunk);

using DeformBatchFn = void (*)(const void * const *tuphdrs,
							   int32_t n,
							   uint8_t **col_data,
							   uint8_t **col_validity,
							   int32_t base_row_idx,
							   void *owner_chunk);

/* Minimal mock PostgreSQL HeapTuple layout matching standard 23-byte header */
static constexpr uint16_t kMockHeapHasNull = 0x0001u;
static constexpr uint16_t kMockHeapNattsMask = 0x07FFu;

#pragma pack(push, 1)
struct MockHeapTupleHeader {
	uint8_t pad_prefix[12];
	uint8_t ctid[6];        /* offset 12 */
	uint16_t infomask2;     /* offset 18 */
	uint16_t infomask;      /* offset 20 */
	uint8_t t_hoff;         /* offset 22 */
	uint8_t t_bits[1];      /* offset 23 */
};
#pragma pack(pop)

static const YaapJitLayoutInfo kTestLayout = {
	sizeof(void *),
	12, /* heap_hdr_ctid_offset */
	18, /* heap_hdr_infomask2_offset */
	20, /* heap_hdr_infomask_offset */
	22, /* heap_hdr_hoff_offset */
	23, /* heap_hdr_bits_offset */
	kMockHeapHasNull,
	kMockHeapNattsMask,
	static_cast<uint16_t>(offsetof(EvalValidityMask, all_valid)),
	2,  /* fast_numeric_scale */
	false
};

/* Standalone PG-free runtime helpers for synthetic HeapTuple deform tests */
static void
mock_store_numeric64_fast(const char * /*ptr*/, int64_t *dst)
{
	*dst = -999999;
}

static void
mock_store_numeric64_scaled(const char * /*ptr*/, int64_t *dst, int32_t /*p*/, int32_t /*s*/)
{
	*dst = -888888;
}

static void
mock_store_numeric128_scaled(const char * /*ptr*/, void *dst, int32_t /*s*/)
{
	std::memset(dst, 0, 16);
}

static void
mock_store_stringref_owned(const char *ptr, void *dst, void * /*chunk_ptr*/)
{
	const uint8_t hdr = static_cast<uint8_t>(ptr[0]);
	const uint32_t total = (hdr >> 1) & 0x7Fu;
	const uint32_t pay_len = total >= 1 ? (total - 1u) : 0u;
	YaapStringView sv = (pay_len <= YaapStringView::kInlineLength)
		? YaapStringView::MakeInline(ptr + 1, pay_len)
		: YaapStringView::MakeExternal(ptr + 1, pay_len);
	std::memcpy(dst, &sv, sizeof(sv));
}

static void
mock_store_fixed_bytes(const char *ptr, void *dst, void * /*chunk_ptr*/, uint32_t len)
{
	YaapStringView sv = (len <= YaapStringView::kInlineLength)
		? YaapStringView::MakeInline(ptr, len)
		: YaapStringView::MakeExternal(ptr, len);
	std::memcpy(dst, &sv, sizeof(sv));
}

static void
mock_store_bpchar1(const char *ptr, uint8_t *dst)
{
	const uint8_t hdr = static_cast<uint8_t>(ptr[0]);
	const uint32_t total = (hdr >> 1) & 0x7Fu;
	*dst = (total >= 2) ? static_cast<uint8_t>(ptr[1]) : 0;
}

static size_t
mock_varsize_any(const void *ptr)
{
	const uint8_t b0 = *static_cast<const uint8_t *>(ptr);
	if ((b0 & 0x01u) != 0)
		return static_cast<size_t>((b0 >> 1) & 0x7Fu);
	uint32_t h32 = 0;
	std::memcpy(&h32, ptr, sizeof(uint32_t));
	return static_cast<size_t>((h32 >> 2) & 0x3FFFFFFFu);
}

static const YaapJitRuntimeHelpers kMockHelpers = {
	mock_store_numeric64_fast,
	mock_store_numeric64_scaled,
	mock_store_numeric128_scaled,
	mock_store_stringref_owned,
	mock_store_stringref_owned,
	mock_store_fixed_bytes,
	mock_store_bpchar1,
	mock_varsize_any
};

struct DeformSchemaCase {
	std::string name;
	std::vector<YaapJitAttMeta> atts;
	std::vector<YaapJitTargetMeta> targets;
	int32_t last_att_index = 0;
};

static DeformSchemaCase
MakeNarrow3ColSchema()
{
	DeformSchemaCase s;
	s.name = "Narrow-3col (int32, int64, float8)";
	s.atts = {
		{4, 4, 0, 0},
		{8, 8, 1, 0},
		{8, 8, 1, 0},
	};
	s.targets = {
		{0, 0, YAAP_JIT_DECODE_INT32, 0, 0, 0, 0},
		{1, 1, YAAP_JIT_DECODE_INT64, 0, 0, 0, 0},
		{2, 2, YAAP_JIT_DECODE_FLOAT8, 0, 0, 0, 0},
	};
	s.last_att_index = 2;
	return s;
}

/* Models TPC-H lineitem (16 attributes, 7 projected columns incl. NUMERIC(15,2), DATE, BPCHAR(1)) */
static DeformSchemaCase
MakeTpchLineitem16ColSchema()
{
	DeformSchemaCase s;
	s.name = "TPC-H lineitem-16col (7 targets, 3x NUMERIC(15,2))";
	s.atts = {
		{8, 8, 0, 0},   /* 0: l_orderkey int8 */
		{8, 8, 0, 0},   /* 1: l_partkey int8 */
		{8, 8, 0, 0},   /* 2: l_suppkey int8 */
		{4, 4, 0, 0},   /* 3: l_linenumber int4 */
		{-1, 4, 0, 0},  /* 4: l_quantity numeric(15,2) */
		{-1, 4, 0, 0},  /* 5: l_extendedprice numeric(15,2) */
		{-1, 4, 0, 0},  /* 6: l_discount numeric(15,2) */
		{-1, 4, 0, 0},  /* 7: l_tax numeric(15,2) */
		{-1, 4, 0, 0},  /* 8: l_returnflag char(1) */
		{-1, 4, 0, 0},  /* 9: l_linestatus char(1) */
		{4, 4, 0, 0},   /* 10: l_shipdate date */
		{4, 4, 0, 0},   /* 11: l_commitdate date */
		{4, 4, 0, 0},   /* 12: l_receiptdate date */
		{-1, 4, 0, 0},  /* 13: l_shipinstruct char(25) */
		{-1, 4, 1, 0},  /* 14: l_shipmode char(10) (nullable) */
		{-1, 4, 1, 0},  /* 15: l_comment varchar(44) */
	};
	s.targets = {
		{4, 0, YAAP_JIT_DECODE_NUMERIC, 0, 0, 15, 2},
		{5, 1, YAAP_JIT_DECODE_NUMERIC, 0, 0, 15, 2},
		{6, 2, YAAP_JIT_DECODE_NUMERIC, 0, 0, 15, 2},
		{8, 3, YAAP_JIT_DECODE_BPCHAR1, 0, 0, 0, 0},
		{9, 4, YAAP_JIT_DECODE_BPCHAR1, 0, 0, 0, 0},
		{10, 5, YAAP_JIT_DECODE_DATE32, 0, 0, 0, 0},
		{14, 6, YAAP_JIT_DECODE_STRING_REF, 0, 0, 0, 0},
	};
	s.last_att_index = 14;
	return s;
}

static DeformSchemaCase
MakeWide32ColSchema()
{
	DeformSchemaCase s;
	s.name = "Wide-32col Fact (16 targets, mixed numeric/varlena)";
	for (int i = 0; i < 32; ++i)
	{
		if (i % 4 == 0)
			s.atts.push_back({8, 8, 1, 0});
		else if (i % 4 == 1)
			s.atts.push_back({4, 4, 1, 0});
		else if (i % 4 == 2)
			s.atts.push_back({-1, 4, 1, 0});
		else
			s.atts.push_back({8, 8, 1, 0});
	}
	uint16_t dst = 0;
	for (int16_t i = 0; i < 32; i += 2)
	{
		uint8_t kind = YAAP_JIT_DECODE_INT64;
		int32_t prec = 0, scale = 0;
		if (i % 4 == 2)
		{
			if ((i / 2) % 2 == 0)
			{
				kind = YAAP_JIT_DECODE_NUMERIC;
				prec = 15;
				scale = 2;
			}
			else
			{
				kind = YAAP_JIT_DECODE_STRING_REF;
			}
		}
		s.targets.push_back({i, dst++, kind, 0, 0, prec, scale});
	}
	s.last_att_index = 30;
	return s;
}

/* Builds a 1-byte short varlena PostgreSQL short-numeric representing `dollars.cents`
 * (e.g. 1234.50 => weight=0, dscale=2, digits={1234, 5000}) for fast-path JIT testing. */
static size_t
AppendShortNumericScale2(uint8_t *dst, uint16_t int_part_lt_10000, uint16_t cents_lt_100)
{
	/* payload = 2B numeric short header + 2 * 2B NBASE digits = 6B; total 1B varlena = 7B */
	const uint8_t total_len = 7;
	dst[0] = static_cast<uint8_t>((total_len << 1) | 0x01u); /* little-endian 1B varlena */
	/* NUMERIC_SHORT (0x8000) | dscale=2 (2 << 7 = 0x0100) | weight=0 (0x0000) */
	const uint16_t num_hdr = static_cast<uint16_t>(0x8000u | (2u << 7) | 0u);
	std::memcpy(dst + 1, &num_hdr, 2);
	const int16_t d0 = static_cast<int16_t>(int_part_lt_10000);
	const int16_t d1 = static_cast<int16_t>(cents_lt_100 * 100u);
	std::memcpy(dst + 3, &d0, 2);
	std::memcpy(dst + 5, &d1, 2);
	return total_len;
}

static size_t
AppendShortVarlenaStr(uint8_t *dst, const char *s)
{
	const size_t slen = std::strlen(s);
	const uint8_t total = static_cast<uint8_t>(1 + slen);
	dst[0] = static_cast<uint8_t>((total << 1) | 0x01u);
	std::memcpy(dst + 1, s, slen);
	return total;
}

/* Constructs a batch of 2048 realistic binary MockHeapTupleHeaders matching MakeTpchLineitem16ColSchema */
struct SyntheticLineitemTuples {
	std::vector<std::vector<uint8_t>> storage;
	std::vector<const void *> ptrs;

	explicit SyntheticLineitemTuples(size_t nrows)
	{
		storage.resize(nrows);
		ptrs.resize(nrows);
		for (size_t r = 0; r < nrows; ++r)
		{
			std::vector<uint8_t> &buf = storage[r];
			buf.resize(256, 0);
			auto *hdr = reinterpret_cast<MockHeapTupleHeader *>(buf.data());
			const bool null_comment_and_shipmode = ((r % 17) == 0);
			hdr->infomask2 = 16; /* 16 attributes */
			hdr->infomask = null_comment_and_shipmode ? kMockHeapHasNull : 0;
			/* 23B header + 2B null bitmap = 25 -> MAXALIGN(8) = 32 */
			hdr->t_hoff = 32;
			hdr->t_bits[0] = 0xFFu;
			hdr->t_bits[1] = null_comment_and_shipmode ? static_cast<uint8_t>(~(1u << (14 - 8))) : 0xFFu;

			size_t off = 32;
			auto align_to = [&](size_t a) {
				off = (off + (a - 1)) & ~(a - 1);
			};
			auto put_i64 = [&](int64_t v) {
				align_to(8);
				std::memcpy(buf.data() + off, &v, 8);
				off += 8;
			};
			auto put_i32 = [&](int32_t v) {
				align_to(4);
				std::memcpy(buf.data() + off, &v, 4);
				off += 4;
			};

			put_i64(static_cast<int64_t>(r + 1000)); /* 0: l_orderkey */
			put_i64(static_cast<int64_t>(r % 500));  /* 1: l_partkey */
			put_i64(static_cast<int64_t>(r % 50));   /* 2: l_suppkey */
			put_i32(static_cast<int32_t>((r % 7) + 1)); /* 3: l_linenumber */
			/* 4..7: 1B short varlena numerics require NO alignment padding! */
			off += AppendShortNumericScale2(buf.data() + off, static_cast<uint16_t>((r % 50) + 1), 0);
			off += AppendShortNumericScale2(buf.data() + off, static_cast<uint16_t>((r % 9000) + 100), 25);
			off += AppendShortNumericScale2(buf.data() + off, 0, static_cast<uint16_t>(r % 11));
			off += AppendShortNumericScale2(buf.data() + off, 0, static_cast<uint16_t>(r % 9));
			/* 8, 9: BPCHAR(1) */
			off += AppendShortVarlenaStr(buf.data() + off, (r & 1) ? "A" : "N");
			off += AppendShortVarlenaStr(buf.data() + off, (r & 2) ? "F" : "O");
			/* 10..12: dates (4B aligned) */
			put_i32(static_cast<int32_t>(9000 + (r % 365)));
			put_i32(static_cast<int32_t>(9010 + (r % 365)));
			put_i32(static_cast<int32_t>(9020 + (r % 365)));
			/* 13: shipinstruct */
			off += AppendShortVarlenaStr(buf.data() + off, "DELIVER IN PERSON");
			/* 14: shipmode (omitted from tuple bytes when NULL bit is 0!) */
			if (!null_comment_and_shipmode)
				off += AppendShortVarlenaStr(buf.data() + off, (r & 1) ? "AIR" : "RAIL");
			/* 15: comment */
			off += AppendShortVarlenaStr(buf.data() + off, "ok");
			buf.resize(off);
			ptrs[r] = buf.data();
		}
	}
};

static double
PercentileMs(std::vector<double> vals_ms, double pct)
{
	if (vals_ms.empty())
		return 0.0;
	std::sort(vals_ms.begin(), vals_ms.end());
	const double idx = (pct / 100.0) * static_cast<double>(vals_ms.size() - 1);
	const size_t lo = static_cast<size_t>(std::floor(idx));
	const size_t hi = static_cast<size_t>(std::ceil(idx));
	const double frac = idx - static_cast<double>(lo);
	return vals_ms[lo] * (1.0 - frac) + vals_ms[hi] * frac;
}

static void
VerifySingletonAndParity(const YaapJitProviderVTable &vt)
{
	/* Reset singleton cleanly so we verify exact telemetry counters from 0 */
	vt.shutdown();
	char err[512] = {0};
	if (!vt.probe_available(err, sizeof(err)))
	{
		std::fprintf(stderr, "probe_available failed: %s\n", err);
		std::abort();
	}

	YaapJitEngineStats stats{};
	vt.get_engine_stats(&stats);
	assert(stats.lljit_init_count >= 1);
	const uint64_t base_inits = stats.lljit_init_count;
	assert(stats.live_tracked_modules == 0);

	/* 1. Verify deform parity across ALL 4 optimization tiers */
	const DeformSchemaCase schema = MakeTpchLineitem16ColSchema();
	constexpr int32_t kRows = 2048;
	SyntheticLineitemTuples tuples(kRows);

	struct DecodedOut {
		std::vector<int64_t> c0, c1, c2;
		std::vector<uint8_t> c3, c4;
		std::vector<int32_t> c5;
		std::vector<YaapStringView> c6;
		EvalValidityMask vm[7];
		DecodedOut()
			: c0(kRows, 0), c1(kRows, 0), c2(kRows, 0),
			  c3(kRows, 0), c4(kRows, 0), c5(kRows, 0), c6(kRows) {}
	};

	DecodedOut ref_out;
	for (uint8_t tier = 0; tier <= YAAP_JIT_OPT_DEFAULT_O3; ++tier)
	{
		YaapJitCompileRequest req{};
		req.abi_version = YAAP_JIT_PROVIDER_ABI_VERSION;
		req.layout = &kTestLayout;
		req.helpers = &kMockHelpers;
		req.atts = schema.atts.data();
		req.natts = static_cast<int32_t>(schema.atts.size());
		req.targets = schema.targets.data();
		req.ntargets = static_cast<int32_t>(schema.targets.size());
		req.last_att_index = schema.last_att_index;
		req.want_batch = true;
		req.opt_tier = tier;

		YaapJitCompileResult res{};
		if (!vt.compile_deform(&req, &res, err, sizeof(err)))
		{
			std::fprintf(stderr, "compile_deform(tier=%u) failed: %s\n", tier, err);
			std::abort();
		}
		assert(res.scalar_fn != nullptr && res.batch_fn != nullptr && res.context != nullptr);

		DecodedOut cur;
		uint8_t *col_data[7] = {
			reinterpret_cast<uint8_t *>(cur.c0.data()),
			reinterpret_cast<uint8_t *>(cur.c1.data()),
			reinterpret_cast<uint8_t *>(cur.c2.data()),
			reinterpret_cast<uint8_t *>(cur.c3.data()),
			reinterpret_cast<uint8_t *>(cur.c4.data()),
			reinterpret_cast<uint8_t *>(cur.c5.data()),
			reinterpret_cast<uint8_t *>(cur.c6.data()),
		};
		uint8_t *col_val[7] = {
			reinterpret_cast<uint8_t *>(&cur.vm[0]),
			reinterpret_cast<uint8_t *>(&cur.vm[1]),
			reinterpret_cast<uint8_t *>(&cur.vm[2]),
			reinterpret_cast<uint8_t *>(&cur.vm[3]),
			reinterpret_cast<uint8_t *>(&cur.vm[4]),
			reinterpret_cast<uint8_t *>(&cur.vm[5]),
			reinterpret_cast<uint8_t *>(&cur.vm[6]),
		};

		auto batch_fn = reinterpret_cast<DeformBatchFn>(res.batch_fn);
		batch_fn(tuples.ptrs.data(), kRows, col_data, col_val, 0, nullptr);

		/* Spot-check decoded numeric scale-2 values & NULL bitmap */
		for (int32_t r = 0; r < kRows; ++r)
		{
			const int64_t want_qty = static_cast<int64_t>(((r % 50) + 1) * 100);
			const int64_t want_price = static_cast<int64_t>(((r % 9000) + 100) * 100 + 25);
			const int64_t want_disc = static_cast<int64_t>(r % 11);
			assert(cur.c0[r] == want_qty);
			assert(cur.c1[r] == want_price);
			assert(cur.c2[r] == want_disc);
			assert(cur.c3[r] == static_cast<uint8_t>((r & 1) ? 'A' : 'N'));
			assert(cur.c4[r] == static_cast<uint8_t>((r & 2) ? 'F' : 'O'));
			assert(cur.c5[r] == static_cast<int32_t>(9000 + (r % 365)));
			const bool want_null = ((r % 17) == 0);
			assert(cur.vm[6].row_is_null(static_cast<uint16_t>(r)) == want_null);
			if (!want_null)
				assert(cur.c6[r].sv() == ((r & 1) ? "AIR" : "RAIL"));
		}

		if (tier == 0)
		{
			ref_out = cur;
		}
		else
		{
			assert(cur.c0 == ref_out.c0 && cur.c1 == ref_out.c1 && cur.c2 == ref_out.c2);
			assert(cur.c3 == ref_out.c3 && cur.c4 == ref_out.c4 && cur.c5 == ref_out.c5);
			for (int c = 0; c < 7; ++c)
			{
				assert(cur.vm[c].all_valid == ref_out.vm[c].all_valid);
				assert(std::memcmp(cur.vm[c].words, ref_out.vm[c].words, sizeof(cur.vm[c].words)) == 0);
			}
		}
		vt.release_context(res.context);
	}

	/* 2. Stress ResourceTracker eviction: 128 compile + release cycles on ONE LLJIT */
	const DeformSchemaCase narrow = MakeNarrow3ColSchema();
	for (int i = 0; i < 128; ++i)
	{
		YaapJitCompileRequest req{};
		req.abi_version = YAAP_JIT_PROVIDER_ABI_VERSION;
		req.layout = &kTestLayout;
		req.helpers = &kMockHelpers;
		req.atts = narrow.atts.data();
		req.natts = static_cast<int32_t>(narrow.atts.size());
		req.targets = narrow.targets.data();
		req.ntargets = static_cast<int32_t>(narrow.targets.size());
		req.last_att_index = narrow.last_att_index;
		req.want_batch = true;
		req.opt_tier = YAAP_JIT_OPT_LIGHT_CURATED;

		YaapJitCompileResult res{};
		bool ok = vt.compile_deform(&req, &res, err, sizeof(err));
		assert(ok && res.context != nullptr);
		vt.release_context(res.context);
	}

	vt.get_engine_stats(&stats);
	assert(stats.lljit_init_count == base_inits); /* ZERO extra LLJIT instances created! */
	assert(stats.live_tracked_modules == 0);      /* ALL 132 modules cleanly evicted! */
	assert(stats.evicted_modules == 132);
}

static void
VerifyPositionIndependentRuntimeContextABI(const YaapJitProviderVTable &vt)
{
	/*
	 * Compile ONE position-independent fused Filter + Projection micro-kernel:
	 *   r0 = LOAD_COL_I64(0)       // price
	 *   r1 = LOAD_COL_I64(1)       // discount_pct (0..100)
	 *   r2 = CONST_I64(100)
	 *   r3 = SUB_CHECKED_I64(r2, r1)
	 *   r4 = MUL_CHECKED_I64(r0, r3) // net_revenue = price * (100 - discount)
	 *   r5 = LOAD_PARAM_I64(0)     // $1 minimum net_revenue threshold
	 *   r6 = CMP_GE_I64(r4, r5)
	 *   FILTER_KEEP_IF(r6)
	 *   r7 = LOAD_COL_I64(2)       // divisor (tests div-by-zero firewall on surviving rows!)
	 *   r8 = DIV_CHECKED_I64(r4, r7)
	 *   STORE_COL_I64(out_col=0, src=r8)
	 */
	const YaapMicroInstABI prog_insts[] = {
		{YAAP_MICRO_LOAD_COL_I64,    0, 0, 0, 0, 0, 0, 0},
		{YAAP_MICRO_LOAD_COL_I64,    0, 1, 0, 0, 1, 0, 0},
		{YAAP_MICRO_CONST_I64,       0, 2, 0, 0, 0, 0, 100},
		{YAAP_MICRO_SUB_CHECKED_I64, 0, 3, 2, 1, 0, 0, 0},
		{YAAP_MICRO_MUL_CHECKED_I64, 0, 4, 0, 3, 0, 0, 0},
		{YAAP_MICRO_LOAD_PARAM_I64,  0, 5, 0, 0, 0, 0, 0},
		{YAAP_MICRO_CMP_GE_I64,      0, 6, 4, 5, 0, 0, 0},
		{YAAP_MICRO_FILTER_KEEP_IF,  0, 0, 6, 0, 0, 0, 0},
		{YAAP_MICRO_LOAD_COL_I64,    0, 7, 0, 0, 2, 0, 0},
		{YAAP_MICRO_DIV_CHECKED_I64, 0, 8, 4, 7, 0, 0, 0},
		{YAAP_MICRO_STORE_COL_I64,   0, 0, 8, 0, 0, 0, 0},
	};

	YaapPicMicroProgramRequest req{};
	req.abi_version = YAAP_JIT_RUNTIME_ABI_VERSION;
	req.opt_tier = YAAP_JIT_OPT_LIGHT_CURATED;
	req.compact_output = true;
	req.num_regs = 9;
	req.num_in_cols = 3;
	req.num_out_cols = 1;
	req.insts = prog_insts;
	req.num_insts = static_cast<uint32_t>(sizeof(prog_insts) / sizeof(prog_insts[0]));

	YaapPicMicroCompileResult compiled{};
	char err[512] = {0};
	bool ok = vt.compile_pic_micro_kernel(&req, &compiled, err, sizeof(err));
	if (!ok)
	{
		std::fprintf(stderr, "compile_pic_micro_kernel failed: %s\n", err);
		std::abort();
	}
	assert(compiled.dense_nonnull_fn != nullptr && compiled.general_fn != nullptr);

	/* Case A: Execute dense_nonnull_fn across two different RuntimeParam thresholds
	 * WITHOUT recompiling (proves zero baked literals or pointers!). */
	constexpr uint16_t kN = 1024;
	DataChunk<kDefaultChunkCapacity> in_chunk;
	const PhysicalType in_types[3] = {PhysicalType::INT64, PhysicalType::INT64, PhysicalType::INT64};
	in_chunk.Initialize(in_types, 3);
	in_chunk.count = kN;
	int64_t *price = in_chunk.int64_col(0);
	int64_t *disc = in_chunk.int64_col(1);
	int64_t *div_col = in_chunk.int64_col(2);
	for (uint16_t i = 0; i < kN; ++i)
	{
		price[i] = static_cast<int64_t>(100 + i);
		disc[i] = static_cast<int64_t>(i % 20);
		div_col[i] = static_cast<int64_t>((i % 5) + 1);
	}

	for (int64_t threshold : {50000LL, 85000LL})
	{
		RuntimeParamEntry param{};
		param.bank_type = PhysicalType::INT64;
		param.is_null = 0;
		param.val.i64 = threshold;

		EvalCtx eval_ctx{};
		eval_ctx.decimal_special_seen = false;
		eval_ctx.runtime_params = RuntimeParamTableView{&param, 1, nullptr, 0};

		DataChunk<kDefaultChunkCapacity> out_chunk;
		YaapColumnSliceABI in_slices[3] = {
			BindReadColumnSlice(in_chunk, 0),
			BindReadColumnSlice(in_chunk, 1),
			BindReadColumnSlice(in_chunk, 2),
		};
		YaapColumnSliceABI out_slice =
			BindWriteFlatColumnSlice(out_chunk, 0, PhysicalType::INT64, false);

		YaapJitErrorSlotABI err_slot{};
		YaapJitRuntimeContext jctx = MakeJitRuntimeContext(eval_ctx, &out_chunk, &err_slot);
		uint16_t sel_out[kN]{};
		uint16_t out_cnt = 0;

		int32_t st = compiled.dense_nonnull_fn(
			&jctx, in_slices, &out_slice, nullptr, sel_out, kN, &out_cnt);
		assert(st == YAAP_JIT_STATUS_OK);

		/* Compare against C++ reference */
		std::vector<uint16_t> want_sel;
		std::vector<int64_t> want_vals;
		for (uint16_t i = 0; i < kN; ++i)
		{
			const int64_t rev = price[i] * (100 - disc[i]);
			if (rev >= threshold)
			{
				want_sel.push_back(i);
				want_vals.push_back(rev / div_col[i]);
			}
		}
		assert(out_cnt == want_sel.size());
		const int64_t *got_vals = out_chunk.try_int64_col(0);
		for (size_t k = 0; k < want_sel.size(); ++k)
		{
			assert(sel_out[k] == want_sel[k]);
			assert(got_vals[k] == want_vals[k]);
		}
	}

	/* Case B: general_fn with NULL rows (carrying 0 in divisor!) + SelectionVector:
	 * NULL rows or filtered-out rows with div_col[row] == 0 MUST NOT trigger div-by-zero! */
	div_col[7] = 0;  /* Will mark row 7's price NULL => filtered out by 3VL, must NOT fault! */
	in_chunk.set_null(0, 7);
	div_col[12] = 0; /* Row 12 has price=112, disc=12 => rev=9856 < 50000 => filtered out, must NOT fault! */

	{
		RuntimeParamEntry param{};
		param.bank_type = PhysicalType::INT64;
		param.is_null = 0;
		param.val.i64 = 50000LL;
		EvalCtx eval_ctx{};
		eval_ctx.runtime_params = RuntimeParamTableView{&param, 1, nullptr, 0};

		DataChunk<kDefaultChunkCapacity> out_chunk;
		YaapColumnSliceABI in_slices[3] = {
			BindReadColumnSlice(in_chunk, 0),
			BindReadColumnSlice(in_chunk, 1),
			BindReadColumnSlice(in_chunk, 2),
		};
		YaapColumnSliceABI out_slice =
			BindWriteFlatColumnSlice(out_chunk, 0, PhysicalType::INT64, true);

		std::vector<uint16_t> sel_in;
		for (uint16_t i = 0; i < kN; i += 2)
			sel_in.push_back(i);
		sel_in.push_back(7); /* explicitly include the NULL divisor-0 row! */

		YaapJitErrorSlotABI err_slot{};
		YaapJitRuntimeContext jctx = MakeJitRuntimeContext(eval_ctx, &out_chunk, &err_slot);
		std::vector<uint16_t> sel_out(sel_in.size(), 0);
		uint16_t out_cnt = 0;

		int32_t st = compiled.general_fn(&jctx,
										 in_slices,
										 &out_slice,
										 sel_in.data(),
										 sel_out.data(),
										 static_cast<uint16_t>(sel_in.size()),
										 &out_cnt);
		assert(st == YAAP_JIT_STATUS_OK);
		assert(out_cnt > 0);
	}

	/* Case C: Surviving row with divisor == 0 MUST return YAAP_JIT_STATUS_DIVISION_BY_ZERO
	 * cleanly without SIGFPE / siglongjmp / C++ exception across JIT! */
	div_col[900] = 0; /* Row 900 has rev = 1000 * (100 - 0) = 100000 >= 50000 => survives filter! */
	{
		RuntimeParamEntry param{};
		param.bank_type = PhysicalType::INT64;
		param.is_null = 0;
		param.val.i64 = 50000LL;
		EvalCtx eval_ctx{};
		eval_ctx.runtime_params = RuntimeParamTableView{&param, 1, nullptr, 0};

		DataChunk<kDefaultChunkCapacity> out_chunk;
		YaapColumnSliceABI in_slices[3] = {
			BindReadColumnSlice(in_chunk, 0),
			BindReadColumnSlice(in_chunk, 1),
			BindReadColumnSlice(in_chunk, 2),
		};
		YaapColumnSliceABI out_slice =
			BindWriteFlatColumnSlice(out_chunk, 0, PhysicalType::INT64, false);
		YaapJitErrorSlotABI err_slot{};
		YaapJitRuntimeContext jctx = MakeJitRuntimeContext(eval_ctx, &out_chunk, &err_slot);
		uint16_t sel_out[kN]{};
		uint16_t out_cnt = 0;

		int32_t st = compiled.general_fn(&jctx, in_slices, &out_slice, nullptr, sel_out, kN, &out_cnt);
		assert(st == YAAP_JIT_STATUS_DIVISION_BY_ZERO);
		assert(err_slot.status_code == YAAP_JIT_STATUS_DIVISION_BY_ZERO);
		assert(err_slot.failing_row == 900);
		assert(err_slot.failing_step == 9);

		bool caught_core_err = false;
		try
		{
			ThrowIfJitKernelFailed(st, &err_slot);
		}
		catch (const CoreEvalError &e)
		{
			caught_core_err = (e.code() == CoreErrorCode::DIVISION_BY_ZERO);
		}
		assert(caught_core_err);
	}

	/* Case D: Checked int64 multiplication overflow returns YAAP_JIT_STATUS_NUMERIC_OUT_OF_RANGE */
	div_col[900] = 2;
	price[50] = INT64_MAX / 4;
	disc[50] = 10; /* (INT64_MAX / 4) * 90 overflows int64! */
	{
		RuntimeParamEntry param{};
		param.bank_type = PhysicalType::INT64;
		param.is_null = 0;
		param.val.i64 = 50000LL;
		EvalCtx eval_ctx{};
		eval_ctx.runtime_params = RuntimeParamTableView{&param, 1, nullptr, 0};

		DataChunk<kDefaultChunkCapacity> out_chunk;
		YaapColumnSliceABI in_slices[3] = {
			BindReadColumnSlice(in_chunk, 0),
			BindReadColumnSlice(in_chunk, 1),
			BindReadColumnSlice(in_chunk, 2),
		};
		YaapColumnSliceABI out_slice =
			BindWriteFlatColumnSlice(out_chunk, 0, PhysicalType::INT64, false);
		YaapJitErrorSlotABI err_slot{};
		YaapJitRuntimeContext jctx = MakeJitRuntimeContext(eval_ctx, &out_chunk, &err_slot);
		uint16_t sel_out[kN]{};
		uint16_t out_cnt = 0;

		int32_t st = compiled.dense_nonnull_fn(
			&jctx, in_slices, &out_slice, nullptr, sel_out, kN, &out_cnt);
		assert(st == YAAP_JIT_STATUS_NUMERIC_OUT_OF_RANGE);
		assert(err_slot.failing_row == 50);
		assert(err_slot.failing_step == 4);
	}

	vt.release_context(compiled.context);
}

static void
RunHeadToHeadBenchmarks(const char *legacy_v1_path,
						const YaapJitProviderVTable &v2_vt)
{
	constexpr int kWarmCompiles = 9;
	const std::vector<DeformSchemaCase> schemas = {
		MakeNarrow3ColSchema(),
		MakeTpchLineitem16ColSchema(),
		MakeWide32ColSchema(),
	};

	void *v1_dl = nullptr;
	LegacyV1ProviderVTable v1_vt{};
	bool has_v1 = false;
	if (legacy_v1_path != nullptr && legacy_v1_path[0] != '\0')
	{
		v1_dl = dlopen(legacy_v1_path, RTLD_NOW | RTLD_LOCAL);
		if (v1_dl != nullptr)
		{
			auto init_v1 = reinterpret_cast<LegacyV1InitFn>(
				dlsym(v1_dl, YAAP_JIT_PROVIDER_INIT_SYMBOL));
			char err[256] = {0};
			if (init_v1 != nullptr && init_v1(&v1_vt, err, sizeof(err)) && v1_vt.abi_version == 1u)
				has_v1 = true;
		}
	}

	std::printf("\n========================================================================================================\n");
	std::printf(" Phase 0 JIT Compilation Latency Benchmark (%d uncached compilations per cell)\n", kWarmCompiles);
	std::printf("========================================================================================================\n");
	std::printf("%-48s | %-18s | %8s | %8s | %8s | %22s\n",
				"Workload / Schema", "Backend Mode", "p50 (ms)", "Mean(ms)", "p95 (ms)", "IR / Opt / CG (p50 ms)");
	std::printf("--------------------------------------------------------------------------------------------------------\n");

	/* Spin 40 ms to stabilize P-core clock frequency before microbenchmarking */
	{
		volatile uint64_t acc = 1;
		const auto tw0 = std::chrono::steady_clock::now();
		while (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count() < 250.0)
			acc = acc * 6364136223846793005ULL + 1ULL;
	}

	/* Measure cold first-init cost of singleton LLJIT once */
	v2_vt.shutdown();
	char err[512] = {0};
	const auto t_cold0 = std::chrono::steady_clock::now();
	v2_vt.probe_available(err, sizeof(err));
	const auto t_cold1 = std::chrono::steady_clock::now();
	const double singleton_init_ms =
		std::chrono::duration<double, std::milli>(t_cold1 - t_cold0).count();

	for (const auto &sc : schemas)
	{
		double v1_p50_ms = 0.0;
		if (has_v1)
		{
			std::vector<double> samples;
			samples.reserve(kWarmCompiles);
			for (int iter = 0; iter < kWarmCompiles; ++iter)
			{
				LegacyV1CompileRequest req{};
				req.abi_version = 1u;
				req.layout = &kTestLayout;
				req.helpers = &kMockHelpers;
				req.atts = sc.atts.data();
				req.natts = static_cast<int32_t>(sc.atts.size());
				req.targets = sc.targets.data();
				req.ntargets = static_cast<int32_t>(sc.targets.size());
				req.last_att_index = sc.last_att_index;
				req.want_batch = true;

				LegacyV1CompileResult res{};
				bool ok = v1_vt.compile_deform(&req, &res, err, sizeof(err));
				assert(ok);
				samples.push_back(static_cast<double>(res.compile_ns) / 1e6);
				v1_vt.release_context(res.context);
			}
			v1_p50_ms = PercentileMs(samples, 50.0);
			const double mean_ms = std::accumulate(samples.begin(), samples.end(), 0.0) / samples.size();
			const double p95_ms = PercentileMs(samples, 95.0);
			std::printf("%-48s | %-18s | %8.3f | %8.3f | %8.3f | %22s\n",
						sc.name.c_str(), "v1 PerCall+O3", v1_p50_ms, mean_ms, p95_ms, "(n/a in v1)");
		}

		struct TierDesc {
			uint8_t tier;
			const char *label;
		};
		const TierDesc tiers[] = {
			{YAAP_JIT_OPT_BASELINE_FAST, "v2 BaselineFast"},
			{YAAP_JIT_OPT_LIGHT_O1,      "v2 LightO1 [def]"},
			{YAAP_JIT_OPT_DEFAULT_O1,    "v2 DefaultO1"},
			{YAAP_JIT_OPT_DEFAULT_O3,    "v2 DefaultO3"},
		};

		for (const auto &td : tiers)
		{
			std::vector<double> tot_ms, ir_ms, opt_ms, cg_ms;
			tot_ms.reserve(kWarmCompiles);
			for (int iter = 0; iter < kWarmCompiles; ++iter)
			{
				YaapJitCompileRequest req{};
				req.abi_version = YAAP_JIT_PROVIDER_ABI_VERSION;
				req.layout = &kTestLayout;
				req.helpers = &kMockHelpers;
				req.atts = sc.atts.data();
				req.natts = static_cast<int32_t>(sc.atts.size());
				req.targets = sc.targets.data();
				req.ntargets = static_cast<int32_t>(sc.targets.size());
				req.last_att_index = sc.last_att_index;
				req.want_batch = true;
				req.opt_tier = td.tier;

				YaapJitCompileResult res{};
				bool ok = v2_vt.compile_deform(&req, &res, err, sizeof(err));
				assert(ok);
				tot_ms.push_back(static_cast<double>(res.compile_ns) / 1e6);
				ir_ms.push_back(static_cast<double>(res.ir_build_ns) / 1e6);
				opt_ms.push_back(static_cast<double>(res.opt_pass_ns) / 1e6);
				cg_ms.push_back(static_cast<double>(res.codegen_link_ns) / 1e6);
				v2_vt.release_context(res.context);
			}
			const double p50 = PercentileMs(tot_ms, 50.0);
			const double mean = std::accumulate(tot_ms.begin(), tot_ms.end(), 0.0) / tot_ms.size();
			const double p95 = PercentileMs(tot_ms, 95.0);
			char breakdown[64];
			std::snprintf(breakdown, sizeof(breakdown), "%.2f / %.2f / %.2f",
						  PercentileMs(ir_ms, 50.0),
						  PercentileMs(opt_ms, 50.0),
						  PercentileMs(cg_ms, 50.0));
			char speedup_tag[64];
			if (v1_p50_ms > 0.0)
				std::snprintf(speedup_tag, sizeof(speedup_tag), "%s (%.2fx)", td.label, v1_p50_ms / p50);
			else
				std::snprintf(speedup_tag, sizeof(speedup_tag), "%s", td.label);
			std::printf("%-48s | %-18s | %8.3f | %8.3f | %8.3f | %22s\n",
						"", speedup_tag, p50, mean, p95, breakdown);
		}
		std::printf("--------------------------------------------------------------------------------------------------------\n");
	}

	/* Benchmark PIC YaapJitRuntimeContext Fused Filter+Projection Micro-Kernel Compile Latency */
	{
		const YaapMicroInstABI prog_insts[] = {
			{YAAP_MICRO_LOAD_COL_I64,    0, 0, 0, 0, 0, 0, 0},
			{YAAP_MICRO_LOAD_COL_I64,    0, 1, 0, 0, 1, 0, 0},
			{YAAP_MICRO_CONST_I64,       0, 2, 0, 0, 0, 0, 100},
			{YAAP_MICRO_SUB_CHECKED_I64, 0, 3, 2, 1, 0, 0, 0},
			{YAAP_MICRO_MUL_CHECKED_I64, 0, 4, 0, 3, 0, 0, 0},
			{YAAP_MICRO_LOAD_PARAM_I64,  0, 5, 0, 0, 0, 0, 0},
			{YAAP_MICRO_CMP_GE_I64,      0, 6, 4, 5, 0, 0, 0},
			{YAAP_MICRO_FILTER_KEEP_IF,  0, 0, 6, 0, 0, 0, 0},
			{YAAP_MICRO_STORE_COL_I64,   0, 0, 4, 0, 0, 0, 0},
		};
		for (uint8_t tier : {static_cast<uint8_t>(YAAP_JIT_OPT_BASELINE_FAST),
							 static_cast<uint8_t>(YAAP_JIT_OPT_LIGHT_O1),
							 static_cast<uint8_t>(YAAP_JIT_OPT_DEFAULT_O1),
							 static_cast<uint8_t>(YAAP_JIT_OPT_DEFAULT_O3)})
		{
			std::vector<double> tot_ms, ir_ms, opt_ms, cg_ms;
			for (int iter = 0; iter < kWarmCompiles; ++iter)
			{
				YaapPicMicroProgramRequest req{};
				req.abi_version = YAAP_JIT_RUNTIME_ABI_VERSION;
				req.opt_tier = tier;
				req.compact_output = true;
				req.num_regs = 7;
				req.num_in_cols = 2;
				req.num_out_cols = 1;
				req.insts = prog_insts;
				req.num_insts = static_cast<uint32_t>(sizeof(prog_insts) / sizeof(prog_insts[0]));

				YaapPicMicroCompileResult res{};
				bool ok = v2_vt.compile_pic_micro_kernel(&req, &res, err, sizeof(err));
				assert(ok);
				tot_ms.push_back(static_cast<double>(res.compile_ns) / 1e6);
				ir_ms.push_back(static_cast<double>(res.ir_build_ns) / 1e6);
				opt_ms.push_back(static_cast<double>(res.opt_pass_ns) / 1e6);
				cg_ms.push_back(static_cast<double>(res.codegen_link_ns) / 1e6);
				v2_vt.release_context(res.context);
			}
			char breakdown[64];
			std::snprintf(breakdown, sizeof(breakdown), "%.2f / %.2f / %.2f",
						  PercentileMs(ir_ms, 50.0),
						  PercentileMs(opt_ms, 50.0),
						  PercentileMs(cg_ms, 50.0));
			const char *tlabel = (tier == YAAP_JIT_OPT_BASELINE_FAST) ? "v2 BaselineFast" :
								 (tier == YAAP_JIT_OPT_LIGHT_O1)      ? "v2 LightO1 [def]" :
								 (tier == YAAP_JIT_OPT_DEFAULT_O1)    ? "v2 DefaultO1" : "v2 DefaultO3";
			std::printf("%-48s | %-18s | %8.3f | %8.3f | %8.3f | %22s\n",
						tier == YAAP_JIT_OPT_BASELINE_FAST
							? "PIC Filter+Proj MicroKernel (dual entry)"
							: "",
						tlabel,
						PercentileMs(tot_ms, 50.0),
						std::accumulate(tot_ms.begin(), tot_ms.end(), 0.0) / tot_ms.size(),
						PercentileMs(tot_ms, 95.0),
						breakdown);
		}
	}

	std::printf("--------------------------------------------------------------------------------------------------------\n");
	std::printf(" One-time process Singleton LLJIT cold initialization: %.3f ms\n", singleton_init_ms);

	/* Generated Code Runtime Execution Speed Verification (TPC-H lineitem 2048 rows x 2000 batches) */
	std::printf("\n========================================================================================================\n");
	std::printf(" Generated Machine-Code Execution Throughput (TPC-H lineitem 7-col deform, 2048 rows x 2000 iters)\n");
	std::printf("========================================================================================================\n");
	const DeformSchemaCase li = MakeTpchLineitem16ColSchema();
	constexpr int32_t kRows = 2048;
	constexpr int kExecIters = 1000;
	SyntheticLineitemTuples tuples(kRows);

	std::vector<int64_t> c0(kRows), c1(kRows), c2(kRows);
	std::vector<uint8_t> c3(kRows), c4(kRows);
	std::vector<int32_t> c5(kRows);
	std::vector<YaapStringView> c6(kRows);
	EvalValidityMask vm[7];
	uint8_t *col_data[7] = {
		reinterpret_cast<uint8_t *>(c0.data()),
		reinterpret_cast<uint8_t *>(c1.data()),
		reinterpret_cast<uint8_t *>(c2.data()),
		reinterpret_cast<uint8_t *>(c3.data()),
		reinterpret_cast<uint8_t *>(c4.data()),
		reinterpret_cast<uint8_t *>(c5.data()),
		reinterpret_cast<uint8_t *>(c6.data()),
	};
	uint8_t *col_val[7] = {
		reinterpret_cast<uint8_t *>(&vm[0]),
		reinterpret_cast<uint8_t *>(&vm[1]),
		reinterpret_cast<uint8_t *>(&vm[2]),
		reinterpret_cast<uint8_t *>(&vm[3]),
		reinterpret_cast<uint8_t *>(&vm[4]),
		reinterpret_cast<uint8_t *>(&vm[5]),
		reinterpret_cast<uint8_t *>(&vm[6]),
	};

	if (has_v1)
	{
		LegacyV1CompileRequest req{1u, &kTestLayout, &kMockHelpers, li.atts.data(),
								   static_cast<int32_t>(li.atts.size()), li.targets.data(),
								   static_cast<int32_t>(li.targets.size()), li.last_att_index, true};
		LegacyV1CompileResult res{};
		v1_vt.compile_deform(&req, &res, err, sizeof(err));
		auto bfn = reinterpret_cast<DeformBatchFn>(res.batch_fn);
		for (int w = 0; w < 50; ++w)
			bfn(tuples.ptrs.data(), kRows, col_data, col_val, 0, nullptr);
		const auto t0 = std::chrono::steady_clock::now();
		for (int it = 0; it < kExecIters; ++it)
		{
			bfn(tuples.ptrs.data(), kRows, col_data, col_val, 0, nullptr);
			asm volatile("" : : "r,m"(c1[0]) : "memory");
		}
		const auto t1 = std::chrono::steady_clock::now();
		const double ns_per_row =
			std::chrono::duration<double, std::nano>(t1 - t0).count() /
			(static_cast<double>(kRows) * kExecIters);
		std::printf("  %-26s : %6.3f ns/row  (%7.1f Mrows/s)\n",
					"v1 PerCall+default<O3>", ns_per_row, 1000.0 / ns_per_row);
		v1_vt.release_context(res.context);
	}

	for (uint8_t tier : {static_cast<uint8_t>(YAAP_JIT_OPT_BASELINE_FAST),
						 static_cast<uint8_t>(YAAP_JIT_OPT_LIGHT_O1),
						 static_cast<uint8_t>(YAAP_JIT_OPT_DEFAULT_O1),
						 static_cast<uint8_t>(YAAP_JIT_OPT_DEFAULT_O3)})
	{
		YaapJitCompileRequest req{};
		req.abi_version = YAAP_JIT_PROVIDER_ABI_VERSION;
		req.layout = &kTestLayout;
		req.helpers = &kMockHelpers;
		req.atts = li.atts.data();
		req.natts = static_cast<int32_t>(li.atts.size());
		req.targets = li.targets.data();
		req.ntargets = static_cast<int32_t>(li.targets.size());
		req.last_att_index = li.last_att_index;
		req.want_batch = true;
		req.opt_tier = tier;

		YaapJitCompileResult res{};
		v2_vt.compile_deform(&req, &res, err, sizeof(err));
		auto bfn = reinterpret_cast<DeformBatchFn>(res.batch_fn);
		for (int w = 0; w < 50; ++w)
			bfn(tuples.ptrs.data(), kRows, col_data, col_val, 0, nullptr);
		const auto t0 = std::chrono::steady_clock::now();
		for (int it = 0; it < kExecIters; ++it)
		{
			bfn(tuples.ptrs.data(), kRows, col_data, col_val, 0, nullptr);
			asm volatile("" : : "r,m"(c1[0]) : "memory");
		}
		const auto t1 = std::chrono::steady_clock::now();
		const double ns_per_row =
			std::chrono::duration<double, std::nano>(t1 - t0).count() /
			(static_cast<double>(kRows) * kExecIters);
		const char *label = (tier == YAAP_JIT_OPT_BASELINE_FAST) ? "v2 Singl+BaselineFast" :
							(tier == YAAP_JIT_OPT_LIGHT_O1)      ? "v2 Singl+LightO1 [def]" :
							(tier == YAAP_JIT_OPT_DEFAULT_O1)    ? "v2 Singl+DefaultO1" :
																   "v2 Singl+DefaultO3";
		std::printf("  %-26s : %6.3f ns/row  (%7.1f Mrows/s)\n",
					label, ns_per_row, 1000.0 / ns_per_row);
		v2_vt.release_context(res.context);
	}

	/* Benchmark PIC YaapJitRuntimeContext Micro-Kernel Execution Throughput */
	std::printf("\n========================================================================================================\n");
	std::printf(" PIC YaapJitRuntimeContext Fused Filter+Proj Execution Throughput (2048 rows x 4000 iters)\n");
	std::printf("========================================================================================================\n");
	{
		const YaapMicroInstABI prog_insts[] = {
			{YAAP_MICRO_LOAD_COL_I64,    0, 0, 0, 0, 0, 0, 0},
			{YAAP_MICRO_LOAD_COL_I64,    0, 1, 0, 0, 1, 0, 0},
			{YAAP_MICRO_CONST_I64,       0, 2, 0, 0, 0, 0, 100},
			{YAAP_MICRO_SUB_CHECKED_I64, 0, 3, 2, 1, 0, 0, 0},
			{YAAP_MICRO_MUL_CHECKED_I64, 0, 4, 0, 3, 0, 0, 0},
			{YAAP_MICRO_LOAD_PARAM_I64,  0, 5, 0, 0, 0, 0, 0},
			{YAAP_MICRO_CMP_GE_I64,      0, 6, 4, 5, 0, 0, 0},
			{YAAP_MICRO_FILTER_KEEP_IF,  0, 0, 6, 0, 0, 0, 0},
			{YAAP_MICRO_STORE_COL_I64,   0, 0, 4, 0, 0, 0, 0},
		};
		DataChunk<kDefaultChunkCapacity> in_chunk, out_chunk;
		const PhysicalType in_types[2] = {PhysicalType::INT64, PhysicalType::INT64};
		in_chunk.Initialize(in_types, 2);
		in_chunk.count = kDefaultChunkCapacity;
		int64_t *p_col = in_chunk.int64_col(0);
		int64_t *d_col = in_chunk.int64_col(1);
		for (uint16_t i = 0; i < kDefaultChunkCapacity; ++i)
		{
			p_col[i] = 100 + (i % 900);
			d_col[i] = i % 20;
		}
		RuntimeParamEntry param{};
		param.bank_type = PhysicalType::INT64;
		param.is_null = 0;
		param.val.i64 = 50000LL;
		EvalCtx eval_ctx{};
		eval_ctx.decimal_special_seen = false;
		eval_ctx.runtime_params = RuntimeParamTableView{&param, 1, nullptr, 0};

		YaapColumnSliceABI in_slices[2] = {
			BindReadColumnSlice(in_chunk, 0),
			BindReadColumnSlice(in_chunk, 1),
		};
		YaapColumnSliceABI out_slice =
			BindWriteFlatColumnSlice(out_chunk, 0, PhysicalType::INT64, false);
		YaapJitErrorSlotABI err_slot{};
		YaapJitRuntimeContext jctx = MakeJitRuntimeContext(eval_ctx, &out_chunk, &err_slot);
		uint16_t sel_out[kDefaultChunkCapacity]{};
		uint16_t out_cnt = 0;

		for (uint8_t tier : {static_cast<uint8_t>(YAAP_JIT_OPT_BASELINE_FAST),
							 static_cast<uint8_t>(YAAP_JIT_OPT_LIGHT_O1),
							 static_cast<uint8_t>(YAAP_JIT_OPT_DEFAULT_O3)})
		{
			YaapPicMicroProgramRequest req{};
			req.abi_version = YAAP_JIT_RUNTIME_ABI_VERSION;
			req.opt_tier = tier;
			req.compact_output = true;
			req.num_regs = 7;
			req.num_in_cols = 2;
			req.num_out_cols = 1;
			req.insts = prog_insts;
			req.num_insts = static_cast<uint32_t>(sizeof(prog_insts) / sizeof(prog_insts[0]));
			YaapPicMicroCompileResult res{};
			v2_vt.compile_pic_micro_kernel(&req, &res, err, sizeof(err));

			constexpr int kPicIters = 4000;
			for (int w = 0; w < 50; ++w)
				res.dense_nonnull_fn(&jctx, in_slices, &out_slice, nullptr, sel_out, kDefaultChunkCapacity, &out_cnt);
			const auto t0 = std::chrono::steady_clock::now();
			for (int it = 0; it < kPicIters; ++it)
			{
				res.dense_nonnull_fn(&jctx, in_slices, &out_slice, nullptr, sel_out, kDefaultChunkCapacity, &out_cnt);
				asm volatile("" : : "r,m"(out_cnt) : "memory");
			}
			const auto t1 = std::chrono::steady_clock::now();
			const double ns_dense = std::chrono::duration<double, std::nano>(t1 - t0).count() /
				(static_cast<double>(kDefaultChunkCapacity) * kPicIters);

			const auto tg0 = std::chrono::steady_clock::now();
			for (int it = 0; it < kPicIters; ++it)
			{
				res.general_fn(&jctx, in_slices, &out_slice, nullptr, sel_out, kDefaultChunkCapacity, &out_cnt);
				asm volatile("" : : "r,m"(out_cnt) : "memory");
			}
			const auto tg1 = std::chrono::steady_clock::now();
			const double ns_gen = std::chrono::duration<double, std::nano>(tg1 - tg0).count() /
				(static_cast<double>(kDefaultChunkCapacity) * kPicIters);

			const char *tname = (tier == YAAP_JIT_OPT_BASELINE_FAST) ? "BaselineFast" :
								(tier == YAAP_JIT_OPT_LIGHT_O1)      ? "LightO1 [def]" : "DefaultO3";
			std::printf("  %-16s dense_nonnull : %6.3f ns/row (%7.1f Mrows/s) | general : %6.3f ns/row (%7.1f Mrows/s)\n",
						tname, ns_dense, 1000.0 / ns_dense, ns_gen, 1000.0 / ns_gen);
			v2_vt.release_context(res.context);
		}
	}

	if (v1_dl != nullptr)
		dlclose(v1_dl);
}

}  // namespace

int
main(int argc, char **argv)
{
	std::setvbuf(stdout, nullptr, _IONBF, 0);
	bool bench_mode = false;
	std::string v1_path;
	std::string v2_path;

	for (int i = 1; i < argc; ++i)
	{
		if (std::strcmp(argv[i], "--bench") == 0)
		{
			bench_mode = true;
		}
		else if (v2_path.empty())
		{
			v2_path = argv[i];
		}
		else if (v1_path.empty())
		{
			v1_path = argv[i];
		}
	}

	if (v2_path.empty())
	{
		const char *env_path = std::getenv("YAAP_JIT_PROVIDER_PATH");
		if (env_path != nullptr && env_path[0] != '\0')
			v2_path = env_path;
	}
	if (v2_path.empty())
	{
#if defined(__APPLE__)
		v2_path = "./yaap_llvmjit.dylib";
#else
		v2_path = "./yaap_llvmjit.so";
#endif
	}

	void *dl = dlopen(v2_path.c_str(), RTLD_NOW | RTLD_LOCAL);
	if (dl == nullptr)
	{
		std::fprintf(stderr, "Failed to dlopen v2 JIT provider at '%s': %s\n",
					 v2_path.c_str(), dlerror());
		return 1;
	}

	auto init_fn = reinterpret_cast<YaapJitProviderInitFn>(
		dlsym(dl, YAAP_JIT_PROVIDER_INIT_SYMBOL));
	if (init_fn == nullptr)
	{
		std::fprintf(stderr, "Missing %s in '%s'\n",
					 YAAP_JIT_PROVIDER_INIT_SYMBOL, v2_path.c_str());
		dlclose(dl);
		return 1;
	}

	YaapJitProviderVTable vt{};
	char err[512] = {0};
	if (!init_fn(&vt, err, sizeof(err)) || vt.abi_version != YAAP_JIT_PROVIDER_ABI_VERSION)
	{
		std::fprintf(stderr, "Provider init failed (%s) or ABI mismatch (got %u, expected %u)\n",
					 err, vt.abi_version, YAAP_JIT_PROVIDER_ABI_VERSION);
		dlclose(dl);
		return 1;
	}

	VerifySingletonAndParity(vt);
	std::printf("PASS: Singleton LLJIT, ResourceTracker eviction (132 modules, 0 leaks), & 4-tier Deform parity\n");

	VerifyPositionIndependentRuntimeContextABI(vt);
	std::printf("PASS: Position-Independent YaapJitRuntimeContext ABI (dense, nullable/sel, param switch, overflow & div0 firewall)\n");

	if (bench_mode)
		RunHeadToHeadBenchmarks(v1_path.c_str(), vt);

	vt.shutdown();
	dlclose(dl);
	return 0;
}
